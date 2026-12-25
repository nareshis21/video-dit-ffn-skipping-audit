"""50-Step Break-Even Sweep for `delta_tile_ffn` on Real Wan 2.1-T2V-1.3B.

Answers the definitive YES/NO question:
  At Wan 2.1's native 50-step schedule with dense bookends (steps 0-4 and 45-49 dense)
  and lag-1 delta updates (R=2) on middle steps (5-44), does `DeltaTileFFN` cross
  25-28 dB PSNR at a skip ratio *above* the compute break-even (s > 33.3%, since
  delta recompute FLOPs = 1.5 * (1 - s) * Dense)?

Usage:
    python -u delta_tile_ffn/breakeven_50step.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from delta_tile_ffn import DeltaTileFFNConfig, enable_delta_tile_ffn
from scripts.benchmark_wan21 import (
    DEFAULT_EMBEDS_PATH,
    DEFAULT_MODEL_DIR,
    compute_psnr_db,
    compute_ssim,
    decode_wan_latents,
    load_prompt_embeddings,
    save_comparison_grid,
)
from sparse_tile_ffn.module import ensure_diffusers_torch_compat

ensure_diffusers_torch_compat()
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel  # noqa: E402


@torch.no_grad()
def run_50step(
    transformer: WanTransformer3DModel,
    scheduler_cfg: dict,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    height: int,
    width: int,
    num_frames: int,
    num_steps: int,
    bookend_dense: int,
    guidance_scale: float,
    seed: int,
    device: torch.device,
    controller=None,
) -> Tuple[torch.Tensor, dict]:
    t_lat = (num_frames - 1) // 4 + 1
    h_lat = height // 8
    w_lat = width // 8

    scheduler = UniPCMultistepScheduler.from_config(scheduler_cfg)
    scheduler.set_timesteps(num_steps, device=device)
    scheduler.set_begin_index(0)
    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)

    pos_g = pos_emb.to(device)
    neg_g = neg_emb.to(device)

    # Warmup 1 refresh + 1 delta call so Triton autotune stays outside timing
    if controller is not None:
        controller.set_step(0, role="cond", force_refresh=True)
        _ = transformer(hidden_states=latents.to(torch.bfloat16), timestep=scheduler.timesteps[0].expand(1), encoder_hidden_states=pos_g, return_dict=False)[0]
        controller.set_step(1, role="cond", force_refresh=False)
        _ = transformer(hidden_states=latents.to(torch.bfloat16), timestep=scheduler.timesteps[1].expand(1), encoder_hidden_states=pos_g, return_dict=False)[0]
        controller.clear_caches()
    torch.cuda.synchronize()

    cur_tag = {"is_refresh": True}
    active_ev: Dict[int, torch.cuda.Event] = {}
    ev_ref: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    ev_del: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    pre_h, post_h = [], []

    for i, blk in enumerate(transformer.blocks):
        def _pre(_m, _inp, idx=i):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            active_ev[idx] = ev

        def _post(_m, _inp, _out, idx=i):
            ev_e = torch.cuda.Event(enable_timing=True)
            ev_e.record()
            if cur_tag["is_refresh"]:
                ev_ref.append((active_ev[idx], ev_e))
            else:
                ev_del.append((active_ev[idx], ev_e))

        pre_h.append(blk.ffn.register_forward_pre_hook(_pre))
        post_h.append(blk.ffn.register_forward_hook(_post))

    # Measure Layer 15 consecutive input drift during dense baseline run
    drift_samples: Dict[int, float] = {}
    if controller is None:
        prev_x = {"t": None}
        def _drift_hook(_m, inp, _out):
            if step_box["cond"] and step_box["i"] in (9, 10, 24, 25, 39, 40):
                x0 = inp[0][0].detach()
                if step_box["i"] in (10, 25, 40) and prev_x["t"] is not None:
                    drift_samples[step_box["i"]] = float(
                        (x0 - prev_x["t"]).float().norm() / prev_x["t"].float().norm().clamp_min(1e-8)
                    )
                prev_x["t"] = x0
        drift_h = transformer.blocks[15].ffn.register_forward_hook(_drift_hook)
    else:
        drift_h = None

    step_box = {"i": 0, "cond": True}
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()

    try:
        for step_idx, t in enumerate(scheduler.timesteps):
            step_box["i"] = step_idx
            t_in = t.expand(1)
            lat_bf16 = latents.to(torch.bfloat16)

            if controller is not None:
                in_bookend = (step_idx < bookend_dense) or (step_idx >= num_steps - bookend_dense)
                is_ref = in_bookend or ((step_idx - bookend_dense) % 2 == 0)
                cur_tag["is_refresh"] = is_ref
                controller.set_step(step_idx, role="cond", force_refresh=is_ref)
            else:
                cur_tag["is_refresh"] = True

            step_box["cond"] = True
            nc = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=pos_g, return_dict=False)[0]

            if controller is not None:
                controller.set_step(step_idx, role="uncond", force_refresh=cur_tag["is_refresh"])
            step_box["cond"] = False
            nu = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=neg_g, return_dict=False)[0]

            noise_pred = nu.float() + guidance_scale * (nc.float() - nu.float())
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
    finally:
        if drift_h is not None:
            drift_h.remove()
        for h in pre_h + post_h:
            h.remove()

    ev_end.record()
    torch.cuda.synchronize()

    ref_ms = sum(s.elapsed_time(e) for s, e in ev_ref)
    del_ms = sum(s.elapsed_time(e) for s, e in ev_del)
    num_layers = len(transformer.blocks)
    n_ref = len(ev_ref) // (num_layers * 2)
    n_del = len(ev_del) // (num_layers * 2)

    return latents.cpu(), {
        "denoiser_s": ev_start.elapsed_time(ev_end) / 1000.0,
        "ffn_s": (ref_ms + del_ms) / 1000.0,
        "ffn_refresh_ms_per_step": (ref_ms / n_ref) if n_ref else 0.0,
        "ffn_delta_ms_per_step": (del_ms / n_del) if n_del else 0.0,
        "n_refresh_steps": n_ref,
        "n_delta_steps": n_del,
        "drift_l15": drift_samples,
    }


def main() -> None:
    height, width, frames, steps, bookend = 240, 416, 17, 50, 5
    prompt_idx, guidance, seed = 0, 5.0, 42
    out_dir = ROOT / "delta_tile_ffn" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    prompt, pos_emb, neg_emb = load_prompt_embeddings(DEFAULT_EMBEDS_PATH, prompt_idx)
    grid_thw = ((frames - 1) // 4 + 1, height // 16, width // 16)
    print(f"50-Step Break-Even Sweep | Wan 2.1-1.3B | {width}x{height}x{frames}f | {steps} steps (bookends {bookend}+{bookend} dense, middle lag=1)")
    print(f"Prompt #{prompt_idx}: {prompt[:90]}...")

    tr = WanTransformer3DModel.from_pretrained(DEFAULT_MODEL_DIR / "transformer", torch_dtype=torch.bfloat16).to(device).eval()
    sched_cfg = UniPCMultistepScheduler.from_pretrained(DEFAULT_MODEL_DIR / "scheduler").config

    print("\n[1] Dense 50-Step Baseline...")
    dense_lat, dense_t = run_50step(tr, sched_cfg, pos_emb, neg_emb, height, width, frames, steps, bookend, guidance, seed, device)
    print(
        f"  Dense -> FFN: {dense_t['ffn_s']:.2f}s ({dense_t['ffn_refresh_ms_per_step']:.0f} ms/step) | "
        f"Layer 15 single-step drift ||dX||/||X||: "
        + ", ".join(f"step {k}: {v*100:.1f}%" for k, v in sorted(dense_t["drift_l15"].items()))
    )

    skip_list = [0.20, 0.40, 0.60, 0.70]
    runs = []
    for idx_s, sr in enumerate(skip_list, start=2):
        label = f"50-step Delta {int(sr*100)}% BF16"
        print(f"\n[{idx_s}] {label}...")
        cfg = DeltaTileFFNConfig(skip_ratio=sr, cache_dtype="bf16", refresh_interval=2)
        ctrl = enable_delta_tile_ffn(tr, config=cfg, grid_thw=grid_thw)
        try:
            sp_lat, sp_t = run_50step(tr, sched_cfg, pos_emb, neg_emb, height, width, frames, steps, bookend, guidance, seed, device, controller=ctrl)
        finally:
            ctrl.restore()
            del ctrl
            gc.collect()
            torch.cuda.empty_cache()

        ffn_sp = dense_t["ffn_s"] / max(sp_t["ffn_s"], 1e-6)
        del_sp = dense_t["ffn_refresh_ms_per_step"] / max(sp_t["ffn_delta_ms_per_step"], 1e-6)
        lat_cos = float(F.cosine_similarity(sp_lat.reshape(1, -1), dense_lat.reshape(1, -1)).item())
        print(f"  {label} -> FFN: {sp_t['ffn_s']:.2f}s ({ffn_sp:.2f}x overall | {del_sp:.2f}x delta step) | LatCos: {lat_cos:.4f}")
        runs.append({"label": label, "skip_ratio": sr, "latents": sp_lat, "timing": sp_t, "ffn_speedup": round(ffn_sp, 3), "delta_step_speedup": round(del_sp, 3), "latent_cosine": round(lat_cos, 4)})

    tr.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    print("\nDecoding latents with AutoencoderKLWan (FP32, tiled)...")
    vae = AutoencoderKLWan.from_pretrained(DEFAULT_MODEL_DIR / "vae", torch_dtype=torch.float32)
    dense_frames = decode_wan_latents(vae, dense_lat, device)

    vis = []
    summary = {"config": {"width": width, "height": height, "frames": frames, "steps": steps, "bookend_dense": bookend}, "dense": dense_t, "runs": []}
    print("\n" + "=" * 96)
    print("50-STEP BREAK-EVEN RESULTS (Target for usable quality: PSNR >= 25 dB, SSIM >= 0.85)")
    print("=" * 96)
    for r in runs:
        sp_frames = decode_wan_latents(vae, r["latents"], device)
        psnr = compute_psnr_db(sp_frames, dense_frames)
        ssim = compute_ssim(sp_frames.to(device), dense_frames.to(device))
        torch.cuda.empty_cache()
        vis.append((r["label"], sp_frames, psnr, ssim))
        print(f"  {r['label']:24s} | FFN: {r['ffn_speedup']:.2f}x (delta {r['delta_step_speedup']:.2f}x) | LatCos: {r['latent_cosine']:.4f} | PSNR: {psnr:5.2f} dB | SSIM: {ssim:.4f}")
        summary["runs"].append({"label": r["label"], "skip_ratio": r["skip_ratio"], "ffn_speedup": r["ffn_speedup"], "delta_step_speedup": r["delta_step_speedup"], "latent_cosine": r["latent_cosine"], "psnr_db": round(psnr, 2), "ssim": round(ssim, 4)})

    save_comparison_grid(dense_frames, vis, out_dir / "breakeven_50step_p0.png", prompt)
    (out_dir / "breakeven_50step_p0.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_dir / 'breakeven_50step_p0.png'} and {out_dir / 'breakeven_50step_p0.json'}")


if __name__ == "__main__":
    main()
