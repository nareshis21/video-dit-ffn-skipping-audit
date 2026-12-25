"""Real Wan 2.1-T2V-1.3B End-to-End Benchmark for `delta_tile_ffn`.

Compares Dense baseline (0% skip) against Zero-A_cache Compressed Delta Tile FFNs:
  1. Delta BF16 (70% skip, refresh every 4 steps)
  2. Delta BF16 (80% skip, refresh every 4 steps)
  3. Delta INT8 (70% skip, refresh every 4 steps)

Records real CUDA-event FFN latency (refresh vs delta steps separately!), denoiser
speedup, projected post-90%-SA speedup, exact cache memory vs Chipmunk, RGB PSNR,
SSIM, latent cosine similarity, MP4 outputs, and side-by-side keyframe comparison PNG.

Usage:
    python -u delta_tile_ffn/benchmark_wan21.py --prompt-idx 0 --frames 21 --steps 16
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from delta_tile_ffn import (
    DeltaTileFFNConfig,
    chipmunk_vs_ours_cache_bytes,
    enable_delta_tile_ffn,
)
from scripts.benchmark_wan21 import (
    DEFAULT_EMBEDS_PATH,
    DEFAULT_MODEL_DIR,
    compute_psnr_db,
    compute_ssim,
    decode_wan_latents,
    load_prompt_embeddings,
    save_comparison_grid,
    save_video_mp4,
)
from sparse_tile_ffn.module import ensure_diffusers_torch_compat

ensure_diffusers_torch_compat()
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel  # noqa: E402


@torch.no_grad()
def run_generation(
    transformer: WanTransformer3DModel,
    scheduler_cfg: dict,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    height: int,
    width: int,
    num_frames: int,
    num_steps: int,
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

    # Warmup 1 refresh + 1 delta call so Triton autotune doesn't pollute timing
    if controller is not None:
        controller.set_step(0, role="cond", force_refresh=True)
        _ = transformer(hidden_states=latents.to(torch.bfloat16), timestep=scheduler.timesteps[0].expand(1), encoder_hidden_states=pos_g, return_dict=False)[0]
        controller.set_step(1, role="cond", force_refresh=False)
        _ = transformer(hidden_states=latents.to(torch.bfloat16), timestep=scheduler.timesteps[1].expand(1), encoder_hidden_states=pos_g, return_dict=False)[0]
        controller.clear_caches()
    else:
        _ = transformer(hidden_states=latents.to(torch.bfloat16), timestep=scheduler.timesteps[0].expand(1), encoder_hidden_states=pos_g, return_dict=False)[0]

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    # Hook exact FFN CUDA events tagged by whether the step is a refresh or delta step
    cur_tag = {"is_refresh": True}
    active_ev: Dict[int, torch.cuda.Event] = {}
    ffn_ev_refresh: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    ffn_ev_delta: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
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
                ffn_ev_refresh.append((active_ev[idx], ev_e))
            else:
                ffn_ev_delta.append((active_ev[idx], ev_e))

        pre_h.append(blk.ffn.register_forward_pre_hook(_pre))
        post_h.append(blk.ffn.register_forward_hook(_post))

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()

    try:
        for step_idx, t in enumerate(scheduler.timesteps):
            t_in = t.expand(1)
            lat_bf16 = latents.to(torch.bfloat16)

            if controller is not None:
                r = controller.modules[0].config.refresh_interval
                is_ref = (step_idx == 0) or (step_idx % r == 0)
                cur_tag["is_refresh"] = is_ref
                controller.set_step(step_idx, role="cond", force_refresh=is_ref)
            else:
                cur_tag["is_refresh"] = True
            nc = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=pos_g, return_dict=False)[0]

            if controller is not None:
                controller.set_step(step_idx, role="uncond", force_refresh=cur_tag["is_refresh"])
            nu = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=neg_g, return_dict=False)[0]

            noise_pred = nu.float() + guidance_scale * (nc.float() - nu.float())
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
    finally:
        for h in pre_h + post_h:
            h.remove()

    ev_end.record()
    torch.cuda.synchronize()

    den_ms = ev_start.elapsed_time(ev_end)
    ref_ms = sum(s.elapsed_time(e) for s, e in ffn_ev_refresh)
    del_ms = sum(s.elapsed_time(e) for s, e in ffn_ev_delta)
    tot_ffn_ms = ref_ms + del_ms
    cache_gb = controller.total_cache_gb() if controller is not None else 0.0
    num_layers = len(transformer.blocks)
    n_ref_steps = len(ffn_ev_refresh) // (num_layers * 2)
    n_del_steps = len(ffn_ev_delta) // (num_layers * 2)

    return latents.cpu(), {
        "denoiser_s": den_ms / 1000.0,
        "ffn_s": tot_ffn_ms / 1000.0,
        "ffn_refresh_ms_per_step": (ref_ms / n_ref_steps) if n_ref_steps > 0 else 0.0,
        "ffn_delta_ms_per_step": (del_ms / n_del_steps) if n_del_steps > 0 else 0.0,
        "num_refresh_steps": n_ref_steps,
        "num_delta_steps": n_del_steps,
        "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9,
        "cache_gb": cache_gb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Wan 2.1-1.3B DeltaTileFFN Benchmark")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--embeds", type=Path, default=DEFAULT_EMBEDS_PATH)
    parser.add_argument("--prompt-idx", type=int, default=0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frames", type=int, default=21)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refresh-interval", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "delta_tile_ffn" / "results")
    args = parser.parse_args()

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prompt, pos_emb, neg_emb = load_prompt_embeddings(args.embeds, args.prompt_idx)
    t_lat = (args.frames - 1) // 4 + 1
    grid_thw = (t_lat, args.height // 16, args.width // 16)
    N = grid_thw[0] * grid_thw[1] * grid_thw[2]

    print(f"Prompt #{args.prompt_idx}: {prompt!r}")
    print(f"Video: {args.width}x{args.height}, {args.frames}f -> tokens {grid_thw} (N={N}), {args.steps} steps, R={args.refresh_interval}")

    cm_stats = chipmunk_vs_ours_cache_bytes(30, N, 1536, 8960, batch_size=2)
    print(
        f"Exact Cache Comparison (CFG B=2, all 30L): "
        f"Chipmunk BF16={cm_stats['chipmunk_bf16_gb']:.2f} GB | "
        f"Ours BF16={cm_stats['ours_bf16_gb']:.2f} GB ({cm_stats['ratio_bf16']:.2f}x smaller) | "
        f"Ours INT8={cm_stats['ours_int8_gb']:.2f} GB ({cm_stats['ratio_int8']:.2f}x smaller)"
    )

    transformer = WanTransformer3DModel.from_pretrained(args.model_dir / "transformer", torch_dtype=torch.bfloat16).to(device).eval()
    sched_cfg = UniPCMultistepScheduler.from_pretrained(args.model_dir / "scheduler").config

    print("\n[1] Dense Baseline (0% skip)...")
    dense_lat, dense_t = run_generation(
        transformer, sched_cfg, pos_emb, neg_emb,
        args.height, args.width, args.frames, args.steps, args.guidance, args.seed, device,
    )
    print(
        f"  Dense -> Denoiser: {dense_t['denoiser_s']:.2f}s | FFN: {dense_t['ffn_s']:.2f}s "
        f"({dense_t['ffn_refresh_ms_per_step']:.0f} ms/step) | Peak VRAM: {dense_t['peak_vram_gb']:.2f} GB"
    )

    variants = [
        ("Delta 70% BF16", DeltaTileFFNConfig(skip_ratio=0.70, cache_dtype="bf16", refresh_interval=args.refresh_interval)),
        ("Delta 80% BF16", DeltaTileFFNConfig(skip_ratio=0.80, cache_dtype="bf16", refresh_interval=args.refresh_interval)),
        ("Delta 85% BF16", DeltaTileFFNConfig(skip_ratio=0.85, cache_dtype="bf16", refresh_interval=args.refresh_interval)),
    ]

    runs = []
    for idx_v, (label, cfg) in enumerate(variants, start=2):
        print(f"\n[{idx_v}] {label}...")
        ctrl = enable_delta_tile_ffn(transformer, config=cfg, grid_thw=grid_thw)
        try:
            sp_lat, sp_t = run_generation(
                transformer, sched_cfg, pos_emb, neg_emb,
                args.height, args.width, args.frames, args.steps, args.guidance, args.seed, device,
                controller=ctrl,
            )
        finally:
            ctrl.restore()
            del ctrl
            gc.collect()
            torch.cuda.empty_cache()

        ffn_sp = dense_t["ffn_s"] / max(sp_t["ffn_s"], 1e-6)
        delta_step_sp = dense_t["ffn_refresh_ms_per_step"] / max(sp_t["ffn_delta_ms_per_step"], 1e-6)
        den_sp = dense_t["denoiser_s"] / max(sp_t["denoiser_s"], 1e-6)
        proj_post_sa = 1.0 / ((1.0 - 0.5155) + 0.5155 * (1.0 / ffn_sp))
        lat_cos = float(F.cosine_similarity(sp_lat.reshape(1, -1), dense_lat.reshape(1, -1)).item())

        print(
            f"  {label} -> FFN: {sp_t['ffn_s']:.2f}s ({ffn_sp:.2f}x overall | {delta_step_sp:.2f}x on delta steps!) | "
            f"Den(proj 90%SA): {proj_post_sa:.2f}x | Cache: {sp_t['cache_gb']:.2f} GB | "
            f"Peak VRAM: {sp_t['peak_vram_gb']:.2f} GB | Latent cos: {lat_cos:.4f}"
        )
        runs.append({
            "label": label,
            "config": cfg.__dict__,
            "latents": sp_lat,
            "timing": sp_t,
            "ffn_speedup": round(ffn_sp, 3),
            "delta_step_speedup": round(delta_step_sp, 3),
            "denoiser_speedup_dense_sa": round(den_sp, 3),
            "denoiser_speedup_proj_90sa": round(proj_post_sa, 3),
            "latent_cosine": round(lat_cos, 4),
        })

    # Offload transformer before FP32 VAE decode
    transformer.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    print("\nDecoding latents with AutoencoderKLWan (FP32, tiled)...")
    vae = AutoencoderKLWan.from_pretrained(args.model_dir / "vae", torch_dtype=torch.float32)
    t_vae = time.perf_counter()
    dense_frames = decode_wan_latents(vae, dense_lat, device)
    vae_s = time.perf_counter() - t_vae
    save_video_mp4(dense_frames, args.out_dir / f"dense_p{args.prompt_idx}.mp4")

    vis_variants = []
    out_summary = {
        "prompt": prompt,
        "video_shape": [args.width, args.height, args.frames],
        "steps": args.steps,
        "refresh_interval": args.refresh_interval,
        "cache_comparison_cfg_b2": cm_stats,
        "dense": {**dense_t, "vae_decode_s": round(vae_s, 2)},
        "variants": [],
    }
    print("\n" + "=" * 105)
    print(f"END-TO-END RESULTS (Wan 2.1-1.3B, {args.width}x{args.height}, {args.frames}f, {args.steps} steps, R={args.refresh_interval})")
    print("=" * 105)
    for run in runs:
        sp_frames = decode_wan_latents(vae, run["latents"], device)
        psnr = compute_psnr_db(sp_frames, dense_frames)
        ssim = compute_ssim(sp_frames.to(device), dense_frames.to(device))
        torch.cuda.empty_cache()

        slug = run["label"].lower().replace(" ", "_").replace("%", "pct").replace("(", "").replace(")", "").replace("=", "")
        save_video_mp4(sp_frames, args.out_dir / f"{slug}_p{args.prompt_idx}.mp4")
        vis_variants.append((run["label"], sp_frames, psnr, ssim))

        print(
            f"  {run['label']:22s} | FFN: {run['ffn_speedup']:.2f}x (delta {run['delta_step_speedup']:.2f}x) | "
            f"Den(proj 90%SA): {run['denoiser_speedup_proj_90sa']:.2f}x | Cache: {run['timing']['cache_gb']:.2f} GB | "
            f"LatCos: {run['latent_cosine']:.4f} | PSNR: {psnr:5.2f} dB | SSIM: {ssim:.4f}"
        )
        out_summary["variants"].append({
            "label": run["label"],
            "timing": run["timing"],
            "ffn_speedup": run["ffn_speedup"],
            "delta_step_speedup": run["delta_step_speedup"],
            "denoiser_speedup_dense_sa": run["denoiser_speedup_dense_sa"],
            "denoiser_speedup_proj_90sa": run["denoiser_speedup_proj_90sa"],
            "latent_cosine": run["latent_cosine"],
            "psnr_db": round(psnr, 2),
            "ssim": round(ssim, 4),
        })

    comp_png = args.out_dir / f"comparison_delta_p{args.prompt_idx}.png"
    save_comparison_grid(dense_frames, vis_variants, comp_png, prompt)
    json_path = args.out_dir / f"delta_summary_p{args.prompt_idx}.json"
    json_path.write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\nSaved MP4s, comparison grid ({comp_png}), and JSON ({json_path}).")


if __name__ == "__main__":
    main()
