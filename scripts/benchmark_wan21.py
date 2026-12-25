"""Real Wan 2.1-T2V-1.3B Phase 0 Falsification & End-to-End Video Generation Benchmark.

Uses precomputed prompt embeddings (zero UMT5-XXL VRAM needed!) so the full 30-layer
Wan 2.1-T2V-1.3B BF16 transformer + AutoencoderKLWan run comfortably on an 8 GB GPU.

Workflows:
  1. `--task phase0`: Runs real-model Phase 0 falsification (Stages 1-4) on actual
     Wan 2.1-1.3B FFN activations across the denoising trajectory:
       - True element-level GELU sparsity & negative-lobe statistics
       - Stage 1: Tile Energy Sweep (G=1 global vs 3D grids M~256..2048 vs k-means)
       - Stage 2: Activation Dispersion & Step (tau - 1) Mask Reuse Audit
       - Stage 3: Hybrid Anchor Probe (rho=2%..10%) vs Rank-128 SVD Proxy vs Oracle
       - Stage 4: Raw vs MeanBias vs NormRescale compensation + 30-layer MCKP-DP schedule
  2. `--task generate`: Runs actual end-to-end video generation (Dense cuBLAS vs
     Stateless Zero-Copy Sparse Tile FFN with identical noise seed, prompt embeddings,
     UniPCMultistepScheduler, and CFG), reporting:
       - Exact CUDA-event FFN speedup, Denoiser speedup, and projected post-90%-SA speedup
       - Peak VRAM footprint (0 GB cross-step cache)
       - Frame-by-frame RGB PSNR (dB), SSIM, and latent cosine similarity
       - Saves MP4 videos + side-by-side keyframe comparison PNGs!

Usage:
    python scripts/benchmark_wan21.py --task both --prompt-idx 0 --frames 33 --steps 20
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from sparse_tile_ffn import (
    FFNCalibrator,
    MaskConfig,
    SparseTileFFNConfig,
    TileMaskPredictor,
    build_3d_grid_partition,
    build_global_partition,
    build_kmeans_partition,
    compute_anchor_salience,
    compute_oracle_salience,
    compute_svd_proxy_salience,
    enable_sparse_tile_ffn,
    modeled_speedup,
    probe_overhead_ratio,
    select_hybrid_anchors,
    svd_proxy_overhead_ratio,
)
from sparse_tile_ffn.kernels import pytorch_indexed_ffn_ref, sparse_tile_ffn_triton
from sparse_tile_ffn.module import ensure_diffusers_torch_compat

ensure_diffusers_torch_compat()
from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel  # noqa: E402


DEFAULT_MODEL_DIR = Path(r"C:\Users\nares\ICML\model\Wan2.1-T2V-1.3B-Diffusers")
DEFAULT_EMBEDS_PATH = Path(r"C:\Users\nares\C2S2\wan21_prompt_embeddings_100.pt")
DEFAULT_PROMPTS_PATH = Path(r"C:\Users\nares\C2S2\prompts_100.json")


def compute_psnr_db(pred: torch.Tensor, ref: torch.Tensor) -> float:
    """PSNR in dB over [0, 1] RGB tensors."""
    mse = float(F.mse_loss(pred.float(), ref.float()).item())
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def compute_ssim(pred: torch.Tensor, ref: torch.Tensor, window_size: int = 11) -> float:
    """Exact Gaussian-windowed SSIM in pure PyTorch over [T, C, H, W] in [0, 1]."""
    assert pred.ndim == 4 and ref.ndim == 4
    c = pred.shape[1]
    device = pred.device
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g1d = torch.exp(-(coords ** 2) / (2.0 * 1.5 * 1.5))
    g1d = g1d / g1d.sum()
    g2d = (g1d[:, None] * g1d[None, :]).view(1, 1, window_size, window_size).expand(c, 1, -1, -1).contiguous()

    p = pred.float()
    r = ref.float()
    pad = window_size // 2
    mu_p = F.conv2d(p, g2d, padding=pad, groups=c)
    mu_r = F.conv2d(r, g2d, padding=pad, groups=c)
    mu_p2, mu_r2, mu_pr = mu_p * mu_p, mu_r * mu_r, mu_p * mu_r
    sig_p2 = F.conv2d(p * p, g2d, padding=pad, groups=c) - mu_p2
    sig_r2 = F.conv2d(r * r, g2d, padding=pad, groups=c) - mu_r2
    sig_pr = F.conv2d(p * r, g2d, padding=pad, groups=c) - mu_pr

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_pr + c1) * (2.0 * sig_pr + c2)) / ((mu_p2 + mu_r2 + c1) * (sig_p2 + sig_r2 + c2))
    return float(ssim_map.mean().item())


def save_video_mp4(frames_tchw: torch.Tensor, out_path: Path, fps: int = 16) -> None:
    """Save [T, 3, H, W] tensor in [0, 1] to MP4 (falls back to GIF if codec unavailable)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = (frames_tchw.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
    try:
        import av

        container = av.open(str(out_path), mode="w")
        stream = container.add_stream("h264", rate=fps)
        stream.width = arr.shape[2]
        stream.height = arr.shape[1]
        stream.pix_fmt = "yuv420p"
        for frame_np in arr:
            vf = av.VideoFrame.from_ndarray(frame_np, format="rgb24")
            for packet in stream.encode(vf):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    except Exception:
        import imageio.v2 as imageio

        gif_path = out_path.with_suffix(".gif")
        imageio.mimsave(str(gif_path), list(arr), fps=fps)


def save_comparison_grid(
    dense_tchw: torch.Tensor,
    sparse_variants: List[Tuple[str, torch.Tensor, float, float]],
    out_path: Path,
    prompt_text: str,
) -> None:
    """Save visual side-by-side comparison PNG of 4 evenly spaced keyframes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    T, _, H, W = dense_tchw.shape
    frame_idxs = sorted({0, T // 3, (2 * T) // 3, T - 1})
    scale = min(1.0, 320.0 / W)
    tw, th = int(W * scale), int(H * scale)

    rows = [("Dense Baseline (0% skip)", dense_tchw, None, None)]
    for label, vid, psnr, ssim in sparse_variants:
        rows.append((label, vid, psnr, ssim))
        # Also include 5x amplified absolute difference row for visual inspection
        diff = (vid - dense_tchw).abs().mul(5.0).clamp(0, 1)
        rows.append((f"  5x |Diff| ({label})", diff, None, None))

    header_h = 36
    row_lbl_h = 22
    pad = 6
    canvas_w = pad + len(frame_idxs) * (tw + pad)
    canvas_h = header_h + len(rows) * (row_lbl_h + th + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"Wan 2.1-1.3B | Prompt: {prompt_text[:95]}", fill=(235, 235, 240))

    y = header_h
    for label, vid, psnr, ssim in rows:
        meta = f"  [PSNR={psnr:.2f} dB, SSIM={ssim:.4f}]" if psnr is not None else ""
        draw.text((pad, y + 3), f"{label}{meta}", fill=(200, 220, 255) if psnr is not None else (210, 210, 210))
        y += row_lbl_h
        for ci, fi in enumerate(frame_idxs):
            img_np = (vid[fi].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            im = Image.fromarray(img_np).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (pad + ci * (tw + pad), y))
        y += th + pad
    canvas.save(out_path)


def load_prompt_embeddings(embeds_path: Path, prompt_idx: int) -> Tuple[str, torch.Tensor, torch.Tensor]:
    """Load precomputed UMT5 embeddings and zero-pad inactive tokens per WanPipeline._get_t5_prompt_embeds."""
    data = torch.load(embeds_path, map_location="cpu", weights_only=False)
    prompt = data["prompts"][prompt_idx]
    pos = data["prompt_embeds"][prompt_idx : prompt_idx + 1].float()
    neg = data["negative_prompt_embeds"][:1].float()
    if "attention_masks" in data:
        pos = pos * data["attention_masks"][prompt_idx : prompt_idx + 1].unsqueeze(-1).float()
    if "negative_attention_mask" in data:
        neg = neg * data["negative_attention_mask"][:1].unsqueeze(-1).float()
    return prompt, pos.to(torch.bfloat16).contiguous(), neg.to(torch.bfloat16).contiguous()


@torch.no_grad()
def decode_wan_latents(
    vae: AutoencoderKLWan,
    latents: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Decode Wan latents [1, 16, T_lat, H_lat, W_lat] -> RGB frames [T, 3, H, W] in [0, 1] (FP32 VAE)."""
    vae.to(device=device)
    vae.enable_tiling()
    latents_mean = (
        torch.tensor(vae.config.latents_mean, device=device, dtype=vae.dtype)
        .view(1, vae.config.z_dim, 1, 1, 1)
    )
    latents_std = (
        1.0
        / torch.tensor(vae.config.latents_std, device=device, dtype=vae.dtype)
        .view(1, vae.config.z_dim, 1, 1, 1)
    )
    lat = latents.to(device=device, dtype=vae.dtype) / latents_std + latents_mean
    video = vae.decode(lat, return_dict=False)[0]  # [1, 3, T, H, W] in [-1, 1]
    frames = ((video[0].float().clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 0, 2, 3).contiguous()  # [T, 3, H, W]
    vae.to("cpu")
    torch.cuda.empty_cache()
    return frames.cpu()


@torch.no_grad()
def run_real_wan_phase0(
    transformer: WanTransformer3DModel,
    scheduler: UniPCMultistepScheduler,
    pos_emb: torch.Tensor,
    neg_emb: torch.Tensor,
    height: int,
    width: int,
    num_frames: int,
    num_steps: int,
    guidance_scale: float,
    seed: int,
    device: torch.device,
) -> dict:
    """Real-Model Phase 0 Falsification Audit on actual Wan 2.1-1.3B FFN activations."""
    print("\n" + "=" * 98)
    print("REAL WAN 2.1-T2V-1.3B PHASE 0 FALSIFICATION AUDIT (STAGES 1-4 ON LIVE ACTIVATIONS)")
    print("=" * 98)

    t_lat = (num_frames - 1) // 4 + 1
    h_lat = height // 8
    w_lat = width // 8
    grid_thw = (t_lat, h_lat // 2, w_lat // 2)  # patch_size = [1, 2, 2]
    N = grid_thw[0] * grid_thw[1] * grid_thw[2]
    print(f"Video: {width}x{height}, {num_frames}f -> latent {(t_lat, h_lat, w_lat)} -> tokens {grid_thw} (N={N})")

    # Build candidate partitions once
    part_g1 = build_global_partition(N, device=device)
    part_256 = build_3d_grid_partition(grid_thw, target_tile_size=256, device=device)
    part_512 = build_3d_grid_partition(grid_thw, target_tile_size=512, device=device)
    part_1024 = build_3d_grid_partition(grid_thw, target_tile_size=1024, device=device)
    part_2048 = build_3d_grid_partition(grid_thw, target_tile_size=2048, device=device)
    print(
        f"3D Grid tiles: M~256(G={part_256.num_tiles}, min={part_256.min_tile_size}), "
        f"M~512(G={part_512.num_tiles}, min={part_512.min_tile_size}), "
        f"M~1024(G={part_1024.num_tiles}, min={part_1024.min_tile_size}), "
        f"M~2048(G={part_2048.num_tiles}, min={part_2048.min_tile_size})"
    )

    # Probe representative layers (early, early-mid, mid, late-mid, late) + calibrate all 30 layers
    probe_layers = [0, 5, 10, 15, 20, 25, 29]
    num_layers = len(transformer.blocks)
    d_ffn = transformer.blocks[0].ffn.net[0].proj.weight.shape[0]
    d_model = transformer.blocks[0].ffn.net[0].proj.weight.shape[1]

    # Run a clean dense denoising trajectory, capturing FFN inputs at 5 evenly spaced steps
    capture_steps = sorted({0, num_steps // 4, num_steps // 2, (3 * num_steps) // 4, num_steps - 1})
    # Also capture consecutive step pair (mid-1, mid) for exact Stage 2 reuse audit
    mid_step = num_steps // 2
    reuse_prev_step = max(0, mid_step - 1)
    all_watch_steps = set(capture_steps) | {reuse_prev_step}

    scheduler = UniPCMultistepScheduler.from_config(scheduler.config)
    scheduler.set_timesteps(num_steps, device=device)
    scheduler.set_begin_index(0)
    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)

    pos_g = pos_emb.to(device)
    neg_g = neg_emb.to(device)

    # Accumulators
    elem_sparsity_vals: List[float] = []
    neg_lobe_vals: List[float] = []
    stage1_accum: Dict[str, Dict[float, List[float]]] = {
        k: {0.50: [], 0.60: [], 0.65: [], 0.70: []}
        for k in ("Global (G=1)", "3D Grid M~256", "3D Grid M~512", "3D Grid M~1024", "3D Grid M~2048", "k-Means G=16")
    }
    stage2_step_l2: Dict[int, List[float]] = {s: [] for s in capture_steps}
    prev_step_masks: Dict[int, torch.Tensor] = {}
    reuse_recalls: List[float] = []
    reuse_jaccards: List[float] = []
    stage3_recalls: Dict[str, List[float]] = {k: [] for k in ("anchor_2%", "anchor_3%", "anchor_5%", "anchor_10%", "svd_r128")}
    stage4_comp: Dict[str, List[float]] = {k: [] for k in ("raw_zero", "mean_bias", "norm_rescale", "both")}
    calibrator = FFNCalibrator(
        num_layers=num_layers,
        d_ffn=d_ffn,
        num_time_bins=len(capture_steps),
        candidate_widths=[2176, 2688, 3200, 3584, 4096, 4480, 5376, 6272, 7168],
    )

    # Precompute rank-128 SVD on CPU for probe layers (only 7 layers -> ~1.5s)
    svd_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for l_idx in probe_layers:
        wu = transformer.blocks[l_idx].ffn.net[0].proj.weight.float().T  # [D, F]
        u, s, vh = torch.linalg.svd(wu, full_matrices=False)
        svd_cache[l_idx] = (
            (u[:, :128] * s[:128].unsqueeze(0)).to(torch.bfloat16).cpu(),
            vh[:128].T.to(torch.bfloat16).cpu(),
        )

    current_step_box = {"step": 0, "is_cond": True}

    def _make_hook(l_idx: int):
        blk = transformer.blocks[l_idx]

        def _hook(_mod, inputs, output):
            if not current_step_box["is_cond"]:
                return
            st = current_step_box["step"]
            if st not in all_watch_steps:
                return

            x_in = inputs[0][0]  # [N, D] BF16
            y_dense = output[0]  # [N, D] BF16
            wu = blk.ffn.net[0].proj.weight
            b1 = blk.ffn.net[0].proj.bias
            wd_fd = blk.ffn.net[2].weight.detach().T.contiguous()
            b2 = blk.ffn.net[2].bias
            w_norms = torch.linalg.vector_norm(wd_fd.float(), dim=-1)
            y_norm = y_dense.float().norm().clamp_min(1e-8)

            # Observe ALL 30 layers at capture steps for true 30-layer MCKP-DP calibration!
            if st in capture_steps:
                b_idx = capture_steps.index(st)
                x_perm = x_in[part_512.perm_idx.long()]
                z_perm = F.gelu(F.linear(x_perm, wu, b1), approximate="tanh")
                calibrator.observe_ffn(l_idx, b_idx, z_perm, wd_fd, tile_offsets=part_512.tile_offsets)
                del z_perm

            if l_idx not in probe_layers:
                return

            # Compute exact oracle salience on M~512
            x_perm512 = x_in[part_512.perm_idx.long()]
            sal512 = compute_oracle_salience(x_perm512, part_512, wu, b1, w_norms)
            k_act_60 = max(128, int(round(0.40 * d_ffn / 128)) * 128)  # 3584
            k_act_70 = max(128, int(round(0.30 * d_ffn / 128)) * 128)  # 2688
            idx70 = torch.topk(sal512, k=k_act_70, dim=-1).indices.to(torch.int32).contiguous()

            # Stage 2: save prev step mask or evaluate step(tau-1) reuse recall
            if st == reuse_prev_step:
                prev_step_masks[l_idx] = idx70.cpu()
            if st == mid_step and l_idx in prev_step_masks:
                prev_idx = prev_step_masks[l_idx].to(device)
                e_opt = torch.gather(sal512 ** 2, -1, idx70.long()).sum()
                e_prv = torch.gather(sal512 ** 2, -1, prev_idx.long()).sum()
                reuse_recalls.append(float((e_prv / e_opt.clamp_min(1e-8)).item()))
                jacs = [
                    len(set(idx70[g].tolist()) & set(prev_idx[g].tolist()))
                    / len(set(idx70[g].tolist()) | set(prev_idx[g].tolist()))
                    for g in range(part_512.num_tiles)
                ]
                reuse_jaccards.append(sum(jacs) / len(jacs))

            if st in capture_steps:
                # Stage 2 per-step L2 error curve at 60% skip (realistic) and 70% skip
                y_sp70 = sparse_tile_ffn_triton(
                    x_in, wu.contiguous(), b1, wd_fd, b2, idx70, part_512.tile_offsets,
                    part_512.max_tile_size, perm_idx=part_512.perm_idx,
                )
                stage2_step_l2[st].append(float((y_sp70.float() - y_dense.float()).norm() / y_norm))

            # Full Stage 1, 3, 4 deep dive at the midpoint denoising step
            if st == mid_step:
                z_all = F.gelu(F.linear(x_in, wu, b1), approximate="tanh")
                elem_sparsity_vals.append(float((z_all.abs() < 0.05).float().mean().item()))
                neg_lobe_vals.append(float((z_all < -0.01).float().mean().item()))
                del z_all

                # Stage 1: Partition x Skip sweep
                km16 = build_kmeans_partition(x_in, num_tiles=16, num_iters=6)
                for pname, part in [
                    ("Global (G=1)", part_g1),
                    ("3D Grid M~256", part_256),
                    ("3D Grid M~512", part_512),
                    ("3D Grid M~1024", part_1024),
                    ("3D Grid M~2048", part_2048),
                    ("k-Means G=16", km16),
                ]:
                    sal = sal512 if part is part_512 else compute_oracle_salience(x_in[part.perm_idx.long()], part, wu, b1, w_norms)
                    for sr in (0.50, 0.60, 0.65, 0.70):
                        ka = max(128, int(round((1.0 - sr) * d_ffn / 128)) * 128)
                        idx = torch.topk(sal, k=ka, dim=-1).indices.to(torch.int32).contiguous()
                        ysp = sparse_tile_ffn_triton(
                            x_in, wu.contiguous(), b1, wd_fd, b2, idx, part.tile_offsets,
                            part.max_tile_size, perm_idx=part.perm_idx,
                        )
                        stage1_accum[pname][sr].append(float((ysp.float() - y_dense.float()).norm() / y_norm))

                # Stage 3: Hybrid Anchor Probe vs Rank-128 SVD Proxy at 70% skip
                opt_e = float(torch.gather(sal512 ** 2, -1, idx70.long()).sum().item())
                for rho, key in [(0.02, "anchor_2%"), (0.03, "anchor_3%"), (0.05, "anchor_5%"), (0.10, "anchor_10%")]:
                    ax, atids = select_hybrid_anchors(x_in, part_512, anchor_ratio=rho, strided_fraction=0.75, x_is_permuted=False)
                    psal = compute_anchor_salience(ax, atids, part_512.num_tiles, wu, b1, w_norms)
                    pidx = torch.topk(psal, k=k_act_70, dim=-1).indices
                    rec = float(torch.gather(sal512 ** 2, -1, pidx).sum().item() / max(opt_e, 1e-8))
                    stage3_recalls[key].append(rec)

                u_d, v_d = svd_cache[l_idx][0].to(device), svd_cache[l_idx][1].to(device)
                svd_sal = compute_svd_proxy_salience(x_perm512, part_512, u_d, v_d, b1, w_norms)
                svd_idx = torch.topk(svd_sal, k=k_act_70, dim=-1).indices
                stage3_recalls["svd_r128"].append(
                    float(torch.gather(sal512 ** 2, -1, svd_idx).sum().item() / max(opt_e, 1e-8))
                )
                del u_d, v_d

                # Stage 4: Raw vs MeanBias vs NormRescale at 60% skip with 4% anchor probing
                mu_l = calibrator.finalize_layer(l_idx).mean_activation.to(device)
                for cname, use_b, use_n in [
                    ("raw_zero", False, False),
                    ("mean_bias", True, False),
                    ("norm_rescale", False, True),
                    ("both", True, True),
                ]:
                    pred_eng = TileMaskPredictor(
                        MaskConfig(
                            skip_ratio=0.60, hot_core_ratio=0.0, anchor_ratio=0.04,
                            enable_mean_bias_comp=use_b, enable_norm_rescale=use_n,
                        ),
                        d_ffn=d_ffn,
                    )
                    pr = pred_eng.predict(
                        x_in, part_512, wu, b1, w_norms, w_down_fd=wd_fd,
                        mean_activation=mu_l, override_k_act=k_act_60, x_is_permuted=False,
                    )
                    ysp = sparse_tile_ffn_triton(
                        x_in, wu.contiguous(), b1, wd_fd, b2, pr.active_idx, part_512.tile_offsets,
                        part_512.max_tile_size, norm_scale=pr.norm_scale, delta_b2=pr.delta_b2,
                        perm_idx=part_512.perm_idx,
                    )
                    stage4_comp[cname].append(float((ysp.float() - y_dense.float()).norm() / y_norm))

        return _hook

    handles = [blk.ffn.register_forward_hook(_make_hook(i)) for i, blk in enumerate(transformer.blocks)]
    t0 = time.perf_counter()
    try:
        for step_idx, t in enumerate(scheduler.timesteps):
            current_step_box["step"] = step_idx
            t_in = t.expand(1)
            lat_bf16 = latents.to(torch.bfloat16)

            current_step_box["is_cond"] = True
            noise_cond = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=pos_g, return_dict=False)[0]

            current_step_box["is_cond"] = False
            noise_uncond = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=neg_g, return_dict=False)[0]

            noise_pred = noise_uncond.float() + guidance_scale * (noise_cond.float() - noise_uncond.float())
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
    finally:
        for h in handles:
            h.remove()
    elapsed = time.perf_counter() - t0
    print(f"Finished real-model activation audit over {num_steps} steps in {elapsed:.1f}s")

    mean_elem_sp = sum(elem_sparsity_vals) / max(1, len(elem_sparsity_vals))
    mean_neg_lobe = sum(neg_lobe_vals) / max(1, len(neg_lobe_vals))
    print(f"Real Wan 2.1-1.3B GELU stats (mid-step, 7 layers): |Z|<0.05 = {mean_elem_sp*100:.1f}% | Z<-0.01 (neg lobe) = {mean_neg_lobe*100:.1f}%")

    print("\n--- REAL STAGE 1: Tile Energy Sweep (Mean Relative L2 Error across 7 Layers) ---")
    print(f"  {'Partition':18s} | {'50% skip':>9s} | {'60% skip':>9s} | {'65% skip':>9s} | {'70% skip':>9s}")
    s1_summary = {}
    for pname, d_map in stage1_accum.items():
        row = {f"{int(sr*100)}%": round(sum(vals) / max(1, len(vals)), 4) for sr, vals in d_map.items()}
        s1_summary[pname] = row
        print(
            f"  {pname:18s} | {row['50%']*100:8.2f}% | {row['60%']*100:8.2f}% | "
            f"{row['65%']*100:8.2f}% | {row['70%']*100:8.2f}%"
        )

    print("\n--- REAL STAGE 2: Activation Dispersion & Step (tau-1) Mask Reuse (70% skip, M~512) ---")
    for st in capture_steps:
        vals = stage2_step_l2[st]
        print(f"  step {st:2d}/{num_steps-1}: mean L2 err = {(sum(vals)/max(1,len(vals)))*100:5.2f}%")
    mean_rec = sum(reuse_recalls) / max(1, len(reuse_recalls))
    mean_jac = sum(reuse_jaccards) / max(1, len(reuse_jaccards))
    print(f"  Step ({reuse_prev_step} -> {mid_step}) mask reuse: Energy Recall = {mean_rec*100:.2f}% | Jaccard = {mean_jac:.3f}")

    print("\n--- REAL STAGE 3: Hybrid Anchor Probing vs Rank-128 SVD Proxy (70% skip, M~512) ---")
    s3_summary = {}
    for key, vals in stage3_recalls.items():
        m = sum(vals) / max(1, len(vals))
        s3_summary[key] = round(m, 4)
        ov = svd_proxy_overhead_ratio(128, d_model, d_ffn) * 100 if key == "svd_r128" else probe_overhead_ratio(float(key.split("_")[1].rstrip("%")) / 100.0) * 100
        print(f"  {key:14s} | Oracle Energy Recall = {m*100:6.2f}% | FLOP Overhead = {ov:4.2f}%")

    print("\n--- REAL STAGE 4: Compensation Comparison (60% skip, 4% Anchor) & 30-Layer MCKP-DP ---")
    s4_summary = {}
    for cname, vals in stage4_comp.items():
        m = sum(vals) / max(1, len(vals))
        s4_summary[cname] = round(m, 4)
        print(f"  {cname:14s} | Mean Relative L2 Error = {m*100:5.2f}%")

    sched60 = calibrator.build_mckp_schedule(target_skip_ratio=0.60, alignment=128)
    print(
        f"  30-Layer x {len(capture_steps)}-Bin MCKP-DP (target 60% skip -> actual {sched60.mean_skip_ratio*100:.1f}%): "
        f"Total distortion {sched60.total_distortion:.3f} vs Uniform {sched60.uniform_distortion:.3f} "
        f"({(1.0 - sched60.total_distortion / max(sched60.uniform_distortion, 1e-8))*100:+.1f}%)"
    )
    print(f"  MCKP-DP per-time-bin mean active width: {[round(float(sched60.widths[:, b].float().mean().item())) for b in range(len(capture_steps))]}")

    cal_stats = {i: calibrator.finalize_layer(i) for i in range(num_layers)}
    return {
        "video_shape": [width, height, num_frames],
        "grid_thw": list(grid_thw),
        "num_tokens": N,
        "elem_gelu_near_zero": round(mean_elem_sp, 4),
        "neg_lobe_fraction": round(mean_neg_lobe, 4),
        "stage1": s1_summary,
        "stage2": {
            "step_l2": {str(st): round(sum(v) / max(1, len(v)), 4) for st, v in stage2_step_l2.items()},
            "reuse_energy_recall": round(mean_rec, 4),
            "reuse_jaccard": round(mean_jac, 4),
        },
        "stage3": s3_summary,
        "stage4_comp_60pct": s4_summary,
        "mckp60_distortion": round(sched60.total_distortion, 4),
        "mckp60_uniform_distortion": round(sched60.uniform_distortion, 4),
        "mckp60_bin_mean_widths": [round(float(sched60.widths[:, b].float().mean().item())) for b in range(len(capture_steps))],
        "_calibrations": cal_stats,
        "_mckp_calibrator": calibrator,
    }


@torch.no_grad()
def run_timed_generation(
    transformer: WanTransformer3DModel,
    scheduler: UniPCMultistepScheduler,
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
    """Run full Wan 2.1-1.3B denoising loop with exact CUDA-event FFN & denoiser timing."""
    t_lat = (num_frames - 1) // 4 + 1
    h_lat = height // 8
    w_lat = width // 8

    scheduler = UniPCMultistepScheduler.from_config(scheduler.config)
    scheduler.set_timesteps(num_steps, device=device)
    scheduler.set_begin_index(0)
    gen = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)

    pos_g = pos_emb.to(device)
    neg_g = neg_emb.to(device)

    # Instrument exact per-FFN CUDA event timing across all 30 blocks
    ffn_events: List[Tuple[torch.cuda.Event, torch.cuda.Event]] = []
    pre_handles = []
    post_handles = []
    active_ev: Dict[int, torch.cuda.Event] = {}

    for i, blk in enumerate(transformer.blocks):
        def _pre(_m, _inp, idx=i):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            active_ev[idx] = ev

        def _post(_m, _inp, _out, idx=i):
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_end.record()
            ffn_events.append((active_ev[idx], ev_end))

        pre_handles.append(blk.ffn.register_forward_pre_hook(_pre))
        post_handles.append(blk.ffn.register_forward_hook(_post))

    # 1-step warmup (excludes Triton JIT autotuning from timed run!)
    if controller is not None:
        controller.set_step(0, num_steps, t_frac=1.0)
        controller.set_cfg_role("cond")
    _ = transformer(hidden_states=latents.to(torch.bfloat16), timestep=scheduler.timesteps[0].expand(1), encoder_hidden_states=pos_g, return_dict=False)[0]
    if controller is not None:
        controller.set_cfg_role("uncond")
    _ = transformer(hidden_states=latents.to(torch.bfloat16), timestep=scheduler.timesteps[0].expand(1), encoder_hidden_states=neg_g, return_dict=False)[0]
    if controller is not None:
        controller.set_cfg_role(None)
        controller.flush_caches()
    torch.cuda.synchronize()
    ffn_events.clear()
    torch.cuda.reset_peak_memory_stats(device)

    ev_total_start = torch.cuda.Event(enable_timing=True)
    ev_total_end = torch.cuda.Event(enable_timing=True)
    ev_total_start.record()

    try:
        for step_idx, t in enumerate(scheduler.timesteps):
            t_frac = float(t.item()) / 1000.0
            t_in = t.expand(1)
            lat_bf16 = latents.to(torch.bfloat16)

            if controller is not None:
                controller.set_step(step_idx, num_steps, t_frac=t_frac)
                controller.set_cfg_role("cond")
            noise_cond = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=pos_g, return_dict=False)[0]

            if controller is not None:
                controller.set_cfg_role("uncond")
            noise_uncond = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=neg_g, return_dict=False)[0]

            noise_pred = noise_uncond.float() + guidance_scale * (noise_cond.float() - noise_uncond.float())
            latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
    finally:
        if controller is not None:
            controller.set_cfg_role(None)
        for h in pre_handles + post_handles:
            h.remove()

    ev_total_end.record()
    torch.cuda.synchronize()

    total_den_ms = ev_total_start.elapsed_time(ev_total_end)
    total_ffn_ms = sum(s.elapsed_time(e) for s, e in ffn_events)
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / 1e9

    return latents.cpu(), {
        "denoiser_s": total_den_ms / 1000.0,
        "ffn_s": total_ffn_ms / 1000.0,
        "non_ffn_s": (total_den_ms - total_ffn_ms) / 1000.0,
        "ffn_wall_share": total_ffn_ms / max(total_den_ms, 1e-6),
        "ms_per_step": total_den_ms / num_steps,
        "peak_vram_gb": peak_vram_gb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Wan 2.1-1.3B Phase 0 & Generation Benchmark")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--embeds", type=Path, default=DEFAULT_EMBEDS_PATH)
    parser.add_argument("--task", choices=["phase0", "generate", "both"], default="both")
    parser.add_argument("--prompt-idx", type=int, default=0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frames", type=int, default=33)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-ratios", type=float, nargs="+", default=[0.50, 0.65])
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "wan21_bench")
    args = parser.parse_args()

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    prompt, pos_emb, neg_emb = load_prompt_embeddings(args.embeds, args.prompt_idx)
    print(f"Loaded precomputed prompt #{args.prompt_idx}: {prompt!r}")
    print(f"Loading WanTransformer3DModel (BF16) from {args.model_dir} ...")

    t_load = time.perf_counter()
    transformer = WanTransformer3DModel.from_pretrained(
        args.model_dir / "transformer", torch_dtype=torch.bfloat16
    ).to(device)
    transformer.eval()
    scheduler = UniPCMultistepScheduler.from_pretrained(args.model_dir / "scheduler")
    print(
        f"Loaded transformer in {time.perf_counter() - t_load:.1f}s | "
        f"VRAM allocated: {torch.cuda.memory_allocated(device)/1e9:.2f} GB"
    )

    summary: Dict[str, object] = {
        "model_dir": str(args.model_dir),
        "prompt_idx": args.prompt_idx,
        "prompt": prompt,
        "height": args.height,
        "width": args.width,
        "frames": args.frames,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed": args.seed,
    }

    calibrations = None
    mckp_calibrator = None
    if args.task in ("phase0", "both"):
        p0 = run_real_wan_phase0(
            transformer, scheduler, pos_emb, neg_emb,
            args.height, args.width, args.frames, args.steps, args.guidance, args.seed, device,
        )
        calibrations = p0.pop("_calibrations")
        mckp_calibrator = p0.pop("_mckp_calibrator")
        summary["phase0_real"] = p0

    if args.task in ("generate", "both"):
        print("\n" + "=" * 98)
        print("ACTUAL END-TO-END WAN 2.1-T2V-1.3B VIDEO GENERATION BENCHMARK")
        print("=" * 98)
        t_lat = (args.frames - 1) // 4 + 1
        grid_thw = (t_lat, args.height // 16, args.width // 16)

        # 1. Dense Baseline
        print("\n[1] Running Dense Baseline (cuBLAS FFN, 0% skip)...")
        dense_latents, dense_timing = run_timed_generation(
            transformer, scheduler, pos_emb, neg_emb,
            args.height, args.width, args.frames, args.steps, args.guidance, args.seed, device,
            controller=None,
        )
        print(
            f"  Dense -> Denoiser: {dense_timing['denoiser_s']:.2f}s ({dense_timing['ms_per_step']:.0f} ms/step) | "
            f"FFN: {dense_timing['ffn_s']:.2f}s ({dense_timing['ffn_wall_share']*100:.1f}% of denoiser) | "
            f"Peak VRAM: {dense_timing['peak_vram_gb']:.2f} GB"
        )

        # 2. Sparse Tile FFN variants (permute hot core once up-front so every variant shares permuted calibration)
        from sparse_tile_ffn import CalibrationStats, permute_ffn_hot_core_

        permuted_cals = None
        if calibrations is not None:
            permuted_cals = {}
            for l_idx, blk in enumerate(transformer.blocks):
                cal = calibrations[l_idx]
                perm = permute_ffn_hot_core_(blk.ffn.net[0].proj, blk.ffn.net[2], cal.hot_core_order)
                id_order = torch.arange(cal.mean_activation.numel(), dtype=torch.long)
                permuted_cals[l_idx] = CalibrationStats(
                    w_down_norms=cal.w_down_norms[perm.cpu()],
                    mean_salience=cal.mean_salience[perm.cpu()],
                    mean_activation=cal.mean_activation[perm.cpu()],
                    hot_core_order=id_order,
                    num_samples=cal.num_samples,
                )

        sparse_runs = []
        for idx_s, sr in enumerate(args.skip_ratios):
            use_mckp = mckp_calibrator is not None
            sched = mckp_calibrator.build_mckp_schedule(target_skip_ratio=sr, alignment=128) if use_mckp else None
            use_bias_comp = permuted_cals is not None
            tag_mode = "MCKP+MeanBias" if (use_mckp and use_bias_comp) else "Uniform"
            label = f"Sparse {int(sr*100)}% ({tag_mode})"
            print(f"\n[{idx_s + 2}] Running {label} (Zero-Copy Triton, CFG-Aligned, M~{args.tile_size})...")

            cfg = SparseTileFFNConfig(
                skip_ratio=sr,
                tile_size=args.tile_size,
                hot_core_ratio=0.05 if permuted_cals is not None else 0.0,
                anchor_ratio=0.04,
                cfg_aligned=True,
                enable_norm_rescale=False,
                enable_mean_bias_comp=use_bias_comp,
                use_triton=True,
            )
            ctrl = enable_sparse_tile_ffn(
                transformer,
                config=cfg,
                grid_thw=grid_thw,
                calibrations=permuted_cals,
                mckp_schedule=sched,
            )
            try:
                sp_latents, sp_timing = run_timed_generation(
                    transformer, scheduler, pos_emb, neg_emb,
                    args.height, args.width, args.frames, args.steps, args.guidance, args.seed, device,
                    controller=ctrl,
                )
            finally:
                ctrl.restore()
                torch.cuda.empty_cache()

            ffn_sp = dense_timing["ffn_s"] / max(sp_timing["ffn_s"], 1e-6)
            den_sp = dense_timing["denoiser_s"] / max(sp_timing["denoiser_s"], 1e-6)
            # Project post-90%-sparse-attention denoiser speedup using measured real FFN speedup & Wan 2.1-1.3B's 51.55% post-SA FFN share
            proj_post_sa = 1.0 / ((1.0 - 0.5155) + 0.5155 * (1.0 / ffn_sp))
            lat_cos = float(F.cosine_similarity(sp_latents.reshape(1, -1), dense_latents.reshape(1, -1)).item())

            print(
                f"  {label} -> Denoiser: {sp_timing['denoiser_s']:.2f}s ({den_sp:.2f}x dense-SA | {proj_post_sa:.2f}x proj post-90%SA) | "
                f"FFN: {sp_timing['ffn_s']:.2f}s ({ffn_sp:.2f}x real FFN speedup!) | "
                f"Peak VRAM: {sp_timing['peak_vram_gb']:.2f} GB | Latent cos: {lat_cos:.4f}"
            )
            sparse_runs.append({
                "label": label,
                "skip_ratio": sr,
                "latents": sp_latents,
                "timing": sp_timing,
                "ffn_speedup": round(ffn_sp, 3),
                "denoiser_speedup_dense_sa": round(den_sp, 3),
                "denoiser_speedup_proj_90sa": round(proj_post_sa, 3),
                "latent_cosine": round(lat_cos, 4),
            })

        # Offload transformer to CPU before VAE decoding to stay safely under 8 GB VRAM
        transformer.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        print("\nDecoding latents with AutoencoderKLWan (FP32, tiled)...")
        vae = AutoencoderKLWan.from_pretrained(args.model_dir / "vae", torch_dtype=torch.float32)
        t_vae0 = time.perf_counter()
        dense_frames = decode_wan_latents(vae, dense_latents, device)
        vae_s = time.perf_counter() - t_vae0
        save_video_mp4(dense_frames, args.out_dir / f"dense_p{args.prompt_idx}.mp4")

        gen_results = {
            "dense": {**dense_timing, "vae_decode_s": round(vae_s, 2)},
            "sparse": [],
        }
        vis_variants = []
        print("\n--- END-TO-END RGB VIDEO QUALITY & SPEEDUP SUMMARY ---")
        print(f"  VAE decode time: {vae_s:.2f}s | Dense E2E: {dense_timing['denoiser_s'] + vae_s:.2f}s")
        for run in sparse_runs:
            sp_frames = decode_wan_latents(vae, run["latents"], device)
            psnr = compute_psnr_db(sp_frames, dense_frames)
            ssim = compute_ssim(sp_frames.to(device), dense_frames.to(device))
            torch.cuda.empty_cache()

            tag = f"sparse_{int(run['skip_ratio']*100)}_p{args.prompt_idx}"
            save_video_mp4(sp_frames, args.out_dir / f"{tag}.mp4")
            vis_variants.append((run["label"], sp_frames, psnr, ssim))

            e2e_sp = (dense_timing["denoiser_s"] + vae_s) / (run["timing"]["denoiser_s"] + vae_s)
            print(
                f"  {run['label']:32s} | FFN: {run['ffn_speedup']:.2f}x | "
                f"Den(dense-SA): {run['denoiser_speedup_dense_sa']:.2f}x | "
                f"Den(proj 90%SA): {run['denoiser_speedup_proj_90sa']:.2f}x | "
                f"E2E: {e2e_sp:.2f}x | PSNR: {psnr:5.2f} dB | SSIM: {ssim:.4f}"
            )
            gen_results["sparse"].append({
                "label": run["label"],
                "skip_ratio": run["skip_ratio"],
                "timing": run["timing"],
                "ffn_speedup": run["ffn_speedup"],
                "denoiser_speedup_dense_sa": run["denoiser_speedup_dense_sa"],
                "denoiser_speedup_proj_90sa": run["denoiser_speedup_proj_90sa"],
                "e2e_speedup_dense_sa": round(e2e_sp, 3),
                "latent_cosine": run["latent_cosine"],
                "psnr_db": round(psnr, 2),
                "ssim": round(ssim, 4),
            })

        comp_png = args.out_dir / f"comparison_p{args.prompt_idx}.png"
        save_comparison_grid(dense_frames, vis_variants, comp_png, prompt)
        print(f"\nSaved MP4 videos and side-by-side keyframe grid to: {args.out_dir}")
        summary["generation_benchmark"] = gen_results

    out_json = args.out_dir / f"wan21_summary_p{args.prompt_idx}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved JSON summary to: {out_json}")


if __name__ == "__main__":
    main()
