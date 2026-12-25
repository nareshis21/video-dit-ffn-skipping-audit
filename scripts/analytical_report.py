"""Reproduce every audited table & hardware constraint from
`Video DiT FFN Skipping Feasibility.md`.

Run with:
    python scripts/analytical_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sparse_tile_ffn import (
    GPU_SPECS,
    MODEL_SPECS,
    chipmunk_cache_gb,
    compute_dit_flops,
    grouped_mm_traffic_gb,
    modeled_speedup,
    probe_overhead_ratio,
    roofline_min_tile_size,
    svd_proxy_overhead_ratio,
)


def main() -> None:
    print("=" * 96)
    print("1. POST-SPARSE-ATTENTION FLOP BREAKDOWN & MODELED H100 DENOISER SPEEDUP (70% FFN SKIP)")
    print("=" * 96)
    hdr = f"{'Model':36s} | {'Sparse TF':>9s} | {'FFN %':>6s} | {'NonMLP%':>7s} | {'Cons.':>6s} | {'Opt.':>6s} | {'Ideal':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for key, spec in MODEL_SPECS.items():
        fl = compute_dit_flops(spec)
        # Conservative: eta_sparse=0.55, probe+nonGEMM=0.05; Optimistic: eta_sparse=0.65, overhead=0.03
        cons = modeled_speedup(fl["ffn_share"], skip_ratio=0.70, eta_dense=0.75, eta_sparse=0.55, rho_probe=0.025, gamma_non_gemm=0.025)
        opt = modeled_speedup(fl["ffn_share"], skip_ratio=0.70, eta_dense=0.75, eta_sparse=0.65, rho_probe=0.015, gamma_non_gemm=0.015)
        print(
            f"{spec.name:36s} | {fl['total_sparse_tflops']:9.2f} | {fl['ffn_share']*100:5.2f}% | "
            f"{fl['non_mlp_proj_ca_share']*100:6.2f}% | {cons['denoiser_speedup']:5.2f}x | "
            f"{opt['denoiser_speedup']:5.2f}x | {opt['ideal_denoiser_speedup']:5.2f}x"
        )

    print("\n" + "=" * 96)
    print("2. CHIPMUNK CROSS-STEP ACTIVATION CACHE WALL (BF16 GB) VS STATELESS (0.0 GB)")
    print("=" * 96)
    for key in ("wan2.1_1.3b_480p", "wan2.1_14b_720p", "hunyuan_13b_720p"):
        spec = MODEL_SPECS[key]
        gb_b1 = chipmunk_cache_gb(spec, batch_size=1)
        gb_b2 = chipmunk_cache_gb(spec, batch_size=2)
        print(f"  {spec.name:36s} -> B=1: {gb_b1:6.1f} GB | B=2 (CFG): {gb_b2:6.1f} GB | Stateless: 0.0 GB")

    print("\n" + "=" * 96)
    print("3. AUDIT CORRECTION #2: ANCHOR PROBING VS RANK-128 SVD PROXY OVERHEAD")
    print("=" * 96)
    print(f"  Anchor Probe (rho=3%-5%, GELU):     {probe_overhead_ratio(0.03)*100:.2f}% - {probe_overhead_ratio(0.05)*100:.2f}% of dense FFN")
    print(f"  Anchor Probe (rho=3%-5%, SwiGLU):   {probe_overhead_ratio(0.03, True)*100:.2f}% - {probe_overhead_ratio(0.05, True)*100:.2f}% of dense FFN")
    print(f"  Rank-128 SVD Proxy (Wan 2.1-1.3B):  {svd_proxy_overhead_ratio(128, 1536, 8960)*100:.2f}% of dense FFN")
    print(f"  Rank-128 SVD Proxy (Wan 2.1-14B):   {svd_proxy_overhead_ratio(128, 5120, 13824)*100:.2f}% of dense FFN")

    print("\n" + "=" * 96)
    print("4. AUDIT CORRECTION #3: PRECISION-INVARIANT ROOFLINE M_min (70% SKIP)")
    print("=" * 96)
    for gkey in ("a100_80gb", "h100_sxm5", "b200_sxm", "rtx4060_laptop"):
        gpu = GPU_SPECS[gkey]
        m14_bf16 = roofline_min_tile_size(gpu, 5120, 4096, "bf16")
        m14_fp8 = roofline_min_tile_size(gpu, 5120, 4096, "fp8")
        m13_bf16 = roofline_min_tile_size(gpu, 1536, 2688, "bf16")
        print(
            f"  {gpu.name:28s} | Wan14B BF16/FP8 M_min: {m14_bf16:5.1f} / {m14_fp8:5.1f} | "
            f"Wan1.3B BF16 M_min: {m13_bf16:5.1f}"
        )

    print("\n" + "=" * 96)
    print("5. AUDIT CORRECTION #4: torch._grouped_mm 3D WEIGHT COPY CLIFF (Wan 2.1-14B, BF16, K_act=4096)")
    print("=" * 96)
    h100_op_bw = GPU_SPECS["h100_sxm5"].hbm_bw_tb_s * 0.80  # 2.68 TB/s operational
    for g in (16, 32, 64, 128, 256):
        tr = grouped_mm_traffic_gb(g, 5120, 4096, byte_width=2.0)
        copy_ms = tr["hbm_rw_gb"] / h100_op_bw
        print(
            f"  G={g:3d} tiles -> 3D Buf: {tr['buffer_gb']:5.2f} GB ({tr['buffer_gib']:5.2f} GiB) | "
            f"HBM R+W: {tr['hbm_rw_gb']:5.2f} GB/layer | Copy latency @2.68TB/s: {copy_ms:5.2f} ms"
        )

    print("\n" + "=" * 96)
    print("6. 4-STEP DISTILLED PIPELINE VAE AMDAHL FLOOR (Wan 2.1-1.3B 480p, Denoise 1.78s)")
    print("=" * 96)
    for label, t_vae in [("Stock Wan-VAE (3.00s)", 3.00), ("4x Fast VAE (0.75s)", 0.75), ("12x FlashDecoder (0.25s)", 0.25)]:
        sp = modeled_speedup(0.5155, skip_ratio=0.70, eta_sparse=0.63, rho_probe=0.02, gamma_non_gemm=0.02,
                             t_den_per_step=1.78 / 4.0, num_steps=4, t_vae=t_vae)
        print(f"  {label:28s} -> Denoiser: {sp['denoiser_speedup']:.2f}x | End-to-End: {sp['e2e_speedup']:.2f}x")


if __name__ == "__main__":
    main()
