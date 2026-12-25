"""Phase 0 Stage 5: Standalone Zero-Copy Triton Indexed-Channel GEMM Microbenchmark.

Benchmarks on real GPU hardware:
  1. Dense cuBLAS FFN (`F.linear + GELU + F.linear`)
  2. Naive 3D `grouped_mm` / `bmm` weight-materialization baseline (demonstrating the HBM copy cliff)
  3. Zero-Copy Indexed-Channel Triton FFN (Kernel 1 + Kernel 2, with hot-core L2 pinning)
  4. End-to-End Zero-Copy Triton FFN INCLUDING online Stage-2 hybrid anchor probing!

Usage:
    python scripts/bench_kernels.py                 # Auto-fits local GPU (e.g. RTX 4060 8GB)
    python scripts/bench_kernels.py --preset h100   # Full Wan 1.3B, CogVideoX-5B, Wan 14B shapes
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Callable, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from sparse_tile_ffn import (
    MaskConfig,
    TileMaskPredictor,
    build_3d_grid_partition,
    grouped_mm_traffic_gb,
)
from sparse_tile_ffn.kernels import (
    TRITON_AVAILABLE,
    dense_ffn_cublas,
    naive_3d_grouped_ffn,
    sparse_tile_ffn_triton,
)


def bench_cuda_ms(fn: Callable[[], torch.Tensor], warmup: int = 10, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def run_case(
    name: str,
    N: int,
    D: int,
    F_dim: int,
    G: int,
    K_act: int,
    K_sh: int,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
    include_probe: bool = True,
) -> dict:
    assert N % G == 0, f"N={N} must be divisible by G={G}"
    M_tile = N // G
    device = torch.device("cuda")
    skip_ratio = 1.0 - K_act / F_dim

    # Build uniform partition
    part = build_3d_grid_partition((1, G, M_tile), tile_thw=(1, 1, M_tile), device=device)

    x = torch.randn(N, D, device=device, dtype=dtype) * 0.25
    w_up = torch.randn(F_dim, D, device=device, dtype=dtype) * (1.0 / math.sqrt(D))
    b1 = torch.randn(F_dim, device=device, dtype=dtype) * 0.05
    w_down_df = torch.randn(D, F_dim, device=device, dtype=dtype) * (1.0 / math.sqrt(F_dim))
    w_down_fd = w_down_df.T.contiguous()
    b2 = torch.randn(D, device=device, dtype=dtype) * 0.05
    w_down_norms = torch.linalg.vector_norm(w_down_fd.float(), dim=-1)

    hot = torch.arange(K_sh, device=device, dtype=torch.int32).unsqueeze(0).expand(G, K_sh)
    dyn = torch.stack(
        [torch.sort(torch.randperm(F_dim - K_sh, device=device)[: K_act - K_sh] + K_sh).values for _ in range(G)]
    ).to(torch.int32)
    active_idx = torch.cat([hot, dyn], dim=-1).contiguous()

    dense_flops = 4.0 * N * D * F_dim
    sparse_flops = 4.0 * N * D * K_act

    # 1. Dense cuBLAS
    t_dense = bench_cuda_ms(
        lambda: dense_ffn_cublas(x, w_up, b1, w_down_df, b2, act_type="gelu_tanh"),
        warmup=warmup,
        iters=iters,
    )
    dense_tflops = (dense_flops / (t_dense * 1e-3)) / 1e12

    # 2. Naive 3D weight materialization baseline (skip if OOM on small VRAM)
    tr_3d = grouped_mm_traffic_gb(G, D, K_act, byte_width=2.0)
    free_gb = torch.cuda.mem_get_info()[0] / 1e9
    if tr_3d["buffer_gb"] * 1.4 < free_gb:
        try:
            t_naive3d = bench_cuda_ms(
                lambda: naive_3d_grouped_ffn(x, w_up, b1, w_down_fd, b2, active_idx, part, act_type="gelu_tanh"),
                warmup=max(3, warmup // 2),
                iters=max(10, iters // 2),
            )
            sp_naive3d = t_dense / t_naive3d
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            t_naive3d, sp_naive3d = float("nan"), float("nan")
    else:
        t_naive3d, sp_naive3d = float("nan"), float("nan")

    # 3. Zero-Copy Indexed Triton FFN (kernel-only)
    t_triton = bench_cuda_ms(
        lambda: sparse_tile_ffn_triton(
            x=x,
            w_up_fd=w_up,
            b1=b1,
            w_down_fd=w_down_fd,
            b2=b2,
            active_idx=active_idx,
            tile_offsets=part.tile_offsets,
            max_tile_size=part.max_tile_size,
            k_sh=K_sh,
            act_type="gelu_tanh",
            x_already_permuted=True,
        ),
        warmup=warmup,
        iters=iters,
    )
    sp_triton = t_dense / t_triton
    triton_tflops = (sparse_flops / (t_triton * 1e-3)) / 1e12

    # 4. Zero-Copy Triton FFN + online Stage-2 Hybrid Anchor Probe (rho=4%)
    t_e2e = float("nan")
    sp_e2e = float("nan")
    if include_probe:
        pred = TileMaskPredictor(
            MaskConfig(skip_ratio=skip_ratio, hot_core_ratio=K_sh / F_dim, anchor_ratio=0.04, alignment=128),
            d_ffn=F_dim,
        )

        def _full_step() -> torch.Tensor:
            p = pred.predict(
                x=x, partition=part, w_up_fd=w_up, b1=b1, w_down_norms=w_down_norms,
                override_k_act=K_act, x_is_permuted=True,
            )
            return sparse_tile_ffn_triton(
                x=x, w_up_fd=w_up, b1=b1, w_down_fd=w_down_fd, b2=b2,
                active_idx=p.active_idx, tile_offsets=part.tile_offsets,
                max_tile_size=part.max_tile_size, k_sh=p.k_sh,
                act_type="gelu_tanh", x_already_permuted=True,
            )

        t_e2e = bench_cuda_ms(_full_step, warmup=warmup, iters=iters)
        sp_e2e = t_dense / t_e2e

    naive_str = f"{t_naive3d:6.2f}ms ({sp_naive3d:4.2f}x)" if not math.isnan(t_naive3d) else "    OOM (3D copy)"
    e2e_str = f"{t_e2e:6.2f}ms ({sp_e2e:4.2f}x)" if not math.isnan(t_e2e) else "     N/A"
    print(
        f"{name:30s} | G={G:3d} M={M_tile:4d} | Dense:{t_dense:6.2f}ms ({dense_tflops:5.1f}TF) | "
        f"3D-Copy:{naive_str} | ZeroCopy:{t_triton:6.2f}ms ({sp_triton:4.2f}x, {triton_tflops:4.1f}TF) | "
        f"+Probe:{e2e_str} | 3D HBM Saved:{tr_3d['hbm_rw_gb']:5.2f}GB"
    )

    del x, w_up, b1, w_down_df, w_down_fd, b2, active_idx
    torch.cuda.empty_cache()
    return {
        "name": name,
        "dense_ms": t_dense,
        "naive3d_ms": t_naive3d,
        "triton_ms": t_triton,
        "triton_speedup": sp_triton,
        "e2e_ms": t_e2e,
        "e2e_speedup": sp_e2e,
        "saved_hbm_rw_gb": tr_3d["hbm_rw_gb"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Copy Indexed-Channel Triton FFN Microbenchmark")
    parser.add_argument("--preset", choices=["local", "h100"], default="local")
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        print("CUDA + Triton required to run kernel microbenchmarks.")
        return

    props = torch.cuda.get_device_properties(0)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print(f"GPU: {props.name} ({props.total_memory / 1e9:.2f} GB VRAM, CC {props.major}.{props.minor}) | dtype={args.dtype}")
    print("=" * 145)

    # Exact Phase 0 Stage 5 target shapes: Wan 2.1-1.3B (480p: N=32,760, D=1536, F=8960, K_act=2688 = 70% skip)
    cases = [
        ("Wan2.1-1.3B 480p (70% skip)", 32760, 1536, 8960, 60, 2688, 512),   # M_tile = 546
        ("Wan2.1-1.3B 480p (70% skip)", 32760, 1536, 8960, 30, 2688, 512),   # M_tile = 1092
        ("CogVideoX-5B 480p (70% skip)", 17408, 3072, 12288, 32, 3712, 640), # M_tile = 544
        ("CogVideoX-5B 480p (65% skip)", 17408, 3072, 12288, 16, 4352, 640), # M_tile = 1088
    ]
    if args.preset == "h100" or props.total_memory >= 24e9:
        cases.extend([
            ("Wan2.1-14B 720p (70% skip)", 75600, 5120, 13824, 120, 4096, 640),  # M_tile = 630
            ("Wan2.1-14B 720p (70% skip)", 75600, 5120, 13824, 60, 4096, 640),   # M_tile = 1260
            ("Hunyuan-13B 720p (70% skip)", 118800, 3072, 12288, 180, 3712, 640),# M_tile = 660
        ])
    else:
        # Local 8GB preview of Wan 14B width at 1/4 sequence length (exact same M_tile & K_act!)
        cases.append(("Wan2.1-14B width (1/4 seq)", 18432, 5120, 13824, 32, 4096, 640))  # M_tile = 576

    results = []
    for name, N, D, F_dim, G, K_act, K_sh in cases:
        results.append(run_case(name, N, D, F_dim, G, K_act, K_sh, dtype, args.warmup, args.iters))

    print("=" * 145)
    best_wan13 = max(r["triton_speedup"] for r in results if "Wan2.1-1.3B" in r["name"])
    print(f"Phase 0 Stage 5 Gate (Wan 2.1-1.3B 70% skip, target >= 2.0x): achieved {best_wan13:.2f}x kernel speedup.")


if __name__ == "__main__":
    main()
