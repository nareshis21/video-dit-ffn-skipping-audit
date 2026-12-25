"""Unit tests and numerical parity checks for `delta_tile_ffn`.

Run with:
    python delta_tile_ffn/tests.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from delta_tile_ffn import (
    DeltaCache,
    DeltaTileFFN,
    DeltaTileFFNConfig,
    TRITON_AVAILABLE,
    chipmunk_vs_ours_cache_bytes,
    delta_tile_ffn_triton,
)
from delta_tile_ffn.module import dequantize_int8_per_token, quantize_int8_per_token
from sparse_tile_ffn.tile_router import build_3d_grid_partition


def test_zero_delta_identity_and_triton_parity() -> None:
    assert torch.cuda.is_available() and TRITON_AVAILABLE
    device = torch.device("cuda")
    torch.manual_seed(7)

    B, N, D, F_dim = 2, 1024, 512, 2048
    part = build_3d_grid_partition((4, 16, 16), target_tile_size=256, device=device)
    G = part.num_tiles
    K_act = 512

    x_ref = torch.randn(B, N, D, device=device, dtype=torch.bfloat16) * 0.3
    x_cur = x_ref + torch.randn(B, N, D, device=device, dtype=torch.bfloat16) * 0.08
    w_up = torch.randn(F_dim, D, device=device, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    b1 = torch.randn(F_dim, device=device, dtype=torch.bfloat16) * 0.1
    w_down_fd = torch.randn(F_dim, D, device=device, dtype=torch.bfloat16) * (1.0 / math.sqrt(F_dim))
    b2 = torch.randn(D, device=device, dtype=torch.bfloat16) * 0.05

    m_ref = (F.gelu(F.linear(x_ref, w_up, b1), approximate="tanh") @ w_down_fd + b2).to(torch.bfloat16)
    active_idx = torch.stack([torch.sort(torch.randperm(F_dim, device=device)[:K_act]).values for _ in range(G)]).to(torch.int32)

    # 1. Zero-delta identity: X_cur == X_ref => Y_cur == M_ref identically
    y_zero = delta_tile_ffn_triton(
        x_cur=x_ref, x_ref=x_ref, m_ref=m_ref,
        w_up_fd=w_up, b1=b1, w_down_fd=w_down_fd,
        active_idx=active_idx, tile_offsets=part.tile_offsets,
        max_tile_size=part.max_tile_size, perm_idx=part.perm_idx,
    )
    max_zero = (y_zero.float() - m_ref.float()).abs().max().item()
    assert max_zero < 1e-6, f"Zero-delta identity failed: max_err={max_zero}"

    # 2. Exact FP32 reference parity for non-zero delta
    y_tri = delta_tile_ffn_triton(
        x_cur=x_cur, x_ref=x_ref, m_ref=m_ref,
        w_up_fd=w_up, b1=b1, w_down_fd=w_down_fd,
        active_idx=active_idx, tile_offsets=part.tile_offsets,
        max_tile_size=part.max_tile_size, perm_idx=part.perm_idx,
    )
    y_ref = m_ref.float().clone()
    perm = part.perm_idx.long()
    offs = part.tile_offsets.tolist()
    for g in range(G):
        toks = perm[offs[g] : offs[g + 1]]
        chs = active_idx[g].long()
        wu = w_up.index_select(0, chs).float()
        wd = w_down_fd.index_select(0, chs).float()
        bs = b1.index_select(0, chs).float()
        pc = F.linear(x_cur[:, toks].float(), wu, bs)
        pr = F.linear(x_ref[:, toks].float(), wu, bs)
        dz = F.gelu(pc, approximate="tanh") - F.gelu(pr, approximate="tanh")
        y_ref[:, toks] = m_ref[:, toks].float() + dz @ wd

    rel_err = float((y_tri.float() - y_ref).norm() / y_ref.norm().clamp_min(1e-8))
    assert rel_err < 5e-3, f"Triton delta parity mismatch: rel_err={rel_err}"
    print(f"[PASS] Zero-delta identity (max_err={max_zero}) & Triton delta parity (rel_err={rel_err:.6f})")


def test_int8_cache_and_compression_ratios() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 1024, 1536, device="cuda", dtype=torch.bfloat16)
    q, s = quantize_int8_per_token(x)
    x_rec = dequantize_int8_per_token(q, s, torch.bfloat16)
    rel = float((x_rec.float() - x.float()).norm() / x.float().norm())
    assert rel < 0.02, f"INT8 roundtrip too noisy: {rel}"

    cache_bf16 = DeltaCache("bf16")
    cache_int8 = DeltaCache("int8")
    cache_bf16.put("cond", x, x)
    cache_int8.put("cond", x, x)
    assert cache_int8.nbytes() < cache_bf16.nbytes() * 0.52

    wan13 = chipmunk_vs_ours_cache_bytes(30, 32760, 1536, 8960, batch_size=2)
    hy13 = chipmunk_vs_ours_cache_bytes(60, 118800, 3072, 12288, batch_size=2)
    assert wan13["ratio_bf16"] > 3.3 and wan13["ratio_int8"] > 6.5, wan13
    assert hy13["ratio_bf16"] > 2.4 and hy13["ratio_int8"] > 4.9, hy13
    print(
        f"[PASS] INT8 cache roundtrip (rel_err={rel:.4f}) | "
        f"Wan1.3B: {wan13['chipmunk_bf16_gb']:.1f}GB -> {wan13['ours_bf16_gb']:.1f}GB (BF16, {wan13['ratio_bf16']:.2f}x) "
        f"/ {wan13['ours_int8_gb']:.1f}GB (INT8, {wan13['ratio_int8']:.2f}x)"
    )


def test_delta_module_full_width_matches_dense() -> None:
    torch.manual_seed(11)
    device = torch.device("cuda")
    D, F_dim = 256, 1024
    wu = nn.Linear(D, F_dim, device=device, dtype=torch.bfloat16)
    wd = nn.Linear(F_dim, D, device=device, dtype=torch.bfloat16)
    cfg = DeltaTileFFNConfig(skip_ratio=0.0, tile_size=256, cache_dtype="bf16", use_triton=True)
    mod = DeltaTileFFN(wu, wd, cfg, grid_thw=(2, 16, 16)).to(device)

    x0 = torch.randn(1, 512, D, device=device, dtype=torch.bfloat16) * 0.25
    x1 = x0 + torch.randn_like(x0) * 0.05
    mod.set_step_mode("cond", force_refresh=True)
    _ = mod(x0)
    mod.set_step_mode("cond", force_refresh=False)
    y_delta = mod(x1)
    y_dense = wd(F.gelu(wu(x1), approximate="tanh"))
    rel = float((y_delta.float() - y_dense.float()).norm() / y_dense.float().norm())
    assert rel < 6e-3, f"Full-width delta mismatch: {rel}"
    print(f"[PASS] DeltaTileFFN full-width exactness (rel_err={rel:.6f})")


if __name__ == "__main__":
    test_zero_delta_identity_and_triton_parity()
    test_int8_cache_and_compression_ratios()
    test_delta_module_full_width_matches_dense()
    print("\nSummary: 3/3 delta_tile_ffn test groups passed.")
