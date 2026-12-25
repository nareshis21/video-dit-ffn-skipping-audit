"""Comprehensive unit, numerical parity, CUDA Graph, and integration tests.

Run directly with:
    python tests/test_all.py
"""

from __future__ import annotations

import math
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_tile_ffn import (
    GPU_SPECS,
    MODEL_SPECS,
    FFNCalibrator,
    HunyuanSingleStreamSparseMLP,
    MaskConfig,
    SparseTileFFN,
    SparseTileFFNConfig,
    TileMaskPredictor,
    build_3d_grid_partition,
    build_global_partition,
    build_kmeans_partition,
    chipmunk_cache_gb,
    compute_dit_flops,
    compute_oracle_salience,
    enable_sparse_tile_ffn,
    grouped_mm_traffic_gb,
    modeled_speedup,
    permute_ffn_hot_core_,
    probe_overhead_ratio,
    roofline_min_tile_size,
    solve_mckp_dp,
    svd_proxy_overhead_ratio,
)
from sparse_tile_ffn.kernels import (
    TRITON_AVAILABLE,
    dense_ffn_cublas,
    naive_3d_grouped_ffn,
    pytorch_indexed_ffn_ref,
    sparse_tile_ffn_triton,
)


def test_analytical_audit_numbers() -> None:
    """Verify exact reproduction of audited numbers from Video DiT FFN Skipping Feasibility.md."""
    # Table 1 FLOP shares & totals
    wan13_480 = compute_dit_flops(MODEL_SPECS["wan2.1_1.3b_480p"])
    assert abs(wan13_480["total_sparse_tflops"] - 104.95) < 0.1, wan13_480
    assert abs(wan13_480["ffn_share"] * 100 - 51.55) < 0.1, wan13_480

    cog5b = compute_dit_flops(MODEL_SPECS["cogvideox_5b_480p"])
    assert abs(cog5b["total_sparse_tflops"] - 185.41) < 0.1, cog5b
    assert abs(cog5b["ffn_share"] * 100 - 60.80) < 0.1, cog5b

    wan14_720 = compute_dit_flops(MODEL_SPECS["wan2.1_14b_720p"])
    assert abs(wan14_720["total_sparse_tflops"] - 2075.37) < 0.5, wan14_720
    assert abs(wan14_720["ffn_share"] * 100 - 41.25) < 0.1, wan14_720
    assert abs(wan14_720["non_mlp_proj_ca_share"] * 100 - 47.47) < 0.1, wan14_720

    hy = compute_dit_flops(MODEL_SPECS["hunyuan_13b_720p"])
    assert abs(hy["total_sparse_tflops"] - 2140.44) < 0.5, hy
    assert abs(hy["ffn_share"] * 100 - 50.39) < 0.1, hy
    assert abs(hy["single_stream_ffn_fraction"] - 2.0 / 3.0) < 1e-6

    # Audit Correction #2: SVD proxy overhead at rank=128
    assert abs(svd_proxy_overhead_ratio(128, 1536, 8960) * 100 - 4.88) < 0.02
    assert abs(svd_proxy_overhead_ratio(128, 5120, 13824) * 100 - 1.71) < 0.02
    assert abs(probe_overhead_ratio(0.04, is_gated=False) - 0.02) < 1e-9

    # Audit Correction #3: Precision-invariance of Roofline M_min across BF16/FP8/FP4
    h100 = GPU_SPECS["h100_sxm5"]
    b200 = GPU_SPECS["b200_sxm"]
    m_h100_bf16 = roofline_min_tile_size(h100, d_model=5120, k_act=4096, dtype="bf16")
    m_h100_fp8 = roofline_min_tile_size(h100, d_model=5120, k_act=4096, dtype="fp8")
    assert abs(m_h100_bf16 - m_h100_fp8) < 0.1, (m_h100_bf16, m_h100_fp8)
    assert 330 < m_h100_bf16 < 350, m_h100_bf16

    m_b200_bf16 = roofline_min_tile_size(b200, d_model=5120, k_act=4096, dtype="bf16")
    m_b200_fp8 = roofline_min_tile_size(b200, d_model=5120, k_act=4096, dtype="fp8")
    m_b200_fp4 = roofline_min_tile_size(b200, d_model=5120, k_act=4096, dtype="fp4")
    assert abs(m_b200_bf16 - m_b200_fp8) < 1e-6 and abs(m_b200_bf16 - m_b200_fp4) < 1e-6
    assert 315 < m_b200_bf16 < 330, m_b200_bf16

    # Audit Correction #4: torch._grouped_mm 3D weight copy traffic (Wan 14B, K_act=4096, BF16)
    tr_64 = grouped_mm_traffic_gb(64, 5120, 4096, byte_width=2.0)
    tr_256 = grouped_mm_traffic_gb(256, 5120, 4096, byte_width=2.0)
    assert abs(tr_64["buffer_gb"] - 5.37) < 0.15 and abs(tr_64["hbm_rw_gb"] - 10.74) < 0.25, tr_64
    assert abs(tr_256["hbm_rw_gb"] - 42.95) < 0.8, tr_256

    # Chipmunk BF16 cache footprint
    cm_wan13 = chipmunk_cache_gb(MODEL_SPECS["wan2.1_1.3b_480p"], batch_size=2)
    cm_wan14 = chipmunk_cache_gb(MODEL_SPECS["wan2.1_14b_720p"], batch_size=2)
    cm_hy_b1 = chipmunk_cache_gb(MODEL_SPECS["hunyuan_13b_720p"], batch_size=1)
    assert 40.0 < cm_wan13 < 43.0, cm_wan13
    assert 225.0 < cm_wan14 < 236.0, cm_wan14
    assert 215.0 < cm_hy_b1 < 226.0, cm_hy_b1


def test_tile_routing() -> None:
    """Verify exact bijection of perm_idx/inv_perm_idx for 3D grid & k-means partitions."""
    # Wan 2.1-1.3B 480p grid (21, 30, 52) -> 32,760 tokens
    part = build_3d_grid_partition((21, 30, 52), target_tile_size=512)
    n = 21 * 30 * 52
    assert part.num_tokens == n
    assert part.tile_offsets[0].item() == 0 and part.tile_offsets[-1].item() == n
    assert part.min_tile_size >= 384, f"Expected coarse tiles, got min={part.min_tile_size}"

    # Verify exact permutation / inverse permutation roundtrip
    x = torch.arange(n, dtype=torch.float32)
    x_perm = x[part.perm_idx.long()]
    x_rec = x_perm[part.inv_perm_idx.long()]
    assert torch.equal(x, x_rec)

    # Verify k-means partition on synthetic clustered tokens
    torch.manual_seed(0)
    centers = torch.randn(8, 32) * 3.0
    toks = centers.repeat_interleave(64, dim=0) + 0.1 * torch.randn(512, 32)
    km_part = build_kmeans_partition(toks, num_tiles=8, num_iters=10)
    assert km_part.num_tokens == 512
    assert km_part.tile_offsets[-1].item() == 512
    tok_perm = toks[km_part.perm_idx.long()]
    tok_rec = tok_perm[km_part.inv_perm_idx.long()]
    assert torch.allclose(toks, tok_rec)


def test_salience_bound_and_mask_features() -> None:
    """Verify Output-Norm salience triangle-inequality upper bound, CFG alignment,
    offline mean bias compensation, online norm rescaling, and dual-expert flush."""
    torch.manual_seed(42)
    B, N, D, F_dim = 2, 1024, 128, 512
    part = build_3d_grid_partition((4, 16, 16), target_tile_size=256)
    x = torch.randn(B, N, D)
    w_up = nn.Linear(D, F_dim)
    w_down = nn.Linear(F_dim, D)
    w_down_fd = w_down.weight.detach().T.contiguous()
    w_down_norms = torch.linalg.vector_norm(w_down_fd, dim=-1)

    # 1. Exact upper bound check: ||Y_g - Y_hat_g||_F <= sum_{j not in K_g} E_{l,g,j}
    x_perm = x[:, part.perm_idx.long()]
    sal = compute_oracle_salience(x_perm, part, w_up.weight, w_up.bias, w_down_norms)  # [B, G, F]
    k_act = 256
    topk = torch.topk(sal[0, 0], k=k_act).indices
    mask_keep = torch.zeros(F_dim, dtype=torch.bool)
    mask_keep[topk] = True
    s, e = part.tile_offsets[0].item(), part.tile_offsets[1].item()
    z_tile = F.gelu(F.linear(x_perm[0, s:e], w_up.weight, w_up.bias), approximate="tanh")
    y_full = z_tile @ w_down_fd
    y_hat = z_tile[:, mask_keep] @ w_down_fd[mask_keep]
    err_fro = torch.linalg.matrix_norm(y_full - y_hat, ord="fro").item()
    upper_bound = sal[0, 0, ~mask_keep].sum().item()
    assert err_fro <= upper_bound + 1e-4, f"Bound violated: {err_fro} > {upper_bound}"

    # 2. CFG alignment, mean bias comp, online norm scale, reuse & dual-expert flush
    cfg = MaskConfig(
        skip_ratio=0.50,
        hot_core_ratio=0.125,  # 64 hot channels
        anchor_ratio=0.10,
        alignment=128,
        cfg_aligned=True,
        enable_mean_bias_comp=True,
        enable_norm_rescale=True,
        reuse_threshold=0.05,
    )
    pred_engine = TileMaskPredictor(cfg, d_ffn=F_dim)
    mu = torch.randn(F_dim) * 0.1
    pred1 = pred_engine.predict(
        x=x,
        partition=part,
        w_up_fd=w_up.weight,
        b1=w_up.bias,
        w_down_norms=w_down_norms,
        w_down_fd=w_down_fd,
        mean_activation=mu,
        t_frac=0.92,
        x_is_permuted=False,
    )
    assert pred1.active_idx.shape == (part.num_tiles, 256)
    # Hot core indices 0..63 must appear at the front of every tile's mask
    expected_hot = torch.arange(64, dtype=torch.int32).unsqueeze(0).expand(part.num_tiles, 64)
    assert torch.equal(pred1.active_idx[:, :64], expected_hot)
    # Dynamic indices must be strictly >= 64 and unique per tile
    assert int(pred1.active_idx[:, 64:].min().item()) >= 64
    for g in range(part.num_tiles):
        assert pred1.active_idx[g].unique().numel() == 256
    # Norm scale clamped to [1.0, 1.15]
    assert pred1.norm_scale is not None
    assert (pred1.norm_scale >= 1.0 - 1e-6).all() and (pred1.norm_scale <= 1.15 + 1e-6).all()
    # Exact Delta b2 check: sum_{j not in K_g} mu_j W_{down,j,:}
    assert pred1.delta_b2 is not None
    keep0 = torch.zeros(F_dim, dtype=torch.bool)
    keep0[pred1.active_idx[0].long()] = True
    expected_db0 = mu[~keep0] @ w_down_fd[~keep0]
    assert torch.allclose(pred1.delta_b2[0], expected_db0, atol=1e-4)

    # Delta-triggered reuse on tiny perturbation
    pred2 = pred_engine.predict(
        x=x + 1e-4 * torch.randn_like(x),
        partition=part,
        w_up_fd=w_up.weight,
        b1=w_up.bias,
        w_down_norms=w_down_norms,
        w_down_fd=w_down_fd,
        mean_activation=mu,
        t_frac=0.91,
        x_is_permuted=False,
    )
    assert pred2.reused_tile_fraction == 1.0
    assert torch.equal(pred2.active_idx, pred1.active_idx)

    # Dual-expert boundary flush crossing t/T = 0.875
    flushed = pred_engine.maybe_flush_dual_expert(t_frac=0.85)
    assert flushed is True
    assert pred_engine._prev_active_idx is None


def test_mckp_dp_optimality() -> None:
    """Verify exact optimality of 1D MCKP-DP against brute-force search & hot-core permute."""
    torch.manual_seed(7)
    L, B = 3, 2
    cands = [128, 256, 384, 512]
    # Monotonically decreasing distortion with wider K
    dist = torch.zeros(L, B, len(cands))
    for l in range(L):
        for b in range(B):
            base = 0.25 + 0.1 * l + 0.15 * b
            dist[l, b] = torch.tensor([base, base * 0.55, base * 0.30, base * 0.12])

    sched = solve_mckp_dp(dist, candidate_widths=cands, target_avg_width=256, d_ffn=512)
    assert sched.achieved_budget <= 6 * 256
    assert sched.total_distortion <= sched.uniform_distortion + 1e-9

    # Brute-force check across all 4^6 = 4096 combinations
    import itertools
    flat_d = dist.reshape(6, 4)
    best_bf = float("inf")
    for comb in itertools.product(range(4), repeat=6):
        w_sum = sum(cands[c] for c in comb)
        if w_sum <= 6 * 256:
            d_sum = sum(float(flat_d[i, c].item()) for i, c in enumerate(comb))
            best_bf = min(best_bf, d_sum)
    assert abs(sched.total_distortion - best_bf) < 1e-6, (sched.total_distortion, best_bf)

    # Verify hot-core weight permutation is 100% functionally exact
    w_up = nn.Linear(64, 256)
    w_down = nn.Linear(256, 64)
    x = torch.randn(16, 64)
    y_before = w_down(F.gelu(w_up(x), approximate="tanh"))
    order = torch.randperm(256)
    permute_ffn_hot_core_(w_up, w_down, order)
    y_after = w_down(F.gelu(w_up(x), approximate="tanh"))
    assert torch.allclose(y_before, y_after, atol=1e-5)


def test_triton_kernels_parity_and_cudagraph() -> None:
    """Verify exact numerical parity of Triton Kernels 1, 1G, 2 on CUDA + CUDA Graph replay."""
    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        print("  [SKIP] CUDA/Triton not available")
        return

    device = torch.device("cuda")
    torch.manual_seed(123)

    # Test 1: Uniform 3D tiles, BF16, full fused epilogue + unpermute scatter + CFG shared mask
    B, D, F_dim = 2, 512, 2048
    grid_thw = (4, 8, 16)  # N = 512
    part = build_3d_grid_partition(grid_thw, target_tile_size=128, device=device)
    N = part.num_tokens
    G = part.num_tiles
    K_act, K_sh = 640, 128

    x = torch.randn(B, N, D, device=device, dtype=torch.bfloat16) * 0.25
    w_up = torch.randn(F_dim, D, device=device, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    b1 = torch.randn(F_dim, device=device, dtype=torch.bfloat16) * 0.1
    w_down = torch.randn(F_dim, D, device=device, dtype=torch.bfloat16) * (1.0 / math.sqrt(F_dim))
    b2 = torch.randn(D, device=device, dtype=torch.bfloat16) * 0.1
    delta_b2 = torch.randn(G, D, device=device, dtype=torch.bfloat16) * 0.05
    norm_scale = torch.linspace(1.0, 1.12, G, device=device, dtype=torch.float32)
    adaln_gate = torch.randn(B, D, device=device, dtype=torch.bfloat16) * 0.5
    residual = torch.randn(B, N, D, device=device, dtype=torch.bfloat16) * 0.3

    hot = torch.arange(K_sh, device=device, dtype=torch.int32).unsqueeze(0).expand(G, K_sh)
    dyn = torch.stack([torch.randperm(F_dim - K_sh, device=device)[: K_act - K_sh] + K_sh for _ in range(G)]).to(torch.int32)
    active_idx = torch.cat([hot, dyn], dim=-1).contiguous()

    y_tri = sparse_tile_ffn_triton(
        x=x,
        w_up_fd=w_up,
        b1=b1,
        w_down_fd=w_down,
        b2=b2,
        active_idx=active_idx,
        tile_offsets=part.tile_offsets,
        max_tile_size=part.max_tile_size,
        k_sh=K_sh,
        act_type="gelu_tanh",
        norm_scale=norm_scale,
        delta_b2=delta_b2,
        adaln_gate=adaln_gate,
        residual=residual,
        perm_idx=part.perm_idx,
        x_already_permuted=False,
    )
    y_ref = pytorch_indexed_ffn_ref(
        x_orig=x,
        w_up_fd=w_up,
        b1=b1,
        w_down_fd=w_down,
        b2=b2,
        active_idx=active_idx,
        partition=part,
        act_type="gelu_tanh",
        norm_scale=norm_scale,
        delta_b2=delta_b2,
        adaln_gate=adaln_gate,
        residual=residual,
        unpermute=True,
        fp32_math=True,
    )
    rel_err = (y_tri.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)
    max_abs = (y_tri.float() - y_ref.float()).abs().max().item()
    assert rel_err.item() < 5e-3, f"Triton uniform BF16 mismatch: rel={rel_err.item()}, max={max_abs}"

    # Test 2: Ragged k-means tiles + per-batch unaligned active_idx + SwiGLU (Kernel 1G)
    km_part = build_kmeans_partition(x[0], num_tiles=5, num_iters=6)
    Gk = km_part.num_tiles
    active_idx_unaligned = torch.randint(0, F_dim, (B, Gk, 512), device=device, dtype=torch.int32)
    w_gate = torch.randn(F_dim, D, device=device, dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    y_tri_g = sparse_tile_ffn_triton(
        x=x,
        w_up_fd=w_up,
        b1=b1,
        w_down_fd=w_down,
        b2=b2,
        active_idx=active_idx_unaligned,
        tile_offsets=km_part.tile_offsets,
        max_tile_size=km_part.max_tile_size,
        k_sh=0,
        w_gate_fd=w_gate,
        act_type="silu",
        perm_idx=km_part.perm_idx,
        x_already_permuted=False,
    )
    y_ref_g = pytorch_indexed_ffn_ref(
        x_orig=x,
        w_up_fd=w_up,
        b1=b1,
        w_down_fd=w_down,
        b2=b2,
        active_idx=active_idx_unaligned,
        partition=km_part,
        w_gate_fd=w_gate,
        act_type="silu",
        unpermute=True,
        fp32_math=True,
    )
    rel_err_g = (y_tri_g.float() - y_ref_g.float()).norm() / y_ref_g.float().norm().clamp_min(1e-6)
    assert rel_err_g.item() < 6e-3, f"Triton ragged SwiGLU mismatch: rel={rel_err_g.item()}"

    # Test 3: CUDA Graph capture & replay (verifying ZERO host sync!)
    x_buf = x.clone()
    idx_buf = active_idx.clone()
    # Warmup autotuner on side stream before capture
    for _ in range(3):
        _ = sparse_tile_ffn_triton(
            x=x_buf, w_up_fd=w_up, b1=b1, w_down_fd=w_down, b2=b2,
            active_idx=idx_buf, tile_offsets=part.tile_offsets,
            max_tile_size=part.max_tile_size, k_sh=K_sh, perm_idx=part.perm_idx,
        )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = sparse_tile_ffn_triton(
            x=x_buf, w_up_fd=w_up, b1=b1, w_down_fd=w_down, b2=b2,
            active_idx=idx_buf, tile_offsets=part.tile_offsets,
            max_tile_size=part.max_tile_size, k_sh=K_sh, perm_idx=part.perm_idx,
        )
    # Replay with updated inputs in-place
    x_new = torch.randn_like(x_buf) * 0.25
    x_buf.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    y_eager = sparse_tile_ffn_triton(
        x=x_new, w_up_fd=w_up, b1=b1, w_down_fd=w_down, b2=b2,
        active_idx=idx_buf, tile_offsets=part.tile_offsets,
        max_tile_size=part.max_tile_size, k_sh=K_sh, perm_idx=part.perm_idx,
    )
    assert torch.allclose(y_graph, y_eager, atol=1e-2, rtol=1e-2)


def test_hunyuan_decoupling_and_diffusers_patch() -> None:
    """Verify HunyuanVideo single-stream decoupling & enable_sparse_tile_ffn API."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(99)

    D, F_dim = 256, 1024
    B, N = 2, 512
    linear1 = nn.Linear(D, 3 * D + F_dim, device=device, dtype=dtype)
    linear2 = nn.Linear(D + F_dim, D, device=device, dtype=dtype)
    x_mod = torch.randn(B, N, D, device=device, dtype=dtype) * 0.2
    attn_out = torch.randn(B, N, D, device=device, dtype=dtype) * 0.2
    gate = torch.randn(B, D, device=device, dtype=dtype) * 0.5
    res = torch.randn(B, N, D, device=device, dtype=dtype) * 0.2

    # Reference fused dense MMSingleStreamBlock
    qkv_mlp = linear1(x_mod)
    q_ref, k_ref, v_ref, mlp_pre = torch.split(qkv_mlp, [D, D, D, F_dim], dim=-1)
    mlp_act = F.gelu(mlp_pre, approximate="tanh")
    y_fused = res + gate.unsqueeze(1) * linear2(torch.cat([attn_out, mlp_act], dim=-1))

    # Decoupled at skip_ratio=0.0 must match fused dense block exactly
    hy_dense = HunyuanSingleStreamSparseMLP(
        linear1, linear2, d_model=D, d_ffn=F_dim,
        config=SparseTileFFNConfig(skip_ratio=0.0, tile_size=256),
    )
    q_d, k_d, v_d = hy_dense.project_qkv(x_mod)
    assert torch.allclose(q_d, q_ref, atol=1e-2) and torch.allclose(v_d, v_ref, atol=1e-2)
    y_dec_dense = hy_dense.combine_attn_and_sparse_mlp(x_mod, attn_out, adaln_gate=gate, residual=res)
    rel = (y_dec_dense.float() - y_fused.float()).norm() / y_fused.float().norm()
    assert rel.item() < 5e-3, f"Hunyuan decoupled dense mismatch: {rel.item()}"

    # Decoupled at skip_ratio=0.5 runs end-to-end cleanly
    hy_sparse = HunyuanSingleStreamSparseMLP(
        linear1, linear2, d_model=D, d_ffn=F_dim,
        config=SparseTileFFNConfig(skip_ratio=0.5, tile_size=256),
    )
    y_dec_sparse = hy_sparse.combine_attn_and_sparse_mlp(x_mod, attn_out, adaln_gate=gate, residual=res)
    assert y_dec_sparse.shape == y_fused.shape and torch.isfinite(y_dec_sparse).all()

    # Diffusers-style Wan DiT mock patching via enable_sparse_tile_ffn
    class _GELUProj(nn.Module):
        def __init__(self, d, f):
            super().__init__()
            self.proj = nn.Linear(d, f)
            self.approximate = "tanh"

        def forward(self, x):
            return F.gelu(self.proj(x), approximate="tanh")

    class _MockFeedForward(nn.Module):
        def __init__(self, d, f):
            super().__init__()
            self.net = nn.ModuleList([_GELUProj(d, f), nn.Dropout(0.0), nn.Linear(f, d)])

        def forward(self, x):
            return self.net[2](self.net[1](self.net[0](x)))

    class _MockWanBlock(nn.Module):
        def __init__(self, d, f):
            super().__init__()
            self.ffn = _MockFeedForward(d, f)

        def forward(self, x):
            return x + self.ffn(x)

    class _MockWanTransformer(nn.Module):
        def __init__(self, n_layers, d, f):
            super().__init__()
            self.blocks = nn.ModuleList([_MockWanBlock(d, f) for _ in range(n_layers)])

        def forward(self, x):
            for blk in self.blocks:
                x = blk(x)
            return x

    model = _MockWanTransformer(3, D, F_dim).to(device=device, dtype=dtype)
    ctrl = enable_sparse_tile_ffn(model, skip_ratio=0.625, tile_size=256, grid_thw=(2, 16, 16))
    assert len(ctrl.modules) == 3
    ctrl.set_step(step_idx=5, num_steps=50, t_frac=0.90)
    # Test sequential CFG alignment (Diffusers WanPipeline B=1 cond -> B=1 uncond pattern)
    ctrl.set_cfg_role("cond")
    out_cond = model(x_mod[:1])
    cached_idx = ctrl.modules[0].last_prediction.active_idx.clone()
    ctrl.set_cfg_role("uncond")
    out_uncond = model(x_mod[1:2])
    assert torch.equal(ctrl.modules[0].last_prediction.active_idx, cached_idx)
    ctrl.set_cfg_role(None)
    out = model(x_mod)
    assert out_cond.shape == x_mod[:1].shape and out_uncond.shape == x_mod[1:2].shape
    assert out.shape == x_mod.shape and torch.isfinite(out).all()
    ctrl.restore()
    assert not isinstance(model.blocks[0].ffn, SparseTileFFN)


def main() -> int:
    tests = [
        ("Analytical Audit & Corrections #1-#4", test_analytical_audit_numbers),
        ("3D Grid & Semantic k-Means Routing", test_tile_routing),
        ("Salience Bound, CFG, Compensation & Flush", test_salience_bound_and_mask_features),
        ("1D MCKP-DP Optimality & Hot-Core Permute", test_mckp_dp_optimality),
        ("Zero-Copy Triton Kernels & CUDA Graphs", test_triton_kernels_parity_and_cudagraph),
        ("Hunyuan Decoupling & Diffusers Patch API", test_hunyuan_decoupling_and_diffusers_patch),
    ]
    passed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[PASS] {name}")
            passed += 1
        except Exception as exc:
            print(f"[FAIL] {name}: {exc}")
            traceback.print_exc()
    print(f"\nSummary: {passed}/{len(tests)} test groups passed.")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
