"""Fused Zero-Copy Triton Kernel for Single-Load Dual-Dot Delta FFN (`indexed_delta_up_act`).

Computes:
    Delta_Z[g, m, k] = sigma(X_cur[g, m] . W_up[idx[g, k]] + b1[idx[g, k]])
                     - sigma(X_ref[g, m] . W_up[idx[g, k]] + b1[idx[g, k]])

Key hardware optimization:
  - Each active weight row `W_up[idx[g, k], :]` is loaded from HBM **ONLY ONCE**
    into SRAM/registers and reused across BOTH `X_cur` and `X_ref` dot products.
  - Neither `Z_cur` nor `Z_ref` is ever materialized in HBM; only the single
    compact `[B, N, K_act]` delta tensor `Delta_Z` is written out.
  - Kernel 2 reuses `indexed_down_epilogue` with `residual = M_ref`, computing:
        Y_cur = M_ref + Delta_Z @ W_down[idx]
    in a single fused epilogue with zero extra HBM roundtrip.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch

from sparse_tile_ffn.kernels.triton_indexed_gemm import (
    ACT_TO_CODE,
    TRITON_AVAILABLE,
    indexed_down_epilogue,
)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    @triton.jit
    def _apply_act_fp32(x, ACT_MODE: tl.constexpr):
        if ACT_MODE == 1:
            # Tanh-approximate GELU
            c = 0.7978845608028654
            u = c * (x + 0.044715 * x * x * x)
            return 0.5 * x * (2.0 * tl.sigmoid(2.0 * u))
        elif ACT_MODE == 2:
            return x * tl.sigmoid(x)
        elif ACT_MODE == 3:
            return 0.5 * x * (1.0 + tl.math.erf(x * 0.7071067811865476))
        return x

    def _delta_up_configs():
        return [
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 4}, num_stages=2, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 4}, num_stages=2, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 4}, num_stages=2, num_warps=4),
            triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64, "GROUP_M": 4}, num_stages=2, num_warps=4),
            triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 4}, num_stages=2, num_warps=8),
        ]

    @triton.autotune(configs=_delta_up_configs(), key=["D", "K_act", "max_tile_size", "HAS_PERM"])
    @triton.jit
    def _indexed_delta_up_act_kernel(
        X_cur_ptr,
        X_ref_ptr,
        W_up_ptr,
        b1_ptr,
        active_idx_ptr,
        tile_offsets_ptr,
        perm_idx_ptr,
        DZ_ptr,
        B,
        N,
        D,
        K_act,
        G,
        max_tile_size,
        stride_xb,
        stride_xn,
        stride_xd,
        stride_rb,
        stride_rn,
        stride_rd,
        stride_wf,
        stride_wd,
        stride_ib,
        stride_ig,
        stride_ik,
        stride_zb,
        stride_zn,
        stride_zk,
        HAS_BIAS: tl.constexpr,
        HAS_PERM: tl.constexpr,
        SHARED_IDX_ACROSS_B: tl.constexpr,
        ACT_MODE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid_mn = tl.program_id(0)
        pid_g = tl.program_id(1)
        pid_b = tl.program_id(2)

        num_pid_m = tl.cdiv(max_tile_size, BLOCK_M)
        num_pid_n = tl.cdiv(K_act, BLOCK_N)

        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid_mn // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid_mn % num_pid_in_group) % group_size_m)
        pid_n = (pid_mn % num_pid_in_group) // group_size_m

        tile_start = tl.load(tile_offsets_ptr + pid_g)
        tile_end = tl.load(tile_offsets_ptr + pid_g + 1)
        tile_len = tile_end - tile_start
        m_local = pid_m * BLOCK_M
        if m_local >= tile_len:
            return

        offs_m_local = m_local + tl.arange(0, BLOCK_M)
        m_mask = offs_m_local < tile_len
        offs_m_perm = tile_start + offs_m_local
        offs_m_x = tl.load(perm_idx_ptr + offs_m_perm, mask=m_mask, other=0) if HAS_PERM else offs_m_perm

        offs_n_local = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n_local < K_act
        idx_b_off = 0 if SHARED_IDX_ACROSS_B else (pid_b * stride_ib)
        offs_f = tl.load(
            active_idx_ptr + idx_b_off + pid_g * stride_ig + offs_n_local * stride_ik,
            mask=n_mask,
            other=0,
        )

        x_cur_base = X_cur_ptr + pid_b * stride_xb
        x_ref_base = X_ref_ptr + pid_b * stride_rb

        acc_cur = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_ref = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, D, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < D
            mk_mask = m_mask[:, None] & k_mask[None, :]

            # Load W_up active rows ONLY ONCE and reuse for both X_cur and X_ref
            b_ptrs = W_up_ptr + offs_f[:, None] * stride_wf + offs_k[None, :] * stride_wd
            b = tl.load(b_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
            b_t = tl.trans(b)

            a_cur = tl.load(
                x_cur_base + offs_m_x[:, None] * stride_xn + offs_k[None, :] * stride_xd,
                mask=mk_mask,
                other=0.0,
            )
            acc_cur = tl.dot(a_cur, b_t, acc_cur)

            a_ref = tl.load(
                x_ref_base + offs_m_x[:, None] * stride_rn + offs_k[None, :] * stride_rd,
                mask=mk_mask,
                other=0.0,
            )
            acc_ref = tl.dot(a_ref, b_t, acc_ref)

        if HAS_BIAS:
            bias = tl.load(b1_ptr + offs_f, mask=n_mask, other=0.0).to(tl.float32)
            acc_cur = acc_cur + bias[None, :]
            acc_ref = acc_ref + bias[None, :]

        dz = _apply_act_fp32(acc_cur, ACT_MODE) - _apply_act_fp32(acc_ref, ACT_MODE)

        z_ptrs = (
            DZ_ptr
            + pid_b * stride_zb
            + offs_m_perm[:, None] * stride_zn
            + offs_n_local[None, :] * stride_zk
        )
        tl.store(z_ptrs, dz.to(DZ_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def _normalize_3d(x: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if x.ndim == 2:
        return x.unsqueeze(0), True
    return x, False


def indexed_delta_up_act(
    x_cur: torch.Tensor,
    x_ref: torch.Tensor,
    w_up_fd: torch.Tensor,
    active_idx: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tile_size: int,
    act_type: Literal["none", "gelu_tanh", "silu", "gelu"] = "gelu_tanh",
    b1: Optional[torch.Tensor] = None,
    perm_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-load dual-dot Triton kernel computing compact delta activations `Delta_Z`."""
    assert TRITON_AVAILABLE and x_cur.is_cuda
    xc, squeeze_b = _normalize_3d(x_cur)
    xr, _ = _normalize_3d(x_ref)
    xc = xc.contiguous()
    xr = xr.contiguous()
    B, N, D = xc.shape

    shared_idx = active_idx.ndim == 2
    if shared_idx:
        G, K_act = active_idx.shape
        stride_ib, stride_ig, stride_ik = 0, active_idx.stride(0), active_idx.stride(1)
    else:
        _, G, K_act = active_idx.shape
        stride_ib, stride_ig, stride_ik = active_idx.stride()

    dz = torch.empty((B, N, K_act), dtype=xc.dtype, device=xc.device)
    has_bias = b1 is not None
    has_perm = perm_idx is not None

    grid = lambda meta: (
        triton.cdiv(max_tile_size, meta["BLOCK_M"]) * triton.cdiv(K_act, meta["BLOCK_N"]),
        G,
        B,
    )
    _indexed_delta_up_act_kernel[grid](
        xc,
        xr,
        w_up_fd.contiguous(),
        b1.contiguous() if has_bias else xc,
        active_idx.contiguous(),
        tile_offsets.contiguous(),
        perm_idx.contiguous() if has_perm else tile_offsets,
        dz,
        B,
        N,
        D,
        K_act,
        G,
        int(max_tile_size),
        xc.stride(0),
        xc.stride(1),
        xc.stride(2),
        xr.stride(0),
        xr.stride(1),
        xr.stride(2),
        w_up_fd.stride(0),
        w_up_fd.stride(1),
        stride_ib,
        stride_ig,
        stride_ik,
        dz.stride(0),
        dz.stride(1),
        dz.stride(2),
        HAS_BIAS=has_bias,
        HAS_PERM=has_perm,
        SHARED_IDX_ACROSS_B=shared_idx,
        ACT_MODE=ACT_TO_CODE[act_type],
    )
    return dz.squeeze(0) if squeeze_b else dz


def delta_tile_ffn_triton(
    x_cur: torch.Tensor,
    x_ref: torch.Tensor,
    m_ref: torch.Tensor,
    w_up_fd: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_fd: torch.Tensor,
    active_idx: torch.Tensor,
    tile_offsets: torch.Tensor,
    max_tile_size: int,
    act_type: Literal["gelu_tanh", "silu", "gelu"] = "gelu_tanh",
    perm_idx: Optional[torch.Tensor] = None,
    k_sh: int = 0,
) -> torch.Tensor:
    """Compute `M_ref + (sigma(X_cur W_up_K + b1_K) - sigma(X_ref W_up_K + b1_K)) W_down_K`.

    Note: `b2` is intentionally omitted from Kernel 2 because it is already included
    inside the cached dense reference output `M_ref`!
    """
    dz = indexed_delta_up_act(
        x_cur=x_cur,
        x_ref=x_ref,
        w_up_fd=w_up_fd,
        active_idx=active_idx,
        tile_offsets=tile_offsets,
        max_tile_size=max_tile_size,
        act_type=act_type,
        b1=b1,
        perm_idx=perm_idx,
    )
    return indexed_down_epilogue(
        z=dz,
        w_down_fd=w_down_fd,
        active_idx=active_idx,
        tile_offsets=tile_offsets,
        max_tile_size=max_tile_size,
        k_sh=k_sh,
        b2=None,  # already contained inside m_ref!
        residual=m_ref,
        perm_idx=perm_idx,
    )
