"""Reference PyTorch and Naive 3D-Copy Baselines for Verification & Benchmarking.

Provides:
  1. `dense_ffn_cublas`: Standard dense cuBLAS FFN baseline.
  2. `pytorch_indexed_ffn_ref`: Exact mathematical reference for tile-grouped indexed FFN
     with all epilogue terms (norm_scale, b2, delta_b2, AdaLN gate, residual, unpermute).
  3. `naive_3d_grouped_ffn`: Simulates the PyTorch `torch._grouped_mm` 3D weight
     materialization pattern `[G, D, K_act]` + `[G, K_act, D]` to empirically reproduce
     the HBM copy cliff (Audit Correction #4).
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn.functional as F

from ..tile_router import TilePartition


def _apply_act(
    pre_up: torch.Tensor,
    pre_gate: Optional[torch.Tensor] = None,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
) -> torch.Tensor:
    if pre_gate is None:
        if act_type == "gelu_tanh":
            return F.gelu(pre_up, approximate="tanh")
        if act_type == "gelu":
            return F.gelu(pre_up)
        if act_type == "silu":
            return F.silu(pre_up)
        raise ValueError(f"Unknown act_type: {act_type}")
    if act_type == "silu":
        return F.silu(pre_gate) * pre_up
    if act_type == "gelu_tanh":
        return F.gelu(pre_gate, approximate="tanh") * pre_up
    if act_type == "gelu":
        return F.gelu(pre_gate) * pre_up
    raise ValueError(f"Unknown gated act_type: {act_type}")


@torch.no_grad()
def dense_ffn_cublas(
    x: torch.Tensor,
    w_up_fd: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_df: torch.Tensor,
    b2: Optional[torch.Tensor],
    w_gate_fd: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
    adaln_gate: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Standard dense cuBLAS FFN forward pass."""
    pre_up = F.linear(x, w_up_fd, b1)
    pre_gate = F.linear(x, w_gate_fd, b_gate) if w_gate_fd is not None else None
    z = _apply_act(pre_up, pre_gate, act_type=act_type)
    y = F.linear(z, w_down_df, b2)
    if adaln_gate is not None:
        if adaln_gate.ndim == 2 and y.ndim == 3:
            y = y * adaln_gate.unsqueeze(1)
        else:
            y = y * adaln_gate
    if residual is not None:
        y = y + residual
    return y


@torch.no_grad()
def pytorch_indexed_ffn_ref(
    x_orig: torch.Tensor,
    w_up_fd: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_fd: torch.Tensor,
    b2: Optional[torch.Tensor],
    active_idx: torch.Tensor,
    partition: TilePartition,
    w_gate_fd: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
    norm_scale: Optional[torch.Tensor] = None,
    delta_b2: Optional[torch.Tensor] = None,
    adaln_gate: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    unpermute: bool = True,
    fp32_math: bool = False,
) -> torch.Tensor:
    """Exact ground-truth reference for zero-copy tile-grouped indexed FFN.

    Args:
        x_orig: `[B, N, D]` or `[N, D]` in original token order (if `unpermute=True`)
            or already tile-permuted order (if `unpermute=False`).
        w_up_fd: `[F, D]` up-projection weight.
        w_down_fd: `[F, D]` transposed down-projection weight (row j = W_down[j, :]).
        active_idx: `[G, K_act]` (shared across B) or `[B, G, K_act]` int32.
    """
    squeeze_b = x_orig.ndim == 2
    x_3d = x_orig.unsqueeze(0) if squeeze_b else x_orig
    B, N, D = x_3d.shape
    G = partition.num_tiles
    out_dtype = x_3d.dtype

    perm_long = partition.perm_idx.long()
    x_perm = x_3d.index_select(1, perm_long) if unpermute else x_3d

    y_perm = torch.empty(B, N, D, dtype=torch.float32 if fp32_math else out_dtype, device=x_3d.device)
    offs = partition.tile_offsets.tolist()

    shared_idx = active_idx.ndim == 2
    for b in range(B):
        for g in range(G):
            s, e = offs[g], offs[g + 1]
            if e <= s:
                continue
            idx = (active_idx[g] if shared_idx else active_idx[b, g]).long()
            xt = x_perm[b, s:e]
            wu = w_up_fd.index_select(0, idx)
            wd = w_down_fd.index_select(0, idx)
            b1_s = b1.index_select(0, idx) if b1 is not None else None
            wg = w_gate_fd.index_select(0, idx) if w_gate_fd is not None else None
            bg_s = b_gate.index_select(0, idx) if b_gate is not None else None

            if fp32_math:
                pre_up = F.linear(xt.float(), wu.float(), b1_s.float() if b1_s is not None else None)
                pre_g = F.linear(xt.float(), wg.float(), bg_s.float() if bg_s is not None else None) if wg is not None else None
                z = _apply_act(pre_up, pre_g, act_type=act_type)
                yt = z @ wd.float()
            else:
                pre_up = F.linear(xt, wu, b1_s)
                pre_g = F.linear(xt, wg, bg_s) if wg is not None else None
                z = _apply_act(pre_up.float(), pre_g.float() if pre_g is not None else None, act_type=act_type).to(out_dtype)
                yt = (z.float() @ wd.float()).to(out_dtype)

            yt_f = yt.float()
            if norm_scale is not None:
                sc = norm_scale[g] if norm_scale.ndim == 1 else norm_scale[b, g]
                yt_f = yt_f * sc.float()
            if b2 is not None:
                yt_f = yt_f + b2.float()
            if delta_b2 is not None:
                db = delta_b2[g] if delta_b2.ndim == 2 else delta_b2[b, g]
                yt_f = yt_f + db.float()
            y_perm[b, s:e] = yt_f if fp32_math else yt_f.to(out_dtype)

    if unpermute:
        y_out = torch.empty_like(y_perm)
        y_out.index_copy_(1, perm_long, y_perm)
    else:
        y_out = y_perm

    y_f = y_out.float()
    if adaln_gate is not None:
        g_t = adaln_gate.unsqueeze(0) if (squeeze_b and adaln_gate.ndim == 2) else adaln_gate
        if g_t.ndim == 2:
            y_f = y_f * g_t.unsqueeze(1).float()
        elif g_t.ndim == 1:
            y_f = y_f * g_t.view(1, 1, D).float()
        else:
            y_f = y_f * g_t.float()
    if residual is not None:
        r_t = residual.unsqueeze(0) if squeeze_b else residual
        y_f = y_f + r_t.float()

    res = y_f.to(out_dtype)
    return res.squeeze(0) if squeeze_b else res


@torch.no_grad()
def naive_3d_grouped_ffn(
    x_perm: torch.Tensor,
    w_up_fd: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_fd: torch.Tensor,
    b2: Optional[torch.Tensor],
    active_idx: torch.Tensor,
    partition: TilePartition,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
) -> torch.Tensor:
    """Naive `torch._grouped_mm` / `torch.bmm` baseline that materializes 3D weights.

    Explicitly constructs `[G, K_act, D]` and `[G, D, K_act]` tensors in HBM before
    calling batched GEMM (`torch.bmm` for uniform tiles), demonstrating the exact
    `4 * G * D * K_act * b` HBM Read+Write copy cliff analyzed in Audit Correction #4.
    """
    assert partition.is_uniform, "naive_3d_grouped_ffn requires uniform tiles for bmm"
    squeeze_b = x_perm.ndim == 2
    x_3d = x_perm.unsqueeze(0) if squeeze_b else x_perm
    B, N, D = x_3d.shape
    G = partition.num_tiles
    M_tile = partition.max_tile_size
    assert active_idx.ndim == 2, "Expects shared [G, K_act] active_idx"
    K_act = active_idx.shape[1]

    idx_long = active_idx.long()  # [G, K_act]
    # 3D weight materialization (causes 4 * G * D * K_act * b HBM R+W traffic!)
    w_up_3d = w_up_fd[idx_long].transpose(1, 2).contiguous()  # [G, D, K_act]
    w_down_3d = w_down_fd[idx_long].contiguous()  # [G, K_act, D]
    b1_3d = b1[idx_long] if b1 is not None else None  # [G, K_act]

    outs = []
    for b in range(B):
        xg = x_3d[b].view(G, M_tile, D)
        pre = torch.bmm(xg, w_up_3d)  # [G, M_tile, K_act]
        if b1_3d is not None:
            pre = pre + b1_3d.unsqueeze(1)
        z = _apply_act(pre, None, act_type=act_type)
        y = torch.bmm(z, w_down_3d)  # [G, M_tile, D]
        if b2 is not None:
            y = y + b2.view(1, 1, D)
        outs.append(y.view(N, D))
    out = torch.stack(outs, dim=0)
    return out.squeeze(0) if squeeze_b else out
