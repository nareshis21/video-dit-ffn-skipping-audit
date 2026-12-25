"""Zero-A_cache Compressed Cross-Step Delta Tile-Grouped FFN (`DeltaTileFFN`).

Solves BOTH failure modes discovered in our real Wan 2.1-1.3B Phase 0 audit:
  1. Solves stateless zeroing's 45-60% L2 error (68% GELU negative lobe):
     Instead of replacing skipped neurons with `0`, we preserve their exact cached
     output contribution inside `M_ref` so the static negative lobe cancels out!
  2. Solves Chipmunk's 41.5-440.7 GB cross-step `A_cache` memory wall:
     Instead of caching `[B, N, F]` intermediate activations `A_cache`, we cache
     only `(X_ref, M_ref)` (each `[B, N, D]`) in BF16 or per-token symmetric INT8.
     - Wan 2.1-1.3B (D=1536, F=8960): 3.4x smaller (BF16) / 6.8x smaller (INT8)!
     - HunyuanVideo-13B (D=3072, F=12288): 2.5x smaller (BF16) / 5.0x smaller (INT8)!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_tile_ffn.kernels.triton_indexed_gemm import row_l2_sq_triton
from sparse_tile_ffn.tile_router import TilePartition, build_3d_grid_partition

from .kernels import TRITON_AVAILABLE, delta_tile_ffn_triton


@dataclass
class DeltaTileFFNConfig:
    skip_ratio: float = 0.70  # fraction of FFN channels skipped per delta step (0.60-0.85)
    tile_size: int = 512  # coarse compute-bound tile size (M_tile >= 512)
    anchor_ratio: float = 0.04  # rho = 4% hybrid drift-aware anchor probing per tile
    strided_fraction: float = 0.75  # 75% strided sub-grid + 25% highest-drift tokens
    alignment: int = 128  # Tensor Core channel alignment
    cache_dtype: Literal["bf16", "int8"] = "bf16"  # compression for (X_ref, M_ref)
    refresh_interval: int = 4  # dense refresh every R steps (or step 0, R, 2R, ...)
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh"
    use_triton: bool = True

    def resolve_k_act(self, d_ffn: int) -> int:
        raw = int(round((1.0 - self.skip_ratio) * d_ffn))
        k_act = max(self.alignment, int(round(raw / self.alignment)) * self.alignment)
        return min(d_ffn, k_act)


def quantize_int8_per_token(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token INT8 quantization: returns `(q_int8, scale_fp16)`."""
    xf = x.float()
    abs_max = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (abs_max / 127.0).to(torch.float16)
    q = torch.clamp(torch.round(xf / scale.float()), -127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def dequantize_int8_per_token(
    q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    return (q.float() * scale.float()).to(out_dtype).contiguous()


class DeltaCache:
    """Stores `(X_ref, M_ref)` per CFG role (`'cond'` / `'uncond'` / `'joint'`) in BF16 or INT8."""

    def __init__(self, cache_dtype: Literal["bf16", "int8"] = "bf16") -> None:
        self.cache_dtype = cache_dtype
        self._store: Dict[str, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]] = {}

    def clear(self) -> None:
        self._store.clear()

    def has(self, key: str) -> bool:
        return key in self._store

    def put(self, key: str, x_ref: torch.Tensor, m_ref: torch.Tensor) -> None:
        if self.cache_dtype == "int8":
            qx, sx = quantize_int8_per_token(x_ref)
            qm, sm = quantize_int8_per_token(m_ref)
            self._store[key] = (qx, qm, sx, sm)
        else:
            self._store[key] = (x_ref.detach().clone(), m_ref.detach().clone(), None, None)

    def get(self, key: str, out_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        x_buf, m_buf, sx, sm = self._store[key]
        if self.cache_dtype == "int8":
            assert sx is not None and sm is not None
            return dequantize_int8_per_token(x_buf, sx, out_dtype), dequantize_int8_per_token(m_buf, sm, out_dtype)
        return x_buf, m_buf

    def nbytes(self) -> int:
        total = 0
        for x_buf, m_buf, sx, sm in self._store.values():
            total += x_buf.numel() * x_buf.element_size()
            total += m_buf.numel() * m_buf.element_size()
            if sx is not None:
                total += sx.numel() * sx.element_size()
            if sm is not None:
                total += sm.numel() * sm.element_size()
        return total


def chipmunk_vs_ours_cache_bytes(
    num_layers: int,
    num_tokens: int,
    d_model: int,
    d_ffn: int,
    batch_size: int = 2,
    tile_size: int = 128,
) -> Dict[str, float]:
    """Exact theoretical cross-step cache comparison in GB (decimal)."""
    # Chipmunk BF16: T_m [B, N/c, F] + A_cache [B, N, F] + M_cache [B, N, D]
    cm_elems = num_layers * batch_size * ((num_tokens / tile_size) * d_ffn + num_tokens * (d_ffn + d_model))
    cm_gb = cm_elems * 2.0 / 1e9

    # Ours BF16: X_ref [B, N, D] + M_ref [B, N, D]
    ours_bf16_gb = num_layers * batch_size * num_tokens * (2 * d_model) * 2.0 / 1e9

    # Ours INT8: 2 * (1 byte q + 2/D bytes fp16 scale) per element
    ours_int8_gb = num_layers * batch_size * num_tokens * (2 * (d_model + 2)) / 1e9

    return {
        "chipmunk_bf16_gb": cm_gb,
        "ours_bf16_gb": ours_bf16_gb,
        "ours_int8_gb": ours_int8_gb,
        "ratio_bf16": cm_gb / ours_bf16_gb,
        "ratio_int8": cm_gb / ours_int8_gb,
    }


@torch.no_grad()
def select_drift_anchors(
    x_cur: torch.Tensor,
    x_ref: torch.Tensor,
    partition: TilePartition,
    anchor_ratio: float = 0.04,
    strided_fraction: float = 0.75,
    min_anchors: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select hybrid drift-aware anchors per tile: 75% strided + 25% highest `||X_cur - X_ref||_2` tokens.

    Directly targets moving foreground regions where activation delta concentrates!
    """
    squeeze_b = x_cur.ndim == 2
    xc = x_cur.unsqueeze(0) if squeeze_b else x_cur
    xr = x_ref.unsqueeze(0) if squeeze_b else x_ref
    B, N, D = xc.shape
    G = partition.num_tiles
    device = xc.device
    perm_long = partition.perm_idx.to(device=device, dtype=torch.long)

    # Drift magnitude per token (single fused kernel, zero [B, N, D] FP32 alloc!)
    drift_sq = row_l2_sq_triton((xc - xr).contiguous())  # [B, N]
    drift_perm = drift_sq.index_select(1, perm_long)

    if partition.is_uniform:
        m_tile = partition.max_tile_size
        m_anchor = max(min_anchors, min(m_tile, int(round(anchor_ratio * m_tile))))
        m_strided = max(1, min(m_anchor, int(round(strided_fraction * m_anchor))))
        m_top = m_anchor - m_strided

        stride_pos = torch.linspace(0, m_tile - 1, m_strided, device=device).long()
        stride_b = stride_pos.view(1, 1, m_strided).expand(B, G, m_strided)

        if m_top > 0:
            d_tiles = drift_perm.view(B, G, m_tile).clone()
            d_tiles.scatter_(dim=-1, index=stride_b, value=float("-inf"))
            top_pos = torch.topk(d_tiles, k=m_top, dim=-1, sorted=False).indices
            anchor_local = torch.cat([stride_b, top_pos], dim=-1)
        else:
            anchor_local = stride_b

        tile_base = (torch.arange(G, device=device, dtype=torch.long) * m_tile).view(1, G, 1)
        src_pos = perm_long[(tile_base + anchor_local).reshape(B, G * m_anchor)]
        g_idx = src_pos.unsqueeze(-1).expand(B, -1, D)
        ax_cur = torch.gather(xc, dim=1, index=g_idx)
        ax_ref = torch.gather(xr, dim=1, index=g_idx)
        tile_ids = torch.arange(G, device=device, dtype=torch.long).repeat_interleave(m_anchor)
        return (
            ax_cur.squeeze(0) if squeeze_b else ax_cur,
            ax_ref.squeeze(0) if squeeze_b else ax_ref,
            tile_ids,
        )

    # General ragged fallback
    offs = partition.tile_offsets.tolist()
    chosen: list[torch.Tensor] = []
    tids: list[torch.Tensor] = []
    for g in range(G):
        s, e = offs[g], offs[g + 1]
        sz = e - s
        if sz <= 0:
            continue
        m_anchor = max(min(min_anchors, sz), min(sz, int(round(anchor_ratio * sz))))
        m_strided = max(1, min(m_anchor, int(round(strided_fraction * m_anchor))))
        m_top = m_anchor - m_strided
        st_loc = torch.linspace(0, sz - 1, m_strided, device=device).long().unsqueeze(0).expand(B, m_strided)
        if m_top > 0:
            sub = drift_perm[:, s:e].clone()
            sub.scatter_(dim=-1, index=st_loc, value=float("-inf"))
            top_loc = torch.topk(sub, k=m_top, dim=-1, sorted=False).indices
            loc = torch.cat([st_loc, top_loc], dim=-1)
        else:
            loc = st_loc
        chosen.append(loc + s)
        tids.append(torch.full((m_anchor,), g, dtype=torch.long, device=device))

    src_pos = perm_long[torch.cat(chosen, dim=-1)]
    g_idx = src_pos.unsqueeze(-1).expand(B, -1, D)
    ax_cur = torch.gather(xc, dim=1, index=g_idx)
    ax_ref = torch.gather(xr, dim=1, index=g_idx)
    tile_ids = torch.cat(tids, dim=0)
    return (
        ax_cur.squeeze(0) if squeeze_b else ax_cur,
        ax_ref.squeeze(0) if squeeze_b else ax_ref,
        tile_ids,
    )


@torch.no_grad()
def predict_delta_active_idx(
    x_cur: torch.Tensor,
    x_ref: torch.Tensor,
    partition: TilePartition,
    w_up_fd: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_norms: torch.Tensor,
    k_act: int,
    anchor_ratio: float = 0.04,
    strided_fraction: float = 0.75,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
) -> torch.Tensor:
    """Output-norm-weighted **delta** salience on hybrid drift anchors -> `[G, K_act]` int32."""
    ax_cur, ax_ref, atids = select_drift_anchors(
        x_cur, x_ref, partition, anchor_ratio=anchor_ratio, strided_fraction=strided_fraction
    )
    squeeze_b = ax_cur.ndim == 2
    ac = ax_cur.unsqueeze(0) if squeeze_b else ax_cur
    ar = ax_ref.unsqueeze(0) if squeeze_b else ax_ref
    B, M, D = ac.shape
    G = partition.num_tiles
    F_dim = w_up_fd.shape[0]

    # Single batched GEMM for both cur and ref anchors
    both = torch.cat([ac.reshape(B * M, D), ar.reshape(B * M, D)], dim=0)
    pre = F.linear(both, w_up_fd, b1)
    if act_type == "gelu_tanh":
        z = F.gelu(pre, approximate="tanh")
    elif act_type == "silu":
        z = F.silu(pre)
    else:
        z = F.gelu(pre)

    z_cur, z_ref = z[: B * M], z[B * M :]
    dz = (z_cur - z_ref).view(B, M, F_dim)

    if M % G == 0 and atids[0].item() == 0 and atids[-1].item() == G - 1:
        sal = torch.linalg.vector_norm(dz.view(B, G, M // G, F_dim), dim=2, dtype=torch.float32)
    else:
        sq = (dz.float() ** 2)
        acc = torch.zeros(B, G, F_dim, dtype=torch.float32, device=ac.device)
        acc.scatter_add_(dim=1, index=atids.view(1, M, 1).expand(B, M, F_dim), src=sq)
        sal = torch.sqrt(acc.clamp_min(0.0))

    sal = sal * w_down_norms.to(device=sal.device, dtype=torch.float32).view(1, 1, F_dim)
    # Shared mask across batch dimension (CFG alignment if B > 1)
    sal_shared = sal.sum(dim=0)  # [G, F]
    idx = torch.topk(sal_shared, k=k_act, dim=-1, sorted=False).indices
    idx, _ = torch.sort(idx, dim=-1)
    return idx.to(torch.int32).contiguous()


class DeltaTileFFN(nn.Module):
    """Drop-in Zero-`A_cache` Compressed Delta Tile-Grouped FFN module."""

    def __init__(
        self,
        w_up: nn.Linear,
        w_down: nn.Linear,
        config: DeltaTileFFNConfig,
        layer_idx: int = 0,
        grid_thw: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        super().__init__()
        self.w_up = w_up
        self.w_down = w_down
        self.config = config
        self.layer_idx = layer_idx
        self.d_ffn, self.d_model = w_up.weight.shape
        self.enabled: bool = True

        w_down_fd = self.w_down.weight.detach().T.contiguous()
        self.register_buffer("w_down_fd", w_down_fd, persistent=False)
        self.register_buffer(
            "w_down_norms", torch.linalg.vector_norm(w_down_fd.float(), dim=-1), persistent=False
        )

        self.cache = DeltaCache(cache_dtype=config.cache_dtype)
        self._grid_thw = grid_thw
        self._partition_cache: Dict[Tuple[int, int, int, str], TilePartition] = {}
        self._force_refresh: bool = True
        self._role: str = "joint"
        self.num_refresh_calls: int = 0
        self.num_delta_calls: int = 0

    def set_step_mode(self, role: str, force_refresh: bool) -> None:
        self._role = role
        self._force_refresh = force_refresh

    def set_grid_thw(self, grid_thw: Tuple[int, int, int]) -> None:
        self._grid_thw = grid_thw

    def clear_cache(self) -> None:
        self.cache.clear()
        self._force_refresh = True

    def _get_partition(self, x: torch.Tensor) -> TilePartition:
        n = x.shape[-2]
        thw = self._grid_thw if (self._grid_thw is not None and self._grid_thw[0] * self._grid_thw[1] * self._grid_thw[2] == n) else (1, 1, n)
        key = (thw[0], thw[1], thw[2], str(x.device))
        if key not in self._partition_cache:
            self._partition_cache[key] = build_3d_grid_partition(
                thw, target_tile_size=self.config.tile_size, device=x.device
            )
        return self._partition_cache[key]

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self.w_down_fd.device != self.w_down.weight.device
            or self.w_down_fd.dtype != self.w_down.weight.dtype
        ):
            self.w_down_fd = self.w_down.weight.detach().T.contiguous()
            self.w_down_norms = torch.linalg.vector_norm(self.w_down_fd.float(), dim=-1)

        if not self.enabled or self._force_refresh or not self.cache.has(self._role):
            # Dense refresh step: compute exact Y_ref and cache ONLY (X_ref, M_ref) — ZERO A_cache!
            pre = F.linear(x, self.w_up.weight, self.w_up.bias)
            if self.config.act_type == "gelu_tanh":
                z = F.gelu(pre, approximate="tanh")
            elif self.config.act_type == "silu":
                z = F.silu(pre)
            else:
                z = F.gelu(pre)
            y = F.linear(z, self.w_down.weight, self.w_down.bias)
            if self.enabled:
                self.cache.put(self._role, x, y)
                self.num_refresh_calls += 1
            return y

        # Sparse delta step using single-load dual-dot Triton kernel + zero-copy down epilogue
        x_ref, m_ref = self.cache.get(self._role, out_dtype=x.dtype)
        part = self._get_partition(x)
        k_act = self.config.resolve_k_act(self.d_ffn)

        active_idx = predict_delta_active_idx(
            x_cur=x,
            x_ref=x_ref,
            partition=part,
            w_up_fd=self.w_up.weight,
            b1=self.w_up.bias,
            w_down_norms=self.w_down_norms,
            k_act=k_act,
            anchor_ratio=self.config.anchor_ratio,
            strided_fraction=self.config.strided_fraction,
            act_type=self.config.act_type,
        )
        self.num_delta_calls += 1

        if self.config.use_triton and TRITON_AVAILABLE and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16):
            return delta_tile_ffn_triton(
                x_cur=x,
                x_ref=x_ref,
                m_ref=m_ref,
                w_up_fd=self.w_up.weight.contiguous(),
                b1=self.w_up.bias,
                w_down_fd=self.w_down_fd,
                active_idx=active_idx,
                tile_offsets=part.tile_offsets,
                max_tile_size=part.max_tile_size,
                act_type=self.config.act_type,
                perm_idx=part.perm_idx,
            )

        # Pure-PyTorch fallback reference (for CPU tests)
        squeeze_b = x.ndim == 2
        xc = x.unsqueeze(0) if squeeze_b else x
        xr = x_ref.unsqueeze(0) if squeeze_b else x_ref
        mr = m_ref.unsqueeze(0) if squeeze_b else m_ref
        B, N, D = xc.shape
        out = mr.clone()
        perm = part.perm_idx.long()
        offs = part.tile_offsets.tolist()
        for g in range(part.num_tiles):
            tok_idx = perm[offs[g] : offs[g + 1]]
            ch_idx = active_idx[g].long()
            wu = self.w_up.weight.index_select(0, ch_idx)
            wd = self.w_down_fd.index_select(0, ch_idx)
            b1_s = self.w_up.bias.index_select(0, ch_idx) if self.w_up.bias is not None else None
            p_cur = F.linear(xc[:, tok_idx], wu, b1_s)
            p_ref = F.linear(xr[:, tok_idx], wu, b1_s)
            dz = F.gelu(p_cur, approximate="tanh") - F.gelu(p_ref, approximate="tanh")
            out[:, tok_idx] = mr[:, tok_idx] + (dz.float() @ wd.float()).to(out.dtype)
        return out.squeeze(0) if squeeze_b else out


class DeltaTileFFNController:
    def __init__(self, modules: List[DeltaTileFFN], originals: List[Tuple[nn.Module, str, nn.Module]]) -> None:
        self.modules = modules
        self._originals = originals

    def set_step(self, step_idx: int, role: str = "joint", force_refresh: Optional[bool] = None) -> None:
        if force_refresh is None:
            r = self.modules[0].config.refresh_interval if self.modules else 4
            force_refresh = (step_idx == 0) or (step_idx % r == 0)
        for m in self.modules:
            m.set_step_mode(role=role, force_refresh=force_refresh)

    def clear_caches(self) -> None:
        for m in self.modules:
            m.clear_cache()

    def total_cache_gb(self) -> float:
        return sum(m.cache.nbytes() for m in self.modules) / 1e9

    def restore(self) -> None:
        for parent, attr, orig in self._originals:
            setattr(parent, attr, orig)


def enable_delta_tile_ffn(
    model: nn.Module,
    config: DeltaTileFFNConfig,
    grid_thw: Optional[Tuple[int, int, int]] = None,
) -> DeltaTileFFNController:
    """Replace Diffusers FeedForward blocks (`blk.ffn`) with `DeltaTileFFN`."""
    blocks = getattr(model, "blocks", None)
    assert isinstance(blocks, nn.ModuleList), "Expected model with .blocks ModuleList"
    mods: List[DeltaTileFFN] = []
    origs: List[Tuple[nn.Module, str, nn.Module]] = []
    for l_idx, blk in enumerate(blocks):
        if not hasattr(blk, "ffn"):
            continue
        sub = blk.ffn
        if hasattr(sub, "net") and len(sub.net) >= 3 and hasattr(sub.net[0], "proj"):
            w_up, w_down = sub.net[0].proj, sub.net[2]
            dm = DeltaTileFFN(w_up=w_up, w_down=w_down, config=config, layer_idx=l_idx, grid_thw=grid_thw)
            origs.append((blk, "ffn", sub))
            blk.ffn = dm
            mods.append(dm)
    return DeltaTileFFNController(mods, origs)
