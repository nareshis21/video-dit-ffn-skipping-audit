"""Stage 2: Hybrid Anchor Probing, Output-Norm Salience, CFG Mask Alignment,
Training-Free Error Compensation, and Delta-Triggered Mask Reuse.

Implements the exact equations from Sections 3, 4, and 5 of
`Video DiT FFN Skipping Feasibility.md`:
  - Output-norm-weighted salience: E_{l,g,j} = ||Z_{g,:,j}||_2 * ||W_{down,j,:}||_2
  - Hybrid anchor probing: 75% strided 3D sub-grid + 25% top-L2-norm tokens per tile
  - Static shared hot core K_sh (indices 0..K_sh-1) + dynamic top-K_dyn over K_sh..F-1
  - CFG shared mask alignment: K_g^shared = K_sh U Top-K_dyn(E_cond + E_uncond)
  - Offline mean bias compensation: Delta b_{2,g} = sum_{j not in K_g} mu_j W_{down,j,:}
  - Online energy-preserving norm rescaling (RT-Lynx adapted):
      s_g = clamp(sqrt(sum_{j=1}^F E^2 / (sum_{j in K_g} E^2 + eps)), 1.0, 1.15)
  - Delta-triggered mask reuse with Wan 2.2 dual-expert boundary flushes
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import torch
import torch.nn.functional as F

from .kernels.triton_indexed_gemm import row_l2_sq_triton
from .tile_router import TilePartition


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Exact tanh-approximate GELU used in Wan 2.1/2.2, HunyuanVideo, and CogVideoX."""
    return F.gelu(x, approximate="tanh")


def apply_ffn_activation(
    pre_up: torch.Tensor,
    pre_gate: Optional[torch.Tensor] = None,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
) -> torch.Tensor:
    """Apply 2-matrix GELU or 3-matrix gated SwiGLU / GEGLU activation."""
    if pre_gate is None:
        if act_type == "gelu_tanh":
            return gelu_tanh(pre_up)
        if act_type == "gelu":
            return F.gelu(pre_up)
        if act_type == "silu":
            return F.silu(pre_up)
        raise ValueError(f"Unknown act_type: {act_type}")
    # Gated FFN: sigma(X W_gate) * (X W_up)
    if act_type == "silu":
        return F.silu(pre_gate) * pre_up
    if act_type == "gelu_tanh":
        return gelu_tanh(pre_gate) * pre_up
    if act_type == "gelu":
        return F.gelu(pre_gate) * pre_up
    raise ValueError(f"Unknown gated act_type: {act_type}")


@dataclass
class MaskConfig:
    skip_ratio: float = 0.65
    hot_core_ratio: float = 0.05  # 5%-10% static L2-pinned hot core
    anchor_ratio: float = 0.04  # rho = 3%-5% hybrid anchor tokens per tile
    strided_fraction: float = 0.75  # 75% strided 3D sub-grid + 25% top-L2-norm
    alignment: int = 128  # Tensor Core active width alignment
    use_output_norm: bool = True  # Output-norm salience vs raw magnitude ablation
    cfg_aligned: bool = True  # Shared mask across cond & uncond passes
    enable_mean_bias_comp: bool = False  # Offline Delta b_{2,g} compensation
    enable_norm_rescale: bool = False  # Online clamped energy-preserving scale s_g
    norm_rescale_min: float = 1.0
    norm_rescale_max: float = 1.15
    reuse_threshold: float = 0.0  # >0 enables delta-triggered mask reuse
    dual_expert_flush_boundaries: Tuple[float, ...] = (0.875, 0.90)
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh"

    def resolve_widths(self, d_ffn: int, override_k_act: Optional[int] = None) -> Tuple[int, int, int]:
        """Return (k_act, k_sh, k_dyn) with k_act aligned to `self.alignment`."""
        align = self.alignment
        if override_k_act is not None:
            k_act = int(override_k_act)
        else:
            raw = int(round((1.0 - self.skip_ratio) * d_ffn))
            k_act = max(align, int(round(raw / align)) * align)
        k_act = max(align, min(d_ffn, k_act))
        if d_ffn % align == 0:
            k_act = min(d_ffn, max(align, (k_act // align) * align))

        if self.hot_core_ratio <= 0.0:
            k_sh = 0
        else:
            k_sh = int(round(self.hot_core_ratio * d_ffn))
            k_sh = min(k_act, max(0, k_sh))
        k_dyn = k_act - k_sh
        return k_act, k_sh, k_dyn


@dataclass
class MaskPrediction:
    """Output of Stage 2 mask prediction consumed directly by Triton Kernels 1 & 2."""

    active_idx: torch.Tensor  # [G, K_act] int32 (or [B, G, K_act] if unaligned CFG)
    k_act: int
    k_sh: int
    salience: torch.Tensor  # [G, F] (or [B, G, F]) float32
    norm_scale: Optional[torch.Tensor] = None  # [G] (or [B, G]) float32
    delta_b2: Optional[torch.Tensor] = None  # [G, D] (or [B, G, D]) dtype of model
    reused_tile_fraction: float = 0.0


@torch.no_grad()
def select_hybrid_anchors(
    x: torch.Tensor,
    partition: TilePartition,
    anchor_ratio: float = 0.04,
    strided_fraction: float = 0.75,
    min_anchors: int = 4,
    x_is_permuted: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select hybrid anchors per tile: 75% strided 3D sub-grid + 25% top-L2-norm tokens.

    When `x_is_permuted=False`, selects anchor indices in tile order and maps them
    through `partition.perm_idx` to gather ONLY the ~4% anchor rows directly from `x`
    without ever allocating a full `[B, N, D]` permuted copy in HBM.

    Args:
        x: Tokens `[B, N, D]` or `[N, D]` (tile-permuted if `x_is_permuted=True`, else original order).
        partition: TilePartition describing tile boundaries.
        anchor_ratio: Fraction rho of tokens per tile used as anchors (0.02 - 0.10).
        strided_fraction: Fraction of anchors chosen via strided sub-grid (default 0.75).
        min_anchors: Minimum anchors per tile.
        x_is_permuted: Whether `x` is already ordered by `partition.perm_idx`.

    Returns:
        anchor_x: Packed anchor activations `[B, M_total, D]` (or `[M_total, D]` if 2D input).
        anchor_tile_ids: `[M_total]` int64 mapping each anchor row back to tile `g in [0, G)`.
    """
    squeeze_batch = x.ndim == 2
    if squeeze_batch:
        x = x.unsqueeze(0)
    B, N, D = x.shape
    G = partition.num_tiles
    device = x.device
    perm_long = None if x_is_permuted else partition.perm_idx.to(device=device, dtype=torch.long)

    if partition.is_uniform:
        m_tile = partition.max_tile_size
        m_anchor = max(min_anchors, min(m_tile, int(round(anchor_ratio * m_tile))))
        m_strided = max(1, min(m_anchor, int(round(strided_fraction * m_anchor))))
        m_top = m_anchor - m_strided

        stride_pos = torch.linspace(0, m_tile - 1, m_strided, device=device).long()
        stride_pos_b = stride_pos.view(1, 1, m_strided).expand(B, G, m_strided)

        if m_top > 0:
            norms_sq_flat = row_l2_sq_triton(x)  # [B, N] FP32 with zero [B, N, D] FP32 alloc
            if not x_is_permuted:
                assert perm_long is not None
                norms_sq_flat = norms_sq_flat.index_select(1, perm_long)
            norms_sq = norms_sq_flat.view(B, G, m_tile).clone()
            norms_sq.scatter_(
                dim=-1,
                index=stride_pos_b,
                value=float("-inf"),
            )
            top_pos = torch.topk(norms_sq, k=m_top, dim=-1, sorted=False).indices  # [B, G, m_top]
            anchor_local = torch.cat([stride_pos_b, top_pos], dim=-1)  # [B, G, m_anchor]
        else:
            anchor_local = stride_pos_b

        tile_base = (torch.arange(G, device=device, dtype=torch.long) * m_tile).view(1, G, 1)
        perm_pos = (tile_base + anchor_local).reshape(B, G * m_anchor)
        src_pos = perm_pos if x_is_permuted else perm_long[perm_pos]
        anchors = torch.gather(x, dim=1, index=src_pos.unsqueeze(-1).expand(B, -1, D))
        tile_ids = torch.arange(G, device=device, dtype=torch.long).repeat_interleave(m_anchor)
        return (anchors.squeeze(0) if squeeze_batch else anchors), tile_ids

    # General ragged tile path (e.g. k-means clusters or non-divisible 3D grids)
    offsets = partition.tile_offsets.tolist()
    norms_all = row_l2_sq_triton(x)  # [B, N]
    if not x_is_permuted:
        assert perm_long is not None
        norms_all = norms_all.index_select(1, perm_long)
    chosen_perm: list[torch.Tensor] = []
    tile_id_parts: list[torch.Tensor] = []

    for g in range(G):
        s, e = offsets[g], offsets[g + 1]
        sz = e - s
        if sz <= 0:
            continue
        m_anchor = max(min(min_anchors, sz), min(sz, int(round(anchor_ratio * sz))))
        m_strided = max(1, min(m_anchor, int(round(strided_fraction * m_anchor))))
        m_top = m_anchor - m_strided

        stride_local = torch.linspace(0, sz - 1, m_strided, device=device).long()
        stride_b = stride_local.unsqueeze(0).expand(B, m_strided)
        if m_top > 0:
            sub_norms = norms_all[:, s:e].clone()
            sub_norms.scatter_(dim=-1, index=stride_b, value=float("-inf"))
            top_local = torch.topk(sub_norms, k=m_top, dim=-1, sorted=False).indices
            local_pos = torch.cat([stride_b, top_local], dim=-1)
        else:
            local_pos = stride_b
        chosen_perm.append(local_pos + s)
        tile_id_parts.append(torch.full((m_anchor,), g, dtype=torch.long, device=device))

    perm_pos = torch.cat(chosen_perm, dim=-1)  # [B, M_total]
    src_pos = perm_pos if x_is_permuted else perm_long[perm_pos]
    anchor_x = torch.gather(
        x, dim=1, index=src_pos.unsqueeze(-1).expand(B, -1, D)
    )
    anchor_tile_ids = torch.cat(tile_id_parts, dim=0)
    return (anchor_x.squeeze(0) if squeeze_batch else anchor_x), anchor_tile_ids


@torch.no_grad()
def compute_anchor_salience(
    anchor_x: torch.Tensor,
    anchor_tile_ids: torch.Tensor,
    num_tiles: int,
    w_up_fd: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_norms: Optional[torch.Tensor],
    w_gate_fd: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
    use_output_norm: bool = True,
) -> torch.Tensor:
    """Compute per-tile channel salience from packed anchor tokens via a single GEMM.

    E_hat_{l,g,j} = ||sigma(X_{A_g} W_{up,:,j} + b_{1,j})||_2 * ||W_{down,j,:}||_2.

    Args:
        anchor_x: `[B, M_total, D]` or `[M_total, D]` anchor tokens.
        anchor_tile_ids: `[M_total]` int64 tile IDs in `[0, G)`.
        w_up_fd: Weight matrix `[F, D]` (row j is W_{up,:,j}^T, i.e. nn.Linear.weight).
        b1: Optional bias `[F]`.
        w_down_norms: Precomputed `[F]` vector norms `||W_{down,j,:}||_2`.
    Returns:
        salience: `[B, G, F]` (or `[G, F]` if 2D input) float32 tensor.
    """
    squeeze_batch = anchor_x.ndim == 2
    if squeeze_batch:
        anchor_x = anchor_x.unsqueeze(0)
    B, M, D = anchor_x.shape
    F_dim = w_up_fd.shape[0]

    # Single cuBLAS GEMM for all batches & tiles
    flat_x = anchor_x.reshape(B * M, D)
    pre_up = F.linear(flat_x, w_up_fd, b1)
    pre_gate = F.linear(flat_x, w_gate_fd, b_gate) if w_gate_fd is not None else None
    z_act = apply_ffn_activation(pre_up, pre_gate, act_type=act_type)

    # Fast uniform reshape vs general scatter_add_ reduction (avoids full FP32 z_act copy)
    if M % num_tiles == 0 and (
        anchor_tile_ids[0].item() == 0 and anchor_tile_ids[-1].item() == num_tiles - 1
    ):
        per_tile = M // num_tiles
        salience = torch.linalg.vector_norm(
            z_act.view(B, num_tiles, per_tile, F_dim), dim=2, dtype=torch.float32
        )
    else:
        z_sq = (z_act.float() ** 2).view(B, M, F_dim)
        tile_sq_sum = torch.zeros(B, num_tiles, F_dim, dtype=torch.float32, device=anchor_x.device)
        idx = anchor_tile_ids.view(1, M, 1).expand(B, M, F_dim)
        tile_sq_sum.scatter_add_(dim=1, index=idx, src=z_sq)
        salience = torch.sqrt(tile_sq_sum.clamp_min(0.0))
    if use_output_norm and w_down_norms is not None:
        salience = salience * w_down_norms.to(device=salience.device, dtype=torch.float32).view(1, 1, F_dim)
    return salience.squeeze(0) if squeeze_batch else salience


@torch.no_grad()
def compute_oracle_salience(
    x_perm: torch.Tensor,
    partition: TilePartition,
    w_up_fd: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_norms: Optional[torch.Tensor],
    w_gate_fd: Optional[torch.Tensor] = None,
    b_gate: Optional[torch.Tensor] = None,
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
    use_output_norm: bool = True,
) -> torch.Tensor:
    """Exact full-token oracle salience E_{l,g,j} = ||Z_{g,:,j}||_2 * ||W_{down,j,:}||_2."""
    squeeze_batch = x_perm.ndim == 2
    if squeeze_batch:
        x_perm = x_perm.unsqueeze(0)
    B, N, D = x_perm.shape
    F_dim = w_up_fd.shape[0]
    G = partition.num_tiles

    flat_x = x_perm.reshape(B * N, D)
    pre_up = F.linear(flat_x, w_up_fd, b1)
    pre_gate = F.linear(flat_x, w_gate_fd, b_gate) if w_gate_fd is not None else None
    z_act = apply_ffn_activation(pre_up, pre_gate, act_type=act_type).float()
    z_sq = (z_act * z_act).view(B, N, F_dim)

    if partition.is_uniform:
        tile_sq_sum = z_sq.view(B, G, partition.max_tile_size, F_dim).sum(dim=2)
    else:
        tile_sq_sum = torch.zeros(B, G, F_dim, dtype=torch.float32, device=x_perm.device)
        offs = partition.tile_offsets.tolist()
        for g in range(G):
            tile_sq_sum[:, g] = z_sq[:, offs[g] : offs[g + 1]].sum(dim=1)

    sal = torch.sqrt(tile_sq_sum.clamp_min(0.0))
    if use_output_norm and w_down_norms is not None:
        sal = sal * w_down_norms.to(device=sal.device, dtype=torch.float32).view(1, 1, F_dim)
    return sal.squeeze(0) if squeeze_batch else sal


@torch.no_grad()
def compute_svd_proxy_salience(
    x_perm: torch.Tensor,
    partition: TilePartition,
    u_dr: torch.Tensor,
    v_fr: torch.Tensor,
    b1: Optional[torch.Tensor],
    w_down_norms: Optional[torch.Tensor],
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh",
    use_output_norm: bool = True,
) -> torch.Tensor:
    """Rank-r SVD proxy baseline for W_up ~ U V^T (Phase 0 Stage 3 comparison).

    Args:
        u_dr: `[D, r]` factor.
        v_fr: `[F, r]` factor so `X @ W_up^T ~ (X @ U) @ V^T`.
    """
    squeeze_batch = x_perm.ndim == 2
    if squeeze_batch:
        x_perm = x_perm.unsqueeze(0)
    B, N, D = x_perm.shape
    F_dim = v_fr.shape[0]
    G = partition.num_tiles

    flat_x = x_perm.reshape(B * N, D).to(u_dr.dtype)
    low_rank = flat_x @ u_dr  # [B*N, r]
    pre_up = low_rank @ v_fr.T  # [B*N, F]
    if b1 is not None:
        pre_up = pre_up + b1.to(pre_up.dtype)
    z_act = apply_ffn_activation(pre_up, None, act_type=act_type).float()
    z_sq = (z_act * z_act).view(B, N, F_dim)

    if partition.is_uniform:
        tile_sq_sum = z_sq.view(B, G, partition.max_tile_size, F_dim).sum(dim=2)
    else:
        tile_sq_sum = torch.zeros(B, G, F_dim, dtype=torch.float32, device=x_perm.device)
        offs = partition.tile_offsets.tolist()
        for g in range(G):
            tile_sq_sum[:, g] = z_sq[:, offs[g] : offs[g + 1]].sum(dim=1)

    sal = torch.sqrt(tile_sq_sum.clamp_min(0.0))
    if use_output_norm and w_down_norms is not None:
        sal = sal * w_down_norms.to(device=sal.device, dtype=torch.float32).view(1, 1, F_dim)
    return sal.squeeze(0) if squeeze_batch else sal


class TileMaskPredictor:
    """Stateless (or optional tiny-anchor delta-reusing) per-tile channel mask predictor."""

    def __init__(self, config: MaskConfig, d_ffn: int) -> None:
        self.config = config
        self.d_ffn = d_ffn
        # Optional lightweight anchor state ONLY used if reuse_threshold > 0
        self._prev_anchors: Optional[torch.Tensor] = None
        self._prev_active_idx: Optional[torch.Tensor] = None
        self._prev_norm_scale: Optional[torch.Tensor] = None
        self._prev_t_frac: Optional[float] = None

    def flush_cache(self) -> None:
        """Forcibly flush delta-reuse anchor cache (e.g. at Wan 2.2 dual-expert boundary)."""
        self._prev_anchors = None
        self._prev_active_idx = None
        self._prev_norm_scale = None

    def maybe_flush_dual_expert(self, t_frac: Optional[float]) -> bool:
        """Flush cached masks whenever crossing a dual-expert boundary (0.875 / 0.90)."""
        if t_frac is None:
            return False
        flushed = False
        if self._prev_t_frac is not None:
            for bnd in self.config.dual_expert_flush_boundaries:
                if (self._prev_t_frac > bnd >= t_frac) or (self._prev_t_frac < bnd <= t_frac):
                    self.flush_cache()
                    flushed = True
                    break
        self._prev_t_frac = t_frac
        return flushed

    @torch.no_grad()
    def _select_indices_from_salience(
        self,
        salience: torch.Tensor,  # [..., G, F]
        k_act: int,
        k_sh: int,
        k_dyn: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Build [..., G, K_act] int32 active indices and optional online norm scales."""
        device = salience.device
        prefix_shape = salience.shape[:-1]  # (G,) or (B, G)

        if k_sh > 0:
            hot = torch.arange(k_sh, dtype=torch.int32, device=device)
            hot = hot.view(*([1] * len(prefix_shape)), k_sh).expand(*prefix_shape, k_sh)
        else:
            hot = None

        if k_dyn > 0:
            dyn_sal = salience[..., k_sh:]  # strictly excludes hot core 0..k_sh-1
            dyn_local = torch.topk(dyn_sal, k=k_dyn, dim=-1, sorted=False).indices
            dyn = (dyn_local + k_sh).to(torch.int32)
            # Sort dynamic indices ascending per tile for better HBM row locality
            dyn, _ = torch.sort(dyn, dim=-1)
        else:
            dyn = None

        if hot is not None and dyn is not None:
            active_idx = torch.cat([hot, dyn], dim=-1).contiguous()
        elif hot is not None:
            active_idx = hot.contiguous()
        else:
            assert dyn is not None
            active_idx = dyn.contiguous()

        norm_scale = None
        if self.config.enable_norm_rescale:
            sal_sq = salience * salience
            total_energy = sal_sq.sum(dim=-1)
            kept_sal_sq = torch.gather(sal_sq, dim=-1, index=active_idx.long()).sum(dim=-1)
            ratio = torch.sqrt(total_energy / (kept_sal_sq + 1e-8))
            norm_scale = ratio.clamp(
                min=self.config.norm_rescale_min,
                max=self.config.norm_rescale_max,
            ).contiguous()

        return active_idx, norm_scale

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        partition: TilePartition,
        w_up_fd: torch.Tensor,
        b1: Optional[torch.Tensor],
        w_down_norms: Optional[torch.Tensor],
        w_down_fd: Optional[torch.Tensor] = None,
        mean_activation: Optional[torch.Tensor] = None,
        total_mean_bias: Optional[torch.Tensor] = None,
        w_gate_fd: Optional[torch.Tensor] = None,
        b_gate: Optional[torch.Tensor] = None,
        override_k_act: Optional[int] = None,
        t_frac: Optional[float] = None,
        x_is_permuted: bool = True,
    ) -> MaskPrediction:
        """Run Stage 2 mask prediction for tokens `x` (`[B, N, D]` or `[N, D]`)."""
        self.maybe_flush_dual_expert(t_frac)
        cfg = self.config
        k_act, k_sh, k_dyn = cfg.resolve_widths(self.d_ffn, override_k_act=override_k_act)

        is_2d = x.ndim == 2
        x_3d = x.unsqueeze(0) if is_2d else x
        B, N, D = x_3d.shape
        G = partition.num_tiles

        anchor_x, anchor_tile_ids = select_hybrid_anchors(
            x_3d,
            partition=partition,
            anchor_ratio=cfg.anchor_ratio,
            strided_fraction=cfg.strided_fraction,
            x_is_permuted=x_is_permuted,
        )

        # Delta-triggered mask reuse check (only active when reuse_threshold > 0)
        reuse_mask: Optional[torch.Tensor] = None
        reused_frac = 0.0
        if (
            cfg.reuse_threshold > 0.0
            and self._prev_anchors is not None
            and self._prev_active_idx is not None
            and self._prev_anchors.shape == anchor_x.shape
            and self._prev_active_idx.shape[-1] == k_act
            and partition.is_uniform
        ):
            per_tile = anchor_x.shape[1] // G
            cur_t = anchor_x.float().view(B, G, per_tile, D)
            prv_t = self._prev_anchors.float().view(B, G, per_tile, D)
            diff_n = torch.linalg.vector_norm((cur_t - prv_t).reshape(B, G, -1), dim=-1)
            base_n = torch.linalg.vector_norm(prv_t.reshape(B, G, -1), dim=-1).clamp_min(1e-8)
            delta = (diff_n / base_n).max(dim=0).values  # [G]
            reuse_mask = delta < cfg.reuse_threshold
            reused_frac = float(reuse_mask.float().mean().item())
            if reuse_mask.all():
                delta_b2 = self._compute_delta_b2(
                    self._prev_active_idx, w_down_fd, mean_activation, total_mean_bias, x_3d.dtype
                )
                return MaskPrediction(
                    active_idx=self._prev_active_idx,
                    k_act=k_act,
                    k_sh=k_sh,
                    salience=torch.empty(0, device=x_3d.device),
                    norm_scale=self._prev_norm_scale,
                    delta_b2=delta_b2,
                    reused_tile_fraction=1.0,
                )

        salience_bgf = compute_anchor_salience(
            anchor_x=anchor_x,
            anchor_tile_ids=anchor_tile_ids,
            num_tiles=G,
            w_up_fd=w_up_fd,
            b1=b1,
            w_down_norms=w_down_norms,
            w_gate_fd=w_gate_fd,
            b_gate=b_gate,
            act_type=cfg.act_type,
            use_output_norm=cfg.use_output_norm,
        )  # [B, G, F]

        if cfg.cfg_aligned or B == 1:
            # Shared mask across batch / CFG passes: sum saliences across B
            # Matches Eq.: K_g^shared = K_sh U Top-K_dyn(E_cond + E_uncond)
            sal_shared = salience_bgf.sum(dim=0)  # [G, F]
            active_idx, norm_scale = self._select_indices_from_salience(
                sal_shared, k_act=k_act, k_sh=k_sh, k_dyn=k_dyn
            )  # [G, K_act], Optional[[G]]
            sal_out = sal_shared
        else:
            active_idx, norm_scale = self._select_indices_from_salience(
                salience_bgf, k_act=k_act, k_sh=k_sh, k_dyn=k_dyn
            )  # [B, G, K_act], Optional[[B, G]]
            sal_out = salience_bgf

        if reuse_mask is not None and self._prev_active_idx is not None and self._prev_active_idx.shape == active_idx.shape:
            # Keep previous tile masks for tiles below drift threshold
            rm = reuse_mask.view(*([1] * (active_idx.ndim - 2)), G, 1)
            active_idx = torch.where(rm, self._prev_active_idx, active_idx)
            if norm_scale is not None and self._prev_norm_scale is not None:
                rm_s = reuse_mask.view(*([1] * (norm_scale.ndim - 1)), G)
                norm_scale = torch.where(rm_s, self._prev_norm_scale, norm_scale)

        if cfg.reuse_threshold > 0.0:
            self._prev_anchors = anchor_x.detach().clone()
            self._prev_active_idx = active_idx.detach().clone()
            self._prev_norm_scale = norm_scale.detach().clone() if norm_scale is not None else None

        delta_b2 = self._compute_delta_b2(
            active_idx, w_down_fd, mean_activation, total_mean_bias, x_3d.dtype
        )

        return MaskPrediction(
            active_idx=active_idx,
            k_act=k_act,
            k_sh=k_sh,
            salience=sal_out,
            norm_scale=norm_scale,
            delta_b2=delta_b2,
            reused_tile_fraction=reused_frac,
        )

    @torch.no_grad()
    def _compute_delta_b2(
        self,
        active_idx: torch.Tensor,
        w_down_fd: Optional[torch.Tensor],
        mean_activation: Optional[torch.Tensor],
        total_mean_bias: Optional[torch.Tensor],
        out_dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Compute offline mean bias compensation Delta b_{2,g} = sum_{j not in K_g} mu_j W_{down,j,:}.

        Uses the fast complement identity:
          Delta b_{2,g} = (mu @ W_down) - sum_{j in K_g} mu_j W_{down,j,:}
        so compute scales with K_act instead of F - K_act.
        """
        if not self.config.enable_mean_bias_comp:
            return None
        if w_down_fd is None or mean_activation is None:
            return None

        mu = mean_activation.to(device=w_down_fd.device, dtype=torch.float32)  # [F]
        w_f = w_down_fd.float()  # [F, D]
        if total_mean_bias is None:
            total_bias = mu @ w_f  # [D]
        else:
            total_bias = total_mean_bias.to(device=w_down_fd.device, dtype=torch.float32)

        orig_shape = active_idx.shape[:-1]  # (G,) or (B, G)
        k_act = active_idx.shape[-1]
        flat_idx = active_idx.reshape(-1, k_act).long()  # [M_tiles, K_act]

        # Weighted active rows: sum_{k} mu[idx[g, k]] * W_down[idx[g, k], :]
        mu_sel = mu[flat_idx]  # [M_tiles, K_act]
        # Build sparse-like matrix [M_tiles, F] only on active slots -> single fast GEMM!
        weights_mf = torch.zeros(
            flat_idx.shape[0], w_f.shape[0], dtype=torch.float32, device=w_f.device
        )
        weights_mf.scatter_(1, flat_idx, mu_sel)
        active_bias = weights_mf @ w_f  # [M_tiles, D]
        delta_b2 = (total_bias.unsqueeze(0) - active_bias).reshape(*orig_shape, w_f.shape[1])
        return delta_b2.to(out_dtype).contiguous()
