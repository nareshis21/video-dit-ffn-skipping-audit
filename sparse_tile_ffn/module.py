"""Drop-in SparseTileFFN Module, HunyuanVideo Single-Stream Decoupler, and Diffusers Patcher.

Provides:
  - `SparseTileFFN`: Zero-copy stateless tile-grouped FFN module compatible with
    2-matrix GELU (Wan 2.1/2.2, CogVideoX, HunyuanVideo double-stream) and
    3-matrix SwiGLU/GEGLU backbones.
  - `HunyuanSingleStreamSparseMLP`: Decouples HunyuanVideo's fused
    `linear1(D -> 3D + F)` and `linear2((D + F) -> D)` across layers 20-59,
    unlocking the 66.7% of HunyuanVideo MLP FLOPs hidden inside MMSingleStreamBlock.
  - `enable_sparse_tile_ffn(pipe_or_model, skip_ratio=0.65, tile_size=512, ...)`:
    One-line Diffusers-style integration API with MCKP schedule and step hooks.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import (
    TRITON_AVAILABLE,
    dense_ffn_cublas,
    pytorch_indexed_ffn_ref,
    sparse_tile_ffn_triton,
)
from .mask_predictor import MaskConfig, MaskPrediction, TileMaskPredictor
from .mckp import CalibrationStats, MCKPSchedule, permute_ffn_hot_core_
from .tile_router import (
    TilePartition,
    build_3d_grid_partition,
    build_global_partition,
    build_kmeans_partition,
)


def ensure_diffusers_torch_compat() -> None:
    """Minimal compatibility shim for `diffusers >= 0.40` running on `torch 2.5.x`.

    Newer diffusers checks `torch.accelerator.is_available()`, which was introduced
    in PyTorch 2.6. This runtime shim maps it cleanly to CUDA/CPU without touching
    site-packages.
    """
    if not hasattr(torch, "accelerator"):
        accel = types.SimpleNamespace(
            is_available=lambda: torch.cuda.is_available(),
            current_accelerator=lambda: torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            current_device_index=lambda: torch.cuda.current_device() if torch.cuda.is_available() else 0,
            empty_cache=lambda: torch.cuda.empty_cache() if torch.cuda.is_available() else None,
            synchronize=lambda: torch.cuda.synchronize() if torch.cuda.is_available() else None,
        )
        setattr(torch, "accelerator", accel)


@dataclass
class SparseTileFFNConfig:
    skip_ratio: float = 0.65
    tile_size: int = 512
    routing_mode: Literal["3d_grid", "kmeans", "global"] = "3d_grid"
    kmeans_tiles: int = 32
    kmeans_iters: int = 8
    hot_core_ratio: float = 0.05
    anchor_ratio: float = 0.04
    strided_fraction: float = 0.75
    alignment: int = 128
    use_output_norm: bool = True
    cfg_aligned: bool = True
    enable_mean_bias_comp: bool = False
    enable_norm_rescale: bool = False
    norm_rescale_min: float = 1.0
    norm_rescale_max: float = 1.15
    reuse_threshold: float = 0.0
    dual_expert_flush_boundaries: Tuple[float, ...] = (0.875, 0.90)
    act_type: Literal["gelu_tanh", "gelu", "silu"] = "gelu_tanh"
    use_triton: bool = True

    def to_mask_config(self) -> MaskConfig:
        return MaskConfig(
            skip_ratio=self.skip_ratio,
            hot_core_ratio=self.hot_core_ratio,
            anchor_ratio=self.anchor_ratio,
            strided_fraction=self.strided_fraction,
            alignment=self.alignment,
            use_output_norm=self.use_output_norm,
            cfg_aligned=self.cfg_aligned,
            enable_mean_bias_comp=self.enable_mean_bias_comp,
            enable_norm_rescale=self.enable_norm_rescale,
            norm_rescale_min=self.norm_rescale_min,
            norm_rescale_max=self.norm_rescale_max,
            reuse_threshold=self.reuse_threshold,
            dual_expert_flush_boundaries=self.dual_expert_flush_boundaries,
            act_type=self.act_type,
        )


class SparseTileFFN(nn.Module):
    """Stateless Zero-Copy Tile-Grouped Sparse FFN drop-in module.

    Stores:
      - `w_up` (`nn.Linear(D, F)` -> weight `[F, D]` contiguous along D)
      - optional `w_gate` (`nn.Linear(D, F)` -> weight `[F, D]` contiguous along D)
      - `w_down` (`nn.Linear(F, D)`) + cached row-major `w_down_fd` (`[F, D]` contiguous along D)
      - precomputed static `w_down_norms` (`[F]`, zero inference cost)
      - optional calibration `mean_activation` (`[F]`) and `total_mean_bias` (`[D]`)
    """

    def __init__(
        self,
        w_up: nn.Linear,
        w_down: nn.Linear,
        config: SparseTileFFNConfig,
        w_gate: Optional[nn.Linear] = None,
        layer_idx: int = 0,
        calibration: Optional[CalibrationStats] = None,
        mckp_schedule: Optional[MCKPSchedule] = None,
        grid_thw: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        super().__init__()
        self.w_up = w_up
        self.w_down = w_down
        self.w_gate = w_gate
        self.config = config
        self.layer_idx = layer_idx
        self.mckp_schedule = mckp_schedule
        self.d_ffn, self.d_model = w_up.weight.shape
        self.enabled: bool = True

        # Optional load-time hot-core permutation so K_sh sits at indices 0..K_sh-1
        if calibration is not None and config.hot_core_ratio > 0.0:
            perm = permute_ffn_hot_core_(self.w_up, self.w_down, calibration.hot_core_order, self.w_gate)
            mean_act = calibration.mean_activation.to(w_up.weight.device)[perm]
        elif calibration is not None:
            mean_act = calibration.mean_activation.to(w_up.weight.device)
        else:
            mean_act = None

        # Transposed row-major W_down [F, D] for 128-byte coalesced indexed gathers in Kernel 2
        w_down_fd = self.w_down.weight.detach().T.contiguous()
        self.register_buffer("w_down_fd", w_down_fd, persistent=False)
        w_down_norms = torch.linalg.vector_norm(w_down_fd.float(), dim=-1)
        self.register_buffer("w_down_norms", w_down_norms, persistent=False)

        if mean_act is not None:
            self.register_buffer("mean_activation", mean_act.float().contiguous(), persistent=False)
            total_bias = mean_act.float() @ w_down_fd.float()
            self.register_buffer("total_mean_bias", total_bias.contiguous(), persistent=False)
        else:
            self.mean_activation = None
            self.total_mean_bias = None

        self.predictor = TileMaskPredictor(config.to_mask_config(), d_ffn=self.d_ffn)
        self._grid_thw: Optional[Tuple[int, int, int]] = grid_thw
        self._partition_cache: Dict[Tuple[int, int, int, str], TilePartition] = {}
        self._step_idx: int = 0
        self._num_steps: int = 50
        self._t_frac: Optional[float] = None
        self._cfg_role: Optional[Literal["cond", "uncond"]] = None
        self._cfg_cached_pred: Optional[MaskPrediction] = None
        self.last_prediction: Optional[MaskPrediction] = None

    def sync_transposed_weights_(self) -> None:
        """Refresh `w_down_fd` and `w_down_norms` after external weight loads or LoRA merges."""
        with torch.no_grad():
            self.w_down_fd = self.w_down.weight.detach().T.contiguous()
            self.w_down_norms = torch.linalg.vector_norm(self.w_down_fd.float(), dim=-1)
            if self.mean_activation is not None:
                self.total_mean_bias = (self.mean_activation.float() @ self.w_down_fd.float()).contiguous()

    def set_grid_thw(self, grid_thw: Tuple[int, int, int]) -> None:
        self._grid_thw = grid_thw

    def set_step_context(
        self, step_idx: int, num_steps: int, t_frac: Optional[float] = None
    ) -> None:
        self._step_idx = step_idx
        self._num_steps = num_steps
        self._t_frac = t_frac

    def set_cfg_role(self, role: Optional[Literal["cond", "uncond"]]) -> None:
        """Enable sequential CFG mask alignment across split cond/uncond forward passes.

        In Diffusers `WanPipeline`, CFG executes `transformer(cond)` then `transformer(uncond)`
        sequentially with B=1. Setting `role="cond"` caches the active tile mask for this step
        only (cleared immediately on `role="uncond"`), guaranteeing CFG-aligned masks while
        cutting anchor probing overhead in half with 0 GB cross-step cache.
        """
        self._cfg_role = role
        if role is None:
            self._cfg_cached_pred = None

    def flush_cache(self) -> None:
        self.predictor.flush_cache()
        self._cfg_cached_pred = None

    def _get_partition(
        self, x: torch.Tensor, partition: Optional[TilePartition]
    ) -> TilePartition:
        if partition is not None:
            return partition
        n = x.shape[-2]
        dev_str = str(x.device)

        if self.config.routing_mode == "global":
            key = (n, 1, 1, dev_str)
            if key not in self._partition_cache:
                self._partition_cache[key] = build_global_partition(n, device=x.device)
            return self._partition_cache[key]

        if self.config.routing_mode == "kmeans":
            # Online semantic k-means over first batch element (shared across CFG)
            x_ref = x[0] if x.ndim == 3 else x
            return build_kmeans_partition(
                x_ref, num_tiles=self.config.kmeans_tiles, num_iters=self.config.kmeans_iters
            )

        # 3D spatiotemporal grid (zero runtime overhead once cached)
        if self._grid_thw is not None and (
            self._grid_thw[0] * self._grid_thw[1] * self._grid_thw[2] == n
        ):
            thw = self._grid_thw
        else:
            # Fallback 1D contiguous chunk partition with target tile_size
            thw = (1, 1, n)
        key = (thw[0], thw[1], thw[2], dev_str)
        if key not in self._partition_cache:
            self._partition_cache[key] = build_3d_grid_partition(
                thw, target_tile_size=self.config.tile_size, device=x.device
            )
        return self._partition_cache[key]

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        adaln_gate: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        partition: Optional[TilePartition] = None,
        x_already_permuted: bool = False,
    ) -> torch.Tensor:
        if not self.enabled or self.config.skip_ratio <= 0.0:
            return dense_ffn_cublas(
                x=x,
                w_up_fd=self.w_up.weight,
                b1=self.w_up.bias,
                w_down_df=self.w_down.weight,
                b2=self.w_down.bias,
                w_gate_fd=self.w_gate.weight if self.w_gate is not None else None,
                b_gate=self.w_gate.bias if self.w_gate is not None else None,
                act_type=self.config.act_type,
                adaln_gate=adaln_gate,
                residual=residual,
            )

        # Ensure cached transposed weights track any .to(device/dtype) call
        if (
            self.w_down_fd.device != self.w_down.weight.device
            or self.w_down_fd.dtype != self.w_down.weight.dtype
        ):
            self.sync_transposed_weights_()

        part = self._get_partition(x, partition)
        override_k = (
            self.mckp_schedule.get_width(self.layer_idx, self._step_idx, self._num_steps)
            if self.mckp_schedule is not None
            else None
        )

        # Stage 2: Zero-copy hybrid anchor probing directly from x (no full X_perm copy!)
        # In sequential CFG mode, reuse the conditional pass's tile mask on the unconditional pass.
        if (
            self._cfg_role == "uncond"
            and self.config.cfg_aligned
            and self._cfg_cached_pred is not None
        ):
            pred = self._cfg_cached_pred
            self._cfg_cached_pred = None
        else:
            pred = self.predictor.predict(
                x=x,
                partition=part,
                w_up_fd=self.w_up.weight,
                b1=self.w_up.bias,
                w_down_norms=self.w_down_norms,
                w_down_fd=self.w_down_fd,
                mean_activation=self.mean_activation,
                total_mean_bias=self.total_mean_bias,
                w_gate_fd=self.w_gate.weight if self.w_gate is not None else None,
                b_gate=self.w_gate.bias if self.w_gate is not None else None,
                override_k_act=override_k,
                t_frac=self._t_frac,
                x_is_permuted=x_already_permuted,
            )
            if self._cfg_role == "cond" and self.config.cfg_aligned:
                self._cfg_cached_pred = pred
        self.last_prediction = pred

        perm_idx = None if x_already_permuted else part.perm_idx
        can_triton = (
            self.config.use_triton
            and TRITON_AVAILABLE
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        )
        if can_triton:
            return sparse_tile_ffn_triton(
                x=x,
                w_up_fd=self.w_up.weight.contiguous(),
                b1=self.w_up.bias,
                w_down_fd=self.w_down_fd,
                b2=self.w_down.bias,
                active_idx=pred.active_idx,
                tile_offsets=part.tile_offsets,
                max_tile_size=part.max_tile_size,
                k_sh=pred.k_sh,
                w_gate_fd=self.w_gate.weight.contiguous() if self.w_gate is not None else None,
                b_gate=self.w_gate.bias if self.w_gate is not None else None,
                act_type=self.config.act_type,
                norm_scale=pred.norm_scale,
                delta_b2=pred.delta_b2,
                adaln_gate=adaln_gate,
                residual=residual,
                perm_idx=perm_idx,
                x_already_permuted=x_already_permuted,
            )

        return pytorch_indexed_ffn_ref(
            x_orig=x,
            w_up_fd=self.w_up.weight,
            b1=self.w_up.bias,
            w_down_fd=self.w_down_fd,
            b2=self.w_down.bias,
            active_idx=pred.active_idx,
            partition=part,
            w_gate_fd=self.w_gate.weight if self.w_gate is not None else None,
            b_gate=self.w_gate.bias if self.w_gate is not None else None,
            act_type=self.config.act_type,
            norm_scale=pred.norm_scale,
            delta_b2=pred.delta_b2,
            adaln_gate=adaln_gate,
            residual=residual,
            unpermute=not x_already_permuted,
        )


class HunyuanSingleStreamSparseMLP(nn.Module):
    """Decouples HunyuanVideo-13B MMSingleStreamBlock's fused `linear1` and `linear2`.

    In HunyuanVideo layers 20-59 (which account for 66.7% of total MLP FLOPs):
      - `linear1`: D -> 3*D + F  (fused QKV + MLP W_up)
      - `linear2`: (D + F) -> D  (fused Attn_O + MLP W_down)

    This module splits `linear1` into dense QKV (D -> 3D) + sparse indexed W_up,
    and splits `linear2` into dense Attn_O (D -> D) + sparse indexed W_down fused
    directly into the attention output via Kernel 2's residual epilogue!
    """

    def __init__(
        self,
        linear1: nn.Linear,
        linear2: nn.Linear,
        d_model: int,
        d_ffn: int,
        config: SparseTileFFNConfig,
        layer_idx: int = 20,
        calibration: Optional[CalibrationStats] = None,
        mckp_schedule: Optional[MCKPSchedule] = None,
    ) -> None:
        super().__init__()
        assert linear1.weight.shape == (3 * d_model + d_ffn, d_model), (
            f"Expected linear1 weight {(3 * d_model + d_ffn, d_model)}, got {linear1.weight.shape}"
        )
        assert linear2.weight.shape == (d_model, d_model + d_ffn), (
            f"Expected linear2 weight {(d_model, d_model + d_ffn)}, got {linear2.weight.shape}"
        )
        self.d_model = d_model
        self.d_ffn = d_ffn

        device = linear1.weight.device
        dtype = linear1.weight.dtype
        has_b1 = linear1.bias is not None
        has_b2 = linear2.bias is not None

        # Dense QKV projection (D -> 3D)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=has_b1, device=device, dtype=dtype)
        # Dense attention output projection (D -> D), holds linear2's bias so it's added once
        self.attn_o_proj = nn.Linear(d_model, d_model, bias=has_b2, device=device, dtype=dtype)
        # Decoupled MLP projections (no duplicate bias on w_down since attn_o_proj carries b2)
        w_up = nn.Linear(d_model, d_ffn, bias=has_b1, device=device, dtype=dtype)
        w_down = nn.Linear(d_ffn, d_model, bias=False, device=device, dtype=dtype)

        with torch.no_grad():
            self.qkv_proj.weight.copy_(linear1.weight[: 3 * d_model])
            w_up.weight.copy_(linear1.weight[3 * d_model :])
            if has_b1:
                self.qkv_proj.bias.copy_(linear1.bias[: 3 * d_model])
                w_up.bias.copy_(linear1.bias[3 * d_model :])

            self.attn_o_proj.weight.copy_(linear2.weight[:, :d_model])
            w_down.weight.copy_(linear2.weight[:, d_model:])
            if has_b2:
                self.attn_o_proj.bias.copy_(linear2.bias)

        self.sparse_ffn = SparseTileFFN(
            w_up=w_up,
            w_down=w_down,
            config=config,
            layer_idx=layer_idx,
            calibration=calibration,
            mckp_schedule=mckp_schedule,
        )

    @torch.no_grad()
    def project_qkv(self, x_mod: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Dense QKV slice of decoupled linear1: returns (q, k, v) each `[B, S, D]`."""
        qkv = self.qkv_proj(x_mod)
        return qkv.chunk(3, dim=-1)

    @torch.no_grad()
    def combine_attn_and_sparse_mlp(
        self,
        x_mod: torch.Tensor,
        attn_out: torch.Tensor,
        adaln_gate: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        partition: Optional[TilePartition] = None,
    ) -> torch.Tensor:
        """Compute `residual + gate * (Attn_O(attn_out) + SparseMLP(x_mod))` with zero-copy fusion.

        Notice `linear2([attn_out, mlp_act]) = Attn_O(attn_out) + W_down(mlp_act) + b2`.
        We compute `dense_part = Attn_O(attn_out)` (carrying `b2`), then pass `dense_part`
        into Kernel 2's fused residual epilogue (or apply gate + residual cleanly)!
        """
        attn_proj = self.attn_o_proj(attn_out)
        if adaln_gate is None and residual is None:
            # Fuse attn_proj directly into Kernel 2's residual add!
            return self.sparse_ffn(x_mod, residual=attn_proj, partition=partition)
        # Compute combined block delta = attn_proj + sparse_mlp(x_mod), then apply gate & residual
        combined = self.sparse_ffn(x_mod, residual=attn_proj, partition=partition)
        if adaln_gate is not None:
            g = adaln_gate.unsqueeze(1) if (adaln_gate.ndim == 2 and combined.ndim == 3) else adaln_gate
            combined = combined * g
        if residual is not None:
            combined = combined + residual
        return combined


def _extract_linear_pair(ffn_module: nn.Module) -> Optional[Tuple[nn.Linear, nn.Linear, Optional[nn.Linear], str]]:
    """Inspect common Diffusers / Video DiT FeedForward structures (Wan, CogVideoX, Hunyuan, generic).

    Returns `(w_up, w_down, w_gate, act_type)` or `None` if unrecognized.
    """
    # Diffusers FeedForward: module.net = ModuleList([GELU(proj=Linear), Dropout, Linear])
    if hasattr(ffn_module, "net") and isinstance(ffn_module.net, (nn.ModuleList, nn.Sequential)):
        net = ffn_module.net
        if len(net) >= 3 and hasattr(net[0], "proj") and isinstance(net[0].proj, nn.Linear) and isinstance(net[2], nn.Linear):
            act_name = type(net[0]).__name__.lower()
            approx = getattr(net[0], "approximate", "none")
            if "geglu" in act_name:
                # GEGLU splits proj output into 2 halves; handle standard non-split GELU here
                return None
            act_type = "gelu_tanh" if approx == "tanh" else "gelu"
            return net[0].proj, net[2], None, act_type
        # Generic Sequential(Linear, Act, Linear)
        linears = [m for m in net if isinstance(m, nn.Linear)]
        if len(linears) == 2:
            return linears[0], linears[1], None, "gelu_tanh"

    # Generic MLP naming patterns: (fc1, fc2) or (w_up, w_down, optional w_gate) or (up_proj, down_proj, gate_proj)
    if hasattr(ffn_module, "fc1") and hasattr(ffn_module, "fc2"):
        if isinstance(ffn_module.fc1, nn.Linear) and isinstance(ffn_module.fc2, nn.Linear):
            return ffn_module.fc1, ffn_module.fc2, None, "gelu_tanh"
    if hasattr(ffn_module, "up_proj") and hasattr(ffn_module, "down_proj"):
        wg = getattr(ffn_module, "gate_proj", None)
        act_t = "silu" if isinstance(wg, nn.Linear) else "gelu_tanh"
        return ffn_module.up_proj, ffn_module.down_proj, wg if isinstance(wg, nn.Linear) else None, act_t
    if hasattr(ffn_module, "w1") and hasattr(ffn_module, "w2"):
        wg = getattr(ffn_module, "w3", None)
        return ffn_module.w1, ffn_module.w2, wg if isinstance(wg, nn.Linear) else None, "silu" if wg else "gelu_tanh"
    return None


class SparseTileFFNController:
    """Handle returned by `enable_sparse_tile_ffn` to control schedules, steps, and toggling."""

    def __init__(self, modules: List[SparseTileFFN], originals: List[Tuple[nn.Module, str, nn.Module]]) -> None:
        self.modules = modules
        self._originals = originals

    def set_grid_thw(self, grid_thw: Tuple[int, int, int]) -> None:
        for m in self.modules:
            m.set_grid_thw(grid_thw)

    def set_step(self, step_idx: int, num_steps: int, t_frac: Optional[float] = None) -> None:
        for m in self.modules:
            m.set_step_context(step_idx=step_idx, num_steps=num_steps, t_frac=t_frac)

    def set_cfg_role(self, role: Optional[Literal["cond", "uncond"]]) -> None:
        for m in self.modules:
            m.set_cfg_role(role)

    def flush_caches(self) -> None:
        for m in self.modules:
            m.flush_cache()

    def set_enabled(self, enabled: bool) -> None:
        for m in self.modules:
            m.enabled = enabled

    def restore(self) -> None:
        """Restore original dense FFN submodules in-place."""
        for parent, attr_name, orig_mod in self._originals:
            setattr(parent, attr_name, orig_mod)


def enable_sparse_tile_ffn(
    pipe_or_model: object,
    skip_ratio: float = 0.65,
    tile_size: int = 512,
    grid_thw: Optional[Tuple[int, int, int]] = None,
    config: Optional[SparseTileFFNConfig] = None,
    calibrations: Optional[Dict[int, CalibrationStats]] = None,
    mckp_schedule: Optional[MCKPSchedule] = None,
) -> SparseTileFFNController:
    """Drop-in Diffusers / Video DiT extension: replaces FFN blocks with `SparseTileFFN`.

    Usage:
        controller = enable_sparse_tile_ffn(pipe, skip_ratio=0.65, tile_size=512)
        controller.set_grid_thw((21, 30, 52))
    """
    model = getattr(pipe_or_model, "transformer", pipe_or_model)
    assert isinstance(model, nn.Module), f"Expected nn.Module or pipeline with .transformer, got {type(pipe_or_model)}"

    base_cfg = config if config is not None else SparseTileFFNConfig(skip_ratio=skip_ratio, tile_size=tile_size)

    blocks = None
    for attr in ("blocks", "transformer_blocks", "layers"):
        if hasattr(model, attr) and isinstance(getattr(model, attr), nn.ModuleList):
            blocks = getattr(model, attr)
            break

    replaced: List[SparseTileFFN] = []
    originals: List[Tuple[nn.Module, str, nn.Module]] = []

    if blocks is not None:
        for layer_idx, blk in enumerate(blocks):
            for ffn_attr in ("ffn", "ff", "mlp"):
                if not hasattr(blk, ffn_attr):
                    continue
                sub = getattr(blk, ffn_attr)
                if isinstance(sub, SparseTileFFN):
                    continue
                extracted = _extract_linear_pair(sub)
                if extracted is None:
                    continue
                w_up, w_down, w_gate, detected_act = extracted
                layer_cfg = SparseTileFFNConfig(**{**base_cfg.__dict__, "act_type": detected_act})
                cal = calibrations.get(layer_idx) if calibrations is not None else None
                sparse_mod = SparseTileFFN(
                    w_up=w_up,
                    w_down=w_down,
                    config=layer_cfg,
                    w_gate=w_gate,
                    layer_idx=layer_idx,
                    calibration=cal,
                    mckp_schedule=mckp_schedule,
                    grid_thw=grid_thw,
                )
                originals.append((blk, ffn_attr, sub))
                setattr(blk, ffn_attr, sparse_mod)
                replaced.append(sparse_mod)
                break

    return SparseTileFFNController(modules=replaced, originals=originals)
