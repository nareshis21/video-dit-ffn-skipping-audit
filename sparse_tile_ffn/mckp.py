"""Offline Calibration Engine, 1D MCKP-DP Budget Scheduler, and Hot-Core Weight Permutation.

Solves:
  min_{k_{l,b} in W} sum_{l=1}^L sum_{b=1}^B D_{l,b}(k_{l,b})
  s.t. sum_{l=1}^L sum_{b=1}^B k_{l,b} <= B_total
with 128-aligned candidate widths W subset {128 * m}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MCKPSchedule:
    """Allocated 128-aligned active FFN widths per (layer, timestep_bin)."""

    widths: torch.Tensor  # [L, B] int64 active channel counts K_act
    candidate_widths: List[int]
    total_budget: int
    achieved_budget: int
    total_distortion: float
    uniform_distortion: float
    mean_skip_ratio: float
    d_ffn: int

    def get_width(self, layer_idx: int, step_idx: int, num_steps: int) -> int:
        num_bins = self.widths.shape[1]
        bin_idx = min(num_bins - 1, int(step_idx * num_bins // max(1, num_steps)))
        return int(self.widths[layer_idx, bin_idx].item())


def solve_mckp_dp(
    distortion: torch.Tensor,
    candidate_widths: Sequence[int],
    target_avg_width: int | None = None,
    target_skip_ratio: float | None = None,
    d_ffn: int | None = None,
    alignment: int = 128,
) -> MCKPSchedule:
    """Exact 1D Dynamic Programming solver for Multiple-Choice Knapsack Problem.

    Args:
        distortion: Tensor of shape `[L, B, C]` where `C = len(candidate_widths)`
            and `distortion[l, b, c]` is the empirical relative L2 distortion when
            layer `l` in timestep bin `b` uses `candidate_widths[c]` active channels.
        candidate_widths: Sequence of candidate active widths (multiples of `alignment`).
        target_avg_width: Mean active width per (layer, bin). Mutually exclusive with `target_skip_ratio`.
        target_skip_ratio: Target average skip ratio (requires `d_ffn`).
        d_ffn: Full dense FFN width F (used for skip ratio calculation).
        alignment: Tensor Core channel alignment (default 128).
    """
    assert distortion.ndim == 3, f"Expected [L, B, C], got {distortion.shape}"
    L, B, C = distortion.shape
    cands = [int(w) for w in candidate_widths]
    assert len(cands) == C
    assert all(w % alignment == 0 and w > 0 for w in cands), (
        f"All candidate widths must be positive multiples of {alignment}: {cands}"
    )

    if d_ffn is None:
        d_ffn = max(cands)

    num_items = L * B
    if target_avg_width is None:
        assert target_skip_ratio is not None, "Specify target_avg_width or target_skip_ratio"
        target_avg_width = int(round((1.0 - target_skip_ratio) * d_ffn / alignment)) * alignment
    min_w = min(cands)
    max_w = max(cands)
    target_avg_width = max(min_w, min(max_w, target_avg_width))

    # Quantize weights in units of `alignment` for exact, ultra-fast integer DP
    unit_cands = [w // alignment for w in cands]
    total_budget_units = (num_items * target_avg_width) // alignment
    min_possible_units = num_items * min(unit_cands)
    total_budget_units = max(total_budget_units, min_possible_units)

    flat_d = distortion.detach().cpu().double().reshape(num_items, C)

    inf = float("inf")
    dp = [inf] * (total_budget_units + 1)
    dp[0] = 0.0
    choice = [[-1] * (total_budget_units + 1) for _ in range(num_items)]

    for i in range(num_items):
        new_dp = [inf] * (total_budget_units + 1)
        row_d = flat_d[i].tolist()
        for w in range(total_budget_units + 1):
            best_val = inf
            best_c = -1
            for c_idx, ku in enumerate(unit_cands):
                if ku <= w:
                    prev = dp[w - ku]
                    if prev < inf:
                        val = prev + row_d[c_idx]
                        if val < best_val:
                            best_val = val
                            best_c = c_idx
            new_dp[w] = best_val
            choice[i][w] = best_c
        dp = new_dp

    # Pick lowest distortion feasible budget <= total_budget_units
    best_w = min(range(total_budget_units + 1), key=lambda w: dp[w])
    best_dist = dp[best_w]
    assert best_dist < inf, "No feasible MCKP solution found"

    # Backtrack
    chosen_widths = [0] * num_items
    cur_w = best_w
    for i in range(num_items - 1, -1, -1):
        c_idx = choice[i][cur_w]
        assert c_idx >= 0
        chosen_widths[i] = cands[c_idx]
        cur_w -= unit_cands[c_idx]

    widths_tensor = torch.tensor(chosen_widths, dtype=torch.int64).reshape(L, B)
    achieved_budget = int(widths_tensor.sum().item())

    # Uniform baseline: closest candidate width <= target_avg_width
    uniform_idx = min(range(C), key=lambda c: abs(cands[c] - target_avg_width))
    uniform_dist = float(flat_d[:, uniform_idx].sum().item())

    mean_active = achieved_budget / num_items
    mean_skip = 1.0 - (mean_active / d_ffn)

    return MCKPSchedule(
        widths=widths_tensor,
        candidate_widths=cands,
        total_budget=total_budget_units * alignment,
        achieved_budget=achieved_budget,
        total_distortion=float(best_dist),
        uniform_distortion=uniform_dist,
        mean_skip_ratio=mean_skip,
        d_ffn=d_ffn,
    )


@dataclass
class CalibrationStats:
    """Offline calibration artifacts for a single FFN layer."""

    w_down_norms: torch.Tensor  # [F] float32: ||W_down[j, :]||_2
    mean_salience: torch.Tensor  # [F] float32: offline mean output-norm salience
    mean_activation: torch.Tensor  # [F] float32: mu_j = E[sigma(X W_up + b1)]
    hot_core_order: torch.Tensor  # [F] int64: permutation placing top hot-core channels at 0..K_sh-1
    num_samples: int = 0


class FFNCalibrator:
    """Collects per-layer calibration statistics and layer-by-timestep distortion tensor.

    Used in Phase 0 / Weeks 1-2 to compute:
      1. Static output-norm weights ||W_down[j, :]||_2
      2. Shared hot-core channel ranking K_sh^(l)
      3. Offline activation means mu_j for mean bias compensation Delta b_{2,g}
      4. Empirical distortion tensor D_{l,b}(k) for MCKP-DP
    """

    def __init__(
        self,
        num_layers: int,
        d_ffn: int,
        num_time_bins: int = 5,
        candidate_widths: Sequence[int] | None = None,
    ) -> None:
        self.num_layers = num_layers
        self.d_ffn = d_ffn
        self.num_time_bins = num_time_bins
        if candidate_widths is None:
            # Default 128-aligned candidates spanning 20%..60% active width
            cands = sorted(
                {
                    max(128, min(d_ffn, (int(round(r * d_ffn / 128.0)) * 128)))
                    for r in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60)
                }
            )
            self.candidate_widths = cands
        else:
            self.candidate_widths = list(candidate_widths)

        self._salience_sum = torch.zeros(num_layers, d_ffn, dtype=torch.float64)
        self._act_sum = torch.zeros(num_layers, d_ffn, dtype=torch.float64)
        self._count = torch.zeros(num_layers, dtype=torch.int64)
        self._w_down_norms: Dict[int, torch.Tensor] = {}

        C = len(self.candidate_widths)
        self._dist_sum = torch.zeros(num_layers, num_time_bins, C, dtype=torch.float64)
        self._dist_cnt = torch.zeros(num_layers, num_time_bins, dtype=torch.int64)

    @torch.no_grad()
    def observe_ffn(
        self,
        layer_idx: int,
        step_bin: int,
        z_act: torch.Tensor,
        w_down_fd: torch.Tensor,
        tile_offsets: torch.Tensor | None = None,
    ) -> None:
        """Record calibration stats from a single dense FFN activation `z_act` [N, F].

        Uses incremental prefix accumulation across sorted candidate widths so all C
        widths are evaluated in a single max(W)-channel pass with low peak VRAM.
        """
        device = z_act.device
        compute_dtype = z_act.dtype if z_act.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.float32
        w_c = w_down_fd.to(device=device, dtype=compute_dtype)

        if layer_idx not in self._w_down_norms:
            self._w_down_norms[layer_idx] = torch.linalg.vector_norm(
                w_down_fd.float(), dim=-1
            ).cpu()
        w_norm = self._w_down_norms[layer_idx].to(device)

        # Mean activation mu_j = E[Z_{:, j}] and column L2 norms without copying Z to FP32
        self._act_sum[layer_idx] += z_act.mean(dim=0, dtype=torch.float32).double().cpu()
        col_l2 = torch.linalg.vector_norm(z_act, dim=0, dtype=torch.float32)
        self._salience_sum[layer_idx] += (col_l2 * w_norm).double().cpu()
        self._count[layer_idx] += 1

        # Compute dense reference output [N, D]
        y_dense = (z_act.to(compute_dtype) @ w_c).float()
        y_norm = torch.linalg.matrix_norm(y_dense, ord="fro").clamp_min(1e-8)

        n = z_act.shape[0]
        if tile_offsets is None:
            tile_slices = [(0, n)]
        else:
            offs = tile_offsets.tolist()
            tile_slices = [(offs[g], offs[g + 1]) for g in range(len(offs) - 1)]

        # Sort candidate widths ascending for incremental prefix GEMM accumulation
        sorted_pairs = sorted(enumerate(self.candidate_widths), key=lambda p: p[1])
        err_sq_per_c = [0.0] * len(self.candidate_widths)

        for s, e in tile_slices:
            if e <= s:
                continue
            zt = z_act[s:e].to(compute_dtype)
            sal = torch.linalg.vector_norm(zt, dim=0, dtype=torch.float32) * w_norm
            order = torch.argsort(sal, descending=True)
            yd_t = y_dense[s:e]

            y_acc = torch.zeros_like(yd_t)
            prev_k = 0
            for orig_c_idx, k in sorted_pairs:
                if k > prev_k:
                    chunk = order[prev_k:k]
                    y_acc.add_((zt.index_select(1, chunk) @ w_c.index_select(0, chunk)).float())
                    prev_k = k
                diff = yd_t - y_acc
                err_sq_per_c[orig_c_idx] += float((diff * diff).sum().item())

        for c_idx, err_sq in enumerate(err_sq_per_c):
            self._dist_sum[layer_idx, step_bin, c_idx] += (err_sq**0.5) / float(y_norm.item())
        self._dist_cnt[layer_idx, step_bin] += 1

    def finalize_layer(self, layer_idx: int) -> CalibrationStats:
        cnt = max(1, int(self._count[layer_idx].item()))
        mean_sal = (self._salience_sum[layer_idx] / cnt).float()
        mean_act = (self._act_sum[layer_idx] / cnt).float()
        hot_order = torch.argsort(mean_sal, descending=True)
        w_norm = self._w_down_norms.get(
            layer_idx, torch.ones(self.d_ffn, dtype=torch.float32)
        )
        return CalibrationStats(
            w_down_norms=w_norm,
            mean_salience=mean_sal,
            mean_activation=mean_act,
            hot_core_order=hot_order,
            num_samples=cnt,
        )

    def distortion_tensor(self) -> torch.Tensor:
        cnt = self._dist_cnt.clamp_min(1).unsqueeze(-1).double()
        return (self._dist_sum / cnt).float()

    def build_mckp_schedule(
        self, target_skip_ratio: float = 0.65, alignment: int = 128
    ) -> MCKPSchedule:
        return solve_mckp_dp(
            distortion=self.distortion_tensor(),
            candidate_widths=self.candidate_widths,
            target_skip_ratio=target_skip_ratio,
            d_ffn=self.d_ffn,
            alignment=alignment,
        )


@torch.no_grad()
def permute_ffn_hot_core_(
    w_up: nn.Linear,
    w_down: nn.Linear,
    channel_order: torch.Tensor,
    w_gate: nn.Linear | None = None,
) -> torch.Tensor:
    """In-place load-time permutation of FFN neurons so hot-core channels occupy 0..K_sh-1.

    Functionally exact (zero numerical change to dense FFN output):
      W_up'   = W_up[perm, :]   (nn.Linear weight shape [F, D])
      b1'     = b1[perm]
      W_gate' = W_gate[perm, :] (if gated SwiGLU/GEGLU)
      W_down' = W_down[:, perm] (nn.Linear weight shape [D, F])
    """
    perm = channel_order.to(w_up.weight.device, dtype=torch.long)
    w_up.weight.copy_(w_up.weight.index_select(0, perm))
    if w_up.bias is not None:
        w_up.bias.copy_(w_up.bias.index_select(0, perm))
    if w_gate is not None:
        w_gate.weight.copy_(w_gate.weight.index_select(0, perm))
        if w_gate.bias is not None:
            w_gate.bias.copy_(w_gate.bias.index_select(0, perm))
    w_down.weight.copy_(w_down.weight.index_select(1, perm))
    return perm
