"""Complete 5-Stage Phase 0 Go/No-Go Falsification Harness.

Implements all five stages from `Video DiT FFN Skipping Feasibility.md`:
  Stage 1: Tile Energy Sweep (G=1 global vs 3D grid M_tile in {256, 512, 1024, 2048}
           vs k-means G in {16, 32, 64} at 50%-70% skip using Output-Norm salience)
  Stage 2: Activation Dispersion & Step (tau - 1) Mask Reuse Audit across steps & layers
  Stage 3: Hybrid Anchor Probe (rho in {2%, 3%, 5%, 10%}) vs Rank-128 SVD Proxy vs Oracle
  Stage 4: CFG-Aligned vs Unaligned + Mean Bias Comp + Norm Rescaling + MCKP-DP vs Uniform
  Stage 5: Standalone Zero-Copy Triton Microbenchmark vs Dense cuBLAS & 3D Copy Baseline

Modes:
  --mode synthetic   Runs immediately on any GPU (including 8GB RTX 4060) using realistic
                     spatiotemporal video DiT activations (80% GELU sparsity, persistent
                     hot-core channel outliers, spatiotemporal locality, activation
                     dispersion over diffusion steps, and CFG cond/uncond streams).
  --mode wan21       Hooks directly into `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` for real
                     checkpoint falsification on H100/A100 (or locally once weights are cached).

Usage:
    python scripts/phase0_falsification.py --mode synthetic
    python scripts/phase0_falsification.py --mode wan21 --model-id Wan-AI/Wan2.1-T2V-1.3B-Diffusers
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_tile_ffn import (
    FFNCalibrator,
    MaskConfig,
    TileMaskPredictor,
    build_3d_grid_partition,
    build_global_partition,
    build_kmeans_partition,
    compute_anchor_salience,
    compute_oracle_salience,
    compute_svd_proxy_salience,
    probe_overhead_ratio,
    select_hybrid_anchors,
    solve_mckp_dp,
    svd_proxy_overhead_ratio,
)
from sparse_tile_ffn.kernels import (
    TRITON_AVAILABLE,
    dense_ffn_cublas,
    pytorch_indexed_ffn_ref,
    sparse_tile_ffn_triton,
)
from sparse_tile_ffn.module import ensure_diffusers_torch_compat


class SyntheticVideoDiTGenerator:
    """Generates physically faithful spatiotemporal video DiT FFN inputs and weights.

    Captures key empirical phenomena documented in the feasibility report:
      - 3D spatiotemporal locality (smooth background + localized high-motion foreground)
      - ~80% element-level GELU sparsity, ~17% global union sparsity (union collapse at G=1)
      - Persistent channel outliers (static hot core with elevated output norms)
      - Activation Dispersion across denoising steps (early steps sparser, late steps denser)
      - Correlated CFG conditional & unconditional latent trajectories
    """

    def __init__(
        self,
        grid_thw: Tuple[int, int, int] = (8, 16, 16),  # N = 2048 for fast local sweep (or 21,30,52)
        d_model: int = 512,
        d_ffn: int = 2048,
        num_regions: int = 16,
        hot_core_frac: float = 0.05,
        device: torch.device = torch.device("cuda"),
        seed: int = 2026,
    ) -> None:
        self.grid_thw = grid_thw
        self.N = grid_thw[0] * grid_thw[1] * grid_thw[2]
        self.D = d_model
        self.F = d_ffn
        self.num_regions = num_regions
        self.hot_k = max(16, int(hot_core_frac * d_ffn))
        self.device = device
        g = torch.Generator(device="cpu").manual_seed(seed)

        # Region prototypes in input space (orthogonalized basis for clean spatiotemporal modes)
        raw_vecs = torch.randn(num_regions, d_model, generator=g)
        q_vecs, _ = torch.linalg.qr(raw_vecs.T)  # [D, num_regions] orthonormal columns
        self.region_vecs = q_vecs.T.contiguous().to(device)  # [num_regions, D]

        # Map each 3D token to a smooth spatiotemporal region (8 coarse blocks in 2x2x4 -> 16 regions)
        T, H, W = grid_thw
        rt = torch.linspace(0, 1.999, T).long()
        rh = torch.linspace(0, 1.999, H).long()
        rw = torch.linspace(0, 3.999, W).long()
        gt, gh, gw = torch.meshgrid(rt, rh, rw, indexing="ij")
        self.token_regions = ((gt * 8 + gh * 4 + gw) % num_regions).reshape(-1).to(device)

        # Build W_up [F, D] with specialized channel clusters + shared hot core + negative bias
        # Bias ~ -2.8 places inactive channels past GELU's negative trough -> ~80% element sparsity!
        w_up = torch.randn(d_ffn, d_model, generator=g).to(device) * (0.30 / math.sqrt(d_model))
        b1 = torch.full((d_ffn,), -2.85, device=device)

        # Hot core channels fire broadly across the video with strong output norms (outlier channels)
        hot_dir = F.normalize(torch.randn(self.hot_k, d_model, generator=g), dim=-1).to(device)
        w_up[: self.hot_k] = hot_dir * 1.2 + 0.6 * self.region_vecs.mean(dim=0, keepdim=True)
        b1[: self.hot_k] = 0.65

        # Remaining channels specialize cleanly into spatiotemporal semantic subspaces
        rem = d_ffn - self.hot_k
        chan_per_reg = rem // num_regions
        for r in range(num_regions):
            c0 = self.hot_k + r * chan_per_reg
            c1 = self.hot_k + (r + 1) * chan_per_reg if r < num_regions - 1 else d_ffn
            # Primary region drives strong positive GELU response; neighbor drives mild negative/positive tail
            w_up[c0:c1] += 4.2 * self.region_vecs[r].unsqueeze(0)
            w_up[c0:c1] += 1.4 * self.region_vecs[(r + 1) % num_regions].unsqueeze(0)

        # Output weights with heavy-tailed channel norms (hot core carries larger norms)
        w_down_fd = torch.randn(d_ffn, d_model, generator=g).to(device) * (1.0 / math.sqrt(d_ffn))
        w_down_fd[: self.hot_k] *= 2.8
        b2 = torch.randn(d_model, generator=g).to(device) * 0.02

        self.w_up = w_up.to(torch.bfloat16).contiguous()
        self.b1 = b1.to(torch.bfloat16).contiguous()
        self.w_down_fd = w_down_fd.to(torch.bfloat16).contiguous()
        self.w_down_df = self.w_down_fd.T.contiguous()
        self.b2 = b2.to(torch.bfloat16).contiguous()
        self.w_down_norms = torch.linalg.vector_norm(self.w_down_fd.float(), dim=-1)

        # Precompute rank-128 SVD of W_up^T for Stage 3 comparison
        u, s, vh = torch.linalg.svd(self.w_up.float().T, full_matrices=False)  # [D, F]
        r = min(128, u.shape[1])
        self.svd_u = (u[:, :r] * s[:r].unsqueeze(0)).to(torch.bfloat16).contiguous()  # [D, r]
        self.svd_v = vh[:r].T.to(torch.bfloat16).contiguous()  # [F, r]

        # Fixed base noise for temporal continuity across diffusion steps
        self._base_noise = torch.randn(self.N, d_model, generator=g).to(device) * 0.12
        self._cond_shift = torch.randn(num_regions, d_model, generator=g).to(device) * 0.22

    @torch.no_grad()
    def sample_step(self, step_idx: int, num_steps: int = 50, cfg: bool = False) -> torch.Tensor:
        """Sample activations at denoising step `step_idx` exhibiting Activation Dispersion."""
        prog = step_idx / max(1, num_steps - 1)  # 0.0 (early noisy) -> 1.0 (late fine detail)
        base = self.region_vecs[self.token_regions]  # [N, D]
        # Late steps add richer fine texture & cross-region mixing (Activation Dispersion)
        dispersion = 0.04 + 0.18 * (prog ** 1.5)
        step_noise = torch.randn_like(base) * dispersion
        # Mild mixing with neighboring regions increases at late refinement steps
        nbr = self.region_vecs[(self.token_regions + 1) % self.num_regions]
        x_uncond = (1.0 - 0.12 * prog) * base + (0.20 * prog) * nbr + 0.05 * math.sin(0.05 * step_idx) * self._base_noise + step_noise

        # Inject sparse localized high-motion foreground tokens (tests 25% top-L2-norm anchors)
        fg_idx = torch.arange(0, self.N, 193, device=self.device)
        fg_reg = (self.token_regions[fg_idx] + 5) % self.num_regions
        x_uncond[fg_idx] = 1.5 * self.region_vecs[fg_reg] + 0.1 * step_noise[fg_idx]

        if not cfg:
            return x_uncond.to(torch.bfloat16)

        x_cond = x_uncond + 0.35 * self._cond_shift[self.token_regions] + 0.04 * torch.randn_like(base)
        return torch.stack([x_cond, x_uncond], dim=0).to(torch.bfloat16)


def eval_rel_l2(y_sparse: torch.Tensor, y_dense: torch.Tensor) -> float:
    return float((y_sparse.float() - y_dense.float()).norm() / y_dense.float().norm().clamp_min(1e-8))


def eval_psnr_db(y_sparse: torch.Tensor, y_dense: torch.Tensor) -> float:
    mse = float(F.mse_loss(y_sparse.float(), y_dense.float()).item())
    if mse <= 1e-12:
        return 99.0
    # Peak signal range (99.5th percentile magnitude)
    peak = float(torch.quantile(y_dense.float().abs().reshape(-1), 0.995).item())
    return 20.0 * math.log10(max(peak, 1e-4) / math.sqrt(mse))


def run_synthetic_phase0(device: torch.device, save_json: Path | None) -> dict:
    print("=" * 96)
    print("PHASE 0: 5-STAGE GO/NO-GO FALSIFICATION HARNESS (SYNTHETIC VIDEO DiT MODE)")
    print("=" * 96)
    gen = SyntheticVideoDiTGenerator(grid_thw=(8, 16, 32), d_model=512, d_ffn=2048, device=device)
    x_mid = gen.sample_step(step_idx=20, num_steps=50, cfg=False)
    y_dense = dense_ffn_cublas(x_mid, gen.w_up, gen.b1, gen.w_down_df, gen.b2, act_type="gelu_tanh")

    # Element-level GELU sparsity sanity check
    z_dense = F.gelu(F.linear(x_mid, gen.w_up, gen.b1), approximate="tanh")
    elem_sparsity = float((z_dense.abs() < 0.05).float().mean().item())
    print(f"Dataset geometry: N={gen.N} tokens {gen.grid_thw}, D={gen.D}, F={gen.F} | Element GELU near-zero sparsity: {elem_sparsity*100:.1f}%")

    report: Dict[str, object] = {"mode": "synthetic", "N": gen.N, "D": gen.D, "F": gen.F}

    # ------------------------------------------------------------------
    # STAGE 1: Tile Energy Sweep (G=1 vs 3D grids vs k-means at 50-70% skip)
    # ------------------------------------------------------------------
    print("\n--- STAGE 1: Tile Energy Sweep (Relative L2 Error ||Y_sparse - Y_dense||_F / ||Y_dense||_F) ---")
    partitions = {
        "Global (G=1)": build_global_partition(gen.N, device=device),
        "3D Grid M~256": build_3d_grid_partition(gen.grid_thw, target_tile_size=256, device=device),
        "3D Grid M~512": build_3d_grid_partition(gen.grid_thw, target_tile_size=512, device=device),
        "3D Grid M~1024": build_3d_grid_partition(gen.grid_thw, target_tile_size=1024, device=device),
        "3D Grid M~2048": build_3d_grid_partition(gen.grid_thw, target_tile_size=2048, device=device),
        "k-Means G=16": build_kmeans_partition(x_mid, num_tiles=16, num_iters=8),
        "k-Means G=32": build_kmeans_partition(x_mid, num_tiles=32, num_iters=8),
    }
    stage1_res = {}
    print(f"  {'Partition':18s} | {'G':>3s} | {'MinM':>5s} | {'50% skip':>9s} | {'60% skip':>9s} | {'70% skip':>9s}")
    for pname, part in partitions.items():
        x_perm = x_mid[part.perm_idx.long()]
        sal = compute_oracle_salience(x_perm, part, gen.w_up, gen.b1, gen.w_down_norms)
        errs = {}
        for sr in (0.50, 0.60, 0.70):
            k_act = max(128, int(round((1.0 - sr) * gen.F / 128)) * 128)
            idx = torch.topk(sal, k=k_act, dim=-1).indices.to(torch.int32).contiguous()
            y_sp = pytorch_indexed_ffn_ref(x_mid, gen.w_up, gen.b1, gen.w_down_fd, gen.b2, idx, part, unpermute=True)
            errs[sr] = eval_rel_l2(y_sp, y_dense)
        stage1_res[pname] = {f"{int(k*100)}%": round(v, 4) for k, v in errs.items()}
        print(
            f"  {pname:18s} | {part.num_tiles:3d} | {part.min_tile_size:5d} | "
            f"{errs[0.50]*100:8.2f}% | {errs[0.60]*100:8.2f}% | {errs[0.70]*100:8.2f}%"
        )
    s1_pass = stage1_res["3D Grid M~512"]["70%"] < 0.05 and stage1_res["3D Grid M~512"]["70%"] < stage1_res["Global (G=1)"]["70%"]
    print(f"  -> Stage 1 Gate (M>=512 @ 70% skip < 5% L2 err & beats G=1): {'PASS' if s1_pass else 'PIVOT/FAIL'}")
    report["stage1"] = {"results": stage1_res, "pass": s1_pass}

    # ------------------------------------------------------------------
    # STAGE 2: Activation Dispersion & Step (tau - 1) Mask Reuse Audit
    # ------------------------------------------------------------------
    print("\n--- STAGE 2: Activation Dispersion & Step (tau - 1) Mask Reuse Audit (M~512, 70% skip) ---")
    part512 = partitions["3D Grid M~512"]
    k_act_70 = max(128, int(round(0.30 * gen.F / 128)) * 128)
    prev_idx = None
    step_errs, reuse_recalls, jaccards = [], [], []
    eval_steps = [0, 5, 10, 20, 30, 40, 45, 49]
    for st in eval_steps:
        xs = gen.sample_step(step_idx=st, num_steps=50, cfg=False)
        yd = dense_ffn_cublas(xs, gen.w_up, gen.b1, gen.w_down_df, gen.b2)
        sal = compute_oracle_salience(xs[part512.perm_idx.long()], part512, gen.w_up, gen.b1, gen.w_down_norms)
        idx = torch.topk(sal, k=k_act_70, dim=-1).indices.to(torch.int32)
        ys = pytorch_indexed_ffn_ref(xs, gen.w_up, gen.b1, gen.w_down_fd, gen.b2, idx, part512)
        err = eval_rel_l2(ys, yd)
        step_errs.append((st, err))

        # Test reuse of immediate previous step (st - 1) mask
        if st > 0:
            xs_prev = gen.sample_step(step_idx=st - 1, num_steps=50, cfg=False)
            sal_prev = compute_oracle_salience(xs_prev[part512.perm_idx.long()], part512, gen.w_up, gen.b1, gen.w_down_norms)
            idx_prev = torch.topk(sal_prev, k=k_act_70, dim=-1).indices.to(torch.int32)
            # Energy recall of step (tau-1) mask evaluated on step tau salience
            oracle_e = torch.gather(sal ** 2, -1, idx.long()).sum()
            prev_e = torch.gather(sal ** 2, -1, idx_prev.long()).sum()
            rec = float((prev_e / oracle_e.clamp_min(1e-8)).item())
            # Mean Jaccard overlap across tiles
            jac_list = []
            for g in range(part512.num_tiles):
                a_set = set(idx[g].tolist())
                b_set = set(idx_prev[g].tolist())
                jac_list.append(len(a_set & b_set) / len(a_set | b_set))
            reuse_recalls.append(rec)
            jaccards.append(sum(jac_list) / len(jac_list))
            print(f"  step={st:2d} | L2 err={err*100:5.2f}% | step(t-1) energy recall={rec*100:6.2f}% | Jaccard={jaccards[-1]:.3f}")
        else:
            print(f"  step={st:2d} | L2 err={err*100:5.2f}%")

    mean_reuse_rec = sum(reuse_recalls) / len(reuse_recalls)
    s2_pass = mean_reuse_rec >= 0.95
    print(f"  -> Stage 2 Gate (step t-1 energy recall >= 95%): mean={mean_reuse_rec*100:.2f}% ({'PASS' if s2_pass else 'FAIL'})")
    report["stage2"] = {"step_errors": step_errs, "mean_reuse_recall": mean_reuse_rec, "pass": s2_pass}

    # ------------------------------------------------------------------
    # STAGE 3: Hybrid Anchor Probe vs Rank-128 SVD Proxy vs Oracle
    # ------------------------------------------------------------------
    print("\n--- STAGE 3: Hybrid Anchor Probing vs Rank-128 SVD Proxy (70% skip, M~512) ---")
    x_perm = x_mid[part512.perm_idx.long()]
    oracle_sal = compute_oracle_salience(x_perm, part512, gen.w_up, gen.b1, gen.w_down_norms)
    oracle_idx = torch.topk(oracle_sal, k=k_act_70, dim=-1).indices
    oracle_energy = torch.gather(oracle_sal ** 2, -1, oracle_idx).sum().item()

    stage3_res = {}
    for rho in (0.02, 0.03, 0.05, 0.10):
        ax, atids = select_hybrid_anchors(x_mid, part512, anchor_ratio=rho, strided_fraction=0.75, x_is_permuted=False)
        psal = compute_anchor_salience(ax, atids, part512.num_tiles, gen.w_up, gen.b1, gen.w_down_norms)
        pidx = torch.topk(psal, k=k_act_70, dim=-1).indices
        rec = float(torch.gather(oracle_sal ** 2, -1, pidx).sum().item() / max(oracle_energy, 1e-8))
        ov = probe_overhead_ratio(rho) * 100
        stage3_res[f"anchor_{int(rho*100)}pct"] = {"recall": round(rec, 4), "flop_overhead_pct": round(ov, 2)}
        print(f"  Hybrid Anchor rho={rho*100:4.1f}% | Oracle Energy Recall={rec*100:6.2f}% | Probe FLOP Overhead={ov:4.2f}%")

    svd_sal = compute_svd_proxy_salience(x_perm, part512, gen.svd_u, gen.svd_v, gen.b1, gen.w_down_norms)
    svd_idx = torch.topk(svd_sal, k=k_act_70, dim=-1).indices
    svd_rec = float(torch.gather(oracle_sal ** 2, -1, svd_idx).sum().item() / max(oracle_energy, 1e-8))
    svd_ov = svd_proxy_overhead_ratio(128, gen.D, gen.F) * 100
    stage3_res["svd_r128"] = {"recall": round(svd_rec, 4), "flop_overhead_pct": round(svd_ov, 2)}
    print(f"  Rank-128 SVD Proxy     | Oracle Energy Recall={svd_rec*100:6.2f}% | Proxy FLOP Overhead={svd_ov:4.2f}%")

    s3_pass = stage3_res["anchor_5pct"]["recall"] >= 0.95
    print(f"  -> Stage 3 Gate (<=5% anchor captures >=95% oracle energy): {stage3_res['anchor_5pct']['recall']*100:.2f}% ({'PASS' if s3_pass else 'FAIL'})")
    report["stage3"] = {"results": stage3_res, "pass": s3_pass}

    # ------------------------------------------------------------------
    # STAGE 4: CFG Mask Alignment + Compensation + MCKP-DP Schedule
    # ------------------------------------------------------------------
    print("\n--- STAGE 4: CFG Mask Alignment (w_cfg=7.5), Error Compensation & MCKP-DP ---")
    x_cfg = gen.sample_step(step_idx=25, num_steps=50, cfg=True)  # [2, N, D]: [cond, uncond]
    y_dense_cfg = dense_ffn_cublas(x_cfg, gen.w_up, gen.b1, gen.w_down_df, gen.b2)
    w_cfg = 7.5
    v_dense = y_dense_cfg[1] + w_cfg * (y_dense_cfg[0] - y_dense_cfg[1])

    # Collect offline calibration means mu_j
    cal = FFNCalibrator(num_layers=1, d_ffn=gen.F, num_time_bins=5, candidate_widths=[384, 512, 640, 768, 896, 1024])
    for b_idx, st in enumerate([5, 15, 25, 35, 45]):
        xs = gen.sample_step(step_idx=st, num_steps=50, cfg=False)
        zs = F.gelu(F.linear(xs[part512.perm_idx.long()], gen.w_up, gen.b1), approximate="tanh")
        cal.observe_ffn(0, b_idx, zs, gen.w_down_fd, tile_offsets=part512.tile_offsets)
    stats = cal.finalize_layer(0)
    sched = cal.build_mckp_schedule(target_skip_ratio=0.68)

    stage4_res = {}
    for label, cfg_aligned, use_bias, use_norm in [
        ("CFG Unaligned (raw)", False, False, False),
        ("CFG Aligned (raw)", True, False, False),
        ("CFG Aligned + MeanBias", True, True, False),
        ("CFG Aligned + NormRescale", True, False, True),
        ("CFG Aligned + Both", True, True, True),
    ]:
        mc = MaskConfig(
            skip_ratio=0.70,
            hot_core_ratio=0.05,
            anchor_ratio=0.05,
            cfg_aligned=cfg_aligned,
            enable_mean_bias_comp=use_bias,
            enable_norm_rescale=use_norm,
        )
        pred_eng = TileMaskPredictor(mc, d_ffn=gen.F)
        pred = pred_eng.predict(
            x=x_cfg, partition=part512, w_up_fd=gen.w_up, b1=gen.b1,
            w_down_norms=gen.w_down_norms, w_down_fd=gen.w_down_fd,
            mean_activation=stats.mean_activation.to(device), x_is_permuted=False,
        )
        y_sp = pytorch_indexed_ffn_ref(
            x_cfg, gen.w_up, gen.b1, gen.w_down_fd, gen.b2,
            pred.active_idx, part512, norm_scale=pred.norm_scale, delta_b2=pred.delta_b2, unpermute=True,
        )
        v_sp = y_sp[1] + w_cfg * (y_sp[0] - y_sp[1])
        psnr = eval_psnr_db(v_sp, v_dense)
        l2 = eval_rel_l2(v_sp, v_dense)
        stage4_res[label] = {"cfg_psnr_db": round(psnr, 2), "cfg_rel_l2": round(l2, 4)}
        print(f"  {label:28s} | CFG-guided PSNR={psnr:6.2f} dB | CFG Rel-L2={l2*100:5.2f}%")

    print(
        f"  MCKP-DP Heterogeneous Schedule (5 time bins): widths={sched.widths[0].tolist()} | "
        f"Total distortion {sched.total_distortion:.4f} vs Uniform {sched.uniform_distortion:.4f} "
        f"({(1.0 - sched.total_distortion / max(sched.uniform_distortion, 1e-8))*100:+.1f}%)"
    )
    cfg_gain_db = stage4_res["CFG Aligned (raw)"]["cfg_psnr_db"] - stage4_res["CFG Unaligned (raw)"]["cfg_psnr_db"]
    s4_pass = stage4_res["CFG Aligned (raw)"]["cfg_psnr_db"] >= 27.0 and cfg_gain_db > 0.0
    print(f"  -> Stage 4 Gate (CFG-aligned PSNR >= 27 dB & beats unaligned): {stage4_res['CFG Aligned (raw)']['cfg_psnr_db']:.2f} dB (gain {cfg_gain_db:+.2f} dB) ({'PASS' if s4_pass else 'PIVOT'})")
    report["stage4"] = {"results": stage4_res, "mckp_widths": sched.widths[0].tolist(), "pass": s4_pass}

    # ------------------------------------------------------------------
    # STAGE 5: Standalone Zero-Copy Triton Microbenchmark (Wan 2.1-1.3B 480p)
    # ------------------------------------------------------------------
    print("\n--- STAGE 5: Standalone Zero-Copy Triton Kernel Microbenchmark (Wan 2.1-1.3B 480p, 70% skip) ---")
    if device.type == "cuda" and TRITON_AVAILABLE:
        from scripts.bench_kernels import run_case

        r5 = run_case(
            "Wan2.1-1.3B 480p (70% skip)", N=32760, D=1536, F_dim=8960,
            G=60, K_act=2688, K_sh=512, dtype=torch.bfloat16, warmup=6, iters=15, include_probe=True,
        )
        s5_pass = r5["triton_speedup"] >= 2.0
        print(f"  -> Stage 5 Gate (>= 2.0x Triton MLP speedup over cuBLAS): {r5['triton_speedup']:.2f}x ({'PASS' if s5_pass else 'BELOW 2.0x ON THIS GPU'})")
        report["stage5"] = {**r5, "pass": s5_pass}
    else:
        s5_pass = False
        print("  [SKIP] CUDA + Triton required for Stage 5")
        report["stage5"] = {"pass": False}

    # Final Decision Gate
    all_pass = all([s1_pass, s2_pass, s3_pass, s4_pass, s5_pass])
    verdict = "FULL GO" if all_pass else ("CONDITIONAL / ALGORITHMIC PIVOT" if (s1_pass and s3_pass) else "INVESTIGATE")
    print("\n" + "=" * 96)
    print(f"PHASE 0 OVERALL VERDICT: {verdict}")
    print("=" * 96)
    report["verdict"] = verdict

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {save_json}")
    return report


def run_wan21_phase0(model_id: str, prompt: str, num_steps: int, height: int, width: int, num_frames: int) -> None:
    """Real Wan 2.1-1.3B Diffusers Phase 0 hook harness (ready for H100/A100 or local weights)."""
    ensure_diffusers_torch_compat()
    try:
        from diffusers import WanPipeline
    except Exception as exc:
        print(f"Could not import WanPipeline from diffusers: {exc}")
        return

    print(f"Loading {model_id} in BF16 (requires weights in HF cache or network)...")
    pipe = WanPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    pipe.to("cuda")

    # Compute patchified latent 3D grid (Wan VAE: 4x8x8, patch [1, 2, 2])
    t_lat = (num_frames - 1) // 4 + 1
    h_lat = height // 16
    w_lat = width // 16
    grid_thw = (t_lat, h_lat, w_lat)
    part512 = build_3d_grid_partition(grid_thw, target_tile_size=512, device="cuda")
    print(f"Wan 2.1 latent grid: {grid_thw} -> N={part512.num_tokens}, G={part512.num_tiles} tiles (min M={part512.min_tile_size})")

    # Register forward hooks on every transformer block FFN to collect Stage 1-3 diagnostics
    stats_per_layer: Dict[int, List[float]] = {i: [] for i in range(len(pipe.transformer.blocks))}
    handles = []

    for l_idx, blk in enumerate(pipe.transformer.blocks):
        w_up = blk.ffn.net[0].proj.weight
        b1 = blk.ffn.net[0].proj.bias
        w_down_fd = blk.ffn.net[2].weight.detach().T.contiguous()
        w_down_norms = torch.linalg.vector_norm(w_down_fd.float(), dim=-1)
        k_act = max(128, int(round(0.30 * w_up.shape[0] / 128)) * 128)

        def _make_hook(layer_i, wu, bias1, wdfd, wdn, ka):
            def _hook(_mod, inputs, output):
                x_in = inputs[0]
                if x_in.shape[-2] != part512.num_tokens:
                    return
                with torch.no_grad():
                    ax, atids = select_hybrid_anchors(x_in[0], part512, anchor_ratio=0.04, x_is_permuted=False)
                    sal = compute_anchor_salience(ax, atids, part512.num_tiles, wu, bias1, wdn)
                    idx = torch.topk(sal, k=ka, dim=-1).indices.to(torch.int32).contiguous()
                    y_sp = sparse_tile_ffn_triton(
                        x=x_in[0], w_up_fd=wu.contiguous(), b1=bias1, w_down_fd=wdfd, b2=blk.ffn.net[2].bias,
                        active_idx=idx, tile_offsets=part512.tile_offsets,
                        max_tile_size=part512.max_tile_size, perm_idx=part512.perm_idx,
                    )
                    stats_per_layer[layer_i].append(eval_rel_l2(y_sp, output[0]))
            return _hook

        handles.append(blk.ffn.register_forward_hook(_make_hook(l_idx, w_up, b1, w_down_fd, w_down_norms, k_act)))

    try:
        _ = pipe(prompt=prompt, height=height, width=width, num_frames=num_frames, num_inference_steps=num_steps)
    finally:
        for h in handles:
            h.remove()

    print("\nPer-Layer Mean Relative L2 Error at 70% Skip (4% Anchor Probe):")
    for l_idx, errs in stats_per_layer.items():
        if errs:
            print(f"  Layer {l_idx:2d}: mean L2 err = {sum(errs)/len(errs)*100:5.2f}% (over {len(errs)} calls)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 5-Stage Go/No-Go Falsification Harness")
    parser.add_argument("--mode", choices=["synthetic", "wan21"], default="synthetic")
    parser.add_argument("--model-id", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    parser.add_argument("--prompt", default="A golden retriever running along a sunlit beach in slow motion")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--save-json", type=Path, default=ROOT / "results" / "phase0_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "synthetic":
        run_synthetic_phase0(device=device, save_json=args.save_json)
    else:
        run_wan21_phase0(args.model_id, args.prompt, args.steps, args.height, args.width, args.frames)


if __name__ == "__main__":
    main()
