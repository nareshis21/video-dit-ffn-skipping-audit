"""Path A Falsification Test: Single-Layer Shifted-ReLU Distillation on Real Wan 2.1-T2V-1.3B Layer 15.

Tests whether replacing Wan 2.1's dense `GELU(z)` (68% negative lobe, ~45-60% stateless skip error)
with `ReLU(z - tau)` and running short layer-wise FFN distillation against the frozen dense teacher
unlocks genuine >=60-70% tile-grouped sparsity on an UNSEEN held-out prompt.

Data split (zero leakage):
  - Train:    Prompts #0, #1, #2 x 4 denoising steps (12 x 1,950 = 23,400 tokens)
  - Held-out: Prompt  #3         x 4 denoising steps ( 4 x 1,950 =  7,800 tokens)

Usage:
    python -u path_a_relufy/test_layer15_relufy.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.benchmark_wan21 import DEFAULT_EMBEDS_PATH, DEFAULT_MODEL_DIR, load_prompt_embeddings
from sparse_tile_ffn.module import ensure_diffusers_torch_compat
from sparse_tile_ffn.tile_router import build_3d_grid_partition

ensure_diffusers_torch_compat()
from diffusers import UniPCMultistepScheduler, WanTransformer3DModel  # noqa: E402


@torch.no_grad()
def collect_layer_activations(
    transformer: WanTransformer3DModel,
    sched_cfg: dict,
    embeds_path: Path,
    prompt_idxs: List[int],
    layer_idx: int = 15,
    height: int = 240,
    width: int = 416,
    frames: int = 17,
    num_steps: int = 16,
    capture_steps: Tuple[int, ...] = (2, 6, 10, 14),
    guidance: float = 5.0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Collect real `(X_in, Y_dense)` pairs at Layer `layer_idx` across prompts & steps."""
    t_lat = (frames - 1) // 4 + 1
    h_lat = height // 8
    w_lat = width // 8

    xs: List[torch.Tensor] = []
    ys: List[torch.Tensor] = []
    state = {"step": 0, "is_cond": True}

    def _hook(_m, inp, out):
        if state["is_cond"] and state["step"] in capture_steps:
            xs.append(inp[0][0].detach().to(torch.bfloat16).cpu())
            ys.append(out[0].detach().to(torch.bfloat16).cpu())

    h = transformer.blocks[layer_idx].ffn.register_forward_hook(_hook)
    try:
        for p_idx in prompt_idxs:
            _, pos_emb, neg_emb = load_prompt_embeddings(embeds_path, p_idx)
            pos_g = pos_emb.to(device)
            neg_g = neg_emb.to(device)

            sched = UniPCMultistepScheduler.from_config(sched_cfg)
            sched.set_timesteps(num_steps, device=device)
            sched.set_begin_index(0)
            gen = torch.Generator(device=device).manual_seed(100 + p_idx)
            lat = torch.randn((1, 16, t_lat, h_lat, w_lat), generator=gen, device=device, dtype=torch.float32)

            for s_idx, t in enumerate(sched.timesteps):
                state["step"] = s_idx
                t_in = t.expand(1)
                lat_bf16 = lat.to(torch.bfloat16)

                state["is_cond"] = True
                nc = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=pos_g, return_dict=False)[0]
                state["is_cond"] = False
                nu = transformer(hidden_states=lat_bf16, timestep=t_in, encoder_hidden_states=neg_g, return_dict=False)[0]

                np_ = nu.float() + guidance * (nc.float() - nu.float())
                lat = sched.step(np_, t, lat, return_dict=False)[0]
    finally:
        h.remove()

    return xs, ys


class ShiftedReLUFFN(nn.Module):
    """Drop-in Wan 2.1 FFN with learnable per-channel shifted-ReLU: `ReLU(X W_up + b1 - tau)`."""

    def __init__(self, w_up: nn.Linear, w_down: nn.Linear, init_tau: float = 0.0) -> None:
        super().__init__()
        d_ffn, d_model = w_up.weight.shape
        self.w_up = nn.Linear(d_model, d_ffn, bias=True)
        self.w_down = nn.Linear(d_ffn, d_model, bias=True)
        self.tau = nn.Parameter(torch.full((d_ffn,), float(init_tau)))
        with torch.no_grad():
            self.w_up.weight.copy_(w_up.weight.float())
            self.w_up.bias.copy_(w_up.bias.float())
            self.w_down.weight.copy_(w_down.weight.float())
            self.w_down.bias.copy_(w_down.bias.float())

    def forward_with_act(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = F.relu(self.w_up(x) - self.tau)
        y = self.w_down(z)
        return y, z

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, _ = self.forward_with_act(x)
        return y


@torch.no_grad()
def eval_tile_skip_oracle(
    x_list: List[torch.Tensor],
    y_dense_list: List[torch.Tensor],
    w_up_weight: torch.Tensor,
    b1_eff: torch.Tensor,
    w_down_weight: torch.Tensor,
    b2: torch.Tensor,
    act_mode: str,
    part,
    skip_ratios: Tuple[float, ...] = (0.50, 0.60, 0.70, 0.80),
) -> Dict[str, float]:
    """Evaluate exact element sparsity, dense student error, and held-out tile-grouped oracle skip error."""
    device = w_up_weight.device
    wd_fd = w_down_weight.T.contiguous()  # [F, D]
    w_norms = torch.linalg.vector_norm(wd_fd.float(), dim=-1)
    perm = part.perm_idx.long()
    offs = part.tile_offsets.tolist()
    F_dim = w_up_weight.shape[0]

    elem_zero_list = []
    dense_err_list = []
    skip_errs: Dict[float, List[float]] = {sr: [] for sr in skip_ratios}

    for x_cpu, y_cpu in zip(x_list, y_dense_list):
        x = x_cpu.to(device=device, dtype=torch.float32)
        yd = y_cpu.to(device=device, dtype=torch.float32)
        yd_norm = yd.norm().clamp_min(1e-8)

        pre = F.linear(x, w_up_weight.float(), b1_eff.float())
        if act_mode == "gelu_tanh":
            z = F.gelu(pre, approximate="tanh")
            elem_zero_list.append(float((z.abs() < 0.05).float().mean().item()))
        else:
            z = F.relu(pre)
            elem_zero_list.append(float((z == 0.0).float().mean().item()))

        y_full = z @ wd_fd.float() + b2.float()
        dense_err_list.append(float((y_full - yd).norm() / yd_norm))

        for sr in skip_ratios:
            k_act = max(128, int(round((1.0 - sr) * F_dim / 128.0)) * 128)
            y_sp = torch.empty_like(y_full)
            for g in range(part.num_tiles):
                toks = perm[offs[g] : offs[g + 1]]
                zt = z[toks]
                sal = torch.linalg.vector_norm(zt, dim=0) * w_norms
                keep = torch.topk(sal, k=k_act, sorted=False).indices
                y_sp[toks] = zt[:, keep] @ wd_fd[keep].float() + b2.float()
            skip_errs[sr].append(float((y_sp - yd).norm() / yd_norm))

    out = {
        "elem_sparsity": sum(elem_zero_list) / len(elem_zero_list),
        "dense_student_l2": sum(dense_err_list) / len(dense_err_list),
    }
    for sr in skip_ratios:
        out[f"skip_{int(sr*100)}pct_l2"] = sum(skip_errs[sr]) / len(skip_errs[sr])
    return out


def train_relufy_student(
    base_w_up: nn.Linear,
    base_w_down: nn.Linear,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val_list: List[torch.Tensor],
    y_val_list: List[torch.Tensor],
    part,
    label: str,
    init_tau: float,
    l1_lambda: float,
    num_steps: int = 350,
    batch_size: int = 1024,
    lr: float = 1e-4,
    device: torch.device = torch.device("cuda"),
) -> dict:
    """Distill a single frozen Wan 2.1 FFN layer into a Shifted-ReLU student."""
    student = ShiftedReLUFFN(base_w_up, base_w_down, init_tau=init_tau).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": [student.w_up.weight, student.w_up.bias, student.w_down.weight, student.w_down.bias], "lr": lr},
            {"params": [student.tau], "lr": lr * 10.0},
        ],
        weight_decay=0.0,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_steps, eta_min=lr * 0.05)

    n_tok = x_train.shape[0]
    t0 = time.perf_counter()
    final_recon = 0.0
    for step in range(num_steps):
        idx = torch.randint(0, n_tok, (batch_size,), device=device)
        xb = x_train[idx].float()
        yb = y_train[idx].float()

        y_hat, z = student.forward_with_act(xb)
        mse = F.mse_loss(y_hat, yb)
        denom = (yb * yb).mean().clamp_min(1e-6)
        loss_recon = mse / denom
        loss_l1 = z.mean()  # z >= 0 after ReLU, so E[|z|] == E[z]
        loss = loss_recon + l1_lambda * loss_l1

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == num_steps - 1:
            final_recon = float(loss_recon.sqrt().item())

    train_s = time.perf_counter() - t0
    b1_eff = (student.w_up.bias - student.tau).detach()
    metrics = eval_tile_skip_oracle(
        x_val_list, y_val_list,
        student.w_up.weight.detach(), b1_eff,
        student.w_down.weight.detach(), student.w_down.bias.detach(),
        act_mode="relu", part=part,
    )
    metrics["label"] = label
    metrics["init_tau"] = init_tau
    metrics["l1_lambda"] = l1_lambda
    metrics["train_s"] = round(train_s, 1)
    metrics["mean_tau"] = round(float(student.tau.mean().item()), 4)
    metrics["final_train_l2"] = round(final_recon, 4)
    print(
        f"  {label:30s} | ExactZero: {metrics['elem_sparsity']*100:5.1f}% | "
        f"tr0%: {final_recon*100:5.2f}% | "
        f"va0%: {metrics['dense_student_l2']*100:5.2f}% | "
        f"50%: {metrics['skip_50pct_l2']*100:5.2f}% | "
        f"60%: {metrics['skip_60pct_l2']*100:5.2f}% | "
        f"70%: {metrics['skip_70pct_l2']*100:5.2f}% | "
        f"80%: {metrics['skip_80pct_l2']*100:5.2f}% | ({train_s:.1f}s)"
    )
    return metrics


def main() -> None:
    device = torch.device("cuda")
    layer_idx = 15
    height, width, frames = 240, 416, 17
    out_dir = ROOT / "path_a_relufy" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 112)
    print(f"PATH A TEST: Single-Layer Shifted-ReLU Distillation on Real Wan 2.1-T2V-1.3B Layer {layer_idx}")
    print("=" * 112)

    tr = WanTransformer3DModel.from_pretrained(DEFAULT_MODEL_DIR / "transformer", torch_dtype=torch.bfloat16).to(device).eval()
    sched_cfg = UniPCMultistepScheduler.from_pretrained(DEFAULT_MODEL_DIR / "scheduler").config

    t0 = time.perf_counter()
    x_tr_list, y_tr_list = collect_layer_activations(tr, sched_cfg, DEFAULT_EMBEDS_PATH, [0, 1, 2], layer_idx=layer_idx, height=height, width=width, frames=frames)
    x_va_list, y_va_list = collect_layer_activations(tr, sched_cfg, DEFAULT_EMBEDS_PATH, [3], layer_idx=layer_idx, height=height, width=width, frames=frames)
    print(f"Collected {len(x_tr_list)} train tensors ({sum(x.shape[0] for x in x_tr_list)} tokens) & {len(x_va_list)} held-out tensors (prompt #3) in {time.perf_counter()-t0:.1f}s")

    # Keep copy of Layer 15 weights and free transformer VRAM before distillation
    blk_ffn = tr.blocks[layer_idx].ffn
    base_w_up = nn.Linear(blk_ffn.net[0].proj.in_features, blk_ffn.net[0].proj.out_features, bias=True).to(device)
    base_w_down = nn.Linear(blk_ffn.net[2].in_features, blk_ffn.net[2].out_features, bias=True).to(device)
    with torch.no_grad():
        base_w_up.weight.copy_(blk_ffn.net[0].proj.weight.float())
        base_w_up.bias.copy_(blk_ffn.net[0].proj.bias.float())
        base_w_down.weight.copy_(blk_ffn.net[2].weight.float())
        base_w_down.bias.copy_(blk_ffn.net[2].bias.float())

    del tr
    torch.cuda.empty_cache()

    part = build_3d_grid_partition(((frames - 1) // 4 + 1, height // 16, width // 16), target_tile_size=512, device=device)

    print("\nHeld-Out Prompt #3 Evaluation (M_tile ~ 512, exact oracle channel mask):")
    # 1. Frozen unmodified GELU baseline
    gelu_base = eval_tile_skip_oracle(
        x_va_list, y_va_list, base_w_up.weight, base_w_up.bias, base_w_down.weight, base_w_down.bias,
        act_mode="gelu_tanh", part=part,
    )
    gelu_base["label"] = "Frozen GELU (unmodified)"
    print(
        f"  {'Frozen GELU (unmodified)':30s} | |Z|<0.05: {gelu_base['elem_sparsity']*100:5.1f}% | "
        f"0%skip L2: {gelu_base['dense_student_l2']*100:5.2f}% | "
        f"50%: {gelu_base['skip_50pct_l2']*100:5.2f}% | "
        f"60%: {gelu_base['skip_60pct_l2']*100:5.2f}% | "
        f"70%: {gelu_base['skip_70pct_l2']*100:5.2f}% | "
        f"80%: {gelu_base['skip_80pct_l2']*100:5.2f}%"
    )

    # Concatenate train activations on GPU (only ~144 MB BF16!)
    x_train = torch.cat(x_tr_list, dim=0).to(device)
    y_train = torch.cat(y_tr_list, dim=0).to(device)

    results = [gelu_base]
    for label, init_tau, l1_lam, steps in [
        ("Shifted-ReLU (lr=1e-4, l1=0)", 0.0, 0.0, 600),
        ("Shifted-ReLU (lr=1e-4, l1=0.01)", 0.0, 0.01, 600),
        ("Shifted-ReLU (lr=1e-4, l1=0.05)", 0.05, 0.05, 600),
        ("Shifted-ReLU (lr=1e-4, l1=0.10)", 0.10, 0.10, 600),
    ]:
        res = train_relufy_student(
            base_w_up, base_w_down, x_train, y_train, x_va_list, y_va_list, part,
            label=label, init_tau=init_tau, l1_lambda=l1_lam, num_steps=steps, device=device,
        )
        results.append(res)

    summary = {"layer_idx": layer_idx, "train_prompts": [0, 1, 2], "heldout_prompt": 3, "results": results}
    out_json = out_dir / "layer15_relufy_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved Path A summary to: {out_json}")


if __name__ == "__main__":
    main()
