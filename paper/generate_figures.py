"""Generate crisp vector PDF figures for the arXiv LaTeX paper from verified JSON logs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

PAL = {
    "navy": "#1E3A5F",
    "blue": "#2E75B6",
    "teal": "#2A9D8F",
    "amber": "#E9A03B",
    "red": "#C84B31",
    "purple": "#6D597A",
    "gray": "#6C757D",
}


def fig1_activation_and_oracle() -> None:
    p0 = json.loads((ROOT / "results" / "wan21_bench" / "wan21_summary_p0.json").read_text())["phase0_real"]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45))

    # Panel A: Per-layer fraction of channels needed for 95% energy (measured on Wan 2.1-1.3B Layer 0..27)
    layers = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]
    frac_95 = [88.1, 57.2, 77.8, 80.6, 77.3, 76.9, 76.6, 73.9, 67.0, 71.3]
    neg_lobe = [67.0, 72.0, 71.4, 71.4, 68.0, 69.2, 61.1, 60.1, 57.8, 55.1]

    ax = axes[0]
    ax.plot(layers, frac_95, marker="o", lw=2.0, color=PAL["red"], label="Channels for 95% energy (%)")
    ax.plot(layers, neg_lobe, marker="s", lw=1.8, linestyle="--", color=PAL["navy"], label="Neg. lobe $Z < -0.01$ (%)")
    ax.axhline(30.0, color=PAL["teal"], linestyle=":", lw=1.6, label="70%-skip target (30% kept)")
    ax.set_xlabel("Transformer Block Index")
    ax.set_ylabel("Channel / Activation Share (%)")
    ax.set_title("(a) Wan 2.1-1.3B FFNs Are Dense (Not ~80% Sparse)")
    ax.set_ylim(20, 98)
    ax.set_xticks(layers)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)

    # Panel B: Stage 1 Tile Energy Sweep (oracle mask, real Wan 2.1-1.3B)
    ax = axes[1]
    skips = [50, 60, 65, 70]
    s1 = p0["stage1"]
    series = [
        ("Global (G=1)", PAL["gray"], "^", ":"),
        ("3D Grid M~2048", PAL["purple"], "v", "-."),
        ("3D Grid M~512", PAL["blue"], "o", "-"),
        ("3D Grid M~256", PAL["teal"], "s", "-"),
        ("k-Means G=16", PAL["amber"], "D", "--"),
    ]
    for name, color, mk, ls in series:
        vals = [s1[name][f"{s}%"] * 100 for s in skips]
        ax.plot(skips, vals, marker=mk, linestyle=ls, lw=1.8, markersize=5, color=color, label=name)
    ax.axhline(20.0, color=PAL["red"], linestyle="--", lw=1.5, label="Abort threshold (20%)")
    ax.axhline(5.0, color=PAL["teal"], linestyle=":", lw=1.5, label="Target threshold (5%)")
    ax.set_xlabel("Stateless Channel Skip Ratio (%)")
    ax.set_ylabel("Relative $L_2$ FFN Error (%)")
    ax.set_title("(b) Exact-Oracle Tile Sweep (Mid-Step, 7 Layers)")
    ax.set_xticks(skips)
    ax.set_ylim(0, 68)
    ax.legend(loc="lower right", ncol=2, fontsize=6.9, frameon=True, framealpha=0.94, bbox_to_anchor=(1.0, 0.31))

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig1_activation_and_oracle.pdf")
    plt.close(fig)


def fig2_delta_trilemma() -> None:
    be = json.loads((ROOT / "delta_tile_ffn" / "results" / "breakeven_50step_p0.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45))

    # Panel A: Measured Layer-15 single-step drift across schedules
    ax = axes[0]
    cats = ["16-step\n(4→5)", "30-step\n(15→16)", "50-step\n(9→10)", "50-step\n(24→25)", "50-step\n(39→40)"]
    drifts = [52.39, 23.84, 45.5, 22.9, 15.9]
    colors = [PAL["red"], PAL["amber"], PAL["red"], PAL["amber"], PAL["teal"]]
    bars = ax.bar(cats, drifts, color=colors, width=0.62, edgecolor="#222222", linewidth=0.5)
    for b, v in zip(bars, drifts):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylabel("Single-Step Input Drift $\\|\\Delta X\\|_F / \\|X\\|_F$ (%)")
    ax.set_title("(a) Consecutive-Step Drift on Wan 2.1 Layer 15")
    ax.set_ylim(0, 62)

    # Panel B: 50-step Break-Even Curve (dual axis: PSNR vs FFN Speedup)
    ax = axes[1]
    runs = be["runs"]
    skips = [r["skip_ratio"] * 100 for r in runs]
    psnrs = [r["psnr_db"] for r in runs]
    sps = [r["ffn_speedup"] for r in runs]

    ax.axvspan(33.3, 75, color=PAL["teal"], alpha=0.07, label="FLOP-faster zone ($s > 33.3\\%$)")
    ax.axvline(33.3, color=PAL["teal"], linestyle="--", lw=1.3)
    l1 = ax.plot(skips, psnrs, marker="o", lw=2.1, color=PAL["navy"], label="RGB PSNR (dB, left)")
    ax.axhline(25.0, color=PAL["red"], linestyle=":", lw=1.5, label="Quality bar (25 dB)")
    ax.set_xlabel("Delta Channel Skip Ratio (%)")
    ax.set_ylabel("RGB PSNR vs. Dense (dB)", color=PAL["navy"])
    ax.tick_params(axis="y", labelcolor=PAL["navy"])
    ax.set_ylim(8, 28)
    ax.set_xlim(16, 74)
    ax.set_xticks(skips)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l2 = ax2.plot(skips, sps, marker="s", lw=2.1, linestyle="-.", color=PAL["amber"], label="Overall FFN Speedup (right)")
    ax2.axhline(1.0, color=PAL["amber"], linestyle=":", lw=1.1, alpha=0.8)
    ax2.set_ylabel("Overall FFN Speedup ($\\times$)", color="#B87314")
    ax2.tick_params(axis="y", labelcolor="#B87314")
    ax2.set_ylim(0.65, 1.35)

    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper center", fontsize=7.6, frameon=True, framealpha=0.92)
    ax.set_title("(b) 50-Step Break-Even: No Fast + High-PSNR Point")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(OUT_DIR / "fig2_delta_trilemma.pdf")
    plt.close(fig)


def fig3_memory_and_kernels() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45))

    # Panel A: Cross-step activation cache memory wall (CFG B=2, GB)
    ax = axes[0]
    models = ["Wan 2.1-1.3B\n(480p, 81f)", "Wan 2.1-14B\n(720p, 81f)", "Hunyuan-13B\n(720p, 129f)"]
    cm_bf16 = [41.55, 230.5, 440.7]
    ours_bf16 = [12.08, 123.9, 175.2]
    ours_int8 = [6.05, 62.0, 87.6]

    x = np.arange(len(models))
    w = 0.25
    ax.bar(x - w, cm_bf16, w, color=PAL["red"], label="Chipmunk BF16 ($A+M+T_m$)")
    ax.bar(x, ours_bf16, w, color=PAL["blue"], label="Ours BF16 ($X_{\\text{ref}}+M_{\\text{ref}}$)")
    ax.bar(x + w, ours_int8, w, color=PAL["teal"], label="Ours INT8 ($X_{\\text{ref}}+M_{\\text{ref}}$)")
    ax.axhline(80.0, color="#222222", linestyle="--", lw=1.2, label="80 GB H100/A100 VRAM")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("Cross-Step Cache Footprint (GB, log)")
    ax.set_title("(a) Zero-$A_{\\text{cache}}$ Cuts Memory 3.4–6.9$\\times$")
    ax.set_ylim(2, 900)
    ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)

    # Panel B: Verified RTX 4060 Triton kernel speedups vs dense cuBLAS
    ax = axes[1]
    skips = [60, 70, 80, 85]
    delta_ker = [1.76, 2.32, 3.44, 4.34]
    delta_probe = [1.55, 1.97, 2.70, 3.15]
    ideal_delta = [2.0 / (3.0 * (1.0 - s / 100.0)) for s in skips]

    ax.plot(skips, ideal_delta, color=PAL["gray"], linestyle=":", lw=1.7, label="Ideal $2 / [3(1-s)]$")
    ax.plot(skips, delta_ker, marker="o", lw=2.0, color=PAL["navy"], label="Fused Delta Kernel")
    ax.plot(skips, delta_probe, marker="s", lw=2.0, color=PAL["teal"], label="Fused Delta + 4% Probe")
    ax.scatter([70], [3.12], color=PAL["amber"], marker="*", s=130, zorder=5, label="Stateless ZeroCopy (70%)")
    ax.scatter([70], [1.91], color=PAL["red"], marker="X", s=65, zorder=5, label="Naive 3D Copy (70%)")
    ax.set_xlabel("Channel Skip Ratio (%)")
    ax.set_ylabel("FFN Speedup vs. Dense cuBLAS ($\\times$)")
    ax.set_title("(b) Verified RTX 4060 BF16 Kernel Speedups")
    ax.set_xticks(skips)
    ax.set_ylim(1.0, 5.0)
    ax.legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "fig3_memory_and_kernels.pdf")
    plt.close(fig)


def fig4_path_a_relufy() -> None:
    data = json.loads((ROOT / "path_a_relufy" / "results" / "layer15_relufy_summary.json").read_text())["results"]

    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    skips = [0, 50, 60, 70, 80]
    styles = [
        ("Frozen GELU (unmodified)", PAL["red"], "o", "--"),
        ("Shifted-ReLU (lr=1e-4, l1=0)", PAL["blue"], "s", "-"),
        ("Shifted-ReLU (lr=1e-4, l1=0.05)", PAL["purple"], "^", "-"),
        ("Shifted-ReLU (lr=1e-4, l1=0.10)", PAL["teal"], "D", "-"),
    ]
    by_label = {r["label"]: r for r in data}
    for label, color, mk, ls in styles:
        r = by_label[label]
        ys = [
            r["dense_student_l2"] * 100,
            r["skip_50pct_l2"] * 100,
            r["skip_60pct_l2"] * 100,
            r["skip_70pct_l2"] * 100,
            r["skip_80pct_l2"] * 100,
        ]
        disp = label
        if "l1=0.10" in label:
            disp = "Shifted-ReLU ($\\lambda=0.10$, 70.8% zero)"
        elif "l1=0.05" in label:
            disp = "Shifted-ReLU ($\\lambda=0.05$, 69.6% zero)"
        elif "l1=0)" in label:
            disp = "Shifted-ReLU ($\\lambda=0.00$, 68.3% zero)"
        else:
            disp = "Frozen GELU (15.3% near-zero)"
        ax.plot(skips, ys, marker=mk, linestyle=ls, lw=1.9, markersize=5.2, color=color, label=disp)

    ax.axhline(5.0, color=PAL["gray"], linestyle=":", lw=1.3, label="Target threshold (5%)")
    ax.set_xlabel("Held-Out Tile-Grouped Channel Skip Ratio (%)")
    ax.set_ylabel("Relative $L_2$ FFN Error (%)")
    ax.set_title("Shifted-ReLU Distillation Pilot (18 s, Unseen Prompt #3)")
    ax.set_xticks(skips)
    ax.set_ylim(0, 82)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_path_a_relufy.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig1_activation_and_oracle()
    fig2_delta_trilemma()
    fig3_memory_and_kernels()
    fig4_path_a_relufy()
    print(f"Generated 4 PDF figures in {OUT_DIR}")
