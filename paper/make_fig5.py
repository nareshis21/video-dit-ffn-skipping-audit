from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "figures"

def crop_frame(img_path: Path, row_idx: int, col_idx: int = 2, tw: int = 320, th: int = 184) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    header_h, row_lbl_h, pad = 36, 22, 6
    y0 = header_h + row_idx * (row_lbl_h + th + pad) + row_lbl_h
    x0 = pad + col_idx * (tw + pad)
    return im.crop((x0, y0, x0 + tw, y0 + th))

be_png = ROOT / "delta_tile_ffn" / "results" / "breakeven_50step_p0.png"
st_png = ROOT / "results" / "wan21_bench" / "comparison_p0.png"

# Row indices: breakeven has Dense(0), Delta20(1), Diff(2), Delta40(3), Diff(4), Delta60(5), Diff(6), Delta70(7), Diff(8)
# Stateless comparison_p0.png has Dense(0), 40%(1), Diff(2), 50%(3), Diff(4), 65%(5), Diff(6)
panels = [
    ("Dense 50-step\n(Baseline)", crop_frame(be_png, 0)),
    ("Stateless 65%*\n(8.92 dB, 0.19)", crop_frame(st_png, 5)),
    ("Delta 20% (50s)\n(15.45 dB, 0.82x)", crop_frame(be_png, 1)),
    ("Delta 60% (50s)\n(10.68 dB, 1.04x)", crop_frame(be_png, 5)),
    ("Delta 70% (50s)\n(11.98 dB, 1.12x)", crop_frame(be_png, 7)),
]

plt.rcParams.update({"font.family": "serif", "font.size": 8.2})
fig, axes = plt.subplots(1, 5, figsize=(9.6, 1.95))
for ax, (title, img) in zip(axes, panels):
    ax.imshow(img)
    ax.set_title(title, fontsize=8.0, fontweight="bold", pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#444444")
        sp.set_linewidth(0.6)

fig.tight_layout(w_pad=0.35)
out_pdf = OUT_DIR / "fig5_visual_comparison.pdf"
fig.savefig(out_pdf, bbox_inches="tight", dpi=200)
plt.close(fig)
print("Saved:", out_pdf)
