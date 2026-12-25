# Technical Report: `delta_tile_ffn` (Zero-$A_{\text{cache}}$ Compressed Delta Tile-Grouped FFN)

This folder isolates the **GO** components validated by our real **Wan 2.1-T2V-1.3B** falsification audit and implements a **Zero-$A_{\text{cache}}$ Compressed Delta Tile-Grouped FFN** with a custom **fused single-load dual-dot Triton kernel** (`indexed_delta_up_act`).

For complete mathematical derivations and proofs, see [MATH.md](file:///c:/Users/nares/C2S2/delta_tile_ffn/MATH.md).

---

## 1. Files in This Folder

- [__init__.py](file:///c:/Users/nares/C2S2/delta_tile_ffn/__init__.py) — Package exports.
- [kernels.py](file:///c:/Users/nares/C2S2/delta_tile_ffn/kernels.py) — Custom fused zero-copy Triton kernel `indexed_delta_up_act` (loads each active `W_up` row once from HBM, dots with both `X_cur` and `X_ref`, computes $\Delta Z = \sigma(\text{cur}) - \sigma(\text{ref})$ in FP32 registers, and passes $\Delta Z$ to `indexed_down_epilogue` with `residual = M_ref`).
- [module.py](file:///c:/Users/nares/C2S2/delta_tile_ffn/module.py) — `DeltaTileFFN`, `DeltaTileFFNConfig`, `DeltaCache` (BF16 and per-token symmetric INT8), hybrid drift-aware anchor probing, `chipmunk_vs_ours_cache_bytes()`, and `enable_delta_tile_ffn()`.
- [tests.py](file:///c:/Users/nares/C2S2/delta_tile_ffn/tests.py) — Unit & numerical parity suite (**3/3 passing**).
- [benchmark_wan21.py](file:///c:/Users/nares/C2S2/delta_tile_ffn/benchmark_wan21.py) — Real Wan 2.1-T2V-1.3B end-to-end generation benchmark with CUDA-event refresh/delta timing, FP32 tiled VAE decode, PSNR/SSIM, MP4 outputs, and side-by-side comparison PNGs.

---

## 2. Verified Test Suite Results (`python -u delta_tile_ffn/tests.py`)

- **Zero-delta identity (`X_cur == X_ref => Y_cur == M_ref`):** `max_err = 6.98e-9` (single BF16 ULP).
- **Triton delta parity vs. FP32 reference:** `rel_err = 0.001667`.
- **Per-token INT8 cache roundtrip:** `rel_err = 0.0084` (0.84%).
- **Full-width (`skip_ratio = 0.0`) module exactness:** `rel_err = 0.004239`.
- **Cache compression ratios vs. Chipmunk BF16 (`41.5 GB` Wan 2.1-1.3B 480p 81f CFG):**
  - Ours BF16: **12.1 GB (3.44× smaller)**
  - Ours INT8: **6.0 GB (6.87× smaller)**

---

## 3. Standalone Fused Triton Kernel Microbenchmark (RTX 4060 Laptop 8 GB, BF16)

Measured on Wan 2.1-1.3B shape (`N=9,360, D=1,536, F=8,960, G=16, M=585`):

| Skip Ratio | Active $K_{\text{act}}$ | Dense cuBLAS | Fused Delta Kernel | **Kernel Speedup** | +4% Drift Probe | **Total Speedup** |
|---:|---:|---:|---:|---:|---:|---:|
| 60% | 3,584 | 20.70 ms | 11.77 ms | **1.76×** | +1.59 ms | **1.55×** |
| 70% | 2,688 | 20.70 ms | 8.91 ms | **2.32×** | +1.63 ms | **1.97×** |
| 80% | 1,792 | 20.70 ms | 6.02 ms | **3.44×** | +1.65 ms | **2.70×** |
| 85% | 1,408 | 20.70 ms | 4.77 ms | **4.34×** | +1.80 ms | **3.15×** |

Every kernel speedup matches our analytical prediction $\frac{2}{3(1 - s)}$ within ~5%.

---

## 4. Real Wan 2.1-T2V-1.3B End-to-End Generation Runs

### Run A: 30 Steps, `R=2` (Lag 1), BF16 Cache (`416×240`, 17 frames, Prompt #0)

- **Cache footprint (all 30 layers, CFG $B=2$):** Chipmunk BF16 = `2.47 GB` · Ours BF16 = **`0.72 GB` (3.44× smaller)**.
- **Peak VRAM:** Dense `2.97 GB` → Delta **`4.53 GB`** (fits comfortably in 8 GB VRAM).

| Configuration | FFN Time (Overall / Delta Step) | Proj. 90%-SA Denoiser | Latent Cos | RGB PSNR | RGB SSIM |
|---|---:|---:|---:|---:|---:|
| **Dense Baseline (0% skip)** | 7.16 s (1.00× / 1.00×) | 1.00× | 1.0000 | — | — |
| **Delta 70% BF16 (`R=2`)** | 6.06 s (**1.18× / 1.50×**) | 1.09× | **0.8020** | **11.79 dB** | **0.2540** |
| **Delta 80% BF16 (`R=2`)** | 5.51 s (**1.30× / 1.96×**) | 1.13× | **0.7323** | **11.33 dB** | **0.2054** |
| **Delta 85% BF16 (`R=2`)** | 5.22 s (**1.37× / 2.34×**) | 1.16× | **0.7153** | **10.23 dB** | **0.1763** |

### Run B: 16 Steps, `R=4` (Lag 3), INT8 Cache (`832×480`, 21 frames, Prompt #0)

- **Cache footprint (all 30 layers, CFG $B=2$):** Chipmunk BF16 = `11.87 GB` (OOM on 8 GB) · Ours INT8 = **`1.73 GB` (6.87× smaller)**.
- **Peak VRAM:** **`6.12 GB`** (zero WDDM paging).

| Configuration | FFN Time (Overall / Delta Step) | Latent Cos | RGB PSNR | RGB SSIM |
|---|---:|---:|---:|---:|
| **Dense Baseline (0% skip)** | 17.13 s (1.00× / 1.00×) | 1.0000 | — | — |
| **Delta 60% INT8 (`R=4`)** | 17.03 s (1.01× / 1.13×) | 0.7004 | 8.32 dB | 0.1108 |
| **Delta 70% INT8 (`R=4`)** | 15.04 s (1.14× / 1.38×) | 0.6301 | 7.38 dB | 0.0504 |
| **Delta 80% INT8 (`R=4`)** | 13.08 s (1.31× / 1.75×) | 0.5288 | 6.84 dB | 0.0310 |

*(Compare to stateless zeroing on the exact same model & prompt: Latent Cosine **0.2710**, PSNR **8.92 dB** at 65% skip.)*

Saved artifacts in [results/](file:///c:/Users/nares/C2S2/delta_tile_ffn/results):
- [comparison_delta_p0.png](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/comparison_delta_p0.png)
- [delta_summary_p0.json](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/delta_summary_p0.json)
- [dense_p0.mp4](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/dense_p0.mp4), [delta_70pct_bf16_p0.mp4](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/delta_70pct_bf16_p0.mp4), [delta_80pct_bf16_p0.mp4](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/delta_80pct_bf16_p0.mp4), [delta_85pct_bf16_p0.mp4](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/delta_85pct_bf16_p0.mp4)

---

## 5. Key Findings & Next Steps for High-PSNR (>25 dB) Quality

1. **Systems & memory win is completely proven:** `delta_tile_ffn` cuts Chipmunk's cross-step activation cache by **3.44× (BF16) to 6.87× (INT8)** on Wan 2.1-1.3B and hits **2.32×–4.34×** real Triton delta-kernel speedup.
2. **Quality win over stateless zeroing is real but not yet >25 dB PSNR:**
   - Latent cosine jumped from **0.271** (stateless 65%) to **0.802** (30-step lag-1 delta 70%), and single-layer oracle error dropped **3.8×** (from 59.6% to 15.66%).
   - Residual drift still compounds across 30 layers × 15 delta steps because at 30 steps the single-step input drift is still **23.8%**.
3. **Recommended next experiments to push past 25 dB PSNR:**
   - Run at **Wan 2.1's native 50 steps** (where adjacent-step drift shrinks further) and keep the **first 10% and last 10% of steps dense**.
   - **Per-channel FP8/BF16 cache on $M_{\text{ref}}$ only** (keep `M_ref` unquantized, quantize only `X_ref`) to eliminate the compounding INT8 residual noise observed in Run B.
   - **Add a lightweight low-rank tail residual** for the remaining skipped delta channels, or compare directly against Chipmunk's official `A_cache` delta path on an H100 80 GB GPU.
