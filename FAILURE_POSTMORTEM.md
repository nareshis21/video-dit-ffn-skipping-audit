# Post-Mortem: Why Training-Free FFN Channel Skipping (`sparse_tile_ffn`) and Delta Tile FFN (`delta_tile_ffn`) Failed on Real Wan 2.1-T2V-1.3B

**Date:** December 25, 2026  
**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8.59 GB VRAM, CC 8.9)  
**Model:** `Wan2.1-T2V-1.3B-Diffusers` (BF16, 30 layers, $D=1536$, $F=8960$, $5.83\times$ expansion)  
**Prompt:** Prompt #0 from `prompts_100.json` with precomputed UMT5-XXL embeddings from `wan21_prompt_embeddings_100.pt` (properly zero-padded using `attention_masks` / `negative_attention_mask`)  
**Verdict:** **NO-GO** for training-free FFN channel skipping (both stateless zeroing and compressed delta recompute) on unmodified pretrained Wan 2.1-T2V-1.3B.

---

## 1. Executive Summary

Both training-free algorithmic hypotheses failed to produce pixel-faithful video (**target: PSNR $\ge$ 25–28 dB, SSIM $\ge$ 0.85**):

| Method | Best Tested Config | Real FFN Speedup | Latent Cosine | RGB PSNR | RGB SSIM | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Stateless Tile FFN** (`sparse_tile_ffn`) | 40% skip, MCKP+MeanBias (`832×480`, 21f, 16 steps) | 1.14× | 0.6376 | **9.34 dB** | **0.2298** | **FAIL** |
| **Stateless Tile FFN** (`sparse_tile_ffn`) | 65% skip, MCKP+MeanBias (`832×480`, 21f, 16 steps) | **2.30×** | 0.2710 | **8.92 dB** | **0.1895** | **FAIL** |
| **Delta Tile FFN** (`delta_tile_ffn`, INT8) | 60% skip, `R=4`, INT8 (`832×480`, 21f, 16 steps) | 1.01× (delta 1.13×) | 0.7004 | **8.32 dB** | **0.1108** | **FAIL** |
| **Delta Tile FFN** (`delta_tile_ffn`, BF16) | 70% skip, `R=2`, BF16 (`416×240`, 17f, 30 steps) | 1.18× (delta 1.50×) | 0.8020 | **11.79 dB** | **0.2540** | **FAIL** |
| **Delta Tile FFN** (`delta_tile_ffn`, 50-step) | 20% skip, `5+5` dense bookends, `R=2` (`416×240`, 17f) | **0.82×** *(slower)* | 0.9421 | **15.45 dB** | **0.5997** | **FAIL** |
| **Delta Tile FFN** (`delta_tile_ffn`, 50-step) | 60% skip, `5+5` dense bookends, `R=2` (`416×240`, 17f) | 1.04× (delta 1.19×) | 0.7838 | **10.68 dB** | **0.3022** | **FAIL** |
| **Delta Tile FFN** (`delta_tile_ffn`, 50-step) | 70% skip, `5+5` dense bookends, `R=2` (`416×240`, 17f) | 1.12× (delta 1.48×) | 0.8296 | **11.98 dB** | **0.3252** | **FAIL** |

Crucially, **every failure was algorithmic, not a kernel bug**: at $K_{\text{act}} = F$ (0% skip), both Triton kernels match Wan 2.1's dense cuBLAS output to **~0.004 relative $L_2$ error** (BF16 precision).

---

## 2. Why `sparse_tile_ffn` (Stateless Training-Free Skipping) Failed

The original feasibility document (`Video DiT FFN Skipping Feasibility.md`) assumed pure DiT FFNs exhibit **~80% element-level GELU sparsity**, enabling coarse tiles ($M_{\text{tile}} \ge 512$) to drop 60–70% of channels with **<5% relative $L_2$ error** (and a **Hard Kill** gate at **>20% error even at 50% skip**).

### Root Cause #1: Pretrained Wan 2.1-1.3B GELU Activations Are Dense, Not Sparse
Measured directly on live `Wan2.1-T2V-1.3B` activations (midpoint step, 7 layers, `832×480`, 21f):
- Near-zero activations (`|Z| < 0.05`): **17.3%** (not ~80%).
- Negative-lobe occupancy (`Z < -0.01`): **68.0%**.
- Per-layer fraction of channels required to keep **95% of output energy** (exact oracle, $M_{\text{tile}} \approx 512$):
  - Layer 0: **88.1%** · Layer 3: **57.2%** · Layer 6: **77.8%** · Layer 9: **80.6%** · Layer 12: **77.3%**
  - Layer 15: **76.9%** · Layer 18: **76.6%** · Layer 21: **73.9%** · Layer 24: **67.0%** · Layer 27: **71.3%**
  - **Mean $\approx$ 75%** (leaving at most ~25% stateless skip for 95% single-layer energy — nowhere near 60–70%).

### Root Cause #2: Coarse Tiling Cannot Fix Dense Negative-Lobe Energy
Even with an **exact oracle mask** (perfect knowledge of every token and every neuron), Stage 1 hit the Hard Kill gate across every partition tested:

| Partition | 50% Skip | 60% Skip | 65% Skip | 70% Skip |
|---|---:|---:|---:|---:|
| Global ($G=1$) | 46.72% | 54.08% | 58.34% | 61.54% |
| 3D Grid $M \approx 256$ | 44.01% | 51.24% | 55.46% | 58.67% |
| 3D Grid $M \approx 512$ | 44.90% | 52.15% | 56.34% | 59.55% |
| 3D Grid $M \approx 1024$ | 45.42% | 52.66% | 56.86% | 60.10% |
| 3D Grid $M \approx 2048$ | 45.91% | 53.13% | 57.34% | 60.57% |
| k-Means $G=16$ | 42.72% | 49.82% | 53.92% | 57.03% |

*(Phase 0 GO gate was `< 5%`; Hard Kill was `> 20%` at 50% skip.)*

### Root Cause #3: Training-Free Compensation Only Partially Helped
At 60% skip with 4% hybrid anchor probing:
- Raw zeroing: **54.76%** relative $L_2$ error
- Online clamped norm rescaling (`[1.0, 1.15]`): **53.12%**
- Offline mean-bias compensation ($\Delta b_{2,g}$): **46.54%**
- Both combined: **46.40%**
- 30-layer × 5-bin MCKP-DP: reduced total distortion by only **2.7%** over uniform (`74.946` vs `77.014`).

**Result:** Dropping 45–60% of every layer's output energy across 30 layers × 16 steps destroyed the video (**8.57–9.34 dB PSNR, 0.19–0.23 SSIM**).

### Root Cause #4: Why Our Earlier Synthetic Phase 0 Passed (Warning Lesson)
Our synthetic generator (`SyntheticVideoDiTGenerator`) explicitly injected negative bias `b1 = -2.85` to simulate ~80% element-level sparsity (`82.6%` near zero). Real pretrained Wan 2.1-1.3B does **not** have that activation distribution. Always falsify on **real checkpoint activations** first.

---

## 3. Why `delta_tile_ffn` (Zero-$A_{\text{cache}}$ Delta Caching) Also Failed

`delta_tile_ffn` attempted to cancel out the 68% static negative lobe by caching $(X_{\text{ref}}, M_{\text{ref}})$ instead of Chipmunk's huge $A_{\text{cache}}$ (`3.44×–6.87×` smaller VRAM) and running a fused single-load dual-dot Triton kernel computing $\Delta Z = \sigma(X_t W_{\text{up}}) - \sigma(X_{\text{ref}} W_{\text{up}})$.

It **did** cut single-layer error by **3.8×** compared to stateless zeroing (from **59.55%** → **15.66%** at 70% skip, 30 steps lag=1) and raised latent cosine similarity from **0.271 → 0.802–0.942**. Yet it **still failed video quality** for four compounding reasons:

### Root Cause #1: Consecutive-Step Activation Drift Is Too Large in Real Wan 2.1
Direct measurements on Layer 15 showed that hidden states move dramatically between adjacent diffusion steps — especially early and mid-trajectory:

| Schedule & Step | Input Drift $\|\Delta X\| / \|X\|$ | Output Drift $\|\Delta Y\| / \|Y\|$ |
|---|---:|---:|
| 16 steps, lag 1 (`4 → 5`) | **52.39%** | **54.98%** |
| 30 steps, lag 1 (`15 → 16`) | **23.84%** | **25.87%** |
| 30 steps, lag 2 (`15 → 17`) | **40.72%** | **44.31%** |
| 30 steps, lag 3 (`15 → 18`) | **55.23%** | **59.66%** |
| 50 steps, lag 1 (`9 → 10`) | **45.5%** | — |
| 50 steps, lag 1 (`24 → 25`) | **22.9%** | — |
| 50 steps, lag 1 (`39 → 40`) | **15.9%** | — |

Even at Wan 2.1's native **50-step** schedule with lag = 1 (`R = 2`), step 10 still jumps **45.5%** and step 25 jumps **22.9%**.

### Root Cause #2: Per-Layer Delta Error Is Still Too High to Survive 30 Layers × 20 Steps
Even with an **exact oracle delta mask** at 30 steps, lag = 1 (Layer 15):
- 50% skip: **11.10%** error (`46.6%` of $\Delta Y$ lost)
- 70% skip: **15.66%** error (`64.5%` of $\Delta Y$ lost)
- 80% skip: **18.20%** error (`74.3%` of $\Delta Y$ lost)
- 90% skip: **21.10%** error (`85.0%` of $\Delta Y$ lost)

Compounding 11–18% error through 30 residual blocks × 15–20 delta steps creates severe semantic and pixel drift.

### Root Cause #3: The `1.5×` Delta-Recompute FLOP Penalty Kills Low-Skip Speedups
Because `delta_tile_ffn` recomputes `Z_ref` from `X_ref` on every delta step (to avoid storing $A_{\text{cache}}$), total FLOPs are $6(1-s)NDF = 1.5(1-s) \times \text{Dense}$:
- A delta step cannot beat dense compute until **`skip > 33.3%`**.
- In the 50-step break-even sweep (`5+5` dense bookends, `R=2`):
  - **20% skip:** **15.45 dB PSNR / 0.5997 SSIM** — looks visually close to dense, *but* runs **0.82× slower**!
  - **40% skip:** **13.09 dB PSNR / 0.4186 SSIM** — still **0.91× slower**!
  - **60% skip:** **10.68 dB PSNR / 0.3022 SSIM** — barely **1.04×** faster overall!
  - **70% skip:** **11.98 dB PSNR / 0.3252 SSIM** — **1.12×** faster overall (`1.48×` delta step)!

There is **no operating point** where `delta_tile_ffn` is simultaneously fast (`>1.2×`) and pixel-faithful (`>=25 dB PSNR`).

### Root Cause #4: INT8 Residual Caching & 8 GB VRAM Pressure
- **BF16 `(X_ref, M_ref)` at `832×480`, 21f (`3.45 GB` cache):** pushed peak VRAM to **7.72 GB / 8.0 GB**, triggering Windows WDDM shared-RAM paging that slowed refresh steps drastically (`FFN: 97.33 s` vs `17.48 s` dense).
- **INT8 `(X_ref, M_ref)` at `832×480`, 21f (`1.73 GB` cache):** solved VRAM cleanly (`6.12 GB` peak, zero paging), *but* added ~0.84% quantization noise per token to `M_ref` and `X_ref` across every residual layer and step, degrading visual fidelity to **6.84–8.32 dB PSNR**.

---

## 4. Secondary Implementation Pitfalls Caught Along the Way

1. **Unmasked UMT5-XXL embeddings:** `wan21_prompt_embeddings_100.pt` stores unmasked `last_hidden_state` values (constant padding row norms ~4.54). Passing them unmasked caused even the **dense** baseline to output flat gray-blue frames. Zeroing inactive positions (`embeds * attention_mask.unsqueeze(-1)`) fixed this to match `WanPipeline._get_t5_prompt_embeds`.
2. **BF16 vs. FP32 Wan VAE decoding:** Decoding with `AutoencoderKLWan` in FP32 (matching official `WanPipeline`) avoided minor BF16 precision drift.
3. **Pyrefly lint:** Removed redundant `num_warps=4` runtime launch kwarg from `_row_l2_sq_kernel` in `sparse_tile_ffn/kernels/triton_indexed_gemm.py`.

---

## 5. What *Did* Work (Reusable Assets)

The systems and kernel engineering is fully verified and ready for reuse:
- **Zero-copy indexed-channel Triton kernels** (`sparse_tile_ffn/kernels/triton_indexed_gemm.py`): **2.30× real in-model FFN speedup** (3.12× standalone) at 65–70% skip, `0.0040` parity error at 0% skip on real Wan 2.1 Layer 15, CUDA Graph compatible.
- **Fused single-load dual-dot delta kernel** (`delta_tile_ffn/kernels.py`): **2.32× (70%) → 3.44× (80%) → 4.34× (85%)** standalone speedup over dense cuBLAS, `0.0017` parity error, exact zero-delta identity (`6.98e-9`).
- **Hybrid anchor probing:** **93.7%–96.6%** oracle energy recall on real Wan 2.1-1.3B (beating rank-128 SVD's **85.8%** at lower FLOPs).
- **Exact unit test suites:** `tests/test_all.py` (**6/6 passed**) and `delta_tile_ffn/tests.py` (**3/3 passed**).

---

## 6. Key Evidence Files

- Stateless Wan 2.1 results & visuals: [wan21_summary_p0.json](file:///c:/Users/nares/C2S2/results/wan21_bench/wan21_summary_p0.json), [comparison_p0.png](file:///c:/Users/nares/C2S2/results/wan21_bench/comparison_p0.png)
- Delta 30-step BF16 results & visuals: [delta_summary_p0.json](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/delta_summary_p0.json), [comparison_delta_p0.png](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/comparison_delta_p0.png)
- Delta 50-step break-even results & visuals: [breakeven_50step_p0.json](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/breakeven_50step_p0.json), [breakeven_50step_p0.png](file:///c:/Users/nares/C2S2/delta_tile_ffn/results/breakeven_50step_p0.png)

---

## 7. Only Viable Path Forward (If Revisiting This Line of Work)

Do **not** spend more time tuning training-free channel-dropping masks on unmodified GELU Video DiTs. Instead:
1. **Run short sparsity-recovery fine-tuning / LoRA** (ReLUfication or shifted-GELU) to actually push Wan 2.1's 68% negative lobe to zero — then reuse the already-verified **2.3×–3.1×** zero-copy Triton kernels statelessly with **0 GB cache**.
2. **Or test the existing kernels on a genuinely sparse architecture** (e.g., ReLU-FFN / Mixture-of-Experts Video DiT).
3. **Or evaluate orthogonal training-free methods** that do not drop individual GELU channels (e.g., sparse attention, FP8/FP4 quantization, step/feature caching).
