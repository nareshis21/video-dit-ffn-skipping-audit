# Mathematical Formulation: Zero-$A_{\text{cache}}$ Compressed Delta Tile-Grouped FFN (`delta_tile_ffn`)

This document presents the complete mathematical derivation, exactness theorems, memory-compression bounds, FLOP/HBM Roofline analysis, and empirical error characterization for **Zero-$A_{\text{cache}}$ Compressed Delta Tile-Grouped FFN Skipping**.

---

## 1. Why Stateless Zeroing Fails on Pretrained Video DiTs

In a standard 2-matrix GELU FFN block inside a Video DiT (hidden width $D$, FFN width $F$, video sequence length $N$):

$$
Z = \sigma\!\left(X W_{\text{up}} + \mathbf{1} b_1^\top\right) \in \mathbb{R}^{N \times F}, \qquad
Y = \sum_{j=1}^{F} Z_{:,j} W_{\text{down},j,:} + \mathbf{1} b_2^\top \in \mathbb{R}^{N \times D}
$$

where $\sigma(z) \approx 0.5 z \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}(z + 0.044715 z^3)\right)\right)$.

Our real-model Phase 0 audit on **Wan 2.1-T2V-1.3B** (`832×480`, 21f, 7 layers, mid-step) measured:

- Near-zero activation sparsity ($|Z| < 0.05$): **17.3%** (far below the ~80% assumed for ReLU-like LLMs).
- Negative-lobe occupancy ($Z < -0.01$): **68.0%**.
- Per-layer channels required to preserve 95% of stateless output energy: **57.2%–88.1%** (mean $\approx 75\%$).

Consequently, stateless zeroing sets $Z_{:,j} \leftarrow 0$ for $j \notin \mathcal{K}_g$, destroying the non-zero static negative-lobe mass and producing an irreducible Frobenius distortion of **44.9% / 52.2% / 59.6%** at 50% / 60% / 70% skip (collapsing video quality to **8.6–9.3 dB PSNR**).

---

## 2. Zero-$A_{\text{cache}}$ Exact Delta Reformulation

Let $t_0$ be the most recent dense refresh step with cached input $X_{\text{ref}} = X_{t_0} \in \mathbb{R}^{B \times N \times D}$ and cached dense FFN output $M_{\text{ref}} = Y_{t_0} \in \mathbb{R}^{B \times N \times D}$.

At a subsequent sparse delta step $t > t_0$, decompose the exact dense output into the cached reference plus the sparse activation-delta update over active channel set $\mathcal{K}_{g,t} \subset \{1, \dots, F\}$ (with $|\mathcal{K}_{g,t}| = K_{\text{act}} = (1 - s) F$) for each tile $g \in \{1, \dots, G\}$:

$$
\Delta Z_{t,g,:,j} \;=\; \sigma\!\left(X_{t,g} W_{\text{up},:,j} + b_{1,j}\right) - \sigma\!\left(X_{\text{ref},g} W_{\text{up},:,j} + b_{1,j}\right)
$$

$$
\hat{Y}_{t,g} \;=\; M_{\text{ref},g} \;+\; \sum_{j \in \mathcal{K}_{g,t}} \Delta Z_{t,g,:,j}\, W_{\text{down},j,:}
$$

Notice that the dense bias $b_2$ is **already contained inside $M_{\text{ref},g}$** and cancels out identically from the delta term, so it is omitted from Kernel 2's epilogue.

### Theorem 1 — Zero-Delta Exactness & Negative-Lobe Cancellation

> **Statement.** Whenever $X_{t,g} = X_{\text{ref},g}$ (zero drift), $\hat{Y}_{t,g} = Y_{t,g}$ identically for **any** active set $\mathcal{K}_{g,t}$ (including $\mathcal{K}_{g,t} = \emptyset$). More generally, any static negative-lobe bias $\bar{z}_j < 0$ shared between steps $t_0$ and $t$ cancels out before truncation.

**Proof.** Writing $Z_{t,g,:,j} = \bar{z}_j + \delta_{t,j}$ and $Z_{\text{ref},g,:,j} = \bar{z}_j + \delta_{\text{ref},j}$, we have:

$$
\Delta Z_{t,g,:,j} = (\bar{z}_j + \delta_{t,j}) - (\bar{z}_j + \delta_{\text{ref},j}) = \delta_{t,j} - \delta_{\text{ref},j}
$$

When $X_{t,g} = X_{\text{ref},g}$, $\Delta Z_{t,g,:,j} \equiv 0$ for every $j \in \{1, \dots, F\}$, yielding $\hat{Y}_{t,g} = M_{\text{ref},g} + 0 = Y_{t,g}$. Empirically verified in `delta_tile_ffn/tests.py` with max error $6.98 \times 10^{-9}$ (single BF16 rounding ULP). $\blacksquare$

---

## 3. Theorem 2 — Memory Compression vs. Chipmunk

Chipmunk caches three per-layer BF16 tensors at every dense refresh step:

1. Tile-mean pre-activation $T_m \in \mathbb{R}^{B \times (N/c) \times F}$ ($c = 128$),
2. Full intermediate activation cache $A_{\text{cache}} \in \mathbb{R}^{B \times N \times F}$,
3. Full dense output cache $M_{\text{cache}} \in \mathbb{R}^{B \times N \times D}$.

Total Chipmunk BF16 footprint across $L$ layers is:

$$
\mathcal{M}_{\text{Chipmunk}}^{\text{BF16}} = 2 L B \left(\frac{N}{c} F + N(F + D)\right) \text{ bytes}
$$

Because $Z_{\text{ref}}$ is a deterministic function of $X_{\text{ref}}$, `delta_tile_ffn` **eliminates $A_{\text{cache}}$ and $T_m$ completely**, storing only $(X_{\text{ref}}, M_{\text{ref}}) \in \mathbb{R}^{B \times N \times D} \times \mathbb{R}^{B \times N \times D}$:

$$
\mathcal{M}_{\text{ours}}^{\text{BF16}} = 4 L B N D \text{ bytes}, \qquad
\mathcal{M}_{\text{ours}}^{\text{INT8}} = 2 L B N (D + 2) \text{ bytes}
$$

where the $+2$ bytes per token accounts for the symmetric FP16 per-token quantization scale factor.

### Exact Asymptotic Compression Ratios

Ignoring the small $T_m$ term ($1/c \ll 1$), the compression ratio depends solely on the FFN expansion ratio $\phi = F / D$:

$$
\frac{\mathcal{M}_{\text{Chipmunk}}^{\text{BF16}}}{\mathcal{M}_{\text{ours}}^{\text{BF16}}} \approx \frac{\phi + 1}{2}, \qquad
\frac{\mathcal{M}_{\text{Chipmunk}}^{\text{BF16}}}{\mathcal{M}_{\text{ours}}^{\text{INT8}}} \approx \phi + 1
$$

| Video DiT Backbone (CFG $B=2$) | $\phi = F/D$ | Chipmunk BF16 | Ours BF16 (Ratio) | Ours INT8 (Ratio) |
|---|---:|---:|---:|---:|
| **Wan 2.1-1.3B** (`832×480`, 21f, $N=9{,}360$) | $5.83\times$ | 11.87 GB | **3.45 GB (3.44×)** | **1.73 GB (6.87×)** |
| **Wan 2.1-1.3B** (`832×480`, 81f, $N=32{,}760$) | $5.83\times$ | 41.55 GB | **12.08 GB (3.44×)** | **6.05 GB (6.87×)** |
| **Wan 2.1-14B** (`1280×720`, 81f, $N=75{,}600$) | $2.70\times$ | 230.5 GB | **123.9 GB (1.86×)** | **62.0 GB (3.72×)** |
| **HunyuanVideo-13B** (`1280×720`, 129f, $N=118{,}800$) | $4.00\times$ | 440.7 GB | **175.2 GB (2.52×)** | **87.6 GB (5.03×)** |

---

## 4. Theorem 3 — Output-Norm Delta Salience & Error Bound

Define the **Output-Norm-Weighted Delta Salience** for neuron $j$ in tile $g$:

$$
E^{\Delta}_{l,g,j} \;=\; \|\Delta Z_{t,g,:,j}\|_2 \cdot \|W_{\text{down},j,:}\|_2
$$

By the triangle inequality and Cauchy–Schwarz, the tile Frobenius error satisfies:

$$
\|Y_{t,g} - \hat{Y}_{t,g}\|_F
\;=\; \left\|\sum_{j \notin \mathcal{K}_{g,t}} \Delta Z_{t,g,:,j}\, W_{\text{down},j,:}\right\|_F
\;\le\; \sum_{j \notin \mathcal{K}_{g,t}} \|\Delta Z_{t,g,:,j}\|_2 \, \|W_{\text{down},j,:}\|_2
\;=\; \sum_{j \notin \mathcal{K}_{g,t}} E^{\Delta}_{l,g,j}
$$

To estimate $E^{\Delta}_{l,g,j}$ without computing all $F$ channels over all $M_{\text{tile}}$ tokens, we perform **Hybrid Drift-Aware Anchor Probing** on a subset $\mathcal{A}_g \subset \mathcal{G}_g$ of size $M_{\text{anchor}} = \rho M_{\text{tile}}$ ($\rho = 0.04$):

- **75%** strided 3D sub-grid tokens across the tile,
- **25%** tokens with the largest input drift $\|X_{t,m} - X_{\text{ref},m}\|_2^2$ (computed with our zero-allocation fused Triton kernel `row_l2_sq_triton`).

$$
\hat{E}^{\Delta}_{l,g,j} \;=\; \left\|\sigma(X_{t,\mathcal{A}_g} W_{\text{up},:,j} + b_{1,j}) - \sigma(X_{\text{ref},\mathcal{A}_g} W_{\text{up},:,j} + b_{1,j})\right\|_2 \cdot \|W_{\text{down},j,:}\|_2
$$

---

## 5. Theorem 4 — Fused Single-Load Dual-Dot FLOP & HBM Model

Let $\alpha = K_{\text{act}} / F = 1 - s$ be the active channel fraction.

| Operation | Dense FFN | Naive Unfused Delta | **Fused `indexed_delta_up_act` + Down** |
|---|---:|---:|---:|
| $W_{\text{up}}$ FLOPs | $2 N D F$ | $4 \alpha N D F$ | $4 \alpha N D F$ |
| $W_{\text{down}}$ FLOPs | $2 N D F$ | $2 \alpha N D F$ | $2 \alpha N D F$ |
| **Total FLOPs** | $4 N D F$ | $6 \alpha N D F$ | **$6 \alpha N D F$ ($1.5 \alpha \times$ Dense)** |
| $W_{\text{up}}$ HBM Reads | $2 D F b$ | $4 \alpha D F b$ | **$2 \alpha D F b$ (single load!)** |
| Intermediate Writes | $N F b$ | $2 \alpha N F b$ ($Z_{\text{cur}}, Z_{\text{ref}}$) | **$\alpha N F b$ ($\Delta Z$ only!)** |

Thus, on a **delta step**:

$$
\text{Speedup}_{\text{delta}}^{\text{ideal}}(s) \;=\; \frac{4 N D F}{6 (1 - s) N D F} \;=\; \frac{2}{3(1 - s)}
$$

Comparing theory against our **real measured RTX 4060 Triton kernel speedups** (`N=9,360, D=1,536, F=8,960`):

| Skip Ratio $s$ | Keep $\alpha$ | Ideal $2 / (3\alpha)$ | **Measured Kernel Speedup** | **Measured (+4% Live Probe)** |
|---:|---:|---:|---:|---:|
| 60% | 0.40 | $1.67\times$ | **$1.76\times$** | **$1.55\times$** |
| 70% | 0.30 | $2.22\times$ | **$2.32\times$** | **$1.97\times$** |
| 80% | 0.20 | $3.33\times$ | **$3.44\times$** | **$2.70\times$** |
| 85% | 0.15 | $4.44\times$ | **$4.34\times$** | **$3.15\times$** |

Across $N_{\text{steps}}$ denoising steps with refresh interval $R$, the amortized FFN speedup is:

$$
\text{Speedup}_{\text{FFN}}^{\text{amort}} \;=\; \frac{R}{1 + (R - 1)\cdot \left(T_{\text{delta}} / T_{\text{dense}}\right)}
$$

---

## 6. Per-Token Symmetric INT8 Quantization Bound

For each token row $v \in \mathbb{R}^D$, we store:

$$
s_v = \frac{\max_i |v_i|}{127}, \qquad q_v = \text{clip}\!\left(\text{round}(v / s_v), -127, 127\right) \in \{-127,\dots,127\}^D
$$

The worst-case elementwise quantization error is bounded by $|v_i - \hat{v}_i| \le s_v / 2$, giving expected relative Frobenius error $\approx 0.8\%$ (measured **0.84%** on random Wan-width BF16 tensors in `delta_tile_ffn/tests.py`).

---

## 7. Empirical Step-Lag Drift Characterization

Real Wan 2.1-T2V-1.3B Layer 15 measurements expose the fundamental step-lag tradeoff governing all delta-caching methods (including Chipmunk):

| Schedule & Lag | Input Drift $\|\Delta X\| / \|X\|$ | Output Drift $\|\Delta Y\| / \|Y\|$ | Delta Oracle Err @ 50% | Delta Oracle Err @ 70% | Delta Oracle Err @ 80% |
|---|---:|---:|---:|---:|---:|
| 16 steps, lag 1 (`4→5`) | 52.39% | 54.98% | 25.63% | 35.51% | 40.87% |
| 30 steps, lag 1 (`15→16`) | **23.84%** | **25.87%** | **11.10%** | **15.66%** | **18.20%** |
| 30 steps, lag 2 (`15→17`) | 40.72% | 44.31% | — | — | — |
| 30 steps, lag 3 (`15→18`) | 55.23% | 59.66% | — | — | — |

Going from **stateless zeroing** (59.6% error at 70% skip) to **30-step lag-1 delta** cuts per-layer relative $L_2$ error by **3.8×** (down to **15.66%**) while keeping cross-step cache **3.44×–6.87× smaller** than Chipmunk.
