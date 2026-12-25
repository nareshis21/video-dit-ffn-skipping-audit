# Stateless Spatiotemporal Tile-Grouped FFN Skipping for Video DiTs

Reference implementation, zero-copy indexed-channel Triton GPU kernels, and Phase 0 Go/No-Go falsification harness for **`Video DiT FFN Skipping Feasibility.md`**.

## Architecture Overview

```
sparse_tile_ffn/
├── analytical.py                 # Audited FLOP accounting (Corrections #1-#4), Roofline M_min, Chipmunk VRAM wall
├── tile_router.py                # Stage 1: Zero-cost 3D spatiotemporal grid & online GPU semantic k-means routing
├── mask_predictor.py             # Stage 2: Hybrid anchor probing (75% strided + 25% top-L2), Output-Norm salience,
│                                 #          CFG shared masks, mean-bias & norm-rescale compensation, dual-expert flush
├── mckp.py                       # Offline FFNCalibrator, exact 1D MCKP-DP scheduler, load-time hot-core permutation
├── module.py                     # Drop-in SparseTileFFN, HunyuanVideo single-stream decoupler, enable_sparse_tile_ffn()
└── kernels/
    ├── triton_indexed_gemm.py    # Stages 3-4: Zero-copy indexed W_up + GELU/SwiGLU & W_down + AdaLN + scatter-unpermute
    └── reference.py              # Dense cuBLAS, exact PyTorch reference, and naive 3D weight-copy baseline

scripts/
├── analytical_report.py          # Reproduces all audited tables & hardware bounds
├── bench_kernels.py              # Phase 0 Stage 5: Dense cuBLAS vs 3D-Copy vs Zero-Copy Triton microbenchmark
└── phase0_falsification.py       # Full 5-stage Phase 0 Go/No-Go falsification harness (synthetic + Wan 2.1 Diffusers)

tests/
└── test_all.py                   # Unit, mathematical parity, CUDA Graph, and multi-backbone integration tests
```

## Quick Start

```powershell
# 1. Run full unit, Triton numerical parity, CUDA Graph, and integration test suite
python tests/test_all.py

# 2. Print all audited FLOP, Roofline, HBM copy cliff, and Chipmunk cache tables
python scripts/analytical_report.py

# 3. Run GPU microbenchmark (Dense cuBLAS vs 3D Copy vs Zero-Copy Triton FFN)
python scripts/bench_kernels.py
# On H100/A100 80GB (includes Wan 2.1-14B & HunyuanVideo-13B full 720p shapes):
python scripts/bench_kernels.py --preset h100

# 4. Run 5-stage Phase 0 Go/No-Go falsification harness
python scripts/phase0_falsification.py --mode synthetic
# With Wan 2.1-1.3B Diffusers weights:
python scripts/phase0_falsification.py --mode wan21 --model-id Wan-AI/Wan2.1-T2V-1.3B-Diffusers
```

## Drop-in Diffusers Usage

```python
from sparse_tile_ffn import enable_sparse_tile_ffn

controller = enable_sparse_tile_ffn(pipe, skip_ratio=0.65, tile_size=512)
controller.set_grid_thw((21, 30, 52))  # Wan 2.1-1.3B 480p (81 frames)
```
