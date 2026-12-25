"""Zero-A_cache Compressed Delta Tile-Grouped FFN (`delta_tile_ffn`).

Eliminates Chipmunk's massive `[B, N, F]` activation cache (`A_cache`, 41.5-440.7 GB)
by storing only `(X_ref, M_ref)` in BF16 or INT8 (3.4x-6.9x smaller on Wan 2.1-1.3B,
5.0x smaller on HunyuanVideo-13B) and fusing `Z_cur - Z_ref` inside a single
zero-copy Triton kernel (`indexed_delta_up_act`) that gathers each active `W_up`
row only once from HBM.
"""

from .kernels import (
    TRITON_AVAILABLE,
    indexed_delta_up_act,
    delta_tile_ffn_triton,
)
from .module import (
    DeltaCache,
    DeltaTileFFN,
    DeltaTileFFNConfig,
    DeltaTileFFNController,
    chipmunk_vs_ours_cache_bytes,
    enable_delta_tile_ffn,
)

__all__ = [
    "TRITON_AVAILABLE",
    "indexed_delta_up_act",
    "delta_tile_ffn_triton",
    "DeltaCache",
    "DeltaTileFFN",
    "DeltaTileFFNConfig",
    "DeltaTileFFNController",
    "chipmunk_vs_ours_cache_bytes",
    "enable_delta_tile_ffn",
]
