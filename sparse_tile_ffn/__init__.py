"""Training-Free Stateless Spatiotemporal Tile-Grouped FFN Skipping for Video DiTs.

Implements the architecture, audited mathematical models, zero-copy indexed-channel
Triton GEMM kernels, and Phase 0 falsification framework described in
`Video DiT FFN Skipping Feasibility.md`.
"""

from .analytical import (
    GPU_SPECS,
    MODEL_SPECS,
    GPUSpec,
    VideoDiTSpec,
    chipmunk_cache_gb,
    compute_dit_flops,
    grouped_mm_traffic_gb,
    modeled_speedup,
    probe_overhead_ratio,
    roofline_min_tile_size,
    svd_proxy_overhead_ratio,
)
from .mask_predictor import (
    MaskConfig,
    MaskPrediction,
    TileMaskPredictor,
    compute_anchor_salience,
    compute_oracle_salience,
    compute_svd_proxy_salience,
    select_hybrid_anchors,
)
from .mckp import (
    CalibrationStats,
    FFNCalibrator,
    MCKPSchedule,
    permute_ffn_hot_core_,
    solve_mckp_dp,
)
from .module import (
    HunyuanSingleStreamSparseMLP,
    SparseTileFFN,
    SparseTileFFNConfig,
    enable_sparse_tile_ffn,
)
from .tile_router import (
    TilePartition,
    build_3d_grid_partition,
    build_global_partition,
    build_kmeans_partition,
    factorize_3d_grid_tiles,
)

__all__ = [
    "GPU_SPECS",
    "MODEL_SPECS",
    "GPUSpec",
    "VideoDiTSpec",
    "chipmunk_cache_gb",
    "compute_dit_flops",
    "grouped_mm_traffic_gb",
    "modeled_speedup",
    "probe_overhead_ratio",
    "roofline_min_tile_size",
    "svd_proxy_overhead_ratio",
    "MaskConfig",
    "MaskPrediction",
    "TileMaskPredictor",
    "compute_anchor_salience",
    "compute_oracle_salience",
    "compute_svd_proxy_salience",
    "select_hybrid_anchors",
    "CalibrationStats",
    "FFNCalibrator",
    "MCKPSchedule",
    "permute_ffn_hot_core_",
    "solve_mckp_dp",
    "HunyuanSingleStreamSparseMLP",
    "SparseTileFFN",
    "SparseTileFFNConfig",
    "enable_sparse_tile_ffn",
    "TilePartition",
    "build_3d_grid_partition",
    "build_global_partition",
    "build_kmeans_partition",
    "factorize_3d_grid_tiles",
]
