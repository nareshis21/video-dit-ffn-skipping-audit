"""Custom zero-copy Triton indexed-channel grouped GEMM kernels and PyTorch baselines."""

from .reference import (
    dense_ffn_cublas,
    naive_3d_grouped_ffn,
    pytorch_indexed_ffn_ref,
)
from .triton_indexed_gemm import (
    TRITON_AVAILABLE,
    indexed_down_epilogue,
    indexed_up_act,
    indexed_up_gate_act,
    sparse_tile_ffn_triton,
)

__all__ = [
    "TRITON_AVAILABLE",
    "indexed_up_act",
    "indexed_up_gate_act",
    "indexed_down_epilogue",
    "sparse_tile_ffn_triton",
    "dense_ffn_cublas",
    "naive_3d_grouped_ffn",
    "pytorch_indexed_ffn_ref",
]
