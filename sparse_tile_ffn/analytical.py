"""Audited FLOP accounting, Roofline bounds, HBM traffic, and Chipmunk cache models.

Incorporates all four mathematical audit corrections from
`Video DiT FFN Skipping Feasibility.md`:
  1. Cross-attention projections: 4 * (N + L_t) * D^2 (Q, K, V, O).
  2. SVD proxy overhead: (r / 2) * (1 / D + 1 / F).
  3. Precision-invariance of Roofline M_min across BF16 / FP8 / FP4 (R_GPU * b = const).
  4. torch._grouped_mm 3D weight materialization HBM R+W traffic: 4 * G * D * K_act * b.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple


@dataclass(frozen=True)
class VideoDiTSpec:
    name: str
    arch: Literal["cross_attn", "mmdit", "hunyuan"]
    num_layers: int
    d_model: int
    d_ffn: int
    grid_thw: Tuple[int, int, int]
    text_tokens: int
    default_sa_sparsity: float
    is_gated: bool = False
    # HunyuanVideo split: 20 double-stream + 40 single-stream blocks
    num_double_layers: int = 0
    num_single_layers: int = 0

    @property
    def num_video_tokens(self) -> int:
        t, h, w = self.grid_thw
        return t * h * w

    @property
    def expansion_ratio(self) -> float:
        return self.d_ffn / self.d_model


@dataclass(frozen=True)
class GPUSpec:
    name: str
    bf16_tflops: float
    fp8_tflops: float
    fp4_tflops: float
    hbm_bw_tb_s: float
    operational_bw_ratio: float = 0.80
    l2_mb: float = 50.0
    sram_per_sm_kb: float = 228.0

    def peak_tflops(self, dtype: Literal["bf16", "fp8", "fp4"]) -> float:
        if dtype == "bf16":
            return self.bf16_tflops
        if dtype == "fp8":
            return self.fp8_tflops
        if dtype == "fp4":
            return self.fp4_tflops
        raise ValueError(f"Unsupported dtype: {dtype}")

    def byte_width(self, dtype: Literal["bf16", "fp8", "fp4"]) -> float:
        return {"bf16": 2.0, "fp8": 1.0, "fp4": 0.5}[dtype]

    def ridge_point(self, dtype: Literal["bf16", "fp8", "fp4"]) -> float:
        """FLOPs/Byte ridge point R_GPU = Peak TFLOPS / HBM Bandwidth (TB/s)."""
        return self.peak_tflops(dtype) / self.hbm_bw_tb_s


MODEL_SPECS: Dict[str, VideoDiTSpec] = {
    "cogvideox_5b_480p": VideoDiTSpec(
        name="CogVideoX-5B (480p, 49f)",
        arch="mmdit",
        num_layers=42,
        d_model=3072,
        d_ffn=12288,
        grid_thw=(13, 30, 45),  # 17,550 video tokens
        text_tokens=226,
        default_sa_sparsity=0.90,
    ),
    "cogvideox_1.5_768p": VideoDiTSpec(
        name="CogVideoX-1.5 (768p, 81f)",
        arch="mmdit",
        num_layers=42,
        d_model=3072,
        d_ffn=12288,
        grid_thw=(11, 48, 85),  # 44,880 video tokens
        text_tokens=226,
        default_sa_sparsity=0.90,
    ),
    "wan2.1_1.3b_480p": VideoDiTSpec(
        name="Wan 2.1-1.3B (480p, 81f)",
        arch="cross_attn",
        num_layers=30,
        d_model=1536,
        d_ffn=8960,
        grid_thw=(21, 30, 52),  # 32,760 video tokens
        text_tokens=512,
        default_sa_sparsity=0.90,
    ),
    "wan2.1_1.3b_720p": VideoDiTSpec(
        name="Wan 2.1-1.3B (720p, 81f)",
        arch="cross_attn",
        num_layers=30,
        d_model=1536,
        d_ffn=8960,
        grid_thw=(21, 45, 80),  # 75,600 video tokens
        text_tokens=512,
        default_sa_sparsity=0.95,
    ),
    "hunyuan_13b_720p": VideoDiTSpec(
        name="HunyuanVideo-13B (720p, 129f)",
        arch="hunyuan",
        num_layers=60,
        d_model=3072,
        d_ffn=12288,
        grid_thw=(33, 45, 80),  # 118,800 video tokens
        text_tokens=256,
        default_sa_sparsity=0.95,
        num_double_layers=20,
        num_single_layers=40,
    ),
    "wan2.1_14b_720p": VideoDiTSpec(
        name="Wan 2.1-14B / 2.2-A14B (720p, 81f)",
        arch="cross_attn",
        num_layers=40,
        d_model=5120,
        d_ffn=13824,
        grid_thw=(21, 45, 80),  # 75,600 video tokens
        text_tokens=512,
        default_sa_sparsity=0.95,
    ),
}

GPU_SPECS: Dict[str, GPUSpec] = {
    "a100_80gb": GPUSpec(
        name="NVIDIA A100-SXM4 80GB",
        bf16_tflops=312.0,
        fp8_tflops=312.0,
        fp4_tflops=312.0,
        hbm_bw_tb_s=2.039,
        l2_mb=40.0,
        sram_per_sm_kb=164.0,
    ),
    "h100_sxm5": GPUSpec(
        name="NVIDIA H100 SXM5 80GB",
        bf16_tflops=989.4,
        fp8_tflops=1978.9,
        fp4_tflops=1978.9,
        hbm_bw_tb_s=3.35,
        l2_mb=50.0,
        sram_per_sm_kb=228.0,
    ),
    "b200_sxm": GPUSpec(
        name="NVIDIA B200 SXM 192GB",
        bf16_tflops=2250.0,
        fp8_tflops=4500.0,
        fp4_tflops=9000.0,
        hbm_bw_tb_s=8.0,
        l2_mb=126.0,
        sram_per_sm_kb=228.0,
    ),
    "rtx4060_laptop": GPUSpec(
        name="NVIDIA RTX 4060 Laptop 8GB",
        bf16_tflops=60.5,
        fp8_tflops=121.0,
        fp4_tflops=121.0,
        hbm_bw_tb_s=0.256,
        l2_mb=32.0,
        sram_per_sm_kb=100.0,
    ),
}


def compute_dit_flops(
    spec: VideoDiTSpec, sa_sparsity: float | None = None
) -> Dict[str, float]:
    """Exact single-forward-pass FLOP breakdown (in TFLOPs) and shares.

    Uses Audit Correction #1 for cross-attention linear projections:
      FLOPs_CA = 4 * N * L_t * D + 4 * (N + L_t) * D^2.
    """
    s_sa = spec.default_sa_sparsity if sa_sparsity is None else sa_sparsity
    n = spec.num_video_tokens
    lt = spec.text_tokens
    d = spec.d_model
    f = spec.d_ffn
    l = spec.num_layers
    ffn_mult = 6 if spec.is_gated else 4

    if spec.arch == "cross_attn":
        sa_proj = l * (8 * n * d * d)
        sa_sdpa_dense = l * (4 * n * n * d)
        sa_sdpa_sparse = l * ((1.0 - s_sa) * 4 * n * n * d)
        # Audit Correction #1: Q (2ND^2) + K (2LtD^2) + V (2LtD^2) + O (2ND^2) = 4(N+Lt)D^2
        ca_proj = l * (4 * (n + lt) * d * d)
        ca_sdpa = l * (4 * n * lt * d)
        ffn = l * (ffn_mult * n * d * f)
        non_mlp_proj_and_ca = sa_proj + ca_proj + ca_sdpa
        single_stream_ffn = 0.0
    elif spec.arch in ("mmdit", "hunyuan"):
        s = n + lt
        sa_proj = l * (8 * s * d * d)
        sa_sdpa_dense = l * (4 * s * s * d)
        sa_sdpa_sparse = l * ((1.0 - s_sa) * 4 * s * s * d)
        ca_proj = 0.0
        ca_sdpa = 0.0
        ffn = l * (ffn_mult * s * d * f)
        non_mlp_proj_and_ca = sa_proj
        single_stream_ffn = (
            spec.num_single_layers * (ffn_mult * s * d * f)
            if spec.arch == "hunyuan"
            else 0.0
        )
    else:
        raise ValueError(f"Unknown arch: {spec.arch}")

    total_dense = sa_proj + sa_sdpa_dense + ca_proj + ca_sdpa + ffn
    total_sparse = sa_proj + sa_sdpa_sparse + ca_proj + ca_sdpa + ffn

    return {
        "total_dense_tflops": total_dense / 1e12,
        "total_sparse_tflops": total_sparse / 1e12,
        "sa_sdpa_dense_share": sa_sdpa_dense / total_dense,
        "sa_sdpa_sparse_share": sa_sdpa_sparse / total_sparse,
        "ffn_tflops": ffn / 1e12,
        "ffn_share": ffn / total_sparse,
        "non_mlp_proj_ca_share": non_mlp_proj_and_ca / total_sparse,
        "single_stream_ffn_tflops": single_stream_ffn / 1e12,
        "single_stream_ffn_fraction": (single_stream_ffn / ffn) if ffn > 0 else 0.0,
    }


def probe_overhead_ratio(rho: float, is_gated: bool = False) -> float:
    """Exact anchor probing FLOP ratio relative to dense FFN compute.

    GELU (2-matrix):   (2 * rho * N * D * F) / (4 * N * D * F) = rho / 2.
    SwiGLU (3-matrix): (4 * rho * N * D * F) / (6 * N * D * F) = 2 * rho / 3.
    """
    return (2.0 * rho / 3.0) if is_gated else (0.5 * rho)


def svd_proxy_overhead_ratio(rank: int, d_model: int, d_ffn: int) -> float:
    """Audit Correction #2: Exact rank-r SVD proxy FLOP overhead relative to dense GELU FFN.

    (2 N D r + 2 N r F) / (4 N D F) = (r / 2) * (1 / D + 1 / F).
    """
    return 0.5 * rank * (1.0 / d_model + 1.0 / d_ffn)


def roofline_min_tile_size(
    gpu: GPUSpec,
    d_model: int,
    k_act: int,
    dtype: Literal["bf16", "fp8", "fp4"] = "bf16",
) -> float:
    """Audit Correction #3: Minimum compute-bound tile size M_min.

    M_min = (R_GPU * b * D * K_act) / (2 * D * K_act - R_GPU * b * (D + K_act)).
    Precision-invariant whenever Peak TFLOPS doubles as byte width b halves.
    """
    rb = gpu.ridge_point(dtype) * gpu.byte_width(dtype)
    num = rb * d_model * k_act
    den = 2.0 * d_model * k_act - rb * (d_model + k_act)
    if den <= 0:
        return float("inf")
    return num / den


def grouped_mm_traffic_gb(
    num_tiles: int,
    d_model: int,
    k_act: int,
    byte_width: float = 2.0,
) -> Dict[str, float]:
    """Audit Correction #4: torch._grouped_mm 3D weight materialization buffer & R+W traffic.

    Buffer size (W_up + W_down): 2 * G * D * K_act * b bytes.
    HBM Read + Write traffic:    4 * G * D * K_act * b bytes.
    """
    buf_bytes = 2.0 * num_tiles * d_model * k_act * byte_width
    rw_bytes = 4.0 * num_tiles * d_model * k_act * byte_width
    return {
        "buffer_gb": buf_bytes / 1e9,
        "buffer_gib": buf_bytes / (1024**3),
        "hbm_rw_gb": rw_bytes / 1e9,
        "hbm_rw_gib": rw_bytes / (1024**3),
    }


def chipmunk_cache_gb(
    spec: VideoDiTSpec,
    batch_size: int = 2,
    tile_size: int = 128,
    byte_width: float = 2.0,
) -> float:
    """Chipmunk per-step cross-step delta activation cache footprint in GB (decimal).

    Stores per layer: T_m [B, N/c, F] + A_cache [B, N, F] + M_cache [B, N, D].
    """
    n = spec.num_video_tokens
    d = spec.d_model
    f = spec.d_ffn
    l = spec.num_layers
    tm_elems = batch_size * (n / tile_size) * f
    a_elems = batch_size * n * f
    m_elems = batch_size * n * d
    total_bytes = l * (tm_elems + a_elems + m_elems) * byte_width
    return total_bytes / 1e9


def modeled_speedup(
    ffn_wall_share: float,
    skip_ratio: float,
    eta_dense: float = 0.75,
    eta_sparse: float = 0.60,
    rho_probe: float = 0.02,
    gamma_non_gemm: float = 0.02,
    t_text: float = 0.0,
    t_den_per_step: float = 1.0,
    num_steps: int = 50,
    t_vae: float = 0.0,
) -> Dict[str, float]:
    """Wall-clock denoiser and end-to-end speedup via Amdahl's law."""
    r_mlp = (1.0 - skip_ratio) * (eta_dense / eta_sparse) + rho_probe + gamma_non_gemm
    ideal_denoiser = 1.0 / ((1.0 - ffn_wall_share) + ffn_wall_share * (1.0 - skip_ratio))
    real_denoiser = 1.0 / ((1.0 - ffn_wall_share) + ffn_wall_share * r_mlp)

    base_e2e = t_text + num_steps * t_den_per_step + t_vae
    fast_e2e = t_text + num_steps * (t_den_per_step / real_denoiser) + t_vae
    e2e = base_e2e / fast_e2e if fast_e2e > 0 else 1.0

    return {
        "r_mlp": r_mlp,
        "mlp_speedup": 1.0 / r_mlp,
        "ideal_denoiser_speedup": ideal_denoiser,
        "denoiser_speedup": real_denoiser,
        "e2e_speedup": e2e,
    }
