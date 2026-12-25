"""Stage 1: Spatiotemporal 3D Grid and Semantic k-Means Tile Routing.

Partitions N = T' * H' * W' video latent tokens into G coarse compute-bound tiles
(M_tile >= 512) to defeat sequence-wide union collapse while staying above the
Hopper/Blackwell Roofline ridge point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass
class TilePartition:
    """Token-to-tile permutation and boundary metadata (100% GPU-resident int32)."""

    perm_idx: torch.Tensor  # [N] int32: X_perm[m] = X_orig[perm_idx[m]]
    inv_perm_idx: torch.Tensor  # [N] int32: X_orig[i] = X_perm[inv_perm_idx[i]]
    tile_offsets: torch.Tensor  # [G + 1] int32: prefix sums of tile token counts
    tile_sizes: torch.Tensor  # [G] int32: tokens per tile
    tile_ids: torch.Tensor  # [N] int32: tile id of each original token
    num_tiles: int
    max_tile_size: int
    is_uniform: bool
    grid_tile_shape: Tuple[int, int, int] | None = None

    @property
    def num_tokens(self) -> int:
        return int(self.perm_idx.numel())

    @property
    def min_tile_size(self) -> int:
        return int(self.tile_sizes.min().item()) if self.num_tiles > 0 else 0

    def to(self, device: torch.device | str) -> "TilePartition":
        return TilePartition(
            perm_idx=self.perm_idx.to(device),
            inv_perm_idx=self.inv_perm_idx.to(device),
            tile_offsets=self.tile_offsets.to(device),
            tile_sizes=self.tile_sizes.to(device),
            tile_ids=self.tile_ids.to(device),
            num_tiles=self.num_tiles,
            max_tile_size=self.max_tile_size,
            is_uniform=self.is_uniform,
            grid_tile_shape=self.grid_tile_shape,
        )


def build_global_partition(
    num_tokens: int, device: torch.device | str = "cpu"
) -> TilePartition:
    """Degenerate G=1 global sequence partition (union-collapse baseline)."""
    idx = torch.arange(num_tokens, dtype=torch.int32, device=device)
    offsets = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    sizes = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    tile_ids = torch.zeros(num_tokens, dtype=torch.int32, device=device)
    return TilePartition(
        perm_idx=idx,
        inv_perm_idx=idx.clone(),
        tile_offsets=offsets,
        tile_sizes=sizes,
        tile_ids=tile_ids,
        num_tiles=1,
        max_tile_size=num_tokens,
        is_uniform=True,
    )


def factorize_3d_grid_tiles(
    grid_thw: Tuple[int, int, int],
    target_tile_size: int = 512,
    prefer_temporal_coherence: bool = True,
) -> Tuple[int, int, int]:
    """Choose 3D tile extents (bt, bh, bw) so bt*bh*bw >= target_tile_size (when possible)
    with balanced spatiotemporal aspect ratios and minimal remainder tiles.
    """
    t, h, w = grid_thw
    n = t * h * w
    if target_tile_size >= n:
        return (t, h, w)

    def _candidates(dim: int) -> list[int]:
        # Include exact divisors plus clean power-of-2 / nearby chunk sizes
        cands = {1, dim}
        for d in range(2, min(dim, 64) + 1):
            if dim % d == 0 or d in (2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 16, 20, 24, 32):
                cands.add(d)
        return sorted(cands)

    best_score = float("inf")
    best_shape = (min(t, 4), min(h, 8), min(w, 16))

    t_cands = _candidates(t)
    h_cands = _candidates(h)
    w_cands = _candidates(w)

    for bt in t_cands:
        for bh in h_cands:
            for bw in w_cands:
                vol = bt * bh * bw
                if vol < target_tile_size * 0.75 or vol > target_tile_size * 2.5:
                    continue
                # Penalize undersizing below target_tile_size more heavily (Roofline cliff)
                if vol < target_tile_size:
                    size_pen = 4.0 * abs(math.log2(vol / target_tile_size))
                else:
                    size_pen = abs(math.log2(vol / target_tile_size))
                # Penalize non-divisible remainders (ragged tiles)
                rem_pen = (
                    (0.0 if t % bt == 0 else 1.5)
                    + (0.0 if h % bh == 0 else 1.5)
                    + (0.0 if w % bw == 0 else 1.5)
                )
                # Prefer roughly cubic / spatially balanced tiles with temporal locality
                aspect_pen = 0.25 * (
                    abs(math.log2(bh / bw))
                    + (0.5 * abs(math.log2(max(bt, 1) / math.sqrt(bh * bw))) if prefer_temporal_coherence else 0.0)
                )
                score = size_pen + rem_pen + aspect_pen
                if score < best_score:
                    best_score = score
                    best_shape = (bt, bh, bw)

    return best_shape


def build_3d_grid_partition(
    grid_thw: Tuple[int, int, int],
    target_tile_size: int = 512,
    tile_thw: Tuple[int, int, int] | None = None,
    device: torch.device | str = "cpu",
) -> TilePartition:
    """Zero-cost 3D spatiotemporal tile partition for video tokens of layout (T, H, W).

    Tokens inside each 3D spatiotemporal block (bt x bh x bw) are grouped contiguously.
    Produces exact `perm_idx` and `inv_perm_idx` usable across every step/layer with
    zero runtime cost.
    """
    t, h, w = grid_thw
    if tile_thw is None:
        tile_thw = factorize_3d_grid_tiles(grid_thw, target_tile_size=target_tile_size)
    bt, bh, bw = tile_thw

    nt = math.ceil(t / bt)
    nh = math.ceil(h / bh)
    nw = math.ceil(w / bw)

    tt = torch.arange(t, dtype=torch.int64, device=device)
    hh = torch.arange(h, dtype=torch.int64, device=device)
    ww = torch.arange(w, dtype=torch.int64, device=device)
    gt, gh, gw = torch.meshgrid(tt, hh, ww, indexing="ij")

    tile_t = gt // bt
    tile_h = gh // bh
    tile_w = gw // bw
    tile_ids_3d = (tile_t * (nh * nw) + tile_h * nw + tile_w).reshape(-1)

    # Stable sort preserves natural 3D raster order inside each tile (ideal for strided anchors)
    sorted_tile_ids, perm_idx_i64 = torch.sort(tile_ids_3d, stable=True)
    num_tiles = nt * nh * nw
    tile_sizes = torch.bincount(sorted_tile_ids, minlength=num_tiles).to(torch.int32)

    # Filter out any empty tiles (should not occur for ceil division, but defensive)
    tile_offsets = torch.zeros(num_tiles + 1, dtype=torch.int32, device=device)
    torch.cumsum(tile_sizes, dim=0, out=tile_offsets[1:])

    n = t * h * w
    perm_idx = perm_idx_i64.to(torch.int32)
    inv_perm_idx = torch.empty_like(perm_idx)
    inv_perm_idx[perm_idx_i64] = torch.arange(n, dtype=torch.int32, device=device)

    max_sz = int(tile_sizes.max().item())
    min_sz = int(tile_sizes.min().item())
    return TilePartition(
        perm_idx=perm_idx,
        inv_perm_idx=inv_perm_idx,
        tile_offsets=tile_offsets,
        tile_sizes=tile_sizes,
        tile_ids=tile_ids_3d.to(torch.int32),
        num_tiles=num_tiles,
        max_tile_size=max_sz,
        is_uniform=(max_sz == min_sz),
        grid_tile_shape=tile_thw,
    )


@torch.no_grad()
def build_kmeans_partition(
    x: torch.Tensor,
    num_tiles: int,
    num_iters: int = 8,
    min_tile_size: int = 64,
    spherical: bool = True,
    seed: int = 0,
) -> TilePartition:
    """Fast GPU online semantic k-means partitioning (SVG2-compatible).

    Args:
        x: Token tensor of shape `[N, D]`.
        num_tiles: Number of semantic clusters G (e.g. 16, 32, 64).
        num_iters: Lloyd iterations (5-10 suffices for video token clustering).
        min_tile_size: Soft floor; empty clusters are re-seeded from largest clusters.
        spherical: Normalize embeddings to cosine space (improves semantic coherence).
    """
    assert x.ndim == 2, f"Expected [N, D], got {x.shape}"
    n, d = x.shape
    device = x.device
    num_tiles = max(1, min(num_tiles, n))
    if num_tiles == 1:
        return build_global_partition(n, device=device)

    xf = x.float()
    if spherical:
        xf = torch.nn.functional.normalize(xf, dim=-1, eps=1e-6)

    # Deterministic strided initialization across the sequence (covers all frames & space)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    stride_idx = torch.linspace(0, n - 1, num_tiles, dtype=torch.long)
    centroids = xf[stride_idx.to(device)].clone()  # [G, D]

    assign = torch.zeros(n, dtype=torch.long, device=device)
    for _ in range(num_iters):
        if spherical:
            # Cosine similarity via single GEMM
            sim = xf @ centroids.T  # [N, G]
            assign = sim.argmax(dim=-1)
        else:
            # Squared Euclidean distance via GEMM
            x_norm = (xf * xf).sum(dim=-1, keepdim=True)
            c_norm = (centroids * centroids).sum(dim=-1).unsqueeze(0)
            dist = x_norm + c_norm - 2.0 * (xf @ centroids.T)
            assign = dist.argmin(dim=-1)

        counts = torch.bincount(assign, minlength=num_tiles)
        new_centroids = torch.zeros_like(centroids)
        new_centroids.index_add_(0, assign, xf)

        non_empty = counts > 0
        new_centroids[non_empty] /= counts[non_empty].unsqueeze(-1).float()
        if not non_empty.all():
            # Re-seed empty clusters with random tokens from the largest cluster
            largest = int(counts.argmax().item())
            largest_members = torch.nonzero(assign == largest, as_tuple=False).squeeze(-1)
            empty_ids = torch.nonzero(~non_empty, as_tuple=False).squeeze(-1)
            for idx_i, cid in enumerate(empty_ids.tolist()):
                pick = largest_members[idx_i % largest_members.numel()]
                new_centroids[cid] = xf[pick]

        if spherical:
            new_centroids = torch.nn.functional.normalize(new_centroids, dim=-1, eps=1e-6)
        centroids = new_centroids

    # Final assignment
    if spherical:
        assign = (xf @ centroids.T).argmax(dim=-1)
    else:
        x_norm = (xf * xf).sum(dim=-1, keepdim=True)
        c_norm = (centroids * centroids).sum(dim=-1).unsqueeze(0)
        assign = (x_norm + c_norm - 2.0 * (xf @ centroids.T)).argmin(dim=-1)

    # Compact away any remaining empty clusters
    counts = torch.bincount(assign, minlength=num_tiles)
    valid = counts > 0
    if not valid.all():
        remap = torch.full((num_tiles,), -1, dtype=torch.long, device=device)
        remap[valid] = torch.arange(int(valid.sum().item()), device=device)
        assign = remap[assign]
        num_tiles = int(valid.sum().item())
        counts = counts[valid]

    sorted_tile_ids, perm_idx_i64 = torch.sort(assign, stable=True)
    tile_sizes = counts.to(torch.int32)
    tile_offsets = torch.zeros(num_tiles + 1, dtype=torch.int32, device=device)
    torch.cumsum(tile_sizes, dim=0, out=tile_offsets[1:])

    perm_idx = perm_idx_i64.to(torch.int32)
    inv_perm_idx = torch.empty_like(perm_idx)
    inv_perm_idx[perm_idx_i64] = torch.arange(n, dtype=torch.int32, device=device)

    max_sz = int(tile_sizes.max().item())
    min_sz = int(tile_sizes.min().item())
    return TilePartition(
        perm_idx=perm_idx,
        inv_perm_idx=inv_perm_idx,
        tile_offsets=tile_offsets,
        tile_sizes=tile_sizes,
        tile_ids=assign.to(torch.int32),
        num_tiles=num_tiles,
        max_tile_size=max_sz,
        is_uniform=(max_sz == min_sz),
        grid_tile_shape=None,
    )
