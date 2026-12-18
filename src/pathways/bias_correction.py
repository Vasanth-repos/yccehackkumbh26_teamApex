"""Gene-length, callable-region, and STRING network-degree stratification for bias correction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class BackgroundStrata:
    """Matched background pools stratified by gene length and network degree."""

    node_strata: np.ndarray  # Stratum ID per STRING node (N,), -1 if excluded from callable bg
    stratum_pools: Dict[int, np.ndarray]  # stratum_id -> sorted array of eligible STRING node indices
    stratum_neighbors: Dict[int, List[int]]  # Fallback nearby strata when pool is small
    callable_node_count: int
    n_length_bins: int
    n_degree_bins: int


def _quantile_bins(values: np.ndarray, mask: np.ndarray, n_bins: int) -> np.ndarray:
    """Assign integer bins ``[0, n_bins-1]`` by rank quantiles across ``mask``."""
    out = np.zeros(len(values), dtype=np.int64)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return out
    vals = values[idx].astype(np.float64)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(idx), dtype=np.int64)
    ranks[order] = np.arange(len(idx))
    bins = (ranks * max(1, int(n_bins))) // max(1, len(idx))
    out[idx] = np.clip(bins, 0, max(0, int(n_bins) - 1))
    return out


def build_background_strata(
    gene_length_bp: np.ndarray,
    weighted_degree: np.ndarray,
    degree: np.ndarray,
    callable_gene_indices: Optional[np.ndarray] = None,
    n_length_bins: int = 5,
    n_degree_bins: int = 5,
    min_pool_size: int = 15,
) -> BackgroundStrata:
    """Partition STRING genes into ``(length_bin, degree_bin)`` strata for matched permutations.

    Isolated nodes (``degree == 0``) are kept in dedicated degree bin ``0`` so connected nodes
    are never swapped with disconnected nodes.
    """
    n = len(gene_length_bp)
    eligible = np.ones(n, dtype=bool)
    if callable_gene_indices is not None and len(callable_gene_indices) > 0:
        eligible[:] = False
        eligible[callable_gene_indices] = True

    length_bins = _quantile_bins(gene_length_bp, eligible, n_length_bins)

    deg_bins = np.zeros(n, dtype=np.int64)
    connected_mask = eligible & (degree > 0)
    if np.any(connected_mask):
        # Bin connected nodes into 1..n_degree_bins, leaving isolated at 0
        c_bins = _quantile_bins(weighted_degree, connected_mask, n_degree_bins)
        deg_bins[connected_mask] = c_bins[connected_mask] + 1

    node_strata = np.full(n, -1, dtype=np.int64)
    stride = n_degree_bins + 2
    for i in range(n):
        if eligible[i]:
            node_strata[i] = int(length_bins[i] * stride + deg_bins[i])

    stratum_pools: Dict[int, np.ndarray] = {}
    for st in np.unique(node_strata):
        if st >= 0:
            stratum_pools[int(st)] = np.where(node_strata == st)[0]

    # Precompute ordered fallback strata (nearest L1 distance in (length_bin, deg_bin) space)
    all_strata = sorted(stratum_pools.keys())
    stratum_neighbors: Dict[int, List[int]] = {}
    for st in all_strata:
        lb, db = divmod(st, stride)
        # Keep isolated vs connected strictly separate if pools exist
        same_conn = [
            other for other in all_strata
            if (other % stride == 0) == (db == 0)
        ]
        ordered = sorted(
            same_conn,
            key=lambda o: (abs(o // stride - lb) + abs((o % stride) - db), abs((o % stride) - db), o),
        )
        # Expand pool sequentially if smallest primary stratum < min_pool_size
        stratum_neighbors[st] = ordered

    return BackgroundStrata(
        node_strata=node_strata,
        stratum_pools=stratum_pools,
        stratum_neighbors=stratum_neighbors,
        callable_node_count=int(np.sum(eligible)),
        n_length_bins=n_length_bins,
        n_degree_bins=n_degree_bins,
    )
