"""Sparse CSR Random Walk with Restart (RWR) & NetworkX Personalized PageRank validator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import networkx as nx
import numpy as np
import scipy.sparse as sp


@dataclass
class RWRResult:
    """Single-sample RWR propagation state and numerical convergence diagnostics."""

    normalized_seed: np.ndarray
    propagated: np.ndarray
    empty_seed: bool
    converged: bool
    iterations: int
    final_delta_l1: float
    mass_sum: float
    mass_conservation_error: float


def normalize_seed_vector(seed_vector: np.ndarray) -> np.ndarray:
    """Validate non-negativity and L1-normalize a seed vector."""
    s = np.asarray(seed_vector, dtype=np.float64).ravel()
    if np.any(~np.isfinite(s)):
        raise ValueError("Seed vector contains non-finite (NaN or Inf) values.")
    s = np.maximum(s, 0.0)
    total = float(np.sum(s))
    if total <= 0.0:
        return np.zeros_like(s, dtype=np.float64)
    return s / total


def run_rwr(
    transition_matrix: sp.csr_matrix,
    seed_vector: np.ndarray,
    restart_prob: float = 0.5,
    tol: float = 1e-6,
    max_iter: int = 1000,
) -> RWRResult:
    """Execute Random Walk with Restart: ``p_next = (1 - r) * W * p_current + r * s``."""
    if not (0.0 < restart_prob < 1.0):
        raise ValueError(f"restart_prob must be in (0, 1), got {restart_prob}.")

    s = normalize_seed_vector(seed_vector)
    if s.shape[0] != transition_matrix.shape[0]:
        raise ValueError(
            f"Seed dimension {s.shape[0]} does not match graph nodes {transition_matrix.shape[0]}."
        )

    total_seed = float(np.sum(s))
    if total_seed <= 0.0:
        zeros = np.zeros_like(s, dtype=np.float64)
        return RWRResult(
            normalized_seed=zeros,
            propagated=zeros,
            empty_seed=True,
            converged=True,
            iterations=0,
            final_delta_l1=0.0,
            mass_sum=0.0,
            mass_conservation_error=0.0,
        )

    p_curr = s.copy()
    stay_prob = 1.0 - float(restart_prob)
    r_seed = float(restart_prob) * s

    converged = False
    iters = 0
    delta = float("inf")

    for iters in range(1, int(max_iter) + 1):
        p_next = stay_prob * transition_matrix.dot(p_curr) + r_seed
        delta = float(np.sum(np.abs(p_next - p_curr)))
        p_curr = p_next
        if delta <= tol:
            converged = True
            break

    if np.any(~np.isfinite(p_curr)):
        raise RuntimeError("RWR propagation produced non-finite values.")
    p_curr = np.maximum(p_curr, 0.0)
    mass = float(np.sum(p_curr))
    mass_err = abs(mass - 1.0)
    return RWRResult(
        normalized_seed=s,
        propagated=p_curr,
        empty_seed=False,
        converged=converged,
        iterations=iters,
        final_delta_l1=delta,
        mass_sum=mass,
        mass_conservation_error=mass_err,
    )


def run_rwr_batch(
    transition_matrix: sp.csr_matrix,
    seed_matrix: sp.csc_matrix | np.ndarray,
    restart_prob: float = 0.5,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> np.ndarray:
    """Propagate ``B`` seed vectors simultaneously via batched sparse matrix multiplication.

    ``seed_matrix`` has shape ``(N, B)`` with L1-normalized non-empty columns.
    Returns ``(N, B)`` propagated matrix.
    """
    if sp.issparse(seed_matrix):
        s_mat = seed_matrix.toarray().astype(np.float64, copy=False)
    else:
        s_mat = np.asarray(seed_matrix, dtype=np.float64)

    col_sums = s_mat.sum(axis=0, keepdims=True)
    col_sums_safe = np.where(col_sums > 0.0, col_sums, 1.0)
    s_norm = np.where(col_sums > 0.0, s_mat / col_sums_safe, 0.0)

    stay_prob = 1.0 - float(restart_prob)
    r_s = float(restart_prob) * s_norm
    p_curr = s_norm.copy()

    # Check convergence in L_inf over max L1 column residual
    for it in range(1, int(max_iter) + 1):
        p_next = stay_prob * transition_matrix.dot(p_curr) + r_s
        if it % 2 == 0 or it == 1:
            max_col_delta = float(np.max(np.sum(np.abs(p_next - p_curr), axis=0)))
            p_curr = p_next
            if max_col_delta <= tol:
                break
        else:
            p_curr = p_next

    return np.maximum(p_curr, 0.0)


def compute_networkx_personalized_pagerank(
    graph: nx.Graph,
    node_order: List[str],
    seed_weights: Dict[str, float],
    restart_prob: float = 0.5,
    tol: float = 1e-9,
    weight_attr: str = "weight",
) -> np.ndarray:
    """Reference Personalized PageRank via NetworkX (damping = 1 - restart_prob)."""
    total = float(sum(max(0.0, float(seed_weights.get(n, 0.0))) for n in node_order))
    if total <= 0.0:
        return np.zeros(len(node_order), dtype=np.float64)

    pers = {n: max(0.0, float(seed_weights.get(n, 0.0))) / total for n in node_order}
    # For isolated nodes in undirected graph, add unit self-loop on a scratch copy so NetworkX matches mass conservation
    g_eval = graph.copy()
    for n in node_order:
        if g_eval.degree(n) == 0:
            g_eval.add_edge(n, n, **{weight_attr: 1.0})

    ppr = nx.pagerank(
        g_eval,
        alpha=1.0 - float(restart_prob),
        personalization=pers,
        dangling=pers,
        weight=weight_attr,
        tol=tol,
        max_iter=1000,
    )
    return np.array([float(ppr.get(n, 0.0)) for n in node_order], dtype=np.float64)
