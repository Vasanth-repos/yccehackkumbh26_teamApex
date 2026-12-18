"""Tests for Sparse RWR convergence, NetworkX PageRank agreement, and edge cases (Task 19)."""

from __future__ import annotations

import networkx as nx
import numpy as np

from src.pathways.graph_builder import build_csr_from_networkx
from src.pathways.rwr import compute_networkx_personalized_pagerank, run_rwr


def test_rwr_matches_networkx_personalized_pagerank_and_conserves_mass() -> None:
    g = nx.Graph()
    g.add_edge("BRCA1", "RAD51", weight=0.95)
    g.add_edge("RAD51", "PALB2", weight=0.88)
    g.add_edge("PALB2", "BRCA2", weight=0.92)
    g.add_edge("TP53", "MDM2", weight=0.96)
    g.add_edge("BRCA1", "TP53", weight=0.72)
    g.add_node("ISOLATED")

    _, w_mat, nodes = build_csr_from_networkx(g)
    idx = {n: i for i, n in enumerate(nodes)}
    seed_vec = np.zeros(len(nodes), dtype=np.float64)
    seed_vec[idx["BRCA1"]] = 0.7
    seed_vec[idx["ISOLATED"]] = 0.3

    r = 0.5
    rwr_res = run_rwr(w_mat, seed_vec, restart_prob=r, tol=1e-9, max_iter=1000)
    nx_ppr = compute_networkx_personalized_pagerank(
        g, nodes, {"BRCA1": 0.7, "ISOLATED": 0.3}, restart_prob=r, tol=1e-10
    )

    assert rwr_res.converged is True
    assert rwr_res.empty_seed is False
    assert abs(rwr_res.mass_sum - 1.0) <= 1e-8
    assert np.all(rwr_res.propagated >= 0.0)
    assert np.all(np.isfinite(rwr_res.propagated))
    assert np.max(np.abs(rwr_res.propagated - nx_ppr)) < 1e-6

    # Deterministic re-run check
    rwr_res2 = run_rwr(w_mat, seed_vec, restart_prob=r, tol=1e-9, max_iter=1000)
    assert np.array_equal(rwr_res.propagated, rwr_res2.propagated)


def test_rwr_empty_seed_handling() -> None:
    g = nx.path_graph(["A", "B", "C"])
    _, w_mat, _ = build_csr_from_networkx(g)
    zeros = np.zeros(3, dtype=np.float64)
    res = run_rwr(w_mat, zeros, restart_prob=0.5)
    assert res.empty_seed is True
    assert res.converged is True
    assert np.all(res.propagated == 0.0)
