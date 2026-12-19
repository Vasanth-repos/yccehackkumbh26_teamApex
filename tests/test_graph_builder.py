"""Tests for STRING sparse graph normalization, isolated nodes, and disconnected graphs (Task 19)."""

from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components

from src.pathways.graph_builder import build_csr_from_networkx


def test_csr_normalization_disconnected_and_isolated_nodes() -> None:
    g = nx.Graph()
    g.add_node("ISO")  # isolated node
    g.add_edge("A", "B", weight=0.9)
    g.add_edge("B", "C", weight=0.7)
    g.add_edge("A", "A", weight=0.5)  # self-loop must be ignored on connected component edges
    g.add_edge("D", "E", weight=0.8)  # disconnected second component

    adj, w_mat, nodes = build_csr_from_networkx(g)
    assert nodes == ["A", "B", "C", "D", "E", "ISO"]
    # Self-loop removed from adjacency
    assert np.allclose(adj.diagonal(), 0.0)
    # Column sums of transition matrix W must equal 1.0 everywhere (isolated node gets self-loop=1.0)
    col_sums = np.asarray(w_mat.sum(axis=0)).ravel()
    assert np.allclose(col_sums, 1.0, atol=1e-12)

    n_comp, _ = connected_components(adj, directed=False)
    assert n_comp == 3  # {A,B,C}, {D,E}, {ISO}
