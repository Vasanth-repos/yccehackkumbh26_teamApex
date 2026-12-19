"""Tests for bias-matched permutation testing, adjoint equivalence, and negative controls (Task 19)."""

from __future__ import annotations

import pathlib

import numpy as np

from src.pathways.bias_correction import build_background_strata
from src.pathways.graph_builder import build_and_cache_pathway_references
from src.pathways.pathway_scoring import build_normalized_pathway_weight_matrix, compute_raw_network_pathway_scores
from src.pathways.permutation import run_matched_pathway_permutations, sample_matched_seed_matrix
from src.pathways.pipeline import load_module2_config
from src.pathways.rwr import run_rwr, run_rwr_batch

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_matched_sampling_preserves_count_weight_and_stratum() -> None:
    cfg = load_module2_config()
    assets = build_and_cache_pathway_references(_REPO_ROOT, config=cfg)
    strata = build_background_strata(
        assets.gene_length_bp, assets.weighted_degree, assets.degree, n_length_bins=5, n_degree_bins=5
    )

    seed_genes = ["MLH1", "MSH2", "MSH6", "PMS2"]
    seed_idx = np.array([assets.gene_to_idx[g] for g in seed_genes], dtype=np.int64)
    seed_w = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)

    rng = np.random.default_rng(123)
    s_mat = sample_matched_seed_matrix(
        seed_indices=seed_idx,
        seed_weights=seed_w,
        strata=strata,
        n_nodes=len(assets.genes),
        n_permutations=25,
        rng=rng,
    )
    assert s_mat.shape == (len(assets.genes), 25)
    for col in range(25):
        col_arr = s_mat.getcol(col).toarray().ravel()
        nz = np.where(col_arr > 0.0)[0]
        assert len(nz) == 4
        assert np.allclose(sorted(col_arr[nz].tolist()), sorted(seed_w.tolist()), atol=1e-8)
        # Connected seed nodes must never be swapped to isolated nodes
        assert np.all(assets.degree[nz] > 0)


def test_adjoint_permutation_matches_iterative_batch_rwr_and_bh_fdr() -> None:
    cfg = load_module2_config()
    assets = build_and_cache_pathway_references(_REPO_ROOT, config=cfg)
    strata = build_background_strata(
        assets.gene_length_bp, assets.weighted_degree, assets.degree, n_length_bins=5, n_degree_bins=5
    )
    norm_pw = build_normalized_pathway_weight_matrix(assets, size_norm_exponent=1.0)
    tested_mask = (assets.pathway_mapped_sizes >= 5) & (assets.pathway_mapped_sizes <= 500)

    # Strong MMR signal
    seed_vec = np.zeros(len(assets.genes), dtype=np.float64)
    for g in ("MLH1", "MSH2", "MSH6", "PMS2", "EXO1"):
        seed_vec[assets.gene_to_idx[g]] = 0.2
    obs_p = run_rwr(assets.transition_matrix, seed_vec, restart_prob=0.5, tol=1e-6).propagated
    obs_pw = compute_raw_network_pathway_scores(norm_pw, obs_p)

    perm_res = run_matched_pathway_permutations(
        transition_matrix=assets.transition_matrix,
        norm_pathway_matrix=norm_pw,
        pathway_ids=assets.pathway_ids,
        tested_mask=tested_mask,
        observed_pathway_scores=obs_pw,
        seed_vector=seed_vec,
        strata=strata,
        n_permutations=10000,
        restart_prob=0.5,
        tol=1e-6,
        seed=42,
    )
    # Finite-sample lower bound check: p >= 1/(B+1), and B=10000 gives adequate BH FDR resolution
    mmr_p = perm_res.empirical_p_values["R-HSA-5358508"]
    assert mmr_p >= 1.0 / 10001.0 - 1e-12
    assert perm_res.fdr_q_values["R-HSA-5358508"] <= 0.05

    # Verify numerical equivalence between Stage B adjoint operator and explicit run_rwr_batch on 5 permutations
    rng = np.random.default_rng(7)
    nz = np.where(seed_vec > 0.0)[0]
    s_check = sample_matched_seed_matrix(nz, seed_vec[nz], strata, len(assets.genes), 5, rng)
    p_iter = run_rwr_batch(assets.transition_matrix, s_check, restart_prob=0.5, tol=1e-7)
    pw_iter = np.asarray(norm_pw[np.where(tested_mask)[0][:10], :].dot(p_iter), dtype=np.float64)

    # Solve adjoint for those same 10 pathways
    w_t = assets.transition_matrix.T.tocsr()
    r_m = (0.5 * norm_pw[np.where(tested_mask)[0][:10], :].T).toarray().astype(np.float64)
    u = r_m.copy()
    for _ in range(40):
        u = 0.5 * w_t.dot(u) + r_m
    pw_adjoint = u.T @ s_check
    assert np.max(np.abs(pw_iter - pw_adjoint)) < 1e-6
