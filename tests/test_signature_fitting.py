"""Tests for Stage 1 NNLS and Stage 2 Multinomial MLE signature fitting."""

from __future__ import annotations

import pathlib
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.signatures.cosmic_loader import load_cosmic_reference
from src.signatures.likelihood_refinement import compute_cosine_similarity, refine_multinomial_mle
from src.signatures.nnls_fitter import fit_nnls


def test_sbs_and_id_fitting_nonnegative_and_normalized(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    id_ref = load_cosmic_reference("ID83", "GRCh37", "WGS", repo_root=repo_root)

    rng = np.random.default_rng(101)
    # SBS mixture: SBS2 + SBS13
    true_sbs = np.zeros(len(sbs_ref.signature_names))
    true_sbs[sbs_ref.signature_names.index("SBS2")] = 0.6
    true_sbs[sbs_ref.signature_names.index("SBS13")] = 0.4
    sbs_counts = rng.multinomial(500, sbs_ref.matrix @ true_sbs)

    sbs_nnls = fit_nnls(sbs_counts, sbs_ref)
    sbs_ref_fit = refine_multinomial_mle(sbs_nnls, sbs_ref)
    assert np.all(sbs_ref_fit.relative_exposures >= 0.0)
    assert np.isclose(sbs_ref_fit.relative_exposures.sum(), 1.0)
    assert compute_cosine_similarity(true_sbs, sbs_ref_fit.relative_exposures) >= 0.98

    # ID83 mixture: ID6 + ID8
    true_id = np.zeros(len(id_ref.signature_names))
    true_id[id_ref.signature_names.index("ID6")] = 0.65
    true_id[id_ref.signature_names.index("ID8")] = 0.35
    id_counts = rng.multinomial(150, id_ref.matrix @ true_id)

    id_nnls = fit_nnls(id_counts, id_ref)
    id_ref_fit = refine_multinomial_mle(id_nnls, id_ref)
    assert np.all(id_ref_fit.relative_exposures >= 0.0)
    assert np.isclose(id_ref_fit.relative_exposures.sum(), 1.0)
    assert compute_cosine_similarity(true_id, id_ref_fit.relative_exposures) >= 0.95


def test_zero_mutation_handling(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    zeros = np.zeros(96, dtype=np.float64)
    nnls_res = fit_nnls(zeros, sbs_ref)
    ref_res = refine_multinomial_mle(nnls_res, sbs_ref)
    assert ref_res.total_mutations == 0
    assert np.all(ref_res.relative_exposures == 0.0)
    assert ref_res.cosine_similarity is None


def test_channel_row_order_alignment_invariance(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    rng = np.random.default_rng(7)
    true_w = np.zeros(len(sbs_ref.signature_names))
    true_w[sbs_ref.signature_names.index("SBS4")] = 1.0
    counts = rng.multinomial(400, sbs_ref.matrix @ true_w)

    ordered = pd.Series(counts, index=list(sbs_ref.contexts))
    shuffled = ordered.sample(frac=1.0, random_state=19)

    fit_ordered = refine_multinomial_mle(fit_nnls(ordered, sbs_ref), sbs_ref)
    fit_shuffled = refine_multinomial_mle(fit_nnls(shuffled, sbs_ref), sbs_ref)
    assert np.allclose(fit_ordered.relative_exposures, fit_shuffled.relative_exposures)


def test_stage2_fallback_on_optimization_error(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    true_w = np.zeros(len(sbs_ref.signature_names))
    true_w[sbs_ref.signature_names.index("SBS1")] = 1.0
    counts = np.round(sbs_ref.matrix @ true_w * 200)
    nnls_res = fit_nnls(counts, sbs_ref)

    with patch("src.signatures.likelihood_refinement._multinomial_em", side_effect=RuntimeError("boom")):
        ref_res = refine_multinomial_mle(nnls_res, sbs_ref)
    assert ref_res.fallback_used is True
    assert ref_res.converged is False
    assert np.allclose(ref_res.relative_exposures, nnls_res.relative_exposures)
