"""Tests for evaluation metrics and held-out synthetic signature recovery."""

from __future__ import annotations

import pathlib

import numpy as np

from src.signatures.evaluation import (
    SyntheticMixtureSpec,
    compute_detection_precision_recall,
    evaluate_exposure_recovery,
    run_benchmark_a_matrix,
)


def test_evaluation_metrics_calculation() -> None:
    true_w = np.array([0.6, 0.4, 0.0, 0.0])
    est_w = np.array([0.58, 0.42, 0.0, 0.0])
    obs = np.array([100.0, 50.0, 10.0])
    rec = np.array([98.0, 52.0, 10.0])

    metrics = evaluate_exposure_recovery(true_w, est_w, obs, rec)
    assert metrics["exposure_cosine_similarity"] > 0.999
    assert metrics["reconstruction_cosine_similarity"] > 0.999
    assert abs(metrics["exposure_l1_error"] - 0.04) < 1e-9
    prec, recall = compute_detection_precision_recall(true_w, est_w)
    assert prec == 1.0 and recall == 1.0


def test_synthetic_benchmark_a_recovery_above_target(repo_root: pathlib.Path) -> None:
    specs = [
        SyntheticMixtureSpec("T1", "single", "SBS96", 500, {"SBS1": 1.0}),
        SyntheticMixtureSpec("T2", "two", "SBS96", 500, {"SBS2": 0.55, "SBS13": 0.45}),
        SyntheticMixtureSpec("T3", "dna_repair", "SBS96", 1000, {"SBS6": 0.5, "SBS15": 0.35, "SBS1": 0.15}),
        SyntheticMixtureSpec("T4", "id_repair", "ID83", 100, {"ID6": 0.6, "ID8": 0.4}),
    ]
    res = run_benchmark_a_matrix(specs=specs, compare_with_spa=False, seed=2026)
    assert res["n_samples"] == 4
    assert res["mean_exposure_cosine"] >= 0.90
    assert res["fraction_ge_0_90"] == 1.0
