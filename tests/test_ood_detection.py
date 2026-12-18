"""Unit tests for multi-signal OOD and insufficient-information gating."""

from __future__ import annotations

import numpy as np

from src.prediction.ood_detection import evaluate_ood_and_gate, fit_ood_reference


def test_ood_gate_handles_all_five_statuses():
    rng = np.random.default_rng(19)
    x_tr = rng.normal(0.0, 1.0, size=(200, 12)).astype(np.float32)
    x_dv = rng.normal(0.0, 1.0, size=(40, 12)).astype(np.float32)
    dev_probs = np.tile(np.array([0.80, 0.10, 0.10]), (40, 1))
    ref = fit_ood_reference(
        x_tr,
        dev_probs,
        x_dv,
        {
            "mahalanobis_quantile_ood": 0.99,
            "entropy_quantile_ood": 0.99,
            "min_confidence_conditional": 0.35,
            "min_confidence_supported": 0.50,
            "min_sbs_mutations_supported": 30,
            "min_sbs_mutations_insufficient": 15,
            "min_gene_mapping_coverage": 0.40,
            "max_missing_feature_fraction": 0.35,
        },
    )

    # 1. Invalid input (incompatible genome build)
    res_invalid = evaluate_ood_and_gate(
        x_dv[0], np.array([0.85, 0.10, 0.05]), ref, 50, 5, 0.95, schema_valid=True, genome_build_compatible=False
    )
    assert res_invalid.prediction_status == "invalid_input"

    # 2. Insufficient features (too few SBS mutations + missing vector)
    res_insuff = evaluate_ood_and_gate(
        np.full(12, np.nan, dtype=np.float32), np.array([0.85, 0.10, 0.05]), ref, 5, 0, 0.20
    )
    assert res_insuff.prediction_status == "insufficient_features"

    # 3. OOD extreme distance z
    res_ood = evaluate_ood_and_gate(
        np.full(12, 10.0, dtype=np.float32), np.array([0.85, 0.10, 0.05]), ref, 60, 5, 0.95
    )
    assert res_ood.prediction_status == "out_of_distribution"
    assert res_ood.is_in_distribution is False

    # 4. Conditional prediction (moderate confidence)
    res_cond = evaluate_ood_and_gate(
        x_dv[0], np.array([0.42, 0.35, 0.23]), ref, 50, 5, 0.95
    )
    assert res_cond.prediction_status == "conditional_prediction"

    # 5. Supported prediction
    res_sup = evaluate_ood_and_gate(
        x_dv[0], np.array([0.85, 0.10, 0.05]), ref, 60, 5, 0.95
    )
    assert res_sup.prediction_status == "supported_prediction"
    assert res_sup.is_in_distribution is True
