"""Tests for standalone frozen inference, upstream vector assembly, and determinism."""

from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier

from src.prediction.feature_validation import compute_feature_schema_sha256
from src.prediction.inference import FrozenModule3Bundle, predict_from_frozen_bundle
from src.prediction.ood_detection import fit_ood_reference


def _make_dummy_bundle() -> FrozenModule3Bundle:
    rng = np.random.default_rng(77)
    full_names = ["m1_SBS1", "m1_SBS4", "m2_pw_R-HSA-73894_net", "m2_pw_R-HSA-73894_dir"]
    x_tr = rng.uniform(0.0, 1.0, size=(60, 4)).astype(np.float32)
    y_tr = (x_tr[:, 1] > 0.5).astype(int)
    model = XGBClassifier(n_estimators=20, max_depth=2, objective="multi:softprob", eval_metric="mlogloss")
    # 3 classes to ensure softmax multi:softprob shape
    y_tr3 = (np.arange(60) % 3).astype(int)
    x_tr[y_tr3 == 0, 0] += 0.8
    x_tr[y_tr3 == 1, 1] += 0.8
    x_tr[y_tr3 == 2, 2] += 0.8
    model.fit(x_tr, y_tr3)

    ood_ref = fit_ood_reference(
        x_tr,
        model.predict_proba(x_tr),
        x_tr,
        {
            "mahalanobis_quantile_ood": 0.99,
            "entropy_quantile_ood": 0.99,
            "min_confidence_conditional": 0.30,
            "min_confidence_supported": 0.45,
            "min_sbs_mutations_supported": 30,
            "min_sbs_mutations_insufficient": 15,
            "min_gene_mapping_coverage": 0.40,
            "max_missing_feature_fraction": 0.50,
        },
    )
    sha = compute_feature_schema_sha256(full_names)
    return FrozenModule3Bundle(
        model=model,
        classes=["ClassA", "ClassB", "ClassC"],
        full_feature_names=full_names,
        selected_indices=[0, 1, 2, 3],
        selected_feature_names=full_names,
        full_schema_sha256=sha,
        selected_schema_sha256=sha,
        temperature=1.0,
        ood_ref=ood_ref,
        pathway_name_map={"R-HSA-73894": "DNA Repair"},
        reference_versions={"cosmic": "v3.6"},
        model_version="test-v5:0000",
    )


def test_deterministic_prediction_and_abstention_on_incompatible_build():
    bundle = _make_dummy_bundle()
    m1 = {
        "sbs96_mutation_count": 80,
        "id83_mutation_count": 10,
        "sbs_result_status": "supported",
        "feature_vector": {"SBS1": 0.95, "SBS4": 0.05},
    }
    m2 = {
        "module_status": "supported",
        "gene_mapping_coverage": 0.95,
        "feature_vector": {"pw_R-HSA-73894_net_score": 0.01, "pw_R-HSA-73894_direct_score": 0.0},
    }

    r1 = predict_from_frozen_bundle(bundle, "S1", m1, m2, genome_build="GRCh37")
    r2 = predict_from_frozen_bundle(bundle, "S1", m1, m2, genome_build="GRCh37")
    assert r1.predicted_subtype == r2.predicted_subtype
    assert r1.calibrated_probabilities[0].probability == r2.calibrated_probabilities[0].probability
    assert r1.prediction_status in {"supported_prediction", "conditional_prediction"}
    assert r1.highlighted_signature_features or r1.highlighted_pathway_features

    # Incompatible GRCh38 must abstain without crashing
    r_bad = predict_from_frozen_bundle(bundle, "S1", m1, m2, genome_build="GRCh38")
    assert r_bad.prediction_status == "invalid_input"
    assert r_bad.predicted_subtype is None
    assert r_bad.confidence_level == "abstained"
