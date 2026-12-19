"""Unit tests for the frozen Top-10 canonical oncogene baseline."""

from __future__ import annotations

import numpy as np

from src.prediction.baseline import train_top10_baselines
from src.prediction.feature_validation import load_module3_config


def test_top10_oncogene_list_frozen():
    cfg = load_module3_config()
    genes = cfg["top10_oncogenes"]["genes"]
    assert genes == ["KRAS", "NRAS", "HRAS", "BRAF", "EGFR", "PIK3CA", "ERBB2", "MYC", "AKT1", "KIT"]
    assert len(genes) == 10


def test_train_top10_baselines_runs_cleanly_on_synthetic_counts():
    rng = np.random.default_rng(7)
    x_tr = rng.integers(0, 2, size=(120, 10)).astype(np.float32)
    y_tr = ((x_tr[:, 0] + 2 * x_tr[:, 5]) % 3).astype(int)
    x_dv = rng.integers(0, 2, size=(30, 10)).astype(np.float32)
    y_dv = ((x_dv[:, 0] + 2 * x_dv[:, 5]) % 3).astype(int)

    lr_model, xgb_model, meta = train_top10_baselines(x_tr, y_tr, x_dv, y_dv, n_classes=3, seed=42)
    p_lr = lr_model.predict_proba(x_dv)
    p_xgb = xgb_model.predict_proba(x_dv)
    assert p_lr.shape == (30, 3)
    assert p_xgb.shape == (30, 3)
    assert np.allclose(p_lr.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(p_xgb.sum(axis=1), 1.0, atol=1e-5)
    assert "model_a_logreg_best_C" in meta
