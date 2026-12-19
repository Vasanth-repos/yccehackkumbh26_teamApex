"""Unit tests for train-only feature selection, XGBoost training, and reload consistency."""

from __future__ import annotations

import pathlib

import numpy as np
from xgboost import XGBClassifier

from src.prediction.xgboost_model import fit_train_only_feature_selector, train_tuned_xgboost


def test_train_only_feature_selector_drops_zero_variance_and_bounds_pathways():
    rng = np.random.default_rng(13)
    n_tr = 90
    x_sig = rng.uniform(0.0, 1.0, size=(n_tr, 4)).astype(np.float32)
    x_sig[:, 2] = 0.0  # zero variance signature
    x_pw = rng.normal(0.0, 1.0, size=(n_tr, 15)).astype(np.float32)
    x_pw[:, 0] = 1.0   # constant pathway
    x_tr = np.hstack([x_sig, x_pw])
    y_tr = np.tile(np.arange(3), n_tr // 3)
    names = [f"m1_SBS{i}" for i in range(4)] + [f"m2_pw_R-HSA-{100+i}_net" for i in range(15)]

    sel_idx, sel_names, medians = fit_train_only_feature_selector(
        x_train=x_tr,
        y_train=y_tr,
        feature_names=names,
        sig_count=4,
        var_threshold=1e-10,
        max_pathway_features=5,
    )
    assert "m1_SBS2" not in sel_names
    assert "m2_pw_R-HSA-100_net" not in sel_names
    assert sum(1 for n in sel_names if n.startswith("m1_")) == 3
    assert sum(1 for n in sel_names if n.startswith("m2_")) == 5
    assert len(sel_idx) == len(sel_names) == len(medians) == 8


def test_xgboost_training_save_and_reload_equivalence(tmp_path: pathlib.Path):
    rng = np.random.default_rng(29)
    n_tr, n_dv, n_feat = 120, 30, 12
    x_tr = rng.normal(size=(n_tr, n_feat)).astype(np.float32)
    y_tr = (np.argmax(x_tr[:, :3], axis=1)).astype(int)
    x_dv = rng.normal(size=(n_dv, n_feat)).astype(np.float32)
    y_dv = (np.argmax(x_dv[:, :3], axis=1)).astype(int)

    model, meta = train_tuned_xgboost(
        x_tr,
        y_tr,
        x_dv,
        y_dv,
        n_classes=3,
        xgb_cfg={
            "random_state": 42,
            "early_stopping_rounds": 15,
            "tuning_grid": [
                {"n_estimators": 80, "max_depth": 3, "learning_rate": 0.1, "colsample_bytree": 0.8}
            ],
        },
    )
    model_path = tmp_path / "xgb.json"
    model.save_model(model_path)

    reloaded = XGBClassifier()
    reloaded.load_model(model_path)

    p_orig = model.predict_proba(x_dv)
    p_reload = reloaded.predict_proba(x_dv)
    assert np.allclose(p_orig, p_reload, atol=1e-6)
    assert meta["best_dev_mlogloss"] >= 0.0
