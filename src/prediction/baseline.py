"""Frozen Top-10 canonical oncogene baselines (Models A and B, Task 10)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


def train_top10_baselines(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    n_classes: int,
    seed: int = 42,
) -> Tuple[Pipeline, XGBClassifier, Dict[str, Any]]:
    """Train fair Top-10 canonical oncogene baselines (Model A LogReg, Model B XGBoost).

    Hyperparameters are selected strictly on development log loss.
    """
    # Model A: Regularized Logistic Regression tuned on dev C in {0.1, 1.0, 5.0}
    best_lr_model: Pipeline | None = None
    best_lr_loss = float("inf")
    best_c = 1.0

    for c_val in (0.1, 1.0, 5.0):
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("clf", LogisticRegression(C=c_val, max_iter=1000, class_weight="balanced", random_state=seed)),
        ])
        pipe.fit(x_train, y_train)
        dev_probs = pipe.predict_proba(x_dev)
        loss = float(log_loss(y_dev, dev_probs, labels=list(range(n_classes))))
        if loss < best_lr_loss:
            best_lr_loss = loss
            best_lr_model = pipe
            best_c = c_val

    assert best_lr_model is not None

    # Model B: XGBoost on the exact same 10 oncogene presence features
    xgb_base = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=3,
        subsample=0.85,
        colsample_bytree=0.9,
        objective="multi:softprob",
        eval_metric="mlogloss",
        booster="gbtree",
        tree_method="hist",
        random_state=seed,
        early_stopping_rounds=25,
    )
    xgb_base.fit(x_train, y_train, eval_set=[(x_dev, y_dev)], verbose=False)

    meta = {
        "model_a_logreg_best_C": best_c,
        "model_a_dev_mlogloss": round(best_lr_loss, 4),
        "model_b_xgb_best_iteration": int(getattr(xgb_base, "best_iteration", 250)),
        "model_b_dev_mlogloss": round(float(log_loss(y_dev, xgb_base.predict_proba(x_dev), labels=list(range(n_classes)))), 4),
    }
    return best_lr_model, xgb_base, meta
