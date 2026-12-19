"""XGBoost multiclass training, training-only feature selection & ablation variants C/D/E (Tasks 11-12)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


def fit_train_only_feature_selector(
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    sig_count: int,
    var_threshold: float = 1e-10,
    max_pathway_features: int = 600,
) -> Tuple[List[int], List[str], np.ndarray]:
    """Select active signature + top pathway columns strictly using ``X_train, y_train``.

    Never inspects development or test rows! Preserves all signature features with
    non-zero training variance and keeps top ``max_pathway_features`` pathways by training
    ANOVA F-statistic (rank-invariant under scaling, handles imputed medians safely).
    Returns ``(selected_indices, selected_names, train_medians_for_selected)``.
    """
    n_total = len(feature_names)
    # 1. Variance check strictly on training rows (ignoring NaN)
    variances = np.nanvar(x_train, axis=0)
    variances = np.where(np.isfinite(variances), variances, 0.0)

    sig_idx = [i for i in range(min(sig_count, n_total)) if variances[i] > var_threshold]
    pw_cand = [i for i in range(sig_count, n_total) if variances[i] > var_threshold]

    if len(pw_cand) > max_pathway_features and max_pathway_features > 0:
        imp = SimpleImputer(strategy="median")
        x_pw_tr = imp.fit_transform(x_train[:, pw_cand])
        f_vals, _ = f_classif(x_pw_tr, y_train)
        f_vals = np.where(np.isfinite(f_vals), f_vals, 0.0)
        top_local = np.argsort(-f_vals)[:max_pathway_features]
        pw_idx = sorted([pw_cand[int(k)] for k in top_local])
    else:
        pw_idx = pw_cand

    sel_idx = sig_idx + pw_idx
    sel_names = [feature_names[i] for i in sel_idx]
    medians = np.nanmedian(x_train[:, sel_idx], axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    return sel_idx, sel_names, medians.astype(np.float32)


def train_tuned_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    n_classes: int,
    xgb_cfg: Dict[str, Any],
) -> Tuple[XGBClassifier, Dict[str, Any]]:
    """Train & dev-tune an ``XGBClassifier`` with class-balanced training weights & early stopping."""
    grid = list(xgb_cfg.get("tuning_grid", [])) or [
        {
            "n_estimators": 400,
            "max_depth": 4,
            "learning_rate": 0.05,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.35,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        }
    ]
    use_weights = bool(xgb_cfg.get("use_balanced_sample_weights", True))
    sample_weights = compute_sample_weight("balanced", y_train) if use_weights else None
    early_stop = int(xgb_cfg.get("early_stopping_rounds", 35))
    seed = int(xgb_cfg.get("random_state", 42))

    best_model: Optional[XGBClassifier] = None
    best_dev_loss = float("inf")
    best_params: Dict[str, Any] = {}
    trials: List[Dict[str, Any]] = []

    for params in grid:
        clf = XGBClassifier(
            n_estimators=int(params.get("n_estimators", 400)),
            max_depth=int(params.get("max_depth", 4)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            min_child_weight=float(params.get("min_child_weight", 3)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.35)),
            reg_alpha=float(params.get("reg_alpha", 0.5)),
            reg_lambda=float(params.get("reg_lambda", 2.0)),
            objective=str(xgb_cfg.get("objective", "multi:softprob")),
            eval_metric=str(xgb_cfg.get("eval_metric", "mlogloss")),
            booster=str(xgb_cfg.get("booster", "gbtree")),
            tree_method=str(xgb_cfg.get("tree_method", "hist")),
            random_state=seed,
            early_stopping_rounds=early_stop,
            n_jobs=0,
        )
        clf.fit(
            x_train,
            y_train,
            sample_weight=sample_weights,
            eval_set=[(x_dev, y_dev)],
            verbose=False,
        )
        dev_probs = clf.predict_proba(x_dev)
        d_loss = float(log_loss(y_dev, dev_probs, labels=list(range(n_classes))))
        d_auroc = float(roc_auc_score(y_dev, dev_probs, multi_class="ovr", average="macro"))
        best_it = int(getattr(clf, "best_iteration", params.get("n_estimators", 400)))
        trials.append({
            "params": params,
            "best_iteration": best_it,
            "dev_mlogloss": round(d_loss, 4),
            "dev_macro_auroc": round(d_auroc, 4),
        })
        if d_loss < best_dev_loss:
            best_dev_loss = d_loss
            best_model = clf
            best_params = dict(params)
            best_params["best_iteration"] = best_it

    assert best_model is not None
    return best_model, {
        "best_params": best_params,
        "best_dev_mlogloss": round(best_dev_loss, 4),
        "dev_macro_auroc": round(float(roc_auc_score(y_dev, best_model.predict_proba(x_dev), multi_class="ovr", average="macro")), 4),
        "trials": trials,
    }
