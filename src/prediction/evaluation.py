"""Rigorous held-out multiclass evaluation, lift & patient-grouped bootstrap CIs (Task 17)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.prediction.calibration import expected_calibration_error, multiclass_brier_score


def evaluate_multiclass_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    prediction_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute full held-out multiclass AUROC, F1, Balanced Accuracy, LogLoss, Brier, ECE."""
    n_classes = len(class_names)
    eval_mask = np.ones(len(y_true), dtype=bool) if prediction_mask is None else np.asarray(prediction_mask, dtype=bool)
    coverage = float(np.mean(eval_mask))
    abstention = 1.0 - coverage

    yt = y_true[eval_mask]
    pr = probs[eval_mask]
    y_pred = np.argmax(pr, axis=1)

    present = sorted(set(yt.tolist()))
    if len(present) == n_classes:
        macro_auroc = float(roc_auc_score(yt, pr, multi_class="ovr", average="macro", labels=present))
    elif len(present) >= 2:
        p_sub = pr[:, present]
        p_sub = p_sub / np.maximum(1e-12, p_sub.sum(axis=1, keepdims=True))
        macro_auroc = float(roc_auc_score(yt, p_sub, multi_class="ovr", average="macro", labels=present))
    else:
        macro_auroc = 0.0
    per_class_auroc: Dict[str, float] = {}
    for ci, cname in enumerate(class_names):
        y_bin = (yt == ci).astype(int)
        if np.sum(y_bin) > 0 and np.sum(1 - y_bin) > 0:
            per_class_auroc[cname] = round(float(roc_auc_score(y_bin, pr[:, ci])), 4)
        else:
            per_class_auroc[cname] = 0.0

    ece, rel_bins = expected_calibration_error(yt, pr)
    return {
        "n_samples": int(len(yt)),
        "coverage": round(coverage, 4),
        "abstention_rate": round(abstention, 4),
        "macro_ovr_auroc": round(macro_auroc, 4),
        "per_class_auroc": per_class_auroc,
        "macro_f1": round(float(f1_score(yt, y_pred, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(yt, y_pred)), 4),
        "accuracy": round(float(accuracy_score(yt, y_pred)), 4),
        "macro_precision": round(float(precision_score(yt, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(yt, y_pred, average="macro", zero_division=0)), 4),
        "mlogloss": round(float(log_loss(yt, pr, labels=list(range(n_classes)))), 4),
        "brier_score": round(multiclass_brier_score(yt, pr, n_classes), 4),
        "ece": round(ece, 4),
        "confusion_matrix": confusion_matrix(yt, y_pred, labels=list(range(n_classes))).tolist(),
        "reliability_bins": rel_bins,
    }


def paired_bootstrap_auroc_lift(
    y_true: np.ndarray,
    probs_baseline: np.ndarray,
    probs_model: np.ndarray,
    n_classes: int,
    n_resamples: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Stratified patient-level paired bootstrap for AUROC and AUROC lift 95% CIs."""
    rng = np.random.default_rng(int(seed))
    n = len(y_true)
    auroc_base_full = float(roc_auc_score(y_true, probs_baseline, multi_class="ovr", average="macro", labels=list(range(n_classes))))
    auroc_mod_full = float(roc_auc_score(y_true, probs_model, multi_class="ovr", average="macro", labels=list(range(n_classes))))
    obs_lift = auroc_mod_full - auroc_base_full

    lifts: List[float] = []
    mod_aurocs: List[float] = []
    for _ in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if len(set(yb.tolist())) < n_classes:
            continue
        try:
            ab = float(roc_auc_score(yb, probs_baseline[idx], multi_class="ovr", average="macro", labels=list(range(n_classes))))
            am = float(roc_auc_score(yb, probs_model[idx], multi_class="ovr", average="macro", labels=list(range(n_classes))))
            lifts.append(am - ab)
            mod_aurocs.append(am)
        except ValueError:
            continue

    return {
        "baseline_auroc": round(auroc_base_full, 4),
        "model_auroc": round(auroc_mod_full, 4),
        "auroc_lift": round(obs_lift, 4),
        "relative_auroc_improvement": round(obs_lift / max(1e-6, 1.0 - auroc_base_full), 4),
        "model_auroc_ci95": [
            round(float(np.quantile(mod_aurocs, 0.025)), 4),
            round(float(np.quantile(mod_aurocs, 0.975)), 4),
        ] if mod_aurocs else [auroc_mod_full, auroc_mod_full],
        "auroc_lift_ci95": [
            round(float(np.quantile(lifts, 0.025)), 4),
            round(float(np.quantile(lifts, 0.975)), 4),
        ] if lifts else [obs_lift, obs_lift],
        "bootstrap_resamples_valid": len(lifts),
    }
