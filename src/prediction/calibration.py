"""Development-fitted probability calibration, ECE, Brier score, and reliability stats (Task 13)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import log_loss


def probabilities_to_logits(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Recover centered log-probabilities prior to temperature scaling."""
    p = np.clip(probs, eps, 1.0 - eps)
    log_p = np.log(p)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature ``T > 0`` cleanly preserving predicted class rankings."""
    logits = probabilities_to_logits(probs)
    t = max(0.05, float(temperature))
    return softmax(logits / t, axis=1)


def multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    y_oh = np.eye(n_classes, dtype=np.float64)[y_true]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, Dict[str, Any]]:
    """Compute top-label Expected Calibration Error (ECE) and reliability bin statistics."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_conf, bin_acc, bin_cnt = [], [], []
    n = max(1, len(y_true))

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        bin_cnt.append(cnt)
        if cnt > 0:
            mc = float(np.mean(conf[mask]))
            ma = float(np.mean(acc[mask]))
            ece += (cnt / float(n)) * abs(ma - mc)
            bin_conf.append(round(mc, 4))
            bin_acc.append(round(ma, 4))
        else:
            bin_conf.append(round(0.5 * (lo + hi), 4))
            bin_acc.append(None)

    return float(ece), {
        "bin_edges": [round(float(x), 3) for x in edges],
        "bin_mean_confidence": bin_conf,
        "bin_empirical_accuracy": bin_acc,
        "bin_counts": bin_cnt,
    }


def fit_temperature_scaler_on_dev(
    dev_probs: np.ndarray,
    y_dev: np.ndarray,
    n_classes: int,
) -> Tuple[float, Dict[str, Any]]:
    """Fit scalar temperature ``T`` strictly on development predictions minimizing NLL."""
    logits = probabilities_to_logits(dev_probs)

    def _dev_nll(temp: float) -> float:
        scaled = softmax(logits / max(0.05, float(temp)), axis=1)
        return float(log_loss(y_dev, scaled, labels=list(range(n_classes))))

    opt = minimize_scalar(_dev_nll, bounds=(0.15, 5.0), method="bounded")
    best_t = float(opt.x) if opt.success else 1.0

    cal_probs = apply_temperature_scaling(dev_probs, best_t)
    ece_raw, _ = expected_calibration_error(y_dev, dev_probs)
    ece_cal, rel_bins = expected_calibration_error(y_dev, cal_probs)

    summary = {
        "method": "temperature_scaling",
        "temperature": round(best_t, 6),
        "dev_uncalibrated_mlogloss": round(float(log_loss(y_dev, dev_probs, labels=list(range(n_classes)))), 4),
        "dev_calibrated_mlogloss": round(float(log_loss(y_dev, cal_probs, labels=list(range(n_classes)))), 4),
        "dev_uncalibrated_brier": round(multiclass_brier_score(y_dev, dev_probs, n_classes), 4),
        "dev_calibrated_brier": round(multiclass_brier_score(y_dev, cal_probs, n_classes), 4),
        "dev_uncalibrated_ece": round(ece_raw, 4),
        "dev_calibrated_ece": round(ece_cal, 4),
        "dev_reliability_bins": rel_bins,
    }
    return best_t, summary
