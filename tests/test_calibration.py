"""Unit tests for dev-only temperature scaling calibration and metrics."""

from __future__ import annotations

import numpy as np

from src.prediction.calibration import (
    apply_temperature_scaling,
    expected_calibration_error,
    fit_temperature_scaler_on_dev,
)


def test_temperature_scaling_preserves_argmax_and_reduces_overconfidence():
    rng = np.random.default_rng(11)
    n = 150
    y_dev = rng.integers(0, 3, size=n)
    raw = np.full((n, 3), 0.02)
    for i in range(n):
        if i % 5 == 0:
            # 20% misclassified but still highly overconfident
            raw[i, (y_dev[i] + 1) % 3] = 0.96
        else:
            raw[i, y_dev[i]] = 0.96
    raw /= raw.sum(axis=1, keepdims=True)

    temp, summary = fit_temperature_scaler_on_dev(raw, y_dev, n_classes=3)
    cal = apply_temperature_scaling(raw, temp)

    assert temp > 1.0
    assert summary["dev_calibrated_mlogloss"] < summary["dev_uncalibrated_mlogloss"]
    assert np.array_equal(np.argmax(raw, axis=1), np.argmax(cal, axis=1))
    ece_cal, bins = expected_calibration_error(y_dev, cal)
    assert 0.0 <= ece_cal <= 1.0
    assert sum(bins["bin_counts"]) == n
