"""Feature schema determinism, NaN-vs-zero preservation, and infinity checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.prediction.feature_validation import (
    compute_feature_schema_sha256,
    validate_feature_matrix,
)


def test_feature_schema_checksum_order_sensitive():
    f1 = ["SBS1_exposure", "SBS3_exposure", "R-HSA-73894_net"]
    f2 = ["SBS3_exposure", "SBS1_exposure", "R-HSA-73894_net"]
    assert compute_feature_schema_sha256(f1) == compute_feature_schema_sha256(list(f1))
    assert compute_feature_schema_sha256(f1) != compute_feature_schema_sha256(f2)


def test_validate_feature_matrix_preserves_nan_vs_zero_and_rejects_inf():
    cols = ["SBS1_exposure", "R-HSA-73894_net"]
    sha = compute_feature_schema_sha256(cols)
    df = pd.DataFrame({
        "R-HSA-73894_net": [0.0, np.nan],
        "SBS1_exposure": [0.5, 0.0],
    })
    mat, report = validate_feature_matrix(df, cols, expected_schema_sha256=sha)
    assert mat.shape == (2, 2)
    assert mat[0, 0] == pytest.approx(0.5)
    assert mat[0, 1] == pytest.approx(0.0)
    assert np.isnan(mat[1, 1])
    assert report["missing_nan_fraction"] == pytest.approx(0.25)

    with pytest.raises(ValueError, match="checksum mismatch"):
        validate_feature_matrix(df, cols, expected_schema_sha256="0" * 64)

    df_inf = pd.DataFrame({"SBS1_exposure": [np.inf], "R-HSA-73894_net": [0.1]})
    with pytest.raises(ValueError, match="Inf"):
        validate_feature_matrix(df_inf, cols)
