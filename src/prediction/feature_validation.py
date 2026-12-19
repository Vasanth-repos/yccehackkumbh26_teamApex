"""Feature schema validation, zero-vs-missing separation, and leakage checks (Tasks 6, 9)."""

from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DEFAULT_M3_CONFIG = _REPO_ROOT / "configs" / "module3.yaml"

_FORBIDDEN_IDENTIFIER_SUBSTRINGS = (
    "patient_id",
    "sample_id",
    "barcode",
    "subtype_label",
    "tcga_project",
    "histological_type",
    "vital_status",
    "os.time",
    "pfi",
    "dss",
    "split",
)


def load_module3_config(config_path: Optional[str | pathlib.Path] = None) -> Dict[str, Any]:
    """Load frozen V5 Module 3 configuration YAML."""
    path = pathlib.Path(config_path) if config_path else _DEFAULT_M3_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Module 3 config file not found: '{path}'.")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def compute_feature_schema_sha256(feature_names: List[str]) -> str:
    """Compute canonical SHA-256 checksum over exact ordered feature names."""
    return hashlib.sha256("\n".join(feature_names).encode("utf-8")).hexdigest()


def validate_no_leakage_columns(feature_names: List[str]) -> None:
    """Reject any identifier, outcome, or target-encoding column in ``X``."""
    for name in feature_names:
        low = name.strip().lower()
        for bad in _FORBIDDEN_IDENTIFIER_SUBSTRINGS:
            if bad == low or low.startswith(f"{bad}_") or f"_{bad}" in low:
                raise ValueError(f"Forbidden leakage column detected in feature matrix: '{name}'.")


def validate_feature_matrix(
    df_features: pd.DataFrame,
    expected_feature_names: List[str],
    expected_schema_sha256: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Validate fixed column ordering, numeric finiteness (preserving NaN as unavailable), and schema hash."""
    validate_no_leakage_columns(expected_feature_names)
    missing_cols = [c for c in expected_feature_names if c not in df_features.columns]
    if missing_cols:
        raise ValueError(f"Feature validation failed: missing {len(missing_cols)} required column(s): {missing_cols[:5]}")

    actual_sha = compute_feature_schema_sha256(expected_feature_names)
    if expected_schema_sha256 and actual_sha != expected_schema_sha256:
        raise ValueError(
            f"Feature schema checksum mismatch: expected {expected_schema_sha256}, got {actual_sha}."
        )

    mat = df_features[expected_feature_names].to_numpy(dtype=np.float32)
    if np.any(np.isinf(mat)):
        raise ValueError("Feature matrix contains +/-Inf values.")

    nan_fraction = float(np.mean(np.isnan(mat))) if mat.size else 1.0
    zero_fraction = float(np.mean(mat == 0.0)) if mat.size else 0.0
    report = {
        "n_rows": int(mat.shape[0]),
        "n_features": int(mat.shape[1]),
        "feature_schema_sha256": actual_sha,
        "missing_nan_fraction": round(nan_fraction, 6),
        "exact_zero_fraction": round(zero_fraction, 6),
    }
    return mat, report


def save_feature_schema(
    path: pathlib.Path,
    feature_names: List[str],
    sig_names: List[str],
    pathway_names: List[str],
    reference_versions: Dict[str, Any],
) -> str:
    """Persist frozen ordered feature schema JSON with checksum."""
    sha = compute_feature_schema_sha256(feature_names)
    payload = {
        "feature_schema_sha256": sha,
        "total_features": len(feature_names),
        "n_signature_features": len(sig_names),
        "n_pathway_features": len(pathway_names),
        "signature_feature_names": sig_names,
        "pathway_feature_names": pathway_names,
        "all_feature_names": feature_names,
        "reference_versions": reference_versions,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return sha
