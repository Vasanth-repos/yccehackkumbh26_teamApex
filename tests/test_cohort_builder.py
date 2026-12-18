"""Unit tests for TCGA cohort harmonization and label curation."""

from __future__ import annotations

import pathlib

import pandas as pd

from src.prediction.feature_validation import load_module3_config
from src.prediction.label_loader import load_curated_cdr_labels


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_cdr_curated_label_loading_filters_ambiguous_and_redacted():
    cfg = load_module3_config()
    allowed = list(cfg["target"]["classes"])
    cdr_path = _REPO_ROOT / cfg["datasets"]["tcga_cdr_xlsx"]

    valid_df, excl_df = load_curated_cdr_labels(cdr_path, allowed_classes=allowed)
    assert len(valid_df) > 3000
    assert valid_df["patient_id"].is_unique
    assert set(valid_df["subtype_label"]).issubset(set(allowed))
    assert not excl_df.empty
    assert "missing_or_ambiguous_histological_type" in set(excl_df["reason"])


def test_prepared_cohort_manifest_and_unique_patients():
    cohort_tsv = _REPO_ROOT / "artifacts" / "module3" / "cohort" / "eligible_cohort.tsv"
    df = pd.read_csv(cohort_tsv, sep="\t")
    assert len(df) == 3222
    assert df["patient_id"].is_unique
    assert df["sample_id"].is_unique
    assert (df["mutation_count"] >= 30).all()
    assert set(df["genome_build"].unique()) == {"GRCh37"}
