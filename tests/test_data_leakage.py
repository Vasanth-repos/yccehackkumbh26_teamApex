"""Strict patient-grouped splitting and anti-leakage tests."""

from __future__ import annotations

import pathlib

import pandas as pd
import pytest

from src.prediction.dataset_split import create_grouped_splits
from src.prediction.feature_validation import validate_no_leakage_columns


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_grouped_split_zero_patient_overlap_and_stratification():
    rows = []
    for cls_idx, cls_name in enumerate(("SubtypeA", "SubtypeB", "SubtypeC")):
        for p in range(21):
            pid = f"TCGA-{cls_idx:02d}-{p:04d}"
            rows.append({"patient_id": pid, "sample_id": f"{pid}-01A", "subtype_label": cls_name})
    df = pd.DataFrame(rows)

    split_df, manifest = create_grouped_splits(df, seed=42)
    assert manifest["patient_overlap_verified_zero"] is True

    tr = set(split_df[split_df["split"] == "train"]["patient_id"])
    dv = set(split_df[split_df["split"] == "dev"]["patient_id"])
    te = set(split_df[split_df["split"] == "test"]["patient_id"])
    assert len(tr & dv) == 0
    assert len(tr & te) == 0
    assert len(dv & te) == 0
    assert set(split_df[split_df["split"] == "test"]["subtype_label"]) == {"SubtypeA", "SubtypeB", "SubtypeC"}


def test_saved_split_manifest_has_zero_patient_leakage():
    cohort_tsv = _REPO_ROOT / "artifacts" / "module3" / "cohort" / "eligible_cohort.tsv"
    df = pd.read_csv(cohort_tsv, sep="\t")
    tr = set(df[df["split"] == "train"]["patient_id"])
    dv = set(df[df["split"] == "dev"]["patient_id"])
    te = set(df[df["split"] == "test"]["patient_id"])
    assert tr and dv and te
    assert not (tr & dv) and not (tr & te) and not (dv & te)


def test_forbidden_leakage_columns_rejected():
    with pytest.raises(ValueError, match="Forbidden leakage column"):
        validate_no_leakage_columns(["SBS1_exposure", "patient_id"])
    with pytest.raises(ValueError, match="Forbidden leakage column"):
        validate_no_leakage_columns(["R-HSA-73894_net", "tcga_project"])
    with pytest.raises(ValueError, match="Forbidden leakage column"):
        validate_no_leakage_columns(["subtype_label"])
