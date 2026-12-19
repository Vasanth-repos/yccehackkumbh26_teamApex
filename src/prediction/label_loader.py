"""Curated cancer histological subtype label resolution & validation (Task 4)."""

from __future__ import annotations

import pathlib
from typing import Dict, List, Optional, Tuple

import pandas as pd

_AMBIGUOUS_TOKENS = {
    "[not available]",
    "[discrepancy]",
    "[not applicable]",
    "[unknown]",
    "other, specify",
    "mixed histology (please specify)",
    "mixed serous and endometrioid",
    "oligoastrocytoma",
    "nan",
    "",
}


def load_curated_cdr_labels(
    cdr_xlsx_path: pathlib.Path,
    allowed_classes: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load curated patient-level ``histological_type`` labels from ``TCGA-CDR-SupplementalTableS1.xlsx``.

    Returns ``(valid_labels_df, excluded_labels_df)`` keyed strictly by ``patient_id``
    (``bcr_patient_barcode``) without duplicate conflicting rows.
    """
    if not cdr_xlsx_path.exists():
        raise FileNotFoundError(f"TCGA-CDR metadata file not found: '{cdr_xlsx_path}'.")

    df = pd.read_excel(
        cdr_xlsx_path,
        sheet_name="TCGA-CDR",
        usecols=["bcr_patient_barcode", "type", "histological_type", "Redaction"],
    )
    allowed_set = set(allowed_classes) if allowed_classes else None

    valid_rows: List[Dict[str, str]] = []
    excl_rows: List[Dict[str, str]] = []
    seen_patients: Dict[str, str] = {}

    for _, row in df.iterrows():
        pid = str(row["bcr_patient_barcode"]).strip().upper()
        cancer_type = str(row["type"]).strip().upper() if pd.notna(row["type"]) else "UNKNOWN"
        raw_hist = str(row["histological_type"]).strip() if pd.notna(row["histological_type"]) else ""
        redaction = str(row["Redaction"]).strip() if pd.notna(row["Redaction"]) else ""

        if redaction and redaction.lower() not in {"nan", "none", ""}:
            excl_rows.append({"patient_id": pid, "cancer_type": cancer_type, "raw_label": raw_hist, "reason": f"redacted:{redaction}"})
            continue

        if raw_hist.lower() in _AMBIGUOUS_TOKENS:
            excl_rows.append({"patient_id": pid, "cancer_type": cancer_type, "raw_label": raw_hist, "reason": "missing_or_ambiguous_histological_type"})
            continue

        if allowed_set is not None and raw_hist not in allowed_set:
            excl_rows.append({"patient_id": pid, "cancer_type": cancer_type, "raw_label": raw_hist, "reason": "excluded_unsupported_or_low_n_class"})
            continue

        if pid in seen_patients:
            if seen_patients[pid] != raw_hist:
                excl_rows.append({"patient_id": pid, "cancer_type": cancer_type, "raw_label": raw_hist, "reason": "conflicting_duplicate_patient_label"})
            continue

        seen_patients[pid] = raw_hist
        valid_rows.append({
            "patient_id": pid,
            "tcga_project": cancer_type,
            "subtype_label": raw_hist,
            "label_source": "TCGA-CDR-SupplementalTableS1.xlsx::histological_type",
        })

    return pd.DataFrame(valid_rows), pd.DataFrame(excl_rows)
