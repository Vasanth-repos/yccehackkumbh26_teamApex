"""TCGA MC3 cohort quality harmonization and patient-level deduplication (Task 5)."""

from __future__ import annotations

import gzip
import json
import pathlib
from collections import Counter
from typing import Any, Dict, List, Tuple

import pandas as pd

from src.prediction.label_loader import load_curated_cdr_labels


def build_eligible_cohort(
    repo_root: pathlib.Path,
    cfg: Dict[str, Any],
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Harmonize MC3 barcodes, TCGA quality annotations, and curated CDR labels."""
    ds_cfg = cfg.get("datasets", {})
    tgt_cfg = cfg.get("target", {})
    mc3_path = repo_root / str(ds_cfg.get("mc3_maf", "mc3.v0.2.8.PUBLIC.maf.gz"))
    cdr_path = repo_root / str(ds_cfg.get("tcga_cdr_xlsx", "TCGA-CDR-SupplementalTableS1.xlsx"))
    qual_path = repo_root / str(ds_cfg.get("quality_annotations_tsv", "merged_sample_quality_annotations.tsv"))
    cohort_dir = repo_root / str(ds_cfg.get("cohort_dir", "artifacts/module3/cohort"))

    if not mc3_path.exists():
        raise FileNotFoundError(f"MC3 MAF not found: '{mc3_path}'.")
    if not qual_path.exists():
        raise FileNotFoundError(f"Quality table not found: '{qual_path}'.")

    allowed_classes = list(tgt_cfg.get("classes", []))
    min_muts = int(tgt_cfg.get("min_mutations_per_patient", 30))

    labels_df, label_excl_df = load_curated_cdr_labels(cdr_path, allowed_classes=allowed_classes)
    label_map = labels_df.set_index("patient_id").to_dict("index")

    qual_df = pd.read_csv(qual_path, sep="\t", usecols=["aliquot_barcode", "patient_barcode", "Do_not_use"], low_memory=False)
    bad_aliquots = set(qual_df[qual_df["Do_not_use"] == True]["aliquot_barcode"].dropna().astype(str).str.strip().str.upper())

    # Single fast streaming pass over MC3 to count per-sample somatic mutations & genome build check
    sb_counts: Counter[str] = Counter()
    builds: Counter[str] = Counter()
    with gzip.open(mc3_path, "rt", encoding="utf-8", errors="replace") as fh:
        hdr = fh.readline().rstrip("\n").split("\t")
        idx_sb = hdr.index("Tumor_Sample_Barcode")
        idx_bld = hdr.index("NCBI_Build")
        for line in fh:
            parts = line.split("\t", max(idx_sb, idx_bld) + 2)
            sb = parts[idx_sb].strip().upper()
            sb_counts[sb] += 1
            if len(builds) < 50000:
                builds[parts[idx_bld].strip()] += 1

    excluded_records: List[Dict[str, Any]] = []
    for _, er in label_excl_df.iterrows():
        excluded_records.append({
            "sample_id": "",
            "patient_id": er["patient_id"],
            "mutation_count": 0,
            "reason": er["reason"],
        })

    # Match MC3 samples -> QC -> CDR labels -> group/deduplicate by patient_id
    candidates_by_patient: Dict[str, List[Dict[str, Any]]] = {}
    for sb, cnt in sb_counts.items():
        pid = sb[:12]
        if sb in bad_aliquots:
            excluded_records.append({"sample_id": sb, "patient_id": pid, "mutation_count": cnt, "reason": "quality_do_not_use_true"})
            continue
        if pid not in label_map:
            excluded_records.append({"sample_id": sb, "patient_id": pid, "mutation_count": cnt, "reason": "no_eligible_curated_label"})
            continue
        if cnt < min_muts:
            excluded_records.append({"sample_id": sb, "patient_id": pid, "mutation_count": cnt, "reason": f"below_min_mutations_{min_muts}"})
            continue
        info = label_map[pid]
        candidates_by_patient.setdefault(pid, []).append({
            "sample_id": sb,
            "patient_id": pid,
            "subtype_label": info["subtype_label"],
            "tcga_project": info["tcga_project"],
            "label_source": info["label_source"],
            "mutation_count": int(cnt),
            "genome_build": "GRCh37",
            "assay_type": "WES",
        })

    eligible_rows: List[Dict[str, Any]] = []
    duplicate_samples_dropped = 0
    for pid in sorted(candidates_by_patient):
        plist = sorted(candidates_by_patient[pid], key=lambda d: (-d["mutation_count"], d["sample_id"]))
        eligible_rows.append(plist[0])
        for dup in plist[1:]:
            duplicate_samples_dropped += 1
            excluded_records.append({
                "sample_id": dup["sample_id"],
                "patient_id": pid,
                "mutation_count": dup["mutation_count"],
                "reason": "duplicate_patient_aliquot_kept_highest_burden",
            })

    eligible_df = pd.DataFrame(eligible_rows)
    excluded_df = pd.DataFrame(excluded_records)

    class_counts = eligible_df["subtype_label"].value_counts().to_dict() if not eligible_df.empty else {}
    manifest: Dict[str, Any] = {
        "target_name": tgt_cfg.get("name"),
        "label_source": tgt_cfg.get("label_source"),
        "total_mc3_barcodes_scanned": len(sb_counts),
        "mc3_declared_builds_sample": dict(builds),
        "min_mutations_per_patient": min_muts,
        "eligible_patient_count": len(eligible_df),
        "unique_patient_count": int(eligible_df["patient_id"].nunique()) if not eligible_df.empty else 0,
        "duplicate_patient_samples_removed": duplicate_samples_dropped,
        "excluded_record_count": len(excluded_df),
        "class_distribution": class_counts,
        "exclusion_reason_counts": excluded_df["reason"].value_counts().to_dict() if not excluded_df.empty else {},
    }

    if save_outputs:
        cohort_dir.mkdir(parents=True, exist_ok=True)
        eligible_df.to_csv(cohort_dir / "eligible_cohort.tsv", sep="\t", index=False)
        excluded_df.to_csv(cohort_dir / "excluded_samples.tsv", sep="\t", index=False)
        (cohort_dir / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return eligible_df, excluded_df, manifest
