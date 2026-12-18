"""Build real Module 1 + Module 2 + Baseline features.parquet for Module 3 cohort."""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prediction.feature_builder import extract_cohort_features
from src.prediction.feature_validation import load_module3_config


def main() -> int:
    cfg = load_module3_config()
    cohort_tsv = REPO_ROOT / str(cfg["datasets"]["cohort_dir"]) / "eligible_cohort.tsv"
    if not cohort_tsv.exists():
        raise FileNotFoundError("Run scripts/prepare_training_cohort.py first.")
    cohort_df = pd.read_csv(cohort_tsv, sep="\t")
    full_df, q_report = extract_cohort_features(REPO_ROOT, cohort_df, cfg)
    print("\n[OK] Extracted genuine Module 1 + Module 2 features:")
    print(f"  Samples: {q_report['n_samples']} | Shape: {full_df.shape}")
    print(f"  Signature features: {q_report['n_signature_features']} | Pathway features: {q_report['n_pathway_features']}")
    print(f"  SBS evaluable: {q_report['sbs_supported_or_conditional']}/{q_report['n_samples']} | ID evaluable: {q_report['id_supported_or_conditional']}/{q_report['n_samples']}")
    print(f"  Mean M2 mapping coverage: {q_report['mean_gene_mapping_coverage']:.2%}")
    print(f"  Runtime: {q_report['extraction_runtime_seconds']:.2f} s\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
