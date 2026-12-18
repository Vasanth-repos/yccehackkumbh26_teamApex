"""Prepare curated TCGA cohort & patient-grouped splits for MED-03 Module 3."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prediction.cohort_builder import build_eligible_cohort
from src.prediction.dataset_split import create_grouped_splits
from src.prediction.feature_validation import load_module3_config


def main() -> int:
    cfg = load_module3_config()
    eligible_df, excluded_df, manifest = build_eligible_cohort(REPO_ROOT, cfg, save_outputs=True)
    cohort_dir = REPO_ROOT / str(cfg["datasets"]["cohort_dir"])
    split_df, split_manifest = create_grouped_splits(
        eligible_df,
        seed=int(cfg["split"]["seed"]),
        group_col=str(cfg["split"]["group_column"]),
        save_path=cohort_dir / "split_manifest.json",
    )
    split_df.to_csv(cohort_dir / "eligible_cohort.tsv", sep="\t", index=False)

    print(f"\n[OK] Eligible cohort: {len(split_df)} unique patients | Excluded records: {len(excluded_df)}")
    print("  Split counts:", split_manifest["counts_by_split"])
    print("  Classes:")
    for cls, cnt in sorted(manifest["class_distribution"].items(), key=lambda t: -t[1]):
        print(f"    - {cls:<45} {cnt:>4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
