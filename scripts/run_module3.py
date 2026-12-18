"""CLI runner for frozen V5 Module 3 subtype prediction."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any, Dict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prediction.pipeline import run_module3


def _print_report(res: Any) -> None:
    print("\n" + "=" * 88)
    print(f" MED-03 MODULE 3 — FROZEN CANCER SUBTYPE PREDICTION | SAMPLE: {res.sample_id}")
    print("=" * 88)
    print(
        f" Status: {res.prediction_status} | Confidence: {res.confidence_level} | "
        f"Predicted Subtype: {res.predicted_subtype or 'ABSTAINED'}"
    )
    g = res.ood_diagnostics
    print(
        f" OOD Gate: in_dist={g.is_in_distribution} | max_p={g.max_calibrated_probability} | "
        f"entropy={g.prediction_entropy} | dist_z={g.feature_distance_z} | "
        f"SBS={g.sbs_mutation_count}, ID={g.id_mutation_count}, M2cov={g.pathway_gene_coverage:.1%}"
    )
    if res.calibrated_probabilities:
        print("-" * 88)
        print(" Top Ranked Calibrated Subtype Probabilities (Research Model Outputs):")
        for e in res.calibrated_probabilities[:5]:
            print(f"   #{e.rank:<2} {e.subtype:<44} prob={e.probability:.4f} (raw={e.raw_score:.4f})")
    print("-" * 88)
    print(f" Explanation: {res.explanation_summary}")
    print(f" Output Dir: {pathlib.Path(res.output_files.get('module3_result_json', '')).parent} | Runtime: {res.execution_time_seconds:.2f} s\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute frozen V5 Module 3 subtype inference.")
    parser.add_argument("--input", help="Unseen .maf or .vcf file (auto-runs Module 1 & Module 2).")
    parser.add_argument("--module1-dir", help="Precomputed Module 1 job directory.")
    parser.add_argument("--module2-dir", help="Precomputed Module 2 job directory.")
    parser.add_argument("--genome-build", default="GRCh37")
    parser.add_argument("--assay-type", default="WES")
    parser.add_argument("--sample-id", help="Optional sample ID.")
    parser.add_argument("--output-dir", default="outputs/module3/latest_run")
    args = parser.parse_args()

    if not args.input and not (args.module1_dir and args.module2_dir):
        parser.error("Provide --input OR both --module1-dir and --module2-dir.")

    meta: Dict[str, Any] = {"genome_build": args.genome_build, "assay_type": args.assay_type}
    if args.sample_id:
        meta["sample_id"] = args.sample_id

    res = run_module3(
        module1_result=args.module1_dir,
        module2_result=args.module2_dir,
        metadata=meta,
        input_path=args.input,
        output_dir=args.output_dir,
    )
    _print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
