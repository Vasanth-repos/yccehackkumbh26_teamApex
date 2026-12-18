"""Run Module 4 GDSC CV validation & clonal-tree resistance/rotation benchmark."""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.resistance.evaluation import run_module4_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MED-03 Module 4 GDSC ML & rotational therapy.")
    parser.add_argument("--output", default="outputs/module4/benchmark_report.json")
    args = parser.parse_args()

    rpt = run_module4_benchmark(output_json=REPO_ROOT / args.output)
    cv = rpt["gdsc_cv_metrics"]
    print("\n" + "=" * 92)
    print(f" MED-03 MODULE 4 — RESISTANCE & ROTATIONAL THERAPY BENCHMARK ({rpt['cases_passed']}/{rpt['total_cases']} PASSED)")
    print("=" * 92)
    print(
        f" GDSC 5-Fold GroupKFold: RMSE {cv['baseline_drug_mean_rmse']} -> {cv['ml_model_rmse']} (delta={cv['rmse_improvement']:+.4f}) | "
        f"AUROC {cv['baseline_auroc']} -> {cv['ml_model_sensitivity_auroc']} (lift={cv['auroc_lift']:+.4f})"
    )
    print("-" * 92)
    for c in rpt["cases"]:
        st = "PASS" if c["passed"] else "FAIL"
        print(f" [{st}] {c['case_id']:<38} | {c['detail']}")
    print("=" * 92)
    print(f" Report written to: {REPO_ROOT / args.output}\n")
    return 0 if rpt["cases_passed"] == rpt["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
