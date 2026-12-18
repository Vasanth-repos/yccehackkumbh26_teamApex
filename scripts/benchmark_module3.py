"""Execute the 10-case Module 3 clonal evolution & scientific trap benchmark."""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clones.evaluation import run_module3_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MED-03 Module 3 evolutionary reconstruction & traps.")
    parser.add_argument("--seed", type=int, default=202630)
    parser.add_argument("--output", default="outputs/module3/benchmark_report.json")
    args = parser.parse_args()

    rpt = run_module3_benchmark(seed=args.seed, output_json=REPO_ROOT / args.output)
    print("\n" + "=" * 92)
    print(f" MED-03 MODULE 3 — CLONAL EVOLUTION & TRAP BENCHMARK ({rpt['cases_passed']}/{rpt['total_cases']} PASSED, MAE={rpt['mean_clone_ccf_mae']})")
    print("=" * 92)
    for c in rpt["cases"]:
        status = "PASS" if c["passed"] else "FAIL"
        print(f" [{status}] {c['case_id']:<34} | clones={c['n_clones']} trees={c['n_valid_candidate_trees']} | {c['detail']}")
    print("=" * 92)
    print(f" Report written to: {REPO_ROOT / args.output}\n")
    return 0 if rpt["cases_passed"] == rpt["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
