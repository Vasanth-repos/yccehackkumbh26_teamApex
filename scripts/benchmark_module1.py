"""Run held-out synthetic Benchmarks A and B for Module 1 and save evaluation JSON."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.signatures.evaluation import (
    run_benchmark_a_matrix,
    run_benchmark_b_end_to_end,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Module 1 held-out synthetic benchmarks.")
    parser.add_argument(
        "--output",
        default="outputs/module1/benchmark_report.json",
        help="Path to write JSON benchmark report.",
    )
    parser.add_argument(
        "--skip-spa",
        action="store_true",
        help="Skip SigProfilerAssignment comparison.",
    )
    parser.add_argument(
        "--skip-e2e",
        action="store_true",
        help="Skip Benchmark B end-to-end VCF benchmark.",
    )
    args = parser.parse_args()

    bench_a = run_benchmark_a_matrix(compare_with_spa=not args.skip_spa)
    bench_b = (
        {"benchmark_name": "Benchmark B (End-to-End VCF Pipeline)", "status": "skipped_by_flag"}
        if args.skip_e2e
        else run_benchmark_b_end_to_end(compare_with_spa=not args.skip_spa)
    )

    report = {
        "benchmark_a": bench_a,
        "benchmark_b": bench_b,
    }
    out_path = pathlib.Path(args.output)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Benchmark A (Matrix-Level) ===")
    print(json.dumps({k: v for k, v in bench_a.items() if k != "records"}, indent=2))
    print("=== Benchmark B (End-to-End VCF) ===")
    print(json.dumps({k: v for k, v in bench_b.items() if k != "records"}, indent=2))
    print(f"Full benchmark report written to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
