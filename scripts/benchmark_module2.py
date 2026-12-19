"""Run Module 2 controlled stress-test suite (Cases 1-15) and ablation benchmarks."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pathways.evaluation import run_ablation_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MED-03 Module 2 across Cases 1-15 & Baselines A-D.")
    parser.add_argument("--permutations", type=int, default=1000, help="Matched permutation count per case.")
    parser.add_argument("--seed", type=int, default=202612, help="Evaluation seed.")
    parser.add_argument("--output", default="outputs/module2/benchmark_report.json", help="Output JSON report path.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    report = run_ablation_benchmark(
        n_permutations=args.permutations,
        seed=args.seed,
        output_json=REPO_ROOT / args.output,
    )
    elapsed = time.perf_counter() - t0

    print("\n" + "=" * 92)
    print(f" MED-03 MODULE 2 — ABLATION & HIDDEN STRESS BENCHMARK (B={args.permutations}, {elapsed:.2f}s)")
    print("=" * 92)
    print(
        f" {'Method':<40} {'Hit@1':>6} {'Hit@3':>6} {'Rec@5':>6} {'MRR':>6} {'NegFPR':>7} {'Time(s)':>8} {'Mem(MB)':>8}"
    )
    print("-" * 92)
    for row in report["ablation_comparison"]:
        print(
            f" {row['method_name']:<40} "
            f"{row['hit_at_1']:>6.3f} {row['hit_at_3']:>6.3f} {row['recall_at_5']:>6.3f} "
            f"{row['mrr']:>6.3f} {row['negative_control_fpr']:>7.3f} "
            f"{row['mean_runtime_seconds']:>8.3f} {row['peak_memory_mb']:>8.2f}"
        )
    print("=" * 92)
    print(f" Report written to: {REPO_ROOT / args.output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
