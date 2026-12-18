"""Train and cross-validate Module 4's GDSC drug sensitivity prediction model."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.resistance.gdsc_model import train_and_cache_gdsc_model
from src.resistance.pipeline import load_module4_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and GroupKFold-validate GDSC ML model for Module 4.")
    parser.add_argument("--force", action="store_true", help="Retrain model even if cached pickle exists.")
    args = parser.parse_args()

    cfg = load_module4_config()
    t0 = time.perf_counter()
    bundle = train_and_cache_gdsc_model(REPO_ROOT, cfg, force_retrain=args.force)
    dt = time.perf_counter() - t0
    m = bundle.cv_metrics
    print(f"\n[OK] GDSC ML Model trained/loaded in {dt:.2f}s ({m['n_experiments']} rows, {m['n_drugs']} drugs, {m['n_cell_lines']} cell lines)")
    print(f"  CV Scheme: {m['cv_scheme']}")
    print(f"  LN_IC50 RMSE: Baseline={m['baseline_drug_mean_rmse']} -> ML Model={m['ml_model_rmse']} (delta={m['rmse_improvement']:+.4f})")
    print(f"  LN_IC50 R^2:  Baseline={m['baseline_drug_mean_r2']} -> ML Model={m['ml_model_r2']}")
    print(f"  Pearson r={m['ml_model_pearson_r']} | Spearman rho={m['ml_model_spearman_rho']}")
    print(f"  Sensitivity AUROC: Baseline={m['baseline_auroc']} -> ML Model={m['ml_model_sensitivity_auroc']} (lift={m['auroc_lift']:+.4f})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
