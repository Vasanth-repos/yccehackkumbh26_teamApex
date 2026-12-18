"""CLI runner for MED-03 Module 4 (Clonal Resistance & Rotational Therapy Predictor)."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any, Dict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.resistance.pipeline import load_module4_config, run_module4


def _print_terminal_report(res: Any) -> None:
    print("\n" + "=" * 92)
    print(f" MED-03 MODULE 4 — CLONAL RESISTANCE & ROTATIONAL THERAPY | SAMPLE: {res.sample_id}")
    print("=" * 92)
    print(
        f" Status: {res.module_status.upper()} | Cancer Type: {res.cancer_type_used} | "
        f"MSI Status: {res.msi_status_used} | CIViC Matches: {len(res.civic_matches)}"
    )
    cv = res.gdsc_cv_metrics
    print(
        f" GDSC ML 5-Fold CV: RMSE={cv.get('ml_model_rmse')} (base={cv.get('baseline_drug_mean_rmse')}) | "
        f"r={cv.get('ml_model_pearson_r')} | Sens AUROC={cv.get('ml_model_sensitivity_auroc')} (base={cv.get('baseline_auroc')})"
    )
    print("-" * 92)
    print(" CLONAL RESISTANCE HIERARCHY SUMMARY (Trunk vs Branches)")
    print("-" * 92)
    for pr in res.clone_resistance_profiles:
        role = "TRUNK" if pr.is_trunk else "BRANCH"
        print(f"  [{pr.clone_id} | {role} | CCF={pr.mean_ccf}] {pr.risk_summary}")
    if res.monotherapy_baseline:
        m = res.monotherapy_baseline
        print("-" * 92)
        print(" MONOTHERAPY COMPARATOR vs PREDICTED ADAPTIVE ROTATIONAL THERAPY (12 Cycles)")
        print("-" * 92)
        print(
            f"  [MONO] {m.drugs[0]:<18} ({m.target_pathways[0]:<22}) | Final Burden={m.final_relative_burden:.3f} | Relapse-Free={m.relapse_free_cycles_projected} cyc"
        )
        print("-" * 92)
        print(f"  {'Rk':<3} {'Rotational Pair':<30} {'Final':>6} {'Gain%':>7} {'CR-Risk':>8} {'Conf':<22} {'Pathways'}")
        print("-" * 92)
        for p in res.rotational_plans[:6]:
            pair_s = f"{p.drugs[0]} <-> {p.drugs[1]}"[:29]
            gain_s = f"{p.relative_burden_reduction_vs_mono*100:+.1f}%"
            pw_s = f"{p.target_pathways[0][:14]} / {p.target_pathways[1][:14]}"
            print(
                f"  {p.rank:<3} {pair_s:<30} {p.final_relative_burden:>6.3f} {gain_s:>7} "
                f"{p.cross_resistance_risk:>8} {p.prediction_confidence:<22} {pw_s}"
            )
    if res.quality_warnings:
        print("-" * 92)
        for w in res.quality_warnings[:4]:
            print(f"  ! {w}")
    print("-" * 92)
    print(f" Note: {res.disclaimer}")
    print(f" Output Directory: {pathlib.Path(res.output_files.get('module4_result_json', '')).parent}")
    print(f" Runtime: {res.execution_time_seconds:.3f} s\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute MED-03 Module 4 resistance & rotational therapy predictor.")
    parser.add_argument("--input", help="Raw .maf / .vcf file (runs Module 3 automatically if --module3-dir absent).")
    parser.add_argument("--seg-file", help="Optional .seg copy number file.")
    parser.add_argument("--module1-dir", help="Optional Module 1 output directory.")
    parser.add_argument("--module2-dir", help="Optional Module 2 output directory.")
    parser.add_argument("--module3-dir", help="Optional Module 3 output directory.")
    parser.add_argument("--cancer-type", help="TCGA cancer label (e.g. LUAD, COADREAD, BRCA).")
    parser.add_argument("--msi-status", help="MSI status (MSI-H or MSS/MSI-L).")
    parser.add_argument("--tumor-purity", type=float, help="Optional tumor purity.")
    parser.add_argument("--genome-build", help="Genome build override.")
    parser.add_argument("--sample-id", help="Sample ID.")
    parser.add_argument("--config", help="Optional module4.yaml path.")
    parser.add_argument("--output-dir", default="outputs/module4/latest_run", help="Output directory.")
    args = parser.parse_args()

    if not any([args.input, args.module3_dir]):
        parser.error("Provide at least --module3-dir or --input.")

    cfg = load_module4_config(args.config)
    meta: Dict[str, Any] = {}
    if args.tumor_purity is not None:
        meta["tumor_purity"] = args.tumor_purity
    if args.genome_build:
        meta["genome_build"] = args.genome_build
    if args.sample_id:
        meta["sample_id"] = args.sample_id

    res = run_module4(
        input_path=args.input,
        seg_file=args.seg_file,
        module1_dir=args.module1_dir,
        module2_dir=args.module2_dir,
        module3_dir=args.module3_dir,
        metadata=meta,
        cancer_type=args.cancer_type,
        msi_status=args.msi_status,
        config=cfg,
        output_dir=args.output_dir,
    )
    _print_terminal_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
