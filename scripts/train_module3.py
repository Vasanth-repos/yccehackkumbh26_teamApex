"""Train, calibrate, freeze, and plot V5 Module 3 XGBoost Subtype Prediction model."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.prediction.feature_validation import load_module3_config
from src.prediction.training import run_training_and_freeze
from src.prediction.visualization import generate_training_evaluation_plots


def main() -> int:
    cfg = load_module3_config()
    out = run_training_and_freeze(REPO_ROOT, cfg)
    rpt = out["eval_report"]
    plot_dir = REPO_ROOT / str(cfg["output"]["base_dir"]) / "evaluation_plots"
    plot_files = generate_training_evaluation_plots(out, plot_dir)

    ab = rpt["heldout_test_ablation"]
    lift_a = rpt["predictive_lift"]["vs_baseline_a_logreg"]
    lift_b = rpt["predictive_lift"]["vs_baseline_b_xgb"]
    cal = rpt["calibration_dev_summary"]

    print("\n" + "=" * 92)
    print(f" MED-03 V5 MODULE 3 — HELD-OUT TEST EVALUATION (N_test={ab['MODEL_E_Combined_Calibrated']['n_samples']}, {rpt['training_runtime_seconds']:.2f}s)")
    print("=" * 92)
    print(f" {'Model':<36} {'AUROC':>8} {'MacF1':>8} {'BalAcc':>8} {'LogLoss':>8} {'ECE':>8} {'Cov':>7}")
    print("-" * 92)
    for lbl, key in (
        ("Model A: Top-10 Oncogene LogReg", "MODEL_A_Top10_LogReg"),
        ("Model B: Top-10 Oncogene XGB", "MODEL_B_Top10_XGBoost"),
        ("Model C: M1 Signatures Only", "MODEL_C_M1_Signatures_Only"),
        ("Model D: M2 Pathways Only", "MODEL_D_M2_Pathways_Only"),
        ("Model E: Combined M1+M2 (Raw)", "MODEL_E_Combined_Uncalibrated"),
        ("Model E: Combined M1+M2 (Calib)", "MODEL_E_Combined_Calibrated"),
        ("Model E: Selective (In-Dist)", "MODEL_E_Selective_Supported"),
    ):
        m = ab[key]
        print(
            f" {lbl:<36} {m['macro_ovr_auroc']:>8.4f} {m['macro_f1']:>8.4f} "
            f"{m['balanced_accuracy']:>8.4f} {m['mlogloss']:>8.4f} {m['ece']:>8.4f} {m['coverage']:>7.2%}"
        )
    print("-" * 92)
    print(f" Predictive Lift vs Top-10 LogReg: {lift_a['auroc_lift']:+.4f} (95% CI {lift_a['auroc_lift_ci95']})")
    print(f" Predictive Lift vs Top-10 XGB:    {lift_b['auroc_lift']:+.4f} (95% CI {lift_b['auroc_lift_ci95']})")
    print(f" Dev Temperature Calibration: T={cal['temperature']} | Dev ECE {cal['dev_uncalibrated_ece']} -> {cal['dev_calibrated_ece']}")
    print(f" Test OOD Gate Counts: {rpt['test_ood_gate_counts']}")
    print(f" Plots Generated: {len(plot_files)} files under {plot_dir}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
