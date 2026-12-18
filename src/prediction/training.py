"""End-to-end Module 3 training, ablations A-E, calibration, OOD freezing & test evaluation."""

from __future__ import annotations

import hashlib
import json
import pathlib
import pickle
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.pathways.reactome_loader import load_reactome_reference
from src.prediction.baseline import train_top10_baselines
from src.prediction.calibration import apply_temperature_scaling, fit_temperature_scaler_on_dev
from src.prediction.evaluation import evaluate_multiclass_predictions, paired_bootstrap_auroc_lift
from src.prediction.explainability import compute_global_feature_importance
from src.prediction.feature_validation import compute_feature_schema_sha256, validate_feature_matrix
from src.prediction.ood_detection import evaluate_ood_and_gate, fit_ood_reference
from src.prediction.xgboost_model import fit_train_only_feature_selector, train_tuned_xgboost


def run_training_and_freeze(
    repo_root: pathlib.Path,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Train Models A-E, calibrate on dev, freeze all artifacts, and evaluate once on held-out test."""
    t0 = time.perf_counter()
    ds_cfg = cfg.get("datasets", {})
    art_dir = repo_root / str(ds_cfg.get("artifacts_dir", "artifacts/module3"))
    feat_dir = art_dir / "features"
    frozen_dir = art_dir / "frozen"
    frozen_dir.mkdir(parents=True, exist_ok=True)

    full_df = pd.read_parquet(feat_dir / "features.parquet")
    schema_meta = json.loads((feat_dir / "feature_schema.json").read_text(encoding="utf-8"))
    cohort_manifest = json.loads((repo_root / str(ds_cfg.get("cohort_dir", "artifacts/module3/cohort")) / "cohort_manifest.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((repo_root / str(ds_cfg.get("cohort_dir", "artifacts/module3/cohort")) / "split_manifest.json").read_text(encoding="utf-8"))

    # Label encoder fixed deterministically
    le = LabelEncoder()
    le.fit(sorted(cfg["target"]["classes"]))
    class_names = [str(c) for c in le.classes_]
    n_classes = len(class_names)

    train_mask = full_df["split"] == "train"
    dev_mask = full_df["split"] == "dev"
    test_mask = full_df["split"] == "test"

    y_all = le.transform(full_df["subtype_label"].astype(str).to_numpy())
    y_train, y_dev, y_test = y_all[train_mask], y_all[dev_mask], y_all[test_mask]

    # Top-10 Oncogene features
    top10_cols = [f"top10_{g}" for g in cfg["top10_oncogenes"]["genes"]]
    x10_all = full_df[top10_cols].to_numpy(dtype=np.float32)
    x10_tr, x10_dv, x10_te = x10_all[train_mask], x10_all[dev_mask], x10_all[test_mask]

    # Validate full M1+M2 schema
    all_m1_m2_cols = list(schema_meta["all_feature_names"])
    sig_cols = list(schema_meta["signature_feature_names"])
    pw_cols = list(schema_meta["pathway_feature_names"])
    x_all, _ = validate_feature_matrix(full_df, all_m1_m2_cols, schema_meta["feature_schema_sha256"])
    x_tr, x_dv, x_te = x_all[train_mask], x_all[dev_mask], x_all[test_mask]

    # Training-only variance + ANOVA F-score pathway selection (zero dev/test leakage!)
    f_cfg = cfg.get("features", {})
    sel_idx, sel_names, _ = fit_train_only_feature_selector(
        x_train=x_tr,
        y_train=y_train,
        feature_names=all_m1_m2_cols,
        sig_count=len(sig_cols),
        var_threshold=float(f_cfg.get("train_variance_threshold", 1e-10)),
        max_pathway_features=int(f_cfg.get("max_pathway_features_by_train_mi", 600)),
    )
    sel_sig_local = [i for i, fn in enumerate(sel_names) if fn.startswith("m1_")]
    sel_pw_local = [i for i, fn in enumerate(sel_names) if fn.startswith("m2_")]

    x_sel_tr = x_tr[:, sel_idx]
    x_sel_dv = x_dv[:, sel_idx]
    x_sel_te = x_te[:, sel_idx]

    seed = int(cfg.get("split", {}).get("seed", 42))
    xgb_cfg = cfg.get("xgboost", {})

    # --- Train Model A & B (Top-10 Oncogenes Baseline) ---
    base_lr, base_xgb, base_meta = train_top10_baselines(x10_tr, y_train, x10_dv, y_dev, n_classes=n_classes, seed=seed)

    # --- Train Model C (Module 1 Signatures Only) ---
    model_c, meta_c = train_tuned_xgboost(x_sel_tr[:, sel_sig_local], y_train, x_sel_dv[:, sel_sig_local], y_dev, n_classes, xgb_cfg)

    # --- Train Model D (Module 2 Pathways Only) ---
    model_d, meta_d = train_tuned_xgboost(x_sel_tr[:, sel_pw_local], y_train, x_sel_dv[:, sel_pw_local], y_dev, n_classes, xgb_cfg)

    # --- Train Model E (Combined M1 + M2 V5 Primary XGBoost Model) ---
    model_e, meta_e = train_tuned_xgboost(x_sel_tr, y_train, x_sel_dv, y_dev, n_classes, xgb_cfg)

    # --- Calibration on Dev Split Only ---
    dev_raw_probs_e = model_e.predict_proba(x_sel_dv)
    temp_e, cal_summary = fit_temperature_scaler_on_dev(dev_raw_probs_e, y_dev, n_classes=n_classes)

    # --- Fit OOD & Uncertainty Gate on Train Stats + Dev Quantiles ---
    dev_cal_probs_e = apply_temperature_scaling(dev_raw_probs_e, temp_e)
    ood_ref = fit_ood_reference(x_sel_tr, dev_cal_probs_e, x_sel_dv, cfg.get("ood_and_gating", {}))

    # --- Final Frozen Held-Out Test Evaluation (SINGLE PASS AFTER FREEZING) ---
    probs_te_a = base_lr.predict_proba(x10_te)
    probs_te_b = base_xgb.predict_proba(x10_te)
    probs_te_c = model_c.predict_proba(x_sel_te[:, sel_sig_local])
    probs_te_d = model_d.predict_proba(x_sel_te[:, sel_pw_local])
    probs_te_e_raw = model_e.predict_proba(x_sel_te)
    probs_te_e_cal = apply_temperature_scaling(probs_te_e_raw, temp_e)

    eval_a = evaluate_multiclass_predictions(y_test, probs_te_a, class_names)
    eval_b = evaluate_multiclass_predictions(y_test, probs_te_b, class_names)
    eval_c = evaluate_multiclass_predictions(y_test, probs_te_c, class_names)
    eval_d = evaluate_multiclass_predictions(y_test, probs_te_d, class_names)
    eval_e_raw = evaluate_multiclass_predictions(y_test, probs_te_e_raw, class_names)
    eval_e_cal = evaluate_multiclass_predictions(y_test, probs_te_e_cal, class_names)

    # Selective prediction & OOD evaluation on full held-out test set
    df_te_meta = full_df[test_mask].reset_index(drop=True)
    te_statuses: List[str] = []
    for i in range(len(df_te_meta)):
        row_m = df_te_meta.iloc[i]
        g_res = evaluate_ood_and_gate(
            x_sample=x_sel_te[i],
            calibrated_probs=probs_te_e_cal[i],
            ood_ref=ood_ref,
            sbs_mutation_count=int(row_m["sbs96_mutation_count"]),
            id_mutation_count=int(row_m["id83_mutation_count"]),
            gene_mapping_coverage=float(row_m["gene_mapping_coverage"]),
        )
        te_statuses.append(g_res.prediction_status)

    supported_mask = np.array([s in {"supported_prediction", "conditional_prediction"} for s in te_statuses], dtype=bool)
    eval_e_selective = evaluate_multiclass_predictions(y_test, probs_te_e_cal, class_names, prediction_mask=supported_mask)
    status_counts = {s: te_statuses.count(s) for s in sorted(set(te_statuses))}

    # Predictive Lift & Paired Bootstrap CI (Model E vs Baseline A and Baseline B)
    lift_vs_a = paired_bootstrap_auroc_lift(y_test, probs_te_a, probs_te_e_cal, n_classes=n_classes, n_resamples=300, seed=seed)
    lift_vs_b = paired_bootstrap_auroc_lift(y_test, probs_te_b, probs_te_e_cal, n_classes=n_classes, n_resamples=300, seed=seed)

    # Global Feature Importance (XGBoost Gain + Held-Out Permutation AUROC Drop)
    reactome_ref = load_reactome_reference(repo_root)
    pw_name_map = {pid: pinfo.pathway_name for pid, pinfo in reactome_ref.pathways.items()}
    explain_global = compute_global_feature_importance(
        model_e, sel_names, x_sel_te, y_test, pathway_name_map=pw_name_map, top_k=30, seed=seed
    )

    # --- Serialize ALL Frozen Artifacts (Zero Training Data Dependency for Inference!) ---
    model_e.save_model(frozen_dir / "xgboost_subtype_model.json")
    (frozen_dir / "label_encoder.json").write_text(json.dumps({"classes": class_names}, indent=2), encoding="utf-8")

    selected_sha = compute_feature_schema_sha256(sel_names)
    frozen_preproc = {
        "schema_version": cfg["schema_version"],
        "full_feature_schema_sha256": schema_meta["feature_schema_sha256"],
        "selected_feature_schema_sha256": selected_sha,
        "full_feature_names": all_m1_m2_cols,
        "selected_indices": sel_idx,
        "selected_feature_names": sel_names,
        "n_selected_signatures": len(sel_sig_local),
        "n_selected_pathways": len(sel_pw_local),
        "top10_oncogenes": cfg["top10_oncogenes"]["genes"],
        "pathway_name_map": {
            fn.split("_")[2]: pw_name_map.get(fn.split("_")[2], fn)
            for fn in sel_names if fn.startswith("m2_pw_") and len(fn.split("_")) >= 4
        },
        "reference_versions": schema_meta["reference_versions"],
    }
    (frozen_dir / "preprocessing_config.json").write_text(json.dumps(frozen_preproc, indent=2), encoding="utf-8")
    (frozen_dir / "feature_schema.json").write_text((feat_dir / "feature_schema.json").read_text(encoding="utf-8"), encoding="utf-8")
    (frozen_dir / "calibration.json").write_text(json.dumps(cal_summary, indent=2), encoding="utf-8")

    with open(frozen_dir / "ood_reference.pkl", "wb") as fh:
        pickle.dump(ood_ref, fh, protocol=pickle.HIGHEST_PROTOCOL)
    (frozen_dir / "ood_thresholds.json").write_text(
        json.dumps({
            "max_distance_z_ood": ood_ref.max_distance_z_ood,
            "max_entropy_ood": ood_ref.max_entropy_ood,
            "min_confidence_conditional": ood_ref.min_confidence_conditional,
            "min_confidence_supported": ood_ref.min_confidence_supported,
            "min_sbs_supported": ood_ref.min_sbs_supported,
            "min_sbs_insufficient": ood_ref.min_sbs_insufficient,
            "min_gene_coverage": ood_ref.min_gene_coverage,
            "max_missing_fraction": ood_ref.max_missing_fraction,
        }, indent=2),
        encoding="utf-8",
    )
    with open(frozen_dir / "baseline_models.pkl", "wb") as fh:
        pickle.dump({"model_a_logreg": base_lr, "model_b_xgb": base_xgb, "top10_cols": top10_cols}, fh, protocol=pickle.HIGHEST_PROTOCOL)

    # Hold test arrays cleanly in return dict for plotting & report (never needed by inference!)
    model_sha = hashlib.sha256((frozen_dir / "xgboost_subtype_model.json").read_bytes()).hexdigest()
    eval_report = {
        "training_runtime_seconds": round(time.perf_counter() - t0, 2),
        "cohort_summary": cohort_manifest,
        "split_summary": split_manifest["counts_by_split"],
        "feature_dimensions": {
            "total_m1_features": len(sig_cols),
            "total_m2_features": len(pw_cols),
            "selected_m1_features": len(sel_sig_local),
            "selected_m2_features": len(sel_pw_local),
            "selected_total_features": len(sel_names),
        },
        "hyperparameters": {
            "baseline": base_meta,
            "model_c_m1_only": meta_c,
            "model_d_m2_only": meta_d,
            "model_e_combined": meta_e,
        },
        "calibration_dev_summary": cal_summary,
        "heldout_test_ablation": {
            "MODEL_A_Top10_LogReg": eval_a,
            "MODEL_B_Top10_XGBoost": eval_b,
            "MODEL_C_M1_Signatures_Only": eval_c,
            "MODEL_D_M2_Pathways_Only": eval_d,
            "MODEL_E_Combined_Uncalibrated": eval_e_raw,
            "MODEL_E_Combined_Calibrated": eval_e_cal,
            "MODEL_E_Selective_Supported": eval_e_selective,
        },
        "predictive_lift": {
            "vs_baseline_a_logreg": lift_vs_a,
            "vs_baseline_b_xgb": lift_vs_b,
        },
        "test_ood_gate_counts": status_counts,
        "global_explainability": explain_global,
        "artifact_checksums": {
            "xgboost_subtype_model_sha256": model_sha,
            "full_feature_schema_sha256": schema_meta["feature_schema_sha256"],
            "selected_feature_schema_sha256": selected_sha,
        },
    }
    (frozen_dir / "model_evaluation_report.json").write_text(json.dumps(eval_report, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": cfg["schema_version"],
        "config_version": cfg["config_version"],
        "seed": seed,
        "reference_versions": schema_meta["reference_versions"],
        "artifact_checksums": eval_report["artifact_checksums"],
    }
    (frozen_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "eval_report": eval_report,
        "class_names": class_names,
        "y_test": y_test,
        "probs_a": probs_te_a,
        "probs_b": probs_te_b,
        "probs_c": probs_te_c,
        "probs_d": probs_te_d,
        "probs_e_cal": probs_te_e_cal,
        "x_sel_te": x_sel_te,
        "te_statuses": te_statuses,
        "ood_ref": ood_ref,
        "cohort_df": full_df,
    }
