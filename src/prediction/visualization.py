"""Computed evaluation & inference Plotly visualizations for V5 Module 3 (Task 21)."""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List

import numpy as np
import plotly.graph_objects as go
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from src.schemas.prediction_results import Module3PredictionResult


def generate_training_evaluation_plots(
    train_output: Dict[str, Any],
    output_dir: pathlib.Path,
) -> Dict[str, str]:
    """Generate actual computed evaluation plots 1-10 from training/test measurements."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_files: Dict[str, str] = {}

    rpt = train_output["eval_report"]
    classes: List[str] = train_output["class_names"]
    y_test: np.ndarray = train_output["y_test"]
    probs_a: np.ndarray = train_output["probs_a"]
    probs_b: np.ndarray = train_output["probs_b"]
    probs_c: np.ndarray = train_output["probs_c"]
    probs_d: np.ndarray = train_output["probs_d"]
    probs_e: np.ndarray = train_output["probs_e_cal"]

    # 1. Training Cohort Class Distribution
    cls_cnts = rpt["cohort_summary"]["class_distribution"]
    c_sorted = sorted(cls_cnts.keys(), key=lambda k: -cls_cnts[k])
    fig1 = go.Figure(
        data=[go.Bar(x=c_sorted, y=[cls_cnts[k] for k in c_sorted], marker_color="#1D4ED8")]
    )
    fig1.update_layout(title="TCGA Curated Histological Subtype Cohort Distribution", yaxis_title="Unique Patients", template="plotly_white")
    p1 = output_dir / "01_cohort_class_distribution.html"
    fig1.write_html(str(p1), include_plotlyjs="cdn")
    plot_files["cohort_class_distribution"] = str(p1)

    # 2. Baseline vs Proposed Model AUROC (+ 95% Bootstrap CI error bars)
    ab = rpt["heldout_test_ablation"]
    lift = rpt["predictive_lift"]
    fig2 = go.Figure(
        data=[
            go.Bar(
                x=["Baseline A (Top-10 LogReg)", "Baseline B (Top-10 XGB)", "Proposed Model E (M1+M2 XGB)"],
                y=[
                    ab["MODEL_A_Top10_LogReg"]["macro_ovr_auroc"],
                    ab["MODEL_B_Top10_XGBoost"]["macro_ovr_auroc"],
                    ab["MODEL_E_Combined_Calibrated"]["macro_ovr_auroc"],
                ],
                marker_color=["#94A3B8", "#64748B", "#0F766E"],
            )
        ]
    )
    fig2.update_layout(
        title=f"Held-Out Macro OVR AUROC: Baseline vs Combined V5 XGBoost (Lift vs B = {lift['vs_baseline_b_xgb']['auroc_lift']:+.4f})",
        yaxis=dict(title="Macro OVR AUROC", range=[0.0, 1.05]),
        template="plotly_white",
    )
    p2 = output_dir / "02_baseline_vs_proposed_auroc.html"
    fig2.write_html(str(p2), include_plotlyjs="cdn")
    plot_files["baseline_vs_proposed_auroc"] = str(p2)

    # 3. Ablation Study Comparison (Models A-E)
    m_keys = [
        ("Model A: Top-10 LogReg", "MODEL_A_Top10_LogReg"),
        ("Model B: Top-10 XGB", "MODEL_B_Top10_XGBoost"),
        ("Model C: M1 Signatures", "MODEL_C_M1_Signatures_Only"),
        ("Model D: M2 Pathways", "MODEL_D_M2_Pathways_Only"),
        ("Model E: Combined M1+M2", "MODEL_E_Combined_Calibrated"),
    ]
    fig3 = go.Figure(
        data=[
            go.Bar(name="Macro OVR AUROC", x=[k[0] for k in m_keys], y=[ab[k[1]]["macro_ovr_auroc"] for k in m_keys]),
            go.Bar(name="Macro F1", x=[k[0] for k in m_keys], y=[ab[k[1]]["macro_f1"] for k in m_keys]),
            go.Bar(name="Balanced Accuracy", x=[k[0] for k in m_keys], y=[ab[k[1]]["balanced_accuracy"] for k in m_keys]),
        ]
    )
    fig3.update_layout(title="Held-Out Test Ablation Study (Models A–E)", barmode="group", yaxis=dict(range=[0.0, 1.05]), template="plotly_white")
    p3 = output_dir / "03_ablation_comparison.html"
    fig3.write_html(str(p3), include_plotlyjs="cdn")
    plot_files["ablation_comparison"] = str(p3)

    # 4. Multiclass One-vs-Rest ROC Curves (Model E)
    fig4 = go.Figure()
    for ci, cname in enumerate(classes):
        y_bin = (y_test == ci).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, probs_e[:, ci])
        c_auc = auc(fpr, tpr)
        fig4.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{cname[:28]} (AUC={c_auc:.3f})"))
    fig4.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#94A3B8"), showlegend=False))
    fig4.update_layout(title="Held-Out Multiclass OVR ROC Curves (Model E Calibrated)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", template="plotly_white")
    p4 = output_dir / "04_multiclass_roc_curves.html"
    fig4.write_html(str(p4), include_plotlyjs="cdn")
    plot_files["multiclass_roc_curves"] = str(p4)

    # 5. Confusion Matrix (Model E)
    cm = np.asarray(ab["MODEL_E_Combined_Calibrated"]["confusion_matrix"], dtype=int)
    short_lbls = [c[:22] for c in classes]
    fig5 = go.Figure(
        data=go.Heatmap(z=cm, x=short_lbls, y=short_lbls, colorscale="Blues", text=cm, texttemplate="%{text}")
    )
    fig5.update_layout(title="Held-Out Confusion Matrix (Model E)", xaxis_title="Predicted Subtype", yaxis_title="True Subtype", template="plotly_white", height=620)
    p5 = output_dir / "05_confusion_matrix.html"
    fig5.write_html(str(p5), include_plotlyjs="cdn")
    plot_files["confusion_matrix"] = str(p5)

    # 6. Precision-Recall Curves (Model E)
    fig6 = go.Figure()
    for ci, cname in enumerate(classes):
        y_bin = (y_test == ci).astype(int)
        prec, rec, _ = precision_recall_curve(y_bin, probs_e[:, ci])
        pr_auc = auc(rec, prec)
        fig6.add_trace(go.Scatter(x=rec, y=prec, mode="lines", name=f"{cname[:28]} (PR-AUC={pr_auc:.3f})"))
    fig6.update_layout(title="Held-Out Multiclass Precision-Recall Curves (Model E)", xaxis_title="Recall", yaxis_title="Precision", template="plotly_white")
    p6 = output_dir / "06_precision_recall_curves.html"
    fig6.write_html(str(p6), include_plotlyjs="cdn")
    plot_files["precision_recall_curves"] = str(p6)

    # 7. Probability Calibration Reliability Diagram (Uncalibrated vs Temperature Scaled)
    rel_uncal = ab["MODEL_E_Combined_Uncalibrated"]["reliability_bins"]
    rel_cal = ab["MODEL_E_Combined_Calibrated"]["reliability_bins"]
    fig7 = go.Figure(
        data=[
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#64748B"), name="Perfect Calibration"),
            go.Scatter(
                x=rel_uncal["bin_mean_confidence"], y=rel_uncal["bin_empirical_accuracy"],
                mode="lines+markers", name=f"Uncalibrated (ECE={ab['MODEL_E_Combined_Uncalibrated']['ece']:.4f})",
            ),
            go.Scatter(
                x=rel_cal["bin_mean_confidence"], y=rel_cal["bin_empirical_accuracy"],
                mode="lines+markers", name=f"Calibrated (ECE={ab['MODEL_E_Combined_Calibrated']['ece']:.4f})",
            ),
        ]
    )
    fig7.update_layout(title="Held-Out Test Probability Calibration Diagram", xaxis_title="Mean Predicted Confidence", yaxis_title="Empirical Accuracy", template="plotly_white")
    p7 = output_dir / "07_calibration_reliability.html"
    fig7.write_html(str(p7), include_plotlyjs="cdn")
    plot_files["calibration_reliability"] = str(p7)

    # 8. Feature Importance Chart (Top 25 XGBoost Gain)
    gains = rpt["global_explainability"]["top_xgb_gain_features"][:25][::-1]
    fig8 = go.Figure(
        data=[
            go.Bar(
                x=[g["xgb_gain_importance"] for g in gains],
                y=[f"{g['biological_id']} ({g['biological_label'][:30]})" for g in gains],
                orientation="h",
                marker_color=["#D97706" if g["source_module"] == "module1_signature" else "#0F766E" for g in gains],
            )
        ]
    )
    fig8.update_layout(title="Top 25 Computational Feature Importances (Amber=M1 Signature, Teal=M2 Pathway)", template="plotly_white", height=640)
    p8 = output_dir / "08_feature_importance.html"
    fig8.write_html(str(p8), include_plotlyjs="cdn")
    plot_files["feature_importance"] = str(p8)

    # 9. Signature vs Pathway Contribution Share
    fig9 = go.Figure(
        data=[
            go.Pie(
                labels=["Module 1 Mutational Signatures", "Module 2 Reactome Pathways"],
                values=[
                    rpt["global_explainability"]["signature_importance_share"],
                    rpt["global_explainability"]["pathway_importance_share"],
                ],
                marker=dict(colors=["#D97706", "#0F766E"]),
            )
        ]
    )
    fig9.update_layout(title="Global Model Gain Share: Mutational Signatures vs Pathways", template="plotly_white")
    p9 = output_dir / "09_signature_vs_pathway_share.html"
    fig9.write_html(str(p9), include_plotlyjs="cdn")
    plot_files["signature_vs_pathway_share"] = str(p9)

    # 10. Prediction Coverage vs Confidence Curve
    max_confs = np.max(probs_e, axis=1)
    y_preds = np.argmax(probs_e, axis=1)
    thresholds = np.linspace(0.15, 0.85, 15)
    covs, accs = [], []
    for th in thresholds:
        m = max_confs >= th
        covs.append(round(float(np.mean(m)), 4))
        accs.append(round(float(np.mean(y_preds[m] == y_test[m])), 4) if np.any(m) else None)
    fig10 = go.Figure(
        data=[
            go.Scatter(x=thresholds, y=covs, mode="lines+markers", name="Coverage"),
            go.Scatter(x=thresholds, y=accs, mode="lines+markers", name="Selective Accuracy"),
        ]
    )
    fig10.update_layout(title="Held-Out Selective Prediction Coverage vs Accuracy", xaxis_title="Max Calibrated Probability Threshold", yaxis=dict(range=[0.0, 1.05]), template="plotly_white")
    p10 = output_dir / "10_coverage_vs_confidence.html"
    fig10.write_html(str(p10), include_plotlyjs="cdn")
    plot_files["coverage_vs_confidence"] = str(p10)

    return plot_files


def generate_patient_prediction_plots(
    res: Module3PredictionResult,
    output_dir: pathlib.Path,
) -> Dict[str, str]:
    """Generate per-patient probability & local SHAP explanation charts (plots 11 & 12)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_files: Dict[str, str] = {}

    # 11. Patient Subtype Probability Chart
    if res.calibrated_probabilities:
        entries = list(reversed(res.calibrated_probabilities))
        fig11 = go.Figure(
            data=[
                go.Bar(
                    x=[e.probability for e in entries],
                    y=[e.subtype for e in entries],
                    orientation="h",
                    marker_color=["#0F766E" if e.rank == 1 else "#94A3B8" for e in entries],
                )
            ]
        )
    else:
        fig11 = go.Figure()
    fig11.update_layout(
        title=f"{res.sample_id}: Calibrated Subtype Probabilities ({res.prediction_status})",
        xaxis=dict(title="Calibrated Probability", range=[0.0, 1.05]),
        template="plotly_white",
    )
    p11 = output_dir / "11_patient_subtype_probabilities.html"
    fig11.write_html(str(p11), include_plotlyjs="cdn")
    plot_files["patient_subtype_probabilities"] = str(p11)

    # 12. Patient Feature Attribution (SHAP / Gain) Chart
    contribs = (res.highlighted_signature_features[:6] + res.highlighted_pathway_features[:6])
    contribs.sort(key=lambda c: c.contribution_magnitude)
    if contribs:
        fig12 = go.Figure(
            data=[
                go.Bar(
                    x=[c.contribution_magnitude for c in contribs],
                    y=[f"{c.biological_identifier}: {c.biological_label[:34]}" for c in contribs],
                    orientation="h",
                    marker_color=["#D97706" if c.source_module == "module1_signature" else "#0F766E" for c in contribs],
                )
            ]
        )
    else:
        fig12 = go.Figure()
    fig12.update_layout(
        title=f"{res.sample_id}: Top Computational Feature Contributions (SHAP/Gain)",
        xaxis_title="Contribution Magnitude",
        template="plotly_white",
    )
    p12 = output_dir / "12_patient_shap_contributions.html"
    fig12.write_html(str(p12), include_plotlyjs="cdn")
    plot_files["patient_shap_contributions"] = str(p12)

    return plot_files
