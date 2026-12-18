"""Interactive Plotly visualizations for clonal resistance & rotational therapy predictions."""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional, Tuple

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.clones.visualization import _hierarchical_tree_positions
from src.schemas.clone_results import CandidateEvolutionTree
from src.schemas.resistance_results import (
    CloneResistanceProfile,
    DrugSensitivityPrediction,
    RotationalTherapyPlan,
)


def generate_module4_visualizations(
    sample_id: str,
    primary_tree: Optional[CandidateEvolutionTree],
    clone_profiles: List[CloneResistanceProfile],
    drug_preds: List[DrugSensitivityPrediction],
    monotherapy_plan: Optional[RotationalTherapyPlan],
    rotational_plans: List[RotationalTherapyPlan],
    gdsc_cv_metrics: Dict[str, Any],
    output_dir: pathlib.Path,
    write_html_files: bool = True,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Generate all 4 interactive Module 4 Plotly HTML visualizations + structured dashboard JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_files: Dict[str, str] = {}
    prof_by_id = {p.clone_id: p for p in clone_profiles}

    # 1. Clonal Resistance Hierarchy Tree (Trunk + Branches overlaid with CIViC Resistance/Sensitivity)
    fig_res_tree = go.Figure()
    if primary_tree is not None and clone_profiles:
        pos, _ = _hierarchical_tree_positions(primary_tree)
        ex, ey = [], []
        for e in primary_tree.edges:
            if e.parent_clone_id not in pos or e.child_clone_id not in pos:
                continue
            x0, y0 = pos[e.parent_clone_id]
            x1, y1 = pos[e.child_clone_id]
            ym = (y0 + y1) / 2.0
            ex.extend([x0, x0, x1, x1, None])
            ey.extend([y0, ym, ym, y1, None])
        fig_res_tree.add_trace(
            go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=3, color="#475569"), hoverinfo="none", showlegend=False)
        )

        nx_l, ny_l, n_txt, n_hov, n_col, n_sz = [], [], [], [], [], []
        for nid, (px, py) in pos.items():
            nx_l.append(px)
            ny_l.append(py)
            if nid == "NORMAL_DIPLOID":
                n_col.append("#334155")
                n_sz.append(22)
                n_txt.append("NORMAL")
                n_hov.append("Germline Diploid Origin")
            else:
                pr = prof_by_id.get(nid)
                has_res = bool(pr and pr.resistance_therapies)
                has_sens = bool(pr and pr.sensitivity_therapies)
                col = "#DC2626" if has_res else ("#16A34A" if has_sens else ("#1D4ED8" if (pr and pr.is_trunk) else "#64748B"))
                n_col.append(col)
                n_sz.append(34 if (pr and pr.is_trunk) else 28)
                res_s = ", ".join(pr.resistance_therapies[:3]) if pr and pr.resistance_therapies else "None"
                sens_s = ", ".join(pr.sensitivity_therapies[:3]) if pr and pr.sensitivity_therapies else "None"
                role = "TRUNK" if (pr and pr.is_trunk) else "BRANCH"
                n_txt.append(
                    f"<b>{nid} ({role})</b><br>"
                    + (f"<span style='color:#B91C1C'>RES: {res_s}</span>" if has_res else f"SENS: {sens_s}")
                )
                n_hov.append(
                    f"<b>{nid}</b> (CCF={pr.mean_ccf if pr else 'NA'})<br>"
                    f"CIViC Resistance: {res_s}<br>"
                    f"CIViC Sensitivity: {sens_s}<br>"
                    f"Exact Variant Matches: {pr.exact_matches_count if pr else 0} | "
                    f"Gene-Level Caution: {pr.gene_caution_matches_count if pr else 0}"
                )
        fig_res_tree.add_trace(
            go.Scatter(
                x=nx_l, y=ny_l, mode="markers+text", text=n_txt, textposition="bottom center",
                hovertext=n_hov, hoverinfo="text",
                marker=dict(size=n_sz, color=n_col, line=dict(width=2.5, color="#0F172A")),
                showlegend=False,
            )
        )
        fig_res_tree.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, range=[-1.0, max(2.0, max(x for x, _ in pos.values()) + 1.2)])
        fig_res_tree.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, range=[-0.7, max(y for _, y in pos.values()) + 0.6])

    fig_res_tree.update_layout(
        title=f"{sample_id}: Clonal Resistance Tree (Red=CIViC Resistance, Green=Sensitivity, Blue=Trunk)",
        template="plotly_white",
        height=540,
    )
    if write_html_files:
        p1 = output_dir / "clonal_resistance_tree.html"
        fig_res_tree.write_html(str(p1), include_plotlyjs="cdn")
        plot_files["clonal_resistance_tree_plot"] = str(p1)

    # 2. Monotherapy Relapse vs Rotational Therapy Trajectory (Side-by-Side Clonal Fishplot Dynamics)
    if monotherapy_plan and rotational_plans:
        best_rot = rotational_plans[0]
        fig_dyn = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=[
                f"Monotherapy: {monotherapy_plan.drugs[0]} (Final Burden={monotherapy_plan.final_relative_burden:.2f})",
                f"Rotational: {' <-> '.join(best_rot.drugs)} (Final Burden={best_rot.final_relative_burden:.2f})",
            ],
        )
        clone_ids = list(monotherapy_plan.trajectory[0].clone_fractions.keys())
        palette = ["#1D4ED8", "#D97706", "#DC2626", "#7C3AED", "#0F766E"]
        for col_idx, plan in enumerate((monotherapy_plan, best_rot), start=1):
            cycles = [pt.cycle for pt in plan.trajectory]
            # Stacked area clone dynamics (true quantitative evolutionary fishplot over treatment cycles)
            for c_i, cid in enumerate(clone_ids):
                vals = [pt.clone_fractions.get(cid, 0.0) for pt in plan.trajectory]
                fig_dyn.add_trace(
                    go.Scatter(
                        x=cycles,
                        y=vals,
                        mode="lines",
                        stackgroup=f"grp_{col_idx}",
                        name=cid,
                        line=dict(width=1.2, color=palette[c_i % len(palette)], shape="spline"),
                        showlegend=(col_idx == 1),
                        hovertext=[f"Cycle {cy} ({pt.active_drug})<br>{cid}: {v:.3f}" for cy, pt, v in zip(cycles, plan.trajectory, vals)],
                        hoverinfo="text",
                    ),
                    row=1,
                    col=col_idx,
                )
        fig_dyn.update_xaxes(title_text="Relative Therapy Cycle")
        fig_dyn.update_yaxes(title_text="Relative Tumor Clone Burden", row=1, col=1)
        fig_dyn.update_layout(
            title=f"{sample_id}: Predicted Monotherapy vs Adaptive Rotational Therapy Clonal Dynamics (Research Simulation)",
            template="plotly_white",
            height=480,
        )
    else:
        fig_dyn = go.Figure(layout=go.Layout(title=f"{sample_id}: Therapy Dynamics Unavailable", template="plotly_white"))

    if write_html_files:
        p2 = output_dir / "monotherapy_vs_rotation_fishplot.html"
        fig_dyn.write_html(str(p2), include_plotlyjs="cdn")
        plot_files["monotherapy_vs_rotation_plot"] = str(p2)

    # 3. Top Rotational Schedules vs Monotherapy Residual Burden
    fig_rot = go.Figure()
    if monotherapy_plan and rotational_plans:
        labels = [f"MONO: {monotherapy_plan.drugs[0]}"] + [
            f"ROT#{p.rank}: {' <-> '.join(p.drugs)}" for p in rotational_plans[:8]
        ]
        burdens = [monotherapy_plan.final_relative_burden] + [
            p.final_relative_burden for p in rotational_plans[:8]
        ]
        colors = ["#DC2626"] + ["#0F766E" if p.cross_resistance_risk == "low" else "#D97706" for p in rotational_plans[:8]]
        fig_rot.add_trace(
            go.Bar(x=burdens[::-1], y=labels[::-1], orientation="h", marker_color=colors[::-1])
        )
    fig_rot.update_layout(
        title=f"{sample_id}: Projected Final Tumor Burden (Lower = Better Predicted Clonal Control)",
        xaxis_title="Projected Final Relative Burden (Normalized Baseline = 1.0)",
        template="plotly_white",
        height=440,
    )
    if write_html_files:
        p3 = output_dir / "rotational_schedule_ranking.html"
        fig_rot.write_html(str(p3), include_plotlyjs="cdn")
        plot_files["rotational_schedule_ranking_plot"] = str(p3)

    # 4. GDSC ML Model 5-Fold GroupKFold Validation Lift Over Drug-Mean Baseline
    fig_cv = go.Figure()
    if gdsc_cv_metrics:
        cats = ["LN_IC50 RMSE (Lower Better)", "Sensitivity AUROC (Higher Better)"]
        fig_cv.add_trace(
            go.Bar(
                name="Baseline (Per-Drug Mean)",
                x=cats,
                y=[gdsc_cv_metrics.get("baseline_drug_mean_rmse", 0.0), gdsc_cv_metrics.get("baseline_auroc", 0.5)],
                marker_color="#94A3B8",
            )
        )
        fig_cv.add_trace(
            go.Bar(
                name="Module 4 GDSC HistGradientBoosting ML",
                x=cats,
                y=[gdsc_cv_metrics.get("ml_model_rmse", 0.0), gdsc_cv_metrics.get("ml_model_sensitivity_auroc", 0.5)],
                marker_color="#0F766E",
            )
        )
    fig_cv.update_layout(
        title="GDSC2/1 Reference Cohort 5-Fold GroupKFold(COSMIC_ID) Validation",
        barmode="group",
        template="plotly_white",
    )
    if write_html_files:
        p4 = output_dir / "gdsc_model_cv_calibration.html"
        fig_cv.write_html(str(p4), include_plotlyjs="cdn")
        plot_files["gdsc_cv_plot"] = str(p4)

    plot_data = {
        "top_drugs": [d.to_dict() for d in drug_preds[:15]],
        "rotational_plans": [p.to_dict() for p in rotational_plans],
        "monotherapy": monotherapy_plan.to_dict() if monotherapy_plan else None,
        "gdsc_cv_metrics": gdsc_cv_metrics,
    }
    return plot_files, plot_data
