"""Interactive Plotly visualizations & structured dashboard plot data for Module 2."""

from __future__ import annotations

import math
import pathlib
from collections import Counter
from typing import Any, Dict, List, Set, Tuple

import networkx as nx
import plotly.graph_objects as go

from src.schemas.pathway_results import (
    GeneSeedRecord,
    NetworkInteractionRecord,
    PropagatedGeneRecord,
    RankedPathway,
    VariantImpactRecord,
)

# Visual color convention mandated by Task 17
COLOR_DIRECT_MUTATED = "#D62728"      # Red: Directly mutated gene
COLOR_NETWORK_SUPPORTED = "#FF7F0E"   # Orange: Network-supported non-mutated gene
COLOR_OTHER_MAPPED = "#7F7F7F"        # Grey: Other mapped genes


def _save_fig(fig: go.Figure, out_dir: pathlib.Path, stem: str) -> str:
    html_path = out_dir / f"{stem}.html"
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    return str(html_path)


def generate_module2_visualizations(
    ranked_pathways: List[RankedPathway],
    gene_seeds: List[GeneSeedRecord],
    propagated_genes: List[PropagatedGeneRecord],
    variant_records: List[VariantImpactRecord],
    interactions: List[NetworkInteractionRecord],
    output_dir: pathlib.Path,
    sample_id: str,
    max_subnetwork_nodes: int = 50,
    write_html_files: bool = True,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Generate all 7 required Module 2 Plotly charts + structured dashboard ``plot_data``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_files: Dict[str, str] = {}

    prop_by_gene = {p.gene_symbol: p for p in propagated_genes}
    seed_by_gene = {s.gene_symbol: s for s in gene_seeds}
    direct_genes: Set[str] = {s.gene_symbol for s in gene_seeds if s.normalized_seed_score > 0.0}
    net_supported: Set[str] = set()
    for pw in ranked_pathways[:10]:
        net_supported.update(pw.network_evidence.network_supported_genes)
    net_supported -= direct_genes

    # 1. Interactive protein association subnetwork (focused evidence-supported graph only)
    g_sub = nx.Graph()
    for edge in interactions:
        g_sub.add_edge(edge.source_gene, edge.target_gene, weight=edge.normalized_weight, score=edge.combined_score, phys=edge.is_physical_supported)
    # Trim nodes deterministically by direct_mutated + propagated score
    if g_sub.number_of_nodes() > max_subnetwork_nodes:
        keep_nodes = sorted(
            g_sub.nodes(),
            key=lambda g: (
                -(1 if g in direct_genes else 0),
                -(prop_by_gene[g].propagated_score if g in prop_by_gene else 0.0),
                g,
            ),
        )[:max_subnetwork_nodes]
        g_sub = g_sub.subgraph(keep_nodes).copy()

    sub_nodes_payload: List[Dict[str, Any]] = []
    sub_edges_payload: List[Dict[str, Any]] = []
    if g_sub.number_of_nodes() > 0:
        pos = nx.spring_layout(g_sub, seed=42, weight="weight")
        edge_x: List[Any] = []
        edge_y: List[Any] = []
        for u, v, d in g_sub.edges(data=True):
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            sub_edges_payload.append({
                "source": u,
                "target": v,
                "combined_score": int(d.get("score", 0)),
                "is_physical": bool(d.get("phys", False)),
            })

        node_x, node_y, node_txt, node_col, node_sz, node_lbl = [], [], [], [], [], []
        for n in sorted(g_sub.nodes()):
            x, y = pos[n]
            node_x.append(float(x))
            node_y.append(float(y))
            p_rec = prop_by_gene.get(n)
            s_rec = seed_by_gene.get(n)
            p_val = p_rec.propagated_score if p_rec else 0.0
            s_val = s_rec.bounded_seed_score if s_rec else 0.0
            if n in direct_genes:
                col = COLOR_DIRECT_MUTATED
                role = "Directly mutated"
                sz = 18
            elif n in net_supported:
                col = COLOR_NETWORK_SUPPORTED
                role = "Network-supported"
                sz = 14
            else:
                col = COLOR_OTHER_MAPPED
                role = "Other mapped"
                sz = 11
            node_col.append(col)
            node_sz.append(sz)
            node_lbl.append(n)
            node_txt.append(f"{n} ({role})<br>Seed={s_val:.3f} | RWR={p_val:.4e}")
            sub_nodes_payload.append({
                "gene": n,
                "role": role,
                "color": col,
                "seed_score": s_val,
                "propagated_score": p_val,
            })

        fig_sub = go.Figure(
            data=[
                go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.0, color="#BBBBBB"), hoverinfo="none", showlegend=False),
                go.Scatter(
                    x=node_x, y=node_y, mode="markers+text", text=node_lbl, textposition="top center",
                    hovertext=node_txt, hoverinfo="text",
                    marker=dict(size=node_sz, color=node_col, line=dict(width=1, color="#222222")),
                    showlegend=False,
                ),
            ],
            layout=go.Layout(
                title=f"{sample_id}: Evidence-Supported STRING Subnetwork (Red=Direct, Orange=Network, Grey=Mapped)",
                template="plotly_white",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            ),
        )
    else:
        fig_sub = go.Figure(layout=go.Layout(title=f"{sample_id}: No STRING Subnetwork Edges Available", template="plotly_white"))
    if write_html_files:
        plot_files["subnetwork_plot"] = _save_fig(fig_sub, output_dir, "subnetwork_plot")

    # 2. Ranked pathway bar chart
    top_pws = ranked_pathways[:15]
    pw_labels = [f"{pw.pathway_name[:42]} ({pw.pathway_id})" for pw in top_pws][::-1]
    pw_z = [float(pw.network_evidence.normalized_enrichment_z or 0.0) for pw in top_pws][::-1]
    pw_colors = [
        "#2CA02C" if pw.confidence_status == "statistically_supported" else ("#FF7F0E" if pw.confidence_status == "exploratory_hypothesis" else "#7F7F7F")
        for pw in top_pws
    ][::-1]
    fig_bar = go.Figure(
        data=[go.Bar(x=pw_z, y=pw_labels, orientation="h", marker_color=pw_colors)],
        layout=go.Layout(
            title=f"{sample_id}: Top Prioritized Reactome Pathways (Matched Null Z-Score)",
            xaxis_title="Normalized Enrichment Z-Score",
            template="plotly_white",
            height=max(420, 32 * max(5, len(top_pws))),
        ),
    )
    if write_html_files:
        plot_files["ranked_pathways_plot"] = _save_fig(fig_bar, output_dir, "ranked_pathways_plot")

    # 3. Direct vs Network pathway score comparison
    cmp_pws = ranked_pathways[:25]
    fig_cmp = go.Figure(
        data=[
            go.Scatter(
                x=[pw.direct_evidence.direct_score for pw in cmp_pws],
                y=[pw.network_evidence.raw_network_score for pw in cmp_pws],
                mode="markers+text",
                text=[pw.pathway_id for pw in cmp_pws[:8]] + [""] * max(0, len(cmp_pws) - 8),
                textposition="top center",
                hovertext=[
                    f"{pw.pathway_name}<br>Direct={pw.direct_evidence.direct_score:.4f}<br>Network={pw.network_evidence.raw_network_score:.4e}<br>q={pw.network_evidence.fdr_q_value}"
                    for pw in cmp_pws
                ],
                hoverinfo="text",
                marker=dict(
                    size=11,
                    color=[float(pw.network_evidence.normalized_enrichment_z or 0.0) for pw in cmp_pws],
                    colorscale="Viridis",
                    showscale=True,
                ),
            )
        ],
        layout=go.Layout(
            title=f"{sample_id}: Direct Mutation Score vs Network RWR Score",
            xaxis_title="Direct Pathway Score (Size-Normalized)",
            yaxis_title="Network RWR Score (Size-Normalized)",
            template="plotly_white",
        ),
    )
    if write_html_files:
        plot_files["direct_vs_network_plot"] = _save_fig(fig_cmp, output_dir, "direct_vs_network_plot")

    # 4. Gene-to-pathway association matrix (top genes x top pathways)
    focus_genes_heat = sorted(
        list(direct_genes)[:12] + [g for g in sorted(net_supported, key=lambda x: -(prop_by_gene[x].propagated_score if x in prop_by_gene else 0.0))[:12]]
    )
    heat_pws = top_pws[:10]
    z_mat: List[List[float]] = []
    for pw in heat_pws:
        dir_set = set(pw.direct_evidence.directly_mutated_genes)
        net_set = set(pw.network_evidence.network_supported_genes)
        z_mat.append([
            2.0 if g in dir_set else (1.0 if g in net_set else 0.0)
            for g in focus_genes_heat
        ])
    fig_heat = go.Figure(
        data=[
            go.Heatmap(
                z=z_mat,
                x=focus_genes_heat,
                y=[pw.pathway_name[:38] for pw in heat_pws],
                colorscale=[[0.0, "#F2F2F2"], [0.5, COLOR_NETWORK_SUPPORTED], [1.0, COLOR_DIRECT_MUTATED]],
                zmin=0.0,
                zmax=2.0,
                showscale=False,
            )
        ],
        layout=go.Layout(
            title=f"{sample_id}: Gene-to-Pathway Associations (Red=Direct, Orange=Network)",
            template="plotly_white",
        ),
    )
    if write_html_files:
        plot_files["gene_pathway_bipartite_plot"] = _save_fig(fig_heat, output_dir, "gene_pathway_bipartite_plot")

    # 5. Mutation consequence contribution plot
    cons_counts: Counter[str] = Counter()
    cons_weights: Counter[str] = Counter()
    for vr in variant_records:
        cons_counts[vr.impact_category] += 1
        cons_weights[vr.impact_category] += vr.impact_weight
    cats_sorted = sorted(cons_counts.keys())
    fig_cons = go.Figure(
        data=[
            go.Bar(name="Variant Count", x=cats_sorted, y=[cons_counts[c] for c in cats_sorted]),
            go.Bar(name="Total Seed Weight", x=cats_sorted, y=[round(cons_weights[c], 2) for c in cats_sorted]),
        ],
        layout=go.Layout(
            title=f"{sample_id}: Mutation Consequence Counts & Weight Contributions",
            barmode="group",
            template="plotly_white",
        ),
    )
    if write_html_files:
        plot_files["variant_consequence_plot"] = _save_fig(fig_cons, output_dir, "variant_consequence_plot")

    # 6. Permutation background vs observed score plot (top 10 pathways)
    perm_pws = top_pws[:10]
    fig_perm = go.Figure(
        data=[
            go.Bar(
                name="Matched Null Mean (±SD)",
                x=[pw.pathway_id for pw in perm_pws],
                y=[float(pw.network_evidence.null_mean or 0.0) for pw in perm_pws],
                error_y=dict(
                    type="data",
                    array=[float(pw.network_evidence.null_std or 0.0) for pw in perm_pws],
                    visible=True,
                ),
                marker_color=COLOR_OTHER_MAPPED,
            ),
            go.Bar(
                name="Observed RWR Score",
                x=[pw.pathway_id for pw in perm_pws],
                y=[pw.network_evidence.raw_network_score for pw in perm_pws],
                marker_color=COLOR_DIRECT_MUTATED,
            ),
        ],
        layout=go.Layout(
            title=f"{sample_id}: Observed vs Matched Permutation Null Scores",
            barmode="group",
            template="plotly_white",
        ),
    )
    if write_html_files:
        plot_files["permutation_null_plot"] = _save_fig(fig_perm, output_dir, "permutation_null_plot")

    # 7. Pathway significance plot (Normalized Z vs -log10(q))
    sig_x = [float(pw.network_evidence.normalized_enrichment_z or 0.0) for pw in cmp_pws]
    sig_y = [-math.log10(max(1e-12, float(pw.network_evidence.fdr_q_value if pw.network_evidence.fdr_q_value is not None else 1.0))) for pw in cmp_pws]
    sig_col = [
        COLOR_DIRECT_MUTATED if (pw.network_evidence.fdr_q_value is not None and pw.network_evidence.fdr_q_value <= 0.05) else COLOR_NETWORK_SUPPORTED
        for pw in cmp_pws
    ]
    fig_sig = go.Figure(
        data=[
            go.Scatter(
                x=sig_x,
                y=sig_y,
                mode="markers",
                marker=dict(size=10, color=sig_col),
                hovertext=[f"{pw.pathway_name} (q={pw.network_evidence.fdr_q_value})" for pw in cmp_pws],
                hoverinfo="text",
                name="Reactome pathways",
            ),
        ],
        layout=go.Layout(
            title=f"{sample_id}: Pathway Significance (Matched Null Z vs -log10 FDR q)",
            xaxis_title="Normalized Enrichment Z-Score",
            yaxis_title="-log10(FDR q-value)",
            shapes=[dict(type="line", xref="paper", x0=0, x1=1, y0=-math.log10(0.05), y1=-math.log10(0.05), line=dict(dash="dash", color="green"))],
            template="plotly_white",
        ),
    )
    if write_html_files:
        plot_files["pathway_significance_plot"] = _save_fig(fig_sig, output_dir, "pathway_significance_plot")

    plot_data = {
        "subnetwork": {"nodes": sub_nodes_payload, "edges": sub_edges_payload},
        "ranked_pathways_bar": [
            {
                "pathway_id": pw.pathway_id,
                "pathway_name": pw.pathway_name,
                "z_score": pw.network_evidence.normalized_enrichment_z,
                "fdr_q_value": pw.network_evidence.fdr_q_value,
                "confidence_status": pw.confidence_status,
            }
            for pw in top_pws
        ],
        "consequence_summary": {
            "counts": dict(cons_counts),
            "weights": {k: round(v, 4) for k, v in cons_weights.items()},
        },
    }
    return plot_files, plot_data
