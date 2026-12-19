"""Hierarchical Trunk-and-Branch clonal tree & diagnostic Plotly visualizations for Module 3."""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Tuple

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.schemas.clone_results import (
    CandidateEvolutionTree,
    SubclonalCluster,
    VariantCCFRecord,
)

COLOR_NORMAL = "#334155"   # Slate dark: Normal diploid origin
COLOR_TRUNK = "#B91C1C"    # Deep crimson: Truncal / MRCA clone
COLOR_BRANCHES = ["#0F766E", "#D97706", "#7C3AED", "#0284C7", "#BE185D"]
COLOR_TAIL = "#64748B"     # Muted grey: Low-CCF / putative neutral tail


def _assign_clone_colors(clones: List[SubclonalCluster]) -> Dict[str, str]:
    cmap: Dict[str, str] = {"NORMAL_DIPLOID": COLOR_NORMAL}
    b_idx = 0
    for cl in clones:
        if cl.is_trunk:
            cmap[cl.clone_id] = COLOR_TRUNK
        elif cl.is_low_vaf_or_neutral_tail:
            cmap[cl.clone_id] = COLOR_TAIL
        else:
            cmap[cl.clone_id] = COLOR_BRANCHES[b_idx % len(COLOR_BRANCHES)]
            b_idx += 1
    return cmap


def _hierarchical_tree_positions(tree: CandidateEvolutionTree) -> Tuple[Dict[str, Tuple[float, float]], Dict[str, int]]:
    """Compute clean hierarchical top-down Reingold-style coordinates with Trunk -> Branches."""
    children: Dict[str, List[str]] = {}
    for e in tree.edges:
        children.setdefault(e.parent_clone_id, []).append(e.child_clone_id)

    depths: Dict[str, int] = {"NORMAL_DIPLOID": 0}
    queue = ["NORMAL_DIPLOID"]
    while queue:
        curr = queue.pop(0)
        for ch in children.get(curr, []):
            depths[ch] = depths[curr] + 1
            queue.append(ch)

    # Recursive leaf-counting layout for horizontal separation without edge crossings
    leaf_cursor = [0.0]
    x_coords: Dict[str, float] = {}

    def _layout(node: str) -> float:
        kids = children.get(node, [])
        if not kids:
            x = leaf_cursor[0]
            leaf_cursor[0] += 1.8
            x_coords[node] = x
            return x
        child_xs = [_layout(k) for k in kids]
        mid_x = sum(child_xs) / len(child_xs)
        x_coords[node] = mid_x
        return mid_x

    _layout("NORMAL_DIPLOID")
    max_d = max(depths.values()) if depths else 1
    pos = {nid: (x_coords[nid], float(max_d - depths[nid])) for nid in depths}
    return pos, depths


def _build_single_tree_traces(
    tree: CandidateEvolutionTree,
    clone_by_id: Dict[str, SubclonalCluster],
    cmap: Dict[str, str],
    show_labels: bool = True,
) -> Tuple[List[Any], Dict[str, Tuple[float, float]]]:
    pos, _ = _hierarchical_tree_positions(tree)
    traces: List[Any] = []

    # Orthogonal trunk-and-branch connectors + branch annotations
    edge_x: List[Any] = []
    edge_y: List[Any] = []
    mid_x: List[float] = []
    mid_y: List[float] = []
    mid_text: List[str] = []

    for e in tree.edges:
        if e.parent_clone_id not in pos or e.child_clone_id not in pos:
            continue
        x0, y0 = pos[e.parent_clone_id]
        x1, y1 = pos[e.child_clone_id]
        y_mid = (y0 + y1) / 2.0
        # Stepped orthogonal dendrogram path: down -> across -> down
        edge_x.extend([x0, x0, x1, x1, None])
        edge_y.extend([y0, y_mid, y_mid, y1, None])
        mid_x.append((x0 + x1) / 2.0)
        mid_y.append(y_mid + 0.08)
        mid_text.append(f"ΔCCF={e.branch_length_ccf:.2f}")

    traces.append(
        go.Scatter(
            x=edge_x, y=edge_y, mode="lines",
            line=dict(width=3.0, color="#475569"),
            hoverinfo="none", showlegend=False,
        )
    )
    if show_labels and mid_x:
        traces.append(
            go.Scatter(
                x=mid_x, y=mid_y, mode="text", text=mid_text,
                textfont=dict(size=10, color="#334155"),
                hoverinfo="none", showlegend=False,
            )
        )

    nx_l, ny_l, n_txt, n_hover, n_col, n_sz = [], [], [], [], [], []
    for nid, (px, py) in pos.items():
        nx_l.append(px)
        ny_l.append(py)
        if nid == "NORMAL_DIPLOID":
            n_col.append(COLOR_NORMAL)
            n_sz.append(24)
            n_txt.append("NORMAL<br>(Diploid)")
            n_hover.append("Normal germline diploid lineage (CCF = 1.00)")
        else:
            cl = clone_by_id[nid]
            n_col.append(cmap.get(nid, COLOR_BRANCHES[0]))
            n_sz.append(max(26, min(52, 22 + cl.mutation_count * 2)))
            short_tag = "TRUNK" if cl.is_trunk else ("TAIL" if cl.is_low_vaf_or_neutral_tail else cl.clone_id.replace("_BRANCH", ""))
            genes_s = ", ".join(cl.genes[:4]) + ("..." if len(cl.genes) > 4 else "")
            if show_labels:
                n_txt.append(f"<b>{short_tag}</b><br>CCF {cl.mean_ccf:.2f} (n={cl.mutation_count})")
            else:
                n_txt.append(f"{short_tag} ({cl.mean_ccf:.2f})")
            n_hover.append(
                f"<b>{cl.clone_label}</b><br>"
                f"CCF: {cl.mean_ccf:.3f} (95% CI: [{cl.ccf_ci_lower:.3f}, {cl.ccf_ci_upper:.3f}])<br>"
                f"Mutations: {cl.mutation_count} | Mean Depth: {cl.mean_read_depth}x<br>"
                f"Timing: {cl.timing_summary}<br>"
                f"Genes: {genes_s or 'None annotated'}"
                + (f"<br>Pathway Hits: {', '.join(cl.prioritized_pathway_genes[:4])}" if cl.prioritized_pathway_genes else "")
            )

    traces.append(
        go.Scatter(
            x=nx_l, y=ny_l,
            mode="markers+text",
            text=n_txt,
            textposition="bottom center",
            hovertext=n_hover,
            hoverinfo="text",
            marker=dict(size=n_sz, color=n_col, line=dict(width=2.5, color="#0F172A")),
            showlegend=False,
        )
    )
    return traces, pos


def generate_module3_visualizations(
    sample_id: str,
    clones: List[SubclonalCluster],
    candidate_trees: List[CandidateEvolutionTree],
    variant_ccfs: List[VariantCCFRecord],
    tree_uniqueness_status: str,
    output_dir: pathlib.Path,
    write_html_files: bool = True,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Generate 5 interactive Module 3 Plotly visualizations + structured UI hierarchy JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_files: Dict[str, str] = {}
    clone_by_id = {c.clone_id: c for c in clones}
    cmap = _assign_clone_colors(clones)

    # 1. Primary Hierarchical Trunk & Branch Clonal Evolution Tree
    hierarchy_nodes_json: List[Dict[str, Any]] = []
    hierarchy_edges_json: List[Dict[str, Any]] = []

    if candidate_trees:
        primary = candidate_trees[0]
        traces, pos = _build_single_tree_traces(primary, clone_by_id, cmap, show_labels=True)
        ambig_badge = (
            f"NOTE: {len(candidate_trees)} valid candidate trees satisfy Sum Rule (non-unique snapshot)"
            if len(candidate_trees) > 1
            else f"Topology: {primary.topology_type}"
        )
        fig_tree = go.Figure(
            data=traces,
            layout=go.Layout(
                title=f"{sample_id}: Clonal Evolution Tree — Trunk & Branches ({ambig_badge})",
                template="plotly_white",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1.0, max(2.0, max(x for x, _ in pos.values()) + 1.2)]),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.7, max(y for _, y in pos.values()) + 0.6]),
                height=560,
            ),
        )
        for nid, (px, py) in pos.items():
            cl = clone_by_id.get(nid)
            hierarchy_nodes_json.append({
                "id": nid,
                "x": px,
                "y": py,
                "color": cmap.get(nid, COLOR_NORMAL),
                "is_trunk": cl.is_trunk if cl else False,
                "is_tail": cl.is_low_vaf_or_neutral_tail if cl else False,
                "mean_ccf": cl.mean_ccf if cl else 1.0,
                "ci_lower": cl.ccf_ci_lower if cl else 1.0,
                "ci_upper": cl.ccf_ci_upper if cl else 1.0,
                "mutation_count": cl.mutation_count if cl else 0,
                "genes": cl.genes if cl else [],
                "pathway_genes": cl.prioritized_pathway_genes if cl else [],
            })
        hierarchy_edges_json = [e.to_dict() for e in primary.edges]
    else:
        fig_tree = go.Figure(
            layout=go.Layout(title=f"{sample_id}: Clonal Tree Unavailable (Insufficient Purity/Depth Data)", template="plotly_white")
        )

    if write_html_files:
        p1 = output_dir / "clonal_tree_hierarchy.html"
        fig_tree.write_html(str(p1), include_plotlyjs="cdn")
        plot_files["clonal_tree_hierarchy_plot"] = str(p1)

    # 2. Candidate Trees Gallery (Top 4 valid topologies side-by-side when ambiguous!)
    top_k_trees = candidate_trees[:4]
    if top_k_trees:
        ncols = min(2, len(top_k_trees))
        nrows = (len(top_k_trees) + ncols - 1) // ncols
        titles = [
            f"{t.tree_id}: {t.topology_type} (plaus={t.posterior_plausibility:.2f}, slack={t.min_branch_slack:.2f})"
            for t in top_k_trees
        ]
        fig_gal = make_subplots(rows=nrows, cols=ncols, subplot_titles=titles)
        for idx, t in enumerate(top_k_trees):
            r = idx // ncols + 1
            c = idx % ncols + 1
            sub_traces, _ = _build_single_tree_traces(t, clone_by_id, cmap, show_labels=False)
            for tr in sub_traces:
                fig_gal.add_trace(tr, row=r, col=c)
        fig_gal.update_xaxes(showgrid=False, zeroline=False, showticklabels=False)
        fig_gal.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
        fig_gal.update_layout(
            title=f"{sample_id}: Candidate Phylogenetic Trees Gallery ({tree_uniqueness_status})",
            template="plotly_white",
            height=420 * nrows,
            showlegend=False,
        )
    else:
        fig_gal = go.Figure(layout=go.Layout(title=f"{sample_id}: No Candidate Trees Enumerated", template="plotly_white"))
    if write_html_files:
        p2 = output_dir / "candidate_trees_gallery.html"
        fig_gal.write_html(str(p2), include_plotlyjs="cdn")
        plot_files["candidate_trees_gallery_plot"] = str(p2)

    # 3. CCF Distribution & VAF-vs-CCF Scatter
    evaluable = [v for v in variant_ccfs if v.ccf_point_estimate is not None and v.observed_vaf is not None]
    fig_ccf = go.Figure()
    if evaluable:
        by_cl: Dict[str, List[VariantCCFRecord]] = {}
        for v in evaluable:
            by_cl.setdefault(v.assigned_clone_id or "UNASSIGNED", []).append(v)
        for cid, recs in sorted(by_cl.items()):
            fig_ccf.add_trace(
                go.Scatter(
                    x=[r.observed_vaf for r in recs],
                    y=[r.ccf_point_estimate for r in recs],
                    mode="markers",
                    name=cid,
                    marker=dict(size=10, color=cmap.get(cid, COLOR_TAIL)),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=[max(0.0, (r.ccf_ci_upper or r.ccf_point_estimate) - r.ccf_point_estimate) for r in recs],
                        arrayminus=[max(0.0, r.ccf_point_estimate - (r.ccf_ci_lower or r.ccf_point_estimate)) for r in recs],
                    ),
                    hovertext=[
                        f"{r.gene_symbol or r.normalized_variant_id}<br>VAF={r.observed_vaf:.3f} -> CCF={r.ccf_point_estimate:.3f}<br>CN={r.major_copy_number:.0f}+{r.minor_copy_number:.0f}, m={r.estimated_multiplicity}"
                        for r in recs
                    ],
                    hoverinfo="text",
                )
            )
    fig_ccf.update_layout(
        title=f"{sample_id}: VAF vs Copy-Number-Calibrated CCF (with 95% Credible Intervals)",
        xaxis_title="Observed Variant Allele Frequency (VAF)",
        yaxis_title="Cancer Cell Fraction (CCF)",
        yaxis=dict(range=[0.0, 1.08]),
        template="plotly_white",
    )
    if write_html_files:
        p3 = output_dir / "ccf_distribution_and_clusters.html"
        fig_ccf.write_html(str(p3), include_plotlyjs="cdn")
        plot_files["ccf_distribution_plot"] = str(p3)

    # 4. Clone CCF Forest Plot (95% Credible Intervals + Burden)
    fig_forest = go.Figure()
    if clones:
        rev_cl = list(reversed(clones))
        fig_forest.add_trace(
            go.Scatter(
                x=[c.mean_ccf for c in rev_cl],
                y=[f"{c.clone_id} (n={c.mutation_count})" for c in rev_cl],
                mode="markers",
                marker=dict(size=14, color=[cmap.get(c.clone_id, COLOR_TAIL) for c in rev_cl]),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[max(0.0, c.ccf_ci_upper - c.mean_ccf) for c in rev_cl],
                    arrayminus=[max(0.0, c.mean_ccf - c.ccf_ci_lower) for c in rev_cl],
                ),
                hovertext=[f"{c.clone_label}<br>Timing: {c.timing_summary}" for c in rev_cl],
                hoverinfo="text",
            )
        )
    fig_forest.update_layout(
        title=f"{sample_id}: Clone CCF Estimates & 95% Credible Intervals",
        xaxis_title="Cancer Cell Fraction (CCF)",
        xaxis=dict(range=[0.0, 1.08]),
        template="plotly_white",
    )
    if write_html_files:
        p4 = output_dir / "clone_ccf_forest.html"
        fig_forest.write_html(str(p4), include_plotlyjs="cdn")
        plot_files["clone_ccf_forest_plot"] = str(p4)

    # 5. Nested Muller / Fishplot Clonal Architecture (Cross-Sectional Bulk Snapshot)
    fig_rib = go.Figure()
    fishplot_polygons: List[Dict[str, Any]] = []
    if clones and candidate_trees:
        primary = candidate_trees[0]
        children_map: Dict[str, List[str]] = {}
        parent_map: Dict[str, str] = {}
        for e in primary.edges:
            if e.parent_clone_id != "NORMAL_DIPLOID":
                children_map.setdefault(e.parent_clone_id, []).append(e.child_clone_id)
                parent_map[e.child_clone_id] = e.parent_clone_id

        root_id = primary.root_clone_id
        depths: Dict[str, int] = {root_id: 1}
        q = [root_id]
        while q:
            curr = q.pop(0)
            for ch in children_map.get(curr, []):
                depths[ch] = depths[curr] + 1
                q.append(ch)
        max_d = max(depths.values()) if depths else 1
        t_steps = list(range(0, max_d + 2))
        stage_labels = ["Normal (t0)"] + [f"Wave {i} (t{i})" for i in range(1, max_d + 1)] + ["Bulk Snapshot"]

        # Allocate strictly nested centered bands [y_bot, y_top] per node at every time t
        y_bands: Dict[str, Tuple[List[float], List[float]]] = {}

        def _alloc_band(nid: str, p_bot: List[float], p_top: List[float]) -> None:
            cl = clone_by_id[nid]
            d = depths[nid]
            my_bot: List[float] = []
            my_top: List[float] = []
            target_h = float(max(0.02, cl.mean_ccf))
            for t in t_steps:
                pb, pt = p_bot[t], p_top[t]
                avail = max(0.0, pt - pb)
                if t < d:
                    h = 0.0
                elif t == d:
                    h = min(avail, target_h * 0.65)
                else:
                    h = min(avail, target_h)
                mid = 0.5 * (pb + pt)
                my_bot.append(mid - 0.5 * h)
                my_top.append(mid + 0.5 * h)
            y_bands[nid] = (my_bot, my_top)

            kids = children_map.get(nid, [])
            if not kids:
                return
            # Reserve padding cleanly when siblings share the parent envelope
            kid_targets = [max(0.02, clone_by_id[k].mean_ccf) for k in kids]
            tot_kid = sum(kid_targets)
            # Slice [my_bot, my_top] proportionally when tot_kid > my_height, otherwise center inside
            sub_bots: Dict[str, List[float]] = {k: [] for k in kids}
            sub_tops: Dict[str, List[float]] = {k: [] for k in kids}
            for t in t_steps:
                mb, mt = my_bot[t], my_top[t]
                m_avail = max(0.0, mt - mb)
                if m_avail <= 1e-9 or t < d:
                    for k in kids:
                        sub_bots[k].append(0.5 * (mb + mt))
                        sub_tops[k].append(0.5 * (mb + mt))
                else:
                    scale = min(1.0, (m_avail * 0.94) / max(1e-9, tot_kid))
                    used_h = tot_kid * scale
                    cursor = mb + 0.5 * (m_avail - used_h)
                    for k, kt in zip(kids, kid_targets):
                        kh = kt * scale
                        sub_bots[k].append(cursor)
                        sub_tops[k].append(cursor + kh)
                        cursor += kh
            for k in kids:
                _alloc_band(k, sub_bots[k], sub_tops[k])

        full_bot = [0.5 if t == 0 else 0.0 for t in t_steps]
        full_top = [0.5 if t == 0 else 1.0 for t in t_steps]
        _alloc_band(root_id, full_bot, full_top)

        # Render outer parent first, nested subclonal children in BFS order
        bfs_order = [root_id]
        idx_q = 0
        while idx_q < len(bfs_order):
            bfs_order.extend(children_map.get(bfs_order[idx_q], []))
            idx_q += 1

        for nid in bfs_order:
            cl = clone_by_id[nid]
            yb, yt = y_bands[nid]
            poly_x = t_steps + list(reversed(t_steps))
            poly_y = yt + list(reversed(yb))
            col = cmap.get(nid, COLOR_TAIL)
            parent_lbl = parent_map.get(nid, "NORMAL_DIPLOID")
            excl_val = (primary.exclusive_clone_fractions or {}).get(
                cl.clone_id,
                max(0.0, cl.mean_ccf - sum(clone_by_id[k].mean_ccf for k in children_map.get(nid, []))),
            )
            fig_rib.add_trace(
                go.Scatter(
                    x=poly_x,
                    y=poly_y,
                    fill="toself",
                    fillcolor=col,
                    opacity=0.82 if cl.is_trunk else 0.90,
                    line=dict(width=1.5, color="#0F172A", shape="spline", smoothing=0.85),
                    mode="lines",
                    name=f"{cl.clone_id} (CCF {cl.mean_ccf:.2f} | Excl {excl_val:.2f})",
                    text=(
                        f"<b>{cl.clone_label}</b><br>"
                        f"Parent: {parent_lbl} | Inclusive CCF: {cl.mean_ccf:.3f} [{cl.ccf_ci_lower:.2f}-{cl.ccf_ci_upper:.2f}]<br>"
                        f"Exclusive Clone Fraction (parent minus children): {excl_val:.3f}<br>"
                        f"Mutations: {cl.mutation_count} | Genes: {', '.join(cl.genes[:5]) or 'NA'}"
                    ),
                    hoverinfo="text",
                )
            )
            fishplot_polygons.append({
                "clone_id": cl.clone_id,
                "parent_id": parent_lbl,
                "color": col,
                "x": poly_x,
                "y_top": yt,
                "y_bottom": yb,
                "mean_ccf": cl.mean_ccf,
                "inclusive_ccf": cl.mean_ccf,
                "exclusive_fraction": round(float(excl_val), 4),
            })

        fig_rib.update_xaxes(tickvals=t_steps, ticktext=stage_labels)

    fig_rib.update_layout(
        title=f"{sample_id}: Observed Baseline Nested Fishplot (Inferred Single-Sample Snapshot — NOT Longitudinal Observation)",
        xaxis_title="Inferred Relative Evolutionary Stage (Single-Sample Reconstruction)",
        yaxis_title="Nested Tumor Cell Population Fraction",
        yaxis=dict(range=[0.0, 1.04]),
        template="plotly_white",
        height=500,
    )
    if write_html_files:
        p5 = output_dir / "subclonal_architecture_ribbon.html"
        fig_rib.write_html(str(p5), include_plotlyjs="cdn")
        plot_files["subclonal_ribbon_plot"] = str(p5)
        p5_fish = output_dir / "subclonal_fishplot.html"
        fig_rib.write_html(str(p5_fish), include_plotlyjs="cdn")
        plot_files["subclonal_fishplot_plot"] = str(p5_fish)

    plot_data = {
        "hierarchical_tree": {
            "uniqueness_status": tree_uniqueness_status,
            "nodes": hierarchy_nodes_json,
            "edges": hierarchy_edges_json,
            "n_candidate_trees": len(candidate_trees),
        },
        "fishplot": fishplot_polygons,
        "clones": [c.to_dict() for c in clones],
        "variant_scatter": [
            {
                "id": v.normalized_variant_id,
                "gene": v.gene_symbol,
                "vaf": v.observed_vaf,
                "ccf": v.ccf_point_estimate,
                "clone_id": v.assigned_clone_id,
                "cn": f"{v.major_copy_number:.0f}+{v.minor_copy_number:.0f}",
                "multiplicity": v.estimated_multiplicity,
            }
            for v in evaluable
        ],
    }
    return plot_files, plot_data
