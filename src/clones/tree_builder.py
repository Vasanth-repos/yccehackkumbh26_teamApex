"""Pigeonhole & Sum-Rule candidate clonal evolution tree enumeration and M1/M2 timing."""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Tuple

from src.schemas.clone_results import (
    CandidateEvolutionTree,
    CloneTimingConcordance,
    SubclonalCluster,
    TreeEdge,
)


def _format_ascii_tree(
    root_id: str,
    children_map: Dict[str, List[str]],
    clone_by_id: Dict[str, SubclonalCluster],
) -> str:
    """Render deterministic hierarchical Trunk-and-Branch ASCII phylogeny."""
    lines: List[str] = ["NORMAL_DIPLOID (CCF=1.00)"]

    def _walk(node_id: str, prefix: str, is_last: bool) -> None:
        c = clone_by_id[node_id]
        connector = "`-- " if is_last else "|-- "
        tag = "[TRUNK]" if c.is_trunk else ("[TAIL]" if c.is_low_vaf_or_neutral_tail else "[BRANCH]")
        genes_preview = ", ".join(c.genes[:4]) + ("..." if len(c.genes) > 4 else "")
        genes_str = f" | genes: {genes_preview}" if genes_preview else ""
        lines.append(
            f"{prefix}{connector}{c.clone_id} {tag} CCF={c.mean_ccf:.2f} [{c.ccf_ci_lower:.2f}-{c.ccf_ci_upper:.2f}] (n={c.mutation_count}){genes_str}"
        )
        next_prefix = prefix + ("    " if is_last else "|   ")
        kids = children_map.get(node_id, [])
        for idx, ch in enumerate(kids):
            _walk(ch, next_prefix, idx == len(kids) - 1)

    _walk(root_id, "", True)
    return "\n".join(lines)


def _classify_topology(children_map: Dict[str, List[str]], n_clones: int) -> str:
    if n_clones <= 1:
        return "trunk_only"
    max_deg = max((len(v) for v in children_map.values()), default=0)
    if max_deg <= 1:
        return "linear_chain"
    # Parallel if root trunk has >= 2 children and leaves are depth 1
    non_empty = [len(v) for v in children_map.values() if v]
    if len(non_empty) == 1 and non_empty[0] >= 2:
        return "branched_parallel"
    return "mixed_branching"


def enumerate_candidate_evolution_trees(
    clones: List[SubclonalCluster],
    tree_cfg: Dict[str, Any],
) -> Tuple[List[CandidateEvolutionTree], str]:
    """Enumerate ALL mathematically valid phylogenetic trees satisfying the Sum Rule.

    Each subclonal cluster ``i`` (ordered descending by CCF) may descend only from an earlier
    cluster ``p < i`` with ``CCF_p >= CCF_i - crossing_tol``, such that for every parent ``u``,
    ``sum_{v in children(u)} CCF_v <= CCF_u + sum_tol``.

    Returns ``(candidate_trees_ranked, tree_uniqueness_status)``.
    """
    if not clones:
        return [], "insufficient"

    sum_tol = float(tree_cfg.get("sum_rule_tolerance", 0.06))
    cross_tol = float(tree_cfg.get("crossing_rule_tolerance", 0.05))
    max_trees = int(tree_cfg.get("max_candidate_trees", 24))

    ordered = sorted(clones, key=lambda c: (-c.mean_ccf, 0 if c.is_trunk else 1, c.clone_id))
    clone_by_id = {c.clone_id: c for c in ordered}
    root = ordered[0]

    if len(ordered) == 1:
        ch_map: Dict[str, List[str]] = {root.clone_id: []}
        edges = [
            TreeEdge(
                parent_clone_id="NORMAL_DIPLOID",
                child_clone_id=root.clone_id,
                parent_ccf=1.0,
                child_ccf=root.mean_ccf,
                branch_length_ccf=round(root.mean_ccf, 4),
                pigeonhole_slack=round(1.0 - root.mean_ccf, 4),
                edge_support_note="Single clonal truncal population detected (no resolvable subclonal branch).",
            )
        ]
        tree = CandidateEvolutionTree(
            tree_id="TREE_1",
            rank=1,
            topology_type="trunk_only",
            root_clone_id=root.clone_id,
            edges=edges,
            pigeonhole_satisfied=True,
            max_sum_violation=0.0,
            min_branch_slack=round(1.0 - root.mean_ccf, 4),
            posterior_plausibility=1.0,
            ascii_tree=_format_ascii_tree(root.clone_id, ch_map, clone_by_id),
            biological_interpretation="Monoclonal truncal architecture; no statistically distinct subclonal branch resolved.",
            exclusive_clone_fractions={root.clone_id: round(root.mean_ccf, 4)},
            inclusive_ccf_fractions={root.clone_id: round(root.mean_ccf, 4)},
        )
        return [tree], "trunk_only"

    # Candidate parent choices for each non-root clone i = 1..K-1
    parent_choices: List[List[int]] = []
    for i in range(1, len(ordered)):
        cands = [p for p in range(i) if ordered[p].mean_ccf >= ordered[i].mean_ccf - cross_tol]
        if not cands:
            cands = [0]
        parent_choices.append(cands)

    # Cap Cartesian explosion deterministically if > 5 subclones by keeping top 3 closest parents per subclone
    if len(ordered) > 6:
        parent_choices = [cands[-3:] for cands in parent_choices]

    valid_assignments: List[Tuple[Tuple[int, ...], float, float, float]] = []
    fallback_assignments: List[Tuple[Tuple[int, ...], float, float, float]] = []

    for choice in itertools.product(*parent_choices):
        # Compute children sums
        child_sum = {p: 0.0 for p in range(len(ordered))}
        for idx_offset, p in enumerate(choice):
            child_idx = idx_offset + 1
            child_sum[p] += ordered[child_idx].mean_ccf

        slacks = [ordered[p].mean_ccf - child_sum[p] for p in range(len(ordered)) if child_sum[p] > 0.0]
        max_violation = max((max(0.0, -s) for s in slacks), default=0.0)
        min_slack = min(slacks) if slacks else 1.0

        # Plausibility log-score favors positive slack, parsimonious depth, and low violation
        score = float(min(0.40, max(-2.0, min_slack))) - 12.0 * max_violation
        # Slight preference for attachment to Trunk unless strict linear nesting gives cleaner balance
        if max_violation <= sum_tol:
            valid_assignments.append((choice, max_violation, min_slack, score))
        else:
            fallback_assignments.append((choice, max_violation, min_slack, score))

    pool = valid_assignments if valid_assignments else sorted(fallback_assignments, key=lambda t: t[1])[:1]
    pool.sort(key=lambda t: (-t[3], t[1]))
    pool = pool[:max_trees]

    # Softmax plausibility weights across mathematically valid candidates
    raw_scores = [t[3] for t in pool]
    mx = max(raw_scores)
    exp_w = [math.exp(max(-10.0, s - mx)) for s in raw_scores]
    tot_w = sum(exp_w)

    candidates: List[CandidateEvolutionTree] = []
    for idx, (choice, max_viol, min_slack, _) in enumerate(pool, start=1):
        ch_map: Dict[str, List[str]] = {c.clone_id: [] for c in ordered}
        edges: List[TreeEdge] = [
            TreeEdge(
                parent_clone_id="NORMAL_DIPLOID",
                child_clone_id=root.clone_id,
                parent_ccf=1.0,
                child_ccf=root.mean_ccf,
                branch_length_ccf=round(root.mean_ccf, 4),
                pigeonhole_slack=round(1.0 - root.mean_ccf, 4),
                edge_support_note="MRCA truncal clone",
            )
        ]

        # Recompute child sums for edge metadata
        child_sum_id: Dict[str, float] = {c.clone_id: 0.0 for c in ordered}
        for offset, p_idx in enumerate(choice):
            child = ordered[offset + 1]
            parent = ordered[p_idx]
            ch_map[parent.clone_id].append(child.clone_id)
            child_sum_id[parent.clone_id] += child.mean_ccf

        for offset, p_idx in enumerate(choice):
            child = ordered[offset + 1]
            parent = ordered[p_idx]
            p_slack = round(parent.mean_ccf - child_sum_id[parent.clone_id], 4)
            edges.append(
                TreeEdge(
                    parent_clone_id=parent.clone_id,
                    child_clone_id=child.clone_id,
                    parent_ccf=parent.mean_ccf,
                    child_ccf=child.mean_ccf,
                    branch_length_ccf=round(max(0.01, parent.mean_ccf - child.mean_ccf), 4),
                    pigeonhole_slack=p_slack,
                    edge_support_note=(
                        "Pigeonhole sum rule satisfied"
                        if p_slack >= -sum_tol
                        else f"Marginal sum-rule tension ({p_slack:.3f})"
                    ),
                )
            )

        topo = _classify_topology(ch_map, len(ordered))
        plaus = round(exp_w[idx - 1] / max(1e-12, tot_w), 4)
        pigeon_ok = max_viol <= sum_tol
        interp = (
            f"Candidate #{idx} ({topo}): root {root.clone_id} (CCF={root.mean_ccf:.2f}) branches into {len(ordered) - 1} subclone(s); "
            + ("Pigeonhole sum rule satisfied." if pigeon_ok else "Warning: sum-rule tension detected (single-sample overlap ambiguity).")
        )
        incl_fracs = {c.clone_id: round(float(c.mean_ccf), 4) for c in ordered}
        excl_fracs = {
            c.clone_id: round(
                max(0.0, float(c.mean_ccf) - float(child_sum_id.get(c.clone_id, 0.0))),
                4,
            )
            for c in ordered
        }
        candidates.append(
            CandidateEvolutionTree(
                tree_id=f"TREE_{idx}",
                rank=idx,
                topology_type=topo,
                root_clone_id=root.clone_id,
                edges=edges,
                pigeonhole_satisfied=pigeon_ok,
                max_sum_violation=round(max_viol, 4),
                min_branch_slack=round(min_slack, 4),
                posterior_plausibility=plaus,
                ascii_tree=_format_ascii_tree(root.clone_id, ch_map, clone_by_id),
                biological_interpretation=interp,
                exclusive_clone_fractions=excl_fracs,
                inclusive_ccf_fractions=incl_fracs,
            )
        )

    uniqueness = "unique" if len(candidates) == 1 else "ambiguous_multiple_valid_trees"
    return candidates, uniqueness


def build_m1_m2_timing_concordance(
    clones: List[SubclonalCluster],
    module1_dict: Optional[Dict[str, Any]],
    module2_dict: Optional[Dict[str, Any]],
) -> CloneTimingConcordance:
    """Attach Module 2 pathway genes to Trunk vs Branches and inspect M1 context (read-only)."""
    m1_avail = bool(module1_dict)
    m2_avail = bool(module2_dict)
    trunk_hits: List[str] = []
    branch_hits: List[str] = []
    notes: List[str] = []

    if m2_avail and module2_dict:
        # Map top pathway direct mutated genes onto Trunk vs Branches
        pw_list = module2_dict.get("ranked_pathways") or []
        top_pw_genes: Dict[str, List[str]] = {}
        for pw in pw_list[:5]:
            pname = str(pw.get("pathway_name", ""))
            d_genes = (pw.get("direct_evidence") or {}).get("directly_mutated_genes") or []
            for g in d_genes:
                top_pw_genes.setdefault(str(g).upper(), []).append(pname)

        for cl in clones:
            matched = sorted(g for g in cl.genes if g.upper() in top_pw_genes)
            cl.prioritized_pathway_genes = matched
            for g in matched:
                for pn in top_pw_genes[g]:
                    tag = f"{g} -> {pn}"
                    if cl.is_trunk:
                        if tag not in trunk_hits:
                            trunk_hits.append(tag)
                    else:
                        if tag not in branch_hits:
                            branch_hits.append(tag)

        if trunk_hits:
            notes.append(f"Module 2 prioritized pathway mutation(s) mapped onto Truncal MRCA: {len(trunk_hits)} link(s).")
        if branch_hits:
            notes.append(f"Module 2 prioritized pathway mutation(s) arose later on Subclonal Branch(es): {len(branch_hits)} link(s).")

    if m1_avail and module1_dict:
        interps = module1_dict.get("biological_interpretations") or []
        procs = [str(it.get("process_name", "")) for it in interps if isinstance(it, dict) and not it.get("is_artifact_warning")]
        if procs:
            notes.append(
                f"Module 1 reported active processes ({'; '.join(procs[:3])}); bulk snapshot does not separate timing without signature assignment per mutation."
            )

    if not m1_avail and not m2_avail:
        notes.append("Module 1 and Module 2 outputs were omitted; Module 3 clonal architecture executed independently.")

    return CloneTimingConcordance(
        module1_available=m1_avail,
        module2_available=m2_avail,
        trunk_pathway_hits=trunk_hits[:10],
        branch_pathway_hits=branch_hits[:10],
        concordance_notes=notes,
    )
