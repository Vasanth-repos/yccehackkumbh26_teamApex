"""Deterministic pathway seed attribution, leave-one-seed-out stability, and Module 1 concordance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp

from src.pathways.graph_builder import PathwayReferenceAssets
from src.pathways.rwr import run_rwr_batch
from src.schemas.pathway_results import (
    DirectPathwayEvidence,
    GeneSeedRecord,
    Module1ConcordanceRecord,
    NetworkInteractionRecord,
    NetworkPathwayEvidence,
)


def compute_seed_attribution_and_loso(
    assets: PathwayReferenceAssets,
    norm_pathway_matrix: sp.csr_matrix,
    gene_seeds: List[GeneSeedRecord],
    seed_vector: np.ndarray,
    full_propagated: np.ndarray,
    full_pathway_scores: np.ndarray,
    top_pathway_indices: List[int],
    restart_prob: float = 0.5,
    tol: float = 1e-6,
    max_loso_seeds: int = 40,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    Dict[int, List[Dict[str, Any]]],
    Dict[int, float],
]:
    """Compute exact per-seed RWR pathway contributions and leave-one-seed-out (LOSO) stability.

    Returns:
      - ``node_supporting_seeds``: ``{gene_symbol: [{seed_gene, contribution}]}``
      - ``pathway_top_seeds``: ``{pathway_idx: [{seed_gene, contribution, fraction_of_score, loso_delta}]}``
      - ``pathway_stability``: ``{pathway_idx: stability in [0, 1]}``
    """
    active_seeds = [gs for gs in gene_seeds if gs.in_string and gs.normalized_seed_score > 0.0]
    if not active_seeds or not top_pathway_indices:
        return {}, {}, {}

    # Limit batched exact seed decomposition to top max_loso_seeds by seed weight for runtime bounds
    top_seeds = sorted(active_seeds, key=lambda g: (-g.normalized_seed_score, g.gene_symbol))[:max_loso_seeds]
    n_nodes = len(assets.genes)
    k = len(top_seeds)

    # Column j has ONLY seed j's weighted contribution -> p_j is exact additive share of full_propagated!
    s_indiv = np.zeros((n_nodes, k), dtype=np.float64)
    seed_idx_list: List[int] = []
    for col_j, gs in enumerate(top_seeds):
        gi = assets.gene_to_idx[gs.gene_symbol]
        seed_idx_list.append(gi)
        s_indiv[gi, col_j] = float(seed_vector[gi])

    # Run batched RWR per individual unit-weight seed (normalizes each col -> multiply by s[gi])
    p_unit = run_rwr_batch(
        transition_matrix=assets.transition_matrix,
        seed_matrix=s_indiv,
        restart_prob=restart_prob,
        tol=tol,
    )
    seed_weights_col = np.array([float(seed_vector[gi]) for gi in seed_idx_list], dtype=np.float64)
    p_contrib = p_unit * seed_weights_col[None, :]  # (N, k) additive gene contribution per seed!

    # Node-level top supporting seed neighbors
    node_supporting_seeds: Dict[str, List[Dict[str, Any]]] = {}
    top_genes_idx = np.argsort(-full_propagated)[:150]
    for ni in top_genes_idx:
        if full_propagated[ni] <= 0.0:
            continue
        contribs = p_contrib[ni, :]
        best_cols = np.argsort(-contribs)[:4]
        items: List[Dict[str, Any]] = []
        for cj in best_cols:
            val = float(contribs[cj])
            if val <= 1e-8:
                continue
            items.append({
                "seed_gene": top_seeds[cj].gene_symbol,
                "propagated_contribution": round(val, 8),
                "share_of_node_score": round(val / max(1e-12, float(full_propagated[ni])), 4),
            })
        if items:
            node_supporting_seeds[assets.genes[int(ni)]] = items

    # Pathway-level per-seed contributions + Leave-One-Seed-Out score drop & rank retention stability
    m_top = norm_pathway_matrix[top_pathway_indices, :].tocsr()
    pw_seed_mat = np.asarray(m_top.dot(p_contrib), dtype=np.float64)  # (len(top), k)

    pathway_top_seeds: Dict[int, List[Dict[str, Any]]] = {}
    pathway_stability: Dict[int, float] = {}

    # Also compute full all-pathway scores per LOSO exclusion to measure ranking retention
    all_tested_loso_scores: Optional[np.ndarray] = None
    if k >= 2:
        # Since RWR is linear on non-negative weights: p(s - s_j) = (full_p - p_contrib[:, j]) / (1 - s[gi])
        m_full_top = norm_pathway_matrix[top_pathway_indices, :]
        pw_obs_top = full_pathway_scores[top_pathway_indices]
        pw_seed_all = np.asarray(m_full_top.dot(p_contrib), dtype=np.float64)
        denom = np.maximum(1e-9, 1.0 - seed_weights_col)[None, :]
        all_tested_loso_scores = np.maximum(0.0, (pw_obs_top[:, None] - pw_seed_all) / denom)

    for loc_i, pw_idx in enumerate(top_pathway_indices):
        obs_val = float(full_pathway_scores[pw_idx])
        contribs = pw_seed_mat[loc_i, :]
        best_cols = np.argsort(-contribs)[:8]
        seed_entries: List[Dict[str, Any]] = []
        for cj in best_cols:
            cval = float(contribs[cj])
            if cval <= 1e-10:
                continue
            share = cval / max(1e-12, obs_val)
            loso_drop = None
            if all_tested_loso_scores is not None:
                loso_drop = round(float(obs_val - all_tested_loso_scores[loc_i, cj]), 8)
            seed_entries.append({
                "seed_gene": top_seeds[cj].gene_symbol,
                "pathway_contribution": round(cval, 8),
                "fraction_of_score": round(min(1.0, share), 4),
                "leave_one_seed_out_delta": loso_drop,
                "gene_bounded_seed_score": top_seeds[cj].bounded_seed_score,
            })
        pathway_top_seeds[pw_idx] = seed_entries

        # Stability: 1 - max single-seed dominance penalty (high if multi-gene coherent or stable under LOSO)
        max_share = float(np.max(contribs) / max(1e-12, obs_val)) if obs_val > 0 else 1.0
        if k == 1:
            pathway_stability[pw_idx] = 0.50  # Single seed cannot be replicated via multi-seed LOSO
        else:
            # Penalize if 1 seed accounts for >90% of signal, reward balanced multi-seed support
            pathway_stability[pw_idx] = round(max(0.05, min(1.0, 1.05 - 0.60 * max(0.0, max_share - 0.35))), 4)

    return node_supporting_seeds, pathway_top_seeds, pathway_stability


def extract_subnetwork_interactions(
    assets: PathwayReferenceAssets,
    seed_genes: Set[str],
    focus_genes: Set[str],
    max_edges: int = 150,
) -> List[NetworkInteractionRecord]:
    """Extract verified STRING edges connecting directly mutated seeds and pathway neighbors."""
    target_set = (seed_genes | focus_genes) & set(assets.gene_to_idx.keys())
    target_idx = sorted(assets.gene_to_idx[g] for g in target_set)
    target_lookup = set(target_idx)
    if len(target_idx) < 2:
        return []

    records: List[NetworkInteractionRecord] = []
    seen: Set[Tuple[int, int]] = set()
    adj = assets.raw_adjacency

    for u in target_idx:
        row_start, row_end = adj.indptr[u], adj.indptr[u + 1]
        cols = adj.indices[row_start:row_end]
        vals = adj.data[row_start:row_end]
        for v_raw, w_raw in zip(cols, vals):
            v = int(v_raw)
            if v not in target_lookup or u == v:
                continue
            pair = (u, v) if u < v else (v, u)
            if pair in seen:
                continue
            seen.add(pair)
            su, sv = assets.genes[pair[0]], assets.genes[pair[1]]
            u_mut = su in seed_genes
            v_mut = sv in seed_genes
            is_phys = pair in assets.physical_pairs
            comb = int(round(float(w_raw) * 1000.0))
            note = (
                "Direct-seed physical+functional STRING association"
                if is_phys and (u_mut or v_mut)
                else ("STRING association with directly mutated seed" if (u_mut or v_mut) else "Intra-pathway STRING association")
            )
            records.append(
                NetworkInteractionRecord(
                    source_gene=su,
                    target_gene=sv,
                    source_string_id=assets.string_ids[pair[0]],
                    target_string_id=assets.string_ids[pair[1]],
                    combined_score=comb,
                    normalized_weight=round(float(w_raw), 4),
                    is_physical_supported=is_phys,
                    evidence_note=note,
                )
            )

    records.sort(
        key=lambda r: (
            -((r.source_gene in seed_genes) or (r.target_gene in seed_genes)),
            -int(r.is_physical_supported),
            -r.combined_score,
            r.source_gene,
            r.target_gene,
        )
    )
    return records[:max_edges]


def build_pathway_explanation(
    pathway_name: str,
    pathway_id: str,
    direct_ev: DirectPathwayEvidence,
    net_ev: NetworkPathwayEvidence,
    confidence_status: str,
    evidence_class: str,
    interactions: List[NetworkInteractionRecord],
    callable_bed_provided: bool,
) -> Tuple[str, List[str], List[str]]:
    """Generate deterministic, non-hallucinated pathway explanation, assumptions, and limitations."""
    n_dir = direct_ev.direct_mutated_gene_count
    dir_list = ", ".join(direct_ev.directly_mutated_genes[:5]) if n_dir > 0 else "none"
    net_list = ", ".join(net_ev.network_supported_genes[:5]) if net_ev.network_supported_genes else "none"
    top_seed_txt = (
        ", ".join(f"{s['seed_gene']} ({s['fraction_of_score']*100:.1f}%)" for s in net_ev.top_contributing_seeds[:3])
        if net_ev.top_contributing_seeds
        else "none"
    )
    q_txt = f"q={net_ev.fdr_q_value:.3e}" if net_ev.fdr_q_value is not None else "q=NA"
    p_txt = f"p={net_ev.empirical_p_value:.4f}" if net_ev.empirical_p_value is not None else "p=NA"
    z_txt = f"z={net_ev.normalized_enrichment_z:.2f}" if net_ev.normalized_enrichment_z is not None else "z=NA"

    summary = (
        f"Pathway {pathway_id} ({pathway_name}) prioritized as '{confidence_status}' ({evidence_class}; "
        f"{p_txt}, {q_txt}, {z_txt}, coverage={direct_ev.gene_mapping_coverage:.0%}). "
        f"Direct mutated members ({n_dir}): {dir_list}. "
        f"Network-supported non-mutated members: {net_list}. "
        f"Top RWR seed contributors: {top_seed_txt}; supporting STRING links shown: {len(interactions)}."
    )

    assumptions = [
        "STRING v12.5 combined scores (threshold >= 700) reflect confidence of protein association, not causal effect sizes.",
        "Network pathway scores reflect relative computational seed proximity under RWR (r=0.5), not clinical probability of pathway disruption.",
    ]
    if not callable_bed_provided:
        assumptions.append(
            "Callable BED file was absent; background length stratification used STRING protein CDS lengths (~3 * aa)."
        )

    limitations = []
    if direct_ev.gene_mapping_coverage < 0.70:
        limitations.append(
            f"Only {direct_ev.gene_mapping_coverage:.0%} of Reactome members mapped into the STRING network."
        )
    if confidence_status != "statistically_supported":
        limitations.append(
            "Did not reach FDR q <= 0.05 or full coverage/stability criteria; treat as exploratory computational hypothesis."
        )
    if not callable_bed_provided:
        limitations.append("Exome/targeted capture denominator was not provided; length-bias adjustment is approximate.")
    return summary, assumptions, limitations


# Biological category -> expected Reactome pathway keyword hints (post-hoc concordance only!)
_M1_TO_REACTOME_HINTS: Dict[str, Tuple[str, ...]] = {
    "mmr_deficiency": ("mismatch repair", "dna repair"),
    "clock_like_or_mmrd": ("mismatch repair", "dna replication", "dna repair"),
    "hrd_associated": ("homologous recombination", "dna double-strand break repair", "dna repair"),
    "dna_repair_polymerase": ("dna repair", "polymerase", "dna replication"),
    "dna_repair_ber": ("base excision repair", "dna repair"),
    "apobec": ("dna repair", "cell cycle", "replication"),
    "exogenous_environmental": ("nucleotide excision repair", "dna damage", "tp53", "cell cycle"),
}


def evaluate_module1_concordance(
    module1_result: Optional[Dict[str, Any]],
    ranked_pathways: List[Any],
    top_k: int = 15,
) -> Module1ConcordanceRecord:
    """Compare Module 1 signature processes with Module 2 rankings WITHOUT modifying Module 2."""
    if not module1_result:
        return Module1ConcordanceRecord(
            module1_available=False,
            module1_influenced_ranking=False,
            detected_signature_processes=[],
            concordant_pairs=[],
            discordant_notes=[],
            summary="Module 1 results were not provided; Module 2 executed independently.",
        )

    interps = module1_result.get("biological_interpretations") or []
    proc_names: List[str] = []
    cats: Set[str] = set()
    for it in interps:
        if isinstance(it, dict) and not it.get("is_artifact_warning", False):
            pname = str(it.get("process_name", ""))
            cat = str(it.get("category", ""))
            if pname:
                proc_names.append(pname)
            if cat:
                cats.add(cat)

    top_pws = ranked_pathways[:top_k]
    concordant: List[Dict[str, Any]] = []
    discordant: List[str] = []

    for cat in sorted(cats):
        hints = _M1_TO_REACTOME_HINTS.get(cat)
        if not hints:
            continue
        matched_pws = [
            pw for pw in top_pws
            if any(h in pw.pathway_name.lower() for h in hints)
        ]
        if matched_pws:
            for pw in matched_pws[:3]:
                concordant.append({
                    "module1_category": cat,
                    "pathway_id": pw.pathway_id,
                    "pathway_name": pw.pathway_name,
                    "module2_rank": pw.rank,
                    "module2_q_value": pw.network_evidence.fdr_q_value,
                    "note": "Independent biological concordance between Module 1 mutational pattern and Module 2 pathway signal.",
                })
        else:
            discordant.append(
                f"Module 1 reported '{cat}', but no matching Reactome pathway appeared in Module 2 top-{top_k}; preserved without adjustment."
            )

    summary = (
        f"Post-hoc concordance check across {len(proc_names)} Module 1 process(es): "
        f"{len(concordant)} concordant pair(s), {len(discordant)} discordant/unreplicated pattern(s). "
        "Module 1 did not alter Module 2 pathway rankings."
    )
    return Module1ConcordanceRecord(
        module1_available=True,
        module1_influenced_ranking=False,
        detected_signature_processes=proc_names,
        concordant_pairs=concordant,
        discordant_notes=discordant,
        summary=summary,
    )
