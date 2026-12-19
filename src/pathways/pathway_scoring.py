"""Network-aware Reactome pathway scoring, hierarchy handling, and Module 3 feature vector."""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import scipy.sparse as sp

from src.pathways.graph_builder import PathwayReferenceAssets
from src.schemas.pathway_results import DirectPathwayEvidence, NetworkPathwayEvidence


def build_normalized_pathway_weight_matrix(
    assets: PathwayReferenceAssets,
    size_norm_exponent: float = 1.0,
) -> sp.csr_matrix:
    """Build ``(M, N)`` CSR matrix normalizing each pathway by ``(mapped_size ** exponent)``."""
    sizes = np.maximum(assets.pathway_mapped_sizes.astype(np.float64), 1.0)
    inv_norm = np.where(
        assets.pathway_mapped_sizes > 0,
        1.0 / (sizes ** float(size_norm_exponent)),
        0.0,
    )
    return sp.diags(inv_norm, format="csr").dot(assets.pathway_membership).tocsr()


def compute_raw_network_pathway_scores(
    norm_pathway_matrix: sp.csr_matrix,
    propagated_scores: np.ndarray,
) -> np.ndarray:
    """Compute size-normalized network pathway scores for all pathways simultaneously."""
    if propagated_scores.ndim == 1:
        return np.asarray(norm_pathway_matrix.dot(propagated_scores), dtype=np.float64).ravel()
    return np.asarray(norm_pathway_matrix.dot(propagated_scores), dtype=np.float64)


def _get_ancestors(
    pid: str,
    reactome: Any,
    cache: Dict[str, Set[str]],
) -> Set[str]:
    if pid in cache:
        return cache[pid]
    anc: Set[str] = set()
    q: deque[str] = deque(reactome.pathways[pid].parent_ids if pid in reactome.pathways else [])
    while q:
        curr = q.popleft()
        if curr in anc:
            continue
        anc.add(curr)
        if curr in reactome.pathways:
            for p in reactome.pathways[curr].parent_ids:
                if p not in anc:
                    q.append(p)
    cache[pid] = anc
    return anc


def detect_hierarchy_redundancy(
    ordered_pids: List[str],
    assets: PathwayReferenceAssets,
    jaccard_threshold: float = 0.75,
) -> Dict[str, Optional[str]]:
    """Identify parent-child or highly overlapping lower-ranked pathways as hierarchy-redundant.

    Returns ``{pid: leading_redundant_pid_or_None}`` preserving ranking order.
    """
    redundant_with: Dict[str, Optional[str]] = {}
    accepted_leaders: List[str] = []
    anc_cache: Dict[str, Set[str]] = {}

    for pid in ordered_pids:
        genes_i = assets.reactome.pathways[pid].genes
        anc_i = _get_ancestors(pid, assets.reactome, anc_cache)
        matched_leader: Optional[str] = None
        for leader in accepted_leaders:
            genes_l = assets.reactome.pathways[leader].genes
            anc_l = _get_ancestors(leader, assets.reactome, anc_cache)
            is_ancestor_pair = (leader in anc_i) or (pid in anc_l)
            inter = len(genes_i & genes_l)
            union = len(genes_i | genes_l)
            jacc = (inter / union) if union > 0 else 0.0
            # Flag either high gene-set overlap OR nested parent-child with strong containment (>= 0.65 of smaller set)
            contain = inter / max(1, min(len(genes_i), len(genes_l)))
            if jacc >= jaccard_threshold or (is_ancestor_pair and contain >= 0.65):
                matched_leader = leader
                break
        redundant_with[pid] = matched_leader
        if matched_leader is None:
            accepted_leaders.append(pid)
    return redundant_with


def determine_pathway_confidence_and_class(
    direct_ev: DirectPathwayEvidence,
    net_ev: NetworkPathwayEvidence,
    eligible_tested: bool,
    q_threshold: float = 0.05,
    exploratory_p_threshold: float = 0.05,
    callable_bed_provided: bool = False,
) -> Tuple[str, str]:
    """Classify pathway confidence status and evidence origin without overstating probability."""
    has_direct = direct_ev.direct_mutated_gene_count > 0
    has_network = len(net_ev.network_supported_genes) > 0 and net_ev.raw_network_score > 0.0

    if has_direct and has_network:
        ev_class = "direct_and_network"
    elif has_network:
        ev_class = "network_inferred"
    else:
        ev_class = "direct_only"

    if not eligible_tested or (not has_direct and net_ev.raw_network_score <= 0.0):
        # Even if network RWR has no STRING seeds, preserve strong direct Reactome ORA evidence
        if has_direct and direct_ev.ora_q_value is not None and direct_ev.ora_q_value <= q_threshold:
            return "exploratory_hypothesis", "direct_only"
        if has_direct and direct_ev.direct_score > 0.0:
            return "uncertain_hypothesis", "direct_only"
        return "insufficient_evidence", ev_class

    q_net = net_ev.fdr_q_value
    p_net = net_ev.empirical_p_value
    q_ora = direct_ev.ora_q_value

    if q_net is not None and q_net <= q_threshold and (net_ev.ranking_stability is None or net_ev.ranking_stability >= 0.40):
        if direct_ev.gene_mapping_coverage >= 0.50:
            return "statistically_supported", ev_class
        return "uncertain_hypothesis", ev_class

    if (p_net is not None and p_net <= exploratory_p_threshold) or (q_ora is not None and q_ora <= q_threshold):
        if not callable_bed_provided and net_ev.normalized_enrichment_z is not None and net_ev.normalized_enrichment_z < 2.0:
            return "uncertain_hypothesis", ev_class
        return "exploratory_hypothesis", ev_class

    if has_direct or (net_ev.normalized_enrichment_z is not None and net_ev.normalized_enrichment_z > 0.0):
        return "uncertain_hypothesis", ev_class

    return "insufficient_evidence", ev_class


def build_fixed_order_feature_vector(
    assets: PathwayReferenceAssets,
    raw_network_scores: np.ndarray,
    z_scores: Dict[str, Optional[float]],
    q_values: Dict[str, Optional[float]],
    direct_evidence: Dict[str, DirectPathwayEvidence],
    empty_sample: bool,
) -> Tuple[List[str], Dict[str, Optional[float]]]:
    """Build deterministic fixed-order feature vector across ALL Reactome pathways for Module 3.

    Distinguishes true zero scores (e.g., valid sample with 0 hit in pathway) from
    unavailable features (``None`` when empty/unmappable sample or uncomputed z/q).
    """
    feature_names: List[str] = []
    feature_vector: Dict[str, Optional[float]] = {}

    for idx, pid in enumerate(assets.pathway_ids):
        f_net = f"pw_{pid}_net_score"
        f_z = f"pw_{pid}_z"
        f_q = f"pw_{pid}_fdr_q"
        f_dir = f"pw_{pid}_direct_score"
        feature_names.extend([f_net, f_z, f_q, f_dir])

        if empty_sample or assets.pathway_mapped_sizes[idx] == 0:
            feature_vector[f_net] = None
            feature_vector[f_z] = z_scores.get(pid) if not empty_sample else None
            feature_vector[f_q] = q_values.get(pid) if not empty_sample else None
            feature_vector[f_dir] = (
                None if (empty_sample or direct_evidence[pid].eligible_mapped_size == 0)
                else round(float(direct_evidence[pid].direct_score), 8)
            )
        else:
            feature_vector[f_net] = round(float(raw_network_scores[idx]), 8)
            zv = z_scores.get(pid)
            qv = q_values.get(pid)
            feature_vector[f_z] = round(float(zv), 6) if zv is not None and np.isfinite(zv) else None
            feature_vector[f_q] = round(float(qv), 8) if qv is not None and np.isfinite(qv) else None
            feature_vector[f_dir] = round(float(direct_evidence[pid].direct_score), 8)

    return feature_names, feature_vector
