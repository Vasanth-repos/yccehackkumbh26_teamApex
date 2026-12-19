"""Independent direct Reactome pathway aggregation, hypergeometric ORA, and optional GSEApy comparator."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

from src.pathways.reactome_loader import ReactomeReference
from src.schemas.pathway_results import DirectPathwayEvidence, GeneSeedRecord


def compute_direct_pathway_enrichment(
    gene_seeds: List[GeneSeedRecord],
    reactome: ReactomeReference,
    min_pathway_size: int = 5,
    max_pathway_size: int = 500,
    background_genes: Optional[Set[str]] = None,
) -> Tuple[Dict[str, DirectPathwayEvidence], Dict[str, Any]]:
    """Evaluate every Reactome pathway directly using mutated member genes (including non-STRING genes).

    Returns ``(evidence_by_pathway_id, summary_metadata)``.
    """
    # Universe is all human mappable genes in Reactome (or custom callable background intersected/united cleanly)
    universe = set(reactome.all_reactome_genes)
    if background_genes:
        universe = universe & {g.upper() for g in background_genes}
    if not universe:
        universe = set(reactome.all_reactome_genes)

    seed_by_gene: Dict[str, GeneSeedRecord] = {
        gs.gene_symbol: gs
        for gs in gene_seeds
        if gs.gene_symbol in reactome.all_reactome_genes and float(gs.bounded_seed_score) > 0.0
    }
    mutated_in_universe = {g for g in seed_by_gene if g in universe}
    # Distinct functionally weighted mutated genes (or all retained coding genes with positive or >=0 weight)
    n_universe = len(universe)
    n_mutated = len(mutated_in_universe)

    tested_pids: List[str] = []
    tested_pvals: List[float] = []
    evidence: Dict[str, DirectPathwayEvidence] = {}

    for pid in sorted(reactome.pathways.keys()):
        pinfo = reactome.pathways[pid]
        eligible = pinfo.genes & universe
        m_size = len(eligible)
        total_size = len(pinfo.genes)
        hits = sorted(eligible & mutated_in_universe)
        k_hits = len(hits)
        weighted_hits = float(sum(seed_by_gene[g].bounded_seed_score for g in hits))
        direct_score = float(weighted_hits / max(1, m_size)) if k_hits > 0 else 0.0
        coverage = float(m_size / max(1, total_size))

        p_val: Optional[float] = None
        is_tested = (
            n_mutated > 0
            and m_size >= min_pathway_size
            and m_size <= max_pathway_size
            and k_hits > 0
        )
        if is_tested:
            # Exact right-tailed hypergeometric survival function: P(X >= k_hits)
            p_val = float(hypergeom.sf(k_hits - 1, n_universe, m_size, n_mutated))
            tested_pids.append(pid)
            tested_pvals.append(min(1.0, max(0.0, p_val)))

        evidence[pid] = DirectPathwayEvidence(
            pathway_id=pid,
            pathway_name=pinfo.pathway_name,
            eligible_mapped_size=m_size,
            reactome_total_size=total_size,
            direct_mutated_gene_count=k_hits,
            weighted_mutation_hits=round(weighted_hits, 6),
            direct_score=round(direct_score, 8),
            gene_mapping_coverage=round(coverage, 4),
            ora_p_value=p_val,
            ora_q_value=None,
            directly_mutated_genes=hits,
        )

    if tested_pvals:
        _, qvals, _, _ = multipletests(np.asarray(tested_pvals, dtype=np.float64), method="fdr_bh")
        for pid, qv in zip(tested_pids, qvals):
            evidence[pid].ora_q_value = float(qv)

    meta = {
        "background_gene_count": n_universe,
        "mutated_genes_in_background": n_mutated,
        "pathways_tested_ora": len(tested_pids),
    }
    return evidence, meta


def run_gseapy_direct_comparison(
    mutated_genes: List[str],
    reactome: ReactomeReference,
    background_genes: Optional[Set[str]] = None,
    cutoff: float = 1.0,
) -> Dict[str, Any]:
    """Optional independent direct ORA comparator via GSEApy using local Reactome gene sets.

    Strictly offline: passes local ``gene_sets`` dictionary and ``background`` set.
    """
    clean_genes = sorted({g.strip().upper() for g in mutated_genes if g and g.strip()})
    if not clean_genes:
        return {"available": True, "executed": False, "reason": "no_mutated_genes", "top_results": []}
    try:
        import gseapy as gp
    except ImportError as exc:
        return {"available": False, "executed": False, "reason": str(exc), "top_results": []}

    local_gene_sets = {
        f"{pinfo.pathway_id}::{pinfo.pathway_name}": sorted(pinfo.genes)
        for pinfo in reactome.pathways.values()
        if len(pinfo.genes) >= 5
    }
    bg = sorted(background_genes or reactome.all_reactome_genes)
    enr = gp.enrich(
        gene_list=clean_genes,
        gene_sets=local_gene_sets,
        background=bg,
        outdir=None,
        cutoff=cutoff,
        verbose=False,
    )
    res_df = enr.results
    top_rows: List[Dict[str, Any]] = []
    if res_df is not None and not res_df.empty:
        res_sorted = res_df.sort_values(["Adjusted P-value", "P-value"], ascending=[True, True]).head(10)
        for _, row in res_sorted.iterrows():
            term = str(row.get("Term", ""))
            pid, pname = term.split("::", 1) if "::" in term else ("", term)
            top_rows.append({
                "pathway_id": pid,
                "pathway_name": pname,
                "p_value": float(row["P-value"]),
                "adjusted_p_value": float(row["Adjusted P-value"]),
                "overlap": str(row.get("Overlap", "")),
                "genes": str(row.get("Genes", "")),
            })
    return {
        "available": True,
        "executed": True,
        "gseapy_version": getattr(gp, "__version__", "unknown"),
        "top_results": top_rows,
    }
