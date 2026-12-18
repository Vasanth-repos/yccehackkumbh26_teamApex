"""Reactome pathway enrichment, impact-weighted scoring, and network propagation."""

from __future__ import annotations

import math
import pathlib
import zipfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scipy.stats import hypergeom

from src.schemas.module2_results import (
    AnnotatedVariant,
    PathwayPrioritizationRecord,
    StringGraphSummary,
)


class ReactomeDatabase:
    """In-memory Homo sapiens Reactome pathway definitions and hierarchy."""

    def __init__(self) -> None:
        self.pathway_names: Dict[str, str] = {}
        self.pathway_genes: Dict[str, set[str]] = {}
        self.top_level_map: Dict[str, str] = {}
        self.parent_to_children: Dict[str, List[str]] = {}
        self.gene_universe: set[str] = set()
        self.available: bool = False
        self.sources: List[str] = []


def load_reactome_database(
    repo_root: pathlib.Path,
    pathways_txt: Optional[str | pathlib.Path] = None,
    relations_txt: Optional[str | pathlib.Path] = None,
    gmt_zip: Optional[str | pathlib.Path] = None,
    complex_txt: Optional[str | pathlib.Path] = None,
    ewas_txt: Optional[str | pathlib.Path] = None,
    species_prefix: str = "R-HSA-",
) -> ReactomeDatabase:
    """Load human Reactome pathway definitions, hierarchy, and GMT gene sets."""
    def _res(p: Optional[str | pathlib.Path], default_rel: str) -> pathlib.Path:
        cand = pathlib.Path(p) if p else repo_root / default_rel
        return cand if cand.is_absolute() else repo_root / cand

    db = ReactomeDatabase()
    p_file = _res(pathways_txt, "ReactomePathways.txt")
    r_file = _res(relations_txt, "ReactomePathwaysRelation.txt")
    g_file = _res(gmt_zip, "ReactomePathways.gmt.zip")
    c_file = _res(complex_txt, "Complex_2_Pathway_human.txt")
    e_file = _res(ewas_txt, "Ewas2Pathway_human.txt")

    if p_file.exists() and p_file.stat().st_size > 200:
        db.sources.append(p_file.name)
        with open(p_file, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2 and parts[0].startswith(species_prefix):
                    db.pathway_names[parts[0].strip()] = parts[1].strip()

    if r_file.exists() and r_file.stat().st_size > 200:
        db.sources.append(r_file.name)
        with open(r_file, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2 and parts[0].startswith(species_prefix) and parts[1].startswith(species_prefix):
                    db.parent_to_children.setdefault(parts[0].strip(), []).append(parts[1].strip())

    for map_file in (c_file, e_file):
        if map_file.exists() and map_file.stat().st_size > 200:
            db.sources.append(map_file.name)
            with open(map_file, "rt", encoding="utf-8", errors="replace") as fh:
                fh.readline()
                for line in fh:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) >= 3 and parts[1].startswith(species_prefix):
                        pid = parts[1].strip()
                        top_id = parts[2].strip()
                        if pid not in db.top_level_map:
                            db.top_level_map[pid] = db.pathway_names.get(top_id, top_id)

    if g_file.exists() and g_file.stat().st_size > 200:
        db.sources.append(g_file.name)
        with zipfile.ZipFile(g_file, "r") as zf:
            gmt_name = next((n for n in zf.namelist() if n.endswith(".gmt")), zf.namelist()[0])
            with zf.open(gmt_name, "r") as raw_fh:
                for raw_line in raw_fh:
                    parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
                    if len(parts) < 3:
                        continue
                    pname, pid = parts[0].strip(), parts[1].strip()
                    if not pid.startswith(species_prefix):
                        continue
                    genes = {g.strip().upper() for g in parts[2:] if g.strip()}
                    if not genes:
                        continue
                    db.pathway_names.setdefault(pid, pname)
                    db.pathway_genes[pid] = genes
                    db.gene_universe.update(genes)

    db.available = bool(db.pathway_genes and db.gene_universe)
    return db


def _benjamini_hochberg(pvalues: Sequence[float]) -> List[float]:
    m = len(pvalues)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    qvals = [1.0] * m
    prev = 1.0
    for rank_rev, (orig_idx, pval) in enumerate(reversed(indexed)):
        rank = m - rank_rev
        q = min(prev, (pval * m) / rank)
        qvals[orig_idx] = float(min(1.0, max(0.0, q)))
        prev = qvals[orig_idx]
    return qvals


def run_reactome_enrichment(
    annotated_variants: Sequence[AnnotatedVariant],
    reactome: ReactomeDatabase,
    string_summary: StringGraphSummary,
    active_signature_categories: Optional[set[str]] = None,
    callable_genes: Optional[Sequence[str]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[PathwayPrioritizationRecord]:
    """Run hypergeometric enrichment, BH FDR, impact weighting, and STRING propagation."""
    if not reactome.available:
        return []

    cfg = dict(config or {})
    r_cfg = cfg.get("reactome", {})
    min_sz = int(r_cfg.get("min_pathway_size", 5))
    max_sz = int(r_cfg.get("max_pathway_size", 500))
    top_n = int(r_cfg.get("top_n_pathways", 25))

    universe = (
        {g.strip().upper() for g in callable_genes if g.strip()} & reactome.gene_universe
        if callable_genes
        else reactome.gene_universe
    )
    M = len(universe)
    if M == 0:
        return []

    # Aggregate variant impact & counts per mutated gene
    gene_impact: Dict[str, float] = {}
    gene_var_count: Dict[str, int] = {}
    for v in annotated_variants:
        if not v.gene_symbol:
            continue
        g = v.gene_symbol.strip().upper()
        if g not in universe:
            continue
        # Only count non-silent/prioritized coding hits when possible, fallback if all low
        if v.functional_impact_weight >= 0.30:
            gene_impact[g] = max(gene_impact.get(g, 0.0), v.priority_score)
            gene_var_count[g] = gene_var_count.get(g, 0) + 1

    if not gene_impact:
        for v in annotated_variants:
            if v.gene_symbol:
                g = v.gene_symbol.strip().upper()
                if g in universe:
                    gene_impact[g] = max(gene_impact.get(g, 0.0), v.priority_score)
                    gene_var_count[g] = gene_var_count.get(g, 0) + 1

    mutated_genes = set(gene_impact.keys())
    N = len(mutated_genes)
    if N == 0:
        return []

    prop_scores = string_summary.seed_gene_propagation_scores
    sig_cats = active_signature_categories or set()

    candidates: List[Tuple[str, str, List[str], int, float, float, float, float, int]] = []
    for pid, pgenes in reactome.pathway_genes.items():
        p_in_univ = pgenes & universe
        n = len(p_in_univ)
        if n < min_sz or n > max_sz:
            continue
        hits = sorted(p_in_univ & mutated_genes)
        if not hits:
            continue
        k = len(hits)
        pval = float(hypergeom.sf(k - 1, M, n, N))
        expected = (n * N) / M
        fold = float(k / expected) if expected > 0 else 0.0

        imp_score = float(sum(gene_impact[g] for g in hits) / math.sqrt(n))
        net_score = float(sum(prop_scores.get(g, 0.0) for g in p_in_univ) * 100.0)
        supp_vars = sum(gene_var_count.get(g, 0) for g in hits)
        candidates.append(
            (pid, reactome.pathway_names.get(pid, pid), hits, n, pval, fold, imp_score, net_score, supp_vars)
        )

    if not candidates:
        return []

    qvals = _benjamini_hochberg([c[4] for c in candidates])

    # Unweighted rank (by raw_pvalue, then overlap count)
    unw_order = sorted(range(len(candidates)), key=lambda i: (candidates[i][4], -len(candidates[i][2])))
    unw_ranks = {idx: r + 1 for r, idx in enumerate(unw_order)}

    # Weighted rank (by combined -log10(p), impact-weighted & network-propagated score)
    def _combined_sort_key(i: int) -> Tuple[float, float]:
        c = candidates[i]
        sig_term = -math.log10(max(c[4], 1e-300))
        return (-(sig_term + 2.0 * c[6] + 0.25 * c[7]), c[4])

    w_order = sorted(range(len(candidates)), key=_combined_sort_key)
    w_ranks = {idx: r + 1 for r, idx in enumerate(w_order)}

    records: List[PathwayPrioritizationRecord] = []
    for i in w_order[:top_n]:
        pid, pname, hits, n, pval, fold, imp_s, net_s, supp_v = candidates[i]
        notes: List[str] = []
        pname_l = pname.lower()
        if "mmr_deficiency" in sig_cats and "mismatch repair" in pname_l:
            notes.append("Concordant with Module 1 MMRd mutational signature process.")
        if "hrd_associated" in sig_cats and (
            "homologous" in pname_l or "double-strand" in pname_l or "dna repair" in pname_l
        ):
            notes.append("Concordant with Module 1 HRD-associated mutational signature process.")
        if "dna_repair_polymerase" in sig_cats and ("polymerase" in pname_l or "dna repair" in pname_l):
            notes.append("Concordant with Module 1 polymerase proofreading signature.")

        records.append(
            PathwayPrioritizationRecord(
                pathway_id=pid,
                pathway_name=pname,
                top_level_pathway=reactome.top_level_map.get(pid),
                hit_genes=hits,
                n_hit_genes=len(hits),
                pathway_size=n,
                background_size=M,
                raw_pvalue=round(pval, 8),
                fdr_qvalue=round(qvals[i], 8),
                fold_enrichment=round(fold, 4),
                impact_weighted_score=round(imp_s, 4),
                network_propagated_score=round(net_s, 4),
                unweighted_rank=unw_ranks[i],
                weighted_rank=w_ranks[i],
                supporting_variants_count=supp_v,
                signature_concordance_notes=notes,
            )
        )

    return records
