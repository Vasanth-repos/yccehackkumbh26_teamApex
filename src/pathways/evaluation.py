"""Controlled hidden-case validation suite (Cases 1-15) and ablation benchmarks (Task 13 & 14)."""

from __future__ import annotations

import json
import pathlib
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.pathways.direct_enrichment import compute_direct_pathway_enrichment
from src.pathways.graph_builder import PathwayReferenceAssets, build_and_cache_pathway_references
from src.pathways.pathway_scoring import build_normalized_pathway_weight_matrix, compute_raw_network_pathway_scores
from src.pathways.pipeline import load_module2_config, run_module2
from src.pathways.rwr import run_rwr
from src.pathways.variant_weighting import score_variants_and_aggregate_genes
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

# Conventional top-10 canonical cancer hotspot genes for Baseline A comparison
TOP10_CANONICAL_GENES: Set[str] = {
    "TP53", "PIK3CA", "KRAS", "BRAF", "EGFR",
    "APC", "PTEN", "NRAS", "IDH1", "ERBB2",
}


@dataclass
class SyntheticCaseSpec:
    """Synthetic evaluation profile (truth never exposed to Module 2 inference)."""

    case_id: str
    category: str  # "rare_non_hotspot", "multi_pathway", "low_burden", "passenger_noise", "negative_control", "bias_stress", "edge_case"
    description: str
    target_pathway_ids: List[str]
    target_keywords: List[str]
    variants: List[NormalizedVariant]
    is_negative_control: bool = False


@dataclass
class MethodMetrics:
    """Benchmark metrics for one ablation method on positive and negative controls."""

    method_name: str
    hit_at_1: float
    hit_at_3: float
    recall_at_5: float
    mrr: float
    negative_control_fpr: float
    mean_runtime_seconds: float
    peak_memory_mb: float
    cases_evaluated: int
    per_case_ranks: Dict[str, Optional[int]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _find_pathway_by_name(assets: PathwayReferenceAssets, substring: str, min_sz: int = 8, max_sz: int = 120) -> Optional[str]:
    matches: List[Tuple[int, str]] = []
    sub_l = substring.lower()
    for i, pid in enumerate(assets.pathway_ids):
        sz = int(assets.pathway_mapped_sizes[i])
        if min_sz <= sz <= max_sz and sub_l in assets.reactome.pathways[pid].pathway_name.lower():
            matches.append((sz, pid))
    if not matches:
        return None
    matches.sort()
    return matches[0][1]


def _pick_non_hotspot_genes(
    assets: PathwayReferenceAssets,
    pid: str,
    count: int,
    rng: np.random.Generator,
    exclude: Optional[Set[str]] = None,
) -> List[str]:
    excl = set(TOP10_CANONICAL_GENES) | (exclude or set())
    cands = sorted(
        g for g in assets.reactome.pathways[pid].genes
        if g in assets.gene_to_idx and g not in excl
    )
    if len(cands) <= count:
        return cands
    chosen = rng.choice(cands, size=count, replace=False)
    return sorted(chosen.tolist())


def _make_variant(
    sample_id: str,
    idx: int,
    gene: Optional[str],
    consequence: Optional[str],
    vaf: float = 0.28,
    alt_reads: int = 18,
    depth: int = 64,
    low_vaf_flag: bool = False,
) -> NormalizedVariant:
    flags = ["LOW_VAF_PRESERVED"] if low_vaf_flag else []
    chrom = str((idx % 22) + 1)
    pos = 1_000_000 + idx * 100
    return NormalizedVariant(
        sample_id=sample_id,
        chromosome=chrom,
        start_position=pos,
        end_position=pos,
        reference_allele="C",
        alternate_allele="T",
        genome_build="GRCh37",
        original_variant_id=f"{sample_id}_{idx}",
        normalized_variant_id=f"GRCh37:{chrom}:{pos}:C>T",
        gene_symbol=gene,
        variant_classification=consequence,
        variant_type="SNP" if consequence != "Frame_Shift_Del" else "DEL",
        ref_read_count=max(1, depth - alt_reads),
        alt_read_count=alt_reads,
        total_depth=depth,
        vaf=vaf,
        mutation_status="Somatic",
        filter_status="PASS",
        qc_flags=flags,
        is_retained=True,
    )


def build_hidden_stress_cases(
    assets: PathwayReferenceAssets,
    seed: int = 202612,
) -> List[SyntheticCaseSpec]:
    """Build controlled synthetic validation cases 1-15 covering all Task 13 regimes."""
    rng = np.random.default_rng(seed)

    pw_hrd = _find_pathway_by_name(assets, "homologous dna pairing and strand exchange", 10, 100) or _find_pathway_by_name(assets, "dna double-strand break repair", 15, 200)
    pw_mmr = _find_pathway_by_name(assets, "mismatch repair", 8, 80)
    pw_cc = _find_pathway_by_name(assets, "mitotic g1 phase and g1/s transition", 20, 180) or _find_pathway_by_name(assets, "cell cycle checkpoints", 20, 250)
    pw_pi3k = _find_pathway_by_name(assets, "pi3k/akt signaling in cancer", 15, 160) or _find_pathway_by_name(assets, "pip3 activates akt signaling", 15, 250)

    # Background random gene pool outside the target repair/cycle/PI3K pathways
    target_union: Set[str] = set()
    for pid in (pw_hrd, pw_mmr, pw_cc, pw_pi3k):
        if pid:
            target_union |= assets.reactome.pathways[pid].genes

    bg_pool = sorted(
        g for g in assets.genes
        if g not in target_union and g not in TOP10_CANONICAL_GENES and assets.degree[assets.gene_to_idx[g]] > 0
    )

    # High-degree hub genes outside target pathways for Case 13
    top_deg_idx = np.argsort(-assets.weighted_degree)[:250]
    hub_passengers = [assets.genes[int(i)] for i in top_deg_idx if assets.genes[int(i)] not in target_union][:15]

    # Very long genes for Case 14 gene-length bias check
    top_len_idx = np.argsort(-assets.gene_length_bp)[:120]
    long_genes = [assets.genes[int(i)] for i in top_len_idx if assets.genes[int(i)] not in target_union][:10]

    # Genes in Reactome absent from STRING for Case 9
    non_string_rx_genes = sorted(assets.reactome.all_reactome_genes - set(assets.genes))
    # Pick a pathway containing non-STRING genes
    pw_non_string: Optional[str] = None
    non_string_sample_genes: List[str] = []
    for pid in assets.pathway_ids:
        rx_only = sorted(g for g in assets.reactome.pathways[pid].genes if g in set(non_string_rx_genes))
        if 2 <= len(rx_only) <= 10 and 6 <= len(assets.reactome.pathways[pid].genes) <= 80:
            pw_non_string = pid
            non_string_sample_genes = rx_only[:4]
            break

    cases: List[SyntheticCaseSpec] = []

    # CASE 1: Non-hotspot DNA repair
    if pw_hrd:
        g1 = _pick_non_hotspot_genes(assets, pw_hrd, 6, rng)
        cases.append(SyntheticCaseSpec(
            case_id="CASE_01_DNA_REPAIR_NON_HOTSPOT",
            category="rare_non_hotspot",
            description="DNA repair truncating variants without any canonical top-10 cancer hotspots.",
            target_pathway_ids=[pw_hrd],
            target_keywords=["dna", "repair", "homologous", "strand", "double-strand"],
            variants=[_make_variant("CASE_01", i, g, "Nonsense_Mutation") for i, g in enumerate(g1)],
        ))

    # CASE 2: Mismatch repair-related
    if pw_mmr:
        g2 = _pick_non_hotspot_genes(assets, pw_mmr, 5, rng)
        cases.append(SyntheticCaseSpec(
            case_id="CASE_02_MMR_DEFICIENCY",
            category="rare_non_hotspot",
            description="Frameshift mutations in mismatch repair genes.",
            target_pathway_ids=[pw_mmr],
            target_keywords=["mismatch repair", "dna repair"],
            variants=[_make_variant("CASE_02", i, g, "Frame_Shift_Del") for i, g in enumerate(g2)],
        ))

    # CASE 3: Cell cycle
    if pw_cc:
        g3 = _pick_non_hotspot_genes(assets, pw_cc, 6, rng)
        cases.append(SyntheticCaseSpec(
            case_id="CASE_03_CELL_CYCLE",
            category="rare_non_hotspot",
            description="Splice and stop-gained variants in cell-cycle non-hotspot genes.",
            target_pathway_ids=[pw_cc],
            target_keywords=["cell cycle", "mitotic", "g1/s", "checkpoint"],
            variants=[_make_variant("CASE_03", i, g, "Splice_Site" if i % 2 == 0 else "Nonsense_Mutation") for i, g in enumerate(g3)],
        ))

    # CASE 4: PI3K signalling (excluding PIK3CA/PTEN hotspots)
    if pw_pi3k:
        g4 = _pick_non_hotspot_genes(assets, pw_pi3k, 6, rng)
        cases.append(SyntheticCaseSpec(
            case_id="CASE_04_PI3K_SIGNALLING",
            category="rare_non_hotspot",
            description="Non-hotspot mutations across PI3K/AKT signalling cascade.",
            target_pathway_ids=[pw_pi3k],
            target_keywords=["pi3k", "pip3", "akt"],
            variants=[_make_variant("CASE_04", i, g, "Nonsense_Mutation") for i, g in enumerate(g4)],
        ))

    # CASE 5: Multiple simultaneously affected pathways
    if pw_hrd and pw_cc:
        gm1 = _pick_non_hotspot_genes(assets, pw_hrd, 5, rng)
        gm2 = _pick_non_hotspot_genes(assets, pw_cc, 5, rng, exclude=set(gm1))
        cases.append(SyntheticCaseSpec(
            case_id="CASE_05_MULTI_PATHWAY",
            category="multi_pathway",
            description="Simultaneous non-hotspot perturbations in DNA repair and Cell Cycle.",
            target_pathway_ids=[pw_hrd, pw_cc],
            target_keywords=["dna", "repair", "cell cycle", "mitotic"],
            variants=[_make_variant("CASE_05", i, g, "Nonsense_Mutation") for i, g in enumerate(gm1 + gm2)],
        ))

    # CASE 6: Signal mixed with numerous uncertain missense & silent passengers
    if pw_mmr:
        g_sig = _pick_non_hotspot_genes(assets, pw_mmr, 5, rng)
        g_pass = rng.choice(bg_pool, size=45, replace=False).tolist()
        v6 = [_make_variant("CASE_06", i, g, "Frame_Shift_Del") for i, g in enumerate(g_sig)]
        v6.extend([
            _make_variant("CASE_06", 100 + j, g, "Missense_Mutation" if j % 2 == 0 else "Silent")
            for j, g in enumerate(g_pass)
        ])
        cases.append(SyntheticCaseSpec(
            case_id="CASE_06_PASSENGER_CONTAMINATED",
            category="passenger_noise",
            description="5 MMR frameshift mutations diluted by 45 random missense/synonymous passengers.",
            target_pathway_ids=[pw_mmr],
            target_keywords=["mismatch repair", "dna repair"],
            variants=v6,
        ))

    # CASE 7: Low-VAF supported somatic mutations (VAF=0.03)
    if pw_hrd:
        g7 = _pick_non_hotspot_genes(assets, pw_hrd, 5, rng)
        cases.append(SyntheticCaseSpec(
            case_id="CASE_07_LOW_VAF_SUPPORTED",
            category="rare_non_hotspot",
            description="Adequately supported subclonal low-VAF (0.03, alt=4/130) variants in DNA repair.",
            target_pathway_ids=[pw_hrd],
            target_keywords=["dna", "repair", "homologous", "strand"],
            variants=[_make_variant("CASE_07", i, g, "Nonsense_Mutation", vaf=0.031, alt_reads=4, depth=130, low_vaf_flag=True) for i, g in enumerate(g7)],
        ))

    # CASE 8: Random passenger-only negative control
    rand_pass = rng.choice(bg_pool, size=25, replace=False).tolist()
    cases.append(SyntheticCaseSpec(
        case_id="CASE_08_RANDOM_PASSENGER_NEGATIVE",
        category="negative_control",
        description="Randomly sampled low-impact missense and silent passengers across genome.",
        target_pathway_ids=[],
        target_keywords=[],
        variants=[
            _make_variant("CASE_08", i, g, "Missense_Mutation" if i % 3 != 0 else "Silent")
            for i, g in enumerate(rand_pass)
        ],
        is_negative_control=True,
    ))

    # CASE 9: Reactome-only genes absent from STRING
    if pw_non_string and non_string_sample_genes:
        cases.append(SyntheticCaseSpec(
            case_id="CASE_09_REACTOME_NON_STRING",
            category="edge_case",
            description="Mutations strictly in Reactome genes absent from STRING v12.5.",
            target_pathway_ids=[pw_non_string],
            target_keywords=[assets.reactome.pathways[pw_non_string].pathway_name.lower()[:20]],
            variants=[_make_variant("CASE_09", i, g, "Nonsense_Mutation") for i, g in enumerate(non_string_sample_genes)],
        ))

    # CASE 10: Network-neighbor-only signal (famous genes lost, neighbors mutated)
    if pw_pi3k:
        pi_genes = sorted(g for g in assets.reactome.pathways[pw_pi3k].genes if g in assets.gene_to_idx and g not in TOP10_CANONICAL_GENES)
        cases.append(SyntheticCaseSpec(
            case_id="CASE_10_NO_FAMOUS_ONCOGENES",
            category="rare_non_hotspot",
            description="Canonical oncogenes absent; peripheral PI3K pathway partners mutated.",
            target_pathway_ids=[pw_pi3k],
            target_keywords=["pi3k", "pip3", "akt", "signaling"],
            variants=[_make_variant("CASE_10", i, g, "Splice_Site") for i, g in enumerate(pi_genes[:5])],
        ))

    # CASE 11: Missing & ambiguous gene annotations
    ambig_variants = [
        _make_variant("CASE_11", 0, None, None),
        _make_variant("CASE_11", 1, "UNKNOWN_FAKE_GENE", "Missense_Mutation"),
        _make_variant("CASE_11", 2, "MLH1", "Frame_Shift_Del"),
        _make_variant("CASE_11", 3, "MSH2", "Nonsense_Mutation"),
        _make_variant("CASE_11", 4, "MSH6", None),  # missing consequence
    ]
    cases.append(SyntheticCaseSpec(
        case_id="CASE_11_MISSING_ANNOTATIONS",
        category="edge_case",
        description="Mixed missing gene symbols, missing consequences, and valid MMR alleles.",
        target_pathway_ids=[pw_mmr] if pw_mmr else [],
        target_keywords=["mismatch repair", "dna repair"],
        variants=ambig_variants,
    ))

    # CASE 12: Very small mutation burden (3 mutated genes)
    if pw_mmr:
        g12 = _pick_non_hotspot_genes(assets, pw_mmr, 3, rng)
        cases.append(SyntheticCaseSpec(
            case_id="CASE_12_SMALL_BURDEN",
            category="low_burden",
            description="Only 3 mutated genes in mismatch repair.",
            target_pathway_ids=[pw_mmr],
            target_keywords=["mismatch repair", "dna repair"],
            variants=[_make_variant("CASE_12", i, g, "Nonsense_Mutation") for i, g in enumerate(g12)],
        ))

    # CASE 13: Highly connected hub passenger genes (negative control for hub bias)
    cases.append(SyntheticCaseSpec(
        case_id="CASE_13_HUB_PASSENGER_NEGATIVE",
        category="negative_control",
        description="Uncertain missense mutations placed directly on top high-degree STRING hubs.",
        target_pathway_ids=[],
        target_keywords=[],
        variants=[_make_variant("CASE_13", i, g, "Missense_Mutation") for i, g in enumerate(hub_passengers)],
        is_negative_control=True,
    ))

    # CASE 14: Large long genes (negative control for gene-length bias)
    cases.append(SyntheticCaseSpec(
        case_id="CASE_14_LONG_GENE_BIAS_NEGATIVE",
        category="negative_control",
        description="Uncertain missense & synonymous mutations in very long CDS genes.",
        target_pathway_ids=[],
        target_keywords=[],
        variants=[_make_variant("CASE_14", i, g, "Missense_Mutation" if i % 2 == 0 else "Silent") for i, g in enumerate(long_genes)],
        is_negative_control=True,
    ))

    # CASE 15: Empty mutation profile
    cases.append(SyntheticCaseSpec(
        case_id="CASE_15_EMPTY_PROFILE",
        category="edge_case",
        description="Zero retained mutations negative/empty stress check.",
        target_pathway_ids=[],
        target_keywords=[],
        variants=[],
        is_negative_control=True,
    ))

    return cases


def _match_rank(
    ranked_pids: List[str],
    assets: PathwayReferenceAssets,
    target_pids: List[str],
    target_keywords: List[str],
) -> Optional[int]:
    tset = set(target_pids)
    for idx, pid in enumerate(ranked_pids, start=1):
        if pid in tset:
            return idx
        pname = assets.reactome.pathways[pid].pathway_name.lower()
        if target_keywords and any(kw in pname for kw in target_keywords):
            return idx
    return None


def run_ablation_benchmark(
    assets: Optional[PathwayReferenceAssets] = None,
    n_permutations: int = 500,
    seed: int = 202612,
    output_json: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Run controlled evaluation across Cases 1-15 comparing Baselines A/B and Methods C/D/Final."""
    cfg = load_module2_config()
    assets = assets or build_and_cache_pathway_references(_REPO_ROOT, config=cfg)
    cases = build_hidden_stress_cases(assets, seed=seed)

    min_sz = int(cfg.get("pathways", {}).get("min_pathway_size", 5))
    max_sz = int(cfg.get("pathways", {}).get("max_pathway_size", 500))
    tested_mask = (assets.pathway_mapped_sizes >= min_sz) & (assets.pathway_mapped_sizes <= max_sz)
    tested_idx = np.where(tested_mask)[0]
    norm_pw_mat = build_normalized_pathway_weight_matrix(assets, size_norm_exponent=1.0)
    deg_map = {assets.genes[i]: int(assets.degree[i]) for i in range(len(assets.genes))}
    wdeg_map = {assets.genes[i]: float(assets.weighted_degree[i]) for i in range(len(assets.genes))}
    len_map = {assets.genes[i]: int(assets.gene_length_bp[i]) for i in range(len(assets.genes))}

    methods = [
        "Baseline_A_Top10_Oncogenes",
        "Baseline_B_Direct_ORA",
        "Method_C_Weighted_Direct",
        "Method_D_Uncorrected_RWR",
        "Proposed_Final_Weighted_RWR_Matched_FDR",
    ]
    accum: Dict[str, Dict[str, Any]] = {
        m: {"ranks": [], "recalls5": [], "neg_fps": [], "runtimes": [], "mems": [], "case_ranks": {}}
        for m in methods
    }

    per_case_details: List[Dict[str, Any]] = []

    for case in cases:
        mutated_genes = {v.gene_symbol.upper() for v in case.variants if v.gene_symbol}
        # Weighting shared step
        ws = score_variants_and_aggregate_genes(
            retained_variants=case.variants,
            gene_mapper=assets.gene_mapper,
            gene_degree_map=deg_map,
            gene_weighted_degree_map=wdeg_map,
            gene_length_bp_map=len_map,
            weighting_cfg=cfg.get("variant_weighting", {}),
        )
        direct_map, _ = compute_direct_pathway_enrichment(
            ws.gene_seeds, assets.reactome, min_pathway_size=min_sz, max_pathway_size=max_sz
        )

        # --- Baseline A: Top-10 Canonical Oncogene Lookup ---
        t0 = time.perf_counter()
        tracemalloc.start()
        top10_hits = mutated_genes & TOP10_CANONICAL_GENES
        a_pids = sorted(
            [assets.pathway_ids[int(i)] for i in tested_idx],
            key=lambda pid: (-len(assets.reactome.pathways[pid].genes & top10_hits), pid),
        )
        a_has_sig = any(len(assets.reactome.pathways[pid].genes & top10_hits) > 0 for pid in a_pids[:1])
        if not a_has_sig:
            a_pids_eff: List[str] = []
        else:
            a_pids_eff = a_pids
        _, pk_a = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dt_a = time.perf_counter() - t0

        # --- Baseline B: Direct Mutated-Gene ORA ---
        t0 = time.perf_counter()
        tracemalloc.start()
        b_pids = sorted(
            [assets.pathway_ids[int(i)] for i in tested_idx],
            key=lambda pid: (
                direct_map[pid].ora_q_value if direct_map[pid].ora_q_value is not None else 1.0,
                direct_map[pid].ora_p_value if direct_map[pid].ora_p_value is not None else 1.0,
                -direct_map[pid].direct_mutated_gene_count,
                pid,
            ),
        )
        b_sig = bool(b_pids and direct_map[b_pids[0]].ora_q_value is not None and direct_map[b_pids[0]].ora_q_value <= 0.05)
        _, pk_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dt_b = time.perf_counter() - t0

        # --- Method C: Weighted Direct Pathway Score ---
        t0 = time.perf_counter()
        tracemalloc.start()
        c_pids = sorted(
            [assets.pathway_ids[int(i)] for i in tested_idx],
            key=lambda pid: (-direct_map[pid].direct_score, pid),
        )
        c_sig = bool(c_pids and direct_map[c_pids[0]].direct_score > 0.02)
        _, pk_c = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dt_c = time.perf_counter() - t0

        # --- Method D: Uncorrected RWR ---
        t0 = time.perf_counter()
        tracemalloc.start()
        seed_vec = np.zeros(len(assets.genes), dtype=np.float64)
        for gs in ws.gene_seeds:
            if gs.in_string and gs.bounded_seed_score > 0.0 and gs.gene_symbol in assets.gene_to_idx:
                seed_vec[assets.gene_to_idx[gs.gene_symbol]] = float(gs.bounded_seed_score)
        rwr_d = run_rwr(assets.transition_matrix, seed_vec, restart_prob=0.5, tol=1e-6)
        raw_d = compute_raw_network_pathway_scores(norm_pw_mat, rwr_d.propagated)
        d_idx_sorted = sorted(tested_idx.tolist(), key=lambda i: (-float(raw_d[i]), assets.pathway_ids[i]))
        d_pids = [assets.pathway_ids[i] for i in d_idx_sorted]
        d_sig = bool(not rwr_d.empty_seed and raw_d[d_idx_sorted[0]] > 0.0)
        _, pk_d = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dt_d = time.perf_counter() - t0

        # --- Proposed Final Method: Full Module 2 Pipeline ---
        t0 = time.perf_counter()
        tracemalloc.start()
        res_f = run_module2(
            normalized_variants=case.variants,
            metadata={"sample_id": case.case_id, "genome_build": "GRCh37"},
            config=cfg,
            n_permutations=n_permutations,
            prebuilt_assets=assets,
            output_dir=None,
        )
        _, pk_f = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dt_f = time.perf_counter() - t0
        f_pids = [pw.pathway_id for pw in res_f.ranked_pathways]
        f_sig = res_f.module_status == "supported"

        eval_rows = [
            ("Baseline_A_Top10_Oncogenes", a_pids_eff, a_has_sig, dt_a, pk_a),
            ("Baseline_B_Direct_ORA", b_pids, b_sig, dt_b, pk_b),
            ("Method_C_Weighted_Direct", c_pids, c_sig, dt_c, pk_c),
            ("Method_D_Uncorrected_RWR", d_pids, d_sig, dt_d, pk_d),
            ("Proposed_Final_Weighted_RWR_Matched_FDR", f_pids, f_sig, dt_f, pk_f),
        ]

        case_rank_summary: Dict[str, Any] = {}
        for mname, pids, has_fp, dt, pk in eval_rows:
            accum[mname]["runtimes"].append(dt)
            accum[mname]["mems"].append(pk / (1024 * 1024))
            if case.is_negative_control:
                accum[mname]["neg_fps"].append(1.0 if has_fp else 0.0)
                case_rank_summary[mname] = {"fp": has_fp}
            elif case.target_pathway_ids or case.target_keywords:
                rk = _match_rank(pids[:20], assets, case.target_pathway_ids, case.target_keywords)
                accum[mname]["ranks"].append(rk)
                accum[mname]["case_ranks"][case.case_id] = rk
                # Recall@5 over target pathways or keyword hits
                hit_top5 = 1.0 if (rk is not None and rk <= 5) else 0.0
                accum[mname]["recalls5"].append(hit_top5)
                case_rank_summary[mname] = {"rank": rk}

        per_case_details.append({
            "case_id": case.case_id,
            "category": case.category,
            "is_negative_control": case.is_negative_control,
            "variant_count": len(case.variants),
            "module2_status": res_f.module_status,
            "module2_top3": [
                {
                    "pathway_id": pw.pathway_id,
                    "pathway_name": pw.pathway_name,
                    "z": pw.network_evidence.normalized_enrichment_z,
                    "q": pw.network_evidence.fdr_q_value,
                    "status": pw.confidence_status,
                }
                for pw in res_f.ranked_pathways[:3]
            ],
            "method_results": case_rank_summary,
        })

    summaries: List[Dict[str, Any]] = []
    for mname in methods:
        d = accum[mname]
        rks = d["ranks"]
        n_pos = max(1, len(rks))
        h1 = sum(1 for r in rks if r is not None and r <= 1) / n_pos
        h3 = sum(1 for r in rks if r is not None and r <= 3) / n_pos
        r5 = float(np.mean(d["recalls5"])) if d["recalls5"] else 0.0
        mrr = sum((1.0 / r) for r in rks if r is not None) / n_pos
        fpr = float(np.mean(d["neg_fps"])) if d["neg_fps"] else 0.0
        summaries.append(
            MethodMetrics(
                method_name=mname,
                hit_at_1=round(h1, 4),
                hit_at_3=round(h3, 4),
                recall_at_5=round(r5, 4),
                mrr=round(mrr, 4),
                negative_control_fpr=round(fpr, 4),
                mean_runtime_seconds=round(float(np.mean(d["runtimes"])), 4),
                peak_memory_mb=round(float(np.max(d["mems"])), 3),
                cases_evaluated=len(cases),
                per_case_ranks=d["case_ranks"],
            ).to_dict()
        )

    report = {
        "n_permutations": n_permutations,
        "seed": seed,
        "total_cases": len(cases),
        "positive_cases": sum(1 for c in cases if not c.is_negative_control and (c.target_pathway_ids or c.target_keywords)),
        "negative_control_cases": sum(1 for c in cases if c.is_negative_control),
        "ablation_comparison": summaries,
        "per_case_details": per_case_details,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
