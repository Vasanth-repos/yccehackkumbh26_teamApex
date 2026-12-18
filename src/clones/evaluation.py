"""Controlled 10-case synthetic clonal evolution & scientific trap benchmark for Module 3."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.clones.ccf_estimator import expected_vaf_for_ccf
from src.clones.pipeline import load_module3_config, run_module3
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _sim_clone_variants(
    rng: np.random.Generator,
    sample_id: str,
    start_idx: int,
    n_vars: int,
    true_ccf: float,
    purity: float,
    maj_cn: float,
    min_cn: float,
    multiplicity: int,
    depth: int,
    gene_prefix: str,
    consequence: str = "Missense_Mutation",
) -> List[NormalizedVariant]:
    tot_cn = maj_cn + min_cn
    p_vaf = float(expected_vaf_for_ccf(true_ccf, purity=purity, total_cn=tot_cn, multiplicity=multiplicity))
    out: List[NormalizedVariant] = []
    for i in range(n_vars):
        idx = start_idx + i
        dp = int(max(8, rng.poisson(depth)))
        alt_c = int(rng.binomial(dp, p_vaf))
        if alt_c == 0 and true_ccf >= 0.15 and dp >= 40:
            alt_c = 1
        ref_c = max(0, dp - alt_c)
        vaf = round(alt_c / float(dp), 6) if dp > 0 else None
        chrom = str((idx % 22) + 1)
        pos = 2_000_000 + idx * 150
        flags = ["LOW_VAF_PRESERVED"] if (vaf is not None and vaf < 0.05) else []
        out.append(
            NormalizedVariant(
                sample_id=sample_id,
                chromosome=chrom,
                start_position=pos,
                end_position=pos,
                reference_allele="C",
                alternate_allele="T",
                genome_build="GRCh37",
                original_variant_id=f"{sample_id}_{idx}",
                normalized_variant_id=f"GRCh37:{chrom}:{pos}:C>T",
                gene_symbol=f"{gene_prefix}_{i+1}",
                variant_classification=consequence,
                variant_type="SNP",
                ref_read_count=ref_c,
                alt_read_count=alt_c,
                total_depth=dp,
                vaf=vaf,
                mutation_status="Somatic",
                filter_status="PASS",
                tumor_purity=purity,
                major_copy_number=maj_cn,
                minor_copy_number=min_cn,
                qc_flags=flags,
                is_retained=True,
            )
        )
    return out


def run_module3_benchmark(
    seed: int = 202630,
    output_json: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Run all 10 Module 3 evolutionary reconstruction and trap-resistance benchmarks."""
    rng = np.random.default_rng(seed)
    cfg = load_module3_config()
    cases_report: List[Dict[str, Any]] = []
    ccf_errors: List[float] = []
    checks_passed = 0

    def _eval_case(
        cid: str,
        desc: str,
        variants: List[NormalizedVariant],
        meta: Dict[str, Any],
        true_ccfs: List[float],
        check_fn: Any,
    ) -> None:
        nonlocal checks_passed
        t0 = time.perf_counter()
        res = run_module3(normalized_variants=variants, metadata=meta, config=cfg)
        dt = time.perf_counter() - t0
        ok, detail = check_fn(res)
        if ok:
            checks_passed += 1

        # Match inferred clone CCFs to nearest ground-truth clone CCF when applicable
        err = None
        if true_ccfs and res.clones:
            inferred = sorted([c.mean_ccf for c in res.clones], reverse=True)
            truth = sorted(true_ccfs, reverse=True)
            dists = [min(abs(tc - ic) for ic in inferred) for tc in truth]
            err = round(float(np.mean(dists)), 4)
            ccf_errors.append(err)

        cases_report.append({
            "case_id": cid,
            "description": desc,
            "passed": bool(ok),
            "detail": detail,
            "module_status": res.module_status,
            "n_clones": res.n_clones,
            "tree_uniqueness_status": res.tree_uniqueness_status,
            "n_valid_candidate_trees": res.n_valid_candidate_trees,
            "clone_ccfs": [c.mean_ccf for c in res.clones],
            "true_ccfs": true_ccfs,
            "clone_ccf_mae": err,
            "runtime_seconds": round(dt, 4),
        })

    # Case 1: Monoclonal Trunk
    v1 = _sim_clone_variants(rng, "M3_C1", 0, 20, 1.0, 0.75, 1, 1, 1, 80, "TRUNK")
    _eval_case(
        "CASE_01_MONOCLONAL_TRUNK",
        "Single clonal trunk at 1.0 CCF (80x, purity 0.75).",
        v1,
        {"sample_id": "M3_C1", "genome_build": "GRCh37", "tumor_purity": 0.75, "ploidy": 2.0},
        [1.0],
        lambda r: (r.n_clones == 1 and r.tree_uniqueness_status == "trunk_only", f"clones={r.n_clones}, tree={r.tree_uniqueness_status}"),
    )

    # Case 2: Uniquely Linear via Pigeonhole Sum Rule (Trunk=1.0, B1=0.72, B2=0.42 -> 0.72+0.42=1.14 > 1.0)
    v2 = (
        _sim_clone_variants(rng, "M3_C2", 0, 18, 1.0, 0.80, 1, 1, 1, 160, "T2", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "M3_C2", 100, 16, 0.72, 0.80, 1, 1, 1, 160, "B1", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "M3_C2", 200, 16, 0.42, 0.80, 1, 1, 1, 160, "B2", "Nonsense_Mutation")
    )
    _eval_case(
        "CASE_02_PIGEONHOLE_UNIQUE_LINEAR",
        "Trunk 1.0, Subclone1 0.72, Subclone2 0.42 (Sum rule forbids parallel -> linear chain unique).",
        v2,
        {"sample_id": "M3_C2", "genome_build": "GRCh37", "tumor_purity": 0.80, "ploidy": 2.0},
        [1.0, 0.72, 0.42],
        lambda r: (
            r.n_clones == 3 and r.n_valid_candidate_trees == 1 and r.primary_tree is not None and r.primary_tree.topology_type == "linear_chain",
            f"clones={r.n_clones}, trees={r.n_valid_candidate_trees}, topo={r.primary_tree.topology_type if r.primary_tree else None}",
        ),
    )

    # Case 3: Ambiguous Linear vs Parallel Branching (Trunk=1.0, B1=0.45, B2=0.30 -> 0.45+0.30=0.75 <= 1.0 AND 0.30 <= 0.45)
    v3 = (
        _sim_clone_variants(rng, "M3_C3", 0, 18, 1.0, 0.80, 1, 1, 1, 120, "T3", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "M3_C3", 100, 14, 0.46, 0.80, 1, 1, 1, 120, "B1", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "M3_C3", 200, 14, 0.24, 0.80, 1, 1, 1, 120, "B2", "Nonsense_Mutation")
    )
    _eval_case(
        "CASE_03_AMBIGUOUS_TREE_ENUMERATION",
        "Trunk 1.0 + two subclones (0.46, 0.24): both parallel & linear valid -> must report multiple trees.",
        v3,
        {"sample_id": "M3_C3", "genome_build": "GRCh37", "tumor_purity": 0.80, "ploidy": 2.0},
        [1.0, 0.46, 0.24],
        lambda r: (
            r.tree_uniqueness_status == "ambiguous_multiple_valid_trees" and r.n_valid_candidate_trees >= 2,
            f"uniqueness={r.tree_uniqueness_status}, n_trees={r.n_valid_candidate_trees}",
        ),
    )

    # Case 4: Pre-WGD (m=2, CN 2+2) vs Diploid Clonal (m=1, CN 1+1) calibration
    v4 = (
        _sim_clone_variants(rng, "M3_C4", 0, 12, 1.0, 0.70, 2, 2, 2, 100, "PREWGD", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "M3_C4", 100, 12, 1.0, 0.70, 1, 1, 1, 100, "DIP")
    )
    _eval_case(
        "CASE_04_WGD_PRE_GAIN_CALIBRATION",
        "Clonal mutations at m=2 (CN 2+2, WGD) vs m=1 (CN 1+1) stay unified near Trunk CCF=1.0.",
        v4,
        {"sample_id": "M3_C4", "genome_build": "GRCh37", "tumor_purity": 0.70, "ploidy": 3.8, "genome_doublings": 1},
        [1.0],
        lambda r: (r.wgd_detected is True and r.clones[0].mean_ccf >= 0.88, f"wgd={r.wgd_detected}, trunk_ccf={r.clones[0].mean_ccf}"),
    )

    # Case 5: Low-depth noise anti-oversplitting trap (depth=18x monochrome clonal trunk)
    v5 = _sim_clone_variants(rng, "M3_C5", 0, 18, 1.0, 0.65, 1, 1, 1, 18, "LOWDP")
    _eval_case(
        "CASE_05_LOW_DEPTH_NOISE_GUARD",
        "Shallow 18x monoclonal trunk must NOT fracture into spurious false subclones.",
        v5,
        {"sample_id": "M3_C5", "genome_build": "GRCh37", "tumor_purity": 0.65, "ploidy": 2.0},
        [1.0],
        lambda r: (r.n_clones == 1, f"n_clones={r.n_clones}, ccfs={[c.mean_ccf for c in r.clones]}"),
    )

    # Case 6: Deep Low-VAF Supported Subclone Preservation (CCF=0.20, VAF ~ 0.08, depth=200x)
    v6 = (
        _sim_clone_variants(rng, "M3_C6", 0, 15, 1.0, 0.75, 1, 1, 1, 150, "TR6", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "M3_C6", 100, 10, 0.22, 0.75, 1, 1, 1, 200, "SUB6", "Nonsense_Mutation")
    )
    _eval_case(
        "CASE_06_LOW_VAF_SUBCLONE_PRESERVED",
        "Supported low-VAF truncating subclonal expansion (~0.22 CCF at 200x) recovered.",
        v6,
        {"sample_id": "M3_C6", "genome_build": "GRCh37", "tumor_purity": 0.75, "ploidy": 2.0},
        [1.0, 0.22],
        lambda r: (r.n_clones >= 2 and any(not c.is_trunk and c.mean_ccf <= 0.40 for c in r.clones), f"ccfs={[c.mean_ccf for c in r.clones]}"),
    )

    # Case 7: Low-CCF Passenger Tail Flagging
    v7 = (
        _sim_clone_variants(rng, "M3_C7", 0, 15, 1.0, 0.75, 1, 1, 1, 160, "TR7", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "M3_C7", 100, 10, 0.14, 0.75, 1, 1, 1, 180, "TAIL7", "Missense_Mutation")
    )
    _eval_case(
        "CASE_07_NEUTRAL_TAIL_DETECTION",
        "Diffuse low-CCF passenger missense cluster (~0.14) flagged as potential neutral tail.",
        v7,
        {"sample_id": "M3_C7", "genome_build": "GRCh37", "tumor_purity": 0.75, "ploidy": 2.0},
        [1.0, 0.14],
        lambda r: (any(c.is_low_vaf_or_neutral_tail for c in r.clones), f"tail_flags={[c.is_low_vaf_or_neutral_tail for c in r.clones]}"),
    )

    # Case 8: Missing Purity Strict Abstention Trap
    v8 = [
        NormalizedVariant(
            sample_id="M3_C8", chromosome="1", start_position=1000 + i, end_position=1000 + i,
            reference_allele="C", alternate_allele="T", genome_build="GRCh37",
            original_variant_id=f"c8_{i}", normalized_variant_id=f"GRCh37:1:{1000+i}:C>T",
            gene_symbol=f"G{i}", variant_classification="Missense_Mutation", variant_type="SNP",
            ref_read_count=50, alt_read_count=30, total_depth=80, vaf=0.375,
            is_retained=True,
        )
        for i in range(10)
    ]
    _eval_case(
        "CASE_08_MISSING_PURITY_ABSTENTION",
        "Missing purity must abstain (insufficient) rather than silently equating VAF to CCF.",
        v8,
        {"sample_id": "M3_C8", "genome_build": "GRCh37"},
        [],
        lambda r: (r.module_status == "insufficient" and r.ccf_evaluable_count == 0 and r.tree_uniqueness_status == "insufficient", f"status={r.module_status}, eval={r.ccf_evaluable_count}"),
    )

    # Case 9: Missing Copy-Number Segments Conditional Downgrade
    v9 = [
        NormalizedVariant(
            sample_id="M3_C9", chromosome="1", start_position=5000 + i, end_position=5000 + i,
            reference_allele="C", alternate_allele="T", genome_build="GRCh37",
            original_variant_id=f"c9_{i}", normalized_variant_id=f"GRCh37:1:{5000+i}:C>T",
            gene_symbol=f"H{i}", variant_classification="Nonsense_Mutation", variant_type="SNP",
            ref_read_count=50, alt_read_count=30, total_depth=80, vaf=0.375,
            is_retained=True,
        )
        for i in range(12)
    ]
    _eval_case(
        "CASE_09_MISSING_CN_CONDITIONAL_FLAG",
        "Missing local CN segments triggers explicit 'conditional' status and assumption disclosure.",
        v9,
        {"sample_id": "M3_C9", "genome_build": "GRCh37", "tumor_purity": 0.75},
        [1.0],
        lambda r: (r.module_status == "conditional" and "allele_specific_copy_number_segments" in r.missing_information, f"status={r.module_status}, missing={r.missing_information}"),
    )

    # Case 10: Empty Input Profile
    _eval_case(
        "CASE_10_EMPTY_PROFILE",
        "Zero mutations yields insufficient status and None downstream features.",
        [],
        {"sample_id": "M3_C10", "genome_build": "GRCh37", "tumor_purity": 0.75},
        [],
        lambda r: (r.module_status == "insufficient" and r.feature_vector["m3_clonal_fraction"] is None, f"status={r.module_status}"),
    )

    report = {
        "seed": seed,
        "total_cases": len(cases_report),
        "cases_passed": checks_passed,
        "pass_rate": round(checks_passed / max(1, len(cases_report)), 4),
        "mean_clone_ccf_mae": round(float(np.mean(ccf_errors)), 4) if ccf_errors else None,
        "cases": cases_report,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
