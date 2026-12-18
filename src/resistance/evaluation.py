"""Controlled validation & rotational-escape benchmark for MED-03 Module 4."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any, Dict, List, Optional

from src.resistance.civic_loader import load_civic_reference
from src.resistance.gdsc_model import train_and_cache_gdsc_model
from src.resistance.pipeline import load_module4_config, run_module4
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _mk_var(sid: str, chrom: str, pos: int, ref: str, alt: str, gene: str, cons: str, alt_c: int, dp: int) -> NormalizedVariant:
    return NormalizedVariant(
        sample_id=sid, chromosome=chrom, start_position=pos, end_position=pos,
        reference_allele=ref, alternate_allele=alt, genome_build="GRCh37",
        original_variant_id=f"{sid}_{pos}", normalized_variant_id=f"GRCh37:{chrom}:{pos}:{ref}>{alt}",
        gene_symbol=gene, variant_classification=cons, variant_type="SNP",
        ref_read_count=dp - alt_c, alt_read_count=alt_c, total_depth=dp,
        vaf=round(alt_c / float(dp), 4), mutation_status="Somatic", filter_status="PASS",
        tumor_purity=0.80, major_copy_number=1.0, minor_copy_number=1.0, is_retained=True,
    )


def run_module4_benchmark(
    output_json: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Benchmark Module 4 across curated exact resistance escape, MSI-H, missingness & empty cases."""
    cfg = load_module4_config()
    gdsc = train_and_cache_gdsc_model(_REPO_ROOT, cfg)
    civic = load_civic_reference(_REPO_ROOT)
    cases: List[Dict[str, Any]] = []
    passed = 0

    def _run(cid: str, desc: str, variants: List[NormalizedVariant], cancer: str, msi: str, purity: Optional[float], check_fn: Any) -> None:
        nonlocal passed
        t0 = time.perf_counter()
        meta: Dict[str, Any] = {"sample_id": cid, "genome_build": "GRCh37"}
        if purity is not None:
            meta["tumor_purity"] = purity
        res = run_module4(
            normalized_variants=variants,
            metadata=meta,
            cancer_type=cancer,
            msi_status=msi,
            config=cfg,
            prebuilt_gdsc=gdsc,
            prebuilt_civic=civic,
        )
        dt = time.perf_counter() - t0
        ok, detail = check_fn(res)
        if ok:
            passed += 1
        cases.append({
            "case_id": cid,
            "description": desc,
            "passed": bool(ok),
            "detail": detail,
            "status": res.module_status,
            "civic_matches": len(res.civic_matches),
            "top_rotation": res.rotational_plans[0].drugs if res.rotational_plans else [],
            "mono_burden": res.monotherapy_baseline.final_relative_burden if res.monotherapy_baseline else None,
            "rot_burden": res.rotational_plans[0].final_relative_burden if res.rotational_plans else None,
            "runtime_seconds": round(dt, 4),
        })

    # Case 1: EGFR L858R (Trunk Sensitivity to Erlotinib/Gefitinib/Osimertinib) + EGFR T790M (Branch Resistance to Erlotinib/Gefitinib)
    v_egfr = (
        [_mk_var("LUAD_RES", "7", 55259515, "T", "G", "EGFR", "Missense_Mutation", 60, 150)]
        + [_mk_var("LUAD_RES", "17", 7577538 + i * 20, "C", "T", "TP53" if i == 0 else f"TK_{i}", "Nonsense_Mutation", 60, 150) for i in range(6)]
        + [_mk_var("LUAD_RES", "7", 55249071, "C", "T", "EGFR", "Missense_Mutation", 20, 150)]
        + [_mk_var("LUAD_RES", "3", 178916600 + i * 20, "G", "A", f"BR_{i}", "Nonsense_Mutation", 20, 150) for i in range(4)]
    )
    _run(
        "CASE_01_EGFR_T790M_SUBCLONAL_RESISTANCE",
        "Exact CIViC EGFR L858R (Trunk) + subclonal T790M (Branch) escape -> rotation overcomes first-line relapse.",
        v_egfr,
        "LUAD",
        "MSS/MSI-L",
        0.80,
        lambda r: (
            any(m.match_fidelity == "exact_variant_match" for m in r.civic_matches)
            and any(p.resistance_therapies for p in r.clone_resistance_profiles)
            and r.monotherapy_baseline is not None
            and r.monotherapy_baseline.final_relative_burden > 0.15
            and bool(r.rotational_plans)
            and r.rotational_plans[0].final_relative_burden < r.monotherapy_baseline.final_relative_burden,
            f"exact_civic={sum(m.match_fidelity=='exact_variant_match' for m in r.civic_matches)}, mono={r.monotherapy_baseline.drugs[0]}:{r.monotherapy_baseline.final_relative_burden}, rot={r.rotational_plans[0].final_relative_burden}",
        ),
    )

    # Case 2: BRAF V600E (chr7:140453136 A>T) + subclonal RAC1 P29S / NRAS Q61K resistance branch (Dabrafenib resistance in Melanoma)
    v_braf = (
        [_mk_var("SKCM_RES", "7", 140453136, "A", "T", "BRAF", "Missense_Mutation", 60, 150)]
        + [_mk_var("SKCM_RES", "1", 1000000 + i * 100, "C", "T", f"TRB_{i}", "Nonsense_Mutation", 60, 150) for i in range(6)]
        + [_mk_var("SKCM_RES", "7", 6426892, "C", "T", "RAC1", "Missense_Mutation", 22, 150)]
        + [_mk_var("SKCM_RES", "1", 115256530, "G", "T", "NRAS", "Missense_Mutation", 22, 150)]
        + [_mk_var("SKCM_RES", "2", 2000000 + i * 100, "G", "A", f"BRB_{i}", "Nonsense_Mutation", 22, 150) for i in range(4)]
    )
    _run(
        "CASE_02_BRAF_NRAS_ROTATIONAL_BYPASS",
        "BRAF V600E trunk + subclonal NRAS resistance branch -> rotation outperforms resisted monotherapy.",
        v_braf,
        "SKCM",
        "MSS/MSI-L",
        0.80,
        lambda r: (
            len(r.civic_matches) >= 5
            and r.monotherapy_baseline is not None
            and r.rotational_plans[0].final_relative_burden < r.monotherapy_baseline.final_relative_burden,
            f"civic={len(r.civic_matches)}, mono={r.monotherapy_baseline.drugs[0]}:{r.monotherapy_baseline.final_relative_burden}, rot={r.rotational_plans[0].final_relative_burden} pair={r.rotational_plans[0].drugs}",
        ),
    )

    # Case 3: Missing Purity Conditional Safeguard
    v_nopur = [
        NormalizedVariant(
            sample_id="NO_PUR", chromosome="7", start_position=55249071, end_position=55249071,
            reference_allele="C", alternate_allele="T", genome_build="GRCh37",
            original_variant_id="np1", normalized_variant_id="GRCh37:7:55249071:C>T",
            gene_symbol="EGFR", variant_classification="Missense_Mutation", variant_type="SNP",
            ref_read_count=80, alt_read_count=20, total_depth=100, vaf=0.20, is_retained=True,
        )
    ]
    _run(
        "CASE_03_MISSING_PURITY_CONDITIONAL",
        "Missing purity prevents overconfident clonal tree claim while preserving CIViC warning.",
        v_nopur,
        "LUAD",
        "UNKNOWN",
        None,
        lambda r: (r.module_status == "conditional" and "resolved_clonal_tree" in r.missing_information, f"status={r.module_status}, missing={r.missing_information}"),
    )

    # Case 4: Empty Profile Strict Abstention
    _run(
        "CASE_04_EMPTY_ABSTENTION",
        "Empty variant list abstains cleanly (insufficient) with None features.",
        [],
        "OTHER",
        "UNKNOWN",
        0.70,
        lambda r: (r.module_status == "insufficient" and r.feature_vector["m4_top_drug_pred_z_score"] is None, f"status={r.module_status}"),
    )

    report = {
        "gdsc_cv_metrics": gdsc.cv_metrics,
        "total_cases": len(cases),
        "cases_passed": passed,
        "pass_rate": round(passed / max(1, len(cases)), 4),
        "cases": cases,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
