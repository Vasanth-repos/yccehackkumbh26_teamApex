"""MED-03 Master End-to-End Stress Test (Task 15) + 18-Case Stress Suite (Task 16 CASE A-R)."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.normalization import GenomeReferenceReader
from src.preprocessing.quality_control import GenomeBuildError, MalformedInputError
from src.reporting.orchestrator import load_platform_cache, run_full_pipeline
from src.signatures.cosmic_loader import ReferenceUnavailableError, load_cosmic_reference
from src.signatures.evaluation import (
    _build_id83_homopolymer_index,
    _build_trinucleotide_position_index,
    _weights_dict_to_vector,
    generate_synthetic_vcf_from_spectrum,
    is_reference_genome_installed,
)


def _write_maf(path: pathlib.Path, sample_id: str, rows: List[Dict[str, Any]], build: str = "GRCh37") -> pathlib.Path:
    cols = [
        "Hugo_Symbol", "Chromosome", "Start_Position", "End_Position", "Variant_Classification",
        "Variant_Type", "Reference_Allele", "Tumor_Seq_Allele2", "Tumor_Sample_Barcode",
        "NCBI_Build", "Mutation_Status", "FILTER", "t_ref_count", "t_alt_count",
    ]
    lines = ["\t".join(cols)]
    for r in rows:
        vals = [
            str(r.get("gene", "TP53")),
            str(r.get("chrom", "1")),
            str(r.get("pos", 100000)),
            str(r.get("end_pos", r.get("pos", 100000))),
            str(r.get("vc", "Missense_Mutation")),
            str(r.get("vt", "SNP")),
            str(r.get("ref", "C")),
            str(r.get("alt", "T")),
            sample_id,
            build,
            "Somatic",
            "PASS",
            str(r.get("ref_cnt", 70)),
            str(r.get("alt_cnt", 30)),
        ]
        lines.append("\t".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _build_master_fixture(out_dir: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, Dict[str, Any]]:
    """Build Task 15 independent stress fixture (zero Top-10 oncogene hotspots, DNA-repair SBS3+ID6, low-VAF subclone)."""
    rng = np.random.default_rng(202699)
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS")
    true_weights = {"SBS3": 0.65, "SBS1": 0.35}
    w_vec = _weights_dict_to_vector(true_weights, sbs_ref)
    probs = np.asarray(sbs_ref.matrix, dtype=np.float64) @ w_vec
    probs = probs / probs.sum()
    counts = rng.multinomial(320, probs)

    id_ref = load_cosmic_reference("ID83", "GRCh37", "WGS")
    id_w = _weights_dict_to_vector({"ID6": 1.0}, id_ref)
    id_probs = np.asarray(id_ref.matrix, dtype=np.float64) @ id_w
    id_probs = id_probs / id_probs.sum()
    id_counts = rng.multinomial(45, id_probs)

    vol = str(REPO_ROOT / "data" / "references" / "sigprofiler")
    ref_reader = GenomeReferenceReader("GRCh37", sigprofiler_volume=vol)
    pos_index = _build_trinucleotide_position_index(ref_reader, ["1", "2", "3", "7", "11", "13", "16", "17"])
    id_index = _build_id83_homopolymer_index(ref_reader, ["1", "2", "3", "7", "11", "13", "16", "17"])
    sample_id = "MASTER_HIDDEN_STRESS_01"

    # Generate valid GRCh37 SNVs + Indels matching SBS3+SBS1 / ID6 across non-Top-10 DNA-repair genes
    repair_genes = ["BRCA2", "ATM", "PALB2", "RAD51C", "CHEK2", "FANCA", "BARD1", "XRCC2"]
    vcf_tmp = out_dir / "_tmp_bg.vcf"
    generate_synthetic_vcf_from_spectrum(
        sample_id=sample_id,
        sbs_counts=counts,
        sbs_ref=sbs_ref,
        ref_reader=ref_reader,
        tri_index=pos_index,
        out_vcf_path=vcf_tmp,
        rng=rng,
        id_counts=id_counts,
        id_ref=id_ref,
        id_index=id_index,
    )

    maf_rows: List[Dict[str, Any]] = []
    # 1. Plant exact GRCh37 CIViC sensitivity variant in BRCA2 (truncal, OV context) & low-VAF ATM subclone
    #    Zero Top-10 oncogenes (KRAS, NRAS, HRAS, BRAF, EGFR, PIK3CA, ERBB2, MYC, AKT1, KIT absent!)
    maf_rows.append({
        "gene": "BRCA2", "chrom": "13", "pos": 32890599, "vc": "Missense_Mutation", "vt": "SNP",
        "ref": "T", "alt": "G", "ref_cnt": 64, "alt_cnt": 36,  # CCF ~ 1.0 at purity 0.72
    })
    maf_rows.append({
        "gene": "ATM", "chrom": "11", "pos": 108218044, "vc": "Nonsense_Mutation", "vt": "SNP",
        "ref": "A", "alt": "C", "ref_cnt": 135, "alt_cnt": 14,  # Low-VAF ~0.094 -> CCF ~ 0.26 subclone
    })

    # Convert reference-valid SNVs & Indels from generated VCF into MAF rows assigned to non-hotspot DNA repair genes
    for idx, line in enumerate(vcf_tmp.read_text(encoding="utf-8").splitlines()):
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split("\t")
        chrom = parts[0]
        pos = int(parts[1])
        ref_b = parts[3]
        alt_b = parts[4]
        is_sub = idx % 4 == 0
        if len(ref_b) == 1 and len(alt_b) == 1:
            vt, vc, end_p = "SNP", ("Missense_Mutation" if idx % 3 else "Nonsense_Mutation"), pos
        elif len(ref_b) > len(alt_b):
            # VCF deletion format -> MAF format (strip shared anchor base)
            vt, vc = "DEL", "Frame_Shift_Del"
            if alt_b == ref_b[:len(alt_b)]:
                ref_b = ref_b[len(alt_b):]
                alt_b = "-"
                pos = pos + 1
            end_p = pos + max(0, len(ref_b) - 1)
        else:
            vt, vc = "INS", "Frame_Shift_Ins"
            if ref_b == alt_b[:len(ref_b)]:
                alt_b = alt_b[len(ref_b):]
                ref_b = "-"
            end_p = pos + 1
        maf_rows.append({
            "gene": repair_genes[idx % len(repair_genes)],
            "chrom": chrom,
            "pos": pos,
            "end_pos": end_p,
            "vc": vc,
            "vt": vt,
            "ref": ref_b,
            "alt": alt_b,
            "ref_cnt": 90 if is_sub else 64,
            "alt_cnt": 10 if is_sub else 36,
        })
    vcf_tmp.unlink(missing_ok=True)

    maf_p = _write_maf(out_dir / "master_stress_input.maf", sample_id, maf_rows)
    seg_p = out_dir / "master_stress.seg"
    seg_lines = ["Sample\tChromosome\tStart\tEnd\tModal_HSCN_1\tModal_HSCN_2\tModal_Total_CN\tCancer_DNA_Fraction\tSubclonal_HSCN_a1\tSubclonal_HSCN_a2"]
    for ch in ["1", "2", "3", "7", "11", "13", "16", "17"]:
        seg_lines.append(f"{sample_id}\t{ch}\t1\t250000000\t1\t1\t2\t0.72\t0\t0")
    seg_p.write_text("\n".join(seg_lines) + "\n", encoding="utf-8")

    man_p = out_dir / "master_manifest.json"
    man_p.write_text(json.dumps({
        "sample_id": sample_id,
        "genome_build": "GRCh37",
        "assay_type": "WGS",
        "tumor_purity": 0.72,
        "cancer_type": "OV",
        "seg_file": str(seg_p),
    }, indent=2), encoding="utf-8")

    truth = {
        "sample_id": sample_id,
        "top10_hotspots_count": 0,
        "true_sbs_weights": true_weights,
        "planted_subclone_min_ccf": 0.15,
        "planted_subclone_max_ccf": 0.45,
        "expected_civic_eid": 2879,
        "expected_pathway_theme": "DNA Repair",
    }
    return maf_p, man_p, seg_p, truth


def run_all_stress_cases() -> Dict[str, Any]:
    out_root = REPO_ROOT / "outputs" / "stress_suite"
    out_root.mkdir(parents=True, exist_ok=True)
    master_dir = out_root / "master_hidden_test"
    master_dir.mkdir(parents=True, exist_ok=True)

    # Task 15: Master End-to-End Test executed cleanly via python run_eval.py
    maf_p, man_p, seg_p, truth = _build_master_fixture(master_dir)
    t_master = time.perf_counter()
    cli_proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "run_eval.py"),
            "--input", str(maf_p),
            "--manifest", str(man_p),
            "--output-dir", str(master_dir / "eval_out"),
            "--n-permutations", "100",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    master_runtime = round(time.perf_counter() - t_master, 3)
    if cli_proc.returncode != 0:
        print("CLI STDOUT:", cli_proc.stdout)
        print("CLI STDERR:", cli_proc.stderr)
        raise RuntimeError(f"run_eval.py failed with exit code {cli_proc.returncode}")
    master_report = json.loads((master_dir / "eval_out" / "full_pipeline_report.json").read_text(encoding="utf-8"))
    master_sbs = {e["signature_id"]: e["relative_exposure"] for e in master_report["module1_signatures"]["sbs_exposures"]}
    master_check = {
        "cli_exit_code": cli_proc.returncode,
        "runtime_seconds": master_runtime,
        "sbs3_recovered": round(master_sbs.get("SBS3", 0.0), 4),
        "sbs1_recovered": round(master_sbs.get("SBS1", 0.0), 4),
        "top_pathways": [p["pathway_name"] for p in master_report["module2_pathways"]["ranked_pathways"][:5]],
        "m3_prediction": master_report["module3_subtype"]["predicted_subtype"],
        "m3_status": master_report["module3_subtype"]["prediction_status"],
        "m4_clones": len(master_report["module4_clones"]["clones"]),
        "m4_has_low_vaf_subclone": any((not c["is_trunk"]) and c["mean_ccf"] < 0.55 for c in master_report["module4_clones"]["clones"]),
        "m5_civic_hits": len(master_report["module5_resistance"]["civic_matches"]),
        "m6_board_items": len(master_report["module6_concordance"]["oncology_board"]),
        "passed": (
            cli_proc.returncode == 0
            and master_sbs.get("SBS3", 0.0) > 0.35
            and len(master_report["module2_pathways"]["ranked_pathways"]) > 0
            and len(master_report["module4_clones"]["clones"]) >= 2
            and len(master_report["module5_resistance"]["civic_matches"]) >= 1
            and pathlib.Path(master_report["dashboard_html"]).exists()
        ),
    }

    # Task 16: Execute all 18 stress cases (CASE A - CASE R) using cached references
    cache = load_platform_cache(REPO_ROOT)
    cases_dir = out_root / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, Any]] = []

    def _rec(case_id: str, desc: str, fn: Any) -> None:
        t0 = time.perf_counter()
        try:
            detail = fn()
            results.append({"case": case_id, "description": desc, "passed": True, "runtime_s": round(time.perf_counter() - t0, 3), **detail})
        except Exception as exc:
            results.append({"case": case_id, "description": desc, "passed": False, "runtime_s": round(time.perf_counter() - t0, 3), "error": str(exc)})

    sample_smoking = REPO_ROOT / "module1" / "sample_inputs" / "sample_01_smoking_wgs.maf"
    sample_apobec_vcf = REPO_ROOT / "module1" / "sample_inputs" / "sample_03_apobec_wgs.vcf"

    # CASE A: Valid standard MAF
    def _case_a() -> Dict[str, Any]:
        rep = run_full_pipeline(sample_smoking, {"genome_build": "GRCh37", "assay_type": "WGS", "tumor_purity": 0.75}, output_dir=cases_dir / "case_a", fast_interactive=True, cache=cache)
        assert rep["module1_signatures"]["sbs_result_status"] in {"supported", "conditional"}
        return {"statuses": rep["module6_concordance"]["module_statuses"]}
    _rec("CASE_A", "Valid standard MAF", _case_a)

    # CASE B: Valid standard VCF
    def _case_b() -> Dict[str, Any]:
        rep = run_full_pipeline(sample_apobec_vcf, {"genome_build": "GRCh37", "assay_type": "WGS", "tumor_purity": 0.70}, output_dir=cases_dir / "case_b", fast_interactive=True, cache=cache)
        assert rep["module1_signatures"]["sbs_result_status"] in {"supported", "conditional"}
        return {"statuses": rep["module6_concordance"]["module_statuses"]}
    _rec("CASE_B", "Valid standard VCF", _case_b)

    # CASE C, D, E: Already jointly demonstrated by Master Fixture + CASE H (no top10 hotspots, mixed DNA repair signatures)
    results.append({"case": "CASE_C", "description": "Non-hotspot tumour mutations", "passed": master_check["passed"], "runtime_s": master_runtime, "statuses": master_report["module6_concordance"]["module_statuses"]})
    results.append({"case": "CASE_D", "description": "Mixed mutational signatures (SBS3+SBS1)", "passed": master_sbs.get("SBS3", 0) > 0.35 and master_sbs.get("SBS1", 0) > 0.15, "runtime_s": 0.0, "sbs3": master_sbs.get("SBS3"), "sbs1": master_sbs.get("SBS1")})
    results.append({"case": "CASE_E", "description": "DNA-repair-associated variants", "passed": any("repair" in p.lower() or "recombin" in p.lower() or "dna" in p.lower() for p in master_check["top_pathways"]), "runtime_s": 0.0, "top_pathways": master_check["top_pathways"][:3]})

    # CASE F: Pathways unrelated to DNA repair (WNT/NOTCH signalling)
    def _case_f() -> Dict[str, Any]:
        p = _write_maf(cases_dir / "case_f.maf", "CASE_F_WNT", [
            {"gene": "APC", "chrom": "5", "pos": 112175770, "vc": "Nonsense_Mutation", "ref": "C", "alt": "T"},
            {"gene": "CTNNB1", "chrom": "3", "pos": 41266101, "vc": "Missense_Mutation", "ref": "C", "alt": "T"},
            {"gene": "AXIN1", "chrom": "16", "pos": 348000, "vc": "Frame_Shift_Del", "vt": "DEL", "ref": "GA", "alt": "G"},
            {"gene": "NOTCH1", "chrom": "9", "pos": 139399420, "vc": "Missense_Mutation", "ref": "G", "alt": "A"},
        ])
        rep = run_full_pipeline(p, {"genome_build": "GRCh37", "assay_type": "WES"}, output_dir=cases_dir / "case_f", fast_interactive=True, cache=cache)
        names = [pw["pathway_name"] for pw in rep["module2_pathways"]["ranked_pathways"][:10]]
        assert any("wnt" in n.lower() or "beta-catenin" in n.lower() or "notch" in n.lower() for n in names)
        return {"top_pathways": names[:5]}
    _rec("CASE_F", "Non-DNA-repair WNT/NOTCH pathways", _case_f)

    # CASE G: Low mutation burden (5 SNVs)
    def _case_g() -> Dict[str, Any]:
        p = _write_maf(cases_dir / "case_g.maf", "CASE_G_LOW", [
            {"gene": g, "chrom": "17", "pos": 7577000 + i * 10, "ref": "G", "alt": "A"}
            for i, g in enumerate(["TP53", "RB1", "ARID1A", "SMARCA4", "KMT2D"])
        ])
        rep = run_full_pipeline(p, {"genome_build": "GRCh37", "assay_type": "WES"}, output_dir=cases_dir / "case_g", fast_interactive=True, cache=cache)
        assert rep["module1_signatures"]["sbs_result_status"] in {"insufficient", "conditional"}
        return {"m1_status": rep["module1_signatures"]["sbs_result_status"]}
    _rec("CASE_G", "Low mutation burden", _case_g)

    # CASE H: Supported low-VAF mutations (VAF ~ 0.04)
    def _case_h() -> Dict[str, Any]:
        p = _write_maf(cases_dir / "case_h.maf", "CASE_H_LOWVAF", [
            {"gene": "BRCA1", "chrom": "17", "pos": 41245466, "ref": "G", "alt": "A", "ref_cnt": 144, "alt_cnt": 6},
            {"gene": "TP53", "chrom": "17", "pos": 7578406, "ref": "C", "alt": "T", "ref_cnt": 60, "alt_cnt": 30},
        ])
        rep = run_full_pipeline(p, {"genome_build": "GRCh37", "assay_type": "WES", "tumor_purity": 0.70}, output_dir=cases_dir / "case_h", fast_interactive=True, cache=cache)
        assert rep["qc_summary"]["low_vaf_retained"] >= 1
        return {"low_vaf_retained": rep["qc_summary"]["low_vaf_retained"], "m4_clones": len(rep["module4_clones"]["clones"])}
    _rec("CASE_H", "Supported low-VAF retention", _case_h)

    # CASE I: Missing copy-number file
    def _case_i() -> Dict[str, Any]:
        rep = run_full_pipeline(sample_smoking, {"genome_build": "GRCh37", "assay_type": "WGS", "tumor_purity": 0.75}, seg_file=None, output_dir=cases_dir / "case_i", fast_interactive=True, cache=cache)
        assert "allele_specific_copy_number_segments" in rep["module4_clones"]["missing_information"]
        return {"m1": rep["module1_signatures"]["sbs_result_status"], "m4": rep["module4_clones"]["module_status"]}
    _rec("CASE_I", "Missing copy-number segments", _case_i)

    # CASE J: Missing tumour purity
    def _case_j() -> Dict[str, Any]:
        rep = run_full_pipeline(sample_smoking, {"genome_build": "GRCh37", "assay_type": "WGS"}, output_dir=cases_dir / "case_j", fast_interactive=True, cache=cache)
        assert rep["module4_clones"]["module_status"] == "insufficient"
        assert rep["module1_signatures"]["sbs_result_status"] in {"supported", "conditional"}
        return {"m1": rep["module1_signatures"]["sbs_result_status"], "m4": rep["module4_clones"]["module_status"]}
    _rec("CASE_J", "Missing tumour purity does not block M1/M2", _case_j)

    # CASE K: Incorrect genome build
    def _case_k() -> Dict[str, Any]:
        try:
            run_full_pipeline(sample_smoking, {"genome_build": "GRCh38", "assay_type": "WGS"}, output_dir=cases_dir / "case_k", fast_interactive=True, cache=cache)
            raise AssertionError("Expected GenomeBuildError")
        except GenomeBuildError as exc:
            return {"caught": str(exc)}
    _rec("CASE_K", "Incorrect genome build rejected cleanly", _case_k)

    # CASE L: Malformed mutation file
    def _case_l() -> Dict[str, Any]:
        bad_p = cases_dir / "malformed.maf"
        bad_p.write_text("NOT_A_VALID_HEADER\tFOO\n1\t2\n", encoding="utf-8")
        try:
            run_full_pipeline(bad_p, {"genome_build": "GRCh37", "assay_type": "WES"}, output_dir=cases_dir / "case_l", fast_interactive=True, cache=cache)
            raise AssertionError("Expected MalformedInputError")
        except (MalformedInputError, ValueError) as exc:
            return {"caught": str(exc)}
    _rec("CASE_L", "Malformed mutation file rejected cleanly", _case_l)

    # CASE M: Unknown gene identifiers
    def _case_m() -> Dict[str, Any]:
        p = _write_maf(cases_dir / "case_m.maf", "CASE_M_UNKNOWN", [
            {"gene": f"FAKEGENE_XYZ_{i}", "chrom": "1", "pos": 100000 + i * 20, "ref": "C", "alt": "T"} for i in range(6)
        ])
        rep = run_full_pipeline(p, {"genome_build": "GRCh37", "assay_type": "WES"}, output_dir=cases_dir / "case_m", fast_interactive=True, cache=cache)
        assert rep["module2_pathways"]["mapped_gene_count"] == 0
        assert rep["module2_pathways"]["module_status"] == "insufficient"
        return {"m2_status": rep["module2_pathways"]["module_status"]}
    _rec("CASE_M", "Unknown gene identifiers handled gracefully", _case_m)

    # CASE N: No grounded resistance evidence -> explicit 'No grounded evidence available'
    def _case_n() -> Dict[str, Any]:
        p = _write_maf(cases_dir / "case_n.maf", "CASE_N_NOCIVIC", [
            {"gene": "TTN", "chrom": "2", "pos": 179400000, "ref": "C", "alt": "T"},
            {"gene": "MUC16", "chrom": "19", "pos": 9000000, "ref": "G", "alt": "A"},
        ])
        rep = run_full_pipeline(p, {"genome_build": "GRCh37", "assay_type": "WES", "tumor_purity": 0.70}, output_dir=cases_dir / "case_n", fast_interactive=True, cache=cache)
        assert len(rep["module5_resistance"]["civic_matches"]) == 0
        board = rep["module6_concordance"]["oncology_board"]
        assert all(b["civic_evidence_status"] == "No grounded evidence available" for b in board)
        return {"civic_matches": 0, "board_status": "No grounded evidence available"}
    _rec("CASE_N", "No grounded CIViC evidence explicitly stated", _case_n)

    # CASE O: Conflicting CIViC evidence flagged (ALK 2:29443695 G>T Crizotinib has both Sensitivity & Resistance)
    def _case_o() -> Dict[str, Any]:
        p = _write_maf(cases_dir / "case_o.maf", "CASE_O_CONFLICT", [
            {"gene": "ALK", "chrom": "2", "pos": 29443695, "ref": "G", "alt": "T", "ref_cnt": 50, "alt_cnt": 30},
        ])
        rep = run_full_pipeline(p, {"genome_build": "GRCh37", "assay_type": "WES", "tumor_purity": 0.75, "cancer_type": "LUAD"}, output_dir=cases_dir / "case_o", fast_interactive=True, cache=cache)
        assert any(m.get("has_conflicting_evidence") for m in rep["module5_resistance"]["civic_matches"])
        assert any("conflict" in f.lower() for f in rep["module6_concordance"]["disagreements_and_cautions"])
        return {"conflicting_flagged": True}
    _rec("CASE_O", "Conflicting CIViC assertions detected & flagged", _case_o)

    # CASE P: Out-of-distribution / insufficient subtype sample abstains gracefully
    def _case_p() -> Dict[str, Any]:
        p = _write_maf(cases_dir / "case_p.maf", "CASE_P_OOD", [
            {"gene": "TTN", "chrom": "2", "pos": 179400100, "ref": "A", "alt": "G"}
        ])
        rep = run_full_pipeline(p, {"genome_build": "GRCh37", "assay_type": "WES"}, output_dir=cases_dir / "case_p", fast_interactive=True, cache=cache)
        assert rep["module3_subtype"]["prediction_status"] in {"out_of_distribution", "insufficient_features", "conditional_prediction"}
        return {"m3_status": rep["module3_subtype"]["prediction_status"]}
    _rec("CASE_P", "OOD / insufficient features subtype gating", _case_p)

    # CASE Q: Unavailable GRCh38 ID83 / uninstalled GRCh38 genome handled explicitly without fake inference
    def _case_q() -> Dict[str, Any]:
        grch38_ok = is_reference_genome_installed("GRCh38", str(REPO_ROOT / "data" / "references" / "sigprofiler"))
        assert grch38_ok is False
        try:
            load_cosmic_reference("ID83", "GRCh38", "WGS")
            raise AssertionError("Expected ReferenceUnavailableError for missing GRCh38 ID83")
        except ReferenceUnavailableError as exc:
            return {"grch38_installed": False, "id83_grch38_error": str(exc)}
    _rec("CASE_Q", "Unavailable GRCh38 reference assets flagged cleanly", _case_q)

    # CASE R: Deterministic repeated run with fixed seeds
    def _case_r() -> Dict[str, Any]:
        r1 = run_full_pipeline(sample_apobec_vcf, {"genome_build": "GRCh37", "assay_type": "WGS", "tumor_purity": 0.70}, output_dir=cases_dir / "case_r1", fast_interactive=True, cache=cache)
        r2 = run_full_pipeline(sample_apobec_vcf, {"genome_build": "GRCh37", "assay_type": "WGS", "tumor_purity": 0.70}, output_dir=cases_dir / "case_r2", fast_interactive=True, cache=cache)
        assert r1["module1_signatures"]["feature_vector"] == r2["module1_signatures"]["feature_vector"]
        assert r1["module2_pathways"]["feature_vector"] == r2["module2_pathways"]["feature_vector"]
        assert r1["module3_subtype"]["calibrated_probabilities"] == r2["module3_subtype"]["calibrated_probabilities"]
        return {"deterministic": True}
    _rec("CASE_R", "Fixed-seed reproducibility across M1/M2/M3", _case_r)

    summary = {
        "master_hidden_stress_test": master_check,
        "cases_total": len(results),
        "cases_passed": sum(1 for r in results if r["passed"]),
        "cases_failed": [r["case"] for r in results if not r["passed"]],
        "cases": results,
    }
    out_file = out_root / "stress_suite_report.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    print(f"\nDetailed 18-case results ({summary['cases_passed']}/{summary['cases_total']} passed) -> {out_file}")
    for r in results:
        print(f"  [{'PASS' if r['passed'] else 'FAIL'}] {r['case']} ({r['runtime_s']}s): {r['description']}")
    return summary


if __name__ == "__main__":
    res = run_all_stress_cases()
    raise SystemExit(0 if res["cases_passed"] == res["cases_total"] and res["master_hidden_stress_test"]["passed"] else 1)
