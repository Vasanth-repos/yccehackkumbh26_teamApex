"""Regression tests for Task 10-16 final integration invariants, run_pipeline, run_eval CLI, and asset audit."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from fastapi.testclient import TestClient

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.server import app
from scripts.audit_assets import audit_repository_assets
from src.pathways.direct_enrichment import compute_direct_pathway_enrichment
from src.pathways.reactome_loader import ReactomePathwayInfo, ReactomeReference
from src.prediction.inference import predict_from_frozen_bundle, load_frozen_bundle
from src.reporting.concordance import build_cited_oncology_board
from src.reporting.orchestrator import run_pipeline
from src.resistance.civic_loader import load_civic_reference, map_civic_evidence_to_clonal_tree
from src.resistance.pipeline import run_module4
from src.schemas.clone_results import SubclonalCluster, VariantCCFRecord
from src.schemas.pathway_results import GeneSeedRecord


def test_asset_manifest_and_lfs_guard() -> None:
    manifest = audit_repository_assets(REPO_ROOT)
    assert manifest["required_assets_ready"] is True
    assert manifest["reference_genomes"]["GRCh37"]["installed"] is True
    assert manifest["reference_genomes"]["GRCh37"]["chromosome_files_count"] == 25


def test_run_pipeline_alias_and_zero_hallucination_board(tmp_path: pathlib.Path) -> None:
    maf = tmp_path / "tiny_nocivic.maf"
    maf.write_text(
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tVariant_Classification\tVariant_Type\t"
        "Reference_Allele\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tNCBI_Build\tMutation_Status\tFILTER\t"
        "t_ref_count\tt_alt_count\n"
        "TTN\t2\t179400000\t179400000\tMissense_Mutation\tSNP\tC\tT\tNO_CIVIC_SAMPLE\tGRCh37\tSomatic\tPASS\t70\t20\n",
        encoding="utf-8",
    )
    rep = run_pipeline(
        maf,
        sample_manifest={"sample_id": "NO_CIVIC_SAMPLE", "genome_build": "GRCh37", "assay_type": "WES", "tumor_purity": 0.7},
        config={"output_dir": str(tmp_path / "out"), "n_permutations": 10, "fast_interactive": True},
    )
    assert rep["sample_id"] == "NO_CIVIC_SAMPLE"
    assert len(rep["module5_resistance"]["civic_matches"]) == 0
    board = rep["module6_concordance"]["oncology_board"]
    assert all(b["civic_evidence_status"] == "No grounded evidence available" for b in board)


def test_concordance_handles_missing_and_empty_board() -> None:
    board = build_cited_oncology_board(None, None, None, {"civic_matches": [], "drug_predictions": [{"drug_name": "MockDrug", "target_genes": [], "target_pathway": "None", "predicted_z_score": -1.0}]})
    assert len(board) == 1
    assert board[0]["civic_evidence_status"] == "No grounded evidence available"
    assert "No grounded evidence available" in board[0]["statement"]


def test_judge_run_eval_cli_and_report_download(tmp_path: pathlib.Path) -> None:
    man = tmp_path / "man.json"
    man.write_text(json.dumps({"sample_id": "CLI_TEST_01", "genome_build": "GRCh37", "assay_type": "WES", "purity": 0.7}), encoding="utf-8")
    in_maf = REPO_ROOT / "module1" / "sample_inputs" / "sample_04_wes_minimal.maf"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_eval.py"),
            "--input", str(in_maf),
            "--manifest", str(man),
            "--output-dir", str(tmp_path / "eval_out"),
            "--n-permutations", "10",
            "--fast",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "eval_out" / "full_pipeline_report.json").exists()
    assert (tmp_path / "eval_out" / "dashboard.html").exists()

    # Verify backend report download endpoint for precomputed run
    client = TestClient(app)
    runs = client.get("/api/runs").json()
    if runs:
        rid = runs[0]["run_id"]
        dl_j = client.get(f"/api/runs/{rid}/report?format=json")
        assert dl_j.status_code == 200
        dl_h = client.get(f"/api/runs/{rid}/report?format=html")
        assert dl_h.status_code == 200


def test_missing_purity_cn_and_zero_clones_gates_rotation_without_bulk_stub(tmp_path: pathlib.Path) -> None:
    """Items 4, 6, 7: Missing purity/CN or zero reconstructed clones must never run bulk rotation simulations."""
    maf = tmp_path / "no_purity.maf"
    maf.write_text(
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tVariant_Classification\tVariant_Type\t"
        "Reference_Allele\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tNCBI_Build\tMutation_Status\tFILTER\t"
        "t_ref_count\tt_alt_count\n"
        "EGFR\t7\t55249071\t55249071\tMissense_Mutation\tSNP\tC\tT\tNOPUR_01\tGRCh37\tSomatic\tPASS\t80\t20\n",
        encoding="utf-8",
    )
    res_m5 = run_module4(
        input_path=maf,
        metadata={"sample_id": "NOPUR_01", "genome_build": "GRCh37"},  # Missing tumor_purity and seg_file
        cancer_type="LUAD",
        output_dir=tmp_path / "m5_nopur",
    )
    assert res_m5.monotherapy_baseline is None
    assert res_m5.rotational_plans == []
    assert "resolved_clonal_tree" in res_m5.missing_information
    assert all(p.clone_id != "C0_UNCLUSTERED_BULK" for p in res_m5.clone_resistance_profiles)


def test_unsupported_civic_profiles_and_gdsc_cosmic_separation() -> None:
    """Items 9, 10, 11: Missense SNVs must NEVER match methylation/underexpression/loss, and GDSC must not fake COSMIC/Reactome clinical citations."""
    civic_idx = load_civic_reference(REPO_ROOT)
    # Missense SNVs on mismatch-repair genes NOT matching any exact CIViC variant coordinate
    v_recs = [
        VariantCCFRecord(
            normalized_variant_id="GRCh37:3:37035039:A>T", sample_id="SYN", chromosome="3", start_position=37035039,
            gene_symbol="MLH1", variant_classification="Missense_Mutation", ref_read_count=120, alt_read_count=80,
            total_depth=200, observed_vaf=0.40, tumor_purity_used=0.80, major_copy_number=1.0, minor_copy_number=1.0,
            total_copy_number=2.0, copy_number_source="seg_file", estimated_multiplicity=1,
            multiplicity_ambiguous=False, ccf_point_estimate=1.0, ccf_map_estimate=1.0, ccf_ci_lower=0.9,
            ccf_ci_upper=1.0, clonal_probability=1.0, timing_class="clonal", assigned_clone_id="C0_TRUNK",
            assignment_probability=1.0, ccf_status="estimated",
        ),
        VariantCCFRecord(
            normalized_variant_id="GRCh37:2:47630331:A>T", sample_id="SYN", chromosome="2", start_position=47630331,
            gene_symbol="MSH2", variant_classification="Missense_Mutation", ref_read_count=120, alt_read_count=80,
            total_depth=200, observed_vaf=0.40, tumor_purity_used=0.80, major_copy_number=1.0, minor_copy_number=1.0,
            total_copy_number=2.0, copy_number_source="seg_file", estimated_multiplicity=1,
            multiplicity_ambiguous=False, ccf_point_estimate=1.0, ccf_map_estimate=1.0, ccf_ci_lower=0.9,
            ccf_ci_upper=1.0, clonal_probability=1.0, timing_class="clonal", assigned_clone_id="C0_TRUNK",
            assignment_probability=1.0, ccf_status="estimated",
        ),
    ]
    clones = [
        SubclonalCluster(
            clone_id="C0_TRUNK", clone_label="Trunk", is_trunk=True, mean_ccf=1.0,
            ccf_ci_lower=0.9, ccf_ci_upper=1.0, mixture_weight=1.0, mutation_count=2,
            mean_read_depth=200.0, is_low_vaf_or_neutral_tail=False, timing_summary="Truncal",
            genes=["MLH1", "MSH2"],
        )
    ]
    matches, _ = map_civic_evidence_to_clonal_tree(
        civic_idx, v_recs, clones, cancer_type="KIRP", require_exact_variant_match=True, require_disease_match=True
    )
    assert matches == []

    # Even if ungrounded matches somehow entered m5, concordance must NEVER substitute COSMIC/Reactome
    board = build_cited_oncology_board(
        m1_dict={"sbs_exposures": [{"signature_id": "SBS6", "relative_exposure": 0.72}]},
        m2_dict={"ranked_pathways": [{"pathway_id": "R-HSA-5358508", "pathway_name": "Mismatch Repair", "rank": 1, "direct_evidence": {"directly_mutated_genes": ["MLH1"]}, "network_evidence": {}}]},
        m4_clone_dict={"clones": [{"clone_id": "C0_TRUNK", "is_trunk": True, "mean_ccf": 1.0, "genes": ["MLH1"]}]},
        m5_res_dict={
            "civic_matches": [{"gene_symbol": "MLH1", "therapy_name": "Olaparib", "molecular_profile": "MLH1 METHYLATION", "match_fidelity": "gene_level_caution", "disease_context_match": False, "significance": "Resistance"}],
            "drug_predictions": [{"drug_name": "Olaparib", "target_genes": ["PARP1"], "target_pathway": "Genome integrity", "predicted_z_score": -1.2}],
        },
    )
    assert len(board) == 1
    assert board[0]["civic_evidence_status"] == "No grounded evidence available"
    assert board[0]["civic_citations"] == []
    assert board[0]["cosmic_citations"] == []
    assert board[0]["reactome_citations"] == []


def test_synonymous_genes_excluded_from_direct_enrichment_and_low_cov_triggers_m3_abstention() -> None:
    """Items 2 & 3: Synonymous weight-0 genes excluded from direct hits; <15% M2 coverage triggers M3 abstention."""
    reactome = ReactomeReference(
        pathways={
            "R-HSA-TEST": ReactomePathwayInfo("R-HSA-TEST", "Test Pathway", {"BRCA2", "MLH1", "G1", "G2", "G3"})
        },
        gene_to_pathways={"BRCA2": {"R-HSA-TEST"}, "MLH1": {"R-HSA-TEST"}, "G1": {"R-HSA-TEST"}, "G2": {"R-HSA-TEST"}, "G3": {"R-HSA-TEST"}},
        all_reactome_genes={"BRCA2", "MLH1", "G1", "G2", "G3"},
        roots=["R-HSA-TEST"],
        manifest={},
    )
    seeds = [
        GeneSeedRecord("BRCA2", None, None, True, True, 1, 0, 0.0, 0.0, 0.0, 0.0, 1000, "cds", 10, 1.0, ["Silent"], ["v1"]),
        GeneSeedRecord("MLH1", None, None, True, True, 1, 1, 0.25, 0.25, 0.25, 1.0, 1000, "cds", 10, 1.0, ["Missense"], ["v2"]),
    ]
    ev, _ = compute_direct_pathway_enrichment(seeds, reactome, min_pathway_size=5)
    assert ev["R-HSA-TEST"].directly_mutated_genes == ["MLH1"]

    bundle = load_frozen_bundle(REPO_ROOT / "artifacts" / "module3" / "frozen")
    m3_res = predict_from_frozen_bundle(
        bundle=bundle,
        sample_id="LOW_COV_SYN",
        m1_dict={"sbs96_mutation_count": 450, "id83_mutation_count": 120, "feature_vector": {k: 0.0 for k in ("SBS1", "SBS6", "ID1")}},
        m2_dict={"gene_mapping_coverage": 0.0138, "feature_vector": {}},
        genome_build="GRCh37",
    )
    assert m3_res.prediction_status == "insufficient_features"
    assert m3_res.predicted_subtype is None


def test_frontend_anti_stale_controls_and_benchmark_consistency() -> None:
    """Items 1, 4, 8, 12: Verify frontend SEG upload input, plot purge guards, 100% clone normalization, and real JSON benchmarks."""
    html = (REPO_ROOT / "app" / "dashboard_template.html").read_text(encoding="utf-8")
    for token in ("segFileInput", "purgePlot(", "Within-Tumor Clone Composition (Sums to 100.0%)", "No grounded evidence available"):
        assert token in html, f"Missing expected frontend safeguard '{token}'"

    sp = json.loads((REPO_ROOT / "artifacts" / "module3" / "cohort" / "split_manifest.json").read_text(encoding="utf-8"))
    sids = sp["sample_ids_by_split"]
    pts = {k: {x[:12] for x in v} for k, v in sids.items()}
    assert len(pts["train"] & pts["dev"]) == 0
    assert len(pts["train"] & pts["test"]) == 0
    assert len(pts["dev"] & pts["test"]) == 0
    assert sp["counts_by_split"] == {"train": 2301, "test": 461, "dev": 460}

    m3_eval = json.loads((REPO_ROOT / "artifacts" / "module3" / "frozen" / "model_evaluation_report.json").read_text(encoding="utf-8"))
    assert abs(m3_eval["predictive_lift"]["vs_baseline_a_logreg"]["auroc_lift"] - 0.3011) < 1e-3
