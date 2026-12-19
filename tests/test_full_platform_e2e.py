"""End-to-end integration tests for the complete Modules 1-6 V5 platform & FastAPI UI."""

from __future__ import annotations

import pathlib

from fastapi.testclient import TestClient

from app.server import app
from src.reporting.concordance import build_cross_module_concordance
from src.reporting.orchestrator import run_full_pipeline
from src.reporting.ui_renderer import write_standalone_dashboard_html


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_module6_concordance_links_dna_repair_axis_and_flags_abstentions():
    rep = build_cross_module_concordance(
        sample_id="TEST_CONC",
        m1_dict={
            "sbs_result_status": "supported",
            "id_result_status": "supported",
            "sbs_exposures": [{"signature_id": "SBS3", "relative_exposure": 0.62, "bootstrap_stability": 0.91}],
            "id_exposures": [{"signature_id": "ID6", "relative_exposure": 0.55, "bootstrap_stability": 0.88}],
            "biological_interpretations": [{"process_name": "HRD DNA repair", "supporting_signatures": ["SBS3", "ID6"]}],
            "quality_warnings": [],
        },
        m2_dict={
            "module_status": "supported",
            "ranked_pathways": [{
                "rank": 1,
                "pathway_id": "R-HSA-5693532",
                "pathway_name": "DNA Double-Strand Break Repair",
                "direct_evidence": {"directly_mutated_genes": ["BRCA1", "RAD51"], "ora_q_value": 1e-4},
                "network_evidence": {"fdr_q_value": 2e-4},
            }],
        },
        m3_sub_dict={
            "prediction_status": "supported_prediction",
            "predicted_subtype": "Infiltrating Ductal Carcinoma",
            "calibrated_probabilities": [{"subtype": "Infiltrating Ductal Carcinoma", "probability": 0.84}],
        },
        m4_clone_dict={
            "module_status": "supported",
            "clones": [{"clone_id": "C0_TRUNK", "is_trunk": True, "mean_ccf": 0.98, "genes": ["BRCA1"]}],
            "candidate_trees": [{"tree_id": "TREE_1"}],
            "primary_tree": {"is_ambiguous_topology": False},
        },
        m5_res_dict={
            "module_status": "supported",
            "civic_matches": [{
                "gene_symbol": "BRCA1",
                "therapy_name": "Olaparib",
                "significance": "Sensitivity/Response",
                "match_fidelity": "exact_variant_match",
                "disease_context_match": True,
            }],
            "rotational_plans": [{"drugs": ["Olaparib", "Carboplatin"]}],
        },
    )
    assert rep["concordant_biological_axes"][0]["concordance_status"] == "strong_concordance"
    assert rep["concordant_biological_axes"][0]["module4_clonal_timing"][0]["shared_drivers"] == ["BRCA1"]
    assert rep["agreements"]
    assert isinstance(rep.get("oncology_board"), list)
    assert any(item["drug_name"] == "Olaparib" and item["civic_citations"] and item["reactome_citations"] for item in rep["oncology_board"])


def test_full_pipeline_maf_and_ui_dashboard_generation(tmp_path: pathlib.Path):
    maf_in = _REPO_ROOT / "tests" / "fixtures" / "module3_sample_trunk_branch.maf"
    seg_in = _REPO_ROOT / "tests" / "fixtures" / "module3_sample_trunk_branch.seg"
    out_dir = tmp_path / "full_maf_run"

    rep = run_full_pipeline(
        input_path=maf_in,
        seg_file=seg_in,
        metadata={"genome_build": "GRCh37", "assay_type": "WES", "tumor_purity": 0.80},
        cancer_type="BRCA",
        output_dir=out_dir,
        n_permutations=25,
    )
    assert (out_dir / "full_pipeline_report.json").exists()
    assert (out_dir / "dashboard.html").exists()
    assert rep["module1_signatures"]["sbs_result_status"] in {"supported", "conditional", "insufficient"}
    assert rep["module2_pathways"]["module_status"] in {"supported", "conditional", "insufficient"}
    assert len(rep["module3_subtype"]["calibrated_probabilities"]) == 10
    assert len(rep["module4_clones"]["clones"]) >= 1
    assert rep["module5_resistance"]["module_status"] in {"supported", "conditional"}
    assert "MED-03 Pan-Cancer Genomic Intelligence" in (out_dir / "dashboard.html").read_text(encoding="utf-8")

    # Standalone renderer script safety check
    custom_html = tmp_path / "custom.html"
    write_standalone_dashboard_html({"sample_id": "</script><b>SAFE</b>", "qc_summary": {}}, custom_html)
    assert "</script><b>" not in custom_html.read_text(encoding="utf-8")


def test_fastapi_workstation_endpoints():
    client = TestClient(app)
    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    home = client.get("/")
    assert home.status_code == 200
    assert "MED-03 | Pan-Cancer Genomic Intelligence Workbench" in home.text
    assert "window.__BENCHMARK_DATA__" in home.text
    assert "drawNestedFishplot" in home.text

    bench = client.get("/api/benchmark")
    assert bench.status_code == 200
    bjson = bench.json()
    assert "heldout_test_ablation" in bjson.get("module3", {})

    pj = client.get("/assets/plotly.min.js")
    assert pj.status_code == 200

    runs = client.get("/api/runs")
    assert runs.status_code == 200
    rlist = runs.json()
    assert isinstance(rlist, list)
    if rlist:
        rid = rlist[0]["run_id"]
        ml = client.get(f"/api/runs/{rid}/media-list")
        assert ml.status_code == 200
        if ml.json():
            m0 = client.get(ml.json()[0]["url"])
            assert m0.status_code == 200
            assert len(m0.content) > 1000
