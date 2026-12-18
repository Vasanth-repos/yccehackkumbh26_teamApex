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
from src.reporting.concordance import build_cited_oncology_board
from src.reporting.orchestrator import run_pipeline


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
