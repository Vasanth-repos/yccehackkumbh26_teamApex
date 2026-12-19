"""Unit and integration tests for Module 4 CIViC clonal tree resistance, GDSC ML, and rotational therapy."""

from __future__ import annotations

import pathlib

from src.resistance.civic_loader import load_civic_reference
from src.resistance.evaluation import run_module4_benchmark
from src.resistance.gdsc_model import train_and_cache_gdsc_model
from src.resistance.pipeline import load_module4_config, run_module4
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_gdsc_group_cv_beats_drug_mean_baseline() -> None:
    cfg = load_module4_config()
    bundle = train_and_cache_gdsc_model(_REPO_ROOT, cfg)
    cv = bundle.cv_metrics
    assert cv["n_experiments"] >= 200000
    assert cv["ml_model_rmse"] < cv["baseline_drug_mean_rmse"]
    assert cv["ml_model_sensitivity_auroc"] > cv["baseline_auroc"] + 0.15


def test_civic_clonal_tree_fidelity_and_rotational_therapy(tmp_path: pathlib.Path) -> None:
    cfg = load_module4_config()
    gdsc = train_and_cache_gdsc_model(_REPO_ROOT, cfg)
    civic = load_civic_reference(_REPO_ROOT)

    # Exact GRCh37 EGFR L858R trunk + subclonal EGFR T790M resistance branch
    variants = [
        NormalizedVariant(
            sample_id="M4_E2E", chromosome="7", start_position=55259515, end_position=55259515,
            reference_allele="T", alternate_allele="G", genome_build="GRCh37",
            original_variant_id="l858r", normalized_variant_id="GRCh37:7:55259515:T>G",
            gene_symbol="EGFR", variant_classification="Missense_Mutation", variant_type="SNP",
            ref_read_count=90, alt_read_count=60, total_depth=150, vaf=0.40,
            tumor_purity=0.80, major_copy_number=1.0, minor_copy_number=1.0, is_retained=True,
        ),
        NormalizedVariant(
            sample_id="M4_E2E", chromosome="7", start_position=55249071, end_position=55249071,
            reference_allele="C", alternate_allele="T", genome_build="GRCh37",
            original_variant_id="t790m", normalized_variant_id="GRCh37:7:55249071:C>T",
            gene_symbol="EGFR", variant_classification="Missense_Mutation", variant_type="SNP",
            ref_read_count=132, alt_read_count=18, total_depth=150, vaf=0.12,
            tumor_purity=0.80, major_copy_number=1.0, minor_copy_number=1.0, is_retained=True,
        ),
    ]
    res = run_module4(
        normalized_variants=variants,
        metadata={"sample_id": "M4_E2E", "genome_build": "GRCh37", "tumor_purity": 0.80, "ploidy": 2.0},
        cancer_type="LUAD",
        msi_status="MSS/MSI-L",
        config=cfg,
        output_dir=tmp_path / "m4_out",
        prebuilt_gdsc=gdsc,
        prebuilt_civic=civic,
    )

    assert res.module_status == "supported"
    assert any(m.match_fidelity == "exact_variant_match" for m in res.civic_matches)
    assert res.monotherapy_baseline is not None
    assert len(res.rotational_plans) >= 1
    assert len(res.feature_names) == len(res.feature_vector) == 10

    for key in (
        "civic_matches_tsv",
        "drug_predictions_tsv",
        "rotational_plans_tsv",
        "module4_result_json",
        "clonal_resistance_tree_plot",
        "monotherapy_vs_rotation_plot",
        "rotational_schedule_ranking_plot",
        "gdsc_cv_plot",
    ):
        fpath = res.output_files.get(key)
        assert fpath and pathlib.Path(fpath).exists(), f"Missing Module 4 artifact: {key}"


def test_module4_benchmark_cases_pass() -> None:
    rpt = run_module4_benchmark()
    assert rpt["cases_passed"] == rpt["total_cases"]
