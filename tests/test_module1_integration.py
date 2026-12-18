"""Integration tests for Module 1 output contract, error isolation, and end-to-end run."""

from __future__ import annotations

import json
import pathlib

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.normalization import GenomeReferenceReader
from src.signatures.cosmic_loader import (
    CANONICAL_ID83_CONTEXTS,
    CANONICAL_SBS96_CONTEXTS,
    load_cosmic_reference,
)
from src.signatures.evaluation import (
    _build_trinucleotide_position_index,
    _find_indel_anchors,
    generate_synthetic_vcf_from_spectrum,
)
from src.signatures.matrix_generator import MatrixGenerationResult, is_reference_genome_installed
from src.signatures.pipeline import run_module1


def test_grch38_independent_sbs_success_when_id_unavailable(
    tmp_path: pathlib.Path, repo_root: pathlib.Path
) -> None:
    """Verify GRCh38 SBS96 succeeds cleanly while ID83 is flagged insufficient/unavailable."""
    sbs38 = load_cosmic_reference("SBS96", "GRCh38", "WGS", repo_root=repo_root)
    rng = np.random.default_rng(123)
    tw = np.zeros(len(sbs38.signature_names))
    tw[sbs38.signature_names.index("SBS7a")] = 1.0
    counts = rng.multinomial(300, sbs38.matrix @ tw)

    vcf_path = tmp_path / "grch38_test.vcf"
    vcf_path.write_text(
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh38\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "1\t1000\t.\tC\tT\t.\tPASS\tSOMATIC\n",
        encoding="utf-8",
    )

    fake_mat = MatrixGenerationResult(
        sample_id="GRCH38_TEST",
        genome_build="GRCh38",
        assay_type="WGS",
        sbs96_vector=pd.Series(counts, index=list(CANONICAL_SBS96_CONTEXTS), name="GRCH38_TEST"),
        id83_vector=pd.Series([1] + [0] * 82, index=list(CANONICAL_ID83_CONTEXTS), name="GRCH38_TEST"),
        sbs_mutation_count=300,
        id_mutation_count=1,
        mnv_excluded_count=0,
    )
    with patch("src.signatures.pipeline.generate_mutational_matrices", return_value=fake_mat):
        res = run_module1(
            input_path=vcf_path,
            metadata={"sample_id": "GRCH38_TEST", "genome_build": "GRCh38", "assay_type": "WGS"},
            config={"bootstrap": {"n_resamples": 10, "seed": 42}, "output": {"generate_plots": False}},
            output_dir=tmp_path / "out_38",
        )

    assert res.sbs_result_status == "supported"
    assert res.id_result_status == "insufficient"
    assert res.feature_vector["SBS7a"] is not None and res.feature_vector["SBS7a"] > 0.85
    assert res.feature_vector["ID1"] is None
    assert "cosmic_id83_reference_GRCh38" in res.missing_input_information


def test_visualization_outputs_and_no_fake_plots(
    tmp_path: pathlib.Path, repo_root: pathlib.Path
) -> None:
    """Verify all plot types export cleanly (PNG/SVG) and zero-count families are skipped."""
    from src.schemas.signature_results import ReconstructionMetrics
    from src.signatures.bootstrap import quantify_bootstrap_uncertainty
    from src.signatures.likelihood_refinement import refine_multinomial_mle
    from src.signatures.nnls_fitter import fit_nnls
    from src.signatures.visualization import generate_visualizations

    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    rng = np.random.default_rng(314)
    tw = np.zeros(len(sbs_ref.signature_names))
    tw[sbs_ref.signature_names.index("SBS2")] = 0.6
    tw[sbs_ref.signature_names.index("SBS13")] = 0.4
    obs_sbs = pd.Series(rng.multinomial(300, sbs_ref.matrix @ tw), index=list(CANONICAL_SBS96_CONTEXTS), name="VIS_TEST")
    fit_sbs = refine_multinomial_mle(fit_nnls(obs_sbs, sbs_ref), sbs_ref)
    boot_sbs = quantify_bootstrap_uncertainty(fit_sbs, sbs_ref, n_resamples_override=10, seed_override=42)
    rec_sbs = pd.Series(fit_sbs.reconstructed_spectrum, index=list(CANONICAL_SBS96_CONTEXTS), name="VIS_TEST")
    sbs_metrics = ReconstructionMetrics(
        "SBS96", 300, fit_sbs.cosine_similarity, fit_sbs.l1_error, fit_sbs.l2_error,
        fit_sbs.rmse, fit_sbs.relative_l1_error, fit_sbs.kl_divergence, True, False,
    )

    zero_id = pd.Series(0, index=list(CANONICAL_ID83_CONTEXTS), name="VIS_TEST")
    id_metrics = ReconstructionMetrics("ID83", 0, None, None, None, None, None, None, False, False)

    files, pdata = generate_visualizations(
        sample_id="VIS_TEST",
        sbs96_observed=obs_sbs,
        sbs96_reconstructed=rec_sbs,
        sbs_exposures=boot_sbs.exposures,
        sbs_recon_metrics=sbs_metrics,
        id83_observed=zero_id,
        id83_reconstructed=None,
        id_exposures=[],
        id_recon_metrics=id_metrics,
        output_dir=tmp_path,
        formats=["png", "svg"],
        generate_files=True,
    )
    assert pdata["sbs96"] is not None
    assert pdata["id83"] is None
    assert any("ID83 plots skipped" in s for s in pdata["skipped_plots"])
    for key in (
        "sbs96_observed_spectrum",
        "sbs96_reconstructed_spectrum",
        "sbs96_exposures",
        "sbs96_confidence_intervals",
        "sbs96_bootstrap_stability",
        "sbs96_observed_vs_reconstructed",
        "sbs96_residuals",
    ):
        assert len(files[key]) == 2
        for fp in files[key]:
            assert pathlib.Path(fp).exists()


def test_end_to_end_module1_vcf_execution_and_schema(
    tmp_path: pathlib.Path, repo_root: pathlib.Path
) -> None:
    vol = repo_root / "data" / "references" / "sigprofiler"
    if not is_reference_genome_installed("GRCh37", vol):
        pytest.skip("GRCh37 SigProfiler reference genome not installed yet.")

    ref_reader = GenomeReferenceReader("GRCh37", sigprofiler_volume=vol)
    tri_index = _build_trinucleotide_position_index(ref_reader, chromosomes=("1", "2"), max_per_context=250)
    indel_anchors = _find_indel_anchors(ref_reader, chromosomes=("1", "2"))
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)

    rng = np.random.default_rng(2026)
    tw = np.zeros(len(sbs_ref.signature_names))
    tw[sbs_ref.signature_names.index("SBS2")] = 0.55
    tw[sbs_ref.signature_names.index("SBS13")] = 0.45
    counts = rng.multinomial(400, sbs_ref.matrix @ tw)

    vcf_path = tmp_path / "patient_apobec.vcf"
    generate_synthetic_vcf_from_spectrum(
        sample_id="PAT_APOBEC",
        sbs_counts=counts,
        sbs_ref=sbs_ref,
        ref_reader=ref_reader,
        tri_index=tri_index,
        out_vcf_path=vcf_path,
        rng=rng,
        include_low_vaf=True,
        indel_anchors=indel_anchors,
        n_indels=30,
    )

    out_dir = tmp_path / "module1_out"
    res = run_module1(
        input_path=vcf_path,
        metadata={
            "sample_id": "PAT_APOBEC",
            "genome_build": "GRCh37",
            "assay_type": "WGS",
            "sigprofiler_volume": str(vol),
        },
        config={"bootstrap": {"n_resamples": 15, "seed": 42}, "output": {"plot_formats": ["png"]}},
        output_dir=out_dir,
    )

    # Verify JSON contract and output files
    json_path = pathlib.Path(res.output_files["module1_result_json"])
    assert json_path.exists()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for req_key in (
        "schema_version",
        "sample_id",
        "genome_build",
        "assay_type",
        "preprocessing_results",
        "sbs96_counts",
        "id83_counts",
        "sbs_exposures",
        "id_exposures",
        "sbs_reconstruction",
        "id_reconstruction",
        "sbs_result_status",
        "id_result_status",
        "biological_interpretations",
        "feature_vector",
        "feature_names",
        "quality_warnings",
        "missing_input_information",
        "reference_versions",
        "execution_time_seconds",
        "reproducibility_metadata",
    ):
        assert req_key in payload

    assert res.sbs96_mutation_count >= 350
    assert res.id83_mutation_count == 30
    assert res.sbs_result_status == "supported"
    assert res.id_result_status in {"supported", "conditional"}
    assert res.feature_vector["SBS2"] is not None and res.feature_vector["SBS2"] > 0.25
    assert res.feature_vector["SBS13"] is not None and res.feature_vector["SBS13"] > 0.20
    assert res.feature_vector["SBS7a"] == 0.0
    assert (out_dir / "normalized_variants.tsv").exists()
    assert (out_dir / "preprocessing_report.json").exists()
    assert (out_dir / "sbs96_matrix.tsv").exists()
    assert (out_dir / "id83_matrix.tsv").exists()
    assert any((out_dir / "plots").glob("*.png"))


def test_independent_sbs_success_when_id_is_zero(
    tmp_path: pathlib.Path, repo_root: pathlib.Path
) -> None:
    vol = repo_root / "data" / "references" / "sigprofiler"
    if not is_reference_genome_installed("GRCh37", vol):
        pytest.skip("GRCh37 SigProfiler reference genome not installed yet.")

    ref_reader = GenomeReferenceReader("GRCh37", sigprofiler_volume=vol)
    tri_index = _build_trinucleotide_position_index(ref_reader, chromosomes=("1",), max_per_context=200)
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)

    rng = np.random.default_rng(77)
    tw = np.zeros(len(sbs_ref.signature_names))
    tw[sbs_ref.signature_names.index("SBS1")] = 1.0
    counts = rng.multinomial(200, sbs_ref.matrix @ tw)

    vcf_path = tmp_path / "sbs_only.vcf"
    generate_synthetic_vcf_from_spectrum(
        sample_id="SBS_ONLY",
        sbs_counts=counts,
        sbs_ref=sbs_ref,
        ref_reader=ref_reader,
        tri_index=tri_index,
        out_vcf_path=vcf_path,
        rng=rng,
        n_indels=0,
    )

    out_dir = tmp_path / "sbs_only_out"
    res = run_module1(
        input_path=vcf_path,
        metadata={"sample_id": "SBS_ONLY", "genome_build": "GRCh37", "assay_type": "WGS", "sigprofiler_volume": str(vol)},
        config={"bootstrap": {"n_resamples": 10, "seed": 42}, "output": {"generate_plots": False}},
        output_dir=out_dir,
    )
    assert res.sbs_result_status == "supported"
    assert res.id_result_status == "insufficient"
    # Feature missingness vs valid zero preservation
    assert res.feature_vector["SBS1"] is not None and res.feature_vector["SBS1"] > 0.8
    assert res.feature_vector["SBS7a"] == 0.0
    assert res.feature_vector["ID1"] is None
