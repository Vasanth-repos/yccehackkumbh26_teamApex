"""Zero-hallucination invariants and hidden-testcase verifier tests (Modules 1 & 2)."""

from __future__ import annotations

import json
import pathlib
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.network.pipeline import run_module2
from src.preprocessing import GenomeBuildError, SampleSelectionError, preprocess_variants
from src.signatures.cosmic_loader import CANONICAL_ID83_CONTEXTS, CANONICAL_SBS96_CONTEXTS, load_cosmic_reference
from src.signatures.likelihood_refinement import compute_cosine_similarity
from src.signatures.matrix_generator import MatrixGenerationResult
from src.signatures.pipeline import run_module1


def test_zero_hallucination_missingness_and_abstention(
    tmp_path: pathlib.Path, repo_root: pathlib.Path
) -> None:
    """Verify missing metadata, insufficient burden, and zero-count plots never fabricate values."""
    # 1. Missing genome build must fail rather than guess
    maf_nobuild = tmp_path / "nobuild.maf"
    maf_nobuild.write_text("Chromosome\tStart_Position\tReference_Allele\tTumor_Seq_Allele2\n1\t10\tC\tT\n", encoding="utf-8")
    with pytest.raises(GenomeBuildError):
        preprocess_variants(maf_nobuild, metadata={})

    # 2. Multi-sample without sample_id must fail rather than pick arbitrarily
    maf_multi = tmp_path / "multi.maf"
    maf_multi.write_text(
        "Chromosome\tStart_Position\tReference_Allele\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tNCBI_Build\n"
        "1\t10\tC\tT\tS1\tGRCh37\n"
        "1\t20\tG\tA\tS2\tGRCh37\n",
        encoding="utf-8",
    )
    with pytest.raises(SampleSelectionError):
        run_module1(maf_multi, metadata={"genome_build": "GRCh37"})

    # 3. Insufficient mutation burden (< 20 SBS) must emit None in feature_vector (never fake 0.0)
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    counts = np.zeros(96, dtype=int)
    counts[0] = 5
    fake_mat = MatrixGenerationResult(
        sample_id="TINY",
        genome_build="GRCh37",
        assay_type="WGS",
        sbs96_vector=pd.Series(counts, index=list(CANONICAL_SBS96_CONTEXTS), name="TINY"),
        id83_vector=pd.Series([0] * 83, index=list(CANONICAL_ID83_CONTEXTS), name="TINY"),
        sbs_mutation_count=5,
        id_mutation_count=0,
        mnv_excluded_count=0,
    )
    tiny_maf = tmp_path / "tiny.maf"
    tiny_maf.write_text(
        "Hugo_Symbol\tChromosome\tStart_Position\tReference_Allele\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tNCBI_Build\n"
        "TP53\t1\t100\tC\tT\tTINY\tGRCh37\n",
        encoding="utf-8",
    )
    with patch("src.signatures.pipeline.generate_mutational_matrices", return_value=fake_mat):
        res = run_module1(
            tiny_maf,
            metadata={"genome_build": "GRCh37", "assay_type": "WGS"},
            config={"bootstrap": {"n_resamples": 10}, "output": {"generate_plots": False}},
            output_dir=tmp_path / "tiny_out",
        )
    assert res.sbs_result_status == "insufficient"
    assert res.id_result_status == "insufficient"
    assert all(res.feature_vector[s] is None for s in sbs_ref.signature_names)
    assert res.plot_data["id83"] is None
    assert "tumor_purity" in res.missing_input_information
    assert "copy_number" in res.missing_input_information


def test_module2_zero_hotspot_rare_somatic_and_unannotated_vcf(
    tmp_path: pathlib.Path, repo_root: pathlib.Path
) -> None:
    """Verify Module 2 handles 0-hotspot MAFs and unannotated VCFs without hallucination."""
    # Case A: 0-hotspot MAF with rare DNA-repair truncating mutations
    m1_dir = tmp_path / "m1_nohs"
    m1_dir.mkdir()
    tsv = m1_dir / "normalized_variants.tsv"
    tsv.write_text(
        "sample_id\tchromosome\tstart_position\tend_position\treference_allele\talternate_allele\t"
        "gene_symbol\tvariant_classification\tvariant_type\tref_read_count\talt_read_count\ttotal_depth\t"
        "vaf\tmutation_status\tfilter_status\tgenome_build\ttumor_purity\tmajor_copy_number\t"
        "minor_copy_number\toriginal_variant_id\tnormalized_variant_id\treference_validated\tqc_flags\n"
        "RARE_1\t3\t37067240\t37067240\tC\tT\tMLH1\tNonsense_Mutation\tSNP\t50\t25\t75\t0.333\tSomatic\tPASS\tGRCh37\t\t\t\tv1\tGRCh37:3:37067240:C>T\tTrue\t\n"
        "RARE_1\t2\t47641559\t47641559\tG\tA\tMSH2\tFrame_Shift_Del\tDEL\t50\t25\t75\t0.333\tSomatic\tPASS\tGRCh37\t\t\t\tv2\tGRCh37:2:47641559:G>A\tTrue\t\n",
        encoding="utf-8",
    )
    (m1_dir / "module1_result.json").write_text(
        json.dumps({"sample_id": "RARE_1", "genome_build": "GRCh37", "biological_interpretations": []}),
        encoding="utf-8",
    )
    res_m2 = run_module2(module1_dir=m1_dir, output_dir=tmp_path / "m2_nohs")
    assert res_m2.variant_summary["hotspot_hits"] == 0
    assert res_m2.variant_summary["rare_somatic_candidates"] == 2
    assert all(v.priority_tier == "tier1_hotspot_or_truncating" for v in res_m2.prioritized_variants)
    assert len(res_m2.prioritized_pathways) > 0
    assert all(g in {"MLH1", "MSH2"} for p in res_m2.prioritized_pathways for g in p.hit_genes)

    # Case B: Unannotated VCF (no gene_symbol, not in MC3/hotspots) -> 0 hallucinated genes/pathways
    m1_unann = tmp_path / "m1_unann"
    m1_unann.mkdir()
    tsv_u = m1_unann / "normalized_variants.tsv"
    tsv_u.write_text(
        "sample_id\tchromosome\tstart_position\tend_position\treference_allele\talternate_allele\t"
        "gene_symbol\tvariant_classification\tvariant_type\tref_read_count\talt_read_count\ttotal_depth\t"
        "vaf\tmutation_status\tfilter_status\tgenome_build\ttumor_purity\tmajor_copy_number\t"
        "minor_copy_number\toriginal_variant_id\tnormalized_variant_id\treference_validated\tqc_flags\n"
        "UNANN_1\t1\t10000123\t10000123\tC\tT\t\t\tSNP\t50\t25\t75\t0.333\tSomatic\tPASS\tGRCh37\t\t\t\tv1\tGRCh37:1:10000123:C>T\tTrue\t\n",
        encoding="utf-8",
    )
    (m1_unann / "module1_result.json").write_text(
        json.dumps({"sample_id": "UNANN_1", "genome_build": "GRCh37", "biological_interpretations": []}),
        encoding="utf-8",
    )
    res_u = run_module2(module1_dir=m1_unann, output_dir=tmp_path / "m2_unann")
    assert res_u.prioritized_variants[0].gene_symbol is None
    assert res_u.prioritized_pathways == []
    assert res_u.string_network.functional_edges == 0
