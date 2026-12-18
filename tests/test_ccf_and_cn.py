"""Tests for TCGA ABSOLUTE purity/ploidy lookup, .seg mapping, and Binomial CCF inference."""

from __future__ import annotations

import pathlib

from src.clones.ccf_estimator import expected_vaf_for_ccf, infer_variant_ccf
from src.clones.copy_number import (
    SamplePurityPloidy,
    load_segments_for_sample,
    lookup_tcga_absolute_sample,
)
from src.clones.pipeline import load_module3_config
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_tcga_absolute_table_lookup_and_custom_seg(tmp_path: pathlib.Path) -> None:
    abs_path = _REPO_ROOT / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt"
    info = lookup_tcga_absolute_sample("TCGA-OR-A5J1-01A-11D-A29H-01", abs_path)
    assert info is not None
    assert info.purity == 0.9
    assert info.ploidy == 2.0
    assert info.wgd_detected is False
    assert info.purity_source == "tcga_absolute_table"

    seg_p = tmp_path / "sample.seg"
    seg_p.write_text(
        "Sample\tChromosome\tStart\tEnd\tModal_H1\tModal_H2\n"
        "SAMPLE_A\t3\t37000000\t37100000\t0\t2\n",
        encoding="utf-8",
    )
    segs = load_segments_for_sample(seg_p, sample_id="SAMPLE_A")
    assert "3" in segs
    assert segs["3"][0].major_cn == 2.0 and segs["3"][0].minor_cn == 0.0

    # Verify real pulled TCGA_mastercalls.abs_segtabs.fixed.txt (Modal_HSCN_1/2 + float chromosomes)
    abs_seg = _REPO_ROOT / "TCGA_mastercalls.abs_segtabs.fixed.txt"
    tcga_segs = load_segments_for_sample(abs_seg, sample_id="TCGA-OR-A5J1-01A-11D-A29H-01")
    assert "1" in tcga_segs and len(tcga_segs["1"]) >= 3
    assert tcga_segs["1"][0].source == "tcga_abs_segtabs"
    assert tcga_segs["1"][1].major_cn == 2.0 and tcga_segs["1"][1].minor_cn == 1.0


def test_vaf_vs_ccf_calibration_and_missing_purity_abstention() -> None:
    cfg = load_module3_config()["ccf"]

    # Diploid locus, purity=0.50: clonal CCF=1.0 produces VAF = 0.25 (never mistreat VAF 0.25 as subclonal!)
    vaf_clonal = expected_vaf_for_ccf(1.0, purity=0.50, total_cn=2.0, multiplicity=1)
    assert abs(float(vaf_clonal) - 0.25) < 1e-6

    var = NormalizedVariant(
        sample_id="S1", chromosome="3", start_position=37035039, end_position=37035039,
        reference_allele="C", alternate_allele="T", genome_build="GRCh37",
        original_variant_id="v1", normalized_variant_id="GRCh37:3:37035039:C>T",
        gene_symbol="MLH1", variant_classification="Nonsense_Mutation", variant_type="SNP",
        ref_read_count=75, alt_read_count=25, total_depth=100, vaf=0.25,
        major_copy_number=1.0, minor_copy_number=1.0, is_retained=True,
    )

    res_known = infer_variant_ccf(
        var,
        SamplePurityPloidy(purity=0.50, purity_source="input_metadata", ploidy=2.0, genome_doublings=0, wgd_detected=False),
        {},
        cfg,
    )
    assert res_known.ccf_point_estimate is not None
    assert res_known.ccf_map_estimate == 1.0
    assert res_known.ccf_point_estimate >= 0.85
    assert res_known.timing_class == "clonal"

    # Missing purity must abstain completely rather than guessing purity=1.0!
    res_missing = infer_variant_ccf(
        var,
        SamplePurityPloidy(purity=None, purity_source="missing", ploidy=None, genome_doublings=None, wgd_detected=None),
        {},
        cfg,
    )
    assert res_missing.ccf_point_estimate is None
    assert res_missing.ccf_status == "unavailable_missing_purity"
    assert res_missing.timing_class == "indeterminate"


def test_wgd_pre_vs_post_multiplicity_detection() -> None:
    cfg = load_module3_config()["ccf"]
    # Tetraploid WGD=1 (CN 2+2, purity=0.70): pre-WGD clonal (m=2) => VAF = 1.4 / 3.4 = 0.4118
    var_pre = NormalizedVariant(
        sample_id="WGD_S", chromosome="1", start_position=1000, end_position=1000,
        reference_allele="G", alternate_allele="A", genome_build="GRCh37",
        original_variant_id="w1", normalized_variant_id="GRCh37:1:1000:G>A",
        gene_symbol="TP53", variant_classification="Nonsense_Mutation", variant_type="SNP",
        ref_read_count=59, alt_read_count=41, total_depth=100, vaf=0.41,
        major_copy_number=2.0, minor_copy_number=2.0, is_retained=True,
    )
    rec = infer_variant_ccf(
        var_pre,
        SamplePurityPloidy(purity=0.70, purity_source="input_metadata", ploidy=4.0, genome_doublings=1, wgd_detected=True),
        {},
        cfg,
    )
    assert rec.estimated_multiplicity == 2
    assert rec.ccf_point_estimate >= 0.90
    assert rec.timing_class == "early_clonal_pre_cn_gain_or_wgd"
