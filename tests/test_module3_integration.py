"""End-to-end Module 3 integration tests: MAF ingestion, M2 linkage, 5 Plotly charts, & benchmark."""

from __future__ import annotations

import json
import pathlib

import numpy as np

from src.clones.evaluation import _sim_clone_variants, run_module3_benchmark
from src.clones.pipeline import load_module3_config, run_module3
from src.preprocessing.normalization import GenomeReferenceReader

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_end_to_end_maf_with_seg_and_visual_hierarchy_outputs(tmp_path: pathlib.Path) -> None:
    cfg = load_module3_config()
    reader = GenomeReferenceReader("GRCh37", sigprofiler_volume=_REPO_ROOT / "data" / "references" / "sigprofiler")
    rng = np.random.default_rng(77)

    # Create valid GRCh37 MAF combining Trunk (1.0) + two Subclonal Branches (0.46, 0.24)
    loci = [
        ("3", 37035039, "MLH1", "Nonsense_Mutation", 1.0, 2, 0),
        ("2", 47630331, "MSH2", "Nonsense_Mutation", 1.0, 1, 1),
        ("2", 48010488, "MSH6", "Splice_Site", 1.0, 1, 1),
        ("17", 41245466, "BRCA1", "Nonsense_Mutation", 0.46, 1, 1),
        ("13", 32914438, "BRCA2", "Nonsense_Mutation", 0.46, 1, 1),
        ("11", 108143456, "ATM", "Nonsense_Mutation", 0.24, 1, 1),
        ("16", 23646394, "PALB2", "Splice_Site", 0.24, 1, 1),
    ]
    # Add extra diploid passenger variants at Trunk / B1 / B2 for cluster counts >= 6 per clone
    sim_extra = (
        _sim_clone_variants(rng, "SAMPLE_CLONE_E2E", 10, 8, 1.0, 0.80, 1, 1, 1, 120, "TK")
        + _sim_clone_variants(rng, "SAMPLE_CLONE_E2E", 50, 6, 0.46, 0.80, 1, 1, 1, 120, "B1G")
        + _sim_clone_variants(rng, "SAMPLE_CLONE_E2E", 90, 6, 0.24, 0.80, 1, 1, 1, 120, "B2G")
    )

    maf_lines = [
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tReference_Allele\tTumor_Seq_Allele1\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tVariant_Classification\tVariant_Type\tt_ref_count\tt_alt_count\tt_depth\tMutation_Status\tFILTER\tNCBI_Build"
    ]
    seg_lines = ["Sample\tChromosome\tStart\tEnd\tModal_H1\tModal_H2"]

    purity = 0.80
    for ch, pos, gene, cons, ccf, maj, min_c in loci:
        ref = reader.get_sequence(ch, pos, 1) if reader.is_available else "C"
        if not ref or ref not in {"A", "C", "G", "T"}:
            ref = "C"
        alt = "T" if ref != "T" else "A"
        dp = 140
        m = 2 if maj == 2 and min_c == 0 else 1
        p = (purity * m * ccf) / (purity * (maj + min_c) + 2.0 * (1.0 - purity))
        alt_c = int(round(dp * p))
        ref_c = dp - alt_c
        maf_lines.append(
            f"{gene}\t{ch}\t{pos}\t{pos}\t{ref}\t{ref}\t{alt}\tSAMPLE_CLONE_E2E\t{cons}\tSNP\t{ref_c}\t{alt_c}\t{dp}\tSomatic\tPASS\tGRCh37"
        )
        seg_lines.append(f"SAMPLE_CLONE_E2E\t{ch}\t{max(1, pos-1000)}\t{pos+1000}\t{min_c}\t{maj}")

    for sv in sim_extra:
        ref = reader.get_sequence(sv.chromosome, sv.start_position, 1) if reader.is_available else "C"
        if not ref or ref not in {"A", "C", "G", "T"}:
            ref = "C"
        alt = "T" if ref != "T" else "A"
        maf_lines.append(
            f"{sv.gene_symbol}\t{sv.chromosome}\t{sv.start_position}\t{sv.start_position}\t{ref}\t{ref}\t{alt}\tSAMPLE_CLONE_E2E\tMissense_Mutation\tSNP\t{sv.ref_read_count}\t{sv.alt_read_count}\t{sv.total_depth}\tSomatic\tPASS\tGRCh37"
        )
        seg_lines.append(f"SAMPLE_CLONE_E2E\t{sv.chromosome}\t{sv.start_position-500}\t{sv.start_position+500}\t1\t1")

    maf_path = tmp_path / "sample.maf"
    seg_path = tmp_path / "sample.seg"
    maf_path.write_text("\n".join(maf_lines) + "\n", encoding="utf-8")
    seg_path.write_text("\n".join(seg_lines) + "\n", encoding="utf-8")

    # Mock Module 2 directory containing MLH1/MSH2/BRCA1 hits for read-only timing attribution
    m2_dir = tmp_path / "m2"
    m2_dir.mkdir()
    (m2_dir / "module2_result.json").write_text(
        json.dumps({
            "ranked_pathways": [
                {
                    "pathway_name": "Mismatch Repair",
                    "direct_evidence": {"directly_mutated_genes": ["MLH1", "MSH2", "BRCA1"]},
                }
            ]
        }),
        encoding="utf-8",
    )

    out_dir = tmp_path / "m3_out"
    res = run_module3(
        input_path=maf_path,
        seg_file=seg_path,
        module2_dir=m2_dir,
        metadata={"genome_build": "GRCh37", "tumor_purity": purity, "ploidy": 2.0},
        config=cfg,
        output_dir=out_dir,
    )

    assert res.module_status == "supported"
    assert res.n_clones >= 2
    assert res.primary_tree is not None
    assert "NORMAL_DIPLOID" in res.primary_tree.ascii_tree
    assert "[TRUNK]" in res.primary_tree.ascii_tree
    assert res.m1_m2_concordance.module2_available is True
    assert len(res.m1_m2_concordance.trunk_pathway_hits) >= 1

    for key in (
        "variant_ccfs_tsv",
        "subclonal_clusters_tsv",
        "candidate_trees_json",
        "module3_result_json",
        "clonal_tree_hierarchy_plot",
        "candidate_trees_gallery_plot",
        "ccf_distribution_plot",
        "clone_ccf_forest_plot",
        "subclonal_ribbon_plot",
    ):
        p = res.output_files.get(key)
        assert p and pathlib.Path(p).exists(), f"Missing Module 3 output: {key}"

    assert len(res.feature_names) == len(res.feature_vector) == 14


def test_module3_ten_case_trap_benchmark() -> None:
    rpt = run_module3_benchmark(seed=202630)
    assert rpt["cases_passed"] == rpt["total_cases"]
    assert rpt["mean_clone_ccf_mae"] is not None and rpt["mean_clone_ccf_mae"] < 0.08
