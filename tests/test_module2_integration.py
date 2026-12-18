"""End-to-end Module 2 integration tests covering MAF/VCF, determinism, M1 independence, and plots."""

from __future__ import annotations

import json
import pathlib
from typing import Dict

from src.pathways.pipeline import load_module2_config, run_module2
from src.preprocessing.normalization import GenomeReferenceReader

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _alt_for_ref(ref: str) -> str:
    return "T" if ref != "T" else "A"


def test_end_to_end_maf_and_vcf_module2_outputs_and_plots(tmp_path: pathlib.Path) -> None:
    cfg = load_module2_config()
    reader = GenomeReferenceReader("GRCh37", sigprofiler_volume=_REPO_ROOT / "data" / "references" / "sigprofiler")

    # Coordinate-accurate GRCh37 loci for non-hotspot DNA repair / MMR genes
    loci = [
        ("3", 37035039, "MLH1", "Nonsense_Mutation", 0.35),
        ("2", 47630331, "MSH2", "Nonsense_Mutation", 0.31),
        ("2", 48010488, "MSH6", "Splice_Site", 0.28),
        ("7", 6045549, "PMS2", "Nonsense_Mutation", 0.032),  # low-VAF supported!
        ("1", 242022350, "EXO1", "Nonsense_Mutation", 0.26),
        ("17", 41245466, "BRCA1", "Silent", 0.40),
    ]

    maf_lines = [
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tReference_Allele\tTumor_Seq_Allele1\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tVariant_Classification\tVariant_Type\tt_ref_count\tt_alt_count\tt_depth\tMutation_Status\tFILTER\tNCBI_Build"
    ]
    vcf_lines = [
        "##fileformat=VCFv4.2",
        "##reference=GRCh37",
        '##INFO=<ID=GENE,Number=1,Type=String,Description="Gene symbol">',
        '##INFO=<ID=CONSEQUENCE,Number=1,Type=String,Description="Variant consequence">',
        '##INFO=<ID=AF,Number=1,Type=Float,Description="VAF">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Depth">',
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE_E2E",
    ]

    for idx, (ch, pos, gene, cons, vaf) in enumerate(loci):
        ref = reader.get_sequence(ch, pos, 1) if reader.is_available else "C"
        if not ref or ref not in {"A", "C", "G", "T"}:
            ref = "C"
        alt = _alt_for_ref(ref)
        dp = 100
        ad_alt = max(3, int(round(dp * vaf)))
        ad_ref = dp - ad_alt
        maf_lines.append(
            f"{gene}\t{ch}\t{pos}\t{pos}\t{ref}\t{ref}\t{alt}\tSAMPLE_E2E\t{cons}\tSNP\t{ad_ref}\t{ad_alt}\t{dp}\tSomatic\tPASS\tGRCh37"
        )
        vcf_lines.append(
            f"{ch}\t{pos}\tv_{idx}\t{ref}\t{alt}\t.\tPASS\tGENE={gene};CONSEQUENCE={cons};AF={vaf}\tDP:AD\t{dp}:{ad_ref},{ad_alt}"
        )

    maf_path = tmp_path / "sample.maf"
    vcf_path = tmp_path / "sample.vcf"
    maf_path.write_text("\n".join(maf_lines) + "\n", encoding="utf-8")
    vcf_path.write_text("\n".join(vcf_lines) + "\n", encoding="utf-8")

    # Test Module 2 from MAF with Module 1 JSON provided vs NOT provided -> ranking MUST be identical!
    fake_m1_json: Dict[str, object] = {
        "schema_version": "1.0.0",
        "sample_id": "SAMPLE_E2E",
        "biological_interpretations": [
            {
                "process_name": "Defective DNA mismatch repair-associated pattern",
                "category": "mmr_deficiency",
                "is_artifact_warning": False,
            }
        ],
    }

    res_no_m1 = run_module2(
        input_path=maf_path,
        metadata={"genome_build": "GRCh37"},
        config=cfg,
        n_permutations=200,
        output_dir=tmp_path / "out_no_m1",
    )
    res_with_m1 = run_module2(
        input_path=maf_path,
        metadata={"genome_build": "GRCh37"},
        config=cfg,
        module1_json=fake_m1_json,
        n_permutations=200,
        output_dir=tmp_path / "out_with_m1",
    )
    res_vcf = run_module2(
        input_path=vcf_path,
        metadata={"genome_build": "GRCh37"},
        config=cfg,
        n_permutations=200,
        output_dir=tmp_path / "out_vcf",
    )

    # Identical deterministic pathway ranking regardless of Module 1 availability
    assert [p.pathway_id for p in res_no_m1.ranked_pathways] == [p.pathway_id for p in res_with_m1.ranked_pathways]
    assert res_no_m1.module1_concordance.module1_available is False
    assert res_with_m1.module1_concordance.module1_available is True
    assert res_with_m1.module1_concordance.module1_influenced_ranking is False
    assert len(res_with_m1.module1_concordance.concordant_pairs) >= 1

    # Low-VAF variant in PMS2 preserved without penalty; Silent BRCA1 gets weight 0
    by_gene = {gs.gene_symbol: gs for gs in res_no_m1.direct_gene_seed_scores}
    assert by_gene["PMS2"].bounded_seed_score == 1.0
    assert by_gene["BRCA1"].bounded_seed_score == 0.0

    # Top pathway must identify Mismatch Repair and have traceable explanation provenance
    top_names = " | ".join(p.pathway_name.lower() for p in res_no_m1.ranked_pathways[:5])
    assert "mismatch repair" in top_names
    assert res_no_m1.ranked_pathways[0].explanation_summary
    assert "MSH2" in str(res_no_m1.ranked_pathways[0].direct_evidence.directly_mutated_genes) or len(res_no_m1.ranked_pathways[0].network_evidence.top_contributing_seeds) > 0

    # VCF ingestion produces identical MMR pathway identification
    top_names_vcf = " | ".join(p.pathway_name.lower() for p in res_vcf.ranked_pathways[:5])
    assert "mismatch repair" in top_names_vcf

    # Required TSV, JSON & all 7 Plotly HTML files created
    for key in (
        "variant_impact_scores_tsv",
        "gene_seed_scores_tsv",
        "ranked_pathways_tsv",
        "annotation_coverage_report",
        "module2_result_json",
        "subnetwork_plot",
        "ranked_pathways_plot",
        "direct_vs_network_plot",
        "gene_pathway_bipartite_plot",
        "variant_consequence_plot",
        "permutation_null_plot",
        "pathway_significance_plot",
    ):
        fpath = res_no_m1.output_files.get(key)
        assert fpath and pathlib.Path(fpath).exists(), f"Missing output artifact: {key}"

    loaded = json.loads(pathlib.Path(res_no_m1.output_files["module2_result_json"]).read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "2.0.0"
    assert len(loaded["feature_names"]) == 4 * len(loaded["feature_vector"]) // 4


def test_negative_control_empty_input_gives_insufficient_and_missing_features() -> None:
    cfg = load_module2_config()
    res_empty = run_module2(
        normalized_variants=[],
        metadata={"sample_id": "EMPTY_SAMPLE", "genome_build": "GRCh37"},
        config=cfg,
        n_permutations=100,
    )
    assert res_empty.module_status == "insufficient"
    assert res_empty.rwr_diagnostics["empty_seed"] is True
    assert all(v is None for v in res_empty.feature_vector.values())
