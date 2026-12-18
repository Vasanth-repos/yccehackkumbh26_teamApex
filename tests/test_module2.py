"""Tests for Module 2: Hotspots, TCGA MC3, STRING network, Reactome enrichment & Module 1 continuation."""

from __future__ import annotations

import gzip
import json
import pathlib
import zipfile

import pytest

from src.annotation.hotspots_lookup import load_hotspot_catalogue
from src.annotation.mc3_lookup import ensure_mc3_index
from src.annotation.prioritizer import prioritize_variants
from src.network.pipeline import run_module2
from src.network.reactome_enrichment import load_reactome_database, run_reactome_enrichment
from src.network.string_graph import build_string_subgraphs, load_string_reference
from src.schemas.variants import NormalizedVariant


def test_hotspot_catalogue_and_rare_variant_distinction(repo_root: pathlib.Path) -> None:
    cat = load_hotspot_catalogue(repo_root)
    assert cat.available is True
    # BRAF V600 (chr7:140453136) and PIK3CA E545 (chr3:178936091) in hotspots_v2
    braf_hit = cat.match("7", 140453136, gene_symbol="BRAF")
    assert braf_hit is not None
    assert braf_hit.hugo_symbol == "BRAF"
    assert braf_hit.samples_count > 100

    miss_hit = cat.match("1", 1234567, gene_symbol="UNKNOWN_GENE")
    assert miss_hit is None


def test_mc3_sqlite_indexing_and_denominators(tmp_path: pathlib.Path) -> None:
    maf_gz = tmp_path / "mini_mc3.maf.gz"
    rows = [
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tReference_Allele\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tVariant_Classification\tHGVSp_Short",
        "BRAF\t7\t140453136\t140453136\tA\tT\tTCGA-AA-0001-01A\tMissense_Mutation\tp.V600E",
        "BRAF\t7\t140453136\t140453136\tA\tT\tTCGA-AA-0002-01A\tMissense_Mutation\tp.V600E",
        "MLH1\t3\t37067240\t37067240\tC\tT\tTCGA-BB-0003-01A\tNonsense_Mutation\tp.R226*",
    ]
    with gzip.open(maf_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")

    qc_tsv = tmp_path / "qc.tsv"
    qc_tsv.write_text(
        "patient_barcode\tcancer type\tDo_not_use\n"
        "TCGA-AA-0001\tCOAD\tFalse\n"
        "TCGA-AA-0002\tCOAD\tFalse\n"
        "TCGA-BB-0003\tUCEC\tFalse\n"
        "TCGA-CC-0004\tCOAD\tTrue\n",
        encoding="utf-8",
    )

    db_path = tmp_path / "mc3_test.sqlite"
    mc3 = ensure_mc3_index(
        repo_root=tmp_path,
        mc3_maf_gz=maf_gz,
        sqlite_path=db_path,
        tcga_cdr_xlsx=tmp_path / "missing_cdr.xlsx",
        tcga_quality_tsv=qc_tsv,
    )
    assert mc3.available is True
    assert mc3.pancan_denominator == 3  # TCGA-CC-0004 excluded via Do_not_use=True
    assert mc3.cancer_denominators["COAD"] == 2

    m = mc3.lookup_variant("7", 140453136, "A", "T", cancer_type="COAD")
    assert m is not None
    assert m.pancan_count == 2
    assert m.cancer_count == 2
    assert m.cancer_frequency == pytest.approx(1.0)
    assert m.hgvsp_short == "p.V600E"
    mc3.close()


def test_string_separate_graphs_and_reactome_enrichment(tmp_path: pathlib.Path) -> None:
    # Build synthetic STRING + Reactome fixtures for deterministic unit test
    info_gz = tmp_path / "info.txt.gz"
    with gzip.open(info_gz, "wt", encoding="utf-8") as fh:
        fh.write("#string_protein_id\tpreferred_name\tprotein_size\tannotation\n")
        for idx, g in enumerate(["MLH1", "MSH2", "MSH6", "PMS2", "TP53", "BRCA1", "FANCA", "RAD51", "PALB2", "ATM"], 1):
            fh.write(f"9606.ENSP{idx:05d}\t{g}\t500\tdesc\n")

    links_gz = tmp_path / "links.txt.gz"
    with gzip.open(links_gz, "wt", encoding="utf-8") as fh:
        fh.write("protein1 protein2 combined_score\n")
        fh.write("9606.ENSP00001 9606.ENSP00002 990\n")
        fh.write("9606.ENSP00002 9606.ENSP00003 950\n")
        fh.write("9606.ENSP00001 9606.ENSP00004 940\n")

    phys_gz = tmp_path / "phys.txt.gz"
    with gzip.open(phys_gz, "wt", encoding="utf-8") as fh:
        fh.write("protein1 protein2 experimental database textmining combined_score\n")
        fh.write("9606.ENSP00001 9606.ENSP00002 800 900 100 950\n")

    gmt_zip = tmp_path / "reactome.gmt.zip"
    with zipfile.ZipFile(gmt_zip, "w") as zf:
        bg_genes = "\t".join(f"BG{i}" for i in range(1, 30))
        gmt_lines = [
            "Mismatch Repair\tR-HSA-5358508\tMLH1\tMSH2\tMSH6\tPMS2\tEXO1",
            "Homology Directed Repair\tR-HSA-5693538\tBRCA1\tRAD51\tPALB2\tATM\tFANCA",
            f"Generic Cell Cycle\tR-HSA-1640170\tTP53\tATM\tCDK1\tCDK2\tCCNB1\tE2F1\t{bg_genes}",
        ]
        zf.writestr("ReactomePathways.gmt", "\n".join(gmt_lines) + "\n")

    sref = load_string_reference(
        tmp_path, info_gz=info_gz, aliases_gz=tmp_path / "none.gz", links_gz=links_gz, physical_links_gz=phys_gz
    )
    assert sref.available is True

    cat = load_hotspot_catalogue(tmp_path)  # empty catalogue -> rare somatic
    mc3 = ensure_mc3_index(tmp_path)       # unavailable -> graceful
    vars_in = [
        NormalizedVariant("S1", "3", 37067240, 37067240, "C", "T", "GRCh37", "v1", "GRCh37:3:37067240:C>T", gene_symbol="MLH1", variant_classification="Nonsense_Mutation", variant_type="SNP"),
        NormalizedVariant("S1", "2", 47641559, 47641559, "G", "A", "GRCh37", "v2", "GRCh37:2:47641559:G>A", gene_symbol="MSH2", variant_classification="Frame_Shift_Del", variant_type="DEL"),
    ]
    ann = prioritize_variants(vars_in, cat, mc3)
    assert all(a.rarity_category == "rare_somatic" for a in ann)

    ssum = build_string_subgraphs(ann, sref)
    assert ssum.functional_edges == 3
    assert ssum.physical_edges == 1
    assert any(n["gene_symbol"] in {"MSH6", "PMS2"} for n in ssum.top_neighbor_genes)

    rdb = load_reactome_database(tmp_path, gmt_zip=gmt_zip)
    assert rdb.available is True
    pws = run_reactome_enrichment(
        ann, rdb, ssum, active_signature_categories={"mmr_deficiency"}
    )
    assert len(pws) >= 1
    assert pws[0].pathway_id == "R-HSA-5358508"
    assert pws[0].fdr_qvalue < 0.05
    assert any("MMRd" in n for n in pws[0].signature_concordance_notes)


def test_module1_to_module2_real_datasets_continuation(tmp_path: pathlib.Path, repo_root: pathlib.Path) -> None:
    """Verify end-to-end Module 2 execution from a Module 1 output directory using real repo assets."""
    m1_dir = tmp_path / "m1_out"
    m1_dir.mkdir(parents=True)

    tsv_path = m1_dir / "normalized_variants.tsv"
    tsv_path.write_text(
        "sample_id\tchromosome\tstart_position\tend_position\treference_allele\talternate_allele\t"
        "gene_symbol\tvariant_classification\tvariant_type\tref_read_count\talt_read_count\ttotal_depth\t"
        "vaf\tmutation_status\tfilter_status\tgenome_build\ttumor_purity\tmajor_copy_number\t"
        "minor_copy_number\toriginal_variant_id\tnormalized_variant_id\treference_validated\tqc_flags\n"
        "PAT_M2\t7\t140453136\t140453136\tA\tT\tBRAF\tMissense_Mutation\tSNP\t50\t30\t80\t0.375\tSomatic\tPASS\tGRCh37\t\t\t\tv1\tGRCh37:7:140453136:A>T\tTrue\t\n"
        "PAT_M2\t3\t178936091\t178936091\tG\tA\tPIK3CA\tMissense_Mutation\tSNP\t55\t25\t80\t0.3125\tSomatic\tPASS\tGRCh37\t\t\t\tv2\tGRCh37:3:178936091:G>A\tTrue\t\n"
        "PAT_M2\t3\t37067240\t37067240\tC\tT\tMLH1\tNonsense_Mutation\tSNP\t55\t25\t80\t0.3125\tSomatic\tPASS\tGRCh37\t\t\t\tv3\tGRCh37:3:37067240:C>T\tTrue\t\n"
        "PAT_M2\t2\t47641559\t47641559\tG\tA\tMSH2\tFrame_Shift_Del\tDEL\t50\t25\t75\t0.3333\tSomatic\tPASS\tGRCh37\t\t\t\tv4\tGRCh37:2:47641559:G>A\tTrue\t\n",
        encoding="utf-8",
    )
    m1_json = m1_dir / "module1_result.json"
    m1_json.write_text(
        json.dumps(
            {
                "sample_id": "PAT_M2",
                "genome_build": "GRCh37",
                "sbs96_mutation_count": 400,
                "id83_mutation_count": 80,
                "sbs_result_status": "supported",
                "id_result_status": "supported",
                "biological_interpretations": [
                    {
                        "process_name": "Mismatch repair deficiency-associated pattern",
                        "category": "mmr_deficiency",
                        "supporting_signatures": ["SBS6", "SBS15"],
                        "confidence_level": "conditional",
                    }
                ],
                "output_files": {"normalized_variants_tsv": str(tsv_path)},
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "m2_out"
    res = run_module2(module1_dir=m1_dir, cancer_type="COADREAD", output_dir=out_dir)

    assert res.sample_id == "PAT_M2"
    assert res.variant_summary["hotspot_hits"] >= 2  # BRAF & PIK3CA matched from real hotspots_v2
    assert len(res.prioritized_pathways) > 0
    assert res.string_network.functional_edges > 0
    assert res.string_network.physical_edges > 0
    assert (out_dir / "module2_result.json").exists()
    assert (out_dir / "prioritized_variants.tsv").exists()
    assert (out_dir / "prioritized_pathways.tsv").exists()
    assert (out_dir / "string_interactions.tsv").exists()
