"""Tests for deterministic gene identifier & alias resolution (Task 19)."""

from __future__ import annotations

from src.pathways.gene_mapper import GeneMapper
from src.pathways.string_loader import StringProteinInfo


def _mini_mapper() -> GeneMapper:
    info = {
        "9606.ENSP0001": StringProteinInfo("9606.ENSP0001", "MLH1", 756, "Mismatch repair"),
        "9606.ENSP0002": StringProteinInfo("9606.ENSP0002", "BRCA1", 1863, "DNA repair"),
        "9606.ENSP0003": StringProteinInfo("9606.ENSP0003", "GENEA", 400, "Gene A"),
        "9606.ENSP0004": StringProteinInfo("9606.ENSP0004", "GENEB", 500, "Gene B"),
    }
    hgnc = {"MLH1": {"9606.ENSP0001"}, "BRCA1": {"9606.ENSP0002"}}
    alias = {
        "HNPCC2": {"9606.ENSP0001"},
        "SHARED_ALIAS": {"9606.ENSP0003", "9606.ENSP0004"},
    }
    ensg = {
        "ENSG00000076242": {"9606.ENSP0001"},
        "ENSG00000012048": {"9606.ENSP0002"},
    }
    entrez = {"4292": {"9606.ENSP0001"}}
    rx_genes = {"MLH1", "BRCA1", "HIST_RX_ONLY"}
    return GeneMapper.from_raw_tables(info, hgnc, alias, ensg, entrez, rx_genes)


def test_gene_alias_and_ensembl_resolution() -> None:
    mapper = _mini_mapper()
    r_alias = mapper.resolve(gene_symbol="HNPCC2")
    assert r_alias.mapped_gene_symbol == "MLH1"
    assert r_alias.mapped_string_id == "9606.ENSP0001"
    assert r_alias.mapping_status == "mapped_string_and_reactome"

    r_ensg = mapper.resolve(gene_symbol=None, ensembl_gene_id="ENSG00000012048.14")
    assert r_ensg.mapped_gene_symbol == "BRCA1"
    assert r_ensg.mapping_status == "mapped_string_and_reactome"

    r_entrez = mapper.resolve(gene_symbol=None, entrez_gene_id="4292")
    assert r_entrez.mapped_gene_symbol == "MLH1"


def test_ambiguous_alias_does_not_duplicate() -> None:
    mapper = _mini_mapper()
    r_amb = mapper.resolve(gene_symbol="SHARED_ALIAS")
    assert r_amb.mapping_status == "ambiguous"
    assert r_amb.mapped_gene_symbol is None
    assert r_amb.mapped_string_id is None
    assert set(r_amb.ambiguous_candidates) == {"GENEA", "GENEB"}


def test_reactome_only_gene_absent_from_string_is_preserved() -> None:
    mapper = _mini_mapper()
    r_rx = mapper.resolve(gene_symbol="HIST_RX_ONLY")
    assert r_rx.mapped_gene_symbol == "HIST_RX_ONLY"
    assert r_rx.in_string is False
    assert r_rx.in_reactome is True
    assert r_rx.mapping_status == "mapped_reactome_only"


def test_missing_and_unmappable_gene_reported_cleanly() -> None:
    mapper = _mini_mapper()
    r_miss = mapper.resolve(gene_symbol=".")
    assert r_miss.mapping_status == "unresolved"
    assert r_miss.resolution_method == "missing_gene_identifier"

    r_unk = mapper.resolve(gene_symbol="COMPLETELY_UNKNOWN_XYZ")
    assert r_unk.mapping_status == "unresolved"
