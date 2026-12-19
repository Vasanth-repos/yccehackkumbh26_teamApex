"""Tests for direct Reactome scoring, hierarchy handling, and fixed feature ordering (Task 19)."""

from __future__ import annotations

import pathlib

from src.pathways.direct_enrichment import compute_direct_pathway_enrichment
from src.pathways.graph_builder import build_and_cache_pathway_references
from src.pathways.pathway_scoring import (
    build_fixed_order_feature_vector,
    build_normalized_pathway_weight_matrix,
    compute_raw_network_pathway_scores,
    detect_hierarchy_redundancy,
)
from src.pathways.pipeline import load_module2_config
from src.pathways.rwr import run_rwr
from src.schemas.pathway_results import GeneSeedRecord

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_direct_reactome_and_size_normalized_scoring() -> None:
    cfg = load_module2_config()
    assets = build_and_cache_pathway_references(_REPO_ROOT, config=cfg)

    # Pick non-STRING Reactome gene + STRING MMR genes
    rx_only_gene = next(iter(sorted(assets.reactome.all_reactome_genes - set(assets.genes))))
    seeds = [
        GeneSeedRecord(
            gene_symbol="MLH1", ensembl_gene_id=None, string_id=assets.gene_to_idx and assets.string_ids[assets.gene_to_idx["MLH1"]],
            in_string=True, in_reactome=True, mutation_count=1, damaging_mutation_count=1,
            max_variant_weight=1.0, sum_variant_weight=1.0, bounded_seed_score=1.0, normalized_seed_score=0.5,
            gene_length_bp=2268, length_source="string", string_degree=50, string_weighted_degree=40.0,
        ),
        GeneSeedRecord(
            gene_symbol="MSH2", ensembl_gene_id=None, string_id=assets.string_ids[assets.gene_to_idx["MSH2"]],
            in_string=True, in_reactome=True, mutation_count=1, damaging_mutation_count=1,
            max_variant_weight=1.0, sum_variant_weight=1.0, bounded_seed_score=1.0, normalized_seed_score=0.5,
            gene_length_bp=2802, length_source="string", string_degree=50, string_weighted_degree=40.0,
        ),
        GeneSeedRecord(
            gene_symbol=rx_only_gene, ensembl_gene_id=None, string_id=None,
            in_string=False, in_reactome=True, mutation_count=1, damaging_mutation_count=1,
            max_variant_weight=1.0, sum_variant_weight=1.0, bounded_seed_score=1.0, normalized_seed_score=0.0,
            gene_length_bp=None, length_source="missing", string_degree=0, string_weighted_degree=0.0,
        ),
    ]
    direct_map, _ = compute_direct_pathway_enrichment(seeds, assets.reactome)
    assert "R-HSA-5358508" in direct_map
    assert direct_map["R-HSA-5358508"].direct_mutated_gene_count == 2
    assert direct_map["R-HSA-5358508"].ora_q_value is not None

    # Non-STRING Reactome gene must still show direct hits in at least one Reactome pathway
    rx_only_hits = [ev for ev in direct_map.values() if rx_only_gene in ev.directly_mutated_genes]
    assert len(rx_only_hits) >= 1

    # Size-normalized network pathway scores & fixed feature ordering
    norm_pw = build_normalized_pathway_weight_matrix(assets, size_norm_exponent=1.0)
    seed_vec = assets.transition_matrix[:, assets.gene_to_idx["MLH1"]].toarray().ravel() * 0.0
    seed_vec[assets.gene_to_idx["MLH1"]] = 0.5
    seed_vec[assets.gene_to_idx["MSH2"]] = 0.5
    rwr_res = run_rwr(assets.transition_matrix, seed_vec, restart_prob=0.5)
    raw_pw = compute_raw_network_pathway_scores(norm_pw, rwr_res.propagated)
    assert len(raw_pw) == len(assets.pathway_ids)

    # Check hierarchy redundancy detection on nested Mismatch Repair pathways
    hier = detect_hierarchy_redundancy(["R-HSA-5358508", "R-HSA-73884", "R-HSA-5358565"], assets, jaccard_threshold=0.75)
    assert hier["R-HSA-5358508"] is None

    # Fixed feature vector checks empty vs valid distinction
    fnames_valid, fvec_valid = build_fixed_order_feature_vector(
        assets, raw_pw, {"R-HSA-5358508": 10.0}, {"R-HSA-5358508": 0.001}, direct_map, empty_sample=False
    )
    fnames_empty, fvec_empty = build_fixed_order_feature_vector(
        assets, raw_pw * 0.0, {}, {}, direct_map, empty_sample=True
    )
    assert fnames_valid == fnames_empty
    assert len(fnames_valid) == 4 * len(assets.pathway_ids)
    assert fvec_valid["pw_R-HSA-5358508_net_score"] > 0.0
    assert fvec_empty["pw_R-HSA-5358508_net_score"] is None
