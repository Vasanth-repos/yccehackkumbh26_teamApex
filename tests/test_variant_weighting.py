"""Tests for deterministic variant impact weighting and bounded gene aggregation (Task 19)."""

from __future__ import annotations

from src.pathways.gene_mapper import GeneMapper
from src.pathways.pipeline import load_module2_config
from src.pathways.string_loader import StringProteinInfo
from src.pathways.variant_weighting import (
    aggregate_gene_weights,
    classify_variant_impact,
    score_variants_and_aggregate_genes,
)
from src.schemas.variants import NormalizedVariant


def test_consequence_weights_and_no_overclassification() -> None:
    cfg = load_module2_config()["variant_weighting"]

    c_stop, w_stop, u_stop, _ = classify_variant_impact("Nonsense_Mutation", "SNP", None, None, None, None, cfg)
    c_fs, w_fs, _, _ = classify_variant_impact("Frame_Shift_Del", "DEL", None, None, None, None, cfg)
    c_sp, w_sp, _, _ = classify_variant_impact("Splice_Site", "SNP", None, None, None, None, cfg)
    c_dm, w_dm, u_dm, _ = classify_variant_impact("Missense_Mutation", "SNP", "deleterious(0.01)", "probably_damaging(0.99)", None, None, cfg)
    c_um, w_um, u_um, _ = classify_variant_impact("Missense_Mutation", "SNP", None, None, None, None, cfg)
    c_bm, w_bm, u_bm, _ = classify_variant_impact("Missense_Mutation", "SNP", "tolerated(0.4)", "benign(0.02)", None, None, cfg)
    c_syn, w_syn, _, _ = classify_variant_impact("Silent", "SNP", None, None, None, None, cfg)
    c_miss, w_miss, u_miss, _ = classify_variant_impact(None, "SNP", None, None, None, None, cfg)

    assert (c_stop, w_stop, u_stop) == ("stop_gained", 1.00, False)
    assert (c_fs, w_fs) == ("frameshift", 1.00)
    assert (c_sp, w_sp) == ("essential_splice", 0.90)
    assert (c_dm, w_dm, u_dm) == ("damaging_missense", 0.70, False)
    # Plain missense without prediction must stay uncertain (never auto-promoted to damaging)
    assert (c_um, w_um, u_um) == ("uncertain_missense", 0.25, True)
    assert (c_bm, w_bm, u_bm) == ("benign_missense", 0.10, False)
    assert (c_syn, w_syn) == ("synonymous", 0.00)
    assert (c_miss, w_miss, u_miss) == ("missing_consequence", 0.00, True)


def test_bounded_gene_aggregation_prevents_passenger_flooding() -> None:
    single_stop = aggregate_gene_weights([1.0], method="bounded_saturating", extra_alpha=0.25, cap=1.25)
    many_passengers = aggregate_gene_weights([0.25] * 50, method="bounded_saturating", extra_alpha=0.25, cap=1.25)
    max_only = aggregate_gene_weights([0.25] * 50, method="max", extra_alpha=0.25, cap=1.25)

    assert single_stop == 1.0
    assert many_passengers <= 0.50
    assert many_passengers < single_stop
    assert max_only == 0.25


def test_low_vaf_not_penalized_and_distinct_genes_preserved() -> None:
    cfg = load_module2_config()["variant_weighting"]
    info = {
        "9606.ENSP0001": StringProteinInfo("9606.ENSP0001", "ATM", 3056, "DNA repair"),
        "9606.ENSP0002": StringProteinInfo("9606.ENSP0002", "TTN", 34350, "Long gene"),
    }
    mapper = GeneMapper.from_raw_tables(info, {}, {}, {}, {}, {"ATM"})
    variants = [
        NormalizedVariant(
            sample_id="S1", chromosome="11", start_position=108100000, end_position=108100000,
            reference_allele="C", alternate_allele="T", genome_build="GRCh37",
            original_variant_id="v1", normalized_variant_id="GRCh37:11:108100000:C>T",
            gene_symbol="ATM", variant_classification="Nonsense_Mutation", variant_type="SNP",
            alt_read_count=4, total_depth=160, vaf=0.025, qc_flags=["LOW_VAF_PRESERVED"], is_retained=True,
        ),
        # 5 uncertain missense hits in TTN
        *[
            NormalizedVariant(
                sample_id="S1", chromosome="2", start_position=179400000 + i * 10, end_position=179400000 + i * 10,
                reference_allele="G", alternate_allele="A", genome_build="GRCh37",
                original_variant_id=f"ttn_{i}", normalized_variant_id=f"GRCh37:2:{179400000+i*10}:G>A",
                gene_symbol="TTN", variant_classification="Missense_Mutation", variant_type="SNP",
                vaf=0.30, is_retained=True,
            )
            for i in range(5)
        ],
    ]
    ws = score_variants_and_aggregate_genes(
        retained_variants=variants,
        gene_mapper=mapper,
        gene_degree_map={"ATM": 50, "TTN": 20},
        gene_weighted_degree_map={"ATM": 40.0, "TTN": 15.0},
        gene_length_bp_map={"ATM": 9168, "TTN": 103050},
        weighting_cfg=cfg,
    )
    by_g = {gs.gene_symbol: gs for gs in ws.gene_seeds}
    assert by_g["ATM"].bounded_seed_score == 1.0
    assert by_g["TTN"].bounded_seed_score <= 0.50
    assert by_g["ATM"].bounded_seed_score > by_g["TTN"].bounded_seed_score
    assert ws.variant_records[0].is_low_vaf_preserved is True
    assert len(ws.gene_seeds) == 2
