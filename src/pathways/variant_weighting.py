"""Configurable deterministic variant impact weighting & bounded gene seed aggregation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.pathways.gene_mapper import GeneMapper
from src.schemas.pathway_results import GeneSeedRecord, VariantImpactRecord
from src.schemas.variants import NormalizedVariant

_STOP_GAINED_TERMS = {
    "nonsense_mutation",
    "stop_gained",
    "nonsense",
}

_FRAMESHIFT_TERMS = {
    "frame_shift_del",
    "frame_shift_ins",
    "frameshift_variant",
    "frameshift",
}

_ESSENTIAL_SPLICE_TERMS = {
    "splice_site",
    "splice_donor_variant",
    "splice_acceptor_variant",
}

_SPLICE_REGION_TERMS = {
    "splice_region_variant",
    "splice_region",
}

_INFRAME_INDEL_TERMS = {
    "in_frame_del",
    "in_frame_ins",
    "inframe_deletion",
    "inframe_insertion",
}

_START_STOP_LOST_TERMS = {
    "translation_start_site",
    "start_lost",
    "stop_lost",
    "nonstop_mutation",
}

_MISSENSE_TERMS = {
    "missense_mutation",
    "missense_variant",
    "missense",
}

_SYNONYMOUS_TERMS = {
    "silent",
    "synonymous_variant",
    "synonymous",
    "synonymous_snv",
    "stop_retained_variant",
}

_REGULATORY_UTR_TERMS = {
    "5'utr",
    "3'utr",
    "5_prime_utr_variant",
    "3_prime_utr_variant",
    "5'flank",
    "3'flank",
    "rna",
    "upstream_gene_variant",
    "downstream_gene_variant",
    "regulatory_region_variant",
}


def _parse_functional_prediction(
    sift: Optional[str],
    polyphen: Optional[str],
    explicit_pred: Optional[str],
    impact_rating: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(normalized_prediction_class, human_readable_summary)``.

    Classes: ``"damaging"``, ``"benign"``, ``"conflicting"``, or ``None`` (missing/uncertain).
    """
    notes: List[str] = []
    damaging_votes = 0
    benign_votes = 0

    for label, raw in (("Prediction", explicit_pred), ("SIFT", sift), ("PolyPhen", polyphen)):
        if not raw or str(raw).strip() in {".", "NA", "na", "None", ""}:
            continue
        val = str(raw).strip()
        notes.append(f"{label}={val}")
        low = val.lower()
        if any(tok in low for tok in ("deleterious", "probably_damaging", "possibly_damaging", "damaging", "pathogenic", "disease_causing")):
            if "low_confidence" in low and "tolerated" in low:
                benign_votes += 1
            else:
                damaging_votes += 1
        elif any(tok in low for tok in ("tolerated", "benign", "neutral", "polymorphism")):
            benign_votes += 1

    if impact_rating and str(impact_rating).strip().upper() == "HIGH":
        notes.append("IMPACT=HIGH")
        damaging_votes += 1

    summary = "; ".join(notes) if notes else None
    if damaging_votes > 0 and benign_votes == 0:
        return "damaging", summary
    if benign_votes > 0 and damaging_votes == 0:
        return "benign", summary
    if damaging_votes > 0 and benign_votes > 0:
        return "conflicting", summary
    return None, summary


def classify_variant_impact(
    consequence: Optional[str],
    variant_type: Optional[str],
    sift: Optional[str],
    polyphen: Optional[str],
    explicit_pred: Optional[str],
    impact_rating: Optional[str],
    weights_cfg: Dict[str, Any],
) -> Tuple[str, float, bool, Optional[str]]:
    """Deterministically score a somatic mutation as a network seed.

    Returns ``(impact_category, weight, is_uncertain_consequence, functional_summary)``.
    Never penalizes low-VAF variants and never auto-promotes rare missense to damaging.
    """
    wmap = weights_cfg.get("weights", {})
    pred_cls, pred_summary = _parse_functional_prediction(
        sift=sift,
        polyphen=polyphen,
        explicit_pred=explicit_pred,
        impact_rating=impact_rating,
    )

    if not consequence or str(consequence).strip() in {".", "NA", "na", "None", ""}:
        if impact_rating and str(impact_rating).strip().upper() == "HIGH":
            return "stop_gained_or_high_impact", float(wmap.get("stop_gained", 1.00)), True, pred_summary or "IMPACT=HIGH"
        if variant_type in {"INS", "DEL"}:
            # Unannotated coding indel without explicit frameshift/inframe annotation stays uncertain
            return "uncertain_indel_consequence", float(wmap.get("uncertain_missense", 0.25)), True, pred_summary
        return "missing_consequence", float(wmap.get("non_coding_or_other", 0.00)), True, pred_summary

    tokens = {
        tok.strip().lower()
        for sep_part in str(consequence).replace(",", "&").replace(";", "&").split("&")
        for tok in [sep_part]
        if tok.strip()
    }

    if tokens & _STOP_GAINED_TERMS:
        return "stop_gained", float(wmap.get("stop_gained", 1.00)), False, pred_summary
    if tokens & _FRAMESHIFT_TERMS:
        return "frameshift", float(wmap.get("frameshift", 1.00)), False, pred_summary
    if tokens & _ESSENTIAL_SPLICE_TERMS:
        return "essential_splice", float(wmap.get("essential_splice", 0.90)), False, pred_summary
    if tokens & _START_STOP_LOST_TERMS:
        return "start_or_stop_lost", float(wmap.get("start_or_stop_lost", 0.85)), False, pred_summary
    if tokens & _INFRAME_INDEL_TERMS:
        return "inframe_indel", float(wmap.get("inframe_indel", 0.60)), False, pred_summary
    if tokens & _SPLICE_REGION_TERMS:
        return "non_essential_splice_region", float(wmap.get("non_essential_splice_region", 0.40)), True, pred_summary
    if tokens & _MISSENSE_TERMS:
        if pred_cls == "damaging":
            return "damaging_missense", float(wmap.get("damaging_missense", 0.70)), False, pred_summary
        if pred_cls == "benign":
            return "benign_missense", float(wmap.get("benign_missense", 0.10)), False, pred_summary
        return "uncertain_missense", float(wmap.get("uncertain_missense", 0.25)), True, pred_summary
    if tokens & _SYNONYMOUS_TERMS:
        return "synonymous", float(wmap.get("synonymous", 0.00)), False, pred_summary
    if tokens & _REGULATORY_UTR_TERMS:
        return "regulatory_or_utr", float(wmap.get("regulatory_or_utr", 0.10)), True, pred_summary

    return "non_coding_or_other", float(wmap.get("non_coding_or_other", 0.00)), True, pred_summary


def aggregate_gene_weights(
    weights: List[float],
    method: str = "bounded_saturating",
    extra_alpha: float = 0.25,
    cap: float = 1.25,
) -> float:
    """Aggregate multiple mutation weights on the same gene cleanly with bounded growth."""
    if not weights:
        return 0.0
    max_w = float(max(weights))
    if max_w <= 0.0:
        return 0.0
    if method == "max" or len(weights) == 1:
        return min(cap, max_w)
    # Bounded saturating multi-hit bonus: extra mutations give diminishing tanh boost up to cap
    extra_sum = float(sum(weights) - max_w)
    bounded = max_w + float(extra_alpha) * math.tanh(max(0.0, extra_sum))
    return float(min(cap, bounded))


@dataclass
class WeightingSummary:
    """Output of mapping and weighting all retained somatic variants."""

    variant_records: List[VariantImpactRecord]
    gene_seeds: List[GeneSeedRecord]
    annotation_coverage_report: Dict[str, Any]
    missing_consequence_count: int
    uncertain_consequence_count: int
    ambiguous_gene_count: int
    unresolved_gene_count: int


def score_variants_and_aggregate_genes(
    retained_variants: Iterable[NormalizedVariant],
    gene_mapper: GeneMapper,
    gene_degree_map: Dict[str, int],
    gene_weighted_degree_map: Dict[str, float],
    gene_length_bp_map: Dict[str, int],
    supplemental_annotations: Optional[Dict[str, Dict[str, Any]]] = None,
    weighting_cfg: Optional[Dict[str, Any]] = None,
    callable_bed_provided: bool = False,
) -> WeightingSummary:
    """Map variants to genes, compute consequence weights, and build bounded gene seed scores."""
    cfg = dict(weighting_cfg or {})
    agg_method = str(cfg.get("gene_aggregation_method", "bounded_saturating"))
    agg_alpha = float(cfg.get("gene_aggregation_extra_alpha", 0.25))
    agg_cap = float(cfg.get("gene_aggregation_cap", 1.25))
    supp_map = supplemental_annotations or {}

    variant_records: List[VariantImpactRecord] = []
    by_gene_variants: Dict[str, List[VariantImpactRecord]] = {}
    gene_meta: Dict[str, Dict[str, Any]] = {}

    consequence_present = 0
    prediction_present = 0
    low_vaf_count = 0
    missing_cons_count = 0
    uncertain_cons_count = 0
    ambiguous_count = 0
    unresolved_count = 0
    annotated_variant_count = 0
    annotated_mapped_variant_count = 0
    distinct_raw_annotated_genes: set[str] = set()
    mapping_status_counts: Dict[str, int] = {}
    _unresolved_terms = {"unknown", ".", "na", "nan", "none", "null", "unresolved", "intergenic"}

    for v in retained_variants:
        supp = supp_map.get(v.normalized_variant_id, {})
        raw_ensg = supp.get("ensembl_gene_id") or v.ensembl_gene_id
        raw_entrez = supp.get("entrez_gene_id")
        consequence = supp.get("consequence") or v.variant_classification
        if consequence and str(consequence).strip() in {".", "NA", "na", "nan", "NaN", "None"}:
            consequence = None
        sift = supp.get("sift")
        polyphen = supp.get("polyphen")
        explicit_pred = supp.get("functional_prediction")
        impact_rating = supp.get("impact")
        pop_af = supp.get("population_af")
        cons_is_usable = bool(consequence and str(consequence).strip().lower() not in _unresolved_terms)
        ann_src = str(supp.get("annotation_source") or ("input_table" if cons_is_usable else "missing"))

        if cons_is_usable:
            consequence_present += 1
        else:
            missing_cons_count += 1

        raw_sym = v.gene_symbol or supp.get("hugo_symbol")
        if raw_sym and str(raw_sym).strip().lower() in _unresolved_terms:
            raw_sym = None
        has_gene_token = bool(raw_sym or raw_ensg)
        if has_gene_token:
            annotated_variant_count += 1
            distinct_raw_annotated_genes.add(str(raw_sym or raw_ensg).strip().upper())

        mapping = gene_mapper.resolve(
            gene_symbol=raw_sym,
            ensembl_gene_id=raw_ensg,
            entrez_gene_id=raw_entrez,
        )
        mapping_status_counts[mapping.mapping_status] = mapping_status_counts.get(mapping.mapping_status, 0) + 1
        if mapping.mapping_status in {"mapped_string_and_reactome", "mapped_string_only", "mapped_reactome_only"} and has_gene_token:
            annotated_mapped_variant_count += 1
        if mapping.mapping_status == "ambiguous":
            ambiguous_count += 1
        elif mapping.mapping_status == "unresolved":
            unresolved_count += 1

        impact_cat, weight, is_uncertain, pred_summary = classify_variant_impact(
            consequence=consequence,
            variant_type=v.variant_type,
            sift=sift,
            polyphen=polyphen,
            explicit_pred=explicit_pred,
            impact_rating=impact_rating,
            weights_cfg=cfg,
        )
        if pred_summary:
            prediction_present += 1
        if is_uncertain:
            uncertain_cons_count += 1

        is_low_vaf = bool("LOW_VAF_PRESERVED" in v.qc_flags or (v.vaf is not None and v.vaf < 0.05))
        if is_low_vaf:
            low_vaf_count += 1

        rec = VariantImpactRecord(
            normalized_variant_id=v.normalized_variant_id,
            sample_id=v.sample_id,
            chromosome=v.chromosome,
            start_position=v.start_position,
            reference_allele=v.reference_allele,
            alternate_allele=v.alternate_allele,
            raw_gene_symbol=v.gene_symbol,
            raw_ensembl_gene_id=raw_ensg,
            mapped_gene_symbol=mapping.mapped_gene_symbol,
            mapped_string_id=mapping.mapped_string_id,
            mapping_status=mapping.mapping_status,
            variant_consequence=consequence,
            variant_type=v.variant_type,
            functional_prediction=pred_summary,
            population_af=float(pop_af) if pop_af is not None else None,
            vaf=v.vaf,
            total_depth=v.total_depth,
            alt_read_count=v.alt_read_count,
            impact_category=impact_cat,
            impact_weight=round(weight, 6),
            is_uncertain_consequence=is_uncertain,
            is_low_vaf_preserved=is_low_vaf,
            annotation_source=ann_src,
            qc_flags=list(v.qc_flags),
        )
        variant_records.append(rec)

        if mapping.mapped_gene_symbol and mapping.mapping_status in {
            "mapped_string_and_reactome",
            "mapped_string_only",
            "mapped_reactome_only",
        }:
            g = mapping.mapped_gene_symbol
            by_gene_variants.setdefault(g, []).append(rec)
            gene_meta[g] = {
                "ensembl_gene_id": mapping.mapped_ensembl_gene_id,
                "string_id": mapping.mapped_string_id,
                "in_string": mapping.in_string,
                "in_reactome": mapping.in_reactome,
            }

    # Build raw gene seed scores, then normalize STRING-mapped seed sum to 1.0 (while retaining raw bounded scores)
    raw_seeds: List[GeneSeedRecord] = []
    for g in sorted(by_gene_variants):
        vrecs = by_gene_variants[g]
        weights = [vr.impact_weight for vr in vrecs]
        bounded = aggregate_gene_weights(weights, method=agg_method, extra_alpha=agg_alpha, cap=agg_cap)
        meta_g = gene_meta[g]
        len_bp = gene_length_bp_map.get(g)
        len_src = (
            "callable_bed_and_coding_length"
            if (callable_bed_provided and len_bp)
            else ("string_protein_cds_approx" if len_bp else "missing")
        )
        raw_seeds.append(
            GeneSeedRecord(
                gene_symbol=g,
                ensembl_gene_id=meta_g["ensembl_gene_id"],
                string_id=meta_g["string_id"],
                in_string=bool(meta_g["in_string"]),
                in_reactome=bool(meta_g["in_reactome"]),
                mutation_count=len(vrecs),
                damaging_mutation_count=sum(1 for w in weights if w > 0.0),
                max_variant_weight=round(max(weights), 6),
                sum_variant_weight=round(sum(weights), 6),
                bounded_seed_score=round(bounded, 6),
                normalized_seed_score=0.0,
                gene_length_bp=len_bp,
                length_source=len_src,
                string_degree=int(gene_degree_map.get(g, 0)),
                string_weighted_degree=round(float(gene_weighted_degree_map.get(g, 0.0)), 6),
                consequences=sorted({vr.variant_consequence for vr in vrecs if vr.variant_consequence}),
                variant_ids=[vr.normalized_variant_id for vr in vrecs],
            )
        )

    total_string_seed = sum(gs.bounded_seed_score for gs in raw_seeds if gs.in_string and gs.bounded_seed_score > 0.0)
    for gs in raw_seeds:
        if gs.in_string and total_string_seed > 0.0 and gs.bounded_seed_score > 0.0:
            gs.normalized_seed_score = round(gs.bounded_seed_score / total_string_seed, 8)
        else:
            gs.normalized_seed_score = 0.0

    # Sort descending by bounded_seed_score, then gene_symbol
    raw_seeds.sort(key=lambda r: (-r.bounded_seed_score, -r.mutation_count, r.gene_symbol))

    n_ret = len(variant_records)
    total_mapped_variants = sum(
        cnt for st, cnt in mapping_status_counts.items()
        if st in {"mapped_string_and_reactome", "mapped_string_only", "mapped_reactome_only"}
    )
    n_distinct_ann = len(distinct_raw_annotated_genes)
    n_mapped_genes = len(raw_seeds)
    n_string_genes = sum(1 for gs in raw_seeds if gs.in_string)
    n_reactome_genes = sum(1 for gs in raw_seeds if gs.in_reactome)
    n_usable_seed_genes = sum(1 for gs in raw_seeds if gs.bounded_seed_score > 0.0)
    n_string_seed_genes = sum(1 for gs in raw_seeds if gs.in_string and gs.bounded_seed_score > 0.0)

    coverage_report = {
        "total_retained_variants": n_ret,
        "annotated_variants_with_gene": annotated_variant_count,
        "variants_with_consequence": consequence_present,
        "variants_with_functional_prediction": prediction_present,
        "low_vaf_variants_preserved": low_vaf_count,
        "missing_consequence_variants": missing_cons_count,
        "uncertain_consequence_variants": uncertain_cons_count,
        "mapping_status_breakdown": mapping_status_counts,
        "consequence_coverage_fraction": round(consequence_present / n_ret, 4) if n_ret > 0 else 0.0,
        "gene_mapping_coverage_fraction": round(total_mapped_variants / n_ret, 4) if n_ret > 0 else 0.0,
        "overall_variant_annotation_coverage": round(annotated_variant_count / n_ret, 4) if n_ret > 0 else 0.0,
        "usable_functional_consequence_fraction": round(consequence_present / n_ret, 4) if n_ret > 0 else 0.0,
        "valid_annotated_gene_coverage": round(n_mapped_genes / n_distinct_ann, 4) if n_distinct_ann > 0 else 0.0,
        "annotated_variant_mapping_coverage": round(annotated_mapped_variant_count / annotated_variant_count, 4) if annotated_variant_count > 0 else 0.0,
        "string_mapping_coverage_among_annotated_genes": round(n_string_genes / n_mapped_genes, 4) if n_mapped_genes > 0 else 0.0,
        "reactome_mapping_coverage_among_annotated_genes": round(n_reactome_genes / n_mapped_genes, 4) if n_mapped_genes > 0 else 0.0,
        "unresolved_or_intergenic_mutation_fraction": round(unresolved_count / n_ret, 4) if n_ret > 0 else 0.0,
        "distinct_annotated_genes": n_distinct_ann,
        "mapped_distinct_genes": n_mapped_genes,
        "string_mapped_distinct_genes": n_string_genes,
        "reactome_mapped_distinct_genes": n_reactome_genes,
        "biological_feature_sufficiency": {
            "sufficient": n_usable_seed_genes > 0,
            "usable_seed_gene_count": n_usable_seed_genes,
            "string_seed_gene_count": n_string_seed_genes,
            "status": "sufficient_for_pathway_scoring" if n_usable_seed_genes > 0 else "insufficient_no_usable_seeds",
        },
        "aggregation_method": agg_method,
        "weighting_version": str(cfg.get("version", "v1.0-frozen")),
    }

    return WeightingSummary(
        variant_records=variant_records,
        gene_seeds=raw_seeds,
        annotation_coverage_report=coverage_report,
        missing_consequence_count=missing_cons_count,
        uncertain_consequence_count=uncertain_cons_count,
        ambiguous_gene_count=ambiguous_count,
        unresolved_gene_count=unresolved_count,
    )
