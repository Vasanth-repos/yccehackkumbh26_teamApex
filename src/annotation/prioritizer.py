"""Variant annotation and evidence-grounded prioritization for Module 2."""

from __future__ import annotations

import csv
import pathlib
from typing import Any, Dict, List, Optional, Sequence

from src.annotation.hotspots_lookup import HotspotCatalogue
from src.annotation.mc3_lookup import Mc3Index
from src.schemas.module2_results import AnnotatedVariant
from src.schemas.variants import NormalizedVariant

_HIGH_IMPACT = {
    "Frame_Shift_Del",
    "Frame_Shift_Ins",
    "Nonsense_Mutation",
    "Splice_Site",
    "Translation_Start_Site",
    "Nonstop_Mutation",
}
_MODERATE_IMPACT = {
    "Missense_Mutation",
    "In_Frame_Del",
    "In_Frame_Ins",
    "Splice_Region",
}
_LOW_IMPACT = {
    "Silent",
    "3'UTR",
    "5'UTR",
    "Intron",
    "IGR",
    "RNA",
    "3'Flank",
    "5'Flank",
}


def load_normalized_variants_tsv(tsv_path: str | pathlib.Path) -> List[NormalizedVariant]:
    """Load retained normalized variants emitted by Module 1 (`normalized_variants.tsv`)."""
    p = pathlib.Path(tsv_path)
    if not p.exists():
        raise FileNotFoundError(f"Normalized variants TSV not found: '{p}'")

    def _opt_int(val: str) -> Optional[int]:
        s = (val or "").strip()
        return int(float(s)) if s else None

    def _opt_float(val: str) -> Optional[float]:
        s = (val or "").strip()
        return float(s) if s else None

    records: List[NormalizedVariant] = []
    with open(p, "rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            ref_val_raw = (row.get("reference_validated") or "").strip().lower()
            ref_val: Optional[bool] = (
                True if ref_val_raw == "true" else (False if ref_val_raw == "false" else None)
            )
            flags_raw = (row.get("qc_flags") or "").strip()
            records.append(
                NormalizedVariant(
                    sample_id=(row.get("sample_id") or "").strip(),
                    chromosome=(row.get("chromosome") or "").strip(),
                    start_position=int(row["start_position"]),
                    end_position=int(row["end_position"]),
                    reference_allele=(row.get("reference_allele") or "").strip(),
                    alternate_allele=(row.get("alternate_allele") or "").strip(),
                    genome_build=(row.get("genome_build") or "").strip(),
                    original_variant_id=(row.get("original_variant_id") or "").strip(),
                    normalized_variant_id=(row.get("normalized_variant_id") or "").strip(),
                    gene_symbol=(row.get("gene_symbol") or "").strip() or None,
                    variant_classification=(row.get("variant_classification") or "").strip() or None,
                    variant_type=(row.get("variant_type") or "").strip() or None,
                    ref_read_count=_opt_int(row.get("ref_read_count", "")),
                    alt_read_count=_opt_int(row.get("alt_read_count", "")),
                    total_depth=_opt_int(row.get("total_depth", "")),
                    vaf=_opt_float(row.get("vaf", "")),
                    mutation_status=(row.get("mutation_status") or "").strip() or None,
                    filter_status=(row.get("filter_status") or "").strip() or None,
                    tumor_purity=_opt_float(row.get("tumor_purity", "")),
                    major_copy_number=_opt_float(row.get("major_copy_number", "")),
                    minor_copy_number=_opt_float(row.get("minor_copy_number", "")),
                    reference_validated=ref_val,
                    qc_flags=[f for f in flags_raw.split(";") if f],
                    is_retained=True,
                )
            )
    return records


def _impact_weight(vclass: Optional[str], vtype: Optional[str]) -> float:
    vc = (vclass or "").strip()
    if vc in _HIGH_IMPACT:
        return 1.0
    if vc in _MODERATE_IMPACT:
        return 0.65
    if vc in _LOW_IMPACT:
        return 0.15
    if (vtype or "").upper() in {"INS", "DEL"}:
        return 0.60
    return 0.35


def prioritize_variants(
    variants: Sequence[NormalizedVariant],
    hotspots: HotspotCatalogue,
    mc3: Mc3Index,
    cancer_type: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> List[AnnotatedVariant]:
    """Annotate Module 1 normalized variants with Hotspots + MC3 recurrence and rank them."""
    cfg = dict(config or {})
    ann_cfg = cfg.get("annotation", {})
    mc3_rec_min = int(ann_cfg.get("mc3_recurrent_min_samples", 3))

    annotated: List[AnnotatedVariant] = []
    for v in variants:
        if not v.is_retained:
            continue

        mc3_hit = mc3.lookup_variant(
            chromosome=v.chromosome,
            start_position=v.start_position,
            reference_allele=v.reference_allele,
            alternate_allele=v.alternate_allele,
            cancer_type=cancer_type,
        )
        gene = v.gene_symbol or (mc3_hit.hugo_symbol if mc3_hit else None)
        vclass = v.variant_classification or (mc3_hit.variant_classification if mc3_hit else None)
        hgvsp = mc3_hit.hgvsp_short if mc3_hit else None

        hs_hit = hotspots.match(
            chromosome=v.chromosome,
            start_position=v.start_position,
            gene_symbol=gene,
            hgvsp_short=hgvsp,
        )

        impact_w = _impact_weight(vclass, v.variant_type)
        notes: List[str] = []

        if hs_hit is not None:
            rarity = "hotspot_recurrent"
            notes.append(
                f"Matched Cancer Hotspots ({hs_hit.level}, {hs_hit.samples_count} cohort samples)."
            )
        elif mc3_hit is not None and mc3_hit.pancan_count >= mc3_rec_min:
            rarity = "mc3_recurrent_non_hotspot"
            notes.append(
                f"Recurrent in TCGA MC3 ({mc3_hit.pancan_count} patients) outside hotspot catalogue."
            )
        elif (vclass or "") in _LOW_IMPACT or not gene:
            rarity = "non_coding_or_low_impact"
        else:
            rarity = "rare_somatic"
            notes.append(
                "Rare/patient-specific somatic variant (absent from hotspot catalogue; absence does not imply harmlessness)."
            )

        if v.vaf is not None and v.vaf < 0.05:
            notes.append(f"Low-VAF somatic support preserved (VAF={v.vaf:.3f}).")

        # Transparent additive prioritization score (0 - 3 scale)
        score = impact_w
        if hs_hit is not None:
            score += 1.25
        if mc3_hit is not None and mc3_hit.pancan_count > 0:
            score += min(0.75, 0.15 * mc3_hit.pancan_count)
        if v.vaf is not None and v.vaf >= 0.15:
            score += 0.10

        if hs_hit is not None or impact_w >= 0.95:
            tier = "tier1_hotspot_or_truncating"
        elif (mc3_hit is not None and mc3_hit.pancan_count >= mc3_rec_min) or impact_w >= 0.60:
            tier = "tier2_recurrent_or_damaging"
        elif impact_w >= 0.30:
            tier = "tier3_rare_candidate"
        else:
            tier = "tier4_low_or_silent"

        annotated.append(
            AnnotatedVariant(
                normalized_variant_id=v.normalized_variant_id,
                sample_id=v.sample_id,
                chromosome=v.chromosome,
                start_position=v.start_position,
                end_position=v.end_position,
                reference_allele=v.reference_allele,
                alternate_allele=v.alternate_allele,
                gene_symbol=gene,
                variant_classification=vclass,
                variant_type=v.variant_type,
                vaf=v.vaf,
                total_depth=v.total_depth,
                hotspot_match=hs_hit is not None,
                hotspot_level=hs_hit.level if hs_hit else "none",
                hotspot_samples_count=hs_hit.samples_count if hs_hit else None,
                hotspot_qvalue=hs_hit.qvalue if hs_hit else None,
                hotspot_tumor_types=list(hs_hit.tumor_types) if hs_hit else [],
                mc3_matched=mc3_hit is not None,
                mc3_pancan_count=mc3_hit.pancan_count if mc3_hit else 0,
                mc3_pancan_frequency=mc3_hit.pancan_frequency if mc3_hit else None,
                mc3_cancer_count=mc3_hit.cancer_count if mc3_hit else None,
                mc3_cancer_frequency=mc3_hit.cancer_frequency if mc3_hit else None,
                mc3_dominant_consequence=mc3_hit.variant_classification if mc3_hit else None,
                mc3_hgvsp_short=hgvsp,
                rarity_category=rarity,
                functional_impact_weight=round(impact_w, 4),
                priority_score=round(score, 4),
                priority_tier=tier,
                evidence_notes=notes,
            )
        )

    annotated.sort(key=lambda a: (-a.priority_score, -(a.mc3_pancan_count or 0), a.chromosome, a.start_position))
    return annotated
