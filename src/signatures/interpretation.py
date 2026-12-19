"""Deterministic, evidence-grounded biological interpretation using COSMIC v3.6 etiologies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.schemas.signature_results import BiologicalInterpretation, SignatureExposure


@dataclass(frozen=True)
class CosmicEtiologyEntry:
    """Versioned COSMIC signature etiology record."""

    signature_id: str
    family: str
    process_name: str
    category: str
    summary: str
    is_artifact: bool = False


# Grounded in COSMIC Mutational Signatures v3.6 catalogue definitions
COSMIC_V36_ETIOLOGIES: Dict[str, CosmicEtiologyEntry] = {
    # Clock-like / endogenous
    "SBS1": CosmicEtiologyEntry(
        "SBS1", "SBS96", "Clock-like (5-methylcytosine deamination)", "clock_like",
        "Consistent with spontaneous deamination of 5-methylcytosine (endogenous clock-like process correlating with age/mitotic rate).",
    ),
    "SBS5": CosmicEtiologyEntry(
        "SBS5", "SBS96", "Clock-like (endogenous, unknown mechanism)", "clock_like",
        "Consistent with ubiquitous age-associated clock-like mutational process of unknown molecular etiology.",
    ),
    "SBS40a": CosmicEtiologyEntry(
        "SBS40a", "SBS96", "Flat clock-like / unknown endogenous process", "clock_like",
        "Flat spectrum pattern associated with age in certain tissues; overlaps strongly with SBS3 and SBS5.",
    ),
    "SBS40b": CosmicEtiologyEntry(
        "SBS40b", "SBS96", "Flat clock-like / unknown endogenous process", "clock_like",
        "Flat spectrum pattern of unknown etiology; overlaps with SBS5 and SBS40a.",
    ),
    "SBS40c": CosmicEtiologyEntry(
        "SBS40c", "SBS96", "Flat clock-like / unknown endogenous process", "clock_like",
        "Flat spectrum pattern of unknown etiology; high collinearity with SBS5 and SBS3.",
    ),
    # APOBEC
    "SBS2": CosmicEtiologyEntry(
        "SBS2", "SBS96", "APOBEC cytidine deaminase activity", "apobec",
        "Consistent with activity of AID/APOBEC family cytidine deaminases (C>T at TpC dinucleotides).",
    ),
    "SBS13": CosmicEtiologyEntry(
        "SBS13", "SBS96", "APOBEC cytidine deaminase activity", "apobec",
        "Consistent with AID/APOBEC cytidine deaminase activity followed by uracil excision/translesion synthesis (C>G / C>A at TpC).",
    ),
    # Homologous recombination deficiency (HRD-associated)
    "SBS3": CosmicEtiologyEntry(
        "SBS3", "SBS96", "Homologous recombination repair deficiency-associated pattern", "hrd_associated",
        "Flat SBS96 pattern statistically associated in COSMIC with defective homologous recombination DNA repair; does not establish a specific gene mutation or clinical HRD status.",
    ),
    # Mismatch repair deficiency (MMRd)
    "SBS6": CosmicEtiologyEntry("SBS6", "SBS96", "Defective DNA mismatch repair-associated pattern", "mmr_deficiency", "Associated with defective DNA mismatch repair (MMRd) and microsatellite instability."),
    "SBS14": CosmicEtiologyEntry("SBS14", "SBS96", "Concurrent POLE mutation and MMRd-associated pattern", "mmr_deficiency", "Associated with concurrent DNA polymerase epsilon exonuclease dysfunction and mismatch repair deficiency."),
    "SBS15": CosmicEtiologyEntry("SBS15", "SBS96", "Defective DNA mismatch repair-associated pattern", "mmr_deficiency", "Associated with defective DNA mismatch repair (MMRd)."),
    "SBS20": CosmicEtiologyEntry("SBS20", "SBS96", "Concurrent POLD1 and MMRd-associated pattern", "mmr_deficiency", "Associated with concurrent POLD1 dysfunction and defective DNA mismatch repair."),
    "SBS21": CosmicEtiologyEntry("SBS21", "SBS96", "Defective DNA mismatch repair-associated pattern", "mmr_deficiency", "Associated with defective DNA mismatch repair (MMRd)."),
    "SBS26": CosmicEtiologyEntry("SBS26", "SBS96", "Defective DNA mismatch repair-associated pattern", "mmr_deficiency", "Associated with defective DNA mismatch repair (MMRd)."),
    "SBS44": CosmicEtiologyEntry("SBS44", "SBS96", "Defective DNA mismatch repair-associated pattern", "mmr_deficiency", "Associated with defective DNA mismatch repair (MMRd)."),
    # Polymerase proofreading & BER
    "SBS10a": CosmicEtiologyEntry("SBS10a", "SBS96", "Polymerase epsilon proofreading deficiency-associated pattern", "dna_repair_polymerase", "Associated with defective POLE exonuclease proofreading."),
    "SBS10b": CosmicEtiologyEntry("SBS10b", "SBS96", "Polymerase epsilon proofreading deficiency-associated pattern", "dna_repair_polymerase", "Associated with defective POLE exonuclease proofreading."),
    "SBS10c": CosmicEtiologyEntry("SBS10c", "SBS96", "Polymerase delta proofreading deficiency-associated pattern", "dna_repair_polymerase", "Associated with defective POLD1 proofreading."),
    "SBS10d": CosmicEtiologyEntry("SBS10d", "SBS96", "Polymerase delta proofreading deficiency-associated pattern", "dna_repair_polymerase", "Associated with defective POLD1 proofreading."),
    "SBS30": CosmicEtiologyEntry("SBS30", "SBS96", "Defective base excision repair (NTHL1-associated pattern)", "dna_repair_ber", "Associated with defective base excision repair linked to NTHL1 glycosylase deficiency."),
    "SBS36": CosmicEtiologyEntry("SBS36", "SBS96", "Defective base excision repair (MUTYH-associated pattern)", "dna_repair_ber", "Associated with defective base excision repair of oxidative DNA damage (MUTYH-associated pattern)."),
    # Exogenous / environmental / ROS / therapy
    "SBS4": CosmicEtiologyEntry("SBS4", "SBS96", "Tobacco smoking-associated pattern", "exogenous_environmental", "Associated with tobacco smoke carcinogen exposure (bulky guanine adducts)."),
    "SBS7a": CosmicEtiologyEntry("SBS7a", "SBS96", "Ultraviolet light exposure-associated pattern", "exogenous_environmental", "Associated with UV light-induced pyrimidine dimer damage."),
    "SBS7b": CosmicEtiologyEntry("SBS7b", "SBS96", "Ultraviolet light exposure-associated pattern", "exogenous_environmental", "Associated with UV light exposure."),
    "SBS7c": CosmicEtiologyEntry("SBS7c", "SBS96", "Ultraviolet light exposure-associated pattern", "exogenous_environmental", "Associated with UV light exposure."),
    "SBS7d": CosmicEtiologyEntry("SBS7d", "SBS96", "Ultraviolet light exposure-associated pattern", "exogenous_environmental", "Associated with UV light exposure."),
    "SBS11": CosmicEtiologyEntry("SBS11", "SBS96", "Alkylating agent (temozolomide)-associated pattern", "therapy_associated", "Associated with alkylating chemotherapy exposure (temozolomide-like pattern)."),
    "SBS18": CosmicEtiologyEntry("SBS18", "SBS96", "Reactive oxygen species (ROS) damage-associated pattern", "endogenous_ros", "Associated with DNA damage from reactive oxygen species (8-oxoG)."),
    "SBS22a": CosmicEtiologyEntry("SBS22a", "SBS96", "Aristolochic acid exposure-associated pattern", "exogenous_environmental", "Associated with aristolochic acid exposure."),
    "SBS22b": CosmicEtiologyEntry("SBS22b", "SBS96", "Aristolochic acid exposure-associated pattern", "exogenous_environmental", "Associated with aristolochic acid exposure."),
    "SBS31": CosmicEtiologyEntry("SBS31", "SBS96", "Platinum chemotherapy-associated pattern", "therapy_associated", "Associated with prior platinum-based chemotherapy exposure."),
    "SBS35": CosmicEtiologyEntry("SBS35", "SBS96", "Platinum chemotherapy-associated pattern", "therapy_associated", "Associated with prior platinum-based chemotherapy exposure."),
    "SBS88": CosmicEtiologyEntry("SBS88", "SBS96", "Colibactin bacterial toxin-associated pattern", "exogenous_environmental", "Associated with colibactin exposure (pks+ E. coli)."),
    "SBS92": CosmicEtiologyEntry("SBS92", "SBS96", "Tobacco smoking-associated pattern", "exogenous_environmental", "Associated with tobacco smoke exposure."),
    # ID83 etiologies
    "ID1": CosmicEtiologyEntry("ID1", "ID83", "DNA replication slippage (T-homopolymer insertion)", "clock_like_or_mmrd", "1-bp T insertion at long T-homopolymers; linked to replication slippage and elevated in MMRd."),
    "ID2": CosmicEtiologyEntry("ID2", "ID83", "DNA replication slippage (T-homopolymer deletion)", "clock_like_or_mmrd", "1-bp T deletion at long T-homopolymers; linked to replication slippage and elevated in MMRd."),
    "ID3": CosmicEtiologyEntry("ID3", "ID83", "Tobacco smoking-associated indel pattern", "exogenous_environmental", "Associated with tobacco smoking exposure (1-bp C deletions at short C-homopolymers)."),
    "ID5": CosmicEtiologyEntry("ID5", "ID83", "Clock-like indel process", "clock_like", "Age-associated clock-like indel pattern of unknown mechanism."),
    "ID6": CosmicEtiologyEntry(
        "ID6", "ID83", "Homologous recombination repair deficiency-associated indel pattern", "hrd_associated",
        "Deletions >=5 bp with microhomology at breakpoints; statistically associated in COSMIC with defective HR repair, but does not confirm clinical HRD or a specific gene defect.",
    ),
    "ID7": CosmicEtiologyEntry("ID7", "ID83", "Defective DNA mismatch repair indel pattern", "mmr_deficiency", "Associated with defective DNA mismatch repair (MMRd)."),
    "ID8": CosmicEtiologyEntry("ID8", "ID83", "Double-strand break repair (NHEJ)-associated indel pattern", "dna_repair_dsb", "Associated with non-homologous end-joining (NHEJ) double-strand break repair or TOP2A-related patterns."),
    "ID13": CosmicEtiologyEntry("ID13", "ID83", "UV exposure-associated indel pattern", "exogenous_environmental", "Associated with ultraviolet light exposure."),
    "ID18": CosmicEtiologyEntry("ID18", "ID83", "Colibactin exposure-associated indel pattern", "exogenous_environmental", "Associated with colibactin DNA damage."),
}

COSMIC_V36_ARTIFACT_SIGNATURES = {
    "SBS27", "SBS43", "SBS45", "SBS46", "SBS47", "SBS48", "SBS49", "SBS50",
    "SBS51", "SBS52", "SBS53", "SBS54", "SBS55", "SBS56", "SBS57", "SBS58",
    "SBS59", "SBS60", "SBS95",
}

for _art_id in sorted(COSMIC_V36_ARTIFACT_SIGNATURES):
    COSMIC_V36_ETIOLOGIES[_art_id] = CosmicEtiologyEntry(
        _art_id,
        "SBS96",
        f"Potential sequencing/alignment artifact ({_art_id})",
        "sequencing_artifact",
        f"COSMIC v3.6 classifies {_art_id} as a possible sequencing, alignment, or FFPE/technical artifact rather than a confirmed biological mutational process.",
        is_artifact=True,
    )


def get_cosmic_etiology(signature_id: str) -> Optional[CosmicEtiologyEntry]:
    """Return curated COSMIC v3.6 etiology metadata for a signature, if available."""
    return COSMIC_V36_ETIOLOGIES.get(signature_id)


def interpret_signatures(
    sbs_exposures: List[SignatureExposure],
    id_exposures: List[SignatureExposure],
    sbs_status: str,
    id_status: str,
    cosmic_version: str = "3.6",
    min_report_exposure: float = 0.05,
) -> List[BiologicalInterpretation]:
    """Generate deterministic, evidence-grounded interpretations from recovered signatures.

    Strictly avoids clinical diagnoses, causative gene-defect proof, or treatment
    recommendations, and preserves confidence limitations and ambiguity.
    """
    interpretations: List[BiologicalInterpretation] = []
    source_label = f"COSMIC v{cosmic_version}"

    active_sbs = [
        e for e in sbs_exposures
        if e.relative_exposure >= min_report_exposure
        and e.interpretation_status in {"supported", "conditional"}
    ]
    active_id = [
        e for e in id_exposures
        if e.relative_exposure >= min_report_exposure
        and e.interpretation_status in {"supported", "conditional"}
    ]

    # Group active signatures by biological process category
    by_category: Dict[str, List[Tuple[str, SignatureExposure]]] = {}
    for fam, exp_list in (("SBS96", active_sbs), ("ID83", active_id)):
        for exp in exp_list:
            entry = COSMIC_V36_ETIOLOGIES.get(exp.signature_id)
            cat = entry.category if entry else "uncharacterized"
            by_category.setdefault(cat, []).append((fam, exp))

    # Cross-family concordance check: HRD-like pattern (e.g., SBS3 + ID6 if both independently recovered)
    hrd_items = by_category.get("hrd_associated", [])
    if hrd_items:
        sig_ids = [e.signature_id for _, e in hrd_items]
        has_sbs_hrd = any(f == "SBS96" for f, _ in hrd_items)
        has_id_hrd = any(f == "ID83" for f, _ in hrd_items)
        combined = float(sum(e.relative_exposure for _, e in hrd_items) / (2.0 if (has_sbs_hrd and has_id_hrd) else 1.0))
        all_supported = all(e.interpretation_status == "supported" for _, e in hrd_items)
        collinear = any(bool(e.collinear_with) for _, e in hrd_items)

        if has_sbs_hrd and has_id_hrd and all_supported:
            conf = "moderate_convergent"
            summary = (
                f"Independent recovery of {', '.join(sig_ids)} across both SBS96 and ID83 spectra "
                f"shows a pattern consistent with homologous recombination deficiency-associated mutagenesis ({source_label})."
            )
        else:
            conf = "low_conditional" if (not all_supported or collinear) else "moderate_single_family"
            summary = (
                f"Detected HRD-associated signature candidate(s) ({', '.join(sig_ids)}) in a single mutation family "
                f"or with conditional/collinear uncertainty ({source_label})."
            )
        interpretations.append(
            BiologicalInterpretation(
                process_name="Homologous recombination repair deficiency-associated pattern",
                category="hrd_associated",
                supporting_signatures=sig_ids,
                combined_relative_exposure=round(combined, 4),
                confidence_level=conf,
                evidence_summary=summary,
                limitations=(
                    "Mutational signatures are statistical associations, not proof of a specific gene defect "
                    "(e.g., BRCA1/2) or confirmed clinical HRD; SBS3 has substantial spectral overlap with SBS5 and SBS40."
                ),
                cosmic_version=cosmic_version,
            )
        )

    # MMR deficiency-associated
    mmr_items = by_category.get("mmr_deficiency", [])
    if mmr_items:
        sig_ids = [e.signature_id for _, e in mmr_items]
        combined = float(min(1.0, sum(e.relative_exposure for _, e in mmr_items)))
        conf = "high" if all(e.interpretation_status == "supported" for _, e in mmr_items) else "conditional"
        interpretations.append(
            BiologicalInterpretation(
                process_name="Mismatch repair deficiency-associated pattern",
                category="mmr_deficiency",
                supporting_signatures=sig_ids,
                combined_relative_exposure=round(combined, 4),
                confidence_level=conf,
                evidence_summary=(
                    f"Detected MMRd-associated signature(s) ({', '.join(sig_ids)}) documented in {source_label}."
                ),
                limitations="Requires orthogonal MSI or MMR gene/expression evidence for confirmation; does not imply clinical diagnosis or therapy selection.",
                cosmic_version=cosmic_version,
            )
        )

    # APOBEC
    apobec_items = by_category.get("apobec", [])
    if apobec_items:
        sig_ids = [e.signature_id for _, e in apobec_items]
        combined = float(min(1.0, sum(e.relative_exposure for _, e in apobec_items)))
        conf = "high" if all(e.interpretation_status == "supported" for _, e in apobec_items) else "conditional"
        interpretations.append(
            BiologicalInterpretation(
                process_name="APOBEC cytidine deaminase mutational pattern",
                category="apobec",
                supporting_signatures=sig_ids,
                combined_relative_exposure=round(combined, 4),
                confidence_level=conf,
                evidence_summary=f"Detected APOBEC-associated pattern ({', '.join(sig_ids)}) per {source_label}.",
                limitations="Reflects APOBEC-like mutational footprint; does not establish driver etiology or therapeutic sensitivity.",
                cosmic_version=cosmic_version,
            )
        )

    # Other documented biological categories
    for cat_key, proc_label, lim_text in (
        (
            "dna_repair_polymerase",
            "Polymerase proofreading deficiency-associated pattern",
            "Statistical signature association only; verify polymerase exonuclease domain variants independently.",
        ),
        (
            "dna_repair_ber",
            "Base excision repair deficiency-associated pattern",
            "Statistical signature association only; does not establish germline or somatic BER gene inactivation.",
        ),
        (
            "dna_repair_dsb",
            "Double-strand break repair (NHEJ)-associated indel pattern",
            "Indel signature association per COSMIC; interpretation is conditional on indel mutation burden.",
        ),
        (
            "clock_like",
            "Clock-like / age-associated endogenous mutational processes",
            "Clock-like signatures (especially SBS5 and SBS40a/b/c) exhibit flat spectra that can be collinear with SBS3 at moderate or low mutation counts.",
        ),
        (
            "clock_like_or_mmrd",
            "Homopolymer replication slippage indel pattern (ID1/ID2)",
            "ID1 and ID2 occur at baseline levels across tissues and are markedly elevated in MMRd; interpret alongside SBS spectra.",
        ),
        (
            "exogenous_environmental",
            "Exogenous / environmental exposure-associated pattern",
            "Mutational signature similarity alone does not prove historical exposure without clinical/epidemiological context.",
        ),
        (
            "therapy_associated",
            "Prior therapy-associated mutational pattern",
            "Pattern consistent with prior mutagenic therapy exposure in COSMIC; verify treatment history independently.",
        ),
        (
            "endogenous_ros",
            "Reactive oxygen species (ROS)-associated pattern",
            "May reflect endogenous oxidative damage or sample handling/storage oxidation artifacts.",
        ),
    ):
        items = by_category.get(cat_key, [])
        if not items:
            continue
        sig_ids = [e.signature_id for _, e in items]
        combined = float(min(1.0, sum(e.relative_exposure for _, e in items)))
        conf = "supported" if all(e.interpretation_status == "supported" for _, e in items) else "conditional"
        if any(e.collinear_with for _, e in items) and conf == "supported":
            conf = "conditional_collinear"
        sig_details = []
        for _, e in items:
            entry = COSMIC_V36_ETIOLOGIES.get(e.signature_id)
            if entry:
                sig_details.append(f"{e.signature_id}={e.relative_exposure:.1%} [{entry.process_name}: {entry.summary}]")
            else:
                sig_details.append(f"{e.signature_id}={e.relative_exposure:.1%}")
        interpretations.append(
            BiologicalInterpretation(
                process_name=proc_label,
                category=cat_key,
                supporting_signatures=sig_ids,
                combined_relative_exposure=round(combined, 4),
                confidence_level=conf,
                evidence_summary=(
                    f"Recovered {', '.join(sig_ids)} ({source_label}): " + "; ".join(sig_details)
                ),
                limitations=lim_text,
                cosmic_version=cosmic_version,
            )
        )

    # Sequencing artifacts
    art_items = by_category.get("sequencing_artifact", [])
    if art_items:
        sig_ids = [e.signature_id for _, e in art_items]
        combined = float(min(1.0, sum(e.relative_exposure for _, e in art_items)))
        interpretations.append(
            BiologicalInterpretation(
                process_name="Potential sequencing or sample-processing artifact signatures",
                category="sequencing_artifact",
                supporting_signatures=sig_ids,
                combined_relative_exposure=round(combined, 4),
                confidence_level="warning",
                evidence_summary=(
                    f"Detected {source_label} artifact-annotated signature(s): {', '.join(sig_ids)}."
                ),
                limitations="Review variant calling filters, FFPE damage, strand bias, or reference alignment quality before biological interpretation.",
                cosmic_version=cosmic_version,
                is_artifact_warning=True,
            )
        )

    # Uncharacterized / novel COSMIC v3.6 signatures
    unchar_items = by_category.get("uncharacterized", [])
    if unchar_items:
        sig_ids = [e.signature_id for _, e in unchar_items]
        combined = float(min(1.0, sum(e.relative_exposure for _, e in unchar_items)))
        interpretations.append(
            BiologicalInterpretation(
                process_name="Signatures of unknown or uncharacterized etiology",
                category="uncharacterized",
                supporting_signatures=sig_ids,
                combined_relative_exposure=round(combined, 4),
                confidence_level="ambiguous",
                evidence_summary=(
                    f"Recovered {source_label} signature(s) without an established primary etiology in curated rules: {', '.join(sig_ids)}."
                ),
                limitations="Etiology is unconfirmed or ambiguous in COSMIC v3.6; do not infer a biological mechanism.",
                cosmic_version=cosmic_version,
            )
        )

    if not interpretations:
        interpretations.append(
            BiologicalInterpretation(
                process_name="Insufficient or unresolvable mutational signature evidence",
                category="insufficient_evidence",
                supporting_signatures=[],
                combined_relative_exposure=0.0,
                confidence_level="insufficient",
                evidence_summary=(
                    f"No signatures met reporting confidence thresholds (SBS status={sbs_status}, ID status={id_status})."
                ),
                limitations="Insufficient mutation burden or unstable decomposition precludes biological interpretation.",
                cosmic_version=cosmic_version,
            )
        )

    return interpretations
