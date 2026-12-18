"""Deterministic Cross-Module Biological Concordance Synthesizer (Module 6)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


_SUBTYPE_TO_TCGA: Dict[str, str] = {
    "Lung Adenocarcinoma": "LUAD",
    "Lung Squamous Cell Carcinoma": "LUSC",
    "Infiltrating Ductal Carcinoma": "BRCA",
    "Infiltrating Lobular Carcinoma": "BRCA",
    "Endometrioid endometrial adenocarcinoma": "UCEC",
    "Serous endometrial adenocarcinoma": "UCEC",
    "Kidney Clear Cell Renal Carcinoma": "KIRC",
    "Kidney Papillary Renal Cell Carcinoma": "KIRP",
    "Astrocytoma": "LGG",
    "Oligodendroglioma": "LGG",
}

_BIOLOGY_AXES: List[Tuple[str, set[str], Tuple[str, ...]]] = [
    (
        "DNA Mismatch Repair Deficiency (MMRd / MSI)",
        {"SBS6", "SBS14", "SBS15", "SBS20", "SBS21", "SBS26", "SBS44", "ID1", "ID2", "ID7"},
        ("mismatch repair", "mmr", "base excision repair", "dna repair"),
    ),
    (
        "Homologous Recombination Repair Deficiency (HRD)",
        {"SBS3", "SBS8", "ID6", "ID8"},
        ("homologous recombination", "double-strand break", "brca1", "brca2", "fanconi", "dna repair"),
    ),
    (
        "APOBEC Cytidine Deaminase Mutagenesis",
        {"SBS2", "SBS13"},
        ("innate immune", "cytidine deaminase", "interferon", "cell cycle", "tp53"),
    ),
    (
        "Tobacco / Exogenous Mutational Damage",
        {"SBS4", "SBS29", "SBS92", "ID3"},
        ("xenobiotic", "cytochrome p450", "nrf2", "tp53", "cell cycle", "mapk", "egfr"),
    ),
    (
        "PI3K / PTEN / Cell-Cycle Oncogenic Signaling",
        {"SBS1", "SBS5", "SBS10a", "SBS10b"},
        ("pi3k", "pten", "akt", "mtor", "cell cycle", "g1/s", "fgfr", "signaling by egfr"),
    ),
]


def infer_tcga_code_from_subtype(predicted_subtype: Optional[str]) -> Optional[str]:
    """Map predicted Module 3 V5 histological subtype to TCGA cohort code cleanly."""
    if not predicted_subtype:
        return None
    return _SUBTYPE_TO_TCGA.get(predicted_subtype)


def build_cross_module_concordance(
    sample_id: str,
    m1_dict: Optional[Dict[str, Any]],
    m2_dict: Optional[Dict[str, Any]],
    m3_sub_dict: Optional[Dict[str, Any]],
    m4_clone_dict: Optional[Dict[str, Any]],
    m5_res_dict: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Synthesize evidence links, agreements, disagreements, and abstentions across Modules 1-5."""
    # Extract active signatures (relative_exposure >= 0.08)
    active_sigs: Dict[str, Dict[str, Any]] = {}
    for key in ("sbs_signatures", "id_signatures"):
        for s in (m1_dict or {}).get(key) or []:
            exp = float(s.get("relative_exposure") or 0.0)
            if exp >= 0.08:
                active_sigs[str(s.get("signature_name"))] = {
                    "exposure": round(exp, 4),
                    "stability": s.get("bootstrap_stability"),
                }

    # Extract top ranked pathways (top 30)
    ranked_pws = list((m2_dict or {}).get("ranked_pathways") or [])[:30]

    # Match cross-module biological axes
    concordance_axes: List[Dict[str, Any]] = []
    for axis_name, axis_sigs, pw_terms in _BIOLOGY_AXES:
        matched_sigs = sorted(sig for sig in active_sigs if sig in axis_sigs)
        matched_pws = []
        for pw in ranked_pws:
            pname = str(pw.get("pathway_name") or "").lower()
            if any(t in pname for t in pw_terms):
                de = pw.get("direct_evidence") or {}
                ne = pw.get("network_evidence") or {}
                matched_pws.append({
                    "pathway_id": pw.get("pathway_id"),
                    "pathway_name": pw.get("pathway_name"),
                    "rank": pw.get("rank"),
                    "q_value": ne.get("fdr_q_value") if ne.get("fdr_q_value") is not None else de.get("ora_q_value"),
                    "direct_genes": de.get("directly_mutated_genes") or [],
                })

        if matched_sigs and matched_pws:
            strength = "strong_concordance"
        elif matched_sigs or matched_pws:
            strength = "partial_single_modality"
        else:
            continue

        # Check matching clones / CIViC genes on those pathways
        pw_genes = {g for pw in matched_pws for g in (pw.get("direct_genes") or [])}
        clonal_links = []
        for c in (m4_clone_dict or {}).get("clones") or []:
            c_genes = set(c.get("genes") or [])
            shared = sorted(pw_genes & c_genes)
            if shared:
                clonal_links.append({
                    "clone_id": c.get("clone_id"),
                    "is_trunk": bool(c.get("is_trunk")),
                    "mean_ccf": c.get("mean_ccf"),
                    "shared_drivers": shared,
                })

        civic_links = [
            f"{m.get('gene_symbol')} ({m.get('therapy_name')}: {m.get('significance')})"
            for m in ((m5_res_dict or {}).get("civic_matches") or [])
            if m.get("gene_symbol") in pw_genes
        ][:5]

        concordance_axes.append({
            "biological_axis": axis_name,
            "concordance_status": strength,
            "module1_signatures": [{"signature": s, **active_sigs[s]} for s in matched_sigs],
            "module2_pathways": matched_pws[:5],
            "module4_clonal_timing": clonal_links,
            "module5_civic_evidence": civic_links,
        })

    concordance_axes.sort(key=lambda d: (0 if d["concordance_status"] == "strong_concordance" else 1, d["biological_axis"]))

    # Module status summary & disagreement / limitation checks
    module_statuses = {
        "module1_sbs": (m1_dict or {}).get("sbs_result_status", "unavailable"),
        "module1_id": (m1_dict or {}).get("id_result_status", "unavailable"),
        "module2_pathways": (m2_dict or {}).get("module_status", "unavailable"),
        "module3_subtype": (m3_sub_dict or {}).get("prediction_status", "unavailable"),
        "module4_clones": (m4_clone_dict or {}).get("module_status", "unavailable"),
        "module5_resistance": (m5_res_dict or {}).get("module_status", "unavailable"),
    }

    agreements: List[str] = []
    disagreements_and_flags: List[str] = []

    strong_n = sum(1 for a in concordance_axes if a["concordance_status"] == "strong_concordance")
    if strong_n > 0:
        agreements.append(
            f"{strong_n} independent biological axis(es) showed concordant support across COSMIC mutational signatures and Reactome/STRING pathways."
        )
    if (m3_sub_dict or {}).get("predicted_subtype"):
        p_top = ((m3_sub_dict or {}).get("calibrated_probabilities") or [{}])[0].get("probability")
        agreements.append(
            f"V5 Subtype Classifier ({module_statuses['module3_subtype']}) assigned '{m3_sub_dict.get('predicted_subtype')}' (calibrated p={p_top})."
        )
    if (m4_clone_dict or {}).get("clones"):
        tr = next((c for c in m4_clone_dict["clones"] if c.get("is_trunk")), None)
        if tr:
            agreements.append(
                f"Clonal evolution tree resolved {len(m4_clone_dict['clones'])} population(s) with truncal cluster {tr.get('clone_id')} (CCF={tr.get('mean_ccf')})."
            )
    if (m5_res_dict or {}).get("rotational_plans"):
        rp0 = m5_res_dict["rotational_plans"][0]
        drugs0 = rp0.get("drugs") or []
        pair_txt = " <-> ".join(drugs0) if drugs0 else rp0.get("plan_id", "Schedule 1")
        agreements.append(
            f"Rotational therapy simulation evaluated {len(m5_res_dict['rotational_plans'])} alternating schedule(s); top preclinical schedule: {pair_txt}."
        )

    for mname, st in module_statuses.items():
        if st in {"insufficient", "insufficient_features", "out_of_distribution", "invalid_input", "failed", "unavailable"}:
            disagreements_and_flags.append(f"{mname} returned '{st}' — downstream clinical assertions must account for this abstention.")

    for w in (m1_dict or {}).get("quality_warnings") or []:
        if "collinearity" in str(w).lower() or "unstable" in str(w).lower():
            disagreements_and_flags.append(f"Module 1 QC: {w}")
    if (m4_clone_dict or {}).get("tree_uniqueness_status") == "ambiguous_multiple_valid_trees" or len((m4_clone_dict or {}).get("candidate_trees") or []) > 1:
        disagreements_and_flags.append(
            f"Module 4 Clonal Tree: Single-sample phylogenetic topology is ambiguous ({len(m4_clone_dict.get('candidate_trees') or [])} plausible trees)."
        )
    if (m5_res_dict or {}).get("civic_matches"):
        res_alerts = sum(1 for m in m5_res_dict["civic_matches"] if "resist" in str(m.get("significance", "")).lower())
        if res_alerts:
            disagreements_and_flags.append(f"Module 5 CIViC: {res_alerts} therapy resistance/reduced-sensitivity annotation(s) detected.")

    return {
        "schema_version": "6.0.0-v5",
        "sample_id": sample_id,
        "module_statuses": module_statuses,
        "concordant_biological_axes": concordance_axes,
        "agreements": agreements,
        "disagreements_and_cautions": disagreements_and_flags,
        "research_disclaimer": (
            "MED-03 Pan-Cancer Genomic Intelligence Engine is an integrated multi-module research prototype. "
            "Neither signature recovery, network pathway ranking, subtype classification, clonal tree inference, "
            "nor preclinical GDSC/rotational simulations constitute clinical diagnosis or treatment prescription."
        ),
    }
