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
        ("mismatch repair", "mismatch-repair", "mmr deficiency", "microsatellite"),
    ),
    (
        "Homologous Recombination Repair Deficiency (HRD)",
        {"SBS3", "SBS8", "ID6", "ID8"},
        ("homologous recombination", "double-strand break", "brca1", "brca2", "fanconi", "homology directed repair"),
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
        {"SBS10a", "SBS10b", "SBS10c", "SBS10d", "SBS14"},
        ("pi3k", "pten", "akt", "mtor", "g1/s", "fgfr", "signaling by egfr"),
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
    for key in ("sbs_exposures", "id_exposures"):
        for s in (m1_dict or {}).get(key) or []:
            exp = float(s.get("relative_exposure") or 0.0)
            if exp >= 0.08:
                sig_id = str(s.get("signature_id") or s.get("signature_name") or "")
                if sig_id:
                    active_sigs[sig_id] = {
                        "exposure": round(exp, 4),
                        "stability": s.get("bootstrap_stability"),
                    }

    # Extract top ranked pathways (top 80 so deep non-redundant repair/Fanconi branches are visible)
    ranked_pws = list((m2_dict or {}).get("ranked_pathways") or [])[:80]
    msi_used = str((m5_res_dict or {}).get("msi_status_used") or "UNKNOWN")
    msi_confirmed = msi_used.upper() not in {"", "UNKNOWN", "UNCONFIRMED", "MISSING"}

    # Match cross-module biological axes with strict statistical + provenance gating
    concordance_axes: List[Dict[str, Any]] = []
    for axis_name, axis_sigs, pw_terms in _BIOLOGY_AXES:
        matched_sigs = sorted(sig for sig in active_sigs if sig in axis_sigs)
        matched_pws = []
        for pw in ranked_pws:
            pname = str(pw.get("pathway_name") or "").lower()
            if any(t in pname for t in pw_terms):
                de = pw.get("direct_evidence") or {}
                ne = pw.get("network_evidence") or {}
                net_q = ne.get("fdr_q_value")
                ora_q = de.get("ora_q_value")
                matched_pws.append({
                    "pathway_id": pw.get("pathway_id"),
                    "pathway_name": pw.get("pathway_name"),
                    "rank": pw.get("rank"),
                    "net_fdr_q": net_q,
                    "ora_q_value": ora_q,
                    "q_value": net_q if net_q is not None else ora_q,
                    "direct_genes": de.get("directly_mutated_genes") or [],
                })

        if not matched_sigs and not matched_pws:
            continue

        sig_stable = bool(matched_sigs) and all(
            active_sigs[s].get("stability") is None or float(active_sigs[s]["stability"]) >= 0.60
            for s in matched_sigs
        )
        net_fdr_sig = any(p["net_fdr_q"] is not None and float(p["net_fdr_q"]) <= 0.05 for p in matched_pws)
        direct_ora_sig = any(p["ora_q_value"] is not None and float(p["ora_q_value"]) <= 0.05 and p["direct_genes"] for p in matched_pws)

        if matched_sigs and matched_pws:
            if net_fdr_sig and sig_stable:
                strength = "strong_concordance"
            elif direct_ora_sig:
                strength = "direct_pathway_exploratory_network"
            else:
                strength = "exploratory_pattern_unconfirmed"
        elif matched_sigs:
            if "MMRd" in axis_name and not msi_confirmed:
                strength = "mutational_pattern_only_msi_unconfirmed"
            else:
                strength = "partial_single_modality"
        else:
            strength = "partial_single_modality"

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
            "evidence_checks": {
                "signature_stable": sig_stable,
                "network_fdr_significant": net_fdr_sig,
                "direct_ora_significant": direct_ora_sig,
                "msi_clinically_confirmed": msi_confirmed if "MMRd" in axis_name else None,
            },
            "module1_signatures": [{"signature": s, **active_sigs[s]} for s in matched_sigs],
            "module2_pathways": matched_pws[:5],
            "module4_clonal_timing": clonal_links,
            "module5_civic_evidence": civic_links,
        })

    _rank_order = {
        "strong_concordance": 0,
        "direct_pathway_exploratory_network": 1,
        "exploratory_pattern_unconfirmed": 2,
        "mutational_pattern_only_msi_unconfirmed": 3,
        "partial_single_modality": 4,
    }
    concordance_axes.sort(key=lambda d: (_rank_order.get(d["concordance_status"], 9), d["biological_axis"]))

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

    if (m5_res_dict or {}).get("msi_pattern_hint"):
        disagreements_and_flags.append(f"Module 5 MSI Provenance: {m5_res_dict['msi_pattern_hint']}")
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
        if any(bool(m.get("has_conflicting_evidence")) for m in m5_res_dict["civic_matches"]):
            disagreements_and_flags.append("Module 5 CIViC Conflict: Both sensitivity and resistance evidence items exist for at least one shared gene/therapy.")
    elif m5_res_dict:
        disagreements_and_flags.append("Module 5 CIViC: No grounded evidence available for variants in this tumor sample.")

    oncology_board = build_cited_oncology_board(
        m1_dict=m1_dict,
        m2_dict=m2_dict,
        m4_clone_dict=m4_clone_dict,
        m5_res_dict=m5_res_dict,
    )

    return {
        "schema_version": "6.0.0-v5",
        "sample_id": sample_id,
        "module_statuses": module_statuses,
        "concordant_biological_axes": concordance_axes,
        "oncology_board": oncology_board,
        "agreements": agreements,
        "disagreements_and_cautions": disagreements_and_flags,
        "research_disclaimer": (
            "MED-03 Pan-Cancer Genomic Intelligence Engine is an integrated multi-module research prototype. "
            "Neither signature recovery, network pathway ranking, subtype classification, clonal tree inference, "
            "nor preclinical GDSC/rotational simulations constitute clinical diagnosis or treatment prescription."
        ),
    }


def build_cited_oncology_board(
    m1_dict: Optional[Dict[str, Any]],
    m2_dict: Optional[Dict[str, Any]],
    m4_clone_dict: Optional[Dict[str, Any]],
    m5_res_dict: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Construct zero-hallucination drug statements where every statement explicitly cites CIViC/COSMIC/Reactome."""
    board: List[Dict[str, Any]] = []

    # Collect verified COSMIC v3.6 signature citations (>= 5% relative exposure)
    cosmic_pool: List[Dict[str, Any]] = []
    et_map = {
        str(s): str(it.get("process_name") or it.get("category") or "")
        for it in (m1_dict or {}).get("biological_interpretations") or []
        for s in (it.get("supporting_signatures") or it.get("signatures") or [])
    }
    for key, fam in (("sbs_exposures", "SBS96"), ("id_exposures", "ID83")):
        for s in (m1_dict or {}).get(key) or []:
            exp = float(s.get("relative_exposure") or 0.0)
            if exp >= 0.05:
                sname = str(s.get("signature_id") or s.get("signature_name") or "")
                if sname:
                    cosmic_pool.append({
                        "signature": sname,
                        "family": fam,
                        "exposure": round(exp, 4),
                        "etiology": et_map.get(sname, f"COSMIC v3.6 {sname}"),
                    })
    cosmic_pool.sort(key=lambda d: -d["exposure"])

    # Collect verified Reactome pathway citations (top 30)
    reactome_pool: List[Dict[str, Any]] = []
    for pw in ((m2_dict or {}).get("ranked_pathways") or [])[:30]:
        de = pw.get("direct_evidence") or {}
        ne = pw.get("network_evidence") or {}
        qval = ne.get("fdr_q_value") if ne.get("fdr_q_value") is not None else de.get("ora_q_value")
        reactome_pool.append({
            "pathway_id": str(pw.get("pathway_id")),
            "pathway_name": str(pw.get("pathway_name")),
            "rank": pw.get("rank"),
            "q_value": qval,
            "direct_genes": set(de.get("directly_mutated_genes") or []),
            "network_genes": set(ne.get("network_supported_genes") or []),
        })

    # Clone lookup by gene
    clone_by_gene: Dict[str, Dict[str, Any]] = {}
    for c in (m4_clone_dict or {}).get("clones") or []:
        for g in c.get("genes") or []:
            clone_by_gene[str(g).upper()] = {
                "clone_id": c.get("clone_id"),
                "is_trunk": bool(c.get("is_trunk")),
                "mean_ccf": c.get("mean_ccf"),
            }

    # Build entries ONLY grounded via accepted CIViC clinical assertions matching exact variant + disease context,
    # keeping experimental GDSC screening completely separate (no COSMIC/Reactome clinical substitution!).
    civic_by_drug: Dict[str, List[Dict[str, Any]]] = {}
    for m in (m5_res_dict or {}).get("civic_matches") or []:
        tname = str(m.get("therapy_name") or "").strip()
        is_exact = m.get("match_fidelity") == "exact_variant_match"
        d_ok = bool(m.get("disease_context_match"))
        if tname and is_exact and d_ok:
            civic_by_drug.setdefault(tname.lower(), []).append(m)

    seen_drugs: set[str] = set()
    drug_preds = list((m5_res_dict or {}).get("drug_predictions") or [])

    # Ensure grounded CIViC drugs are prioritized before GDSC experimental compounds
    ordered_drugs: List[Dict[str, Any]] = []
    for m in (m5_res_dict or {}).get("civic_matches") or []:
        if not (m.get("match_fidelity") == "exact_variant_match" and m.get("disease_context_match")):
            continue
        dn = str(m.get("therapy_name") or "").strip()
        if dn and dn.lower() not in {str(d.get("drug_name", "")).lower() for d in ordered_drugs}:
            gdsc_hit = next((g for g in drug_preds if str(g.get("drug_name", "")).lower() == dn.lower()), {})
            ordered_drugs.append({
                "drug_name": dn,
                "target_genes": [m.get("gene_symbol")] if m.get("gene_symbol") else [],
                "target_pathway": gdsc_hit.get("target_pathway") or m.get("disease") or "CIViC Curated Biomarker",
                "predicted_z_score": gdsc_hit.get("predicted_z_score"),
                "predicted_ln_ic50": gdsc_hit.get("predicted_ln_ic50"),
                "predicted_sensitive_prob": gdsc_hit.get("predicted_sensitive_prob"),
                "pathway_alignment_score": gdsc_hit.get("pathway_alignment_score"),
            })
    for d in drug_preds[:8]:
        dn = str(d.get("drug_name") or "").strip()
        if dn and dn.lower() not in {str(x.get("drug_name", "")).lower() for x in ordered_drugs}:
            ordered_drugs.append(d)

    for d in ordered_drugs[:16]:
        dname = str(d.get("drug_name") or "").strip()
        if not dname or dname.lower() in seen_drugs:
            continue
        seen_drugs.add(dname.lower())

        t_genes = {str(g).upper() for g in (d.get("target_genes") or []) if g}
        t_pw_str = str(d.get("target_pathway") or "").lower()

        # 1. Exact CIViC citations for this drug
        c_matches = civic_by_drug.get(dname.lower(), [])
        civic_cites = [
            {
                "evidence_id": m.get("evidence_id"),
                "gene_symbol": m.get("gene_symbol"),
                "molecular_profile": m.get("molecular_profile"),
                "significance": m.get("significance"),
                "evidence_level": m.get("evidence_level"),
                "disease": m.get("disease") or "Unspecified",
                "match_fidelity": m.get("match_fidelity"),
                "citation": m.get("citation"),
                "civic_url": m.get("civic_url"),
            }
            for m in c_matches[:4]
        ]
        for m in c_matches:
            if m.get("gene_symbol"):
                t_genes.add(str(m.get("gene_symbol")).upper())

        # 2. Exact Reactome citations overlapping target genes or target pathway keywords
        pw_cites = []
        for rp in reactome_pool:
            gene_overlap = sorted((rp["direct_genes"] | rp["network_genes"]) & t_genes)
            name_hit = any(tok in rp["pathway_name"].lower() for tok in t_pw_str.replace("/", " ").split() if len(tok) >= 4)
            if gene_overlap or name_hit:
                pw_cites.append({
                    "pathway_id": rp["pathway_id"],
                    "pathway_name": rp["pathway_name"],
                    "rank": rp["rank"],
                    "q_value": rp["q_value"],
                    "matched_genes": gene_overlap,
                })
            if len(pw_cites) >= 3:
                break

        # 3. Exact COSMIC v3.6 signature citations relevant to damage/repair/pathway axis or active sample processes
        cosmic_cites = []
        for cc in cosmic_pool:
            et_low = cc["etiology"].lower()
            if any(k in t_pw_str for k in ("dna", "repair", "parp", "atr", "atm", "chk", "replication")) and any(
                k in et_low for k in ("repair", "hrd", "mmr", "apobec", "smoking")
            ):
                cosmic_cites.append(cc)
        if not cosmic_cites:
            cosmic_cites = cosmic_pool[:2]

        # 4. Clonal context for drug target genes
        clones_hit = [clone_by_gene[g] for g in sorted(t_genes) if g in clone_by_gene]

        has_civic = len(civic_cites) > 0
        has_resist = any("resist" in str(c.get("significance", "")).lower() or "reduced" in str(c.get("significance", "")).lower() for c in civic_cites)

        # Strict Item 10/11 gate: NEVER cite COSMIC/Reactome as substitutes for ungrounded drug claims!
        if not has_civic:
            cosmic_cites = []
            pw_cites = []
            stance = "Experimental Preclinical GDSC Screen Only (No Grounded Clinical Evidence)"
            stmt = (
                f"{dname}: No grounded evidence available (no accepted CIViC clinical assertion matching observed alterations and disease context). "
                f"GDSC cell-line prediction Z={d.get('predicted_z_score')} is preclinical research screening only."
            )
        else:
            civic_desc = ", ".join(
                f"EID:{c.get('evidence_id')} ({c.get('molecular_profile') or c.get('gene_symbol')} "
                f"in {c.get('disease', 'Unspecified')}, {c.get('significance')}, Lvl {c.get('evidence_level')})"
                for c in civic_cites[:2]
            )
            cos_desc = ", ".join(f"{c['signature']} ({round(c['exposure'] * 100, 1)}%)" for c in cosmic_cites[:2]) or "none"
            pw_desc = ", ".join(f"{r['pathway_id']}" for r in pw_cites[:2]) or "none"
            stance = "CIViC Grounded Resistance Alert" if has_resist else "CIViC Grounded Clinical Evidence"
            stmt = (
                f"{dname}: Grounded CIViC {civic_desc}; "
                f"Patient signatures={cos_desc}; "
                f"Overlapping Reactome={pw_desc}."
            )

        board.append({
            "drug_name": dname,
            "target_genes": sorted(t_genes),
            "target_pathway": d.get("target_pathway"),
            "stance": stance,
            "has_resistance_alert": has_resist,
            "civic_evidence_status": "grounded" if has_civic else "No grounded evidence available",
            "gdsc_preclinical": {
                "predicted_z_score": d.get("predicted_z_score"),
                "predicted_ln_ic50": d.get("predicted_ln_ic50"),
                "predicted_sensitive_prob": d.get("predicted_sensitive_prob"),
            },
            "civic_citations": civic_cites,
            "cosmic_citations": cosmic_cites[:2],
            "reactome_citations": pw_cites,
            "clonal_anchors": clones_hit[:3],
            "statement": stmt,
        })

    board.sort(key=lambda b: (0 if b["civic_citations"] else 1, float((b["gdsc_preclinical"].get("predicted_z_score") or 99.0))))
    return board
