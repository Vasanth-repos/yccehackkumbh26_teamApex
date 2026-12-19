"""Deterministic Markdown (.md) report generator for MED-03 Pan-Cancer Genomic Intelligence Engine."""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Optional


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if num != num:
        return "N/A"
    return f"{num:.{digits}f}"


def _pct(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return "N/A"
    if num != num:
        return "N/A"
    return f"{num * 100.0:.1f}%"


def _sci_or_fmt(val: Any) -> str:
    if val is None:
        return "N/A"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    if num != num:
        return "N/A"
    if num != 0.0 and abs(num) < 1e-3:
        return f"{num:.2e}"
    return f"{num:.4f}"


def generate_markdown_report(
    report: Dict[str, Any],
    benchmark_data: Optional[Dict[str, Any]] = None,
) -> str:
    """Render a complete, zero-hallucination Markdown report from ``full_pipeline_report.json``."""
    sid = str(report.get("sample_id") or "UNKNOWN_SAMPLE")
    m1 = report.get("module1_signatures") or {}
    m2 = report.get("module2_pathways") or {}
    m3 = report.get("module3_subtype") or {}
    m4 = report.get("module4_clones") or {}
    m5 = report.get("module5_resistance") or {}
    m6 = report.get("module6_concordance") or {}
    qc = report.get("qc_summary") or {}

    lines: List[str] = [
        f"# MED-03 Precision Oncology Intelligence Report — `{sid}`",
        "",
        f"> **Research Prototype Notice**: {m6.get('research_disclaimer') or 'MED-03 is a computational research prototype and is not a clinically validated diagnostic or treatment-prescribing system.'}",
        "",
        "## Executive Overview",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| **Sample ID** | `{sid}` |",
        f"| **Input File** | `{report.get('input_file') or 'N/A'}` |",
        f"| **Genome Build / Assay** | `{report.get('genome_build') or 'N/A'}` / `{report.get('assay_type') or 'N/A'}` |",
        f"| **Raw / Retained / Excluded Variants** | `{qc.get('total_records_read', 0)}` / `{qc.get('retained_records', 0)}` / `{qc.get('excluded_records', 0)}` |",
        f"| **Total Runtime** | `{_fmt(report.get('total_runtime_seconds'), 2)} s` |",
        f"| **Module 1 (SBS96 / ID83)** | `{m1.get('sbs_result_status', 'unavailable')}` / `{m1.get('id_result_status', 'unavailable')}` |",
        f"| **Module 2 (Pathways)** | `{m2.get('module_status', 'unavailable')}` |",
        f"| **Module 3 (V5 Subtype)** | `{m3.get('prediction_status', 'unavailable')}` ({m3.get('predicted_subtype') or 'Abstained'}) |",
        f"| **Module 4 (Clonal Evolution)** | `{m4.get('module_status', 'unavailable')}` ({len(m4.get('clones') or [])} clone(s)) |",
        f"| **Module 5 (Resistance / MSI)** | `{m5.get('module_status', 'unavailable')}` (MSI: `{m5.get('msi_status_used', 'UNKNOWN')}`, `{m5.get('msi_status_provenance', 'unconfirmed')}`) |",
        "",
        "---",
        "",
        "## Deliverable 1 — COSMIC v3.6 Mutational Signatures (SBS-96 & ID-83)",
        "",
        f"- **SBS-96 Mutations**: `{m1.get('sbs96_mutation_count', 0)}` | **Reconstruction Cosine**: `{_fmt((m1.get('sbs_reconstruction') or {}).get('cosine_similarity'))}` | **RMSE**: `{_fmt((m1.get('sbs_reconstruction') or {}).get('rmse'))}`",
        f"- **ID-83 Mutations**: `{m1.get('id83_mutation_count', 0)}` | **Reconstruction Cosine**: `{_fmt((m1.get('id_reconstruction') or {}).get('cosine_similarity'))}` | **RMSE**: `{_fmt((m1.get('id_reconstruction') or {}).get('rmse'))}`",
        "",
    ]

    sigs: List[Dict[str, Any]] = []
    for fam, key in (("SBS96", "sbs_exposures"), ("ID83", "id_exposures")):
        for s in m1.get(key) or []:
            w = float(s.get("relative_exposure") or 0.0)
            if w > 0.01:
                sigs.append({
                    "id": s.get("signature_id") or s.get("signature_name"),
                    "fam": fam,
                    "w": w,
                    "muts": s.get("estimated_mutations"),
                    "lo": s.get("ci_lower") if s.get("ci_lower") is not None else s.get("ci_lower_95"),
                    "hi": s.get("ci_upper") if s.get("ci_upper") is not None else s.get("ci_upper_95"),
                    "stab": s.get("bootstrap_stability"),
                })
    sigs.sort(key=lambda x: -x["w"])

    if sigs:
        lines.extend([
            "| Signature | Family | Relative Weight | Est. Mutations | 95% Bootstrap CI | Stability |",
            "|---|---|---:|---:|---|---:|",
        ])
        for s in sigs[:15]:
            lines.append(
                f"| `{s['id']}` | {s['fam']} | {_pct(s['w'])} | {_fmt(s['muts'], 1)} | [{_pct(s['lo'])}, {_pct(s['hi'])}] | {_fmt(s['stab'], 2)} |"
            )
    else:
        lines.append("_No active COSMIC signatures above 1% threshold._")

    interps = m1.get("biological_interpretations") or []
    if interps:
        lines.extend(["", "### Biological Etiologies", ""])
        for it in interps:
            tag = "Artifact Warning" if it.get("is_artifact_warning") else str(it.get("confidence_level") or "conditional")
            lines.append(f"- **{it.get('process_name')}** (`{tag}`): {it.get('evidence_summary')}")

    # Deliverable 2
    cov_rep = m2.get("annotation_coverage_report") or {}
    lines.extend([
        "",
        "---",
        "",
        "## Deliverable 2 — Network-Aware Reactome Pathway Disruption (STRING v12.5 + RWR)",
        "",
        f"- **Module 2 Status**: `{m2.get('module_status', 'unavailable')}` | **Permutations**: `{(m2.get('permutation_diagnostics') or {}).get('n_permutations', 0)}` | **FDR <= 0.05 Pathways**: `{(m2.get('permutation_diagnostics') or {}).get('significant_fdr_05_count', 0)}`",
        f"- **Annotated Gene Mapping Coverage**: `{_pct(cov_rep.get('valid_annotated_gene_coverage'))}` (`{m2.get('string_mapped_gene_count', 0)}/{cov_rep.get('distinct_annotated_genes', m2.get('valid_mutated_gene_count', 0))}` STRING, `{m2.get('reactome_mapped_gene_count', 0)}/{cov_rep.get('distinct_annotated_genes', m2.get('valid_mutated_gene_count', 0))}` Reactome)",
        f"- **Overall Variant-Level Annotation Coverage**: `{_pct(cov_rep.get('overall_variant_annotation_coverage', m2.get('gene_mapping_coverage')))}` (`{cov_rep.get('annotated_variants_with_gene', 0)}/{cov_rep.get('total_retained_variants', 0)}` retained variants; unresolved/intergenic: `{_pct(cov_rep.get('unresolved_or_intergenic_mutation_fraction'))}`)",
        "",
    ])

    pws = m2.get("ranked_pathways") or []
    if pws:
        lines.extend([
            "| Rank | Reactome ID | Pathway Name | Hierarchy | Status | Direct Mutated Genes | RWR Network Partners | Z-Score | Net FDR q | Direct ORA q |",
            "|---:|---|---|---|---|---|---|---:|---:|---:|",
        ])
        for pw in pws[:25]:
            de = pw.get("direct_evidence") or {}
            ne = pw.get("network_evidence") or {}
            hier = "Nested" if pw.get("is_hierarchy_redundant") else "Leader"
            d_genes = ", ".join((de.get("directly_mutated_genes") or [])[:6]) or "None"
            n_genes = ", ".join((ne.get("network_supported_genes") or [])[:5]) or "None"
            lines.append(
                f"| {pw.get('rank')} | `{pw.get('pathway_id')}` | {pw.get('pathway_name')} | {hier} | `{pw.get('confidence_status')}` | `{d_genes}` | `{n_genes}` | {_fmt(ne.get('normalized_enrichment_z'), 2)} | {_sci_or_fmt(ne.get('fdr_q_value'))} | {_sci_or_fmt(de.get('ora_q_value'))} |"
            )
    else:
        lines.append("_No prioritized pathways available (`insufficient` usable seed genes)._")

    # Deliverable 3
    clones = m4.get("clones") or []
    ptree = m4.get("primary_tree") or {}
    excl_map = ptree.get("exclusive_clone_fractions") or {}
    lines.extend([
        "",
        "---",
        "",
        "## Deliverable 3 — Clonal Evolution Tree, Fishplot & Therapy-Rotation Simulation",
        "",
        f"- **Module 4 Status**: `{m4.get('module_status', 'unavailable')}` | **Tumor Purity**: `{_fmt(m4.get('tumor_purity'), 2)}` (`{m4.get('purity_source', 'missing')}`) | **Ploidy**: `{_fmt(m4.get('sample_ploidy'), 2)}` | **WGD**: `{m4.get('wgd_detected')}`",
        f"- **Tree Uniqueness**: `{m4.get('tree_uniqueness_status', 'unavailable')}` (`{m4.get('n_valid_candidate_trees', 0)}` candidate tree(s))",
        "",
    ])
    if clones:
        lines.extend([
            "| Clone ID | Role | Inclusive Mean CCF | 95% Credible Interval | Exclusive Fraction | Mutations | Representative Genes |",
            "|---|---|---:|---|---:|---:|---|",
        ])
        for c in clones:
            cid = c.get("clone_id")
            excl = excl_map.get(cid)
            lines.append(
                f"| `{cid}` | {'TRUNK' if c.get('is_trunk') else 'BRANCH'} | {_pct(c.get('mean_ccf'))} | [{_pct(c.get('ccf_ci_lower'))}, {_pct(c.get('ccf_ci_upper'))}] | {_pct(excl) if excl is not None else 'N/A'} | {c.get('mutation_count', 0)} | `{', '.join((c.get('genes') or [])[:6]) or 'Passenger'}` |"
            )
        if ptree.get("ascii_tree"):
            lines.extend(["", "### Primary Hierarchical Phylogeny (Trunk & Branches)", "", "```text", str(ptree["ascii_tree"]), "```"])
    else:
        lines.append("_No clonal populations resolved (requires tumor purity and evaluable read depths)._")

    rots = m5.get("rotational_plans") or []
    mono = m5.get("monotherapy_baseline")
    if rots:
        lines.extend(["", "### Research-Only Rotational Therapy Simulation", ""])
        if mono:
            lines.append(f"- **Monotherapy Baseline**: `{', '.join(mono.get('drugs') or [])}` -> Final Relative Burden: `{_fmt(mono.get('final_relative_burden'), 3)}`")
        lines.extend([
            "",
            "| Rank | Alternating Schedule | Final Relative Burden | Burden Reduction vs. Mono | Notes |",
            "|---:|---|---:|---:|---|",
        ])
        for r in rots[:5]:
            lines.append(
                f"| {r.get('rank')} | `{' <-> '.join(r.get('drugs') or [])}` | {_fmt(r.get('final_relative_burden'), 3)} | {_pct(r.get('relative_burden_reduction_vs_mono'))} | {r.get('evidence_backing_summary', '')} |"
            )
    else:
        lines.extend(["", "_Therapy-rotation simulation is gated (requires resolved clonal populations and exact variant + disease-context CIViC evidence)._"])

    # Deliverable 4
    fcov = m3.get("feature_coverage") or {}
    lines.extend([
        "",
        "---",
        "",
        "## Deliverable 4 — Subtype Prediction, Cross-Module Concordance & Citation-Audited Oncology Board",
        "",
        f"- **V5 Subtype Classifier**: `{m3.get('prediction_status', 'unavailable')}` | **Predicted Subtype**: `{m3.get('predicted_subtype') or 'ABSTAINED'}` | **Selected Features**: `{fcov.get('selected_features_present', 0)}/{fcov.get('selected_features_total', 0)}` (Missing: `{len(m3.get('missing_features') or [])}`)",
        f"- **OOD / Gate Explanation**: {m3.get('explanation_summary') or 'N/A'}",
        f"- **MSI Provenance (`Module 5`)**: `{m5.get('msi_status_used', 'UNKNOWN')}` (`{m5.get('msi_status_provenance', 'unconfirmed')}`)"
        + (f" — {m5.get('msi_pattern_hint')}" if m5.get("msi_pattern_hint") else ""),
        "",
    ])

    axes = m6.get("concordant_biological_axes") or []
    if axes:
        lines.extend(["### Cross-Module Biological Concordance", ""])
        for ax in axes:
            sig_str = ", ".join(f"{s.get('signature')} ({_pct(s.get('exposure'))})" for s in (ax.get("module1_signatures") or [])) or "None"
            pw_str = ", ".join(f"{p.get('pathway_id')} (rank #{p.get('rank')})" for p in (ax.get("module2_pathways") or [])[:3]) or "None"
            lines.append(f"- **{ax.get('biological_axis')}** — `{ax.get('concordance_status')}` | Signatures: `{sig_str}` | Pathways: `{pw_str}`")

    board = m6.get("oncology_board") or []
    if board:
        lines.extend([
            "",
            "### Citation-Audited Oncology Board",
            "",
            "| Drug | Target | Evidence Status | GDSC Z-Score | Grounded Provenance |",
            "|---|---|---|---:|---|",
        ])
        for b in board[:16]:
            civic_ids = ", ".join(f"EID:{c.get('evidence_id')}" for c in (b.get("civic_citations") or [])) or "No grounded CIViC clinical match"
            lines.append(
                f"| **{b.get('drug_name')}** | `{', '.join(b.get('target_genes') or []) or b.get('target_pathway') or 'Pathway'}` | `{b.get('stance')}` | {_fmt((b.get('gdsc_preclinical') or {}).get('predicted_z_score'), 2)} | {civic_ids} |"
            )

    # Deliverable 5 & Quality Warnings
    if benchmark_data:
        m1a = ((benchmark_data.get("module1") or {}).get("benchmark_a")) or {}
        m1b = ((benchmark_data.get("module1") or {}).get("benchmark_b")) or {}
        m3_b = benchmark_data.get("module3") or {}
        abl = m3_b.get("heldout_test_ablation") or {}
        lift_a = ((m3_b.get("predictive_lift") or {}).get("vs_baseline_a_logreg")) or {}
        lines.extend([
            "",
            "---",
            "",
            "## Deliverable 5 — Measured Benchmark Summary (`EVAL_REPORT.md`)",
            "",
            f"- **Module 1 Benchmark A**: Mean Cosine `{_fmt(m1a.get('mean_exposure_cosine'))}` (Median `{_fmt(m1a.get('median_exposure_cosine'))}`, vs. SPA `{_fmt(m1a.get('spa_mean_exposure_cosine'))}`)",
            f"- **Module 1 Benchmark B (VCF)**: Mean Cosine `{_fmt(m1b.get('mean_exposure_cosine'))}` (`{_pct(m1b.get('fraction_ge_0_90'))}` >= 0.90)",
            f"- **Module 3 V5 Subtype AUROC (`N=461`)**: `MODEL_E_Combined_Calibrated = {_fmt((abl.get('MODEL_E_Combined_Calibrated') or {}).get('macro_ovr_auroc'))}` vs. `MODEL_A_Top10_LogReg = {_fmt((abl.get('MODEL_A_Top10_LogReg') or {}).get('macro_ovr_auroc'))}` (**Lift `+{_fmt(lift_a.get('auroc_lift'))}`**)",
        ])

    cautions = m6.get("disagreements_and_cautions") or []
    if cautions:
        lines.extend(["", "---", "", "## Cautions, Abstentions & Provenance Notes", ""])
        for c in cautions:
            lines.append(f"- {c}")

    lines.extend(["", "---", f"_Schema SHA-256: `{m3.get('feature_schema_sha256', 'N/A')}`_"])
    return "\n".join(lines) + "\n"


def write_markdown_report(
    report: Dict[str, Any],
    output_md: pathlib.Path,
    benchmark_data: Optional[Dict[str, Any]] = None,
) -> pathlib.Path:
    """Write standalone Markdown (.md) report file to disk."""
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(generate_markdown_report(report, benchmark_data=benchmark_data), encoding="utf-8")
    return output_md
