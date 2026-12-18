"""End-to-end Module 2 orchestrator consuming Module 1 outputs."""

from __future__ import annotations

import csv
import datetime
import json
import pathlib
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.annotation.hotspots_lookup import load_hotspot_catalogue
from src.annotation.mc3_lookup import ensure_mc3_index
from src.annotation.prioritizer import load_normalized_variants_tsv, prioritize_variants
from src.network.reactome_enrichment import load_reactome_database, run_reactome_enrichment
from src.network.string_graph import build_string_subgraphs, load_string_reference
from src.schemas.module2_results import (
    AnnotatedVariant,
    IntegratedHypothesis,
    Module2Result,
    PathwayPrioritizationRecord,
    StringGraphSummary,
)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_module2_config(
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    repo_root: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Load configs/module2.yaml and merge any runtime overrides."""
    root = repo_root or pathlib.Path(__file__).resolve().parents[2]
    cfg_path = root / "configs" / "module2.yaml"
    base: Dict[str, Any] = {}
    if cfg_path.exists():
        base = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    if isinstance(config, (str, pathlib.Path)):
        override = yaml.safe_load(pathlib.Path(config).read_text(encoding="utf-8")) or {}
        return _deep_merge(base, override)
    if isinstance(config, dict):
        return _deep_merge(base, config)
    return base


def _safe_id(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._") or "sample"


def _resolve_module1_inputs(
    module1_dir: Optional[str | pathlib.Path],
    module1_json: Optional[str | pathlib.Path],
    variants_tsv: Optional[str | pathlib.Path],
) -> Tuple[Optional[pathlib.Path], pathlib.Path, Dict[str, Any]]:
    """Locate Module 1 result JSON and normalized_variants.tsv."""
    m1_json_path: Optional[pathlib.Path] = None
    if module1_json is not None:
        m1_json_path = pathlib.Path(module1_json).resolve()
    elif module1_dir is not None:
        cand = pathlib.Path(module1_dir).resolve() / "module1_result.json"
        if cand.exists():
            m1_json_path = cand

    m1_payload: Dict[str, Any] = {}
    if m1_json_path is not None:
        if not m1_json_path.exists():
            raise FileNotFoundError(f"Module 1 result JSON not found: '{m1_json_path}'")
        m1_payload = json.loads(m1_json_path.read_text(encoding="utf-8"))

    tsv_path: Optional[pathlib.Path] = None
    if variants_tsv is not None:
        tsv_path = pathlib.Path(variants_tsv).resolve()
    elif m1_payload:
        raw_tsv = m1_payload.get("output_files", {}).get("normalized_variants_tsv") or (
            m1_payload.get("preprocessing_results", {}).get("output_variants_path")
        )
        if raw_tsv and pathlib.Path(raw_tsv).exists():
            tsv_path = pathlib.Path(raw_tsv).resolve()
        elif m1_json_path is not None and (m1_json_path.parent / "normalized_variants.tsv").exists():
            tsv_path = (m1_json_path.parent / "normalized_variants.tsv").resolve()
    elif module1_dir is not None:
        cand_tsv = pathlib.Path(module1_dir).resolve() / "normalized_variants.tsv"
        if cand_tsv.exists():
            tsv_path = cand_tsv

    if tsv_path is None or not tsv_path.exists():
        raise FileNotFoundError(
            "Could not locate Module 1 normalized_variants.tsv. Pass --module1-dir, --module1-json, or --variants-tsv."
        )

    return m1_json_path, tsv_path, m1_payload


def _resolve_output_dir(
    sample_id: str,
    cfg: Dict[str, Any],
    output_dir: Optional[str | pathlib.Path],
    repo_root: pathlib.Path,
) -> pathlib.Path:
    if output_dir is not None:
        target = pathlib.Path(output_dir).resolve()
    else:
        base_rel = cfg.get("output", {}).get("base_dir", "outputs/module2")
        base_dir = pathlib.Path(base_rel)
        if not base_dir.is_absolute():
            base_dir = repo_root / base_dir
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = (base_dir / f"{_safe_id(sample_id)}_{stamp}").resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _build_integrated_hypotheses(
    m1_payload: Dict[str, Any],
    prioritized_variants: List[AnnotatedVariant],
    pathways: List[PathwayPrioritizationRecord],
) -> List[IntegratedHypothesis]:
    """Synthesize cross-module hypotheses linking Module 1 processes with Module 2 genes/pathways."""
    hypotheses: List[IntegratedHypothesis] = []
    interps = m1_payload.get("biological_interpretations", [])
    top_genes = [
        v.gene_symbol
        for v in prioritized_variants
        if v.gene_symbol and v.priority_tier in {"tier1_hotspot_or_truncating", "tier2_recurrent_or_damaging"}
    ]
    top_genes = list(dict.fromkeys(top_genes))[:8]

    for b in interps:
        cat = b.get("category", "")
        if cat in {"insufficient_evidence", "sequencing_artifact"}:
            continue
        matched_paths = [
            p.pathway_name
            for p in pathways
            if any(cat.split("_")[0] in note.lower() for note in p.signature_concordance_notes)
            or (
                cat == "mmr_deficiency"
                and ("mismatch" in p.pathway_name.lower() or "dna repair" in p.pathway_name.lower())
            )
            or (
                cat == "hrd_associated"
                and ("homologous" in p.pathway_name.lower() or "double-strand" in p.pathway_name.lower())
            )
        ][:5]
        matched_genes = sorted(
            {
                g
                for p in pathways
                if p.pathway_name in matched_paths
                for g in p.hit_genes
            }
        )
        strength = "concordant_hypothesis" if matched_paths else "exploratory_only"
        hypotheses.append(
            IntegratedHypothesis(
                hypothesis_title=f"{b.get('process_name')} + Pathway Context",
                module1_signatures=list(b.get("supporting_signatures", [])),
                module1_process=str(b.get("process_name", "")),
                module2_genes=matched_genes or top_genes[:4],
                module2_pathways=matched_paths or [p.pathway_name for p in pathways[:3]],
                concordance_strength=strength,
                evidence_summary=(
                    f"Module 1 recovered {', '.join(b.get('supporting_signatures', []))} "
                    f"({b.get('confidence_level')}); Module 2 identified prioritized hits in "
                    f"{', '.join(matched_genes or top_genes[:4]) or 'none'}."
                ),
                limitations=(
                    "Cross-module concordance prioritizes mechanistic hypotheses for research review; "
                    "it does not establish causal driver status or pathway collapse without functional validation."
                ),
            )
        )
    return hypotheses


def _write_module2_tsvs(
    job_dir: pathlib.Path,
    variants: List[AnnotatedVariant],
    pathways: List[PathwayPrioritizationRecord],
    string_summary: StringGraphSummary,
) -> Dict[str, str]:
    var_path = job_dir / "prioritized_variants.tsv"
    with open(var_path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([
            "normalized_variant_id", "gene_symbol", "chromosome", "start_position",
            "reference_allele", "alternate_allele", "variant_classification", "vaf",
            "rarity_category", "priority_tier", "priority_score", "hotspot_match",
            "hotspot_samples_count", "mc3_pancan_count", "mc3_pancan_frequency",
            "mc3_cancer_count", "mc3_cancer_frequency", "mc3_hgvsp_short",
        ])
        for v in variants:
            w.writerow([
                v.normalized_variant_id, v.gene_symbol or "", v.chromosome, v.start_position,
                v.reference_allele, v.alternate_allele, v.variant_classification or "",
                "" if v.vaf is None else v.vaf, v.rarity_category, v.priority_tier,
                v.priority_score, v.hotspot_match,
                "" if v.hotspot_samples_count is None else v.hotspot_samples_count,
                v.mc3_pancan_count, "" if v.mc3_pancan_frequency is None else v.mc3_pancan_frequency,
                "" if v.mc3_cancer_count is None else v.mc3_cancer_count,
                "" if v.mc3_cancer_frequency is None else v.mc3_cancer_frequency,
                v.mc3_hgvsp_short or "",
            ])

    pw_path = job_dir / "prioritized_pathways.tsv"
    with open(pw_path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([
            "weighted_rank", "unweighted_rank", "pathway_id", "pathway_name",
            "top_level_pathway", "n_hit_genes", "pathway_size", "raw_pvalue",
            "fdr_qvalue", "fold_enrichment", "impact_weighted_score",
            "network_propagated_score", "hit_genes",
        ])
        for p in pathways:
            w.writerow([
                p.weighted_rank, p.unweighted_rank, p.pathway_id, p.pathway_name,
                p.top_level_pathway or "", p.n_hit_genes, p.pathway_size, p.raw_pvalue,
                p.fdr_qvalue, p.fold_enrichment, p.impact_weighted_score,
                p.network_propagated_score, ";".join(p.hit_genes),
            ])

    edge_path = job_dir / "string_interactions.tsv"
    with open(edge_path, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow([
            "source_gene", "target_gene", "graph_type", "combined_score",
            "experimental_score", "database_score",
        ])
        for e in string_summary.edges:
            w.writerow([
                e.source_gene, e.target_gene, e.graph_type, e.combined_score,
                "" if e.experimental_score is None else e.experimental_score,
                "" if e.database_score is None else e.database_score,
            ])

    return {
        "prioritized_variants_tsv": str(var_path),
        "prioritized_pathways_tsv": str(pw_path),
        "string_interactions_tsv": str(edge_path),
    }


def run_module2(
    module1_dir: Optional[str | pathlib.Path] = None,
    module1_json: Optional[str | pathlib.Path] = None,
    variants_tsv: Optional[str | pathlib.Path] = None,
    cancer_type: Optional[str] = None,
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    output_dir: Optional[str | pathlib.Path] = None,
) -> Module2Result:
    """Execute Module 2 (Mutation Intelligence, STRING Network & Reactome Pathways)
    as a direct continuation of Module 1's output.
    """
    t0 = time.perf_counter()
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    cfg = load_module2_config(config=config, repo_root=repo_root)
    ds_cfg = cfg.get("datasets", {})

    m1_json_path, tsv_path, m1_payload = _resolve_module1_inputs(
        module1_dir, module1_json, variants_tsv
    )
    variants = load_normalized_variants_tsv(tsv_path)

    sample_id = str(
        m1_payload.get("sample_id")
        or (variants[0].sample_id if variants else "sample")
    )
    genome_build = str(
        m1_payload.get("genome_build")
        or (variants[0].genome_build if variants else "GRCh37")
    )
    job_dir = _resolve_output_dir(sample_id, cfg, output_dir, repo_root)

    warnings: List[str] = []
    missing_info: List[str] = []

    if not cancer_type:
        missing_info.append("cancer_type")
        warnings.append(
            "Cancer type not specified; TCGA MC3 recurrence reported pan-cancer without cancer-type-specific frequency."
        )

    # 1. Load Hotspots & TCGA MC3 recurrence indices
    hotspots = load_hotspot_catalogue(
        repo_root=repo_root,
        hotspots_v2_path=ds_cfg.get("hotspots_v2_csv"),
        per_allele_path=ds_cfg.get("hotspots_per_allele_csv"),
        residues_path=ds_cfg.get("hotspots_residues_csv"),
    )
    if not hotspots.available:
        missing_info.append("cancer_hotspots_catalogue")
        warnings.append("Cancer Hotspots CSV files missing or empty; hotspot matching skipped.")

    mc3 = ensure_mc3_index(
        repo_root=repo_root,
        mc3_maf_gz=ds_cfg.get("mc3_maf_gz"),
        sqlite_path=ds_cfg.get("mc3_index_sqlite"),
        tcga_cdr_xlsx=ds_cfg.get("tcga_cdr_xlsx"),
        tcga_quality_tsv=ds_cfg.get("tcga_quality_tsv"),
    )
    if not mc3.available:
        missing_info.append("mc3_public_maf")
        warnings.append(
            "TCGA MC3 MAF (mc3.v0.2.8.PUBLIC.maf.gz) is not yet pulled from Git LFS; cohort recurrence counts unavailable."
        )

    prioritized_vars = prioritize_variants(
        variants=variants,
        hotspots=hotspots,
        mc3=mc3,
        cancer_type=cancer_type,
        config=cfg,
    )
    mc3.close()

    # 2. STRING v12.5 protein network mapping + functional/physical subgraphs + propagation
    gene_set = {v.gene_symbol.strip().upper() for v in prioritized_vars if v.gene_symbol}
    string_ref = load_string_reference(
        repo_root=repo_root,
        info_gz=ds_cfg.get("string_info_gz"),
        aliases_gz=ds_cfg.get("string_aliases_gz"),
        links_gz=ds_cfg.get("string_links_gz"),
        physical_links_gz=ds_cfg.get("string_physical_links_gz"),
        needed_aliases=gene_set,
    )
    if not string_ref.available:
        missing_info.append("string_v12_5_database")
        warnings.append("STRING v12.5 files missing or still LFS pointers; protein network analysis skipped.")
    elif string_ref.links_path is None:
        missing_info.append("string_functional_links")
        warnings.append("STRING functional links file not available; propagation limited.")

    string_summary = build_string_subgraphs(prioritized_vars, string_ref, config=cfg)

    # 3. Reactome pathway enrichment & network propagation ranking
    reactome_db = load_reactome_database(
        repo_root=repo_root,
        pathways_txt=ds_cfg.get("reactome_pathways_txt"),
        relations_txt=ds_cfg.get("reactome_relations_txt"),
        gmt_zip=ds_cfg.get("reactome_gmt_zip"),
        complex_txt=ds_cfg.get("reactome_complex_to_pathway_txt"),
        ewas_txt=ds_cfg.get("reactome_ewas_to_pathway_txt"),
        species_prefix=cfg.get("reactome", {}).get("species_prefix", "R-HSA-"),
    )
    if not reactome_db.available:
        missing_info.append("reactome_pathways")
        warnings.append("Reactome GMT/pathway files unavailable; pathway prioritization skipped.")

    active_sig_cats = {
        str(b.get("category"))
        for b in m1_payload.get("biological_interpretations", [])
        if b.get("category") not in {"insufficient_evidence", "sequencing_artifact"}
    }
    prioritized_pathways = run_reactome_enrichment(
        annotated_variants=prioritized_vars,
        reactome=reactome_db,
        string_summary=string_summary,
        active_signature_categories=active_sig_cats,
        config=cfg,
    )

    # 4. Cross-module Module 1 + Module 2 hypotheses
    hypotheses = _build_integrated_hypotheses(m1_payload, prioritized_vars, prioritized_pathways)

    # 5. Summary stats & TSV/JSON outputs
    tier_counts: Dict[str, int] = {}
    for v in prioritized_vars:
        tier_counts[v.priority_tier] = tier_counts.get(v.priority_tier, 0) + 1

    variant_summary = {
        "total_variants": len(prioritized_vars),
        "unique_genes": len(gene_set),
        "hotspot_hits": sum(1 for v in prioritized_vars if v.hotspot_match),
        "mc3_matched_variants": sum(1 for v in prioritized_vars if v.mc3_matched),
        "rare_somatic_candidates": sum(1 for v in prioritized_vars if v.rarity_category == "rare_somatic"),
        "tier_counts": tier_counts,
    }

    m1_context = {
        "sbs96_mutation_count": m1_payload.get("sbs96_mutation_count"),
        "id83_mutation_count": m1_payload.get("id83_mutation_count"),
        "sbs_result_status": m1_payload.get("sbs_result_status"),
        "id_result_status": m1_payload.get("id_result_status"),
        "active_processes": [
            {
                "process_name": b.get("process_name"),
                "supporting_signatures": b.get("supporting_signatures"),
                "confidence_level": b.get("confidence_level"),
            }
            for b in m1_payload.get("biological_interpretations", [])
        ],
    }

    tsv_outputs = _write_module2_tsvs(job_dir, prioritized_vars, prioritized_pathways, string_summary)
    elapsed = round(time.perf_counter() - t0, 4)

    ref_versions = {
        "hotspots_sources": hotspots.sources,
        "mc3_available": mc3.available,
        "mc3_pancan_denominator": mc3.pancan_denominator,
        "string_available": string_ref.available,
        "reactome_sources": reactome_db.sources,
        "reactome_human_pathways": len(reactome_db.pathway_genes),
    }

    output_files: Dict[str, Optional[str]] = {
        "job_dir": str(job_dir),
        **tsv_outputs,
    }

    result = Module2Result(
        schema_version=str(cfg.get("schema_version", "1.0.0")),
        sample_id=sample_id,
        genome_build=genome_build,
        cancer_type=cancer_type.upper() if cancer_type else None,
        module1_result_path=str(m1_json_path) if m1_json_path else None,
        normalized_variants_path=str(tsv_path),
        module1_signature_context=m1_context,
        variant_summary=variant_summary,
        prioritized_variants=prioritized_vars,
        string_network=string_summary,
        prioritized_pathways=prioritized_pathways,
        integrated_hypotheses=hypotheses,
        quality_warnings=warnings,
        missing_input_information=sorted(set(missing_info)),
        reference_versions=ref_versions,
        execution_time_seconds=elapsed,
        output_files=output_files,
    )

    res_json_path = job_dir / "module2_result.json"
    output_files["module2_result_json"] = str(res_json_path)
    res_json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result
