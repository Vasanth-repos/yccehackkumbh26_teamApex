"""MED-03 Module 2 — Network-Aware Pathway Aggregation end-to-end pipeline."""

from __future__ import annotations

import csv
import gzip
import json
import pathlib
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from src.preprocessing.normalization import normalize_chromosome
from src.preprocessing.quality_control import preprocess_variants
from src.pathways.bias_correction import build_background_strata
from src.pathways.direct_enrichment import (
    compute_direct_pathway_enrichment,
    run_gseapy_direct_comparison,
)
from src.pathways.explainability import (
    build_pathway_explanation,
    compute_seed_attribution_and_loso,
    evaluate_module1_concordance,
    extract_subnetwork_interactions,
)
from src.pathways.gene_mapper import check_local_vep_availability
from src.pathways.graph_builder import (
    PathwayReferenceAssets,
    build_and_cache_pathway_references,
)
from src.pathways.pathway_scoring import (
    build_fixed_order_feature_vector,
    build_normalized_pathway_weight_matrix,
    compute_raw_network_pathway_scores,
    detect_hierarchy_redundancy,
    determine_pathway_confidence_and_class,
)
from src.pathways.permutation import run_matched_pathway_permutations
from src.pathways.rwr import run_rwr
from src.pathways.variant_weighting import score_variants_and_aggregate_genes
from src.pathways.visualization import generate_module2_visualizations
from src.schemas.pathway_results import (
    Module2Result,
    NetworkPathwayEvidence,
    PropagatedGeneRecord,
    RankedPathway,
)
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "module2.yaml"


def load_module2_config(config_path: Optional[str | pathlib.Path] = None) -> Dict[str, Any]:
    """Load frozen Module 2 configuration YAML."""
    path = pathlib.Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Module 2 config file not found: '{path}'.")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _clean_opt_str(val: Any) -> Optional[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip()
    if not s or s in {".", "NA", "na", "nan", "NaN", "None"}:
        return None
    return s


def _clean_opt_float(val: Any) -> Optional[float]:
    s = _clean_opt_str(val)
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clean_opt_int(val: Any) -> Optional[int]:
    f = _clean_opt_float(val)
    if f is None:
        return None
    return int(round(f))


def _load_variants_from_tsv(tsv_path: pathlib.Path) -> Tuple[List[NormalizedVariant], Dict[str, Dict[str, Any]]]:
    """Load Module 1 ``normalized_variants.tsv`` (plus optional extra annotation columns)."""
    df = pd.read_csv(tsv_path, sep="\t", dtype=str, keep_default_na=False)
    variants: List[NormalizedVariant] = []
    supp: Dict[str, Dict[str, Any]] = {}

    for _, row in df.iterrows():
        nvid = str(row.get("normalized_variant_id", ""))
        qc_raw = str(row.get("qc_flags", ""))
        qc_flags = [f.strip() for f in qc_raw.split(";") if f.strip()]
        ref_val_raw = _clean_opt_str(row.get("reference_validated"))
        ref_val: Optional[bool] = None
        if ref_val_raw is not None:
            ref_val = ref_val_raw.lower() == "true"

        is_ret_raw = _clean_opt_str(row.get("is_retained"))
        is_ret = True if is_ret_raw is None else (is_ret_raw.lower() == "true")

        nv = NormalizedVariant(
            sample_id=str(row.get("sample_id", "SAMPLE")),
            chromosome=str(row.get("chromosome", "")),
            start_position=int(float(row.get("start_position", 0))),
            end_position=int(float(row.get("end_position", row.get("start_position", 0)))),
            reference_allele=str(row.get("reference_allele", "")),
            alternate_allele=str(row.get("alternate_allele", "")),
            genome_build=str(row.get("genome_build", "GRCh37")),
            original_variant_id=str(row.get("original_variant_id", nvid)),
            normalized_variant_id=nvid,
            gene_symbol=_clean_opt_str(row.get("gene_symbol")),
            variant_classification=_clean_opt_str(row.get("variant_classification")),
            variant_type=_clean_opt_str(row.get("variant_type")),
            ref_read_count=_clean_opt_int(row.get("ref_read_count")),
            alt_read_count=_clean_opt_int(row.get("alt_read_count")),
            total_depth=_clean_opt_int(row.get("total_depth")),
            vaf=_clean_opt_float(row.get("vaf")),
            mutation_status=_clean_opt_str(row.get("mutation_status")),
            filter_status=_clean_opt_str(row.get("filter_status")),
            tumor_purity=_clean_opt_float(row.get("tumor_purity")),
            major_copy_number=_clean_opt_float(row.get("major_copy_number")),
            minor_copy_number=_clean_opt_float(row.get("minor_copy_number")),
            total_copy_number=_clean_opt_float(row.get("total_copy_number")),
            ensembl_gene_id=_clean_opt_str(row.get("ensembl_gene_id") or row.get("Gene")),
            transcript_id=_clean_opt_str(row.get("transcript_id")),
            protein_id=_clean_opt_str(row.get("protein_id")),
            hgvsp_short=_clean_opt_str(row.get("hgvsp_short")),
            reference_validated=ref_val,
            qc_flags=qc_flags,
            is_retained=is_ret,
            exclusion_reason=_clean_opt_str(row.get("exclusion_reason")),
        )
        variants.append(nv)

        ensg = _clean_opt_str(row.get("ensembl_gene_id") or row.get("Gene"))
        sift = _clean_opt_str(row.get("sift") or row.get("SIFT"))
        poly = _clean_opt_str(row.get("polyphen") or row.get("PolyPhen"))
        pred = _clean_opt_str(row.get("functional_prediction"))
        imp = _clean_opt_str(row.get("impact") or row.get("IMPACT"))
        cons = _clean_opt_str(row.get("consequence") or row.get("Consequence"))
        paf = _clean_opt_float(row.get("population_af") or row.get("ExAC_AF") or row.get("GMAF"))
        if any(x is not None for x in (ensg, sift, poly, pred, imp, cons, paf)):
            supp[nvid] = {
                "ensembl_gene_id": ensg,
                "sift": sift,
                "polyphen": poly,
                "functional_prediction": pred,
                "impact": imp,
                "consequence": cons,
                "population_af": paf,
                "annotation_source": "normalized_variants_tsv",
            }
    return variants, supp


def _extract_supplemental_maf_vcf_annotations(
    input_path: pathlib.Path,
    retained_variants: List[NormalizedVariant],
) -> Dict[str, Dict[str, Any]]:
    """Extract optional Ensembl ENSG, SIFT, PolyPhen, IMPACT, AF from MAF/VCF without altering Module 1."""
    supp: Dict[str, Dict[str, Any]] = {}
    if not input_path.exists() or not retained_variants:
        return supp

    # Index retained variants by (chrom, start_position, alt) AND original start
    lookup_key: Dict[Tuple[str, int, str], str] = {}
    for v in retained_variants:
        c = normalize_chromosome(v.chromosome) or v.chromosome
        lookup_key[(c, int(v.start_position), v.alternate_allele)] = v.normalized_variant_id
        if v.original_start is not None:
            lookup_key[(c, int(v.original_start), v.alternate_allele)] = v.normalized_variant_id

    name_l = input_path.name.lower()
    is_vcf = name_l.endswith(".vcf") or name_l.endswith(".vcf.gz")
    opener = gzip.open if name_l.endswith(".gz") else open

    try:
        with opener(input_path, "rt", encoding="utf-8", errors="replace") as fh:
            if not is_vcf:
                header: Optional[List[str]] = None
                for line in fh:
                    s = line.rstrip("\r\n")
                    if not s.strip() or s.startswith("#"):
                        continue
                    header = [h.strip() for h in s.split("\t")]
                    break
                if not header:
                    return supp
                col_idx = {h.lower(): i for i, h in enumerate(header)}
                idx_chr = col_idx.get("chromosome")
                idx_pos = col_idx.get("start_position")
                idx_alt = col_idx.get("tumor_seq_allele2") or col_idx.get("alternate_allele")
                if idx_chr is None or idx_pos is None or idx_alt is None:
                    return supp
                for line in fh:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= max(idx_chr, idx_pos, idx_alt):
                        continue
                    c = normalize_chromosome(parts[idx_chr]) or parts[idx_chr]
                    try:
                        pos = int(float(parts[idx_pos]))
                    except ValueError:
                        continue
                    alt = parts[idx_alt].strip()
                    nvid = lookup_key.get((c, pos, alt))
                    if not nvid:
                        continue
                    def _get(k: str) -> Optional[str]:
                        i = col_idx.get(k)
                        return _clean_opt_str(parts[i]) if i is not None and i < len(parts) else None
                    supp[nvid] = {
                        "ensembl_gene_id": _get("gene") or _get("ensembl_gene_id"),
                        "entrez_gene_id": _get("entrez_gene_id"),
                        "hugo_symbol": _get("symbol") or _get("hugo_symbol"),
                        "consequence": _get("consequence") or _get("variant_classification"),
                        "sift": _get("sift"),
                        "polyphen": _get("polyphen"),
                        "functional_prediction": _get("functional_prediction"),
                        "impact": _get("impact"),
                        "population_af": _clean_opt_float(_get("exac_af") or _get("gmaf") or _get("af")),
                        "annotation_source": "maf_columns",
                    }
            else:
                csq_fields: List[str] = []
                for line in fh:
                    s = line.rstrip("\r\n")
                    if s.startswith("##INFO=<ID=CSQ"):
                        marker = "Format:"
                        if marker in s:
                            fmt = s.split(marker, 1)[1].split('"', 1)[0].strip()
                            csq_fields = [x.strip() for x in fmt.split("|")]
                        continue
                    if s.startswith("#"):
                        continue
                    parts = s.split("\t")
                    if len(parts) < 8:
                        continue
                    c = normalize_chromosome(parts[0]) or parts[0]
                    try:
                        pos = int(parts[1])
                    except ValueError:
                        continue
                    alts = [a.strip() for a in parts[4].split(",") if a.strip()]
                    info_items = dict(item.split("=", 1) for item in parts[7].split(";") if "=" in item)
                    paf = _clean_opt_float(info_items.get("AF") or info_items.get("ExAC_AF") or info_items.get("GNOMAD_AF"))
                    csq_raw = info_items.get("CSQ")
                    ann_raw = info_items.get("ANN")
                    for alt in alts:
                        nvid = lookup_key.get((c, pos, alt))
                        if not nvid:
                            continue
                        entry: Dict[str, Any] = {"population_af": paf, "annotation_source": "vcf_info"}
                        if csq_raw and csq_fields:
                            first_tx = csq_raw.split(",", 1)[0].split("|")
                            csq_map = dict(zip(csq_fields, first_tx))
                            entry.update({
                                "hugo_symbol": _clean_opt_str(csq_map.get("SYMBOL")),
                                "ensembl_gene_id": _clean_opt_str(csq_map.get("Gene")),
                                "consequence": _clean_opt_str(csq_map.get("Consequence")),
                                "impact": _clean_opt_str(csq_map.get("IMPACT")),
                                "sift": _clean_opt_str(csq_map.get("SIFT")),
                                "polyphen": _clean_opt_str(csq_map.get("PolyPhen")),
                                "annotation_source": "vcf_csq_vep",
                            })
                        elif ann_raw:
                            ann_parts = ann_raw.split(",", 1)[0].split("|")
                            if len(ann_parts) >= 5:
                                entry.update({
                                    "consequence": _clean_opt_str(ann_parts[1]),
                                    "impact": _clean_opt_str(ann_parts[2]),
                                    "hugo_symbol": _clean_opt_str(ann_parts[3]),
                                    "ensembl_gene_id": _clean_opt_str(ann_parts[4]),
                                    "annotation_source": "vcf_ann",
                                })
                        else:
                            if info_items.get("GENE"):
                                entry["hugo_symbol"] = _clean_opt_str(info_items.get("GENE"))
                            if info_items.get("CONSEQUENCE"):
                                entry["consequence"] = _clean_opt_str(info_items.get("CONSEQUENCE"))
                            if info_items.get("SIFT"):
                                entry["sift"] = _clean_opt_str(info_items.get("SIFT"))
                            if info_items.get("POLYPHEN"):
                                entry["polyphen"] = _clean_opt_str(info_items.get("POLYPHEN"))
                        supp[nvid] = entry
    except OSError:
        return supp
    return supp


def _coerce_variants_input(
    normalized_variants: Any,
) -> Tuple[List[NormalizedVariant], Dict[str, Dict[str, Any]]]:
    """Accept NormalizedVariant sequence, DataFrame, dicts, or normalized_variants.tsv path."""
    if normalized_variants is None:
        return [], {}
    if isinstance(normalized_variants, (str, pathlib.Path)):
        p = pathlib.Path(normalized_variants)
        if p.is_dir():
            p = p / "normalized_variants.tsv"
        return _load_variants_from_tsv(p)
    if isinstance(normalized_variants, pd.DataFrame):
        records: List[NormalizedVariant] = []
        supp: Dict[str, Dict[str, Any]] = {}
        for i, row in normalized_variants.iterrows():
            nvid = str(row.get("normalized_variant_id", f"row_{i}"))
            records.append(
                NormalizedVariant(
                    sample_id=str(row.get("sample_id", "SAMPLE")),
                    chromosome=str(row.get("chromosome", "")),
                    start_position=int(row.get("start_position", 0)),
                    end_position=int(row.get("end_position", row.get("start_position", 0))),
                    reference_allele=str(row.get("reference_allele", "")),
                    alternate_allele=str(row.get("alternate_allele", "")),
                    genome_build=str(row.get("genome_build", "GRCh37")),
                    original_variant_id=str(row.get("original_variant_id", nvid)),
                    normalized_variant_id=nvid,
                    gene_symbol=_clean_opt_str(row.get("gene_symbol")),
                    variant_classification=_clean_opt_str(row.get("variant_classification")),
                    variant_type=_clean_opt_str(row.get("variant_type")),
                    ref_read_count=_clean_opt_int(row.get("ref_read_count")),
                    alt_read_count=_clean_opt_int(row.get("alt_read_count")),
                    total_depth=_clean_opt_int(row.get("total_depth")),
                    vaf=_clean_opt_float(row.get("vaf")),
                    mutation_status=_clean_opt_str(row.get("mutation_status")),
                    filter_status=_clean_opt_str(row.get("filter_status")),
                    is_retained=bool(row.get("is_retained", True)),
                    exclusion_reason=_clean_opt_str(row.get("exclusion_reason")),
                )
            )
            supp[nvid] = {
                "ensembl_gene_id": _clean_opt_str(row.get("ensembl_gene_id")),
                "sift": _clean_opt_str(row.get("sift") or row.get("SIFT")),
                "polyphen": _clean_opt_str(row.get("polyphen") or row.get("PolyPhen")),
                "functional_prediction": _clean_opt_str(row.get("functional_prediction")),
                "impact": _clean_opt_str(row.get("impact")),
                "consequence": _clean_opt_str(row.get("consequence")),
                "population_af": _clean_opt_float(row.get("population_af")),
                "annotation_source": "dataframe_input",
            }
        return records, supp

    out: List[NormalizedVariant] = []
    supp_d: Dict[str, Dict[str, Any]] = {}
    for i, item in enumerate(normalized_variants):
        if isinstance(item, NormalizedVariant):
            out.append(item)
        elif isinstance(item, dict):
            nvid = str(item.get("normalized_variant_id", f"var_{i}"))
            out.append(
                NormalizedVariant(
                    sample_id=str(item.get("sample_id", "SAMPLE")),
                    chromosome=str(item.get("chromosome", "")),
                    start_position=int(item.get("start_position", 0)),
                    end_position=int(item.get("end_position", item.get("start_position", 0))),
                    reference_allele=str(item.get("reference_allele", "")),
                    alternate_allele=str(item.get("alternate_allele", "")),
                    genome_build=str(item.get("genome_build", "GRCh37")),
                    original_variant_id=str(item.get("original_variant_id", nvid)),
                    normalized_variant_id=nvid,
                    gene_symbol=_clean_opt_str(item.get("gene_symbol")),
                    variant_classification=_clean_opt_str(item.get("variant_classification")),
                    variant_type=_clean_opt_str(item.get("variant_type")),
                    ref_read_count=_clean_opt_int(item.get("ref_read_count")),
                    alt_read_count=_clean_opt_int(item.get("alt_read_count")),
                    total_depth=_clean_opt_int(item.get("total_depth")),
                    vaf=_clean_opt_float(item.get("vaf")),
                    mutation_status=_clean_opt_str(item.get("mutation_status")),
                    filter_status=_clean_opt_str(item.get("filter_status")),
                    is_retained=bool(item.get("is_retained", True)),
                    exclusion_reason=_clean_opt_str(item.get("exclusion_reason")),
                )
            )
            if any(k in item for k in ("ensembl_gene_id", "sift", "polyphen", "functional_prediction", "impact", "population_af")):
                supp_d[nvid] = {
                    "ensembl_gene_id": _clean_opt_str(item.get("ensembl_gene_id")),
                    "sift": _clean_opt_str(item.get("sift")),
                    "polyphen": _clean_opt_str(item.get("polyphen")),
                    "functional_prediction": _clean_opt_str(item.get("functional_prediction")),
                    "impact": _clean_opt_str(item.get("impact")),
                    "population_af": _clean_opt_float(item.get("population_af")),
                    "annotation_source": "dict_input",
                }
        else:
            raise TypeError(f"Unsupported variant item type: {type(item)!r}")
    return out, supp_d


def _write_tsv(path: pathlib.Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> str:
    with open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return str(path)


def run_module2(
    normalized_variants: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    input_path: Optional[str | pathlib.Path] = None,
    module1_dir: Optional[str | pathlib.Path] = None,
    module1_json: Optional[str | pathlib.Path | Dict[str, Any]] = None,
    output_dir: Optional[str | pathlib.Path] = None,
    n_permutations: Optional[int] = None,
    prebuilt_assets: Optional[PathwayReferenceAssets] = None,
    include_gseapy_comparison: bool = False,
    repo_root: Optional[str | pathlib.Path] = None,
) -> Module2Result:
    """Execute MED-03 Module 2 — Network-Aware Pathway Aggregation.

    Completely independent of Module 1 SBS96/ID83 success: runs from either
    ``normalized_variants`` or raw ``input_path`` (MAF/VCF via shared preprocessing),
    and treats optional ``module1_json`` / ``module1_dir`` strictly read-only for
    post-hoc biological concordance.
    """
    t0 = time.perf_counter()
    root = pathlib.Path(repo_root).resolve() if repo_root else _REPO_ROOT
    meta = dict(metadata or {})

    if isinstance(config, (str, pathlib.Path)):
        cfg = load_module2_config(config)
    elif config is None:
        cfg = load_module2_config()
    else:
        cfg = dict(config)

    # 1. Load/cache STRING + Reactome reference assets (one-time per session/cache)
    assets = prebuilt_assets or build_and_cache_pathway_references(root, config=cfg)

    # 2. Obtain normalized variants + exclusion summary + optional Module 1 concordance dict
    m1_dict: Optional[Dict[str, Any]] = None
    if isinstance(module1_json, dict):
        m1_dict = module1_json
    elif module1_json is not None:
        p = pathlib.Path(module1_json)
        if p.exists():
            m1_dict = json.loads(p.read_text(encoding="utf-8"))

    all_variants: List[NormalizedVariant] = []
    supp_annotations: Dict[str, Dict[str, Any]] = {}
    excluded_by_reason: Dict[str, int] = {}
    missing_info: List[str] = []
    quality_warnings: List[str] = []
    sample_id = str(meta.get("sample_id") or "")
    genome_build: Optional[str] = meta.get("genome_build")
    callable_bed_provided = bool(meta.get("bed_file"))

    if module1_dir is not None and normalized_variants is None and input_path is None:
        m1d = pathlib.Path(module1_dir)
        m1_res_path = m1d / "module1_result.json"
        if m1_res_path.exists() and m1_dict is None:
            m1_dict = json.loads(m1_res_path.read_text(encoding="utf-8"))
        tsv = m1d / "normalized_variants.tsv"
        if tsv.exists():
            normalized_variants = tsv
        prep_json = m1d / "preprocessing_report.json"
        if prep_json.exists():
            pr = json.loads(prep_json.read_text(encoding="utf-8"))
            excluded_by_reason = dict(pr.get("excluded_by_reason") or {})
            sample_id = sample_id or str(pr.get("selected_sample_id") or "")
            genome_build = genome_build or pr.get("genome_build")

    if input_path is not None:
        m1_cfg_path = root / "configs" / "module1.yaml"
        m1_cfg = yaml.safe_load(m1_cfg_path.read_text(encoding="utf-8")) if m1_cfg_path.exists() else {}
        prep_dir = pathlib.Path(output_dir) if output_dir else None
        all_variants, prep_summary = preprocess_variants(
            input_path=input_path,
            metadata=meta,
            config=m1_cfg,
            output_dir=prep_dir,
        )
        excluded_by_reason = dict(prep_summary.excluded_by_reason)
        missing_info.extend(prep_summary.missing_optional_fields)
        quality_warnings.extend(prep_summary.qc_warnings)
        genome_build = prep_summary.genome_build
        if not sample_id:
            if prep_summary.selected_sample_id:
                sample_id = prep_summary.selected_sample_id
            elif len(prep_summary.samples_detected) == 1:
                sample_id = prep_summary.samples_detected[0]
            elif len(prep_summary.samples_detected) > 1:
                raise ValueError(
                    f"Input contains multiple samples {prep_summary.samples_detected}; provide metadata['sample_id']."
                )
        retained = [v for v in all_variants if v.is_retained]
        supp_annotations = _extract_supplemental_maf_vcf_annotations(pathlib.Path(input_path), retained)
    else:
        all_variants, supp_annotations = _coerce_variants_input(normalized_variants)
        retained = [v for v in all_variants if v.is_retained]
        for v in all_variants:
            if not v.is_retained:
                r = v.exclusion_reason or "excluded_upstream"
                excluded_by_reason[r] = excluded_by_reason.get(r, 0) + 1
        if not sample_id and all_variants:
            uniq_samples = sorted({v.sample_id for v in all_variants if v.sample_id})
            sample_id = uniq_samples[0] if len(uniq_samples) == 1 else (meta.get("sample_id") or uniq_samples[0])
        if not genome_build and all_variants:
            genome_build = all_variants[0].genome_build

    if not sample_id:
        sample_id = "UNKNOWN_SAMPLE"
    if not callable_bed_provided and "callable_bed_file" not in missing_info:
        missing_info.append("callable_bed_file")

    # Local offline VEP availability status (never uploads externally)
    vep_status = check_local_vep_availability()
    if not vep_status["available"]:
        missing_info.append("local_ensembl_vep_cli")

    # 3. Variant Impact Weighting & Bounded Gene Aggregation
    gene_deg_map = {assets.genes[i]: int(assets.degree[i]) for i in range(len(assets.genes))}
    gene_wdeg_map = {assets.genes[i]: float(assets.weighted_degree[i]) for i in range(len(assets.genes))}
    gene_len_map = {assets.genes[i]: int(assets.gene_length_bp[i]) for i in range(len(assets.genes))}

    weight_summary = score_variants_and_aggregate_genes(
        retained_variants=retained,
        gene_mapper=assets.gene_mapper,
        gene_degree_map=gene_deg_map,
        gene_weighted_degree_map=gene_wdeg_map,
        gene_length_bp_map=gene_len_map,
        supplemental_annotations=supp_annotations,
        weighting_cfg=cfg.get("variant_weighting", {}),
        callable_bed_provided=callable_bed_provided,
    )
    if weight_summary.missing_consequence_count > 0:
        quality_warnings.append(
            f"{weight_summary.missing_consequence_count} variant(s) lack consequence annotations (assigned uncertain/0 weight without fabricating predictions)."
        )
    if weight_summary.ambiguous_gene_count > 0:
        quality_warnings.append(
            f"{weight_summary.ambiguous_gene_count} variant(s) had ambiguous gene aliases and were not arbitrarily duplicated."
        )
    if weight_summary.unresolved_gene_count > 0:
        quality_warnings.append(
            f"{weight_summary.unresolved_gene_count} variant(s) did not map to STRING v12.5 or Reactome genes."
        )

    # 4. Direct Reactome Pathway Analysis (includes Reactome genes absent from STRING!)
    pw_cfg = cfg.get("pathways", {})
    min_pw_size = int(pw_cfg.get("min_pathway_size", 5))
    max_pw_size = int(pw_cfg.get("max_pathway_size", 500))
    direct_ev_map, direct_meta = compute_direct_pathway_enrichment(
        gene_seeds=weight_summary.gene_seeds,
        reactome=assets.reactome,
        min_pathway_size=min_pw_size,
        max_pathway_size=max_pw_size,
    )

    # 5. Sparse CSR Random Walk with Restart on STRING v12.5
    rwr_cfg = cfg.get("rwr", {})
    restart_prob = float(rwr_cfg.get("restart_probability", 0.50))
    tol = float(rwr_cfg.get("tolerance", 1e-6))
    max_iter = int(rwr_cfg.get("max_iterations", 1000))

    seed_vector = np.zeros(len(assets.genes), dtype=np.float64)
    seed_by_gene = {gs.gene_symbol: gs for gs in weight_summary.gene_seeds}
    for gs in weight_summary.gene_seeds:
        if gs.in_string and gs.bounded_seed_score > 0.0:
            gi = assets.gene_to_idx.get(gs.gene_symbol)
            if gi is not None:
                seed_vector[gi] = float(gs.bounded_seed_score)

    rwr_res = run_rwr(
        transition_matrix=assets.transition_matrix,
        seed_vector=seed_vector,
        restart_prob=restart_prob,
        tol=tol,
        max_iter=max_iter,
    )

    # 6. Network-Aware Pathway Scoring + Matched Permutation Bias Correction
    size_exp = float(pw_cfg.get("score_exponent_size_norm", 1.0))
    norm_pw_mat = build_normalized_pathway_weight_matrix(assets, size_norm_exponent=size_exp)
    raw_net_scores = compute_raw_network_pathway_scores(norm_pw_mat, rwr_res.propagated)

    tested_mask = (assets.pathway_mapped_sizes >= min_pw_size) & (assets.pathway_mapped_sizes <= max_pw_size)
    stat_cfg = cfg.get("statistics", {})
    n_perms = int(n_permutations if n_permutations is not None else stat_cfg.get("n_permutations", 10000))
    perm_seed = int(stat_cfg.get("seed", 42))
    q_thresh = float(stat_cfg.get("q_value_threshold", 0.05))
    expl_p_thresh = float(stat_cfg.get("exploratory_p_threshold", 0.05))

    strata = build_background_strata(
        gene_length_bp=assets.gene_length_bp,
        weighted_degree=assets.weighted_degree,
        degree=assets.degree,
        n_length_bins=int(stat_cfg.get("n_length_bins", 5)),
        n_degree_bins=int(stat_cfg.get("n_degree_bins", 5)),
    )

    perm_summary = run_matched_pathway_permutations(
        transition_matrix=assets.transition_matrix,
        norm_pathway_matrix=norm_pw_mat,
        pathway_ids=assets.pathway_ids,
        tested_mask=tested_mask,
        observed_pathway_scores=raw_net_scores,
        seed_vector=rwr_res.normalized_seed,
        strata=strata,
        n_permutations=n_perms,
        restart_prob=restart_prob,
        tol=tol,
        seed=perm_seed,
        fdr_method=str(stat_cfg.get("fdr_method", "fdr_bh")),
        q_threshold=q_thresh,
    )

    # Order tested pathways: statistical FDR q, empirical p, z-score, and direct Reactome evidence
    # (so Reactome-only variants absent from STRING still surface cleanly by direct ORA/score!)
    tested_idx_list = [int(i) for i in np.where(tested_mask)[0]]
    tested_idx_list.sort(
        key=lambda idx: (
            perm_summary.fdr_q_values.get(assets.pathway_ids[idx], 1.0),
            perm_summary.empirical_p_values.get(assets.pathway_ids[idx], 1.0),
            -perm_summary.z_scores.get(assets.pathway_ids[idx], 0.0),
            direct_ev_map[assets.pathway_ids[idx]].ora_q_value
            if direct_ev_map[assets.pathway_ids[idx]].ora_q_value is not None else 1.0,
            -direct_ev_map[assets.pathway_ids[idx]].direct_score,
            -float(raw_net_scores[idx]),
            assets.pathway_ids[idx],
        )
    )
    top_export_limit = min(len(tested_idx_list), max(80, int(pw_cfg.get("top_display_limit", 20)) * 4))
    top_indices = tested_idx_list[:top_export_limit]

    # 7. Seed attribution, Leave-One-Seed-Out stability, and Subnetwork interactions
    node_supp_seeds, pw_top_seeds, pw_stability = compute_seed_attribution_and_loso(
        assets=assets,
        norm_pathway_matrix=norm_pw_mat,
        gene_seeds=weight_summary.gene_seeds,
        seed_vector=rwr_res.normalized_seed,
        full_propagated=rwr_res.propagated,
        full_pathway_scores=raw_net_scores,
        top_pathway_indices=top_indices,
        restart_prob=restart_prob,
        tol=tol,
    )

    ordered_pids_for_hier = [assets.pathway_ids[i] for i in tested_idx_list[:200]]
    hierarchy_red = detect_hierarchy_redundancy(
        ordered_pids_for_hier,
        assets=assets,
        jaccard_threshold=float(pw_cfg.get("hierarchy_overlap_jaccard_threshold", 0.75)),
    )

    direct_mutated_set = {gs.gene_symbol for gs in weight_summary.gene_seeds if gs.normalized_seed_score > 0.0}
    focus_genes_subnet: set[str] = set()
    ranked_pathways: List[RankedPathway] = []

    top_display = min(len(tested_idx_list), top_export_limit)
    for rank_num, pw_idx in enumerate(tested_idx_list[:top_display], start=1):
        pid = assets.pathway_ids[pw_idx]
        pinfo = assets.reactome.pathways[pid]
        d_ev = direct_ev_map[pid]

        # Extract non-mutated network-supported member genes ranked by RWR score
        row_s, row_e = assets.pathway_membership.indptr[pw_idx], assets.pathway_membership.indptr[pw_idx + 1]
        member_indices = assets.pathway_membership.indices[row_s:row_e]
        net_candidates = [
            (float(rwr_res.propagated[gi]), assets.genes[int(gi)])
            for gi in member_indices
            if assets.genes[int(gi)] not in direct_mutated_set and rwr_res.propagated[gi] > 1e-8
        ]
        net_candidates.sort(key=lambda t: (-t[0], t[1]))
        net_genes = [g for _, g in net_candidates[:10]]
        if rank_num <= 5:
            focus_genes_subnet.update(net_genes[:6])
            focus_genes_subnet.update(d_ev.directly_mutated_genes[:6])

        z_val = perm_summary.z_scores.get(pid)
        p_val = perm_summary.empirical_p_values.get(pid)
        q_val = perm_summary.fdr_q_values.get(pid)

        net_ev = NetworkPathwayEvidence(
            pathway_id=pid,
            pathway_name=pinfo.pathway_name,
            raw_network_score=round(float(raw_net_scores[pw_idx]), 8),
            null_mean=round(float(perm_summary.null_means.get(pid, 0.0)), 8),
            null_std=round(float(perm_summary.null_stds.get(pid, 0.0)), 8),
            normalized_enrichment_z=round(float(z_val), 4) if z_val is not None else None,
            empirical_p_value=round(float(p_val), 8) if p_val is not None else None,
            fdr_q_value=round(float(q_val), 8) if q_val is not None else None,
            ranking_stability=pw_stability.get(pw_idx),
            network_supported_genes=net_genes,
            top_contributing_seeds=pw_top_seeds.get(pw_idx, []),
        )
        conf_status, ev_class = determine_pathway_confidence_and_class(
            direct_ev=d_ev,
            net_ev=net_ev,
            eligible_tested=not rwr_res.empty_seed,
            q_threshold=q_thresh,
            exploratory_p_threshold=expl_p_thresh,
            callable_bed_provided=callable_bed_provided,
        )
        pw_edges = extract_subnetwork_interactions(
            assets=assets,
            seed_genes=direct_mutated_set,
            focus_genes=set(d_ev.directly_mutated_genes) | set(net_genes[:6]),
            max_edges=25,
        )
        expl, assumps, limits = build_pathway_explanation(
            pathway_name=pinfo.pathway_name,
            pathway_id=pid,
            direct_ev=d_ev,
            net_ev=net_ev,
            confidence_status=conf_status,
            evidence_class=ev_class,
            interactions=pw_edges,
            callable_bed_provided=callable_bed_provided,
        )
        red_leader = hierarchy_red.get(pid)
        ranked_pathways.append(
            RankedPathway(
                rank=rank_num,
                pathway_id=pid,
                pathway_name=pinfo.pathway_name,
                hierarchy_depth=pinfo.hierarchy_depth,
                parent_pathway_ids=list(pinfo.parent_ids),
                is_hierarchy_redundant=red_leader is not None,
                redundant_with_pathway_id=red_leader,
                confidence_status=conf_status,
                evidence_class=ev_class,
                direct_evidence=d_ev,
                network_evidence=net_ev,
                explanation_summary=expl,
                supporting_interactions=[e.to_dict() for e in pw_edges[:10]],
                reactome_complex_count=pinfo.complex_count,
                reactome_ewas_count=pinfo.ewas_count,
                assumptions=assumps,
                limitations=limits,
            )
        )

    # Propagated gene list (directly mutated + top network-supported non-mutated genes)
    prop_records: List[PropagatedGeneRecord] = []
    included_prop: set[str] = set()
    for gs in weight_summary.gene_seeds:
        if gs.in_string and gs.gene_symbol in assets.gene_to_idx:
            gi = assets.gene_to_idx[gs.gene_symbol]
            included_prop.add(gs.gene_symbol)
            prop_records.append(
                PropagatedGeneRecord(
                    gene_symbol=gs.gene_symbol,
                    string_id=gs.string_id,
                    initial_seed_score=round(float(rwr_res.normalized_seed[gi]), 8),
                    propagated_score=round(float(rwr_res.propagated[gi]), 8),
                    is_directly_mutated=True,
                    supporting_seed_neighbors=node_supp_seeds.get(gs.gene_symbol, []),
                )
            )
    if not rwr_res.empty_seed:
        for gi in np.argsort(-rwr_res.propagated)[:80]:
            gname = assets.genes[int(gi)]
            if gname in included_prop or rwr_res.propagated[gi] <= 0.0:
                continue
            included_prop.add(gname)
            prop_records.append(
                PropagatedGeneRecord(
                    gene_symbol=gname,
                    string_id=assets.string_ids[int(gi)],
                    initial_seed_score=0.0,
                    propagated_score=round(float(rwr_res.propagated[gi]), 8),
                    is_directly_mutated=False,
                    supporting_seed_neighbors=node_supp_seeds.get(gname, []),
                )
            )

    global_interactions = extract_subnetwork_interactions(
        assets=assets,
        seed_genes=direct_mutated_set,
        focus_genes=focus_genes_subnet,
        max_edges=int(cfg.get("runtime", {}).get("max_subnetwork_edges", 150)),
    )

    # 8. Fixed-order Module 3 feature vector across ALL Reactome pathways
    is_completely_empty = (len(retained) == 0) or (len(weight_summary.gene_seeds) == 0)
    feature_names, feature_vector = build_fixed_order_feature_vector(
        assets=assets,
        raw_network_scores=raw_net_scores,
        z_scores=perm_summary.z_scores,
        q_values=perm_summary.fdr_q_values,
        direct_evidence=direct_ev_map,
        empty_sample=is_completely_empty,
    )

    # 9. Post-hoc Module 1 Concordance (NEVER modifies Module 2 ranking)
    concordance = evaluate_module1_concordance(m1_dict, ranked_pathways)

    gseapy_cmp: Optional[Dict[str, Any]] = None
    if include_gseapy_comparison:
        gseapy_cmp = run_gseapy_direct_comparison(
            mutated_genes=[gs.gene_symbol for gs in weight_summary.gene_seeds],
            reactome=assets.reactome,
        )

    # Determine Module 2 status honestly & handle zero-seed insufficiency
    mapped_genes_cnt = len(weight_summary.gene_seeds)
    string_mapped_cnt = sum(1 for gs in weight_summary.gene_seeds if gs.in_string and gs.bounded_seed_score > 0.0)
    rx_mapped_cnt = sum(1 for gs in weight_summary.gene_seeds if gs.in_reactome and gs.bounded_seed_score > 0.0)
    usable_seeds_cnt = sum(1 for gs in weight_summary.gene_seeds if gs.bounded_seed_score > 0.0)

    if len(retained) == 0 or mapped_genes_cnt == 0 or usable_seeds_cnt == 0 or (rwr_res.empty_seed and rx_mapped_cnt == 0):
        module_status = "insufficient"
        ranked_pathways = []
        non_redundant_groups: List[Dict[str, Any]] = []
        quality_warnings.append(
            "No usable functionally weighted mutated seed genes were present; pathway ranking omitted (insufficient evidence)."
        )
    else:
        children_under_leader: Dict[str, List[str]] = {}
        for pw in ranked_pathways:
            if pw.redundant_with_pathway_id:
                children_under_leader.setdefault(pw.redundant_with_pathway_id, []).append(pw.pathway_name)
        non_redundant_groups = []
        for pw in ranked_pathways:
            if not pw.is_hierarchy_redundant:
                nested = children_under_leader.get(pw.pathway_id, [])
                non_redundant_groups.append(
                    {
                        "group_rank": len(non_redundant_groups) + 1,
                        "leader_pathway_id": pw.pathway_id,
                        "leader_pathway_name": pw.pathway_name,
                        "global_rank": pw.rank,
                        "confidence_status": pw.confidence_status,
                        "fdr_q_value": pw.network_evidence.fdr_q_value,
                        "ora_q_value": pw.direct_evidence.ora_q_value,
                        "z_score": pw.network_evidence.normalized_enrichment_z,
                        "direct_mutated_genes": list(pw.direct_evidence.directly_mutated_genes),
                        "nested_redundant_count": len(nested),
                        "nested_pathway_examples": nested[:5],
                    }
                )
                if len(non_redundant_groups) >= int(pw_cfg.get("top_display_limit", 20)):
                    break

        if perm_summary.significant_count_fdr_05 > 0:
            module_status = "supported"
        else:
            module_status = "conditional"

    out_files: Dict[str, Optional[str]] = {}
    plot_data: Dict[str, Any] = {}
    if output_dir is not None:
        out_path = pathlib.Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        out_files["variant_impact_scores_tsv"] = _write_tsv(
            out_path / "variant_impact_scores.tsv",
            [
                "normalized_variant_id", "sample_id", "chromosome", "start_position",
                "reference_allele", "alternate_allele", "raw_gene_symbol", "mapped_gene_symbol",
                "mapped_string_id", "mapping_status", "variant_consequence", "functional_prediction",
                "impact_category", "impact_weight", "is_uncertain_consequence", "is_low_vaf_preserved",
                "vaf", "annotation_source",
            ],
            [vr.to_dict() for vr in weight_summary.variant_records],
        )
        out_files["gene_seed_scores_tsv"] = _write_tsv(
            out_path / "gene_seed_scores.tsv",
            [
                "gene_symbol", "ensembl_gene_id", "string_id", "in_string", "in_reactome",
                "mutation_count", "damaging_mutation_count", "max_variant_weight",
                "bounded_seed_score", "normalized_seed_score", "gene_length_bp",
                "length_source", "string_degree", "string_weighted_degree",
            ],
            [gs.to_dict() for gs in weight_summary.gene_seeds],
        )
        out_files["ranked_pathways_tsv"] = _write_tsv(
            out_path / "ranked_pathways.tsv",
            [
                "rank", "pathway_id", "pathway_name", "confidence_status", "evidence_class",
                "direct_genes", "direct_score", "raw_network_score", "z_score",
                "empirical_p_value", "fdr_q_value", "hierarchy_redundant_with",
            ],
            [
                {
                    "rank": pw.rank,
                    "pathway_id": pw.pathway_id,
                    "pathway_name": pw.pathway_name,
                    "confidence_status": pw.confidence_status,
                    "evidence_class": pw.evidence_class,
                    "direct_genes": pw.direct_evidence.direct_mutated_gene_count,
                    "direct_score": pw.direct_evidence.direct_score,
                    "raw_network_score": pw.network_evidence.raw_network_score,
                    "z_score": pw.network_evidence.normalized_enrichment_z,
                    "empirical_p_value": pw.network_evidence.empirical_p_value,
                    "fdr_q_value": pw.network_evidence.fdr_q_value,
                    "hierarchy_redundant_with": pw.redundant_with_pathway_id or "",
                }
                for pw in ranked_pathways
            ],
        )
        cov_path = out_path / "annotation_coverage_report.json"
        cov_path.write_text(json.dumps(weight_summary.annotation_coverage_report, indent=2), encoding="utf-8")
        out_files["annotation_coverage_report"] = str(cov_path)

        if cfg.get("output", {}).get("generate_plots", True):
            plot_files, plot_data = generate_module2_visualizations(
                ranked_pathways=ranked_pathways,
                gene_seeds=weight_summary.gene_seeds,
                propagated_genes=prop_records,
                variant_records=weight_summary.variant_records,
                interactions=global_interactions,
                output_dir=out_path / "plots",
                sample_id=sample_id,
                max_subnetwork_nodes=int(cfg.get("runtime", {}).get("max_subnetwork_nodes", 60)),
                write_html_files=True,
            )
            out_files.update(plot_files)
    else:
        # Build plot_data cleanly in-memory even without writing HTML files
        _, plot_data = generate_module2_visualizations(
            ranked_pathways=ranked_pathways,
            gene_seeds=weight_summary.gene_seeds,
            propagated_genes=prop_records,
            variant_records=weight_summary.variant_records,
            interactions=global_interactions,
            output_dir=pathlib.Path("."),
            sample_id=sample_id,
            max_subnetwork_nodes=int(cfg.get("runtime", {}).get("max_subnetwork_nodes", 60)),
            write_html_files=False,
        )

    elapsed = round(time.perf_counter() - t0, 4)
    result = Module2Result(
        schema_version=str(cfg.get("schema_version", "2.0.0")),
        sample_id=sample_id,
        genome_build=genome_build,
        module_status=module_status,
        input_mutation_count=len(all_variants),
        retained_mutation_count=len(retained),
        excluded_mutation_count=len(all_variants) - len(retained),
        excluded_variants_summary=excluded_by_reason,
        valid_mutated_gene_count=mapped_genes_cnt,
        mapped_gene_count=mapped_genes_cnt,
        string_mapped_gene_count=string_mapped_cnt,
        reactome_mapped_gene_count=rx_mapped_cnt,
        gene_mapping_coverage=weight_summary.annotation_coverage_report["gene_mapping_coverage_fraction"],
        annotation_coverage_report=weight_summary.annotation_coverage_report,
        variant_impact_scores=weight_summary.variant_records,
        direct_gene_seed_scores=weight_summary.gene_seeds,
        propagated_gene_scores=prop_records,
        ranked_pathways=ranked_pathways,
        relevant_network_interactions=global_interactions,
        module1_concordance=concordance,
        feature_vector=feature_vector,
        feature_names=feature_names,
        rwr_diagnostics={
            "restart_probability": restart_prob,
            "tolerance": tol,
            "max_iterations": max_iter,
            "converged": rwr_res.converged,
            "iterations": rwr_res.iterations,
            "final_delta_l1": rwr_res.final_delta_l1,
            "mass_sum": rwr_res.mass_sum,
            "mass_conservation_error": rwr_res.mass_conservation_error,
            "empty_seed": rwr_res.empty_seed,
        },
        permutation_diagnostics={
            "n_permutations": perm_summary.n_permutations,
            "n_pathways_tested": perm_summary.n_pathways_tested,
            "significant_fdr_05_count": perm_summary.significant_count_fdr_05,
            "adaptive_tail_refined_count": perm_summary.adaptive_tail_refined_count,
            "direct_ora_pathways_tested": direct_meta["pathways_tested_ora"],
            "gseapy_comparison": gseapy_cmp,
        },
        evidence_provenance={
            "string_species_id": assets.manifest["species_id"],
            "string_combined_threshold": assets.manifest["combined_score_threshold"],
            "string_nodes": assets.manifest["node_count"],
            "string_edges": assets.manifest["undirected_edge_count"],
            "string_components": assets.manifest["connected_components_count"],
            "local_vep_status": vep_status,
            "weighting_config": cfg.get("variant_weighting", {}),
        },
        missing_information=sorted(set(missing_info)),
        quality_warnings=quality_warnings,
        execution_time_seconds=elapsed,
        reference_versions={
            "string": f"v{assets.manifest['string_version']} (9606)",
            "reactome": "Human GMT + Hierarchy + Complex + EWAS",
            "config_version": str(cfg.get("config_version", "v2.0-frozen")),
        },
        checksums={
            "graph_adjacency_sha256": assets.manifest["graph_checksum_sha256"],
            "feature_order_sha256": assets.manifest["feature_order_sha256"],
        },
        output_files=out_files,
        plot_data=plot_data,
        non_redundant_pathway_groups=non_redundant_groups,
    )

    if output_dir is not None:
        res_json = pathlib.Path(output_dir) / "module2_result.json"
        out_files["module2_result_json"] = str(res_json)
        result.output_files = out_files
        res_json.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return result
