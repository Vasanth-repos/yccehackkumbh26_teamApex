"""MED-03 Module 3 — Subclonal Architecture & Clonal Evolution Tree Pipeline."""

from __future__ import annotations

import csv
import json
import math
import pathlib
import time
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

from src.clones.ccf_estimator import infer_variant_ccf
from src.clones.clustering import cluster_subclones_from_ccfs
from src.clones.copy_number import (
    load_segments_for_sample,
    resolve_sample_purity_ploidy,
)
from src.clones.tree_builder import (
    build_m1_m2_timing_concordance,
    enumerate_candidate_evolution_trees,
)
from src.clones.visualization import generate_module3_visualizations
from src.pathways.pipeline import _coerce_variants_input
from src.preprocessing.quality_control import preprocess_variants
from src.schemas.clone_results import Module3Result, VariantCCFRecord
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "clones.yaml"


def load_module3_config(config_path: Optional[str | pathlib.Path] = None) -> Dict[str, Any]:
    """Load frozen Clonal Evolution configuration YAML."""
    path = pathlib.Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Module 3 config file not found: '{path}'.")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _build_module4_feature_vector(
    res_status: str,
    purity: Optional[float],
    ploidy: Optional[float],
    wgd: Optional[bool],
    n_input: int,
    n_eval: int,
    n_clonal: int,
    n_subclonal: int,
    clones: List[Any],
    n_candidate_trees: int,
    variant_ccfs: List[VariantCCFRecord],
) -> tuple[List[str], Dict[str, Optional[float]]]:
    """Fixed-order clonal feature vector for Module 4, separating unavailable (None) from 0.0."""
    feature_names = [
        "m3_tumor_purity",
        "m3_sample_ploidy",
        "m3_wgd_detected",
        "m3_ccf_evaluable_fraction",
        "m3_clonal_fraction",
        "m3_subclonal_fraction",
        "m3_n_clones",
        "m3_n_subclones",
        "m3_shannon_clone_diversity",
        "m3_max_subclone_ccf",
        "m3_trunk_ccf",
        "m3_n_valid_candidate_trees",
        "m3_tree_is_ambiguous",
        "m3_mean_ccf_ci_width",
    ]
    vec: Dict[str, Optional[float]] = {k: None for k in feature_names}
    vec["m3_tumor_purity"] = round(float(purity), 6) if purity is not None else None
    vec["m3_sample_ploidy"] = round(float(ploidy), 6) if ploidy is not None else None
    vec["m3_wgd_detected"] = (1.0 if wgd else 0.0) if wgd is not None else None
    vec["m3_ccf_evaluable_fraction"] = round(n_eval / float(n_input), 6) if n_input > 0 else None

    if res_status == "insufficient" or n_eval == 0 or not clones:
        return feature_names, vec

    vec["m3_clonal_fraction"] = round(n_clonal / float(n_eval), 6)
    vec["m3_subclonal_fraction"] = round(n_subclonal / float(n_eval), 6)
    vec["m3_n_clones"] = float(len(clones))
    subclones = [c for c in clones if not c.is_trunk]
    vec["m3_n_subclones"] = float(len(subclones))

    # Shannon entropy across clone mutation proportions
    weights = [c.mutation_count / float(n_eval) for c in clones if c.mutation_count > 0]
    shannon = -sum(w * math.log(w) for w in weights if w > 0.0)
    vec["m3_shannon_clone_diversity"] = round(float(shannon), 6)
    vec["m3_max_subclone_ccf"] = round(max((c.mean_ccf for c in subclones), default=0.0), 6)
    trunk = next((c for c in clones if c.is_trunk), clones[0])
    vec["m3_trunk_ccf"] = round(float(trunk.mean_ccf), 6)
    vec["m3_n_valid_candidate_trees"] = float(n_candidate_trees)
    vec["m3_tree_is_ambiguous"] = 1.0 if n_candidate_trees > 1 else 0.0

    ci_widths = [
        float(v.ccf_ci_upper - v.ccf_ci_lower)
        for v in variant_ccfs
        if v.ccf_ci_upper is not None and v.ccf_ci_lower is not None
    ]
    vec["m3_mean_ccf_ci_width"] = round(float(np.mean(ci_widths)), 6) if ci_widths else None
    return feature_names, vec


def _write_tsv(path: pathlib.Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> str:
    with open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return str(path)


def run_module3(
    normalized_variants: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    input_path: Optional[str | pathlib.Path] = None,
    seg_file: Optional[str | pathlib.Path] = None,
    module1_dir: Optional[str | pathlib.Path] = None,
    module2_dir: Optional[str | pathlib.Path] = None,
    output_dir: Optional[str | pathlib.Path] = None,
    repo_root: Optional[str | pathlib.Path] = None,
) -> Module3Result:
    """Execute MED-03 Module 3 — CCF estimation, subclonal clustering, and tree enumeration."""
    t0 = time.perf_counter()
    root = pathlib.Path(repo_root).resolve() if repo_root else _REPO_ROOT
    meta = dict(metadata or {})

    if isinstance(config, (str, pathlib.Path)):
        cfg = load_module3_config(config)
    elif config is None:
        cfg = load_module3_config()
    else:
        cfg = dict(config)

    # Load optional read-only Module 1 / Module 2 outputs
    m1_dict: Optional[Dict[str, Any]] = None
    m2_dict: Optional[Dict[str, Any]] = None
    if module1_dir is not None:
        m1d = pathlib.Path(module1_dir)
        if (m1d / "module1_result.json").exists():
            m1_dict = json.loads((m1d / "module1_result.json").read_text(encoding="utf-8"))
        if normalized_variants is None and input_path is None and (m1d / "normalized_variants.tsv").exists():
            normalized_variants = m1d / "normalized_variants.tsv"
    if module2_dir is not None:
        m2d = pathlib.Path(module2_dir)
        if (m2d / "module2_result.json").exists():
            m2_dict = json.loads((m2d / "module2_result.json").read_text(encoding="utf-8"))
        if normalized_variants is None and input_path is None and (m2d / "normalized_variants.tsv").exists():
            normalized_variants = m2d / "normalized_variants.tsv"

    all_variants: List[NormalizedVariant] = []
    missing_info: List[str] = []
    quality_warnings: List[str] = []
    sample_id = str(meta.get("sample_id") or "")
    genome_build: Optional[str] = meta.get("genome_build")

    if input_path is not None:
        m1_cfg_p = root / "configs" / "module1.yaml"
        m1_cfg = yaml.safe_load(m1_cfg_p.read_text(encoding="utf-8")) if m1_cfg_p.exists() else {}
        prep_dir = pathlib.Path(output_dir) if output_dir else None
        all_variants, prep_summary = preprocess_variants(
            input_path=input_path,
            metadata=meta,
            config=m1_cfg,
            output_dir=prep_dir,
        )
        quality_warnings.extend(prep_summary.qc_warnings)
        genome_build = prep_summary.genome_build
        if not sample_id:
            sample_id = prep_summary.selected_sample_id or (
                prep_summary.samples_detected[0] if len(prep_summary.samples_detected) == 1 else ""
            )
            if not sample_id and len(prep_summary.samples_detected) > 1:
                raise ValueError(f"Multiple samples in input {prep_summary.samples_detected}; provide sample_id.")
        retained = [v for v in all_variants if v.is_retained]
    else:
        all_variants, _ = _coerce_variants_input(normalized_variants)
        retained = [v for v in all_variants if v.is_retained]
        if not sample_id and all_variants:
            sample_id = all_variants[0].sample_id or "UNKNOWN_SAMPLE"
        if not genome_build and all_variants:
            genome_build = all_variants[0].genome_build

    if not sample_id:
        sample_id = "UNKNOWN_SAMPLE"

    # 1. Purity, Ploidy, WGD & Local Copy-Number Segments (strict non-fabrication)
    ref_cfg = cfg.get("references", {})
    purity_info = resolve_sample_purity_ploidy(sample_id, retained, meta, root, ref_cfg)

    seg_candidate = pathlib.Path(seg_file) if seg_file else (
        pathlib.Path(meta["seg_file"]) if meta.get("seg_file") else (root / str(ref_cfg.get("tcga_absolute_segments", "")))
    )
    segments = load_segments_for_sample(seg_candidate, sample_id=sample_id) if str(seg_candidate) else {}

    if purity_info.purity is None:
        missing_info.append("tumor_purity")
        quality_warnings.append(
            "Tumor purity is missing; abstaining from CCF estimation rather than equating raw VAF to CCF."
        )
    if not segments and not any(v.major_copy_number is not None or v.total_copy_number is not None for v in retained):
        missing_info.append("allele_specific_copy_number_segments")
        quality_warnings.append(
            "Allele-specific local copy-number segments were not provided; CCF estimates conditionally assume uniform background ploidy."
        )

    # 2. Per-variant CCF posterior inference & timing classification
    ccf_cfg = cfg.get("ccf", {})
    variant_ccfs: List[VariantCCFRecord] = [
        infer_variant_ccf(v, purity_info, segments, ccf_cfg) for v in retained
    ]

    evaluable_ccfs = [vr for vr in variant_ccfs if vr.ccf_point_estimate is not None]
    n_clonal = sum(1 for vr in evaluable_ccfs if vr.timing_class in {"clonal", "early_clonal_pre_cn_gain_or_wgd", "late_clonal_post_cn_gain_or_wgd"})
    n_subclonal = sum(1 for vr in evaluable_ccfs if vr.timing_class == "subclonal")
    n_indet = len(variant_ccfs) - n_clonal - n_subclonal

    n_mult_ambig = sum(1 for vr in evaluable_ccfs if vr.multiplicity_ambiguous)
    n_low_depth = sum(1 for vr in evaluable_ccfs if vr.ccf_status == "conditional_low_depth")
    if n_mult_ambig > 0:
        quality_warnings.append(
            f"{n_mult_ambig} variant(s) exhibited copy-number multiplicity ambiguity (e.g. pre- vs post-WGD m=1 vs m=2)."
        )
    if n_low_depth > 0:
        quality_warnings.append(
            f"{n_low_depth} variant(s) had shallow depth (<{ccf_cfg.get('min_depth_for_ccf', 10)}x); wide CIs merged via Binomial EM guard."
        )
    if retained and len(evaluable_ccfs) == 0 and purity_info.purity is not None:
        missing_info.append("read_depth_and_alt_counts")
        quality_warnings.append("Retained variants lack alt/total read counts required for Binomial CCF calculation.")

    # 3. Binomial EM Mixture Clustering with Anti-Trap Safeguards
    clust_out = cluster_subclones_from_ccfs(
        variant_ccfs=variant_ccfs,
        clustering_cfg=cfg.get("clustering", {}),
        clonal_ccf_threshold=float(ccf_cfg.get("clonal_ccf_threshold", 0.85)),
    )
    clones = clust_out.clones
    traps = list(clust_out.trap_mitigations)
    traps.append("Explicit purity & allele-specific CN calibration instead of equating raw VAF to CCF")
    if purity_info.wgd_detected or any(vr.major_copy_number >= 2.0 for vr in variant_ccfs):
        traps.append("Multiplicity marginalization across m in [1, major_CN] handles pre- vs post-WGD timing")

    # 4. Enumerate ALL Pigeonhole-Valid Candidate Clonal Trees
    candidate_trees, tree_uniqueness = enumerate_candidate_evolution_trees(
        clones=clones,
        tree_cfg=cfg.get("tree_inference", {}),
    )
    if tree_uniqueness == "ambiguous_multiple_valid_trees":
        quality_warnings.append(
            f"Single-sample non-uniqueness: {len(candidate_trees)} distinct candidate phylogenies satisfy the Pigeonhole Sum Rule."
        )
        traps.append(f"Enumerated all {len(candidate_trees)} Pigeonhole-valid trees instead of forcing a false unique tree")

    primary_tree = candidate_trees[0] if candidate_trees else None

    # 5. Post-hoc Read-Only Module 1 / Module 2 Concordance
    concordance = build_m1_m2_timing_concordance(clones, m1_dict, m2_dict)

    # 6. Honest Module Status Determination
    if purity_info.purity is None or len(evaluable_ccfs) == 0 or not clones:
        module_status = "insufficient"
    elif "allele_specific_copy_number_segments" in missing_info or n_low_depth > len(evaluable_ccfs) * 0.5:
        module_status = "conditional"
    else:
        module_status = "supported"

    # 7. Downstream Fixed Feature Vector for Module 4
    feat_names, feat_vec = _build_module4_feature_vector(
        res_status=module_status,
        purity=purity_info.purity,
        ploidy=purity_info.ploidy,
        wgd=purity_info.wgd_detected,
        n_input=len(retained),
        n_eval=len(evaluable_ccfs),
        n_clonal=n_clonal,
        n_subclonal=n_subclonal,
        clones=clones,
        n_candidate_trees=len(candidate_trees),
        variant_ccfs=variant_ccfs,
    )

    out_files: Dict[str, Optional[str]] = {}
    plot_data: Dict[str, Any] = {}
    if output_dir is not None:
        out_path = pathlib.Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        out_files["variant_ccfs_tsv"] = _write_tsv(
            out_path / "variant_ccfs.tsv",
            [
                "normalized_variant_id", "chromosome", "start_position", "gene_symbol",
                "observed_vaf", "alt_read_count", "total_depth", "major_copy_number",
                "minor_copy_number", "copy_number_source", "estimated_multiplicity",
                "multiplicity_ambiguous", "ccf_point_estimate", "ccf_ci_lower", "ccf_ci_upper",
                "clonal_probability", "timing_class", "assigned_clone_id", "ccf_status",
            ],
            [v.to_dict() for v in variant_ccfs],
        )
        out_files["subclonal_clusters_tsv"] = _write_tsv(
            out_path / "subclonal_clusters.tsv",
            [
                "clone_id", "clone_label", "is_trunk", "mean_ccf", "ccf_ci_lower",
                "ccf_ci_upper", "mutation_count", "mixture_weight", "mean_read_depth",
                "is_low_vaf_or_neutral_tail", "timing_summary",
            ],
            [c.to_dict() for c in clones],
        )
        trees_p = out_path / "candidate_trees.json"
        trees_p.write_text(
            json.dumps([t.to_dict() for t in candidate_trees], indent=2),
            encoding="utf-8",
        )
        out_files["candidate_trees_json"] = str(trees_p)

        if cfg.get("output", {}).get("generate_plots", True):
            p_files, plot_data = generate_module3_visualizations(
                sample_id=sample_id,
                clones=clones,
                candidate_trees=candidate_trees,
                variant_ccfs=variant_ccfs,
                tree_uniqueness_status=tree_uniqueness,
                output_dir=out_path / "plots",
                write_html_files=True,
            )
            out_files.update(p_files)
    else:
        _, plot_data = generate_module3_visualizations(
            sample_id=sample_id,
            clones=clones,
            candidate_trees=candidate_trees,
            variant_ccfs=variant_ccfs,
            tree_uniqueness_status=tree_uniqueness,
            output_dir=pathlib.Path("."),
            write_html_files=False,
        )

    elapsed = round(time.perf_counter() - t0, 4)
    result = Module3Result(
        schema_version=str(cfg.get("schema_version", "3.0.0")),
        sample_id=sample_id,
        genome_build=genome_build,
        module_status=module_status,
        tumor_purity=purity_info.purity,
        purity_source=purity_info.purity_source,
        sample_ploidy=purity_info.ploidy,
        genome_doublings=purity_info.genome_doublings,
        wgd_detected=purity_info.wgd_detected,
        input_mutation_count=len(retained),
        ccf_evaluable_count=len(evaluable_ccfs),
        clonal_mutation_count=n_clonal,
        subclonal_mutation_count=n_subclonal,
        indeterminate_mutation_count=n_indet,
        n_clones=len(clones),
        n_subclones=sum(1 for c in clones if not c.is_trunk),
        tree_uniqueness_status=tree_uniqueness,
        n_valid_candidate_trees=len(candidate_trees),
        primary_tree=primary_tree,
        candidate_trees=candidate_trees,
        clones=clones,
        variant_ccfs=variant_ccfs,
        m1_m2_concordance=concordance,
        feature_vector=feat_vec,
        feature_names=feat_names,
        clustering_diagnostics=clust_out.diagnostics,
        trap_mitigations_applied=traps,
        missing_information=sorted(set(missing_info)),
        quality_warnings=quality_warnings,
        execution_time_seconds=elapsed,
        reference_versions={
            "tcga_absolute_table": str(ref_cfg.get("tcga_absolute_table", "")),
            "config_version": str(cfg.get("config_version", "v3.0-frozen")),
        },
        output_files=out_files,
        plot_data=plot_data,
    )

    if output_dir is not None:
        res_p = pathlib.Path(output_dir) / "module3_result.json"
        out_files["module3_result_json"] = str(res_p)
        result.output_files = out_files
        res_p.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return result
