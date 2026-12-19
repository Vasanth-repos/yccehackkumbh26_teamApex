"""Unified MED-03 V5 End-to-End Orchestrator: Preprocessing -> Modules 1 -> 2 -> 3 -> 4 -> 5 -> 6."""

from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from src.clones.pipeline import run_module3 as run_clonal_evolution
from src.pathways.graph_builder import PathwayReferenceAssets, build_and_cache_pathway_references
from src.pathways.pipeline import load_module2_config, run_module2 as run_pathway_aggregation
from src.prediction.inference import FrozenModule3Bundle, load_frozen_bundle
from src.prediction.pipeline import run_module3 as run_subtype_prediction
from src.reporting.concordance import (
    build_cross_module_concordance,
    infer_tcga_code_from_subtype,
)
from src.resistance.civic_loader import CivicReferenceIndex, load_civic_reference
from src.resistance.gdsc_model import GDSCTrainedBundle, train_and_cache_gdsc_model
from src.resistance.pipeline import load_module4_config, run_module4 as run_resistance_rotation
from src.signatures.pipeline import load_module1_config, run_module1 as run_signature_recovery

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


@dataclass
class PlatformReferenceCache:
    """In-memory reference cache for instant UI/server turnaround across multiple patient runs."""

    m2_assets: PathwayReferenceAssets
    m3_bundle: FrozenModule3Bundle
    gdsc_bundle: GDSCTrainedBundle
    civic_idx: CivicReferenceIndex


def load_platform_cache(repo_root: Optional[pathlib.Path] = None) -> PlatformReferenceCache:
    """Load/warm STRING v12.5 + Reactome + Frozen XGBoost + GDSC + CIViC references once."""
    root = repo_root.resolve() if repo_root else _REPO_ROOT
    m2_cfg = load_module2_config(root / "configs" / "module2.yaml")
    m2_assets = build_and_cache_pathway_references(root, config=m2_cfg)
    m3_bundle = load_frozen_bundle(root / "artifacts" / "module3" / "frozen")
    m4_cfg = load_module4_config()
    gdsc_bundle = train_and_cache_gdsc_model(root, m4_cfg)
    ds_cfg = m4_cfg.get("datasets", {})
    civic_idx = load_civic_reference(
        root,
        evidence_tsv=str(ds_cfg.get("civic_evidence_tsv", "01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv")),
        variants_tsv=str(ds_cfg.get("civic_variants_tsv", "01-Dec-2026-VariantSummaries.tsv")),
        civic_vcf=str(ds_cfg.get("civic_vcf", "01-Dec-2026-civic_accepted.vcf")),
    )
    return PlatformReferenceCache(
        m2_assets=m2_assets,
        m3_bundle=m3_bundle,
        gdsc_bundle=gdsc_bundle,
        civic_idx=civic_idx,
    )


def run_full_pipeline(
    input_path: str | pathlib.Path,
    metadata: Optional[Dict[str, Any]] = None,
    seg_file: Optional[str | pathlib.Path] = None,
    cancer_type: Optional[str] = None,
    output_dir: Optional[str | pathlib.Path] = None,
    n_permutations: int = 5000,
    fast_interactive: bool = False,
    cache: Optional[PlatformReferenceCache] = None,
    progress_cb: Optional[Callable[[str, str, int], None]] = None,
    repo_root: Optional[str | pathlib.Path] = None,
) -> Dict[str, Any]:
    """Execute complete Modules 1 -> 6 MED-03 Pan-Cancer Genomic Intelligence pipeline."""
    t0 = time.perf_counter()
    root = pathlib.Path(repo_root).resolve() if repo_root else _REPO_ROOT
    in_p = pathlib.Path(input_path).resolve()
    meta = dict(metadata or {})

    def _notify(stage: str, msg: str, pct: int) -> None:
        if progress_cb is not None:
            progress_cb(stage, msg, pct)

    prelim_id = str(meta.get("sample_id") or meta.get("tumor_sample_id") or in_p.stem.split(".")[0])
    out_p = pathlib.Path(output_dir).resolve() if output_dir else (root / "outputs" / "full_pipeline" / prelim_id)
    out_p.mkdir(parents=True, exist_ok=True)

    m1_dir = out_p / "module1_signatures"
    m2_dir = out_p / "module2_pathways"
    m3_dir = out_p / "module3_subtype"
    m4_dir = out_p / "module4_clones"
    m5_dir = out_p / "module5_resistance"

    # 1. Shared Preprocessing + Module 1: Mutational Signature Recovery
    _notify("module1", "Running shared variant QC & COSMIC v3.6 mutational signature recovery...", 12)
    m1_cfg = load_module1_config(repo_root=root)
    if fast_interactive:
        m1_cfg.setdefault("bootstrap", {})["n_resamples"] = 30
        m1_cfg.setdefault("output", {})["generate_plots"] = False
    m1_meta = dict(meta)
    if seg_file is not None and not m1_meta.get("seg_file"):
        m1_meta["seg_file"] = str(seg_file)
    m1_res = run_signature_recovery(
        input_path=in_p,
        metadata=m1_meta,
        config=m1_cfg,
        output_dir=m1_dir,
    )
    m1_dict = m1_res.to_dict()
    sample_id = m1_res.sample_id
    prep_path = m1_dir / "preprocessing_report.json"
    qc_summary = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {}

    # Update metadata with resolved build/sample_id
    resolved_meta = dict(meta)
    resolved_meta["sample_id"] = sample_id
    resolved_meta["genome_build"] = m1_res.genome_build
    resolved_meta["assay_type"] = m1_res.assay_type

    # 2. Module 2: STRING v12.5 RWR + Reactome Network Pathway Aggregation
    _notify("module2", "Propagating mutation weights through STRING v12.5 & Reactome pathways...", 35)
    try:
        m2_res = run_pathway_aggregation(
            module1_dir=m1_dir,
            metadata=resolved_meta,
            output_dir=m2_dir,
            n_permutations=int(n_permutations),
            prebuilt_assets=cache.m2_assets if cache else None,
            repo_root=root,
        )
        m2_dict = m2_res.to_dict()
    except Exception as exc:
        m2_dict = {"module_status": "failed", "error": str(exc), "ranked_pathways": [], "feature_vector": {}}

    # 3. Module 3 (V5): Frozen Supervised Cancer Subtype Classifier + OOD + SHAP
    _notify("module3", "Scoring V5 frozen XGBoost subtype classifier, OOD gate & TreeSHAP...", 55)
    try:
        m3_res = run_subtype_prediction(
            module1_result=m1_dict,
            module2_result=m2_dict,
            metadata=resolved_meta,
            output_dir=m3_dir,
            frozen_bundle=cache.m3_bundle if cache else None,
            repo_root=root,
        )
        m3_dict = m3_res.to_dict()
        pred_sub = m3_res.predicted_subtype
    except Exception as exc:
        m3_dict = {"prediction_status": "failed", "error": str(exc), "calibrated_probabilities": [], "predicted_subtype": None}
        pred_sub = None

    # 4. Module 4 (Clonal Evolution): CN-Calibrated CCF + EM Clusters + Tree & Muller Fishplot
    _notify("module4", "Reconstructing clonal architecture, trunk-branch trees & Muller fishplot...", 72)
    try:
        m4_res = run_clonal_evolution(
            metadata=resolved_meta,
            seg_file=seg_file,
            module1_dir=m1_dir,
            module2_dir=m2_dir,
            output_dir=m4_dir,
            repo_root=root,
        )
        m4_dict = m4_res.to_dict()
    except Exception as exc:
        m4_dict = {"module_status": "failed", "error": str(exc), "clones": [], "candidate_trees": []}

    # 5. Module 5 (Drug Resistance & Rotational Therapy): CIViC + GDSC + Rotation Simulator
    _notify("module5", "Querying CIViC evidence, GDSC drug sensitivities & rotational therapy trajectories...", 88)
    eff_cancer = cancer_type or meta.get("cancer_type") or infer_tcga_code_from_subtype(pred_sub) or "OTHER"
    try:
        m5_res = run_resistance_rotation(
            module1_dir=m1_dir,
            module2_dir=m2_dir,
            module3_dir=m4_dir,
            metadata=resolved_meta,
            cancer_type=eff_cancer,
            output_dir=m5_dir,
            prebuilt_gdsc=cache.gdsc_bundle if cache else None,
            prebuilt_civic=cache.civic_idx if cache else None,
            repo_root=root,
        )
        m5_dict = m5_res.to_dict()
    except Exception as exc:
        m5_dict = {"module_status": "failed", "error": str(exc), "civic_matches": [], "drug_predictions": [], "rotational_plans": []}

    # 6. Module 6: Cross-Module Biological Concordance & Executive Report
    _notify("module6", "Synthesizing cross-module biological concordance & interactive report...", 96)
    m6_concordance = build_cross_module_concordance(
        sample_id=sample_id,
        m1_dict=m1_dict,
        m2_dict=m2_dict,
        m3_sub_dict=m3_dict,
        m4_clone_dict=m4_dict,
        m5_res_dict=m5_dict,
    )

    total_runtime = round(time.perf_counter() - t0, 3)
    report: Dict[str, Any] = {
        "schema_version": "v5.0-full-platform",
        "sample_id": sample_id,
        "input_file": in_p.name,
        "genome_build": m1_res.genome_build,
        "assay_type": m1_res.assay_type,
        "cancer_type_context": eff_cancer,
        "total_runtime_seconds": total_runtime,
        "output_dir": str(out_p),
        "qc_summary": qc_summary,
        "module1_signatures": m1_dict,
        "module2_pathways": m2_dict,
        "module3_subtype": m3_dict,
        "module4_clones": m4_dict,
        "module5_resistance": m5_dict,
        "module6_concordance": m6_concordance,
    }

    report_json_path = out_p / "full_pipeline_report.json"
    dash_html_path = out_p / "dashboard.html"
    report_md_path = out_p / "full_pipeline_report.md"
    report["dashboard_html"] = str(dash_html_path)
    report["report_json"] = str(report_json_path)
    report["report_md"] = str(report_md_path)
    report_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build self-contained interactive standalone dashboard HTML and Markdown report alongside JSON
    from src.reporting.markdown_report import write_markdown_report
    from src.reporting.ui_renderer import load_benchmark_summary, write_standalone_dashboard_html

    write_markdown_report(report, report_md_path, benchmark_data=load_benchmark_summary(root))
    write_standalone_dashboard_html(report, dash_html_path)

    _notify("done", f"Completed all 6 modules in {total_runtime:.2f}s.", 100)
    return report


def run_pipeline(
    input_file: str | pathlib.Path,
    sample_manifest: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Stable Task 11 unified pipeline interface: run_pipeline(input_file, sample_manifest, config)."""
    manifest: Dict[str, Any] = {}
    if isinstance(sample_manifest, (str, pathlib.Path)):
        manifest = json.loads(pathlib.Path(sample_manifest).read_text(encoding="utf-8"))
    elif isinstance(sample_manifest, dict):
        manifest = dict(sample_manifest)
    cfg = dict(config or {})
    meta = {k: v for k, v in manifest.items() if k not in {"seg_file", "cancer_type", "output_dir"}}
    return run_full_pipeline(
        input_path=input_file,
        metadata=meta,
        seg_file=manifest.get("seg_file"),
        cancer_type=manifest.get("cancer_type"),
        output_dir=cfg.get("output_dir") or manifest.get("output_dir"),
        n_permutations=int(cfg.get("n_permutations", 5000)),
        fast_interactive=bool(cfg.get("fast_interactive", False)),
        cache=cfg.get("cache"),
        repo_root=cfg.get("repo_root"),
    )
