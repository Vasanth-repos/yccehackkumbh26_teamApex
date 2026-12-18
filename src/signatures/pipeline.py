"""End-to-end Module 1 orchestrator and stable downstream output contract."""

from __future__ import annotations

import datetime
import json
import pathlib
import re
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from src.preprocessing.quality_control import SampleSelectionError, preprocess_variants
from src.schemas.signature_results import (
    Module1Result,
    ReconstructionMetrics,
    SignatureExposure,
)
from src.signatures.bootstrap import quantify_bootstrap_uncertainty
from src.signatures.cosmic_loader import (
    CosmicReferenceMatrix,
    ReferenceUnavailableError,
    load_cosmic_reference,
)
from src.signatures.interpretation import interpret_signatures
from src.signatures.likelihood_refinement import refine_multinomial_mle
from src.signatures.matrix_generator import generate_mutational_matrices
from src.signatures.nnls_fitter import fit_nnls
from src.signatures.visualization import generate_visualizations


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_module1_config(
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    repo_root: Optional[pathlib.Path] = None,
) -> Dict[str, Any]:
    """Load default configs/module1.yaml and merge any runtime overrides."""
    root = repo_root or pathlib.Path(__file__).resolve().parents[2]
    default_cfg_path = root / "configs" / "module1.yaml"
    base_cfg: Dict[str, Any] = {}
    if default_cfg_path.exists():
        base_cfg = yaml.safe_load(default_cfg_path.read_text(encoding="utf-8")) or {}

    if isinstance(config, (str, pathlib.Path)):
        override = yaml.safe_load(pathlib.Path(config).read_text(encoding="utf-8")) or {}
        return _deep_merge(base_cfg, override)
    if isinstance(config, dict):
        return _deep_merge(base_cfg, config)
    return base_cfg


def _safe_identifier(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip())
    return cleaned.strip("._") or "sample"


def _resolve_output_dir(
    sample_id: str,
    cfg: Dict[str, Any],
    output_dir: Optional[str | pathlib.Path],
    repo_root: pathlib.Path,
) -> pathlib.Path:
    if output_dir is not None:
        target = pathlib.Path(output_dir).resolve()
    else:
        base_rel = cfg.get("output", {}).get("base_dir", "outputs/module1")
        base_dir = pathlib.Path(base_rel)
        if not base_dir.is_absolute():
            base_dir = repo_root / base_dir
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = (base_dir / f"{_safe_identifier(sample_id)}_{stamp}").resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _make_empty_recon(family: str, total_muts: int, fallback: bool = False) -> ReconstructionMetrics:
    return ReconstructionMetrics(
        mutation_family=family,
        total_mutations=total_muts,
        cosine_similarity=None,
        l1_error=None,
        l2_error=None,
        rmse=None,
        relative_l1_error=None,
        kl_divergence=None,
        refinement_converged=False,
        refinement_fallback_used=fallback,
        residual_vector=None,
    )


def _fit_family(
    counts: pd.Series,
    reference: CosmicReferenceMatrix,
    cfg: Dict[str, Any],
) -> tuple[List[SignatureExposure], ReconstructionMetrics, pd.Series, str, List[str], List[str]]:
    nnls_res = fit_nnls(counts, reference)
    refined = refine_multinomial_mle(nnls_res, reference, config=cfg)
    boot = quantify_bootstrap_uncertainty(refined, reference, config=cfg)

    resid_vec = {
        ctx: round(float(obs - rec), 4)
        for ctx, obs, rec in zip(
            reference.contexts, refined.counts_vector, refined.reconstructed_spectrum
        )
    }
    recon_metrics = ReconstructionMetrics(
        mutation_family=reference.mutation_family,
        total_mutations=refined.total_mutations,
        cosine_similarity=round(refined.cosine_similarity, 6)
        if refined.cosine_similarity is not None
        else None,
        l1_error=round(refined.l1_error, 4) if refined.l1_error is not None else None,
        l2_error=round(refined.l2_error, 4) if refined.l2_error is not None else None,
        rmse=round(refined.rmse, 4) if refined.rmse is not None else None,
        relative_l1_error=round(refined.relative_l1_error, 6)
        if refined.relative_l1_error is not None
        else None,
        kl_divergence=round(refined.kl_divergence, 6)
        if refined.kl_divergence is not None
        else None,
        refinement_converged=refined.converged,
        refinement_fallback_used=refined.fallback_used,
        residual_vector=resid_vec if refined.total_mutations > 0 else None,
    )
    recon_series = pd.Series(
        refined.reconstructed_spectrum, index=list(reference.contexts), name=counts.name
    )
    return (
        boot.exposures,
        recon_metrics,
        recon_series,
        boot.family_status,
        boot.quality_warnings,
        boot.assumptions,
    )


def _package_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for mod_name in (
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "SigProfilerMatrixGenerator",
        "SigProfilerAssignment",
        "sigProfilerPlotting",
        "SigProfilerSimulator",
    ):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            versions[mod_name] = "unavailable"
    return versions


def run_module1(
    input_path: str | pathlib.Path,
    metadata: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    output_dir: Optional[str | pathlib.Path] = None,
) -> Module1Result:
    """Execute Module 1 end-to-end: preprocessing, matrix generation, fitting, uncertainty,
    interpretation, visualization, and structured downstream output contract.
    """
    t0 = time.perf_counter()
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    cfg = load_module1_config(config=config, repo_root=repo_root)
    meta = dict(metadata or {})

    # Determine initial sample identifier for safe job directory creation
    prelim_sample = str(
        meta.get("tumor_sample_id")
        or meta.get("sample_id")
        or pathlib.Path(input_path).stem.split(".")[0]
    )
    job_dir = _resolve_output_dir(prelim_sample, cfg, output_dir, repo_root)

    # 1. Shared preprocessing & QC layer
    variants, prep_summary = preprocess_variants(
        input_path=input_path,
        metadata=meta,
        config=cfg,
        output_dir=job_dir,
    )

    if len(prep_summary.samples_detected) > 1 and not (
        meta.get("sample_id") or meta.get("tumor_sample_id")
    ):
        raise SampleSelectionError(
            f"Input contains multiple samples {prep_summary.samples_detected}; "
            "specify metadata['sample_id'] explicitly for single-sample Module 1 inference."
        )

    sample_id = (
        prep_summary.selected_sample_id
        or (prep_summary.samples_detected[0] if prep_summary.samples_detected else prelim_sample)
    )
    genome_build = prep_summary.genome_build
    assay_type = prep_summary.assay_type

    sig_vol = meta.get("sigprofiler_volume") or cfg.get("references", {}).get("sigprofiler_volume")
    if sig_vol and not pathlib.Path(sig_vol).is_absolute():
        sig_vol = str(repo_root / sig_vol)

    # 2. Mutational matrix generation (SBS96 + ID83 via SigProfilerMatrixGenerator)
    mat_res = generate_mutational_matrices(
        variants=variants,
        sample_id=sample_id,
        genome_build=genome_build,
        assay_type=assay_type,
        output_dir=job_dir,
        bed_file=meta.get("bed_file"),
        sigprofiler_volume=sig_vol,
    )

    quality_warnings: List[str] = list(prep_summary.qc_warnings) + list(mat_res.qc_notes)
    missing_info: List[str] = list(prep_summary.missing_optional_fields)
    ref_versions: Dict[str, Any] = {
        "cosmic_version": str(cfg.get("cosmic", {}).get("version", "3.6")),
        "genome_build": genome_build,
        "sbs96": None,
        "id83": None,
    }

    # 3. Load COSMIC references & run independent SBS96 and ID83 decomposition + bootstrap
    sbs_ref: Optional[CosmicReferenceMatrix] = None
    sbs_exposures: List[SignatureExposure] = []
    sbs_recon = _make_empty_recon("SBS96", mat_res.sbs_mutation_count)
    sbs_recon_series: Optional[pd.Series] = None
    sbs_status = "insufficient"
    sbs_assumptions: List[str] = []

    try:
        sbs_ref = load_cosmic_reference(
            "SBS96", genome_build=genome_build, assay_type=assay_type, config=cfg, repo_root=repo_root
        )
        ref_versions["sbs96"] = {
            "file": sbs_ref.internal_filename,
            "source": sbs_ref.source_path,
            "sha256": sbs_ref.sha256,
            "exome_adjusted": sbs_ref.exome_adjusted,
            "n_signatures": len(sbs_ref.signature_names),
        }
        sbs_exposures, sbs_recon, sbs_recon_series, sbs_status, sbs_warn, sbs_assumptions = _fit_family(
            mat_res.sbs96_vector, sbs_ref, cfg
        )
        quality_warnings.extend(sbs_warn)
    except ReferenceUnavailableError as exc:
        sbs_status = "insufficient"
        missing_info.append("cosmic_sbs96_reference")
        quality_warnings.append(str(exc))

    id_ref: Optional[CosmicReferenceMatrix] = None
    id_exposures: List[SignatureExposure] = []
    id_recon = _make_empty_recon("ID83", mat_res.id_mutation_count)
    id_recon_series: Optional[pd.Series] = None
    id_status = "insufficient"
    id_assumptions: List[str] = []

    try:
        id_ref = load_cosmic_reference(
            "ID83", genome_build=genome_build, assay_type=assay_type, config=cfg, repo_root=repo_root
        )
        ref_versions["id83"] = {
            "file": id_ref.internal_filename,
            "source": id_ref.source_path,
            "sha256": id_ref.sha256,
            "exome_adjusted": id_ref.exome_adjusted,
            "n_signatures": len(id_ref.signature_names),
        }
        id_exposures, id_recon, id_recon_series, id_status, id_warn, id_assumptions = _fit_family(
            mat_res.id83_vector, id_ref, cfg
        )
        quality_warnings.extend(id_warn)
    except ReferenceUnavailableError as exc:
        id_status = "insufficient"
        missing_info.append(f"cosmic_id83_reference_{genome_build}")
        quality_warnings.append(str(exc))

    # 4. Biological interpretation (evidence-grounded)
    cosmic_ver = str(cfg.get("cosmic", {}).get("version", "3.6"))
    interpretations = interpret_signatures(
        sbs_exposures=sbs_exposures,
        id_exposures=id_exposures,
        sbs_status=sbs_status,
        id_status=id_status,
        cosmic_version=cosmic_ver,
    )

    # 5. Fixed-order downstream feature vector for Module 3 (preserving missingness vs zero)
    sbs_sig_order = list(sbs_ref.signature_names) if sbs_ref is not None else []
    if not sbs_sig_order:
        try:
            fallback_sbs = load_cosmic_reference("SBS96", "GRCh37", "WGS", config=cfg, repo_root=repo_root)
            sbs_sig_order = list(fallback_sbs.signature_names)
        except Exception:
            sbs_sig_order = []

    id_sig_order = list(id_ref.signature_names) if id_ref is not None else []
    if not id_sig_order:
        try:
            fallback_id = load_cosmic_reference("ID83", "GRCh37", "WGS", config=cfg, repo_root=repo_root)
            id_sig_order = list(fallback_id.signature_names)
        except Exception:
            id_sig_order = []

    feature_names = sbs_sig_order + id_sig_order
    feature_vector: Dict[str, Optional[float]] = {}
    sbs_map = {e.signature_id: e.relative_exposure for e in sbs_exposures}
    for s_id in sbs_sig_order:
        feature_vector[s_id] = sbs_map.get(s_id, 0.0) if sbs_status in {"supported", "conditional"} else None

    id_map = {e.signature_id: e.relative_exposure for e in id_exposures}
    for i_id in id_sig_order:
        feature_vector[i_id] = id_map.get(i_id, 0.0) if id_status in {"supported", "conditional"} else None

    # 6. Scientific visualizations
    out_cfg = cfg.get("output", {})
    gen_plots = bool(out_cfg.get("generate_plots", True))
    plot_formats = list(out_cfg.get("plot_formats", ["png", "svg"]))
    plot_files, plot_data = generate_visualizations(
        sample_id=sample_id,
        sbs96_observed=mat_res.sbs96_vector,
        sbs96_reconstructed=sbs_recon_series,
        sbs_exposures=sbs_exposures,
        sbs_recon_metrics=sbs_recon,
        id83_observed=mat_res.id83_vector,
        id83_reconstructed=id_recon_series,
        id_exposures=id_exposures,
        id_recon_metrics=id_recon,
        output_dir=job_dir,
        formats=plot_formats,
        generate_files=gen_plots,
    )

    elapsed = round(time.perf_counter() - t0, 4)

    output_files: Dict[str, Any] = {
        "job_dir": str(job_dir),
        "normalized_variants_tsv": prep_summary.output_variants_path,
        "preprocessing_report_json": prep_summary.output_report_path,
        "sbs96_matrix_tsv": mat_res.sbs96_matrix_path,
        "id83_matrix_tsv": mat_res.id83_matrix_path,
        "plots": plot_files,
    }

    repro_meta: Dict[str, Any] = {
        "seed": int(cfg.get("bootstrap", {}).get("seed", cfg.get("fitting", {}).get("seed", 42))),
        "bootstrap_resamples": int(cfg.get("bootstrap", {}).get("n_resamples", 100)),
        "package_versions": _package_versions(),
        "assumptions": sorted(set(sbs_assumptions + id_assumptions)),
        "config": cfg,
    }

    result = Module1Result(
        schema_version=str(cfg.get("schema_version", "1.0.0")),
        sample_id=sample_id,
        genome_build=genome_build,
        assay_type=assay_type,
        preprocessing_results=prep_summary.to_dict(),
        sbs96_mutation_count=mat_res.sbs_mutation_count,
        id83_mutation_count=mat_res.id_mutation_count,
        sbs96_counts={k: int(v) for k, v in mat_res.sbs96_vector.items()},
        id83_counts={k: int(v) for k, v in mat_res.id83_vector.items()},
        sbs_exposures=sbs_exposures,
        id_exposures=id_exposures,
        sbs_reconstruction=sbs_recon,
        id_reconstruction=id_recon,
        sbs_result_status=sbs_status,
        id_result_status=id_status,
        biological_interpretations=interpretations,
        feature_vector=feature_vector,
        feature_names=feature_names,
        quality_warnings=quality_warnings,
        missing_input_information=sorted(set(missing_info)),
        reference_versions=ref_versions,
        execution_time_seconds=elapsed,
        reproducibility_metadata=repro_meta,
        output_files=output_files,
        plot_data=plot_data,
    )

    result_json_path = job_dir / "module1_result.json"
    output_files["module1_result_json"] = str(result_json_path)
    result_json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return result
