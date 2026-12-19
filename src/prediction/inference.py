"""Standalone frozen inference loader & vector assembly without training cohort access (Tasks 15, 19)."""

from __future__ import annotations

import json
import pathlib
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from xgboost import XGBClassifier

from src.prediction.calibration import apply_temperature_scaling
from src.prediction.explainability import explain_single_sample
from src.prediction.feature_validation import compute_feature_schema_sha256, validate_no_leakage_columns
from src.prediction.ood_detection import TrainFittedOODReference, evaluate_ood_and_gate
from src.schemas.prediction_results import (
    ClassProbabilityEntry,
    Module3PredictionResult,
    OODGateSummary,
)


@dataclass
class FrozenModule3Bundle:
    """Self-contained frozen artifacts required for live unseen sample inference."""

    model: XGBClassifier
    classes: List[str]
    full_feature_names: List[str]
    selected_indices: List[int]
    selected_feature_names: List[str]
    full_schema_sha256: str
    selected_schema_sha256: str
    temperature: float
    ood_ref: TrainFittedOODReference
    pathway_name_map: Dict[str, str]
    reference_versions: Dict[str, Any]
    model_version: str


def load_frozen_bundle(frozen_dir: pathlib.Path) -> FrozenModule3Bundle:
    """Load frozen XGBoost JSON model and metadata without loading any training data."""
    req = (
        frozen_dir / "xgboost_subtype_model.json",
        frozen_dir / "label_encoder.json",
        frozen_dir / "preprocessing_config.json",
        frozen_dir / "calibration.json",
        frozen_dir / "ood_reference.pkl",
        frozen_dir / "training_manifest.json",
    )
    for p in req:
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen Module 3 artifact: '{p}'. Train/freeze Module 3 first.")

    model = XGBClassifier()
    model.load_model(frozen_dir / "xgboost_subtype_model.json")

    classes = list(json.loads((frozen_dir / "label_encoder.json").read_text(encoding="utf-8"))["classes"])
    pre = json.loads((frozen_dir / "preprocessing_config.json").read_text(encoding="utf-8"))
    cal = json.loads((frozen_dir / "calibration.json").read_text(encoding="utf-8"))
    man = json.loads((frozen_dir / "training_manifest.json").read_text(encoding="utf-8"))
    with open(frozen_dir / "ood_reference.pkl", "rb") as fh:
        ood_ref: TrainFittedOODReference = pickle.load(fh)

    selected_names = list(pre["selected_feature_names"])
    validate_no_leakage_columns(selected_names)
    actual_sel_sha = compute_feature_schema_sha256(selected_names)
    if actual_sel_sha != pre["selected_feature_schema_sha256"]:
        raise ValueError("Frozen selected feature schema SHA-256 verification failed!")

    return FrozenModule3Bundle(
        model=model,
        classes=classes,
        full_feature_names=list(pre["full_feature_names"]),
        selected_indices=list(pre["selected_indices"]),
        selected_feature_names=selected_names,
        full_schema_sha256=pre["full_feature_schema_sha256"],
        selected_schema_sha256=actual_sel_sha,
        temperature=float(cal.get("temperature", 1.0)),
        ood_ref=ood_ref,
        pathway_name_map=dict(pre.get("pathway_name_map", {})),
        reference_versions=dict(pre.get("reference_versions", {})),
        model_version=f"{man.get('config_version', 'v5.0-frozen')}:{man['artifact_checksums']['xgboost_subtype_model_sha256'][:12]}",
    )


def assemble_upstream_feature_vector(
    bundle: FrozenModule3Bundle,
    m1_dict: Optional[Dict[str, Any]],
    m2_dict: Optional[Dict[str, Any]],
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """Map real Module 1 + Module 2 JSON/Result dicts onto exact frozen training column order."""
    m1_fv = (m1_dict or {}).get("feature_vector") or {}
    m2_fv = (m2_dict or {}).get("feature_vector") or {}

    full_vec = np.full(len(bundle.full_feature_names), np.nan, dtype=np.float32)
    missing: List[str] = []
    m1_present = 0
    m2_present = 0

    for idx, fn in enumerate(bundle.full_feature_names):
        val: Any = None
        if fn.startswith("m1_"):
            sig_key = fn[3:]
            val = m1_fv.get(sig_key)
            if val is not None:
                m1_present += 1
        elif fn.startswith("m2_pw_"):
            # Map m2_pw_<PID>_net -> pw_<PID>_net_score ; m2_pw_<PID>_dir -> pw_<PID>_direct_score
            parts = fn.split("_")
            pid = parts[2]
            src_key = f"pw_{pid}_net_score" if fn.endswith("_net") else f"pw_{pid}_direct_score"
            val = m2_fv.get(src_key)
            if val is not None:
                m2_present += 1

        if val is not None and np.isfinite(float(val)):
            full_vec[idx] = np.float32(val)
        else:
            missing.append(fn)

    sel_vec = full_vec[bundle.selected_indices]
    missing_selected = [
        bundle.selected_feature_names[k]
        for k in range(len(sel_vec))
        if not np.isfinite(sel_vec[k])
    ]
    cov_report = (m2_dict or {}).get("annotation_coverage_report") or {}
    cov_info = {
        "m1_features_present": m1_present,
        "m2_features_present": m2_present,
        "selected_features_present": int(np.sum(np.isfinite(sel_vec))),
        "selected_features_total": len(bundle.selected_feature_names),
        "unselected_unmapped_feature_count": len(missing),
        "overall_variant_gene_coverage": float((m2_dict or {}).get("gene_mapping_coverage") or 0.0),
        "annotated_gene_mapping_coverage": float(
            cov_report.get("valid_annotated_gene_coverage")
            if cov_report.get("valid_annotated_gene_coverage") is not None
            else (1.0 if ((m2_dict or {}).get("mapped_gene_count") or 0) > 0 else 0.0)
        ),
        "usable_annotated_variants": int(cov_report.get("annotated_variants_with_gene") or 0),
        "total_retained_variants": int(cov_report.get("total_retained_variants") or 0),
        "mapped_distinct_genes": int(cov_report.get("mapped_distinct_genes") or 0),
        "distinct_annotated_genes": int(cov_report.get("distinct_annotated_genes") or 0),
    }
    return sel_vec, missing_selected, cov_info


def predict_from_frozen_bundle(
    bundle: FrozenModule3Bundle,
    sample_id: str,
    m1_dict: Optional[Dict[str, Any]],
    m2_dict: Optional[Dict[str, Any]],
    genome_build: str = "GRCh37",
    exec_seconds: float = 0.0,
) -> Module3PredictionResult:
    """Execute deterministic calibrated prediction + OOD/uncertainty gating + explanation."""
    sel_vec, missing_selected, cov_info = assemble_upstream_feature_vector(bundle, m1_dict, m2_dict)

    sbs_muts = int((m1_dict or {}).get("sbs96_mutation_count") or 0)
    id_muts = int((m1_dict or {}).get("id83_mutation_count") or 0)
    m2_cov = float((m2_dict or {}).get("gene_mapping_coverage") or 0.0)
    m1_stat = (m1_dict or {}).get("sbs_result_status")
    m2_stat = (m2_dict or {}).get("module_status")

    schema_ok = len(sel_vec) == len(bundle.selected_feature_names)
    build_ok = str(genome_build).strip().upper() in {"GRCH37", "HG19"}

    if not schema_ok or not build_ok:
        gate = evaluate_ood_and_gate(
            x_sample=sel_vec,
            calibrated_probs=None,
            ood_ref=bundle.ood_ref,
            sbs_mutation_count=sbs_muts,
            id_mutation_count=id_muts,
            gene_mapping_coverage=m2_cov,
            schema_valid=schema_ok,
            genome_build_compatible=build_ok,
            coverage_context=cov_info,
        )
        return Module3PredictionResult(
            schema_version="3.0.0-v5",
            sample_id=sample_id,
            model_version=bundle.model_version,
            prediction_target="tcga_curated_histological_subtype",
            prediction_status=gate.prediction_status,
            supported_classes=bundle.classes,
            predicted_subtype=None,
            calibrated_probabilities=[],
            ranked_predictions=[],
            confidence_level="abstained",
            ood_diagnostics=gate,
            missing_features=missing_selected[:25],
            feature_coverage=cov_info,
            highlighted_signature_features=[],
            highlighted_pathway_features=[],
            explanation_summary="; ".join(gate.gate_reasons),
            model_limitations=["Prediction abstained due to invalid input schema or unsupported genome build (trained on GRCh37 WES)."],
            upstream_module1_status=m1_stat,
            upstream_module2_status=m2_stat,
            execution_time_seconds=exec_seconds,
            reference_versions=bundle.reference_versions,
            feature_schema_sha256=bundle.selected_schema_sha256,
        )

    raw_probs = bundle.model.predict_proba(sel_vec[None, :])[0]
    cal_probs = apply_temperature_scaling(raw_probs[None, :], bundle.temperature)[0]

    gate = evaluate_ood_and_gate(
        x_sample=sel_vec,
        calibrated_probs=cal_probs,
        ood_ref=bundle.ood_ref,
        sbs_mutation_count=sbs_muts,
        id_mutation_count=id_muts,
        gene_mapping_coverage=m2_cov,
        schema_valid=True,
        genome_build_compatible=True,
        coverage_context=cov_info,
    )

    order = np.argsort(-cal_probs)
    prob_entries = [
        ClassProbabilityEntry(
            subtype=bundle.classes[int(ci)],
            probability=round(float(cal_probs[int(ci)]), 6),
            rank=rk,
            raw_score=round(float(raw_probs[int(ci)]), 6),
        )
        for rk, ci in enumerate(order, start=1)
    ]
    ranked_names = [e.subtype for e in prob_entries]
    top_idx = int(order[0])

    if gate.prediction_status in {"supported_prediction", "conditional_prediction"}:
        pred_subtype: Optional[str] = bundle.classes[top_idx]
        conf_lvl = "moderate_research" if gate.prediction_status == "supported_prediction" else "low_conditional"
    else:
        pred_subtype = None
        conf_lvl = "abstained"

    top_sig, top_pw, expl_sum = explain_single_sample(
        model=bundle.model,
        x_sample=sel_vec,
        selected_feature_names=bundle.selected_feature_names,
        predicted_class_idx=top_idx,
        pathway_name_map=bundle.pathway_name_map,
    )
    if pred_subtype is None:
        expl_sum = f"ABSTAINED ({gate.prediction_status}): {'; '.join(gate.gate_reasons)} " + expl_sum

    return Module3PredictionResult(
        schema_version="3.0.0-v5",
        sample_id=sample_id,
        model_version=bundle.model_version,
        prediction_target="tcga_curated_histological_subtype",
        prediction_status=gate.prediction_status,
        supported_classes=bundle.classes,
        predicted_subtype=pred_subtype,
        calibrated_probabilities=prob_entries,
        ranked_predictions=ranked_names,
        confidence_level=conf_lvl,
        ood_diagnostics=gate,
        missing_features=missing_selected[:25],
        feature_coverage=cov_info,
        highlighted_signature_features=top_sig,
        highlighted_pathway_features=top_pw,
        explanation_summary=expl_sum,
        model_limitations=[
            "Research prototype trained on 10 curated TCGA-CDR histological subtypes (GRCh37 WES MC3); not clinically validated.",
            "Feature contributions reflect learned computational associations, not biological or clinical causation.",
        ],
        upstream_module1_status=m1_stat,
        upstream_module2_status=m2_stat,
        execution_time_seconds=exec_seconds,
        reference_versions=bundle.reference_versions,
        feature_schema_sha256=bundle.selected_schema_sha256,
    )
