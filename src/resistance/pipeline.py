"""MED-03 Module 4 — Drug Resistance Evidence, GDSC ML Response & Rotational Therapy Pipeline."""

from __future__ import annotations

import csv
import json
import pathlib
import time
from typing import Any, Dict, List, Optional

import yaml

from src.clones.pipeline import run_module3
from src.resistance.civic_loader import (
    CivicReferenceIndex,
    load_civic_reference,
    map_civic_evidence_to_clonal_tree,
)
from src.resistance.gdsc_model import (
    GDSCTrainedBundle,
    predict_patient_gdsc_responses,
    train_and_cache_gdsc_model,
)
from src.resistance.rotation_predictor import (
    predict_rotational_therapies,
    score_drugs_against_tree_and_pathways,
)
from src.resistance.visualization import generate_module4_visualizations
from src.schemas.clone_results import (
    CandidateEvolutionTree,
    SubclonalCluster,
    TreeEdge,
    VariantCCFRecord,
)
from src.schemas.resistance_results import Module4Result

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "module4.yaml"

_RESEARCH_DISCLAIMER = (
    "Research prototype predictions grounded in retrospective CIViC curated evidence and preclinical "
    "GDSC cell-line IC50 models. Not clinically validated for patient prescription, dosing, or clinical trial eligibility."
)


def load_module4_config(config_path: Optional[str | pathlib.Path] = None) -> Dict[str, Any]:
    """Load frozen Module 4 configuration YAML."""
    path = pathlib.Path(config_path) if config_path else _DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Module 4 config file not found: '{path}'.")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _detect_msi_signature_hint(module1_dict: Optional[Dict[str, Any]]) -> Optional[str]:
    """Inspect Module 1 MMR signatures solely as an unconfirmed genomic pattern hint (NEVER clinical MSI status)."""
    if not module1_dict:
        return None
    mmr_sigs: List[str] = []
    for key in ("sbs_exposures", "id_exposures"):
        for s in module1_dict.get(key) or []:
            sid = str(s.get("signature_id") or "")
            exp = float(s.get("relative_exposure") or 0.0)
            if sid in {"SBS6", "SBS14", "SBS15", "SBS20", "SBS21", "SBS26", "SBS44", "ID1", "ID2", "ID7"} and exp >= 0.08:
                mmr_sigs.append(f"{sid} ({exp:.1%})")
    if mmr_sigs:
        return (
            "Unconfirmed MSI-like mutational signature pattern observed ("
            + ", ".join(mmr_sigs[:4])
            + "); NOT confirmed MSI-H without clinical PCR/IHC/MSI-specific testing."
        )
    return None


def _infer_msi_from_module1(module1_dict: Optional[Dict[str, Any]]) -> str:
    """Strictly return UNKNOWN unless explicit MSI assay metadata is provided."""
    _ = module1_dict
    return "UNKNOWN"


def _parse_module3_json(m3_dict: Dict[str, Any]) -> tuple[List[VariantCCFRecord], List[SubclonalCluster], Optional[CandidateEvolutionTree]]:
    v_records: List[VariantCCFRecord] = []
    for r in m3_dict.get("variant_ccfs") or []:
        v_records.append(VariantCCFRecord(**r))

    clones: List[SubclonalCluster] = []
    for c in m3_dict.get("clones") or []:
        clones.append(SubclonalCluster(**c))

    pt_raw = m3_dict.get("primary_tree")
    primary_tree: Optional[CandidateEvolutionTree] = None
    if pt_raw:
        edges = [TreeEdge(**e) for e in pt_raw.get("edges") or []]
        pt_copy = dict(pt_raw)
        pt_copy["edges"] = edges
        primary_tree = CandidateEvolutionTree(**pt_copy)
    return v_records, clones, primary_tree


def _build_module5_feature_vector(
    status: str,
    civic_matches: List[Any],
    drug_preds: List[Any],
    mono_plan: Optional[Any],
    rot_plans: List[Any],
) -> tuple[List[str], Dict[str, Optional[float]]]:
    fnames = [
        "m4_civic_exact_matches",
        "m4_civic_gene_caution_matches",
        "m4_civic_resistance_alerts",
        "m4_top_drug_pred_z_score",
        "m4_top_drug_pred_sens_prob",
        "m4_top_drug_pathway_align",
        "m4_monotherapy_final_burden",
        "m4_best_rotation_final_burden",
        "m4_rotation_burden_reduction_vs_mono",
        "m4_rotation_branch_control_gain",
    ]
    vec: Dict[str, Optional[float]] = {k: None for k in fnames}
    if status == "insufficient":
        return fnames, vec

    vec["m4_civic_exact_matches"] = float(sum(1 for m in civic_matches if m.match_fidelity == "exact_variant_match"))
    vec["m4_civic_gene_caution_matches"] = float(sum(1 for m in civic_matches if m.match_fidelity == "gene_level_caution"))
    vec["m4_civic_resistance_alerts"] = float(
        sum(1 for m in civic_matches if "resist" in m.significance.lower() or "reduced" in m.significance.lower())
    )
    if drug_preds:
        vec["m4_top_drug_pred_z_score"] = drug_preds[0].predicted_z_score
        vec["m4_top_drug_pred_sens_prob"] = drug_preds[0].predicted_sensitive_prob
        vec["m4_top_drug_pathway_align"] = drug_preds[0].pathway_alignment_score
    if mono_plan:
        vec["m4_monotherapy_final_burden"] = mono_plan.final_relative_burden
    if rot_plans:
        vec["m4_best_rotation_final_burden"] = rot_plans[0].final_relative_burden
        vec["m4_rotation_burden_reduction_vs_mono"] = rot_plans[0].relative_burden_reduction_vs_mono
        vec["m4_rotation_branch_control_gain"] = rot_plans[0].resistant_branch_control_gain
    return fnames, vec


def _write_tsv(path: pathlib.Path, fieldnames: List[str], rows: List[Dict[str, Any]]) -> str:
    with open(path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})
    return str(path)


def run_module4(
    input_path: Optional[str | pathlib.Path] = None,
    normalized_variants: Any = None,
    seg_file: Optional[str | pathlib.Path] = None,
    module1_dir: Optional[str | pathlib.Path] = None,
    module2_dir: Optional[str | pathlib.Path] = None,
    module3_dir: Optional[str | pathlib.Path] = None,
    metadata: Optional[Dict[str, Any]] = None,
    cancer_type: Optional[str] = None,
    msi_status: Optional[str] = None,
    config: Optional[Dict[str, Any] | str | pathlib.Path] = None,
    output_dir: Optional[str | pathlib.Path] = None,
    prebuilt_gdsc: Optional[GDSCTrainedBundle] = None,
    prebuilt_civic: Optional[CivicReferenceIndex] = None,
    repo_root: Optional[str | pathlib.Path] = None,
) -> Module4Result:
    """Execute Module 4: CIViC clonal-tree mapping + GDSC ML + Rotational therapy prediction."""
    t0 = time.perf_counter()
    root = pathlib.Path(repo_root).resolve() if repo_root else _REPO_ROOT
    meta = dict(metadata or {})

    if isinstance(config, (str, pathlib.Path)):
        cfg = load_module4_config(config)
    elif config is None:
        cfg = load_module4_config()
    else:
        cfg = dict(config)

    ds_cfg = cfg.get("datasets", {})
    gdsc_bundle = prebuilt_gdsc or train_and_cache_gdsc_model(root, cfg)
    civic_idx = prebuilt_civic or load_civic_reference(
        root,
        evidence_tsv=str(ds_cfg.get("civic_evidence_tsv", "01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv")),
        variants_tsv=str(ds_cfg.get("civic_variants_tsv", "01-Dec-2026-VariantSummaries.tsv")),
        civic_vcf=str(ds_cfg.get("civic_vcf", "01-Dec-2026-civic_accepted.vcf")),
    )

    # Load upstream Modules 1, 2, 3 cleanly (or execute Module 3 automatically if raw variants passed)
    m1_dict: Optional[Dict[str, Any]] = None
    m2_dict: Optional[Dict[str, Any]] = None
    m3_dict: Optional[Dict[str, Any]] = None

    if module1_dir and (pathlib.Path(module1_dir) / "module1_result.json").exists():
        m1_dict = json.loads((pathlib.Path(module1_dir) / "module1_result.json").read_text(encoding="utf-8"))
    if module2_dir and (pathlib.Path(module2_dir) / "module2_result.json").exists():
        m2_dict = json.loads((pathlib.Path(module2_dir) / "module2_result.json").read_text(encoding="utf-8"))
    if module3_dir and (pathlib.Path(module3_dir) / "module3_result.json").exists():
        m3_dict = json.loads((pathlib.Path(module3_dir) / "module3_result.json").read_text(encoding="utf-8"))

    if m3_dict is not None:
        variant_ccfs, clones, primary_tree = _parse_module3_json(m3_dict)
        sample_id = str(meta.get("sample_id") or m3_dict.get("sample_id") or "UNKNOWN_SAMPLE")
    else:
        m3_res = run_module3(
            normalized_variants=normalized_variants,
            metadata=meta,
            input_path=input_path,
            seg_file=seg_file,
            module1_dir=module1_dir,
            module2_dir=module2_dir,
            repo_root=root,
        )
        variant_ccfs = m3_res.variant_ccfs
        clones = m3_res.clones
        primary_tree = m3_res.primary_tree
        sample_id = m3_res.sample_id
        m3_dict = m3_res.to_dict()

    missing_info: List[str] = []
    warnings: List[str] = []

    eff_cancer = (cancer_type or meta.get("cancer_type") or "OTHER").strip().upper()
    if eff_cancer == "OTHER":
        missing_info.append("cancer_type_tcga_label")
        warnings.append("Cancer type (TCGA_DESC) was not supplied; GDSC predictions fall back to pan-cancer priors.")

    supplied_msi = (msi_status or meta.get("msi_status"))
    msi_hint = _detect_msi_signature_hint(m1_dict)
    if supplied_msi and str(supplied_msi).strip().upper() not in {"", "UNKNOWN", "NA", "NONE", "UNCONFIRMED"}:
        eff_msi = str(supplied_msi).strip()
        msi_provenance = "confirmed_supplied_metadata"
    else:
        eff_msi = "UNKNOWN"
        msi_provenance = "unconfirmed_signature_hint_only" if msi_hint else "unconfirmed_missing"
        missing_info.append("confirmed_msi_status")
        if msi_hint:
            warnings.append(msi_hint + " GDSC model uses neutral UNKNOWN MSI prior.")

    # Handle empty / insufficient Module 3 clone tree gracefully
    if not variant_ccfs and not clones:
        fnames, fvec = _build_module5_feature_vector("insufficient", [], [], None, [])
        res_empty = Module4Result(
            schema_version=str(cfg.get("schema_version", "4.0.0")),
            sample_id=sample_id,
            cancer_type_used=eff_cancer,
            msi_status_used=eff_msi,
            module_status="insufficient",
            civic_matches=[],
            clone_resistance_profiles=[],
            drug_predictions=[],
            monotherapy_baseline=None,
            rotational_plans=[],
            gdsc_cv_metrics=gdsc_bundle.cv_metrics,
            feature_vector=fvec,
            feature_names=fnames,
            missing_information=sorted(set(missing_info + ["retained_variants_or_clonal_clusters"])),
            quality_warnings=warnings + ["No variants or clonal clusters available; abstaining from therapy prediction."],
            disclaimer=_RESEARCH_DISCLAIMER,
            execution_time_seconds=round(time.perf_counter() - t0, 4),
            reference_versions={"civic": "01-Dec-2026", "gdsc": "GDSC1/2 + Compounds", "config_version": str(cfg.get("config_version", "v4.0-frozen"))},
        )
        return res_empty

    # Gate patient-specific clone inference strictly on real reconstructed clones from Module 4!
    tree_insufficient = not clones
    if tree_insufficient:
        warnings.append(
            "Module 4 reconstructed zero clonal populations; patient-specific resistance trajectory simulation is gated (no bulk simulation fabricated)."
        )
        missing_info.append("resolved_clonal_tree")
        civic_matches, clone_profiles = map_civic_evidence_to_clonal_tree(
            civic_index=civic_idx,
            variant_ccfs=variant_ccfs,
            clones=[],
            cancer_type=eff_cancer,
            require_exact_variant_match=True,
            require_disease_match=True,
        )
        gdsc_preds_df = predict_patient_gdsc_responses(gdsc_bundle, eff_cancer, eff_msi)
        drug_preds = score_drugs_against_tree_and_pathways(
            gdsc_preds_df=gdsc_preds_df,
            clones=[],
            civic_matches=civic_matches,
            module2_dict=m2_dict,
        )
        mono_plan = None
        rot_plans = []
    else:
        civic_matches, clone_profiles = map_civic_evidence_to_clonal_tree(
            civic_index=civic_idx,
            variant_ccfs=variant_ccfs,
            clones=clones,
            cancer_type=eff_cancer,
            require_exact_variant_match=True,
            require_disease_match=True,
        )
        gdsc_preds_df = predict_patient_gdsc_responses(gdsc_bundle, eff_cancer, eff_msi)
        drug_preds = score_drugs_against_tree_and_pathways(
            gdsc_preds_df=gdsc_preds_df,
            clones=clones,
            civic_matches=civic_matches,
            module2_dict=m2_dict,
        )
        has_grounded_civic = any(
            m.match_fidelity == "exact_variant_match" and m.disease_context_match
            for m in civic_matches
        )
        if has_grounded_civic:
            mono_plan, rot_plans = predict_rotational_therapies(
                drug_preds=drug_preds,
                clones=clones,
                civic_matches=civic_matches,
                sim_cfg=cfg.get("rotation_simulator", {}),
            )
        else:
            mono_plan = None
            rot_plans = []
            # Read-only diagnostic check to surface data strategy (cross-disease or category-level CIViC coverage)
            # without mutating grounded civic_matches or fabricating patient-specific clinical rotation.
            diag_matches, _ = map_civic_evidence_to_clonal_tree(
                civic_index=civic_idx,
                variant_ccfs=variant_ccfs,
                clones=clones,
                cancer_type=None if eff_cancer == "OTHER" else eff_cancer,
                require_exact_variant_match=False,
                require_disease_match=False,
            )
            if diag_matches:
                diag_genes = sorted({m.gene_symbol for m in diag_matches if m.gene_symbol})[:5]
                diag_diseases = sorted({m.disease for m in diag_matches if m.disease})[:4]
                warnings.append(
                    f"Module 4 passed {len(clones)} clone(s) to Module 5, but exact+disease CIViC matches were 0 (cancer_type={eff_cancer}). "
                    f"Exploratory cross-disease/category CIViC entries exist for {', '.join(diag_genes)} in {', '.join(diag_diseases)}; "
                    "patient-specific rotation simulation remains strictly gated until disease context and exact biomarkers match."
                )
            else:
                warnings.append(
                    f"Module 4 passed {len(clones)} clone(s) to Module 5, but zero grounded CIViC matches were found (cancer_type={eff_cancer}); patient-specific rotational therapy simulation is gated."
                )

    has_exact_civic = any(m.match_fidelity == "exact_variant_match" and m.disease_context_match for m in civic_matches)
    if not civic_matches:
        warnings.append("No grounded evidence available: zero CIViC accepted sensitivity/resistance assertions matched observed variants and disease context.")
    else:
        if any(m.has_conflicting_evidence for m in civic_matches):
            warnings.append("Conflicting CIViC assertions detected (both sensitivity and resistance evidence present for shared gene/therapy).")

    if tree_insufficient and not has_exact_civic:
        module_status = "conditional" if drug_preds else "insufficient"
    elif tree_insufficient:
        module_status = "conditional"
    elif has_exact_civic and rot_plans:
        module_status = "supported"
    else:
        module_status = "conditional"

    fnames, fvec = _build_module5_feature_vector(module_status, civic_matches, drug_preds, mono_plan, rot_plans)

    out_files: Dict[str, Optional[str]] = {}
    plot_data: Dict[str, Any] = {}
    if output_dir is not None:
        out_path = pathlib.Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        out_files["civic_matches_tsv"] = _write_tsv(
            out_path / "civic_clonal_matches.tsv",
            [
                "evidence_id", "molecular_profile", "gene_symbol", "matched_variant_id",
                "assigned_clone_id", "is_trunk", "clone_ccf", "match_fidelity",
                "therapy_name", "significance", "evidence_level", "disease",
            ],
            [m.to_dict() for m in civic_matches],
        )
        out_files["drug_predictions_tsv"] = _write_tsv(
            out_path / "drug_sensitivity_predictions.tsv",
            [
                "drug_id", "drug_name", "target_pathway", "predicted_ln_ic50",
                "predicted_z_score", "predicted_sensitive_prob", "pathway_alignment_score",
                "trunk_vulnerability_score", "branch_escape_risk", "composite_monotherapy_score",
            ],
            [d.to_dict() for d in drug_preds[:60]],
        )
        out_files["rotational_plans_tsv"] = _write_tsv(
            out_path / "rotational_therapy_plans.tsv",
            [
                "rank", "plan_id", "strategy_type", "drugs", "target_pathways",
                "final_relative_burden", "monotherapy_comparator_final_burden",
                "relative_burden_reduction_vs_mono", "resistant_branch_control_gain",
                "relapse_free_cycles_projected", "cross_resistance_risk", "prediction_confidence",
            ],
            [p.to_dict() for p in ([mono_plan] if mono_plan else []) + rot_plans],
        )
        if cfg.get("output", {}).get("generate_plots", True):
            p_files, plot_data = generate_module4_visualizations(
                sample_id=sample_id,
                primary_tree=primary_tree,
                clone_profiles=clone_profiles,
                drug_preds=drug_preds,
                monotherapy_plan=mono_plan,
                rotational_plans=rot_plans,
                gdsc_cv_metrics=gdsc_bundle.cv_metrics,
                output_dir=out_path / "plots",
                write_html_files=True,
            )
            out_files.update(p_files)
    else:
        _, plot_data = generate_module4_visualizations(
            sample_id=sample_id,
            primary_tree=primary_tree,
            clone_profiles=clone_profiles,
            drug_preds=drug_preds,
            monotherapy_plan=mono_plan,
            rotational_plans=rot_plans,
            gdsc_cv_metrics=gdsc_bundle.cv_metrics,
            output_dir=pathlib.Path("."),
            write_html_files=False,
        )

    elapsed = round(time.perf_counter() - t0, 4)
    result = Module4Result(
        schema_version=str(cfg.get("schema_version", "4.0.0")),
        sample_id=sample_id,
        cancer_type_used=eff_cancer,
        msi_status_used=eff_msi,
        module_status=module_status,
        civic_matches=civic_matches,
        clone_resistance_profiles=clone_profiles,
        drug_predictions=drug_preds[:50],
        monotherapy_baseline=mono_plan,
        rotational_plans=rot_plans,
        gdsc_cv_metrics=gdsc_bundle.cv_metrics,
        feature_vector=fvec,
        feature_names=fnames,
        missing_information=sorted(set(missing_info)),
        quality_warnings=warnings,
        disclaimer=_RESEARCH_DISCLAIMER,
        execution_time_seconds=elapsed,
        reference_versions={
            "civic": "01-Dec-2026",
            "gdsc": f"GDSC_DATASET ({gdsc_bundle.dataset_rows_used} experiments)",
            "config_version": str(cfg.get("config_version", "v4.0-frozen")),
        },
        output_files=out_files,
        plot_data=plot_data,
        msi_status_provenance=msi_provenance,
        msi_pattern_hint=msi_hint,
    )

    if output_dir is not None:
        res_p = pathlib.Path(output_dir) / "module4_result.json"
        out_files["module4_result_json"] = str(res_p)
        result.output_files = out_files
        res_p.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    return result
