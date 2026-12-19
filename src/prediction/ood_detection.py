"""Scope-aware OOD & insufficient-information gating (Task 14)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.schemas.prediction_results import OODGateSummary


@dataclass
class TrainFittedOODReference:
    """Distribution parameters fitted strictly on training features + dev calibration thresholds."""

    train_medians: np.ndarray
    train_stds: np.ndarray
    max_distance_z_ood: float
    max_entropy_ood: float
    min_confidence_conditional: float
    min_confidence_supported: float
    min_sbs_supported: int
    min_sbs_insufficient: int
    min_gene_coverage: float
    max_missing_fraction: float


def compute_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def compute_feature_distance_z(
    x_raw: np.ndarray,
    medians: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Compute RMS standardized distance from training feature medians (handling NaNs)."""
    x_imp = np.where(np.isfinite(x_raw), x_raw, medians[None, :] if x_raw.ndim == 2 else medians)
    z = (x_imp - medians) / np.maximum(stds, 1e-4)
    # Clip extreme standardized residuals to avoid single noisy pathway exploding RMS
    z = np.clip(z, -12.0, 12.0)
    return np.sqrt(np.mean(z * z, axis=-1))


def fit_ood_reference(
    x_train: np.ndarray,
    dev_calibrated_probs: np.ndarray,
    x_dev: np.ndarray,
    ood_cfg: Dict[str, Any],
) -> TrainFittedOODReference:
    """Fit train-feature distribution & freeze OOD quantile thresholds using development data."""
    medians = np.nanmedian(x_train, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0).astype(np.float32)

    x_tr_imp = np.where(np.isfinite(x_train), x_train, medians[None, :])
    stds = np.std(x_tr_imp, axis=0).astype(np.float32)
    stds = np.where(stds > 1e-5, stds, 1.0)

    dev_dist = compute_feature_distance_z(x_dev, medians, stds)
    dev_ent = compute_entropy(dev_calibrated_probs)

    q_dist = float(ood_cfg.get("mahalanobis_quantile_ood", 0.995))
    q_ent = float(ood_cfg.get("entropy_quantile_ood", 0.99))

    return TrainFittedOODReference(
        train_medians=medians,
        train_stds=stds,
        max_distance_z_ood=round(float(np.quantile(dev_dist, q_dist)), 4),
        max_entropy_ood=round(float(np.quantile(dev_ent, q_ent)), 4),
        min_confidence_conditional=float(ood_cfg.get("min_confidence_conditional", 0.35)),
        min_confidence_supported=float(ood_cfg.get("min_confidence_supported", 0.50)),
        min_sbs_supported=int(ood_cfg.get("min_sbs_mutations_supported", 30)),
        min_sbs_insufficient=int(ood_cfg.get("min_sbs_mutations_insufficient", 15)),
        min_gene_coverage=float(ood_cfg.get("min_gene_mapping_coverage", 0.40)),
        max_missing_fraction=float(ood_cfg.get("max_missing_feature_fraction", 0.35)),
    )


def evaluate_ood_and_gate(
    x_sample: np.ndarray,
    calibrated_probs: Optional[np.ndarray],
    ood_ref: TrainFittedOODReference,
    sbs_mutation_count: int,
    id_mutation_count: int,
    gene_mapping_coverage: float,
    schema_valid: bool = True,
    genome_build_compatible: bool = True,
    coverage_context: Optional[Dict[str, Any]] = None,
) -> OODGateSummary:
    """Apply frozen multi-signal inference gate returning one of the 5 Module 3 statuses."""
    reasons: List[str] = []
    if not schema_valid or not genome_build_compatible:
        if not schema_valid:
            reasons.append("Feature schema checksum or dimensions invalid.")
        if not genome_build_compatible:
            reasons.append("Incompatible genome build.")
        return OODGateSummary(
            prediction_status="invalid_input",
            is_in_distribution=False,
            max_calibrated_probability=None,
            prediction_entropy=None,
            feature_distance_z=None,
            missing_feature_fraction=1.0,
            sbs_mutation_count=sbs_mutation_count,
            id_mutation_count=id_mutation_count,
            pathway_gene_coverage=gene_mapping_coverage,
            gate_reasons=reasons,
        )

    vec = x_sample.ravel()
    miss_frac = float(np.mean(~np.isfinite(vec))) if vec.size else 1.0
    dist_z = float(compute_feature_distance_z(vec[None, :], ood_ref.train_medians, ood_ref.train_stds)[0])

    max_p: Optional[float] = None
    ent: Optional[float] = None
    if calibrated_probs is not None:
        p = calibrated_probs.ravel()
        max_p = float(np.max(p))
        ent = float(compute_entropy(p[None, :])[0])

    min_cov_insuff = float(getattr(ood_ref, "min_gene_coverage_insufficient", 0.15))

    # 1. Insufficient features gate
    if (
        sbs_mutation_count < ood_ref.min_sbs_insufficient
        or miss_frac > ood_ref.max_missing_fraction
        or calibrated_probs is None
        or gene_mapping_coverage < min_cov_insuff
    ):
        if sbs_mutation_count < ood_ref.min_sbs_insufficient:
            reasons.append(f"Too few SBS96 mutations ({sbs_mutation_count} < {ood_ref.min_sbs_insufficient}) for reliable prediction.")
        if miss_frac > ood_ref.max_missing_fraction:
            reasons.append(f"Excessive missing features ({miss_frac:.1%} > {ood_ref.max_missing_fraction:.0%}).")
        if gene_mapping_coverage <= 0.0:
            reasons.append("Zero Module 2 pathway gene mapping coverage (no usable annotated gene seeds).")
        elif gene_mapping_coverage < min_cov_insuff:
            ctx = coverage_context or {}
            ann_cov = ctx.get("annotated_gene_mapping_coverage")
            n_ann_v = ctx.get("usable_annotated_variants")
            n_tot_v = ctx.get("total_retained_variants")
            n_map_g = ctx.get("mapped_distinct_genes")
            n_ann_g = ctx.get("distinct_annotated_genes")
            detail = (
                f" ({n_ann_v}/{n_tot_v} variants annotated; annotated-gene mapping {n_map_g}/{n_ann_g} = {ann_cov:.0%})"
                if ann_cov is not None and n_tot_v
                else ""
            )
            reasons.append(
                f"Overall variant-level gene annotation coverage ({gene_mapping_coverage:.2%} < {min_cov_insuff:.0%}){detail} is too sparse for WES-trained TCGA subtype classification; pathway zeroes reflect unannotated variants rather than confirmed wild-type coding states."
            )
        return OODGateSummary(
            prediction_status="insufficient_features",
            is_in_distribution=False,
            max_calibrated_probability=round(max_p, 4) if max_p is not None else None,
            prediction_entropy=round(ent, 4) if ent is not None else None,
            feature_distance_z=round(dist_z, 4),
            missing_feature_fraction=round(miss_frac, 4),
            sbs_mutation_count=sbs_mutation_count,
            id_mutation_count=id_mutation_count,
            pathway_gene_coverage=gene_mapping_coverage,
            gate_reasons=reasons,
        )

    # 2. Out-of-distribution gate (feature shift OR extreme entropy + low confidence)
    dist_ood = dist_z > ood_ref.max_distance_z_ood
    ent_ood = (ent is not None and ent > ood_ref.max_entropy_ood and max_p is not None and max_p < ood_ref.min_confidence_conditional)
    if dist_ood or ent_ood:
        if dist_ood:
            reasons.append(f"Feature distance z={dist_z:.2f} exceeds training distribution limit ({ood_ref.max_distance_z_ood:.2f}).")
        if ent_ood:
            reasons.append(f"High prediction entropy ({ent:.2f}) with low top probability ({max_p:.2f}).")
        return OODGateSummary(
            prediction_status="out_of_distribution",
            is_in_distribution=False,
            max_calibrated_probability=round(max_p, 4) if max_p is not None else None,
            prediction_entropy=round(ent, 4) if ent is not None else None,
            feature_distance_z=round(dist_z, 4),
            missing_feature_fraction=round(miss_frac, 4),
            sbs_mutation_count=sbs_mutation_count,
            id_mutation_count=id_mutation_count,
            pathway_gene_coverage=gene_mapping_coverage,
            gate_reasons=reasons,
        )

    # 3. Conditional vs Supported prediction
    if (
        sbs_mutation_count < ood_ref.min_sbs_supported
        or gene_mapping_coverage < ood_ref.min_gene_coverage
        or (max_p is not None and max_p < ood_ref.min_confidence_supported)
    ):
        if sbs_mutation_count < ood_ref.min_sbs_supported:
            reasons.append(f"Moderate mutation count ({sbs_mutation_count} < {ood_ref.min_sbs_supported}) increases uncertainty.")
        if gene_mapping_coverage < ood_ref.min_gene_coverage:
            reasons.append(f"Partial pathway mapping coverage ({gene_mapping_coverage:.1%}).")
        if max_p is not None and max_p < ood_ref.min_confidence_supported:
            reasons.append(f"Top calibrated class probability ({max_p:.2f}) below supported threshold ({ood_ref.min_confidence_supported:.2f}).")
        return OODGateSummary(
            prediction_status="conditional_prediction",
            is_in_distribution=True,
            max_calibrated_probability=round(max_p, 4) if max_p is not None else None,
            prediction_entropy=round(ent, 4) if ent is not None else None,
            feature_distance_z=round(dist_z, 4),
            missing_feature_fraction=round(miss_frac, 4),
            sbs_mutation_count=sbs_mutation_count,
            id_mutation_count=id_mutation_count,
            pathway_gene_coverage=gene_mapping_coverage,
            gate_reasons=reasons,
        )

    return OODGateSummary(
        prediction_status="supported_prediction",
        is_in_distribution=True,
        max_calibrated_probability=round(max_p, 4) if max_p is not None else None,
        prediction_entropy=round(ent, 4) if ent is not None else None,
        feature_distance_z=round(dist_z, 4),
        missing_feature_fraction=round(miss_frac, 4),
        sbs_mutation_count=sbs_mutation_count,
        id_mutation_count=id_mutation_count,
        pathway_gene_coverage=gene_mapping_coverage,
        gate_reasons=["In-distribution sample meeting mutation burden, coverage, and confidence thresholds."],
    )
