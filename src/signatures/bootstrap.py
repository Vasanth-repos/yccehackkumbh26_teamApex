"""Bootstrap uncertainty quantification, stability, and collinearity diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.schemas.signature_results import SignatureExposure
from src.signatures.cosmic_loader import CosmicReferenceMatrix
from src.signatures.interpretation import COSMIC_V36_ARTIFACT_SIGNATURES
from src.signatures.likelihood_refinement import RefinedFitResult, refine_multinomial_mle
from src.signatures.nnls_fitter import fit_nnls


@dataclass
class BootstrapSummary:
    """Bootstrap uncertainty, stability, collinearity, and status summary."""

    mutation_family: str
    n_resamples: int
    confidence_level: float
    family_status: str  # "supported", "conditional", "insufficient", "invalid"
    exposures: List[SignatureExposure]
    collinear_pairs: List[Tuple[str, str, float]]
    artifact_signatures_detected: List[str]
    quality_warnings: List[str]
    assumptions: List[str]


def _detect_collinear_pairs(
    reference: CosmicReferenceMatrix,
    active_indices: List[int],
    boot_matrix: np.ndarray,
    cosine_threshold: float,
) -> Tuple[Dict[int, List[str]], List[Tuple[str, str, float]]]:
    """Identify collinear COSMIC signatures via spectral similarity and bootstrap trade-offs."""
    W = reference.matrix
    sigs = reference.signature_names
    collinear_map: Dict[int, List[str]] = {i: [] for i in active_indices}
    pairs: List[Tuple[str, str, float]] = []

    if not active_indices:
        return collinear_map, pairs

    # Normalize columns of W for cosine similarity
    norms = np.linalg.norm(W, axis=0, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    W_norm = W / norms
    cos_mat = W_norm.T @ W_norm

    # Check high spectral cosine with any other COSMIC signature (especially active or bootstrap-nonzero)
    boot_mean = boot_matrix.mean(axis=0) if boot_matrix.size else np.zeros(len(sigs))
    relevant = sorted(
        set(active_indices) | {int(j) for j in np.where(boot_mean >= 0.02)[0]}
    )

    seen_pairs: set[Tuple[int, int]] = set()
    for i in active_indices:
        # Check global COSMIC collinearity across all catalogue signatures so that
        # masked collinear partners (e.g. SBS4 vs SBS100, SBS5 vs SBS40c) are always flagged.
        for j in range(len(sigs)):
            if i == j:
                continue
            sim = float(cos_mat[i, j])
            anti_corr = False
            if j in relevant and boot_matrix.shape[0] >= 5:
                xi = boot_matrix[:, i]
                xj = boot_matrix[:, j]
                if np.std(xi) > 1e-6 and np.std(xj) > 1e-6:
                    corr = float(np.corrcoef(xi, xj)[0, 1])
                    if corr <= -0.35 and sim >= 0.70:
                        anti_corr = True
            if sim >= cosine_threshold or anti_corr:
                collinear_map[i].append(sigs[j])
                pair_key = (min(i, j), max(i, j))
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    pairs.append((sigs[pair_key[0]], sigs[pair_key[1]], round(sim, 4)))

    # Sort neighbor lists cleanly
    for i in collinear_map:
        collinear_map[i] = sorted(set(collinear_map[i]))

    return collinear_map, pairs


def quantify_bootstrap_uncertainty(
    refined_fit: RefinedFitResult,
    reference: CosmicReferenceMatrix,
    config: Optional[Dict[str, Any]] = None,
    n_resamples_override: Optional[int] = None,
    seed_override: Optional[int] = None,
) -> BootstrapSummary:
    """Estimate signature CIs, stability, collinearity, and sample quality status via bootstrap."""
    cfg = dict(config or {})
    fit_cfg = cfg.get("fitting", {})
    boot_cfg = cfg.get("bootstrap", {})
    fam_key = "sbs96" if reference.mutation_family == "SBS96" else "id83"
    fam_cfg = fit_cfg.get(fam_key, {})

    n_resamples = int(
        n_resamples_override
        if n_resamples_override is not None
        else boot_cfg.get("n_resamples", 100)
    )
    conf_level = float(boot_cfg.get("confidence_level", 0.95))
    seed = int(seed_override if seed_override is not None else boot_cfg.get("seed", fit_cfg.get("seed", 42)))
    det_thresh = float(boot_cfg.get("stability_detection_threshold", 0.02))
    min_stab_supported = float(boot_cfg.get("min_stability_supported", 0.60))

    min_insuff = int(fam_cfg.get("min_mutations_insufficient", 20 if fam_key == "sbs96" else 10))
    min_supp = int(fam_cfg.get("min_mutations_supported", 50 if fam_key == "sbs96" else 25))
    min_recon_cos = float(fam_cfg.get("min_reconstruction_cosine", 0.80 if fam_key == "sbs96" else 0.75))
    collinear_cos_thr = float(fam_cfg.get("collinearity_cosine_threshold", 0.85))

    y = refined_fit.counts_vector
    total_muts = refined_fit.total_mutations
    sigs = reference.signature_names
    n_sigs = len(sigs)
    warnings: List[str] = []

    assumptions = [
        f"Multinomial bootstrap resampling ({n_resamples} resamples, seed={seed}) assumes observed channel counts represent independent mutations.",
        "Bootstrap confidence intervals reflect sampling variance conditional on fixed COSMIC v3.6 reference profiles.",
        "High spectrum-reconstruction cosine similarity alone does not guarantee unique exposure recovery in collinear signature neighborhoods.",
    ]

    if total_muts == 0 or y.sum() <= 0:
        warnings.append(
            f"{reference.mutation_family} has 0 mutations; signature exposures cannot be estimated (status='insufficient')."
        )
        exposures = [
            SignatureExposure(
                signature_id=sig_id,
                estimated_mutations=0.0,
                relative_exposure=0.0,
                ci_lower=None,
                ci_upper=None,
                bootstrap_stability=None,
                interpretation_status="insufficient",
                reference_version=reference.cosmic_version,
                is_potential_artifact=sig_id in COSMIC_V36_ARTIFACT_SIGNATURES,
            )
            for sig_id in sigs
        ]
        return BootstrapSummary(
            mutation_family=reference.mutation_family,
            n_resamples=0,
            confidence_level=conf_level,
            family_status="insufficient",
            exposures=exposures,
            collinear_pairs=[],
            artifact_signatures_detected=[],
            quality_warnings=warnings,
            assumptions=assumptions,
        )

    # Check invalid numerical state
    if (
        not np.isfinite(refined_fit.relative_exposures).all()
        or refined_fit.cosine_similarity is None
    ):
        warnings.append(f"{reference.mutation_family} decomposition produced invalid numerical metrics.")
        exposures = [
            SignatureExposure(
                signature_id=sig_id,
                estimated_mutations=0.0,
                relative_exposure=0.0,
                ci_lower=None,
                ci_upper=None,
                bootstrap_stability=None,
                interpretation_status="invalid",
                reference_version=reference.cosmic_version,
                is_potential_artifact=sig_id in COSMIC_V36_ARTIFACT_SIGNATURES,
            )
            for sig_id in sigs
        ]
        return BootstrapSummary(
            mutation_family=reference.mutation_family,
            n_resamples=0,
            confidence_level=conf_level,
            family_status="invalid",
            exposures=exposures,
            collinear_pairs=[],
            artifact_signatures_detected=[],
            quality_warnings=warnings,
            assumptions=assumptions,
        )

    # Multinomial bootstrap resampling
    probs = y / float(y.sum())
    rng = np.random.default_rng(seed)
    boot_exposures = np.zeros((max(n_resamples, 1), n_sigs), dtype=np.float64)

    for b in range(n_resamples):
        y_boot = rng.multinomial(total_muts, probs).astype(np.float64)
        nnls_b = fit_nnls(y_boot, reference)
        ref_b = refine_multinomial_mle(nnls_b, reference, config=cfg)
        boot_exposures[b, :] = ref_b.relative_exposures

    alpha = (1.0 - conf_level) / 2.0
    if n_resamples > 0:
        ci_low = np.quantile(boot_exposures, alpha, axis=0)
        ci_high = np.quantile(boot_exposures, 1.0 - alpha, axis=0)
        stability = np.mean(boot_exposures >= det_thresh, axis=0)
    else:
        ci_low = refined_fit.relative_exposures.copy()
        ci_high = refined_fit.relative_exposures.copy()
        stability = (refined_fit.relative_exposures >= det_thresh).astype(np.float64)

    active_indices = [
        i for i, val in enumerate(refined_fit.relative_exposures) if val >= det_thresh
    ]
    collinear_map, collinear_pairs = _detect_collinear_pairs(
        reference=reference,
        active_indices=active_indices,
        boot_matrix=boot_exposures,
        cosine_threshold=collinear_cos_thr,
    )

    # Determine overall family status without relying solely on cosine similarity
    recon_cos = refined_fit.cosine_similarity or 0.0
    if total_muts < min_insuff:
        family_status = "insufficient"
        warnings.append(
            f"{reference.mutation_family} mutation count ({total_muts}) is below minimum threshold ({min_insuff}); exposures marked 'insufficient'."
        )
    elif recon_cos < min_recon_cos:
        family_status = "conditional"
        warnings.append(
            f"{reference.mutation_family} reconstruction cosine similarity ({recon_cos:.3f}) is below threshold ({min_recon_cos:.2f}); decomposition marked 'conditional'."
        )
    elif total_muts < min_supp:
        family_status = "conditional"
        warnings.append(
            f"{reference.mutation_family} mutation burden ({total_muts}) is low (< {min_supp}); estimates are conditional with wide uncertainty."
        )
    else:
        family_status = "supported"

    # Check stability of major signatures (>= 0.10)
    major_unstable = [
        sigs[i]
        for i in active_indices
        if refined_fit.relative_exposures[i] >= 0.10 and stability[i] < min_stab_supported
    ]
    if major_unstable:
        if family_status == "supported":
            family_status = "conditional"
        warnings.append(
            f"Unstable {reference.mutation_family} decomposition: major signature(s) {major_unstable} had bootstrap stability < {min_stab_supported:.2f}."
        )

    # Check wide 95% bootstrap CIs on major signatures (>= 0.15) to avoid false certainty
    wide_ci_sigs = [
        sigs[i]
        for i in active_indices
        if refined_fit.relative_exposures[i] >= 0.15
        and float(ci_high[i] - ci_low[i]) >= 0.60
    ]
    if wide_ci_sigs:
        if family_status == "supported":
            family_status = "conditional"
        warnings.append(
            f"Wide bootstrap 95% CI (>=0.60) in {reference.mutation_family} for major signature(s) {wide_ci_sigs}; uncertainty remains high."
        )

    if collinear_pairs:
        pair_strs = [f"{a}~{b} (cos={c:.2f})" for a, b, c in collinear_pairs[:5]]
        warnings.append(
            f"Potential collinearity detected in {reference.mutation_family}: {', '.join(pair_strs)}."
        )

    if refined_fit.fallback_used:
        if family_status == "supported":
            family_status = "conditional"
        warnings.append(
            f"Stage 2 multinomial refinement fell back to Stage 1 NNLS weights for {reference.mutation_family}."
        )

    artifacts_detected = [
        sigs[i]
        for i in active_indices
        if sigs[i] in COSMIC_V36_ARTIFACT_SIGNATURES
    ]
    if artifacts_detected:
        warnings.append(
            f"Potential sequencing artifact signature(s) detected in {reference.mutation_family}: {artifacts_detected}."
        )

    # Build per-signature exposure objects, clearly distinguishing absent vs insufficient
    exposures: List[SignatureExposure] = []
    for i, sig_id in enumerate(sigs):
        rel = float(refined_fit.relative_exposures[i])
        muts = float(refined_fit.estimated_mutations[i])
        stab = float(stability[i])
        lo = float(ci_low[i])
        hi = float(ci_high[i])
        col_list = collinear_map.get(i, [])
        is_art = sig_id in COSMIC_V36_ARTIFACT_SIGNATURES

        if family_status == "insufficient":
            sig_status = "insufficient"
        elif rel < 1e-4 and stab < 0.05:
            sig_status = "absent"
        elif family_status == "supported" and rel >= det_thresh and stab >= min_stab_supported and not col_list:
            sig_status = "supported"
        else:
            sig_status = "conditional"

        exposures.append(
            SignatureExposure(
                signature_id=sig_id,
                estimated_mutations=round(muts, 4),
                relative_exposure=round(rel, 6),
                ci_lower=round(lo, 6),
                ci_upper=round(hi, 6),
                bootstrap_stability=round(stab, 4),
                interpretation_status=sig_status,
                reference_version=reference.cosmic_version,
                is_potential_artifact=is_art,
                collinear_with=col_list,
            )
        )

    return BootstrapSummary(
        mutation_family=reference.mutation_family,
        n_resamples=n_resamples,
        confidence_level=conf_level,
        family_status=family_status,
        exposures=exposures,
        collinear_pairs=collinear_pairs,
        artifact_signatures_detected=artifacts_detected,
        quality_warnings=warnings,
        assumptions=assumptions,
    )
