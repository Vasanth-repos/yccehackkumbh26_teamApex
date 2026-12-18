"""Exact Binomial CCF posterior inference, multiplicity resolution, and anti-trap safeguards."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.special import gammaln

from src.clones.copy_number import SamplePurityPloidy, resolve_variant_copy_number
from src.schemas.clone_results import VariantCCFRecord
from src.schemas.variants import NormalizedVariant


def expected_vaf_for_ccf(
    ccf: np.ndarray | float,
    purity: float,
    total_cn: float,
    multiplicity: int,
) -> np.ndarray | float:
    """Compute exact expected somatic VAF given purity, total CN, and mutation multiplicity."""
    denom = float(purity) * float(total_cn) + 2.0 * (1.0 - float(purity))
    if denom <= 0.0:
        return 0.0
    factor = (float(purity) * float(multiplicity)) / denom
    if isinstance(ccf, np.ndarray):
        return np.clip(ccf * factor, 1e-9, 1.0 - 1e-9)
    return float(min(1.0 - 1e-9, max(1e-9, ccf * factor)))


def _log_binom_pmf(k: int, n: int, p: np.ndarray) -> np.ndarray:
    """Stable vectorized log Binomial PMF across a CCF grid."""
    p_safe = np.clip(p, 1e-9, 1.0 - 1e-9)
    log_c = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return log_c + k * np.log(p_safe) + (n - k) * np.log(1.0 - p_safe)


def infer_variant_ccf(
    variant: NormalizedVariant,
    purity_info: SamplePurityPloidy,
    segments: Dict[str, Any],
    ccf_cfg: Dict[str, Any],
) -> VariantCCFRecord:
    """Infer posterior CCF distribution, multiplicity, credible interval, and timing class.

    Mitigates Trap 1 (VAF != CCF), Trap 2 (missing purity/CN never silently treated as certain),
    and Trap 3 (WGD / LOH multiplicity ambiguity).
    """
    purity = purity_info.purity
    maj_cn, min_cn, cn_source = resolve_variant_copy_number(
        variant=variant,
        segments=segments,
        sample_ploidy=purity_info.ploidy,
        wgd_detected=purity_info.wgd_detected,
    )
    tot_cn = max(1.0, maj_cn + min_cn)

    # Resolve read counts robustly
    k_alt = variant.alt_read_count
    n_tot = variant.total_depth
    if (k_alt is None or n_tot is None) and variant.ref_read_count is not None and k_alt is not None:
        n_tot = variant.ref_read_count + k_alt
    obs_vaf = variant.vaf
    if obs_vaf is None and k_alt is not None and n_tot and n_tot > 0:
        obs_vaf = round(k_alt / n_tot, 6)

    min_depth = int(ccf_cfg.get("min_depth_for_ccf", 10))
    clonal_thresh = float(ccf_cfg.get("clonal_ccf_threshold", 0.85))
    clonal_prob_thresh = float(ccf_cfg.get("clonal_prob_threshold", 0.70))
    mult_delta_ll = float(ccf_cfg.get("multiplicity_ambiguity_delta_ll", 2.0))
    grid_pts = int(ccf_cfg.get("grid_points", 101))

    # Abstain cleanly if tumor purity OR read counts are missing (never fabricate VAF -> CCF!)
    if purity is None:
        return VariantCCFRecord(
            normalized_variant_id=variant.normalized_variant_id,
            sample_id=variant.sample_id,
            chromosome=variant.chromosome,
            start_position=variant.start_position,
            gene_symbol=variant.gene_symbol,
            variant_classification=variant.variant_classification,
            ref_read_count=variant.ref_read_count,
            alt_read_count=k_alt,
            total_depth=n_tot,
            observed_vaf=obs_vaf,
            tumor_purity_used=None,
            major_copy_number=maj_cn,
            minor_copy_number=min_cn,
            total_copy_number=tot_cn,
            copy_number_source=cn_source,
            estimated_multiplicity=1,
            multiplicity_ambiguous=False,
            ccf_point_estimate=None,
            ccf_map_estimate=None,
            ccf_ci_lower=None,
            ccf_ci_upper=None,
            clonal_probability=None,
            timing_class="indeterminate",
            assigned_clone_id=None,
            assignment_probability=None,
            ccf_status="unavailable_missing_purity",
            qc_flags=list(variant.qc_flags),
        )

    if k_alt is None or n_tot is None or n_tot <= 0:
        return VariantCCFRecord(
            normalized_variant_id=variant.normalized_variant_id,
            sample_id=variant.sample_id,
            chromosome=variant.chromosome,
            start_position=variant.start_position,
            gene_symbol=variant.gene_symbol,
            variant_classification=variant.variant_classification,
            ref_read_count=variant.ref_read_count,
            alt_read_count=k_alt,
            total_depth=n_tot,
            observed_vaf=obs_vaf,
            tumor_purity_used=purity,
            major_copy_number=maj_cn,
            minor_copy_number=min_cn,
            total_copy_number=tot_cn,
            copy_number_source=cn_source,
            estimated_multiplicity=1,
            multiplicity_ambiguous=False,
            ccf_point_estimate=None,
            ccf_map_estimate=None,
            ccf_ci_lower=None,
            ccf_ci_upper=None,
            clonal_probability=None,
            timing_class="indeterminate",
            assigned_clone_id=None,
            assignment_probability=None,
            ccf_status="unavailable_missing_counts",
            qc_flags=list(variant.qc_flags),
        )

    grid = np.linspace(0.01, 1.0, grid_pts, dtype=np.float64)
    max_m = max(1, int(math.floor(max(1.0, maj_cn) + 1e-6)))
    # In diploid balanced regions (1+1), multiplicity is 1; in amplified/WGD regions, consider m=1..maj_cn
    cand_multiplicities = list(range(1, max_m + 1))

    mult_results: List[Tuple[int, float, np.ndarray, float]] = []
    for m in cand_multiplicities:
        probs = expected_vaf_for_ccf(grid, purity=purity, total_cn=tot_cn, multiplicity=m)
        ll_grid = _log_binom_pmf(k_alt, n_tot, probs)
        max_ll = float(np.max(ll_grid))
        # Log marginal likelihood (uniform prior over grid)
        log_marg = max_ll + float(np.log(np.mean(np.exp(ll_grid - max_ll))))
        post = np.exp(ll_grid - max_ll)
        post /= float(np.sum(post))
        mult_results.append((m, log_marg, post, float(grid[int(np.argmax(ll_grid))])))

    # Pick MAP multiplicity, favoring clonal-compatible multiplicity if WGD/CN gain explains CCF~1.0
    mult_results.sort(key=lambda t: (-t[1], t[0]))
    best_m, best_lml, best_post, best_map = mult_results[0]
    mult_ambig = False
    if len(mult_results) > 1:
        second_m, second_lml, second_post, _ = mult_results[1]
        if (best_lml - second_lml) <= mult_delta_ll:
            mult_ambig = True
            # If the two multiplicities are close and m > 1 puts CCF near clonal (1.0) while m=1 exceeds VAF bound
            # or matches known WGD, report ambiguity honestly!
            if best_m == 1 and second_m >= 2:
                # Check raw expected clonal VAF at m=1 vs observed VAF
                vaf_m1_clonal = float(expected_vaf_for_ccf(1.0, purity=purity, total_cn=tot_cn, multiplicity=1))
                if obs_vaf is not None and obs_vaf > vaf_m1_clonal * 1.15:
                    best_m, best_lml, best_post, best_map = second_m, second_lml, second_post, mult_results[1][3]

    ccf_mean = float(np.sum(grid * best_post))
    cdf = np.cumsum(best_post)
    ci_lo = float(grid[int(np.searchsorted(cdf, 0.025))])
    ci_hi = float(grid[min(len(grid) - 1, int(np.searchsorted(cdf, 0.975)))])
    clonal_prob = float(np.sum(best_post[grid >= clonal_thresh]))

    # Timing classification grounded in purity + allele-specific copy state
    is_low_depth = n_tot < min_depth
    assumed_cn = cn_source.startswith("assumed_")
    if is_low_depth and (ci_hi - ci_lo) > 0.55:
        timing_cls = "indeterminate"
    elif clonal_prob >= clonal_prob_thresh or ccf_mean >= clonal_thresh:
        if maj_cn >= 2.0 and best_m >= 2:
            timing_cls = "early_clonal_pre_cn_gain_or_wgd"
        elif maj_cn >= 2.0 and best_m == 1 and (purity_info.wgd_detected or tot_cn >= 3.0):
            timing_cls = "late_clonal_post_cn_gain_or_wgd"
        else:
            timing_cls = "clonal"
    else:
        timing_cls = "subclonal"

    if is_low_depth:
        status = "conditional_low_depth"
    elif assumed_cn:
        status = "conditional_assumed_cn"
    else:
        status = "estimated"

    return VariantCCFRecord(
        normalized_variant_id=variant.normalized_variant_id,
        sample_id=variant.sample_id,
        chromosome=variant.chromosome,
        start_position=variant.start_position,
        gene_symbol=variant.gene_symbol,
        variant_classification=variant.variant_classification,
        ref_read_count=variant.ref_read_count,
        alt_read_count=k_alt,
        total_depth=n_tot,
        observed_vaf=obs_vaf,
        tumor_purity_used=purity,
        major_copy_number=maj_cn,
        minor_copy_number=min_cn,
        total_copy_number=tot_cn,
        copy_number_source=cn_source,
        estimated_multiplicity=best_m,
        multiplicity_ambiguous=mult_ambig,
        ccf_point_estimate=round(ccf_mean, 4),
        ccf_map_estimate=round(best_map, 4),
        ccf_ci_lower=round(ci_lo, 4),
        ccf_ci_upper=round(ci_hi, 4),
        clonal_probability=round(clonal_prob, 4),
        timing_class=timing_cls,
        assigned_clone_id=None,
        assignment_probability=None,
        ccf_status=status,
        qc_flags=list(variant.qc_flags),
    )
