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

    vaf_m1_clonal = float(expected_vaf_for_ccf(1.0, purity=purity, total_cn=tot_cn, multiplicity=1))
    se_m1_clonal = math.sqrt(max(1e-8, vaf_m1_clonal * (1.0 - vaf_m1_clonal)) / max(1, n_tot))
    z_excess_m1 = (float(k_alt) - float(n_tot) * vaf_m1_clonal) / max(1e-6, float(n_tot) * se_m1_clonal)

    mult_results: List[Tuple[int, float, float, np.ndarray, float]] = []
    for m in cand_multiplicities:
        probs = expected_vaf_for_ccf(grid, purity=purity, total_cn=tot_cn, multiplicity=m)
        ll_grid = _log_binom_pmf(k_alt, n_tot, probs)
        max_ll = float(np.max(ll_grid))
        log_unif_marg = max_ll + float(np.log(np.mean(np.exp(ll_grid - max_ll))))
        ll_clonal = float(ll_grid[-1])
        # Combine realistic clonal mass at CCF=1.0 (0.40) + subclonal continuum (0.60)
        raw_log_marg = float(np.logaddexp(math.log(0.40) + ll_clonal, math.log(0.60) + log_unif_marg))
        ccf_map_m = float(grid[int(np.argmax(ll_grid))])

        # Biological parsimony prior against unparsimonious subclonal multi-copy hits (m >= 2 with CCF < clonal)
        if m == 1:
            parsimony_prior = 0.0
        elif ccf_map_m >= clonal_thresh:
            parsimony_prior = -0.25 * float(m - 1)
        elif z_excess_m1 <= 2.33:
            # Observed VAF is statistically consistent with clonal m=1; avoid inventing subclonal m>=2 double-hit
            parsimony_prior = -4.5 * float(m - 1)
        else:
            parsimony_prior = -1.5 * float(m - 1)

        post = np.exp(ll_grid - max_ll)
        post /= float(np.sum(post))
        mult_results.append((m, raw_log_marg + parsimony_prior, raw_log_marg, post, ccf_map_m))

    mult_results.sort(key=lambda t: (-t[1], t[0]))
    best_m, best_score, best_raw_lml, best_post, best_map = mult_results[0]
    mult_ambig = False
    if len(mult_results) > 1:
        # Compare raw marginal likelihoods across top alternatives to report genuine multiplicity ambiguity honestly
        raw_sorted = sorted(mult_results, key=lambda t: (-t[2], t[0]))
        if (raw_sorted[0][2] - raw_sorted[1][2]) <= mult_delta_ll or (max_m >= 2 and obs_vaf is not None and obs_vaf >= vaf_m1_clonal * 0.85):
            mult_ambig = True
        # If raw evidence overwhelmingly favors clonal m>=2 (exceeds clonal m=1 by >2.5 SD), prefer m>=2
        if best_m == 1 and z_excess_m1 > 2.50:
            clonal_alt = [t for t in mult_results if t[0] >= 2 and t[4] >= clonal_thresh]
            if clonal_alt:
                best_m, best_score, best_raw_lml, best_post, best_map = clonal_alt[0]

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
