"""Exact Binomial mixture subclonal clustering with low-depth & WGD trap guards."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logsumexp

from src.schemas.clone_results import SubclonalCluster, VariantCCFRecord

_HIGH_CONSEQUENCE_TERMS = {
    "nonsense_mutation",
    "stop_gained",
    "frame_shift_del",
    "frame_shift_ins",
    "frameshift_variant",
    "splice_site",
    "splice_donor_variant",
    "splice_acceptor_variant",
}


@dataclass
class ClusteringOutput:
    """Result of Binomial EM mixture clustering and anti-trap post-filtering."""

    clones: List[SubclonalCluster]
    diagnostics: Dict[str, Any]
    trap_mitigations: List[str]


def _fit_binomial_em(
    k_arr: np.ndarray,
    n_arr: np.ndarray,
    phi_arr: np.ndarray,
    n_clusters: int,
    init_centers: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit 1D CCF mixture model directly on Binomial read counts ``(k_i, n_i)``.

    Observation probability for variant i in cluster g with CCF c_g is ``p_ig = clip(phi_i * c_g, 1e-6, 1-1e-6)``.
    Returns ``(centers, weights, resp, log_likelihood, bic)``.
    """
    m_vars = len(k_arr)
    g = int(n_clusters)
    centers = np.clip(np.asarray(init_centers, dtype=np.float64), 0.02, 1.0)
    weights = np.full(g, 1.0 / g, dtype=np.float64)
    log_c = gammaln(n_arr + 1) - gammaln(k_arr + 1) - gammaln(n_arr - k_arr + 1)

    prev_ll = -np.inf
    resp = np.full((m_vars, g), 1.0 / g, dtype=np.float64)

    for _ in range(max_iter):
        # E-step: (M, G) log likelihood matrix
        p_mat = np.clip(phi_arr[:, None] * centers[None, :], 1e-6, 1.0 - 1e-6)
        log_p = (
            log_c[:, None]
            + k_arr[:, None] * np.log(p_mat)
            + (n_arr - k_arr)[:, None] * np.log(1.0 - p_mat)
            + np.log(np.maximum(weights, 1e-12))[None, :]
        )
        log_norm = logsumexp(log_p, axis=1, keepdims=True)
        ll = float(np.sum(log_norm))
        resp = np.exp(log_p - log_norm)

        # M-step
        nk = np.sum(resp, axis=0)
        weights = np.maximum(nk / float(m_vars), 1e-6)
        weights /= float(np.sum(weights))

        new_centers = centers.copy()
        for j in range(g):
            r_j = resp[:, j]
            if float(np.sum(r_j)) <= 1e-6:
                continue

            def _neg_q(c: float, r_vec: np.ndarray = r_j) -> float:
                pv = np.clip(phi_arr * c, 1e-6, 1.0 - 1e-6)
                return -float(np.sum(r_vec * (k_arr * np.log(pv) + (n_arr - k_arr) * np.log(1.0 - pv))))

            opt = minimize_scalar(_neg_q, bounds=(0.02, 1.0), method="bounded")
            new_centers[j] = float(opt.x) if opt.success else centers[j]

        centers = new_centers
        if abs(ll - prev_ll) <= tol:
            break
        prev_ll = ll

    # BIC with (2G - 1) free parameters: G centers + (G - 1) weights
    n_params = max(1, 2 * g - 1)
    bic = -2.0 * prev_ll + n_params * float(np.log(max(2, m_vars)))
    return centers, weights, resp, prev_ll, bic


def _init_centers_for_k(ccf_vals: np.ndarray, k: int) -> np.ndarray:
    if k == 1:
        return np.array([min(1.0, float(np.median(ccf_vals)))], dtype=np.float64)
    lo = max(0.03, float(np.min(ccf_vals)))
    hi = min(1.0, float(np.max(ccf_vals)))
    if hi - lo < 1e-4:
        return np.array([hi], dtype=np.float64)
    # 1D evenly spaced centroids refined with deterministic Lloyd K-means steps so small subclonal tails aren't skipped by quantiles
    centers = np.linspace(lo, hi, k, dtype=np.float64)
    for _ in range(10):
        dists = np.abs(ccf_vals[:, None] - centers[None, :])
        assign = np.argmin(dists, axis=1)
        updated = []
        for j in range(k):
            pts = ccf_vals[assign == j]
            updated.append(float(np.mean(pts)) if pts.size > 0 else float(centers[j]))
        centers = np.asarray(updated, dtype=np.float64)
    if np.max(ccf_vals) >= 0.80:
        centers[-1] = min(1.0, max(0.95, float(centers[-1])))
    return np.sort(np.unique(np.clip(centers, 0.03, 1.0)))


def _cluster_ci_bounds(
    k_sub: np.ndarray,
    n_sub: np.ndarray,
    phi_sub: np.ndarray,
    center: float,
) -> Tuple[float, float]:
    """Compute Fisher/grid 95% credible interval for a cluster's shared CCF."""
    grid = np.linspace(0.01, 1.0, 201, dtype=np.float64)
    p_mat = np.clip(phi_sub[:, None] * grid[None, :], 1e-6, 1.0 - 1e-6)
    ll = np.sum(k_sub[:, None] * np.log(p_mat) + (n_sub - k_sub)[:, None] * np.log(1.0 - p_mat), axis=0)
    ll -= float(np.max(ll))
    post = np.exp(ll)
    post /= float(np.sum(post))
    cdf = np.cumsum(post)
    lo = float(grid[int(np.searchsorted(cdf, 0.025))])
    hi = float(grid[min(len(grid) - 1, int(np.searchsorted(cdf, 0.975)))])
    lo = min(lo, center)
    hi = max(hi, center)
    return round(lo, 4), round(hi, 4)


def cluster_subclones_from_ccfs(
    variant_ccfs: List[VariantCCFRecord],
    clustering_cfg: Dict[str, Any],
    clonal_ccf_threshold: float = 0.85,
) -> ClusteringOutput:
    """Cluster evaluable variants into Trunk & Subclonal Branches via Binomial EM + BIC."""
    evaluable_idx = [
        i for i, vr in enumerate(variant_ccfs)
        if vr.ccf_point_estimate is not None
        and vr.alt_read_count is not None
        and vr.total_depth is not None
        and vr.total_depth > 0
        and vr.tumor_purity_used is not None
    ]
    traps_applied: List[str] = [
        "Binomial EM directly on observed (alt_count, depth) rather than noisy VAF histograms",
    ]

    if not evaluable_idx:
        return ClusteringOutput(
            clones=[],
            diagnostics={"evaluable_variants": 0, "selected_k": 0, "bic_trace": []},
            trap_mitigations=traps_applied,
        )

    k_arr = np.array([int(variant_ccfs[i].alt_read_count) for i in evaluable_idx], dtype=np.float64)
    n_arr = np.array([int(variant_ccfs[i].total_depth) for i in evaluable_idx], dtype=np.float64)
    phi_arr = np.array(
        [
            (
                float(variant_ccfs[i].tumor_purity_used) * float(variant_ccfs[i].estimated_multiplicity)
            )
            / max(
                1e-6,
                float(variant_ccfs[i].tumor_purity_used) * float(variant_ccfs[i].total_copy_number)
                + 2.0 * (1.0 - float(variant_ccfs[i].tumor_purity_used)),
            )
            for i in evaluable_idx
        ],
        dtype=np.float64,
    )
    ccf_vals = np.array([float(variant_ccfs[i].ccf_point_estimate) for i in evaluable_idx], dtype=np.float64)

    max_clones = min(int(clustering_cfg.get("max_clones", 6)), max(1, len(evaluable_idx) // 2))
    bic_thresh = float(clustering_cfg.get("bic_improvement_threshold", 6.0))
    min_sep = float(clustering_cfg.get("min_cluster_ccf_separation", 0.12))
    min_sub_vars = int(clustering_cfg.get("min_variants_per_subclone", 2))
    tail_ccf = float(clustering_cfg.get("neutral_tail_max_ccf", 0.22))
    max_iter = int(clustering_cfg.get("em_max_iter", 100))
    em_tol = float(clustering_cfg.get("em_tol", 1e-5))

    best_k = 1
    best_fit = None
    bic_trace: List[Dict[str, float]] = []

    for g in range(1, max_clones + 1):
        init_c = _init_centers_for_k(ccf_vals, g)
        if len(init_c) < g:
            break
        fit = _fit_binomial_em(k_arr, n_arr, phi_arr, g, init_c, max_iter=max_iter, tol=em_tol)
        bic_trace.append({"k": float(g), "log_likelihood": round(fit[3], 4), "bic": round(fit[4], 4)})

        if best_fit is None:
            best_fit = fit
            best_k = g
            continue

        # Validate BIC improvement + anti-noise checks (min separation & min variant support)
        bic_gain = best_fit[4] - fit[4]
        centers_sorted = np.sort(fit[0])
        min_gap = float(np.min(np.diff(centers_sorted))) if g > 1 else 1.0
        hard_assign = np.argmax(fit[2], axis=1)
        counts_per_c = [int(np.sum(hard_assign == j)) for j in range(g)]
        min_cnt = min(counts_per_c) if counts_per_c else 0

        if bic_gain >= bic_thresh and min_gap >= min_sep and min_cnt >= min_sub_vars:
            best_fit = fit
            best_k = g
        elif g == 2 and bic_gain < bic_thresh:
            traps_applied.append(
                f"Low-depth/noise over-splitting guard blocked k=2 split (BIC gain {bic_gain:.2f} < {bic_thresh:.1f})"
            )

    centers, weights, resp, _, _ = best_fit  # type: ignore[misc]
    hard_assign = np.argmax(resp, axis=1)

    # Anti-trap merge: collapse tiny/overlapping subclusters into closest neighbor
    active_ids = sorted(set(hard_assign.tolist()))
    if len(active_ids) > 1:
        # Merge clonal peaks (>= clonal_ccf_threshold or >= 0.90) together so trunk isn't artificially split
        clonal_clusters = [j for j in active_ids if centers[j] >= clonal_ccf_threshold]
        if len(clonal_clusters) > 1:
            keep = max(clonal_clusters, key=lambda j: centers[j])
            for j in clonal_clusters:
                if j != keep:
                    hard_assign[hard_assign == j] = keep
            traps_applied.append("Merged multiple near-clonal peaks (>=0.85 CCF) into unified MRCA trunk")

        # Re-check close peaks or undersupported singleton noise
        changed = True
        while changed and len(set(hard_assign.tolist())) > 1:
            changed = False
            cur_ids = sorted(set(hard_assign.tolist()))
            cur_centers = {j: float(np.mean(ccf_vals[hard_assign == j])) for j in cur_ids}
            # Merge nearest pair if separation < min_sep or count < min_sub_vars
            for j in cur_ids:
                cnt_j = int(np.sum(hard_assign == j))
                if cnt_j < min_sub_vars and len(cur_ids) > 1:
                    partner = min((o for o in cur_ids if o != j), key=lambda o: abs(cur_centers[o] - cur_centers[j]))
                    hard_assign[hard_assign == j] = partner
                    changed = True
                    traps_applied.append(f"Collapsed singleton/noise cluster (<{min_sub_vars} variants) into nearest clone")
                    break
            if changed:
                continue
            sorted_ids = sorted(cur_ids, key=lambda j: cur_centers[j])
            for a, b in zip(sorted_ids, sorted_ids[1:]):
                if abs(cur_centers[b] - cur_centers[a]) < min_sep:
                    cnt_a = int(np.sum(hard_assign == a))
                    cnt_b = int(np.sum(hard_assign == b))
                    keep, drop = (b, a) if (cur_centers[b] >= clonal_ccf_threshold or cnt_b >= cnt_a) else (a, b)
                    hard_assign[hard_assign == drop] = keep
                    changed = True
                    traps_applied.append(f"Merged subclonal peaks closer than min separation ({min_sep:.2f})")
                    break

    # Final ordered clone list descending by fitted Binomial MLE CCF (Trunk first!)
    final_ids = sorted(set(hard_assign.tolist()))
    clone_stats: List[Tuple[int, float, float, float, np.ndarray]] = []
    for raw_j in final_ids:
        mask = hard_assign == raw_j
        k_s, n_s, phi_s = k_arr[mask], n_arr[mask], phi_arr[mask]

        def _neg_c(c: float, kv: np.ndarray = k_s, nv: np.ndarray = n_s, pv_s: np.ndarray = phi_s) -> float:
            pv = np.clip(pv_s * c, 1e-6, 1.0 - 1e-6)
            return -float(np.sum(kv * np.log(pv) + (nv - kv) * np.log(1.0 - pv)))

        opt = minimize_scalar(_neg_c, bounds=(0.01, 1.0), method="bounded")
        c_hat = float(opt.x) if opt.success else float(np.mean(ccf_vals[mask]))
        ci_lo, ci_hi = _cluster_ci_bounds(k_s, n_s, phi_s, c_hat)
        clone_stats.append((raw_j, c_hat, ci_lo, ci_hi, mask))

    clone_stats.sort(key=lambda t: (-t[1], -int(np.sum(t[4]))))

    clones: List[SubclonalCluster] = []
    m_total = len(evaluable_idx)
    raw_to_clone_id: Dict[int, str] = {}

    for order_idx, (raw_j, c_hat, ci_lo, ci_hi, mask) in enumerate(clone_stats):
        is_trunk = (order_idx == 0) and (c_hat >= 0.80 or ci_hi >= 0.90)
        clone_id = "C0_TRUNK" if is_trunk else f"C{order_idx}_BRANCH"
        clone_label = (
            f"Trunk / MRCA (CCF {c_hat:.2f})" if is_trunk else f"Branch {order_idx} (CCF {c_hat:.2f})"
        )
        raw_to_clone_id[raw_j] = clone_id

        member_pos = np.where(mask)[0]
        member_records = [variant_ccfs[evaluable_idx[p]] for p in member_pos]
        genes = sorted({r.gene_symbol for r in member_records if r.gene_symbol})
        vids = [r.normalized_variant_id for r in member_records]
        mean_dp = float(np.mean([r.total_depth for r in member_records if r.total_depth is not None]))

        has_high_impact = any(
            (r.variant_classification or "").strip().lower() in _HIGH_CONSEQUENCE_TERMS
            for r in member_records
        )
        is_neutral_tail = bool((not is_trunk) and c_hat <= tail_ccf and (not has_high_impact))
        notes: List[str] = []
        if is_neutral_tail:
            notes.append(
                "Low-CCF tail without clear truncating driver enrichment; may represent neutral evolutionary tail or subclonal drift."
            )
        if mean_dp < 25.0:
            notes.append(f"Moderate/low mean read depth ({mean_dp:.1f}x) widens clonal CCF uncertainty.")

        timing_summary = (
            "Clonal Truncal MRCA (shared across tumor cells)"
            if is_trunk
            else ("Low-CCF / Putative Neutral Tail" if is_neutral_tail else "Subclonal Branch Expansion")
        )

        # Update per-variant clone assignment & posterior probability
        for p in member_pos:
            vi = evaluable_idx[p]
            variant_ccfs[vi].assigned_clone_id = clone_id
            variant_ccfs[vi].assignment_probability = round(float(resp[p, raw_j]), 4)

        clones.append(
            SubclonalCluster(
                clone_id=clone_id,
                clone_label=clone_label,
                is_trunk=is_trunk,
                mean_ccf=round(c_hat, 4),
                ccf_ci_lower=ci_lo,
                ccf_ci_upper=ci_hi,
                mixture_weight=round(len(member_pos) / float(m_total), 4),
                mutation_count=len(member_pos),
                mean_read_depth=round(mean_dp, 2),
                is_low_vaf_or_neutral_tail=is_neutral_tail,
                timing_summary=timing_summary,
                variant_ids=vids,
                genes=genes,
                notes=notes,
            )
        )

    return ClusteringOutput(
        clones=clones,
        diagnostics={
            "evaluable_variants": m_total,
            "bic_selected_k": best_k,
            "final_clone_count": len(clones),
            "bic_trace": bic_trace,
        },
        trap_mitigations=traps_applied,
    )
