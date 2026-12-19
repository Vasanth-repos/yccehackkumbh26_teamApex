"""Stage 2: Constrained Multinomial Maximum-Likelihood Refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from src.signatures.cosmic_loader import CosmicReferenceMatrix
from src.signatures.nnls_fitter import NnlsFitResult


@dataclass
class RefinedFitResult:
    """Result of Stage 2 Multinomial MLE / KL-divergence refinement."""

    mutation_family: str
    signature_names: Tuple[str, ...]
    counts_vector: np.ndarray
    estimated_mutations: np.ndarray
    relative_exposures: np.ndarray
    reconstructed_spectrum: np.ndarray
    cosine_similarity: Optional[float]
    l1_error: Optional[float]
    l2_error: Optional[float]
    rmse: Optional[float]
    relative_l1_error: Optional[float]
    kl_divergence: Optional[float]
    converged: bool
    fallback_used: bool
    total_mutations: int


def compute_cosine_similarity(u: np.ndarray, v: np.ndarray) -> Optional[float]:
    """Compute cosine similarity between two non-negative vectors; returns None if zero norm."""
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    nu = float(np.linalg.norm(u_arr))
    nv = float(np.linalg.norm(v_arr))
    if nu <= 0.0 or nv <= 0.0:
        return None
    sim = float(np.dot(u_arr, v_arr) / (nu * nv))
    return float(np.clip(sim, 0.0, 1.0))


def _multinomial_em(
    W_sub: np.ndarray,
    y: np.ndarray,
    theta_init: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> Tuple[np.ndarray, float, bool]:
    """Monotone EM / Richardson-Lucy optimization for multinomial likelihood on simplex."""
    eps = 1e-15
    total = float(y.sum())
    nz_mask = y > 0
    p_obs = y[nz_mask] / total
    W_nz = W_sub[nz_mask, :]

    theta = np.maximum(theta_init.astype(np.float64), 0.0)
    s = float(theta.sum())
    if s <= 0.0:
        theta = np.full(W_sub.shape[1], 1.0 / W_sub.shape[1], dtype=np.float64)
    else:
        theta = theta / s

    prev_nll = np.inf
    converged = False
    for _ in range(max_iter):
        pred_nz = np.maximum(W_nz @ theta, eps)
        nll = float(-np.sum(y[nz_mask] * np.log(pred_nz)))
        if abs(prev_nll - nll) <= tol * max(1.0, abs(nll)):
            converged = True
            break
        prev_nll = nll
        ratio = p_obs / pred_nz
        theta = theta * (ratio @ W_nz)
        t_sum = float(theta.sum())
        if t_sum <= 0.0 or not np.isfinite(t_sum):
            return theta_init, float("inf"), False
        theta = theta / t_sum

    pred_nz = np.maximum(W_nz @ theta, eps)
    final_nll = float(-np.sum(y[nz_mask] * np.log(pred_nz)))
    return theta, final_nll, converged


def _slsqp_simplex_polish(
    W_sub: np.ndarray,
    y: np.ndarray,
    theta_init: np.ndarray,
    max_iter: int = 200,
) -> Tuple[np.ndarray, float, bool]:
    """SLSQP polish on the probability simplex for tight local convergence."""
    eps = 1e-12
    nz_mask = y > 0
    y_nz = y[nz_mask]
    W_nz = W_sub[nz_mask, :]
    k = W_sub.shape[1]

    def objective_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        pred = np.maximum(W_nz @ theta, eps)
        nll = float(-np.sum(y_nz * np.log(pred)))
        grad = -(y_nz / pred) @ W_nz
        return nll, grad

    bounds = [(0.0, 1.0)] * k
    constraints = {"type": "eq", "fun": lambda t: np.sum(t) - 1.0, "jac": lambda t: np.ones(k)}
    res = minimize(
        objective_and_grad,
        theta_init,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": max_iter, "ftol": 1e-10, "disp": False},
    )
    if res.success and np.isfinite(res.x).all():
        t = np.maximum(res.x, 0.0)
        ts = float(t.sum())
        if ts > 0:
            t /= ts
            pred = np.maximum(W_nz @ t, eps)
            return t, float(-np.sum(y_nz * np.log(pred))), True
    return theta_init, float("inf"), False


def _kl_divergence(y: np.ndarray, pred_probs: np.ndarray) -> float:
    eps = 1e-15
    total = float(y.sum())
    if total <= 0.0:
        return 0.0
    p = y / total
    mask = p > 0
    q = np.maximum(pred_probs[mask], eps)
    return float(np.sum(p[mask] * np.log(p[mask] / q)))


def refine_multinomial_mle(
    nnls_result: NnlsFitResult,
    reference: CosmicReferenceMatrix,
    config: Optional[Dict[str, Any]] = None,
) -> RefinedFitResult:
    """Refine Stage 1 NNLS weights via constrained multinomial MLE and BIC-LRT selection.

    Falls back cleanly to Stage 1 NNLS proportions if optimization fails or diverges.
    """
    cfg = dict(config or {})
    fit_cfg = cfg.get("fitting", {})
    fam_key = "sbs96" if reference.mutation_family == "SBS96" else "id83"
    fam_cfg = fit_cfg.get(fam_key, {})

    max_iter = int(fit_cfg.get("max_iter", 500))
    tol = float(fit_cfg.get("tolerance", 1e-9))
    min_exp_frac = float(fam_cfg.get("min_exposure_fraction", 0.02))
    lrt_bic_mult = float(fam_cfg.get("lrt_bic_multiplier", 1.5))
    min_lrt_floor = float(fam_cfg.get("lrt_min_threshold", 5.0))

    y = nnls_result.counts_vector
    total_muts = nnls_result.total_mutations
    W = reference.matrix
    sigs = reference.signature_names
    n_channels, n_sigs = W.shape

    if total_muts == 0 or y.sum() <= 0.0:
        zeros_s = np.zeros(n_sigs, dtype=np.float64)
        zeros_c = np.zeros(n_channels, dtype=np.float64)
        return RefinedFitResult(
            mutation_family=reference.mutation_family,
            signature_names=sigs,
            counts_vector=y,
            estimated_mutations=zeros_s,
            relative_exposures=zeros_s.copy(),
            reconstructed_spectrum=zeros_c,
            cosine_similarity=None,
            l1_error=0.0,
            l2_error=0.0,
            rmse=0.0,
            relative_l1_error=None,
            kl_divergence=0.0,
            converged=True,
            fallback_used=False,
            total_mutations=0,
        )

    theta_nnls = nnls_result.relative_exposures.copy()
    if theta_nnls.sum() <= 0.0:
        theta_nnls = np.full(n_sigs, 1.0 / n_sigs, dtype=np.float64)

    try:
        # Seed core support from Stage 1 NNLS top weights (>0.03) plus ubiquitous
        # SBS clock-like candidates (pruned later by BIC-LRT if unsupported).
        top_nnls = [int(i) for i in np.argsort(-theta_nnls) if theta_nnls[i] > 0.03][:6]
        if not top_nnls:
            top_nnls = [int(np.argmax(theta_nnls))]
        active_set = set(top_nnls)
        if reference.mutation_family == "SBS96":
            for bg in ("SBS1", "SBS5"):
                if bg in sigs:
                    active_set.add(sigs.index(bg))
        active: List[int] = sorted(active_set)

        init_w = np.full(len(active), 1.0 / len(active), dtype=np.float64)
        theta, best_nll, conv_em = _multinomial_em(
            W[:, active], y, init_w, max_iter=max_iter, tol=tol
        )
        if not np.isfinite(best_nll):
            raise FloatingPointError("Non-finite NLL during initial multinomial EM.")

        N_eff = float(y.sum())
        lrt_thr = max(min_lrt_floor, lrt_bic_mult * float(np.log(max(N_eff, 10.0))))

        nz = y > 0
        y_nz = y[nz]
        W_nz = W[nz, :]

        # Forward screening: add signatures whose inclusion beats BIC-LRT threshold
        for _ in range(8):
            pred = np.maximum(W_nz[:, active] @ theta, 1e-15)
            scores = (y_nz / pred) @ W_nz
            cands = [int(j) for j in np.argsort(-scores) if j not in active][:8]
            best_j, best_t, best_jn, best_jc = None, None, best_nll, conv_em
            for j in cands:
                trial = active + [j]
                t_tr, nll_tr, c_tr = _multinomial_em(
                    W[:, trial], y, np.append(theta * 0.85, 0.15), max_iter=min(300, max_iter), tol=tol
                )
                if np.isfinite(nll_tr) and nll_tr < best_jn:
                    best_j, best_t, best_jn, best_jc = j, t_tr, nll_tr, c_tr
            if best_j is not None and 2.0 * (best_nll - best_jn) > lrt_thr:
                active.append(best_j)
                theta, best_nll, conv_em = best_t, best_jn, best_jc
            else:
                break

        # Backward pruning: drop signatures unsupported by BIC-LRT or below min_exp_frac
        while len(active) > 1:
            best_pos, best_sub, best_t, best_n, best_c = None, None, None, float("inf"), False
            for pos in range(len(active)):
                sub = [active[i] for i in range(len(active)) if i != pos]
                t_s, nll_s, c_s = _multinomial_em(
                    W[:, sub], y, np.delete(theta, pos), max_iter=min(300, max_iter), tol=tol
                )
                if np.isfinite(nll_s) and nll_s < best_n:
                    best_pos, best_sub, best_t, best_n, best_c = pos, sub, t_s, nll_s, c_s
            if best_sub is None or best_pos is None:
                break
            two_dnll = 2.0 * max(0.0, best_n - best_nll)
            if two_dnll <= lrt_thr or float(theta[best_pos]) < min_exp_frac:
                active, theta, best_nll, conv_em = best_sub, best_t, best_n, best_c
            else:
                break

        # 1-for-1 collinear exchange check to resolve L2-vs-KL neighbor swaps
        for _ in range(len(active)):
            swapped = False
            for pos in range(len(active)):
                base = [active[i] for i in range(len(active)) if i != pos]
                if base:
                    tb, _, _ = _multinomial_em(
                        W[:, base], y, np.delete(theta, pos), max_iter=200, tol=tol
                    )
                    pred_b = np.maximum(W_nz[:, base] @ tb, 1e-15)
                else:
                    tb = np.array([], dtype=np.float64)
                    pred_b = np.full(y_nz.shape, 1.0 / n_channels, dtype=np.float64)
                scores = (y_nz / pred_b) @ W_nz
                cands = [int(j) for j in np.argsort(-scores) if j not in active][:5]
                for j in cands:
                    trial = base + [j]
                    t_init = np.append(tb * 0.8, 0.2) if base else np.array([1.0])
                    t_tr, nll_tr, c_tr = _multinomial_em(
                        W[:, trial], y, t_init, max_iter=250, tol=tol
                    )
                    if len(trial) <= 15:
                        tp, npol, ok = _slsqp_simplex_polish(W[:, trial], y, t_tr)
                        if ok and npol < nll_tr:
                            t_tr, nll_tr, c_tr = tp, npol, True
                    if np.isfinite(nll_tr) and nll_tr < best_nll - 0.5:
                        active, theta, best_nll, conv_em = trial, t_tr, nll_tr, c_tr
                        swapped = True
                        break
                if swapped:
                    break
            if not swapped:
                break

        # Final SLSQP polish on converged active support
        if len(active) <= 20:
            tp, npol, ok = _slsqp_simplex_polish(W[:, active], y, theta)
            if ok and npol <= best_nll + 1e-6:
                theta = tp
                conv_em = True

        theta_full = np.zeros(n_sigs, dtype=np.float64)
        theta_full[active] = np.maximum(theta, 0.0)
        tsum = float(theta_full.sum())
        if tsum <= 0.0 or not np.isfinite(tsum):
            raise FloatingPointError("Refined weights summed to non-positive or non-finite value.")
        theta_full /= tsum
        fallback_used = False
        converged = bool(conv_em)

    except Exception:
        theta_full = theta_nnls / max(float(theta_nnls.sum()), 1e-15)
        fallback_used = True
        converged = False

    est_mutations = theta_full * float(y.sum())
    recon_probs = W @ theta_full
    recon_counts = recon_probs * float(y.sum())

    diff = y - recon_counts
    l1_err = float(np.sum(np.abs(diff)))
    l2_err = float(np.linalg.norm(diff))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    rel_l1 = float(l1_err / y.sum()) if y.sum() > 0 else None
    cos_sim = compute_cosine_similarity(y, recon_counts)
    kl_div = _kl_divergence(y, recon_probs)

    return RefinedFitResult(
        mutation_family=reference.mutation_family,
        signature_names=sigs,
        counts_vector=y,
        estimated_mutations=est_mutations,
        relative_exposures=theta_full,
        reconstructed_spectrum=recon_counts,
        cosine_similarity=cos_sim,
        l1_error=l1_err,
        l2_error=l2_err,
        rmse=rmse,
        relative_l1_error=rel_l1,
        kl_divergence=kl_div,
        converged=converged,
        fallback_used=fallback_used,
        total_mutations=total_muts,
    )
