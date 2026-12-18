"""Scientific visualizations and structured plot payloads for Module 1."""

from __future__ import annotations

import os
import pathlib
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.schemas.signature_results import ReconstructionMetrics, SignatureExposure
from src.signatures.cosmic_loader import CANONICAL_ID83_CONTEXTS, CANONICAL_SBS96_CONTEXTS

# Consistent COSMIC-aligned colors for the 6 SBS substitution types
_SBS_COLORS = {
    "C>A": "#1EBFF0",
    "C>G": "#050708",
    "C>T": "#E62725",
    "T>A": "#CBCACB",
    "T>C": "#A1CF64",
    "T>G": "#EDC8C5",
}


def _sbs_context_colors(contexts: Tuple[str, ...]) -> List[str]:
    colors = []
    for c in contexts:
        sub = c[2:5] if len(c) >= 6 else "C>A"
        colors.append(_SBS_COLORS.get(sub, "#666666"))
    return colors


def _run_sigprofiler_spectrum_plot(
    counts: pd.Series,
    family: str,
    sample_id: str,
    dest_path: pathlib.Path,
    title_label: str,
    formats: List[str],
) -> List[str]:
    """Generate observed or reconstructed spectrum plot using SigProfilerPlotting."""
    import sigProfilerPlotting as spplt

    saved: List[str] = []
    if float(counts.sum()) <= 0.0:
        return saved

    with tempfile.TemporaryDirectory(prefix="med03_plt_") as td:
        td_path = pathlib.Path(td)
        mat_path = td_path / "matrix.txt"
        df = pd.DataFrame({sample_id: counts.values}, index=list(counts.index))
        df.index.name = "MutationType"
        df.to_csv(mat_path, sep="\t")

        for fmt in formats:
            fmt_l = fmt.lower()
            if fmt_l not in {"png", "svg", "pdf"}:
                continue
            out_sub = td_path / fmt_l
            out_sub.mkdir(parents=True, exist_ok=True)
            try:
                if family == "SBS96":
                    spplt.plotSBS(
                        str(mat_path),
                        str(out_sub) + os.sep,
                        title_label,
                        "96",
                        percentage=False,
                        custom_text_upper=title_label,
                        savefig_format=fmt_l,
                        dpi=150,
                    )
                else:
                    spplt.plotID(
                        str(mat_path),
                        str(out_sub) + os.sep,
                        title_label,
                        "83",
                        percentage=False,
                        custom_text_upper=title_label,
                        savefig_format=fmt_l,
                        dpi=150,
                    )
                generated = list(out_sub.glob(f"*.{fmt_l}"))
                if generated:
                    target = dest_path.with_suffix(f".{fmt_l}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(generated[0], target)
                    saved.append(str(target))
            except Exception:
                # Fallback to clean matplotlib spectrum rendering if spplt raises on edge spectra
                _fallback_spectrum_plot(counts, family, title_label, dest_path.with_suffix(f".{fmt_l}"))
                saved.append(str(dest_path.with_suffix(f".{fmt_l}")))
            finally:
                plt.close("all")
    return saved


def _fallback_spectrum_plot(
    counts: pd.Series,
    family: str,
    title: str,
    target_path: pathlib.Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=150)
    x = np.arange(len(counts))
    colors = (
        _sbs_context_colors(tuple(counts.index))
        if family == "SBS96"
        else "#2B7BBA"
    )
    ax.bar(x, counts.values, color=colors, width=0.8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Mutation Count" if family == "SBS96" else "Indel Count")
    ax.set_xlabel(f"{family} Mutation Channels")
    ax.set_xticks([])
    fig.tight_layout()
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target_path)
    plt.close(fig)


def _plot_exposures_and_ci(
    exposures: List[SignatureExposure],
    family: str,
    sample_id: str,
    out_dir: pathlib.Path,
    formats: List[str],
) -> Dict[str, List[str]]:
    """Plot signature exposure bar chart, CI error-bar plot, and bootstrap stability chart."""
    active = [
        e for e in exposures
        if e.relative_exposure >= 0.01 or (e.bootstrap_stability is not None and e.bootstrap_stability >= 0.10)
    ]
    active.sort(key=lambda e: -e.relative_exposure)
    active = active[:15]
    if not active:
        return {}

    names = [e.signature_id for e in active]
    rels = np.array([e.relative_exposure for e in active])
    ci_lo = np.array([e.ci_lower if e.ci_lower is not None else e.relative_exposure for e in active])
    ci_hi = np.array([e.ci_upper if e.ci_upper is not None else e.relative_exposure for e in active])
    stabs = np.array([e.bootstrap_stability if e.bootstrap_stability is not None else 0.0 for e in active])
    colors = ["#D9534F" if e.is_potential_artifact else "#1F77B4" for e in active]

    outputs: Dict[str, List[str]] = {
        f"{family.lower()}_exposures": [],
        f"{family.lower()}_confidence_intervals": [],
        f"{family.lower()}_bootstrap_stability": [],
    }

    # 1. Exposure bar chart
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    bars = ax.bar(names, rels * 100.0, color=colors, edgecolor="#222222", linewidth=0.5)
    ax.set_ylabel("Relative Exposure (%)")
    ax.set_title(f"{sample_id} — {family} Signature Exposures (COSMIC v3.6)")
    ax.set_ylim(0, min(105.0, max(rels * 100.0) * 1.2 + 5.0))
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for bar, val in zip(bars, rels * 100.0):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    for fmt in formats:
        p = out_dir / f"{family.lower()}_exposures.{fmt}"
        fig.savefig(p)
        outputs[f"{family.lower()}_exposures"].append(str(p))
    plt.close(fig)

    # 2. Confidence interval forest plot
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.38 * len(names) + 1.2)), dpi=150)
    y_pos = np.arange(len(names))
    xerr_lo = np.maximum(0.0, rels - ci_lo) * 100.0
    xerr_hi = np.maximum(0.0, ci_hi - rels) * 100.0
    ax.errorbar(
        rels * 100.0,
        y_pos,
        xerr=[xerr_lo, xerr_hi],
        fmt="o",
        color="#1F77B4",
        ecolor="#444444",
        capsize=3.5,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Relative Exposure (%) with 95% Bootstrap CI")
    ax.set_title(f"{sample_id} — {family} Exposure Uncertainty")
    ax.set_xlim(-2.0, 105.0)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    for fmt in formats:
        p = out_dir / f"{family.lower()}_confidence_intervals.{fmt}"
        fig.savefig(p)
        outputs[f"{family.lower()}_confidence_intervals"].append(str(p))
    plt.close(fig)

    # 3. Bootstrap stability chart
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.38 * len(names) + 1.2)), dpi=150)
    stab_colors = ["#2CA02C" if s >= 0.60 else "#FF7F0E" for s in stabs]
    ax.barh(y_pos, stabs * 100.0, color=stab_colors, edgecolor="#222222", linewidth=0.5)
    ax.axvline(60.0, color="#555555", linestyle="--", linewidth=1.0, label="60% Stability Threshold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Bootstrap Selection Stability (%)")
    ax.set_xlim(0, 105.0)
    ax.set_title(f"{sample_id} — {family} Bootstrap Selection Stability")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    for fmt in formats:
        p = out_dir / f"{family.lower()}_bootstrap_stability.{fmt}"
        fig.savefig(p)
        outputs[f"{family.lower()}_bootstrap_stability"].append(str(p))
    plt.close(fig)

    return outputs


def _plot_comparison_and_residuals(
    observed: pd.Series,
    reconstructed: pd.Series,
    recon_metrics: ReconstructionMetrics,
    family: str,
    sample_id: str,
    out_dir: pathlib.Path,
    formats: List[str],
) -> Dict[str, List[str]]:
    """Plot observed vs reconstructed overlay and per-channel reconstruction residuals."""
    outputs: Dict[str, List[str]] = {
        f"{family.lower()}_observed_vs_reconstructed": [],
        f"{family.lower()}_residuals": [],
    }
    x = np.arange(len(observed))
    obs_v = observed.values.astype(float)
    rec_v = reconstructed.values.astype(float)
    resid = obs_v - rec_v

    # Observed vs Reconstructed comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 5.5), dpi=150, sharex=True)
    bar_colors = _sbs_context_colors(tuple(observed.index)) if family == "SBS96" else "#2B7BBA"
    ax1.bar(x, obs_v, color=bar_colors, width=0.8, alpha=0.85)
    cos_str = f"{recon_metrics.cosine_similarity:.4f}" if recon_metrics.cosine_similarity is not None else "NA"
    ax1.set_title(f"{sample_id} — {family} Observed vs Reconstructed (Cosine={cos_str})")
    ax1.set_ylabel("Observed")

    ax2.bar(x, rec_v, color=bar_colors, width=0.8, alpha=0.85)
    ax2.set_ylabel("Reconstructed")
    ax2.set_xlabel(f"{family} Channels ({len(observed)})")
    ax2.set_xticks([])
    fig.tight_layout()
    for fmt in formats:
        p = out_dir / f"{family.lower()}_observed_vs_reconstructed.{fmt}"
        fig.savefig(p)
        outputs[f"{family.lower()}_observed_vs_reconstructed"].append(str(p))
    plt.close(fig)

    # Residual plot
    fig, ax = plt.subplots(figsize=(12, 3.4), dpi=150)
    res_colors = ["#D9534F" if r < 0 else "#1F77B4" for r in resid]
    ax.bar(x, resid, color=res_colors, width=0.8)
    ax.axhline(0.0, color="#222222", linewidth=0.8)
    rmse_str = f"{recon_metrics.rmse:.3f}" if recon_metrics.rmse is not None else "NA"
    ax.set_title(f"{sample_id} — {family} Reconstruction Residuals (Observed - Reconstructed, RMSE={rmse_str})")
    ax.set_ylabel("Residual Count")
    ax.set_xlabel(f"{family} Channels")
    ax.set_xticks([])
    fig.tight_layout()
    for fmt in formats:
        p = out_dir / f"{family.lower()}_residuals.{fmt}"
        fig.savefig(p)
        outputs[f"{family.lower()}_residuals"].append(str(p))
    plt.close(fig)

    return outputs


def generate_visualizations(
    sample_id: str,
    sbs96_observed: pd.Series,
    sbs96_reconstructed: Optional[pd.Series],
    sbs_exposures: List[SignatureExposure],
    sbs_recon_metrics: ReconstructionMetrics,
    id83_observed: pd.Series,
    id83_reconstructed: Optional[pd.Series],
    id_exposures: List[SignatureExposure],
    id_recon_metrics: ReconstructionMetrics,
    output_dir: Optional[str | pathlib.Path],
    formats: Optional[List[str]] = None,
    generate_files: bool = True,
) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Create scientific spectrum, exposure, CI, stability, and residual visualizations.

    Never fabricates plots when mutation counts or fitted reconstructions are unavailable.
    Returns ``(generated_plot_files, structured_plot_data)``.
    """
    fmt_list = [f.lower() for f in (formats or ["png", "svg"])]
    plot_files: Dict[str, List[str]] = {}
    skipped: List[str] = []

    plot_data: Dict[str, Any] = {
        "sample_id": sample_id,
        "sbs96": None,
        "id83": None,
        "skipped_plots": skipped,
    }

    out_path = pathlib.Path(output_dir) / "plots" if output_dir is not None else None
    if generate_files and out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    # SBS96 Visualizations
    if int(sbs96_observed.sum()) > 0 and sbs96_reconstructed is not None:
        sbs_obs_aligned = sbs96_observed.loc[list(CANONICAL_SBS96_CONTEXTS)]
        sbs_rec_aligned = sbs96_reconstructed.loc[list(CANONICAL_SBS96_CONTEXTS)]
        plot_data["sbs96"] = {
            "contexts": list(CANONICAL_SBS96_CONTEXTS),
            "observed_counts": [int(x) for x in sbs_obs_aligned.values],
            "reconstructed_counts": [round(float(x), 4) for x in sbs_rec_aligned.values],
            "residuals": [round(float(o - r), 4) for o, r in zip(sbs_obs_aligned.values, sbs_rec_aligned.values)],
            "exposures": [
                e.to_dict() for e in sbs_exposures if e.relative_exposure >= 0.005 or (e.bootstrap_stability or 0) >= 0.05
            ],
        }
        if generate_files and out_path is not None:
            plot_files["sbs96_observed_spectrum"] = _run_sigprofiler_spectrum_plot(
                sbs_obs_aligned, "SBS96", sample_id, out_path / "sbs96_observed_spectrum", f"{sample_id} Observed SBS96", fmt_list
            )
            plot_files["sbs96_reconstructed_spectrum"] = _run_sigprofiler_spectrum_plot(
                sbs_rec_aligned, "SBS96", sample_id, out_path / "sbs96_reconstructed_spectrum", f"{sample_id} Reconstructed SBS96", fmt_list
            )
            plot_files.update(
                _plot_exposures_and_ci(sbs_exposures, "SBS96", sample_id, out_path, fmt_list)
            )
            plot_files.update(
                _plot_comparison_and_residuals(
                    sbs_obs_aligned, sbs_rec_aligned, sbs_recon_metrics, "SBS96", sample_id, out_path, fmt_list
                )
            )
    else:
        skipped.append("SBS96 plots skipped (zero observed mutations or unavailable fit).")

    # ID83 Visualizations
    if int(id83_observed.sum()) > 0 and id83_reconstructed is not None:
        id_obs_aligned = id83_observed.loc[list(CANONICAL_ID83_CONTEXTS)]
        id_rec_aligned = id83_reconstructed.loc[list(CANONICAL_ID83_CONTEXTS)]
        plot_data["id83"] = {
            "contexts": list(CANONICAL_ID83_CONTEXTS),
            "observed_counts": [int(x) for x in id_obs_aligned.values],
            "reconstructed_counts": [round(float(x), 4) for x in id_rec_aligned.values],
            "residuals": [round(float(o - r), 4) for o, r in zip(id_obs_aligned.values, id_rec_aligned.values)],
            "exposures": [
                e.to_dict() for e in id_exposures if e.relative_exposure >= 0.005 or (e.bootstrap_stability or 0) >= 0.05
            ],
        }
        if generate_files and out_path is not None:
            plot_files["id83_observed_spectrum"] = _run_sigprofiler_spectrum_plot(
                id_obs_aligned, "ID83", sample_id, out_path / "id83_observed_spectrum", f"{sample_id} Observed ID83", fmt_list
            )
            plot_files["id83_reconstructed_spectrum"] = _run_sigprofiler_spectrum_plot(
                id_rec_aligned, "ID83", sample_id, out_path / "id83_reconstructed_spectrum", f"{sample_id} Reconstructed ID83", fmt_list
            )
            plot_files.update(
                _plot_exposures_and_ci(id_exposures, "ID83", sample_id, out_path, fmt_list)
            )
            plot_files.update(
                _plot_comparison_and_residuals(
                    id_obs_aligned, id_rec_aligned, id_recon_metrics, "ID83", sample_id, out_path, fmt_list
                )
            )
    else:
        skipped.append("ID83 plots skipped (zero indels or unavailable GRCh37 ID83 reference).")

    return plot_files, plot_data
