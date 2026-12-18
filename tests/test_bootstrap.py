"""Tests for bootstrap uncertainty quantification and biological interpretation."""

from __future__ import annotations

import pathlib

import numpy as np

from src.signatures.bootstrap import quantify_bootstrap_uncertainty
from src.signatures.cosmic_loader import load_cosmic_reference
from src.signatures.interpretation import interpret_signatures
from src.signatures.likelihood_refinement import refine_multinomial_mle
from src.signatures.nnls_fitter import fit_nnls


def test_bootstrap_determinism_and_ci_bounds(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    rng = np.random.default_rng(55)
    tw = np.zeros(len(sbs_ref.signature_names))
    tw[sbs_ref.signature_names.index("SBS2")] = 0.6
    tw[sbs_ref.signature_names.index("SBS13")] = 0.4
    counts = rng.multinomial(400, sbs_ref.matrix @ tw)

    ref_fit = refine_multinomial_mle(fit_nnls(counts, sbs_ref), sbs_ref)
    b1 = quantify_bootstrap_uncertainty(ref_fit, sbs_ref, n_resamples_override=20, seed_override=42)
    b2 = quantify_bootstrap_uncertainty(ref_fit, sbs_ref, n_resamples_override=20, seed_override=42)

    assert b1.family_status == "supported"
    assert [e.to_dict() for e in b1.exposures] == [e.to_dict() for e in b2.exposures]
    for exp in b1.exposures:
        assert exp.ci_lower is not None and exp.ci_upper is not None
        assert 0.0 <= exp.ci_lower <= exp.ci_upper <= 1.0
        assert 0.0 <= (exp.bootstrap_stability or 0.0) <= 1.0


def test_insufficient_and_conditional_mutation_burdens(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    tw = np.zeros(len(sbs_ref.signature_names))
    tw[sbs_ref.signature_names.index("SBS1")] = 1.0
    rng = np.random.default_rng(11)

    low_counts = rng.multinomial(8, sbs_ref.matrix @ tw)
    boot_insuff = quantify_bootstrap_uncertainty(
        refine_multinomial_mle(fit_nnls(low_counts, sbs_ref), sbs_ref),
        sbs_ref,
        n_resamples_override=10,
        seed_override=42,
    )
    assert boot_insuff.family_status == "insufficient"
    assert all(e.interpretation_status == "insufficient" for e in boot_insuff.exposures)

    med_counts = rng.multinomial(30, sbs_ref.matrix @ tw)
    boot_cond = quantify_bootstrap_uncertainty(
        refine_multinomial_mle(fit_nnls(med_counts, sbs_ref), sbs_ref),
        sbs_ref,
        n_resamples_override=10,
        seed_override=42,
    )
    assert boot_cond.family_status == "conditional"


def test_artifact_flagging_and_safe_biological_interpretation(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    id_ref = load_cosmic_reference("ID83", "GRCh37", "WGS", repo_root=repo_root)
    rng = np.random.default_rng(99)

    tw_sbs = np.zeros(len(sbs_ref.signature_names))
    tw_sbs[sbs_ref.signature_names.index("SBS45")] = 0.6  # artifact signature
    tw_sbs[sbs_ref.signature_names.index("SBS3")] = 0.4   # HRD-associated
    sbs_cnt = rng.multinomial(600, sbs_ref.matrix @ tw_sbs)
    boot_sbs = quantify_bootstrap_uncertainty(
        refine_multinomial_mle(fit_nnls(sbs_cnt, sbs_ref), sbs_ref),
        sbs_ref,
        n_resamples_override=15,
        seed_override=42,
    )
    assert "SBS45" in boot_sbs.artifact_signatures_detected

    tw_id = np.zeros(len(id_ref.signature_names))
    tw_id[id_ref.signature_names.index("ID6")] = 1.0
    id_cnt = rng.multinomial(80, id_ref.matrix @ tw_id)
    boot_id = quantify_bootstrap_uncertainty(
        refine_multinomial_mle(fit_nnls(id_cnt, id_ref), id_ref),
        id_ref,
        n_resamples_override=15,
        seed_override=42,
    )

    interps = interpret_signatures(
        boot_sbs.exposures, boot_id.exposures, boot_sbs.family_status, boot_id.family_status
    )
    categories = {i.category for i in interps}
    assert "sequencing_artifact" in categories
    assert "hrd_associated" in categories
    for i in interps:
        assert i.cosmic_version == "3.6"
        assert "recommend" not in i.evidence_summary.lower()
        assert "prescribe" not in i.evidence_summary.lower()


def test_global_collinearity_and_low_burden_flat_flagging(repo_root: pathlib.Path) -> None:
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    rng = np.random.default_rng(777)

    # Low-burden flat mixture (N=100) must not emit overconfident 'supported' status
    tw_flat = np.zeros(len(sbs_ref.signature_names))
    tw_flat[sbs_ref.signature_names.index("SBS3")] = 0.40
    tw_flat[sbs_ref.signature_names.index("SBS5")] = 0.35
    tw_flat[sbs_ref.signature_names.index("SBS40a")] = 0.25
    flat_cnt = rng.multinomial(100, sbs_ref.matrix @ tw_flat)
    boot_flat = quantify_bootstrap_uncertainty(
        refine_multinomial_mle(fit_nnls(flat_cnt, sbs_ref), sbs_ref),
        sbs_ref,
        n_resamples_override=20,
        seed_override=42,
    )
    assert boot_flat.family_status == "conditional"

    # Global COSMIC collinearity check: SBS100 must flag SBS4 even if SBS4 has 0 bootstrap support
    tw_art = np.zeros(len(sbs_ref.signature_names))
    tw_art[sbs_ref.signature_names.index("SBS100")] = 1.0
    art_cnt = rng.multinomial(500, sbs_ref.matrix @ tw_art)
    boot_art = quantify_bootstrap_uncertainty(
        refine_multinomial_mle(fit_nnls(art_cnt, sbs_ref), sbs_ref),
        sbs_ref,
        n_resamples_override=15,
        seed_override=42,
    )
    sbs100 = next(e for e in boot_art.exposures if e.signature_id == "SBS100")
    assert sbs100.relative_exposure > 0.5
    assert "SBS4" in sbs100.collinear_with
