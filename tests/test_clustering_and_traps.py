"""Tests for Binomial EM subclonal clustering and anti-trap safeguards."""

from __future__ import annotations

import numpy as np

from src.clones.evaluation import _sim_clone_variants
from src.clones.pipeline import load_module3_config, run_module3


def test_low_depth_noise_does_not_shatter_monoclonal_trunk() -> None:
    rng = np.random.default_rng(101)
    cfg = load_module3_config()
    # 16 variants at shallow 18x depth from ONE clonal trunk
    variants = _sim_clone_variants(rng, "SHALLOW", 0, 16, 1.0, 0.70, 1, 1, 1, 18, "G")
    res = run_module3(
        normalized_variants=variants,
        metadata={"sample_id": "SHALLOW", "genome_build": "GRCh37", "tumor_purity": 0.70, "ploidy": 2.0},
        config=cfg,
    )
    assert res.n_clones == 1
    assert res.tree_uniqueness_status == "trunk_only"
    assert res.clones[0].is_trunk is True


def test_low_vaf_subclone_preserved_and_neutral_tail_distinguished() -> None:
    rng = np.random.default_rng(202)
    cfg = load_module3_config()
    variants = (
        _sim_clone_variants(rng, "LV_MIX", 0, 16, 1.0, 0.80, 1, 1, 1, 160, "TR", "Nonsense_Mutation")
        + _sim_clone_variants(rng, "LV_MIX", 100, 10, 0.14, 0.80, 1, 1, 1, 180, "PASS", "Missense_Mutation")
    )
    res = run_module3(
        normalized_variants=variants,
        metadata={"sample_id": "LV_MIX", "genome_build": "GRCh37", "tumor_purity": 0.80, "ploidy": 2.0},
        config=cfg,
    )
    assert res.n_clones == 2
    branch = [c for c in res.clones if not c.is_trunk][0]
    assert branch.is_low_vaf_or_neutral_tail is True
    assert branch.mean_ccf <= 0.25
