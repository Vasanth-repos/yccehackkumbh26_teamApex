"""Tests for Pigeonhole Principle / Sum Rule candidate tree enumeration."""

from __future__ import annotations

from src.clones.pipeline import load_module3_config
from src.clones.tree_builder import enumerate_candidate_evolution_trees
from src.schemas.clone_results import SubclonalCluster


def _mk_clone(cid: str, ccf: float, trunk: bool = False) -> SubclonalCluster:
    return SubclonalCluster(
        clone_id=cid,
        clone_label=cid,
        is_trunk=trunk,
        mean_ccf=ccf,
        ccf_ci_lower=max(0.0, ccf - 0.05),
        ccf_ci_upper=min(1.0, ccf + 0.05),
        mixture_weight=0.33,
        mutation_count=8,
        mean_read_depth=100.0,
        is_low_vaf_or_neutral_tail=False,
        timing_summary="trunk" if trunk else "branch",
        genes=[f"GENE_{cid}"],
    )


def test_pigeonhole_forces_unique_linear_tree_when_sum_exceeds_parent() -> None:
    cfg = load_module3_config()["tree_inference"]
    # 0.62 + 0.52 = 1.14 > 1.0 + tol(0.06) -> parallel branching forbidden -> unique linear chain!
    clones = [_mk_clone("C0_TRUNK", 1.0, trunk=True), _mk_clone("C1_BRANCH", 0.62), _mk_clone("C2_BRANCH", 0.52)]
    trees, uniq = enumerate_candidate_evolution_trees(clones, cfg)
    assert uniq == "unique"
    assert len(trees) == 1
    assert trees[0].topology_type == "linear_chain"
    assert trees[0].pigeonhole_satisfied is True
    assert "[TRUNK]" in trees[0].ascii_tree
    assert "[BRANCH]" in trees[0].ascii_tree


def test_ambiguous_single_sample_reports_both_parallel_and_linear_trees() -> None:
    cfg = load_module3_config()["tree_inference"]
    # 0.45 + 0.25 = 0.70 <= 1.0 AND 0.25 <= 0.45 -> BOTH parallel AND linear are mathematically valid!
    clones = [_mk_clone("C0_TRUNK", 1.0, trunk=True), _mk_clone("C1_BRANCH", 0.45), _mk_clone("C2_BRANCH", 0.25)]
    trees, uniq = enumerate_candidate_evolution_trees(clones, cfg)
    assert uniq == "ambiguous_multiple_valid_trees"
    assert len(trees) == 2
    topos = {t.topology_type for t in trees}
    assert topos == {"branched_parallel", "linear_chain"}
    assert abs(sum(t.posterior_plausibility for t in trees) - 1.0) < 1e-3
