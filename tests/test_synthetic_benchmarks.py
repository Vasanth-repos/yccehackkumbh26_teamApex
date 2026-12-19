"""Tests for deterministic Tier 1 synthetic benchmark generators."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks import (
    generate_evidence_benchmark,
    generate_null_tumor_benchmark,
    generate_planted_clone_benchmark,
)
from src.benchmarks.planted_clone import expected_vaf


def test_planted_clone_determinism_and_physics() -> None:
    a = generate_planted_clone_benchmark(seed=202612)
    b = generate_planted_clone_benchmark(seed=202612)
    assert a == b
    assert a["n_samples"] == 4
    assert a["n_variants"] > 300

    # Check tree topology (single root clonal cluster per sample)
    for sample in a["samples"]:
        roots = [c for c in sample["clones"] if c["parent_cluster_id"] is None]
        assert len(roots) == 1
        assert roots[0]["true_ccf"] == 1.0
        ids = {c["cluster_id"] for c in sample["clones"]}
        for edge in sample["tree_edges"]:
            assert edge["parent"] in ids and edge["child"] in ids
            assert edge["parent"] != edge["child"]

    # Check binomial VAF calibration across clonal diploid variants
    diploid_clonal = [
        v
        for v in a["variants"]
        if v["sample_id"] == "SYN_CLONE_DIPLOID_3C" and v["true_cluster_id"] == "C1_clonal"
    ]
    assert diploid_clonal
    mean_obs = sum(v["vaf"] for v in diploid_clonal) / len(diploid_clonal)
    exp = expected_vaf(purity=0.70, ccf=1.0, major_cn=1, minor_cn=1, multiplicity=1)
    assert abs(mean_obs - exp) < 0.04

    for v in a["variants"]:
        assert v["ref_read_count"] + v["alt_read_count"] == v["total_depth"]
        assert 0.0 <= v["vaf"] <= 1.0
        assert 0.0 < v["true_ccf"] <= 1.0
        assert 1 <= v["true_multiplicity"] <= max(v["major_copy_number"], 1)


def test_null_tumor_invariants_and_determinism() -> None:
    a = generate_null_tumor_benchmark(REPO_ROOT, seed=202613)
    b = generate_null_tumor_benchmark(REPO_ROOT, seed=202613)
    assert a == b

    assert len(a["sbs96_contexts"]) == 96
    assert len(a["flags_top_k_genes"]) == 50
    assert a["flags_top_k_genes"][0] == "TTN"
    assert a["flags_top_k_genes"][1] == "MUC16"

    for s in a["flat_spectrum_samples"]:
        assert sum(s["context_counts"].values()) == s["total_mutations"] == 500
        assert s["expected_true_signatures"] == []

    for s in a["low_burden_samples"]:
        assert sum(s["context_counts"].values()) == s["total_mutations"] < 20
        assert s["expected_status"] == "insufficient"

    allowed_flags = set(a["flags_top_k_genes"])
    for s in a["flags_passenger_samples"]:
        assert s["expected_driver_count"] == 0
    for v in a["flags_passenger_variants"]:
        assert v["gene_symbol"] in allowed_flags
        assert v["ref_read_count"] + v["alt_read_count"] == v["total_depth"]


def test_evidence_benchmark_grounded_in_civic() -> None:
    data = generate_evidence_benchmark(REPO_ROOT, cases_per_category=10)
    assert data["n_cases"] == 50
    for cat in (
        "positive_sensitivity",
        "positive_resistance",
        "conflicting_evidence",
        "disease_mismatch",
        "no_evidence_negative",
    ):
        assert data["counts_by_category"][cat] == 10

    civic_path = REPO_ROOT / "01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv"
    by_id = {}
    pairs = set()
    profiles = set()
    with civic_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            eid = row["evidence_id"].strip()
            by_id[eid] = row
            p = row["molecular_profile"].strip()
            d = row["disease"].strip()
            profiles.add(p)
            pairs.add((p, d))

    for tc in data["test_cases"]:
        cat = tc["category"]
        if cat in ("positive_sensitivity", "positive_resistance"):
            assert len(tc["expected_evidence_ids"]) == 1
            eid = tc["expected_evidence_ids"][0]
            assert eid in by_id
            assert not tc["expected_conflict"]
        elif cat == "conflicting_evidence":
            assert tc["expected_conflict"] is True
            assert len(tc["sensitivity_evidence_ids"]) >= 1
            assert len(tc["resistance_evidence_ids"]) >= 1
            for eid in tc["expected_evidence_ids"]:
                assert eid in by_id
        elif cat == "disease_mismatch":
            assert (tc["query_molecular_profile"], tc["query_disease"]) not in pairs
            assert tc["original_evidence_id"] in by_id
        elif cat == "no_evidence_negative":
            assert tc["query_molecular_profile"] not in profiles
            assert tc["expected_evidence_ids"] == []


def test_generated_manifest_checksums() -> None:
    bench_dir = REPO_ROOT / "data" / "synthetic_benchmarks"
    manifest_path = bench_dir / "manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        fp = bench_dir / entry["path"]
        assert fp.exists(), f"Missing generated file: {fp}"
        assert fp.stat().st_size == entry["size_bytes"]
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert digest == entry["sha256"]
