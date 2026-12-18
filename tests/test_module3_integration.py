"""End-to-end Module 3 integration tests with frozen artifacts and real MAF/VCF inputs."""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from src.prediction.inference import load_frozen_bundle
from src.prediction.pipeline import run_module3


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_end_to_end_unseen_maf_and_vcf_inference_against_frozen_bundle(tmp_path: pathlib.Path):
    frozen_dir = _REPO_ROOT / "artifacts" / "module3" / "frozen"
    assert (frozen_dir / "xgboost_subtype_model.json").exists(), "Run scripts/train_module3.py first."

    # 1. Synthetic MAF (intergenic / unknown gene names) -> Module 1 + Module 2 + Frozen Module 3 abstains cleanly
    maf_in = _REPO_ROOT / "module1" / "sample_inputs" / "sample_01_smoking_wgs.maf"
    res_maf = run_module3(
        input_path=maf_in,
        metadata={"genome_build": "GRCh37", "assay_type": "WGS"},
        output_dir=tmp_path / "maf_out",
    )
    assert res_maf.prediction_status in {"insufficient_features", "out_of_distribution", "conditional_prediction", "supported_prediction"}
    assert len(res_maf.calibrated_probabilities) == 10
    assert abs(sum(e.probability for e in res_maf.calibrated_probabilities) - 1.0) < 1e-4
    assert (tmp_path / "maf_out" / "module3_result.json").exists()
    assert res_maf.upstream_module1_status is not None
    assert res_maf.upstream_module2_status is not None

    # 2. APOBEC VCF -> Module 1 + Module 2 + Frozen Module 3
    vcf_in = _REPO_ROOT / "module1" / "sample_inputs" / "sample_03_apobec_wgs.vcf"
    res_vcf = run_module3(
        input_path=vcf_in,
        metadata={"genome_build": "GRCh37", "assay_type": "WES"},
        output_dir=tmp_path / "vcf_out",
    )
    assert len(res_vcf.calibrated_probabilities) == 10
    assert (tmp_path / "vcf_out" / "module3_result.json").exists()

    # 3. Minimal WES sample (very low mutation count) -> must gracefully abstain
    min_in = _REPO_ROOT / "module1" / "sample_inputs" / "sample_04_wes_minimal.maf"
    res_min = run_module3(
        input_path=min_in,
        metadata={"genome_build": "GRCh37", "assay_type": "WES"},
        output_dir=tmp_path / "min_out",
    )
    assert res_min.prediction_status in {"insufficient_features", "out_of_distribution"}
    assert res_min.predicted_subtype is None
    assert res_min.confidence_level == "abstained"


def test_frozen_bundle_precomputed_upstream_contract_reproduces_probabilities(tmp_path: pathlib.Path):
    frozen_dir = _REPO_ROOT / "artifacts" / "module3" / "frozen"
    bundle = load_frozen_bundle(frozen_dir)
    schema = json.loads((frozen_dir / "feature_schema.json").read_text(encoding="utf-8"))

    # Use median-like in-distribution synthetic upstream dicts strictly following M1/M2 schema contracts
    m1_fv = {c[3:]: float(v) for c, v in zip(bundle.selected_feature_names, bundle.ood_ref.train_medians) if c.startswith("m1_")}
    m2_fv = {}
    for c, v in zip(bundle.selected_feature_names, bundle.ood_ref.train_medians):
        if c.startswith("m2_pw_"):
            pid = c.split("_")[2]
            key = f"pw_{pid}_net_score" if c.endswith("_net") else f"pw_{pid}_direct_score"
            m2_fv[key] = float(v)

    res = run_module3(
        module1_result={"sample_id": "CONTRACT_TEST_01", "sbs96_mutation_count": 120, "id83_mutation_count": 15, "sbs_result_status": "supported", "feature_vector": m1_fv},
        module2_result={"sample_id": "CONTRACT_TEST_01", "module_status": "supported", "gene_mapping_coverage": 0.92, "feature_vector": m2_fv},
        metadata={"genome_build": "GRCh37", "sample_id": "CONTRACT_TEST_01"},
        output_dir=tmp_path / "contract_out",
        frozen_bundle=bundle,
    )
    assert res.feature_schema_sha256 == bundle.selected_schema_sha256
    assert schema["feature_schema_sha256"] == bundle.full_schema_sha256
    assert len(res.calibrated_probabilities) == 10
    assert abs(sum(e.probability for e in res.calibrated_probabilities) - 1.0) < 1e-4
    assert res.ood_diagnostics.pathway_gene_coverage == 0.92


def test_frozen_xgboost_reload_tolerance_and_duckdb_labels_query():
    import duckdb
    from xgboost import XGBClassifier

    frozen_dir = _REPO_ROOT / "artifacts" / "module3" / "frozen"
    b1 = load_frozen_bundle(frozen_dir)
    m2 = XGBClassifier()
    m2.load_model(frozen_dir / "xgboost_subtype_model.json")

    x_med = b1.ood_ref.train_medians[None, :]
    p1 = b1.model.predict_proba(x_med)
    p2 = m2.predict_proba(x_med)
    assert np.allclose(p1, p2, atol=1e-6)

    labels_tsv = _REPO_ROOT / "artifacts" / "module3" / "features" / "labels.tsv"
    if labels_tsv.exists():
        con = duckdb.connect()
        cnt = con.execute(
            "SELECT COUNT(DISTINCT patient_id) FROM read_csv_auto(?, delim='\t', header=True)",
            [str(labels_tsv)],
        ).fetchone()[0]
        assert cnt == 3222

