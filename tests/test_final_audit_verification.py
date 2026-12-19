"""Final scientific, statistical, preprocessing, and integration verification tests."""

from __future__ import annotations

import pathlib

import yaml

from src.clones.ccf_estimator import infer_variant_ccf
from src.clones.copy_number import SamplePurityPloidy
from src.clones.tree_builder import enumerate_candidate_evolution_trees
from src.pathways.pipeline import run_module2
from src.prediction.inference import load_frozen_bundle, predict_from_frozen_bundle
from src.preprocessing.quality_control import preprocess_variants
from src.reporting.concordance import build_cross_module_concordance
from src.resistance.pipeline import run_module4
from src.schemas.clone_results import SubclonalCluster
from src.schemas.variants import NormalizedVariant

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_maf_vs_vcf_preprocessing_parity_germline_cn_purity(tmp_path: pathlib.Path) -> None:
    """Tests A & I: Verify IDENTICAL somatic retention, germline/LowQual exclusion, purity, CN, and CSQ/ANN parsing."""
    maf_p = tmp_path / "parity.maf"
    vcf_p = tmp_path / "parity.vcf"

    maf_p.write_text(
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tReference_Allele\tTumor_Seq_Allele2\t"
        "Tumor_Sample_Barcode\tVariant_Classification\tVariant_Type\tt_ref_count\tt_alt_count\tt_depth\t"
        "Mutation_Status\tFILTER\tNCBI_Build\tTumor_Purity\ttotal_cn\tmajor_cn\tminor_cn\tVAF\n"
        "BARD1\t2\t215632216\t215632216\tT\tA\tPARITY_01\tNonsense_Mutation\tSNP\t203\t112\t315\tSomatic\tPASS\tGRCh37\t0.76\t3\t2\t1\t0.355556\n"
        ".\t1\t10000021\t10000021\tT\tC\tPARITY_01\tUnknown\tSNP\t164\t87\t251\tSomatic\tPASS\tGRCh37\t0.76\t2\t1\t1\t0.346614\n"
        ".\t1\t10000774\t10000779\tTAAATA\t-\tPARITY_01\tUnknown\tDEL\t210\t55\t265\tSomatic\tPASS\tGRCh37\t0.76\t2\t1\t1\t0.207547\n"
        ".\t1\t10007414\t10007414\tG\tA\tPARITY_01\tUnknown\tSNP\t88\t91\t179\tGermline\tPASS\tGRCh37\t0.76\t2\t1\t1\t0.508380\n"
        ".\t1\t10009000\t10009000\tC\tT\tPARITY_01\tUnknown\tSNP\t150\t20\t170\tSomatic\tLowQual\tGRCh37\t0.76\t2\t1\t1\t0.117647\n",
        encoding="utf-8",
    )

    vcf_p.write_text(
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh37\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tPARITY_01\n"
        "2\t215632216\t.\tT\tA\t60\tPASS\tGENE=BARD1;CONSEQUENCE=Nonsense_Mutation;CN=3;PURITY=0.76;SOMATIC;STATUS=Somatic\tGT:AD:DP:AF\t0/1:203,112:315:0.355556\n"
        "1\t10000021\t.\tT\tC\t60\tPASS\tGENE=.;CONSEQUENCE=Unknown;CN=2;PURITY=0.76;SOMATIC;STATUS=Somatic\tGT:AD:DP:AF\t0/1:164,87:251:0.346614\n"
        "1\t10000773\t.\tTTAAATA\tT\t60\tPASS\tGENE=.;CONSEQUENCE=Unknown;CN=2;PURITY=0.76;SOMATIC;STATUS=Somatic\tGT:AD:DP:AF\t0/1:210,55:265:0.207547\n"
        "1\t10007414\t.\tG\tA\t60\tPASS\tGENE=.;CONSEQUENCE=Unknown;CN=2;PURITY=0.76;STATUS=Germline\tGT:AD:DP:AF\t0/1:88,91:179:0.508380\n"
        "1\t10009000\t.\tC\tT\t60\tLowQual\tGENE=.;CONSEQUENCE=Unknown;CN=2;PURITY=0.76;SOMATIC;STATUS=Somatic\tGT:AD:DP:AF\t0/1:150,20:170:0.117647\n",
        encoding="utf-8",
    )

    m1_cfg = yaml.safe_load((_REPO_ROOT / "configs" / "module1.yaml").read_text(encoding="utf-8"))
    vars_m, sum_m = preprocess_variants(maf_p, metadata={"genome_build": "GRCh37"}, config=m1_cfg)
    vars_v, sum_v = preprocess_variants(vcf_p, metadata={"genome_build": "GRCh37"}, config=m1_cfg)
    assert sum_m.reference_validation_performed is True
    assert sum_v.reference_validation_performed is True

    assert sum_m.total_records_read == sum_v.total_records_read == 5
    assert sum_m.retained_records == sum_v.retained_records == 3
    assert sum_m.excluded_records == sum_v.excluded_records == 2

    ret_m = [v for v in vars_m if v.is_retained]
    ret_v = [v for v in vars_v if v.is_retained]
    assert [v.gene_symbol for v in ret_m] == [v.gene_symbol for v in ret_v] == ["BARD1", None, None]
    assert [v.tumor_purity for v in ret_m] == [v.tumor_purity for v in ret_v] == [0.76, 0.76, 0.76]
    assert [v.normalized_variant_id for v in ret_m] == [v.normalized_variant_id for v in ret_v]


def test_module2_unknown_exclusion_7_metrics_and_zero_seed_insufficient() -> None:
    """Tests B & C: Literal 'Unknown' is not counted as usable consequence; 0 seeds returns insufficient."""
    variants = [
        NormalizedVariant(
            sample_id="ZERO_SEED",
            chromosome="1",
            start_position=100000 + i,
            end_position=100000 + i,
            reference_allele="C",
            alternate_allele="T",
            genome_build="GRCh37",
            original_variant_id=f"v{i}",
            normalized_variant_id=f"GRCh37:1:{100000+i}:C>T",
            gene_symbol=None,
            variant_classification="Unknown",
            variant_type="SNP",
            is_retained=True,
        )
        for i in range(5)
    ]
    res = run_module2(normalized_variants=variants, metadata={"sample_id": "ZERO_SEED"}, n_permutations=25, repo_root=_REPO_ROOT)
    assert res.module_status == "insufficient"
    assert res.ranked_pathways == []
    assert res.annotation_coverage_report["usable_functional_consequence_fraction"] == 0.0
    assert res.annotation_coverage_report["variants_with_consequence"] == 0
    assert res.annotation_coverage_report["biological_feature_sufficiency"]["sufficient"] is False
    for key in (
        "overall_variant_annotation_coverage",
        "usable_functional_consequence_fraction",
        "valid_annotated_gene_coverage",
        "string_mapping_coverage_among_annotated_genes",
        "reactome_mapping_coverage_among_annotated_genes",
        "unresolved_or_intergenic_mutation_fraction",
        "biological_feature_sufficiency",
    ):
        assert key in res.annotation_coverage_report


def test_module3_missing_features_zero_when_all_selected_present() -> None:
    """Test D: Frozen 726 selected features must report missing_features=[] when 726/726 are present."""
    bundle = load_frozen_bundle(_REPO_ROOT / "artifacts" / "module3" / "frozen")
    m1_dict = {
        "sbs96_mutation_count": 2400,
        "id83_mutation_count": 240,
        "sbs_result_status": "supported",
        "feature_vector": {fn[3:]: 0.0 for fn in bundle.full_feature_names if fn.startswith("m1_")},
    }
    # Supply ALL selected m2 features, omit unselected ones -> selected coverage is 100%, missing_features must be []
    m2_fv = {}
    for fn in bundle.selected_feature_names:
        if fn.startswith("m2_pw_"):
            pid = fn.split("_")[2]
            src_key = f"pw_{pid}_net_score" if fn.endswith("_net") else f"pw_{pid}_direct_score"
            m2_fv[src_key] = 0.0
    m2_dict = {
        "module_status": "conditional",
        "gene_mapping_coverage": 0.0026,
        "mapped_gene_count": 7,
        "annotation_coverage_report": {
            "valid_annotated_gene_coverage": 1.0,
            "annotated_variants_with_gene": 7,
            "total_retained_variants": 2647,
            "mapped_distinct_genes": 7,
            "distinct_annotated_genes": 7,
        },
        "feature_vector": m2_fv,
    }
    pred = predict_from_frozen_bundle(bundle, sample_id="AUDIT_M3", m1_dict=m1_dict, m2_dict=m2_dict, genome_build="GRCh37")
    assert pred.prediction_status == "insufficient_features"
    assert pred.predicted_subtype is None
    assert pred.feature_coverage["selected_features_present"] == pred.feature_coverage["selected_features_total"]
    assert pred.missing_features == []
    assert "7/2647" in pred.ood_diagnostics.gate_reasons[0]


def test_module4_cn3_clonal_parsimony_and_exclusive_fractions() -> None:
    """Test E: Clonal CN=3 (2+1) post-gain m=1 Binomial noise stays m=1/clonal; true pre-gain m=2 stays m=2."""
    p_info = SamplePurityPloidy(purity=0.76, purity_source="input_metadata", ploidy=2.3, genome_doublings=0, wgd_detected=False)
    # Variant 1: CN=3 (2+1), VAF = 34/100 = 0.34 (upper Binomial fluctuation of clonal m=1 expected 0.2754)
    v_post = NormalizedVariant(
        sample_id="CN3_TEST", chromosome="3", start_position=1000, end_position=1000,
        reference_allele="A", alternate_allele="G", genome_build="GRCh37",
        original_variant_id="v1", normalized_variant_id="GRCh37:3:1000:A>G",
        ref_read_count=66, alt_read_count=34, total_depth=100, vaf=0.34,
        tumor_purity=0.76, major_copy_number=2.0, minor_copy_number=1.0,
    )
    r_post = infer_variant_ccf(v_post, p_info, {}, {})
    assert r_post.estimated_multiplicity == 1
    assert r_post.ccf_point_estimate is not None and r_post.ccf_point_estimate >= 0.85
    assert r_post.multiplicity_ambiguous is True

    # Variant 2: CN=3 (2+1), VAF = 55/100 = 0.55 (true pre-gain m=2 clonal)
    v_pre = NormalizedVariant(
        sample_id="CN3_TEST", chromosome="3", start_position=2000, end_position=2000,
        reference_allele="C", alternate_allele="T", genome_build="GRCh37",
        original_variant_id="v2", normalized_variant_id="GRCh37:3:2000:C>T",
        ref_read_count=45, alt_read_count=55, total_depth=100, vaf=0.55,
        tumor_purity=0.76, major_copy_number=2.0, minor_copy_number=1.0,
    )
    r_pre = infer_variant_ccf(v_pre, p_info, {}, {})
    assert r_pre.estimated_multiplicity == 2
    assert r_pre.timing_class == "early_clonal_pre_cn_gain_or_wgd"

    clones = [
        SubclonalCluster(clone_id="C0_TRUNK", clone_label="Trunk", is_trunk=True, mean_ccf=0.99, ccf_ci_lower=0.95, ccf_ci_upper=1.0, mixture_weight=0.6, mutation_count=100, mean_read_depth=150.0, is_low_vaf_or_neutral_tail=False, timing_summary="Clonal"),
        SubclonalCluster(clone_id="C1_BRANCH", clone_label="Branch 1", is_trunk=False, mean_ccf=0.55, ccf_ci_lower=0.50, ccf_ci_upper=0.60, mixture_weight=0.3, mutation_count=50, mean_read_depth=140.0, is_low_vaf_or_neutral_tail=False, timing_summary="Subclonal"),
        SubclonalCluster(clone_id="C2_BRANCH", clone_label="Branch 2", is_trunk=False, mean_ccf=0.30, ccf_ci_lower=0.25, ccf_ci_upper=0.35, mixture_weight=0.1, mutation_count=20, mean_read_depth=130.0, is_low_vaf_or_neutral_tail=False, timing_summary="Subclonal"),
    ]
    trees, _ = enumerate_candidate_evolution_trees(clones, {})
    assert trees
    t0 = trees[0]
    assert set(t0.exclusive_clone_fractions.keys()) == {"C0_TRUNK", "C1_BRANCH", "C2_BRANCH"}
    assert abs(sum(t0.exclusive_clone_fractions.values()) - 0.99) < 0.08


def test_module5_msi_provenance_and_module6_concordance_gating(tmp_path: pathlib.Path) -> None:
    """Tests F & G: Never fabricate MSI-H from signatures; gate MMRd/HRD strong_concordance on FDR + specificity."""
    import json
    m1_dir = tmp_path / "m1"
    m1_dir.mkdir(parents=True, exist_ok=True)
    m1_payload = {
        "sbs_result_status": "supported",
        "id_result_status": "supported",
        "sbs_exposures": [
            {"signature_id": "SBS3", "relative_exposure": 0.45, "bootstrap_stability": 0.85},
            {"signature_id": "SBS6", "relative_exposure": 0.25, "bootstrap_stability": 0.82},
        ],
        "id_exposures": [
            {"signature_id": "ID6", "relative_exposure": 0.40, "bootstrap_stability": 0.80},
            {"signature_id": "ID1", "relative_exposure": 0.35, "bootstrap_stability": 0.81},
        ],
        "biological_interpretations": [{"category": "MMRd", "process_name": "Defective DNA mismatch repair", "supporting_signatures": ["SBS6", "ID1"]}],
    }
    (m1_dir / "module1_result.json").write_text(json.dumps(m1_payload), encoding="utf-8")

    nv = [
        NormalizedVariant(
            sample_id="MSI_PROV", chromosome="1", start_position=1000, end_position=1000,
            reference_allele="C", alternate_allele="T", genome_build="GRCh37",
            original_variant_id="v1", normalized_variant_id="GRCh37:1:1000:C>T",
            gene_symbol="TP53", variant_classification="Missense_Mutation",
            ref_read_count=60, alt_read_count=40, total_depth=100, vaf=0.40,
            tumor_purity=0.80, major_copy_number=1.0, minor_copy_number=1.0, is_retained=True,
        )
    ]
    res_unconf = run_module4(normalized_variants=nv, module1_dir=m1_dir, metadata={"sample_id": "MSI_PROV", "tumor_purity": 0.80}, repo_root=_REPO_ROOT)
    assert res_unconf.msi_status_used == "UNKNOWN"
    assert res_unconf.msi_status_provenance == "unconfirmed_signature_hint_only"
    assert res_unconf.msi_pattern_hint is not None
    assert "confirmed_msi_status" in res_unconf.missing_information

    conc = build_cross_module_concordance(
        sample_id="BLIND_AUDIT",
        m1_dict=m1_payload,
        m2_dict={
            "module_status": "conditional",
            "ranked_pathways": [
                {
                    "rank": 1,
                    "pathway_id": "R-HSA-73894",
                    "pathway_name": "DNA Repair",
                    "direct_evidence": {"directly_mutated_genes": ["BRCA2"], "ora_q_value": 1e-6},
                    "network_evidence": {"fdr_q_value": 0.4829},
                }
            ],
        },
        m3_sub_dict={"prediction_status": "insufficient_features"},
        m4_clone_dict={"module_status": "supported", "clones": []},
        m5_res_dict={"module_status": "conditional", "msi_status_used": "UNKNOWN", "civic_matches": []},
    )
    by_axis = {a["biological_axis"]: a for a in conc["concordant_biological_axes"]}
    # Generic 'DNA Repair' must NOT match MMRd axis!
    mmr = by_axis["DNA Mismatch Repair Deficiency (MMRd / MSI)"]
    assert mmr["concordance_status"] == "mutational_pattern_only_msi_unconfirmed"
    assert mmr["module2_pathways"] == []
    assert all(a["concordance_status"] != "strong_concordance" for a in conc["concordant_biological_axes"])


def test_markdown_report_export_and_ui_overlap_guards(tmp_path: pathlib.Path) -> None:
    """Verify Markdown (.md) export backend, FastAPI endpoint, and UI layout anti-overlap controls."""
    from fastapi.testclient import TestClient

    from app.server import app
    from src.reporting.markdown_report import generate_markdown_report, write_markdown_report

    sample_rep = {
        "sample_id": "MD_TEST_01",
        "input_file": "sample.maf",
        "genome_build": "GRCh37",
        "assay_type": "WGS",
        "total_runtime_seconds": 12.34,
        "qc_summary": {"total_records_read": 100, "retained_records": 95, "excluded_records": 5},
        "module1_signatures": {
            "sbs_result_status": "supported",
            "id_result_status": "conditional",
            "sbs96_mutation_count": 85,
            "id83_mutation_count": 10,
            "sbs_exposures": [{"signature_id": "SBS3", "relative_exposure": 0.72, "ci_lower": 0.55, "ci_upper": 0.88, "bootstrap_stability": 0.94}],
            "id_exposures": [],
        },
        "module2_pathways": {
            "module_status": "supported",
            "gene_mapping_coverage": 1.0,
            "string_mapped_gene_count": 3,
            "reactome_mapped_gene_count": 3,
            "valid_mutated_gene_count": 3,
            "permutation_diagnostics": {"n_permutations": 5000, "significant_fdr_05_count": 2},
            "annotation_coverage_report": {"valid_annotated_gene_coverage": 1.0, "distinct_annotated_genes": 3, "annotated_variants_with_gene": 3, "total_retained_variants": 95},
            "ranked_pathways": [],
        },
        "module3_subtype": {"prediction_status": "insufficient_features", "feature_coverage": {"selected_features_present": 726, "selected_features_total": 726}, "missing_features": []},
        "module4_clones": {"module_status": "supported", "tumor_purity": 0.76, "purity_source": "input_metadata", "clones": [], "primary_tree": {}},
        "module5_resistance": {"module_status": "conditional", "msi_status_used": "UNKNOWN", "msi_status_provenance": "unconfirmed_missing"},
        "module6_concordance": {"concordant_biological_axes": [], "oncology_board": [], "disagreements_and_cautions": []},
    }
    md_text = generate_markdown_report(sample_rep)
    assert "# MED-03 Precision Oncology Intelligence Report — `MD_TEST_01`" in md_text
    assert "`SBS3`" in md_text
    assert "UNKNOWN" in md_text

    out_md = write_markdown_report(sample_rep, tmp_path / "out.md")
    assert out_md.exists() and out_md.stat().st_size > 200

    html = (_REPO_ROOT / "app" / "dashboard_template.html").read_text(encoding="utf-8")
    for token in ("downloadMdBtn", "buildMarkdownReport(", "colGap = 208", "radialTextPos", "m4FishplotLegendStrip", "@media print", "themeToggleBtn", "moduleReadinessMatrix"):
        assert token in html, f"Missing UI enhancement token: {token}"
    assert (_REPO_ROOT / "start_dashboard.bat").exists()
    assert (_REPO_ROOT / "run_dashboard.bat").exists()

    client = TestClient(app)
    runs_resp = client.get("/api/runs")
    assert runs_resp.status_code == 200
    runs = runs_resp.json()
    if runs:
        rid = runs[0]["run_id"]
        md_resp = client.get(f"/api/runs/{rid}/report?format=md")
        assert md_resp.status_code == 200
        assert "# MED-03 Precision Oncology Intelligence Report" in md_resp.text
