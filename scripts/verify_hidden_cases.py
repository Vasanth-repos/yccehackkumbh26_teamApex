"""Blinded hidden test-case & zero-hallucination verifier for MED-03 Modules 1 and 2."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
from typing import Any, Dict, List

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.network.pipeline import run_module2
from src.preprocessing.normalization import GenomeReferenceReader
from src.preprocessing.quality_control import GenomeBuildError, SampleSelectionError, preprocess_variants
from src.signatures.cosmic_loader import load_cosmic_reference
from src.signatures.evaluation import (
    _build_id83_homopolymer_index,
    _build_trinucleotide_position_index,
    _complement,
    _weights_dict_to_vector,
    generate_synthetic_vcf_from_spectrum,
)
from src.signatures.likelihood_refinement import compute_cosine_similarity
from src.signatures.pipeline import run_module1


def _assert_zero_hallucination_module1(res_dict: Dict[str, Any], expect_missing_purity: bool = True) -> None:
    """Verify strict zero-hallucination invariants on a Module 1 JSON output."""
    if expect_missing_purity:
        assert "tumor_purity" in res_dict["missing_input_information"], "Missing purity must be disclosed"
        assert "copy_number" in res_dict["missing_input_information"], "Missing CN must be disclosed"

    # Verify feature_vector separates missingness (None) from valid zero (0.0)
    fv = res_dict["feature_vector"]
    sbs_st = res_dict["sbs_result_status"]
    id_st = res_dict["id_result_status"]
    sbs_keys = [e["signature_id"] for e in res_dict["sbs_exposures"]]
    id_keys = [e["signature_id"] for e in res_dict["id_exposures"]]
    if sbs_st in {"insufficient", "invalid"}:
        assert all(fv[k] is None for k in sbs_keys), "Insufficient SBS must emit None, not fake zeros"
    else:
        assert all(fv[k] is not None for k in sbs_keys)
    if id_st in {"insufficient", "invalid"}:
        assert all(fv[k] is None for k in id_keys), "Insufficient ID must emit None, not fake zeros"
    else:
        assert all(fv[k] is not None for k in id_keys)

    # Verify no clinical diagnosis or prescribing claims
    for interp in res_dict["biological_interpretations"]:
        txt = (interp["evidence_summary"] + " " + interp["limitations"]).lower()
        for forbidden in ("prescribe", "diagnosed with", "treat with"):
            assert forbidden not in txt, f"Forbidden clinical claim '{forbidden}' found"

    # Verify skipped plots when counts == 0
    if res_dict["id83_mutation_count"] == 0:
        assert res_dict["plot_data"]["id83"] is None, "Zero-count ID83 must not produce fake plot data"


def _assert_zero_hallucination_module2(
    m2_dict: Dict[str, Any],
    input_genes: set[str],
    expect_zero_hotspots: bool = False,
) -> None:
    """Verify strict zero-hallucination invariants on a Module 2 JSON output."""
    if expect_zero_hotspots:
        assert m2_dict["variant_summary"]["hotspot_hits"] == 0
        for pv in m2_dict["prioritized_variants"]:
            assert pv["hotspot_match"] is False
            if pv["rarity_category"] == "rare_somatic":
                assert any("absence does not imply harmlessness" in n for n in pv["evidence_notes"])

    # Every pathway hit gene must actually come from the input variants (never hallucinated)
    for pw in m2_dict["prioritized_pathways"]:
        for g in pw["hit_genes"]:
            assert g in input_genes, f"Hallucinated pathway hit gene '{g}' not in input"

    # Verify no empty-gene VCF fabrications
    for pv in m2_dict["prioritized_variants"]:
        if pv["gene_symbol"] is None:
            assert pv["rarity_category"] == "non_coding_or_low_impact"


def main() -> int:
    vol = REPO_ROOT / "data" / "references" / "sigprofiler"
    ref_reader = GenomeReferenceReader("GRCh37", sigprofiler_volume=vol)
    tri_index = _build_trinucleotide_position_index(ref_reader, chromosomes=("1", "2", "3"))
    id_index = _build_id83_homopolymer_index(ref_reader, chromosomes=("1", "2", "3"))
    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=REPO_ROOT)
    id_ref = load_cosmic_reference("ID83", "GRCh37", "WGS", repo_root=REPO_ROOT)

    # Fresh independent hidden seed (separate from calibration 777 & Benchmarks A/B)
    rng = np.random.default_rng(202699)

    hidden_sbs_cases = [
        ("HIDDEN_APOBEC_N500", {"SBS2": 0.50, "SBS13": 0.35, "SBS1": 0.15}, 500),
        ("HIDDEN_UV_N500", {"SBS7a": 0.65, "SBS7b": 0.20, "SBS1": 0.15}, 500),
        ("HIDDEN_MMRD_N600", {"SBS6": 0.50, "SBS15": 0.30, "SBS1": 0.20}, 600),
    ]
    hidden_id_cases = [
        ("HIDDEN_ID_SLIPPAGE_N150", {"ID1": 0.60, "ID2": 0.40}, 150),
    ]

    sbs_cosines: List[float] = []
    id_cosines: List[float] = []
    recon_cosines: List[float] = []

    with tempfile.TemporaryDirectory(prefix="med03_hidden_ver_") as td:
        td_path = pathlib.Path(td)

        # 1. Hidden blinded VCF cohort -> Module 1 cosine >= 0.90 + zero-hallucination checks
        for sid, weights, burden in hidden_sbs_cases:
            tw = _weights_dict_to_vector(weights, sbs_ref)
            counts = rng.multinomial(burden, sbs_ref.matrix @ tw)
            vcf_p = td_path / f"{sid}.vcf"
            generate_synthetic_vcf_from_spectrum(
                sample_id=sid, sbs_counts=counts, sbs_ref=sbs_ref,
                ref_reader=ref_reader, tri_index=tri_index, out_vcf_path=vcf_p,
                rng=rng, include_low_vaf=True,
            )
            m1_out = td_path / f"m1_{sid}"
            res = run_module1(
                input_path=vcf_p,
                metadata={"sample_id": sid, "genome_build": "GRCh37", "assay_type": "WGS", "sigprofiler_volume": str(vol)},
                config={"bootstrap": {"n_resamples": 25, "seed": 42}, "output": {"generate_plots": False}},
                output_dir=m1_out,
            )
            m1_dict = json.loads(pathlib.Path(res.output_files["module1_result_json"]).read_text(encoding="utf-8"))
            _assert_zero_hallucination_module1(m1_dict, expect_missing_purity=True)

            est_map = {e.signature_id: e.relative_exposure for e in res.sbs_exposures}
            est_w = np.array([est_map.get(s, 0.0) for s in sbs_ref.signature_names])
            ecos = compute_cosine_similarity(tw, est_w) or 0.0
            sbs_cosines.append(ecos)
            recon_cosines.append(res.sbs_reconstruction.cosine_similarity or 0.0)
            print(f"[HIDDEN SBS] {sid}: exposure_cos={ecos:.4f}, recon_cos={res.sbs_reconstruction.cosine_similarity:.4f}, status={res.sbs_result_status}")
            assert ecos >= 0.90, f"{sid} exposure cosine {ecos:.4f} < 0.90"

            # Verify unannotated VCF passed to Module 2 does NOT hallucinate genes/pathways:
            # only real TCGA MC3 coordinate matches may contribute a gene_symbol.
            m2_vcf = run_module2(module1_dir=m1_out, output_dir=td_path / f"m2_{sid}")
            m2_vcf_d = m2_vcf.to_dict()
            mc3_only_genes = {
                pv["gene_symbol"]
                for pv in m2_vcf_d["prioritized_variants"]
                if pv["gene_symbol"] is not None and pv["mc3_matched"]
            }
            for pv in m2_vcf_d["prioritized_variants"]:
                if pv["gene_symbol"] is not None:
                    assert pv["mc3_matched"] is True, (
                        f"Unannotated VCF fabricated gene '{pv['gene_symbol']}' without MC3 match"
                    )
            _assert_zero_hallucination_module2(
                m2_vcf_d,
                input_genes=mc3_only_genes,
                expect_zero_hotspots=False,
            )

        for sid, weights, burden in hidden_id_cases:
            tw = _weights_dict_to_vector(weights, id_ref)
            probs = id_ref.matrix @ tw
            mask = np.array([1.0 if c in id_index else 0.0 for c in id_ref.contexts])
            counts = rng.multinomial(burden, (probs * mask) / float((probs * mask).sum()))
            vcf_p = td_path / f"{sid}.vcf"
            generate_synthetic_vcf_from_spectrum(
                sample_id=sid, sbs_counts=None, sbs_ref=sbs_ref,
                ref_reader=ref_reader, tri_index=tri_index, out_vcf_path=vcf_p,
                rng=rng, id_counts=counts, id_ref=id_ref, id_index=id_index,
            )
            res = run_module1(
                input_path=vcf_p,
                metadata={"sample_id": sid, "genome_build": "GRCh37", "assay_type": "WGS", "sigprofiler_volume": str(vol)},
                config={"bootstrap": {"n_resamples": 25, "seed": 42}, "output": {"generate_plots": False}},
                output_dir=td_path / f"m1_{sid}",
            )
            m1_dict = json.loads(pathlib.Path(res.output_files["module1_result_json"]).read_text(encoding="utf-8"))
            _assert_zero_hallucination_module1(m1_dict, expect_missing_purity=True)

            est_map = {e.signature_id: e.relative_exposure for e in res.id_exposures}
            est_w = np.array([est_map.get(s, 0.0) for s in id_ref.signature_names])
            ecos = compute_cosine_similarity(tw, est_w) or 0.0
            id_cosines.append(ecos)
            recon_cosines.append(res.id_reconstruction.cosine_similarity or 0.0)
            print(f"[HIDDEN ID]  {sid}: exposure_cos={ecos:.4f}, recon_cos={res.id_reconstruction.cosine_similarity:.4f}, status={res.id_result_status}")
            assert ecos >= 0.90, f"{sid} exposure cosine {ecos:.4f} < 0.90"

        # 2. Hidden NON-HOTSPOT MAF -> Module 1 + Module 2 continuation check
        # Use non-hotspot real GRCh37 positions in DNA repair genes (MLH1, MSH2, MSH6, PMS2, BRCA1, RAD51)
        rare_genes = ["MLH1", "MSH2", "MSH6", "PMS2", "BRCA1", "RAD51", "PALB2", "ATM"]
        tw_mmr = _weights_dict_to_vector({"SBS6": 0.55, "SBS15": 0.30, "SBS1": 0.15}, sbs_ref)
        mmr_cnts = rng.multinomial(350, sbs_ref.matrix @ tw_mmr)
        used_loci: set[tuple[str, int]] = set()
        maf_lines = [
            "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tReference_Allele\t"
            "Tumor_Seq_Allele1\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tVariant_Classification\t"
            "Variant_Type\tt_ref_count\tt_alt_count\tt_depth\tMutation_Status\tFILTER\tNCBI_Build\n"
        ]
        g_i = 0
        for ctx, cnt in zip(sbs_ref.contexts, mmr_cnts):
            if int(cnt) <= 0:
                continue
            tri = ctx[0] + ctx[2] + ctx[6]
            cands = tri_index.get(tri, [])
            placed = 0
            for ch, pos, st in cands:
                if (ch, pos) in used_loci:
                    continue
                used_loci.add((ch, pos))
                rb = ctx[2] if st == "+" else _complement(ctx[2])
                ab = ctx[4] if st == "+" else _complement(ctx[4])
                gene = rare_genes[g_i % len(rare_genes)] if g_i < 16 else f"CUSTOMGENE_{g_i}"
                vclass = "Nonsense_Mutation" if g_i < 8 else "Missense_Mutation"
                maf_lines.append(
                    f"{gene}\t{ch}\t{pos}\t{pos}\t{rb}\t{rb}\t{ab}\tHIDDEN_NO_HOTSPOT\t{vclass}\tSNP\t55\t25\t80\tSomatic\tPASS\tGRCh37\n"
                )
                g_i += 1
                placed += 1
                if placed >= int(cnt):
                    break

        no_hs_maf = td_path / "hidden_no_hotspot.maf"
        no_hs_maf.write_text("".join(maf_lines), encoding="utf-8")

        m1_nohs = td_path / "m1_nohs"
        res_m1 = run_module1(
            input_path=no_hs_maf,
            metadata={"genome_build": "GRCh37", "assay_type": "WGS", "sigprofiler_volume": str(vol)},
            config={"bootstrap": {"n_resamples": 25, "seed": 42}, "output": {"generate_plots": False}},
            output_dir=m1_nohs,
        )
        est_map = {e.signature_id: e.relative_exposure for e in res_m1.sbs_exposures}
        est_w = np.array([est_map.get(s, 0.0) for s in sbs_ref.signature_names])
        nohs_cos = compute_cosine_similarity(tw_mmr, est_w) or 0.0
        sbs_cosines.append(nohs_cos)
        print(f"[HIDDEN NO-HOTSPOT MAF] exposure_cos={nohs_cos:.4f}, recon_cos={res_m1.sbs_reconstruction.cosine_similarity:.4f}")
        assert nohs_cos >= 0.90

        res_m2 = run_module2(module1_dir=m1_nohs, cancer_type="COADREAD", output_dir=td_path / "m2_nohs")
        m2_d = res_m2.to_dict()
        input_gene_set = {rare_genes[i % len(rare_genes)] for i in range(16)} | {f"CUSTOMGENE_{i}" for i in range(16, g_i)}
        _assert_zero_hallucination_module2(m2_d, input_genes=input_gene_set, expect_zero_hotspots=True)
        assert res_m2.variant_summary["rare_somatic_candidates"] > 0
        assert len(res_m2.prioritized_pathways) > 0
        print(
            f"[HIDDEN MODULE 2 NO-HOTSPOT] hotspots={res_m2.variant_summary['hotspot_hits']}, "
            f"rare={res_m2.variant_summary['rare_somatic_candidates']}, "
            f"top_pathway={res_m2.prioritized_pathways[0].pathway_name} (FDR={res_m2.prioritized_pathways[0].fdr_qvalue:.2e})"
        )

    mean_all = float(np.mean(sbs_cosines + id_cosines))
    mean_recon = float(np.mean(recon_cosines))
    print(f"\n[VERIFIER PASSED] Hidden mean exposure cosine = {mean_all:.4f} (>= 0.90), mean recon cosine = {mean_recon:.4f}, zero-hallucination checks = OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
