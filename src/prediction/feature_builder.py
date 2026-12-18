"""Reproducible cohort feature extraction using real Module 1 & Module 2 math (Tasks 7-10)."""

from __future__ import annotations

import gzip
import json
import pathlib
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.pathways.graph_builder import PathwayReferenceAssets, build_and_cache_pathway_references
from src.pathways.pathway_scoring import build_normalized_pathway_weight_matrix, compute_raw_network_pathway_scores
from src.pathways.pipeline import load_module2_config
from src.pathways.rwr import run_rwr
from src.pathways.variant_weighting import score_variants_and_aggregate_genes
from src.prediction.feature_validation import (
    compute_feature_schema_sha256,
    save_feature_schema,
)
from src.preprocessing.quality_control import preprocess_variants
from src.schemas.variants import NormalizedVariant
from src.signatures.cosmic_loader import (
    CANONICAL_ID83_CONTEXTS,
    CANONICAL_SBS96_CONTEXTS,
    load_cosmic_reference,
)
from src.signatures.likelihood_refinement import refine_multinomial_mle
from src.signatures.matrix_generator import _align_matrix_series, _write_spmg_vcf
from src.signatures.nnls_fitter import fit_nnls
from src.signatures.pipeline import load_module1_config

_SYNONYMOUS_TERMS = {"silent", "synonymous_variant", "synonymous", "synonymous_snv"}


def compute_top10_oncogene_features(
    retained_variants: List[NormalizedVariant],
    oncogenes: List[str],
) -> Dict[str, Optional[float]]:
    """Binary somatic coding mutation indicators for the predefined Top-10 canonical oncogenes."""
    if not retained_variants:
        return {f"top10_{g}": None for g in oncogenes}
    has_any_gene = any(v.gene_symbol for v in retained_variants)
    if not has_any_gene:
        return {f"top10_{g}": None for g in oncogenes}

    mutated_non_syn: Set[str] = set()
    for v in retained_variants:
        if not v.gene_symbol:
            continue
        cons_l = (v.variant_classification or "").strip().lower()
        if cons_l in _SYNONYMOUS_TERMS:
            continue
        mutated_non_syn.add(v.gene_symbol.strip().upper())

    return {f"top10_{g}": (1.0 if g.upper() in mutated_non_syn else 0.0) for g in oncogenes}


def extract_cohort_features(
    repo_root: pathlib.Path,
    cohort_df: pd.DataFrame,
    cfg: Dict[str, Any],
    chunk_size: int = 500,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute real Module 1 + Module 2 + Top-10 Oncogene feature extraction on TCGA MC3 cohort.

    Uses the exact shared preprocessing, SPMG WES matrix generator, Stage 1/2 COSMIC
    v3.6 decomposition, and STRING v12.5 RWR + Reactome aggregation implementations.
    """
    from SigProfilerMatrixGenerator.scripts import SigProfilerMatrixGeneratorFunc as matGen

    t0 = time.perf_counter()
    ds_cfg = cfg.get("datasets", {})
    mc3_path = repo_root / str(ds_cfg.get("mc3_maf", "mc3.v0.2.8.PUBLIC.maf.gz"))
    feat_dir = repo_root / str(ds_cfg.get("artifacts_dir", "artifacts/module3")) / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)

    m1_cfg = load_module1_config()
    m2_cfg = load_module2_config()

    sbs_ref = load_cosmic_reference("SBS96", "GRCh37", "WES", config=m1_cfg, repo_root=repo_root)
    id_ref = load_cosmic_reference("ID83", "GRCh37", "WES", config=m1_cfg, repo_root=repo_root)
    m2_assets: PathwayReferenceAssets = build_and_cache_pathway_references(repo_root, config=m2_cfg)

    pw_cfg = m2_cfg.get("pathways", {})
    size_exp = float(pw_cfg.get("score_exponent_size_norm", 1.0))
    norm_pw_mat = build_normalized_pathway_weight_matrix(m2_assets, size_norm_exponent=size_exp)
    deg_map = {m2_assets.genes[i]: int(m2_assets.degree[i]) for i in range(len(m2_assets.genes))}
    wdeg_map = {m2_assets.genes[i]: float(m2_assets.weighted_degree[i]) for i in range(len(m2_assets.genes))}
    len_map = {m2_assets.genes[i]: int(m2_assets.gene_length_bp[i]) for i in range(len(m2_assets.genes))}
    rwr_cfg = m2_cfg.get("rwr", {})
    restart_p = float(rwr_cfg.get("restart_probability", 0.50))
    rwr_tol = float(rwr_cfg.get("tolerance", 1e-6))
    rwr_max_it = int(rwr_cfg.get("max_iterations", 1000))
    weighting_cfg = m2_cfg.get("variant_weighting", {})
    min_pw_sz = int(pw_cfg.get("min_pathway_size", 5))
    max_pw_sz = int(pw_cfg.get("max_pathway_size", 500))

    target_samples = set(cohort_df["sample_id"].astype(str).tolist())
    spmg_vol = repo_root / str(m1_cfg.get("references", {}).get("sigprofiler_volume", "data/references/sigprofiler"))
    min_sbs_insuff = int(m1_cfg.get("fitting", {}).get("sbs96", {}).get("min_mutations_insufficient", 20))
    min_id_insuff = int(m1_cfg.get("fitting", {}).get("id83", {}).get("min_mutations_insufficient", 10))
    top10_genes = [str(g).strip().upper() for g in cfg.get("top10_oncogenes", {}).get("genes", [])]

    # 1. Stream MC3 once into a filtered MAF containing strictly the eligible cohort barcodes, then run shared preprocess_variants
    by_sample: Dict[str, List[NormalizedVariant]] = {s: [] for s in target_samples}
    with tempfile.TemporaryDirectory(prefix="med03_cohort_prep_") as tmp_prep:
        filt_maf = pathlib.Path(tmp_prep) / "cohort_mc3_filtered.maf"
        with gzip.open(mc3_path, "rt", encoding="utf-8", errors="replace") as fin, open(
            filt_maf, "wt", encoding="utf-8", newline=""
        ) as fout:
            hdr = fin.readline()
            fout.write(hdr)
            idx_sb = hdr.rstrip("\r\n").split("\t").index("Tumor_Sample_Barcode")
            for line in fin:
                parts = line.split("\t", idx_sb + 2)
                if parts[idx_sb].strip() in target_samples:
                    fout.write(line)

        all_norm, _ = preprocess_variants(
            input_path=filt_maf,
            metadata={"genome_build": "GRCh37", "assay_type": "WES"},
            config=m1_cfg,
        )
        for nv in all_norm:
            if nv.is_retained and nv.sample_id in by_sample:
                by_sample[nv.sample_id].append(nv)

    # 2. Batch SigProfilerMatrixGenerator across sample VCF chunks (identical VCF writing + exome=True to matrix_generator.py)
    ordered_samples = sorted(target_samples)
    sbs_vectors: Dict[str, pd.Series] = {}
    id_vectors: Dict[str, pd.Series] = {}
    excluded_structural_indels_gt200bp = 0
    n_chunks = (len(ordered_samples) + chunk_size - 1) // chunk_size

    for c_i, start in enumerate(range(0, len(ordered_samples), chunk_size), start=1):
        chunk_s = ordered_samples[start : start + chunk_size]
        print(f"[build_module3_features] SPMG chunk {c_i}/{n_chunks} ({len(chunk_s)} samples)...", flush=True)
        with tempfile.TemporaryDirectory(prefix="med03_spmg_chunk_") as td:
            in_dir = pathlib.Path(td) / "input"
            out_dir = pathlib.Path(td) / "spmg_out"
            in_dir.mkdir(parents=True, exist_ok=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            stem_to_sample: Dict[str, str] = {}
            any_written = False
            for sb in chunk_s:
                safe_stem = sb.replace(".", "_")
                stem_to_sample[sb] = safe_stem
                vcf_file = in_dir / f"{safe_stem}.vcf"
                # Exclude rare >200bp structural INDEL calls from SPMG only (avoids SPMG O(L^2) microhomology stall on 25-62kb MC3 alleles)
                spmg_vars = [
                    v for v in by_sample[sb]
                    if max(len(v.reference_allele), len(v.alternate_allele)) <= 200
                ]
                excluded_structural_indels_gt200bp += len(by_sample[sb]) - len(spmg_vars)
                snp_n, indel_n, _ = _write_spmg_vcf(spmg_vars, vcf_file, "GRCh37")
                if snp_n > 0 or indel_n > 0:
                    any_written = True

            raw_sbs = None
            raw_id = None
            if any_written:
                matrices = matGen.SigProfilerMatrixGeneratorFunc(
                    project="med03_cohort",
                    reference_genome="GRCh37",
                    path_to_input_files=str(in_dir),
                    exome=True,
                    bed_file=None,
                    chrom_based=False,
                    plot=False,
                    tsb_stat=False,
                    seqInfo=False,
                    volume=str(spmg_vol),
                    output_directory=str(out_dir),
                )
                if isinstance(matrices, dict):
                    raw_sbs = matrices.get("96")
                    raw_id = matrices.get("ID")

            for sb in chunk_s:
                st = stem_to_sample[sb]
                sbs_vectors[sb] = _align_matrix_series(raw_sbs, st, CANONICAL_SBS96_CONTEXTS, "SBS96")
                id_vectors[sb] = _align_matrix_series(raw_id, st, CANONICAL_ID83_CONTEXTS, "ID83")

    # 3. Build fixed feature schema & extract M1 + M2 + Baseline features per sample
    sig_names = [f"m1_{s}" for s in list(sbs_ref.signature_names) + list(id_ref.signature_names)]
    pw_ids = m2_assets.pathway_ids
    pw_net_names = [f"m2_pw_{pid}_net" for pid in pw_ids]
    pw_dir_names = [f"m2_pw_{pid}_dir" for pid in pw_ids]
    pathway_names = pw_net_names + pw_dir_names
    model_feature_names = sig_names + pathway_names
    baseline_names = [f"top10_{g}" for g in top10_genes]

    # Pre-build sparse Reactome direct-score operator (M x |Reactome|, bit-for-bit identical to direct_enrichment direct_score)
    all_r_genes = sorted(m2_assets.reactome.all_reactome_genes)
    r_gene_idx = {g: i for i, g in enumerate(all_r_genes)}
    dir_rows: List[int] = []
    dir_cols: List[int] = []
    dir_vals: List[float] = []
    has_r_members = np.zeros(len(pw_ids), dtype=bool)
    for m_i, pid in enumerate(pw_ids):
        pgenes = m2_assets.reactome.pathways[pid].genes
        sz = len(pgenes)
        if sz > 0:
            has_r_members[m_i] = True
            inv_sz = 1.0 / float(sz)
            for g in pgenes:
                gi = r_gene_idx.get(g)
                if gi is not None:
                    dir_rows.append(m_i)
                    dir_cols.append(gi)
                    dir_vals.append(inv_sz)
    reactome_dir_mat = sp.csr_matrix(
        (np.asarray(dir_vals, dtype=np.float64), (np.asarray(dir_rows), np.asarray(dir_cols))),
        shape=(len(pw_ids), len(all_r_genes)),
    )

    # Pre-allocate dense float32 arrays for fast low-memory Parquet assembly
    n_rows = len(ordered_samples)
    sbs_sigs = list(sbs_ref.signature_names)
    id_sigs = list(id_ref.signature_names)
    mat_m1 = np.full((n_rows, len(sig_names)), np.nan, dtype=np.float32)
    mat_m2_net = np.full((n_rows, len(pw_ids)), np.nan, dtype=np.float32)
    mat_m2_dir = np.full((n_rows, len(pw_ids)), np.nan, dtype=np.float32)
    mat_base = np.full((n_rows, len(baseline_names)), np.nan, dtype=np.float32)

    meta_rows: List[Dict[str, Any]] = []
    cohort_idx = cohort_df.set_index("sample_id")
    valid_sz = m2_assets.pathway_mapped_sizes > 0

    for r_i, sb in enumerate(ordered_samples):
        if (r_i + 1) % 500 == 0 or (r_i + 1) == n_rows:
            print(f"[build_module3_features] Extracted M1+M2 features for {r_i + 1}/{n_rows} samples...", flush=True)
        ret = by_sample[sb]
        c_info = cohort_idx.loc[sb]

        # Module 1 exact Stage 1 NNLS + Stage 2 Multinomial MLE (deterministic)
        sbs_cnt_vec = sbs_vectors[sb]
        sbs_tot = int(sbs_cnt_vec.sum())
        if sbs_tot >= min_sbs_insuff:
            nn_sbs = fit_nnls(sbs_cnt_vec, sbs_ref)
            ref_sbs = refine_multinomial_mle(nn_sbs, sbs_ref, config=m1_cfg)
            mat_m1[r_i, : len(sbs_sigs)] = ref_sbs.relative_exposures.astype(np.float32)

        id_cnt_vec = id_vectors[sb]
        id_tot = int(id_cnt_vec.sum())
        if id_tot >= min_id_insuff:
            nn_id = fit_nnls(id_cnt_vec, id_ref)
            ref_id = refine_multinomial_mle(nn_id, id_ref, config=m1_cfg)
            mat_m1[r_i, len(sbs_sigs) :] = ref_id.relative_exposures.astype(np.float32)

        # Top-10 Oncogene Baseline
        b_dict = compute_top10_oncogene_features(ret, top10_genes)
        for j, bn in enumerate(baseline_names):
            if b_dict[bn] is not None:
                mat_base[r_i, j] = np.float32(b_dict[bn])

        # Module 2 Weighting + Sparse CSR RWR + Direct Reactome (exact sparse formulation)
        ws = score_variants_and_aggregate_genes(
            retained_variants=ret,
            gene_mapper=m2_assets.gene_mapper,
            gene_degree_map=deg_map,
            gene_weighted_degree_map=wdeg_map,
            gene_length_bp_map=len_map,
            weighting_cfg=weighting_cfg,
        )
        seed_vec = np.zeros(len(m2_assets.genes), dtype=np.float64)
        r_seed_vec = np.zeros(len(all_r_genes), dtype=np.float64)
        for gs in ws.gene_seeds:
            if gs.in_string and gs.bounded_seed_score > 0.0:
                gi = m2_assets.gene_to_idx.get(gs.gene_symbol)
                if gi is not None:
                    seed_vec[gi] = float(gs.bounded_seed_score)
            ri = r_gene_idx.get(gs.gene_symbol)
            if ri is not None:
                r_seed_vec[ri] = float(gs.bounded_seed_score)

        is_empty_m2 = len(ret) == 0 or len(ws.gene_seeds) == 0
        if not is_empty_m2:
            rwr_res = run_rwr(m2_assets.transition_matrix, seed_vec, restart_prob=restart_p, tol=rwr_tol, max_iter=rwr_max_it)
            raw_pw = compute_raw_network_pathway_scores(norm_pw_mat, rwr_res.propagated)
            mat_m2_net[r_i, :] = np.where(valid_sz, raw_pw, np.nan).astype(np.float32)
            raw_dir = np.round(np.asarray(reactome_dir_mat.dot(r_seed_vec)).ravel(), 8)
            mat_m2_dir[r_i, :] = np.where(has_r_members, raw_dir, np.nan).astype(np.float32)

        meta_rows.append({
            "sample_id": sb,
            "patient_id": str(c_info["patient_id"]),
            "split": str(c_info["split"]),
            "subtype_label": str(c_info["subtype_label"]),
            "tcga_project": str(c_info["tcga_project"]),
            "sbs96_mutation_count": sbs_tot,
            "id83_mutation_count": id_tot,
            "gene_mapping_coverage": ws.annotation_coverage_report["gene_mapping_coverage_fraction"],
            "sbs_status": "supported" if sbs_tot >= 50 else ("conditional" if sbs_tot >= min_sbs_insuff else "insufficient"),
            "id_status": "supported" if id_tot >= 25 else ("conditional" if id_tot >= min_id_insuff else "insufficient"),
            "m2_mapped_genes": len(ws.gene_seeds),
        })

    # Assemble clean Parquet table & save schemas
    df_meta = pd.DataFrame(meta_rows)
    df_base = pd.DataFrame(mat_base, columns=baseline_names)
    df_m1 = pd.DataFrame(mat_m1, columns=sig_names)
    df_m2_net = pd.DataFrame(mat_m2_net, columns=pw_net_names)
    df_m2_dir = pd.DataFrame(mat_m2_dir, columns=pw_dir_names)
    full_df = pd.concat([df_meta, df_base, df_m1, df_m2_net, df_m2_dir], axis=1)

    full_df.to_parquet(feat_dir / "features.parquet", index=False)
    df_meta[["sample_id", "patient_id", "split", "subtype_label", "tcga_project"]].to_csv(
        feat_dir / "labels.tsv", sep="\t", index=False
    )

    ref_versions = {
        "cosmic": str(m1_cfg.get("cosmic", {}).get("version", "3.6")),
        "sbs_matrix": sbs_ref.internal_filename,
        "id_matrix": id_ref.internal_filename,
        "string_version": m2_assets.manifest["string_version"],
        "graph_sha256": m2_assets.manifest["graph_checksum_sha256"],
    }
    schema_sha = save_feature_schema(
        feat_dir / "feature_schema.json",
        feature_names=model_feature_names,
        sig_names=sig_names,
        pathway_names=pathway_names,
        reference_versions=ref_versions,
    )

    quality_report = {
        "n_samples": n_rows,
        "n_signature_features": len(sig_names),
        "n_pathway_features": len(pathway_names),
        "total_model_features": len(model_feature_names),
        "n_baseline_features": len(baseline_names),
        "feature_schema_sha256": schema_sha,
        "sbs_supported_or_conditional": int((df_meta["sbs96_mutation_count"] >= min_sbs_insuff).sum()),
        "id_supported_or_conditional": int((df_meta["id83_mutation_count"] >= min_id_insuff).sum()),
        "mean_gene_mapping_coverage": round(float(df_meta["gene_mapping_coverage"].mean()), 4),
        "m1_nan_fraction": round(float(np.mean(np.isnan(mat_m1))), 4),
        "m2_net_nan_fraction": round(float(np.mean(np.isnan(mat_m2_net))), 4),
        "spmg_excluded_structural_indels_gt200bp": int(excluded_structural_indels_gt200bp),
        "extraction_runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (feat_dir / "feature_quality_report.json").write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
    return full_df, quality_report
