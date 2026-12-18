"""Cross-validated GDSC experimental drug response ML model (zero cell-line leakage)."""

from __future__ import annotations

import json
import pathlib
import pickle
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold

# Deterministic mapping from GDSC TARGET_PATHWAY -> Reactome pathway name keywords (Module 2 bridge)
GDSC_PATHWAY_TO_REACTOME_HINTS: Dict[str, Tuple[str, ...]] = {
    "Genome integrity": ("dna repair", "double-strand break", "homologous", "mismatch repair", "dna damage"),
    "DNA replication": ("dna replication", "s phase", "mismatch repair", "polymerase"),
    "Cell cycle": ("cell cycle", "mitotic", "g1/s", "g2/m", "checkpoint"),
    "PI3K/MTOR signaling": ("pi3k", "pip3", "akt", "mtor"),
    "ERK MAPK signaling": ("mapk", "erk", "ras", "raf"),
    "EGFR signaling": ("egfr", "erbb"),
    "RTK signaling": ("receptor tyrosine", "signaling by fgfr", "signaling by erbb", "vegf", "pdgf"),
    "Apoptosis regulation": ("apoptosis", "programmed cell death", "tp53", "caspase"),
    "p53 pathway": ("tp53", "transcriptional regulation by tp53"),
    "WNT signaling": ("wnt", "beta-catenin"),
    "Chromatin histone acetylation": ("chromatin", "hat", "hdac", "acetylation"),
    "Chromatin histone methylation": ("chromatin", "methylation"),
    "Chromatin other": ("chromatin", "swi/snf"),
    "ABL signaling": ("abl", "bcr"),
    "IGF1R signaling": ("igf", "insulin"),
    "JNK and p38 signaling": ("jnk", "p38", "stress"),
    "JAK/STAT signaling": ("jak", "stat", "interleukin", "interferon", "cytokine"),
    "Hormone-related": ("estrogen", "androgen", "nuclear receptor"),
    "Metabolism": ("metabolism", "glycolysis", "tca", "lipid"),
    "Mitosis": ("mitotic", "spindle", "chromosome segregation"),
    "Protein stability and degradation": ("ubiquitin", "proteasome", "autophagy"),
    "Cytoskeleton": ("rho", "actin", "cytoskeleton"),
}


@dataclass
class GDSCTrainedBundle:
    """Cached GDSC ML regressor + classifier + lookup stats and CV metrics."""

    regressor: Any
    classifier: Any
    feature_names: List[str]
    drug_catalog: pd.DataFrame          # Unique drugs with mean IC50, targets, pathways
    drug_stats: Dict[int, Dict[str, float]]
    drug_tcga_stats: Dict[Tuple[int, str], Dict[str, float]]
    pathway_tcga_stats: Dict[Tuple[str, str], Dict[str, float]]
    drug_msi_stats: Dict[Tuple[int, str], Dict[str, float]]
    pathway_msi_stats: Dict[Tuple[str, str], Dict[str, float]]
    global_mean_ic50: float
    global_mean_z: float
    cv_metrics: Dict[str, Any]
    dataset_rows_used: int


def _compute_group_priors(
    df_train: pd.DataFrame,
    global_ic50: float,
    global_z: float,
    smooth_m: float = 10.0,
) -> Dict[str, Any]:
    """Compute Empirical-Bayes smoothed priors strictly inside a training split."""
    # Per-drug stats
    d_grp = df_train.groupby("DRUG_ID").agg(
        d_ic50=("LN_IC50", "mean"),
        d_z=("Z_SCORE", "mean"),
        d_std=("LN_IC50", "std"),
        d_cnt=("LN_IC50", "count"),
        d_sens=("IS_SENS", "mean"),
    )
    d_grp["d_std"] = d_grp["d_std"].fillna(1.0)
    d_map = d_grp.to_dict("index")

    # Smoothed (drug, TCGA_DESC)
    dt_grp = df_train.groupby(["DRUG_ID", "TCGA_CLEAN"]).agg(
        m_ic50=("LN_IC50", "mean"),
        m_z=("Z_SCORE", "mean"),
        cnt=("LN_IC50", "count"),
    )
    dt_map: Dict[Tuple[int, str], Dict[str, float]] = {}
    for (did, tcga), row in dt_grp.iterrows():
        d_base = d_map.get(int(did), {"d_ic50": global_ic50, "d_z": global_z})
        w = row["cnt"] / (row["cnt"] + smooth_m)
        dt_map[(int(did), str(tcga))] = {
            "ic50": float(w * row["m_ic50"] + (1.0 - w) * d_base["d_ic50"]),
            "z": float(w * row["m_z"] + (1.0 - w) * d_base["d_z"]),
            "cnt": float(row["cnt"]),
        }

    # Smoothed (TARGET_PATHWAY, TCGA_DESC)
    pt_grp = df_train.groupby(["TARGET_PATHWAY", "TCGA_CLEAN"]).agg(
        m_ic50=("LN_IC50", "mean"),
        m_z=("Z_SCORE", "mean"),
        cnt=("LN_IC50", "count"),
    )
    pt_map: Dict[Tuple[str, str], Dict[str, float]] = {}
    for (pw, tcga), row in pt_grp.iterrows():
        w = row["cnt"] / (row["cnt"] + 25.0)
        pt_map[(str(pw), str(tcga))] = {
            "ic50": float(w * row["m_ic50"] + (1.0 - w) * global_ic50),
            "z": float(w * row["m_z"] + (1.0 - w) * global_z),
        }

    # Smoothed (DRUG_ID, MSI)
    dm_grp = df_train.groupby(["DRUG_ID", "MSI_CLEAN"]).agg(
        m_ic50=("LN_IC50", "mean"),
        m_z=("Z_SCORE", "mean"),
        cnt=("LN_IC50", "count"),
    )
    dm_map: Dict[Tuple[int, str], Dict[str, float]] = {}
    for (did, msi), row in dm_grp.iterrows():
        d_base = d_map.get(int(did), {"d_ic50": global_ic50, "d_z": global_z})
        w = row["cnt"] / (row["cnt"] + 15.0)
        dm_map[(int(did), str(msi))] = {
            "ic50": float(w * row["m_ic50"] + (1.0 - w) * d_base["d_ic50"]),
            "z": float(w * row["m_z"] + (1.0 - w) * d_base["d_z"]),
        }

    # Smoothed (TARGET_PATHWAY, MSI)
    pm_grp = df_train.groupby(["TARGET_PATHWAY", "MSI_CLEAN"]).agg(
        m_ic50=("LN_IC50", "mean"),
        m_z=("Z_SCORE", "mean"),
        cnt=("LN_IC50", "count"),
    )
    pm_map: Dict[Tuple[str, str], Dict[str, float]] = {}
    for (pw, msi), row in pm_grp.iterrows():
        w = row["cnt"] / (row["cnt"] + 30.0)
        pm_map[(str(pw), str(msi))] = {
            "ic50": float(w * row["m_ic50"] + (1.0 - w) * global_ic50),
            "z": float(w * row["m_z"] + (1.0 - w) * global_z),
        }

    # Cell-line baseline general drug tolerance (ONLY computed from training cell lines when evaluating, or neutral 0 for unseen patient!)
    # Note: we intentionally DO NOT use cell-line ID mean sensitivity as a feature because unseen patients have no cell-line ID!
    return {
        "drug": d_map,
        "drug_tcga": dt_map,
        "pathway_tcga": pt_map,
        "drug_msi": dm_map,
        "pathway_msi": pm_map,
    }


def _featurize_rows(
    df: pd.DataFrame,
    priors: Dict[str, Any],
    global_ic50: float,
    global_z: float,
) -> np.ndarray:
    """Build exact inference-compatible feature matrix ``(N, 12)`` without cell-line ID leakage."""
    d_map = priors["drug"]
    dt_map = priors["drug_tcga"]
    pt_map = priors["pathway_tcga"]
    dm_map = priors["drug_msi"]
    pm_map = priors["pathway_msi"]

    n = len(df)
    x = np.zeros((n, 12), dtype=np.float32)

    dids = df["DRUG_ID"].to_numpy()
    tcgas = df["TCGA_CLEAN"].to_numpy()
    msis = df["MSI_CLEAN"].to_numpy()
    pws = df["TARGET_PATHWAY"].to_numpy()

    for i in range(n):
        did = int(dids[i])
        tcga = str(tcgas[i])
        msi = str(msis[i])
        pw = str(pws[i])

        ds = d_map.get(did)
        d_ic50 = float(ds["d_ic50"]) if ds else global_ic50
        d_z = float(ds["d_z"]) if ds else global_z
        d_std = float(ds["d_std"]) if ds else 1.0
        d_sens = float(ds["d_sens"]) if ds else 0.15

        dts = dt_map.get((did, tcga))
        dt_ic50 = dts["ic50"] if dts else d_ic50
        dt_z = dts["z"] if dts else d_z

        pts = pt_map.get((pw, tcga))
        pt_ic50 = pts["ic50"] if pts else global_ic50
        pt_z = pts["z"] if pts else global_z

        dms = dm_map.get((did, msi))
        dm_z = dms["z"] if dms else d_z

        pms = pm_map.get((pw, msi))
        pm_z = pms["z"] if pms else global_z

        x[i, 0] = d_ic50
        x[i, 1] = d_z
        x[i, 2] = d_std
        x[i, 3] = d_sens
        x[i, 4] = dt_ic50
        x[i, 5] = dt_z
        x[i, 6] = pt_ic50
        x[i, 7] = pt_z
        x[i, 8] = dm_z
        x[i, 9] = pm_z
        x[i, 10] = 1.0 if msi == "MSI-H" else 0.0
        x[i, 11] = dt_z - d_z

    return x


_FEATURE_NAMES = [
    "drug_mean_ln_ic50",
    "drug_mean_z",
    "drug_std_ln_ic50",
    "drug_sensitive_fraction",
    "drug_tcga_smoothed_ln_ic50",
    "drug_tcga_smoothed_z",
    "pathway_tcga_smoothed_ln_ic50",
    "pathway_tcga_smoothed_z",
    "drug_msi_smoothed_z",
    "pathway_msi_smoothed_z",
    "is_msi_high",
    "tcga_delta_z_vs_pan_cancer",
]


def train_and_cache_gdsc_model(
    repo_root: pathlib.Path,
    cfg: Dict[str, Any],
    force_retrain: bool = False,
) -> GDSCTrainedBundle:
    """Train, cross-validate via 5-fold GroupKFold(COSMIC_ID), and cache the GDSC ML model."""
    ds_cfg = cfg.get("datasets", {})
    ml_cfg = cfg.get("ml_model", {})
    cache_dir = repo_root / str(ds_cfg.get("cache_dir", "data/references/module4"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    model_pkl = cache_dir / "gdsc_response_model.pkl"
    metrics_json = cache_dir / "gdsc_cv_metrics.json"

    if not force_retrain and model_pkl.exists():
        with open(model_pkl, "rb") as fh:
            return pickle.load(fh)

    zip_path = repo_root / str(ds_cfg.get("gdsc_zip", "archive (2).zip"))
    if not zip_path.exists():
        raise FileNotFoundError(f"GDSC archive not found: '{zip_path}'.")

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(str(ds_cfg.get("gdsc_dataset_csv", "GDSC_DATASET.csv"))) as f:
            gdsc = pd.read_csv(
                f,
                usecols=[
                    "COSMIC_ID", "CELL_LINE_NAME", "TCGA_DESC", "DRUG_ID", "DRUG_NAME",
                    "LN_IC50", "Z_SCORE", "Microsatellite instability Status (MSI)",
                    "TARGET", "TARGET_PATHWAY",
                ],
                low_memory=False,
            )
        with zf.open(str(ds_cfg.get("gdsc_compounds_csv", "Compounds-annotation.csv"))) as fc:
            compounds = pd.read_csv(fc, low_memory=False)

    gdsc["TCGA_CLEAN"] = gdsc["TCGA_DESC"].fillna("OTHER").astype(str).str.strip().str.upper()
    gdsc["MSI_CLEAN"] = gdsc["Microsatellite instability Status (MSI)"].fillna("UNKNOWN").astype(str).str.strip()
    gdsc["TARGET_PATHWAY"] = gdsc["TARGET_PATHWAY"].fillna("Other").astype(str).str.strip()
    sens_thresh = float(ml_cfg.get("sensitivity_z_threshold", -1.0))
    gdsc["IS_SENS"] = (gdsc["Z_SCORE"] <= sens_thresh).astype(int)

    min_exp = int(ml_cfg.get("min_drug_experiments", 50))
    counts = gdsc["DRUG_ID"].value_counts()
    valid_drugs = set(counts[counts >= min_exp].index.tolist())
    df = gdsc[gdsc["DRUG_ID"].isin(valid_drugs)].reset_index(drop=True)

    n_folds = int(ml_cfg.get("n_cv_folds", 5))
    seed = int(ml_cfg.get("seed", 42))
    max_iter = int(ml_cfg.get("max_iter", 200))
    lr = float(ml_cfg.get("learning_rate", 0.06))
    leaves = int(ml_cfg.get("max_leaf_nodes", 31))

    gkf = GroupKFold(n_splits=n_folds)
    oof_pred_ic50 = np.zeros(len(df), dtype=np.float64)
    oof_base_ic50 = np.zeros(len(df), dtype=np.float64)
    oof_pred_prob = np.zeros(len(df), dtype=np.float64)

    y_ic50 = df["LN_IC50"].to_numpy(dtype=np.float64)
    y_sens = df["IS_SENS"].to_numpy(dtype=np.int32)
    groups = df["COSMIC_ID"].to_numpy()

    for train_idx, val_idx in gkf.split(df, y_ic50, groups=groups):
        tr_df = df.iloc[train_idx]
        va_df = df.iloc[val_idx]
        g_ic = float(tr_df["LN_IC50"].mean())
        g_z = float(tr_df["Z_SCORE"].mean())
        priors_f = _compute_group_priors(tr_df, g_ic, g_z)

        x_tr = _featurize_rows(tr_df, priors_f, g_ic, g_z)
        x_va = _featurize_rows(va_df, priors_f, g_ic, g_z)

        reg = HistGradientBoostingRegressor(
            max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves, random_state=seed
        )
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves, random_state=seed
        )
        reg.fit(x_tr, y_ic50[train_idx])
        clf.fit(x_tr, y_sens[train_idx])

        oof_pred_ic50[val_idx] = reg.predict(x_va)
        oof_pred_prob[val_idx] = clf.predict_proba(x_va)[:, 1]
        oof_base_ic50[val_idx] = x_va[:, 0]  # Baseline: per-drug pan-cancer mean LN_IC50

    base_rmse = float(np.sqrt(mean_squared_error(y_ic50, oof_base_ic50)))
    ml_rmse = float(np.sqrt(mean_squared_error(y_ic50, oof_pred_ic50)))
    base_r2 = float(r2_score(y_ic50, oof_base_ic50))
    ml_r2 = float(r2_score(y_ic50, oof_pred_ic50))
    ml_r = float(pearsonr(y_ic50, oof_pred_ic50)[0])
    ml_rho = float(spearmanr(y_ic50, oof_pred_ic50)[0])
    ml_auroc = float(roc_auc_score(y_sens, oof_pred_prob))

    # Predict sensitivity classifier baseline (drug sensitive fraction)
    base_prob = np.zeros(len(df), dtype=np.float64)
    for train_idx, val_idx in gkf.split(df, y_ic50, groups=groups):
        tr_df = df.iloc[train_idx]
        p_sens = tr_df.groupby("DRUG_ID")["IS_SENS"].mean().to_dict()
        g_s = float(tr_df["IS_SENS"].mean())
        base_prob[val_idx] = [p_sens.get(int(did), g_s) for did in df.iloc[val_idx]["DRUG_ID"]]
    base_auroc = float(roc_auc_score(y_sens, base_prob))

    # Fit final models on 100% of GDSC reference cohort
    full_g_ic = float(df["LN_IC50"].mean())
    full_g_z = float(df["Z_SCORE"].mean())
    full_priors = _compute_group_priors(df, full_g_ic, full_g_z)
    x_full = _featurize_rows(df, full_priors, full_g_ic, full_g_z)

    final_reg = HistGradientBoostingRegressor(
        max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves, random_state=seed
    ).fit(x_full, y_ic50)
    final_clf = HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves, random_state=seed
    ).fit(x_full, y_sens)

    # Deduplicated drug catalog (preserving targets from both GDSC_DATASET & Compounds-annotation)
    cat_agg = (
        df.groupby("DRUG_ID")
        .agg(
            DRUG_NAME=("DRUG_NAME", "first"),
            TARGET_PATHWAY=("TARGET_PATHWAY", "first"),
            TARGET=("TARGET", lambda s: ", ".join(sorted({str(x).strip() for x in s.dropna() if str(x).strip()}))),
            N_EXPERIMENTS=("LN_IC50", "count"),
        )
        .reset_index()
    )
    comp_targets = compounds.set_index("DRUG_ID")["TARGET"].dropna().to_dict() if "DRUG_ID" in compounds else {}
    for idx_r, row in cat_agg.iterrows():
        if not row["TARGET"] and row["DRUG_ID"] in comp_targets:
            cat_agg.at[idx_r, "TARGET"] = str(comp_targets[row["DRUG_ID"]])

    cv_metrics = {
        "cv_scheme": f"{n_folds}-fold GroupKFold(COSMIC_ID)",
        "n_experiments": int(len(df)),
        "n_drugs": int(len(cat_agg)),
        "n_cell_lines": int(df["COSMIC_ID"].nunique()),
        "baseline_drug_mean_rmse": round(base_rmse, 4),
        "ml_model_rmse": round(ml_rmse, 4),
        "rmse_improvement": round(base_rmse - ml_rmse, 4),
        "baseline_drug_mean_r2": round(base_r2, 4),
        "ml_model_r2": round(ml_r2, 4),
        "ml_model_pearson_r": round(ml_r, 4),
        "ml_model_spearman_rho": round(ml_rho, 4),
        "baseline_auroc": round(base_auroc, 4),
        "ml_model_sensitivity_auroc": round(ml_auroc, 4),
        "auroc_lift": round(ml_auroc - base_auroc, 4),
    }
    metrics_json.write_text(json.dumps(cv_metrics, indent=2), encoding="utf-8")

    bundle = GDSCTrainedBundle(
        regressor=final_reg,
        classifier=final_clf,
        feature_names=list(_FEATURE_NAMES),
        drug_catalog=cat_agg,
        drug_stats=full_priors["drug"],
        drug_tcga_stats=full_priors["drug_tcga"],
        pathway_tcga_stats=full_priors["pathway_tcga"],
        drug_msi_stats=full_priors["drug_msi"],
        pathway_msi_stats=full_priors["pathway_msi"],
        global_mean_ic50=full_g_ic,
        global_mean_z=full_g_z,
        cv_metrics=cv_metrics,
        dataset_rows_used=int(len(df)),
    )
    with open(model_pkl, "wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return bundle


def predict_patient_gdsc_responses(
    bundle: GDSCTrainedBundle,
    cancer_type: str,
    msi_status: str,
) -> pd.DataFrame:
    """Predict ``LN_IC50``, ``Z_SCORE``, and sensitivity probability for all catalogued GDSC drugs."""
    cat = bundle.drug_catalog.copy()
    tcga = (cancer_type or "OTHER").strip().upper()
    msi = (msi_status or "UNKNOWN").strip()

    df_in = pd.DataFrame({
        "DRUG_ID": cat["DRUG_ID"].to_numpy(),
        "TCGA_CLEAN": [tcga] * len(cat),
        "MSI_CLEAN": [msi] * len(cat),
        "TARGET_PATHWAY": cat["TARGET_PATHWAY"].to_numpy(),
    })
    priors = {
        "drug": bundle.drug_stats,
        "drug_tcga": bundle.drug_tcga_stats,
        "pathway_tcga": bundle.pathway_tcga_stats,
        "drug_msi": bundle.drug_msi_stats,
        "pathway_msi": bundle.pathway_msi_stats,
    }
    x_pred = _featurize_rows(df_in, priors, bundle.global_mean_ic50, bundle.global_mean_z)
    pred_ic50 = bundle.regressor.predict(x_pred)
    pred_prob = bundle.classifier.predict_proba(x_pred)[:, 1]

    cat["PRED_LN_IC50"] = np.round(pred_ic50, 4)
    # Predicted relative Z-score adjusted around drug pan-cancer mean
    drug_std = np.maximum(0.4, x_pred[:, 2])
    cat["PRED_Z_SCORE"] = np.round((pred_ic50 - x_pred[:, 0]) / drug_std + x_pred[:, 1], 4)
    cat["PRED_SENS_PROB"] = np.round(pred_prob, 4)
    return cat
