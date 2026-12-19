"""Model explainability via XGBoost importance, Permutation importance, and SHAP TreeExplainer (Task 18)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from src.schemas.prediction_results import FeatureContribution
from src.signatures.interpretation import COSMIC_V36_ETIOLOGIES


def _parse_bio_id_and_label(
    feat_name: str,
    pathway_name_map: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, str]:
    """Return ``(source_module, bio_id, biological_label)`` for any M1 or M2 feature."""
    if feat_name.startswith("m1_"):
        sig = feat_name[3:]
        entry = COSMIC_V36_ETIOLOGIES.get(sig)
        lbl = entry.process_name if entry else f"COSMIC v3.6 {sig}"
        return "module1_signature", sig, lbl

    if feat_name.startswith("m2_pw_"):
        parts = feat_name.split("_")
        # e.g. m2_pw_R-HSA-5358508_net -> parts[2] = 'R-HSA-5358508'
        pid = parts[2] if len(parts) >= 4 else feat_name
        kind = "RWR Network Score" if feat_name.endswith("_net") else "Direct Pathway Score"
        pname = (pathway_name_map or {}).get(pid, pid)
        return "module2_pathway", pid, f"{pname} [{kind}]"

    return "module3_feature", feat_name, feat_name


def compute_global_feature_importance(
    model: XGBClassifier,
    selected_feature_names: List[str],
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    pathway_name_map: Optional[Dict[str, str]] = None,
    top_k: int = 30,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute gain-based XGBoost importance and permutation AUROC drop on held-out/dev set."""
    gains = model.feature_importances_
    top_gain_idx = np.argsort(-gains)[:top_k]

    gain_rows: List[Dict[str, Any]] = []
    for i in top_gain_idx:
        fn = selected_feature_names[int(i)]
        src, bid, lbl = _parse_bio_id_and_label(fn, pathway_name_map)
        gain_rows.append({
            "feature_name": fn,
            "source_module": src,
            "biological_id": bid,
            "biological_label": lbl,
            "xgb_gain_importance": round(float(gains[i]), 6),
        })

    # Fast permutation importance over the top-60 gain features (plus any signature columns)
    def _auroc_scorer(estimator: Any, x_in: np.ndarray, y_in: np.ndarray) -> float:
        probs = estimator.predict_proba(x_in)
        return float(roc_auc_score(y_in, probs, multi_class="ovr", average="macro"))

    perm_res = permutation_importance(
        model,
        x_eval,
        y_eval,
        scoring=_auroc_scorer,
        n_repeats=3,
        random_state=seed,
        n_jobs=1,
    )
    perm_means = perm_res.importances_mean
    top_perm_idx = np.argsort(-perm_means)[:top_k]
    perm_rows: List[Dict[str, Any]] = []
    for i in top_perm_idx:
        fn = selected_feature_names[int(i)]
        src, bid, lbl = _parse_bio_id_and_label(fn, pathway_name_map)
        perm_rows.append({
            "feature_name": fn,
            "source_module": src,
            "biological_id": bid,
            "biological_label": lbl,
            "permutation_auroc_drop": round(float(perm_means[i]), 6),
        })

    sig_gain_total = float(sum(gains[i] for i, fn in enumerate(selected_feature_names) if fn.startswith("m1_")))
    pw_gain_total = float(sum(gains[i] for i, fn in enumerate(selected_feature_names) if fn.startswith("m2_")))
    tot_g = max(1e-12, sig_gain_total + pw_gain_total)

    return {
        "signature_importance_share": round(sig_gain_total / tot_g, 4),
        "pathway_importance_share": round(pw_gain_total / tot_g, 4),
        "top_xgb_gain_features": gain_rows,
        "top_permutation_auroc_features": perm_rows,
    }


def explain_single_sample(
    model: XGBClassifier,
    x_sample: np.ndarray,
    selected_feature_names: List[str],
    predicted_class_idx: int,
    pathway_name_map: Optional[Dict[str, str]] = None,
    top_k: int = 8,
) -> Tuple[List[FeatureContribution], List[FeatureContribution], str]:
    """Compute per-sample TreeSHAP contributions separated cleanly into M1 signatures & M2 pathways."""
    x_2d = np.atleast_2d(x_sample).astype(np.float32)
    shap_vec: Optional[np.ndarray] = None

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(x_2d)
        if isinstance(sv, list):
            shap_vec = np.asarray(sv[predicted_class_idx][0], dtype=np.float64)
        else:
            sv_arr = np.asarray(sv, dtype=np.float64)
            if sv_arr.ndim == 3:
                shap_vec = sv_arr[0, :, predicted_class_idx]
            else:
                shap_vec = sv_arr[0, :]
    except Exception:
        shap_vec = None

    gains = model.feature_importances_
    sig_items: List[FeatureContribution] = []
    pw_items: List[FeatureContribution] = []

    for i, fn in enumerate(selected_feature_names):
        raw_val = float(x_2d[0, i]) if np.isfinite(x_2d[0, i]) else None
        if shap_vec is not None:
            sval = float(shap_vec[i])
            mag = abs(sval)
            direction = "supports_predicted" if sval > 0 else ("opposes_predicted" if sval < 0 else "neutral")
        else:
            mag = float(gains[i]) * (abs(raw_val) if raw_val is not None else 0.0)
            direction = "magnitude_only"

        if mag <= 1e-7 and (raw_val is None or abs(raw_val) <= 1e-9):
            continue

        src, bid, lbl = _parse_bio_id_and_label(fn, pathway_name_map)
        note = (
            f"Computational XGBoost model contribution (|contrib|={mag:.4f}; {direction}); "
            "statistical association only, not causal proof."
        )
        fc = FeatureContribution(
            feature_name=fn,
            source_module=src,
            biological_identifier=bid,
            biological_label=lbl,
            feature_value=round(raw_val, 6) if raw_val is not None else None,
            contribution_magnitude=round(mag, 6),
            contribution_direction=direction,
            evidence_note=note,
        )
        if src == "module1_signature":
            sig_items.append(fc)
        else:
            pw_items.append(fc)

    sig_items.sort(key=lambda c: (-c.contribution_magnitude, c.feature_name))
    pw_items.sort(key=lambda c: (-c.contribution_magnitude, c.feature_name))

    top_sig = sig_items[:top_k]
    top_pw = pw_items[:top_k]

    sig_txt = ", ".join(f"{c.biological_identifier} (val={c.feature_value})" for c in top_sig[:3]) or "none active"
    pw_txt = ", ".join(f"{c.biological_identifier} ({c.biological_label[:32]})" for c in top_pw[:3]) or "none active"
    summary = (
        f"Top computational signature drivers: {sig_txt}. "
        f"Top computational Reactome pathway drivers: {pw_txt}. "
        "Feature contributions reflect learned multiclass model associations across the frozen TCGA training cohort."
    )
    return top_sig, top_pw, summary
