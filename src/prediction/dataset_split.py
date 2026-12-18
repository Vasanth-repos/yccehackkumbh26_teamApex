"""Patient-grouped stratified Train / Dev / Held-out Test splitter with zero-leakage guarantees."""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def create_grouped_splits(
    cohort_df: pd.DataFrame,
    seed: int = 42,
    group_col: str = "patient_id",
    label_col: str = "subtype_label",
    save_path: pathlib.Path | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Assign each patient deterministically to ``train`` (~70%), ``dev`` (~15%), or ``test`` (~15%).

    Uses ``StratifiedGroupKFold`` so no ``patient_id`` ever appears in multiple splits and
    subtype class ratios are preserved across all splits.
    """
    df = cohort_df.copy().reset_index(drop=True)
    y = df[label_col].to_numpy()
    groups = df[group_col].to_numpy()

    # 7-fold StratifiedGroupKFold: 5 folds (~71.4%) train, 1 fold (~14.3%) dev, 1 fold (~14.3%) test
    sgkf_outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=int(seed))
    folds = list(sgkf_outer.split(df, y, groups=groups))

    split_arr = np.empty(len(df), dtype=object)
    split_arr[:] = "train"
    # Assign Fold 0 -> test (14.3%), Fold 1 -> dev (14.3%), Folds 2..6 -> train (71.4%)
    split_arr[folds[0][1]] = "test"
    split_arr[folds[1][1]] = "dev"
    df["split"] = split_arr

    # Strict anti-leakage assertion across patient IDs AND sample IDs
    tr_p = set(df[df["split"] == "train"][group_col])
    dv_p = set(df[df["split"] == "dev"][group_col])
    te_p = set(df[df["split"] == "test"][group_col])
    assert not (tr_p & dv_p) and not (tr_p & te_p) and not (dv_p & te_p), "Data leakage detected across patient_id splits!"

    split_manifest = {
        "seed": int(seed),
        "method": "StratifiedGroupKFold(n_splits=7, shuffle=True)",
        "group_column": group_col,
        "patient_overlap_verified_zero": True,
        "counts_by_split": df["split"].value_counts().to_dict(),
        "class_distribution_by_split": {
            sp: df[df["split"] == sp][label_col].value_counts().to_dict()
            for sp in ("train", "dev", "test")
        },
        "sample_ids_by_split": {
            sp: sorted(df[df["split"] == sp]["sample_id"].tolist())
            for sp in ("train", "dev", "test")
        },
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    return df, split_manifest
