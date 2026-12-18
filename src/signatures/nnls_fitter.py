"""Stage 1: Reference-constrained Non-Negative Least Squares (NNLS) signature fitter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from src.signatures.cosmic_loader import CosmicReferenceMatrix


@dataclass
class NnlsFitResult:
    """Result of Stage 1 NNLS decomposition."""

    mutation_family: str
    signature_names: Tuple[str, ...]
    counts_vector: np.ndarray  # raw observed mutation counts (length C)
    estimated_mutations: np.ndarray  # non-negative NNLS weights (length K)
    relative_exposures: np.ndarray  # normalized proportions summing to 1 (or 0 if N==0)
    residual_norm: float
    total_mutations: int


def fit_nnls(
    observed_counts: pd.Series | np.ndarray,
    reference: CosmicReferenceMatrix,
) -> NnlsFitResult:
    """Fit observed mutation counts as a non-negative combination of COSMIC signatures.

    Args:
        observed_counts: Either a Series indexed by mutation context labels (aligned
            explicitly by label to ``reference``) or a 1-D numpy array already aligned
            with ``reference.contexts``.
        reference: Validated ``CosmicReferenceMatrix``.

    Returns:
        ``NnlsFitResult`` with non-negative mutation contributions and normalized exposures.
    """
    if isinstance(observed_counts, pd.Series):
        idx_map = {str(k).strip(): float(v) for k, v in observed_counts.items()}
        missing = [c for c in reference.contexts if c not in idx_map]
        if missing:
            raise ValueError(
                f"Observed {reference.mutation_family} counts missing {len(missing)} context(s): {missing[:5]}"
            )
        y = np.array([idx_map[c] for c in reference.contexts], dtype=np.float64)
    else:
        y = np.asarray(observed_counts, dtype=np.float64).ravel()
        if y.shape[0] != len(reference.contexts):
            raise ValueError(
                f"Observed count vector length {y.shape[0]} != reference contexts {len(reference.contexts)}."
            )

    if np.isnan(y).any() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Observed mutation counts must be finite and non-negative.")

    total_muts = int(round(float(y.sum())))
    n_sigs = len(reference.signature_names)

    if total_muts == 0 or y.sum() <= 0.0:
        zeros = np.zeros(n_sigs, dtype=np.float64)
        return NnlsFitResult(
            mutation_family=reference.mutation_family,
            signature_names=reference.signature_names,
            counts_vector=y,
            estimated_mutations=zeros,
            relative_exposures=zeros.copy(),
            residual_norm=0.0,
            total_mutations=0,
        )

    weights, rnorm = nnls(reference.matrix, y)
    weights = np.maximum(weights, 0.0)

    weight_sum = float(weights.sum())
    if weight_sum > 0.0:
        proportions = weights / weight_sum
        # Scale estimated mutations so sum matches total observed mutations consistently
        scaled_mutations = proportions * float(y.sum())
    else:
        proportions = np.zeros(n_sigs, dtype=np.float64)
        scaled_mutations = np.zeros(n_sigs, dtype=np.float64)

    return NnlsFitResult(
        mutation_family=reference.mutation_family,
        signature_names=reference.signature_names,
        counts_vector=y,
        estimated_mutations=scaled_mutations,
        relative_exposures=proportions,
        residual_norm=float(rnorm),
        total_mutations=total_muts,
    )
