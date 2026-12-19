"""COSMIC v3.6 reference matrix loader, validator, and cache."""

from __future__ import annotations

import hashlib
import io
import pathlib
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


class CosmicReferenceError(Exception):
    """Raised when COSMIC reference loading or validation fails."""


class ReferenceUnavailableError(CosmicReferenceError):
    """Raised when a compatible COSMIC reference file does not exist for a build/assay."""


# Canonical 96 pyrimidine-centered trinucleotide contexts
CANONICAL_SBS96_CONTEXTS: Tuple[str, ...] = tuple(
    f"{left}[{ref}>{alt}]{right}"
    for left in ("A", "C", "G", "T")
    for ref, alts in (("C", ("A", "G", "T")), ("T", ("A", "C", "G")))
    for alt in alts
    for right in ("A", "C", "G", "T")
)

# Canonical 83 indel contexts matching COSMIC_v3.6_ID_GRCh37.txt
CANONICAL_ID83_CONTEXTS: Tuple[str, ...] = (
    "1:Del:C:0", "1:Del:C:1", "1:Del:C:2", "1:Del:C:3", "1:Del:C:4", "1:Del:C:5",
    "1:Del:T:0", "1:Del:T:1", "1:Del:T:2", "1:Del:T:3", "1:Del:T:4", "1:Del:T:5",
    "1:Ins:C:0", "1:Ins:C:1", "1:Ins:C:2", "1:Ins:C:3", "1:Ins:C:4", "1:Ins:C:5",
    "1:Ins:T:0", "1:Ins:T:1", "1:Ins:T:2", "1:Ins:T:3", "1:Ins:T:4", "1:Ins:T:5",
    "2:Del:R:0", "2:Del:R:1", "2:Del:R:2", "2:Del:R:3", "2:Del:R:4", "2:Del:R:5",
    "3:Del:R:0", "3:Del:R:1", "3:Del:R:2", "3:Del:R:3", "3:Del:R:4", "3:Del:R:5",
    "4:Del:R:0", "4:Del:R:1", "4:Del:R:2", "4:Del:R:3", "4:Del:R:4", "4:Del:R:5",
    "5:Del:R:0", "5:Del:R:1", "5:Del:R:2", "5:Del:R:3", "5:Del:R:4", "5:Del:R:5",
    "2:Ins:R:0", "2:Ins:R:1", "2:Ins:R:2", "2:Ins:R:3", "2:Ins:R:4", "2:Ins:R:5",
    "3:Ins:R:0", "3:Ins:R:1", "3:Ins:R:2", "3:Ins:R:3", "3:Ins:R:4", "3:Ins:R:5",
    "4:Ins:R:0", "4:Ins:R:1", "4:Ins:R:2", "4:Ins:R:3", "4:Ins:R:4", "4:Ins:R:5",
    "5:Ins:R:0", "5:Ins:R:1", "5:Ins:R:2", "5:Ins:R:3", "5:Ins:R:4", "5:Ins:R:5",
    "2:Del:M:1", "3:Del:M:1", "3:Del:M:2", "4:Del:M:1", "4:Del:M:2", "4:Del:M:3",
    "5:Del:M:1", "5:Del:M:2", "5:Del:M:3", "5:Del:M:4", "5:Del:M:5",
)


@dataclass(frozen=True)
class CosmicReferenceMatrix:
    """Validated COSMIC reference signature matrix with provenance metadata."""

    mutation_family: str  # "SBS96" or "ID83"
    cosmic_version: str
    genome_build: str
    assay_context: str  # "WGS" or "WES"
    contexts: Tuple[str, ...]
    signature_names: Tuple[str, ...]
    matrix: np.ndarray  # shape (n_contexts, n_signatures), columns sum to 1.0
    source_path: str
    internal_filename: str
    sha256: str
    exome_adjusted: bool = False

    def to_dataframe(self) -> pd.DataFrame:
        """Return a DataFrame indexed by context labels with signature columns."""
        return pd.DataFrame(
            self.matrix, index=list(self.contexts), columns=list(self.signature_names)
        )

    def align_to_contexts(self, target_contexts: List[str] | Tuple[str, ...]) -> "CosmicReferenceMatrix":
        """Return a view/copy aligned explicitly to ``target_contexts`` by label."""
        if tuple(target_contexts) == self.contexts:
            return self
        ctx_to_idx = {c: i for i, c in enumerate(self.contexts)}
        missing = [c for c in target_contexts if c not in ctx_to_idx]
        if missing:
            raise CosmicReferenceError(
                f"Target contexts missing from COSMIC {self.mutation_family} reference: {missing[:5]}"
            )
        order = [ctx_to_idx[c] for c in target_contexts]
        return CosmicReferenceMatrix(
            mutation_family=self.mutation_family,
            cosmic_version=self.cosmic_version,
            genome_build=self.genome_build,
            assay_context=self.assay_context,
            contexts=tuple(target_contexts),
            signature_names=self.signature_names,
            matrix=self.matrix[order, :].copy(),
            source_path=self.source_path,
            internal_filename=self.internal_filename,
            sha256=self.sha256,
            exome_adjusted=self.exome_adjusted,
        )


_REFERENCE_CACHE: Dict[Tuple[str, str, str, str, str], CosmicReferenceMatrix] = {}


def clear_cosmic_cache() -> None:
    """Clear the in-memory COSMIC reference cache (useful in tests)."""
    _REFERENCE_CACHE.clear()


def _validate_and_build_matrix(
    df: pd.DataFrame,
    mutation_family: str,
    cosmic_version: str,
    genome_build: str,
    assay_context: str,
    source_path: str,
    internal_filename: str,
    sha256: str,
    exome_adjusted: bool,
) -> CosmicReferenceMatrix:
    if df.empty or df.shape[1] < 2:
        raise CosmicReferenceError(
            f"Malformed COSMIC matrix '{internal_filename}': expected >= 2 columns, got {df.shape}."
        )

    context_col = df.columns[0]
    raw_contexts = [str(c).strip() for c in df[context_col].tolist()]
    expected_contexts = (
        CANONICAL_SBS96_CONTEXTS if mutation_family == "SBS96" else CANONICAL_ID83_CONTEXTS
    )
    if len(raw_contexts) != len(expected_contexts):
        raise CosmicReferenceError(
            f"COSMIC {mutation_family} matrix '{internal_filename}' has {len(raw_contexts)} rows; expected {len(expected_contexts)}."
        )
    if len(set(raw_contexts)) != len(raw_contexts):
        raise CosmicReferenceError(
            f"Duplicate mutation context labels in '{internal_filename}'."
        )
    if set(raw_contexts) != set(expected_contexts):
        extra = sorted(set(raw_contexts) - set(expected_contexts))
        missing = sorted(set(expected_contexts) - set(raw_contexts))
        raise CosmicReferenceError(
            f"Invalid {mutation_family} context labels in '{internal_filename}': missing={missing[:5]}, extra={extra[:5]}."
        )

    sig_names = [str(c).strip() for c in df.columns[1:]]
    if len(set(sig_names)) != len(sig_names):
        raise CosmicReferenceError(f"Duplicate signature identifiers in '{internal_filename}'.")

    # Align rows strictly to canonical context order
    indexed = df.set_index(context_col).loc[list(expected_contexts)]
    try:
        mat = indexed.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CosmicReferenceError(
            f"Non-numeric values in COSMIC reference '{internal_filename}': {exc}"
        ) from exc

    if np.isnan(mat).any() or not np.isfinite(mat).all():
        raise CosmicReferenceError(
            f"Missing or non-finite values found in COSMIC reference '{internal_filename}'."
        )
    if (mat < 0.0).any():
        raise CosmicReferenceError(
            f"Negative values found in COSMIC reference '{internal_filename}'."
        )

    col_sums = mat.sum(axis=0)
    if np.any(col_sums <= 0.0):
        raise CosmicReferenceError(
            f"Zero-sum signature column found in COSMIC reference '{internal_filename}'."
        )
    if np.any(np.abs(col_sums - 1.0) > 1e-3):
        bad = [
            f"{sig_names[i]}={col_sums[i]:.6f}"
            for i in range(len(sig_names))
            if abs(col_sums[i] - 1.0) > 1e-3
        ]
        raise CosmicReferenceError(
            f"Unnormalized COSMIC signature columns in '{internal_filename}': {bad[:5]}"
        )

    # Re-normalize tiny floating-point rounding drift while preserving verified weights
    mat = mat / col_sums[np.newaxis, :]

    return CosmicReferenceMatrix(
        mutation_family=mutation_family,
        cosmic_version=cosmic_version,
        genome_build=genome_build,
        assay_context=assay_context,
        contexts=expected_contexts,
        signature_names=tuple(sig_names),
        matrix=mat,
        source_path=source_path,
        internal_filename=internal_filename,
        sha256=sha256,
        exome_adjusted=exome_adjusted,
    )


def _resolve_repo_root(repo_root: Optional[str | pathlib.Path]) -> pathlib.Path:
    if repo_root is not None:
        return pathlib.Path(repo_root)
    return pathlib.Path(__file__).resolve().parents[2]


def load_cosmic_reference(
    mutation_family: str,
    genome_build: str,
    assay_type: str = "WGS",
    config: Optional[Dict[str, Any]] = None,
    repo_root: Optional[str | pathlib.Path] = None,
) -> CosmicReferenceMatrix:
    """Load and validate a COSMIC v3.6 reference signature matrix.

    Args:
        mutation_family: ``"SBS96"`` or ``"ID83"``.
        genome_build: ``"GRCh37"`` or ``"GRCh38"``.
        assay_type: ``"WGS"``, ``"WES"``, ``"TARGETED"``, or ``"UNKNOWN"``.
        config: Optional Module 1 config dict.
        repo_root: Optional repository root path.
    """
    fam = mutation_family.strip().upper()
    if fam not in {"SBS96", "ID83"}:
        raise CosmicReferenceError(f"Unsupported mutation family '{mutation_family}'. Use 'SBS96' or 'ID83'.")

    build = genome_build.strip()
    if build not in {"GRCh37", "GRCh38"}:
        raise ReferenceUnavailableError(f"Unsupported genome build '{genome_build}' for COSMIC v3.6.")

    assay_norm = assay_type.strip().upper()
    effective_assay = "WES" if assay_norm in {"WES", "WXS", "EXOME"} else "WGS"

    cfg = dict(config or {})
    cosmic_cfg = cfg.get("cosmic", {})
    cosmic_version = str(cosmic_cfg.get("version", "3.6"))
    root = _resolve_repo_root(repo_root)

    cache_key = (fam, cosmic_version, build, effective_assay, str(root.resolve()))
    if cache_key in _REFERENCE_CACHE:
        return _REFERENCE_CACHE[cache_key]

    if fam == "ID83":
        if build != "GRCh37":
            raise ReferenceUnavailableError(
                f"No verified COSMIC v{cosmic_version} ID83 reference is available for {build} "
                f"(the collected COSMIC v{cosmic_version} ID83 archive only includes GRCh37)."
            )
        zip_rel = cosmic_cfg.get("id83_zip", f"COSMIC_catalogue-signatures_ID83_v{cosmic_version}.zip")
        zip_path = pathlib.Path(zip_rel)
        if not zip_path.is_absolute():
            zip_path = root / zip_path
        if not zip_path.exists():
            raise ReferenceUnavailableError(f"COSMIC ID83 zip archive not found: '{zip_path}'.")
        internal_name = f"COSMIC_v{cosmic_version}_ID_GRCh37.txt"
        raw_bytes = _read_zip_member(zip_path, internal_name)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        _check_expected_sha(internal_name, sha, cosmic_cfg.get("expected_sha256", {}))
        df = pd.read_csv(io.BytesIO(raw_bytes), sep="\t")
        ref = _validate_and_build_matrix(
            df=df,
            mutation_family="ID83",
            cosmic_version=cosmic_version,
            genome_build=build,
            assay_context=effective_assay,
            source_path=str(zip_path),
            internal_filename=internal_name,
            sha256=sha,
            exome_adjusted=False,
        )
        _REFERENCE_CACHE[cache_key] = ref
        return ref

    # SBS96 loading
    if effective_assay == "WES":
        # Prefer verified COSMIC v3.6 exome reference shipped with SigProfilerAssignment
        try:
            import SigProfilerAssignment as spa

            spa_exome = (
                pathlib.Path(spa.__file__).parent
                / "data"
                / "Reference_Signatures"
                / build
                / f"COSMIC_v{cosmic_version}_SBS_{build}_exome.txt"
            )
        except Exception:
            spa_exome = None

        if spa_exome is not None and spa_exome.exists():
            raw_bytes = spa_exome.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            df = pd.read_csv(io.BytesIO(raw_bytes), sep="\t")
            ref = _validate_and_build_matrix(
                df=df,
                mutation_family="SBS96",
                cosmic_version=cosmic_version,
                genome_build=build,
                assay_context="WES",
                source_path=str(spa_exome),
                internal_filename=spa_exome.name,
                sha256=sha,
                exome_adjusted=True,
            )
            _REFERENCE_CACHE[cache_key] = ref
            return ref

    # WGS (or fallback if exome file missing): load directly from repository COSMIC zip
    zip_rel = cosmic_cfg.get("sbs96_zip", f"COSMIC_catalogue-signatures_SBS96_v{cosmic_version}.zip")
    zip_path = pathlib.Path(zip_rel)
    if not zip_path.is_absolute():
        zip_path = root / zip_path
    if not zip_path.exists():
        raise ReferenceUnavailableError(f"COSMIC SBS96 zip archive not found: '{zip_path}'.")
    internal_name = f"COSMIC_v{cosmic_version}_SBS_{build}.txt"
    raw_bytes = _read_zip_member(zip_path, internal_name)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    _check_expected_sha(internal_name, sha, cosmic_cfg.get("expected_sha256", {}))
    df = pd.read_csv(io.BytesIO(raw_bytes), sep="\t")
    ref = _validate_and_build_matrix(
        df=df,
        mutation_family="SBS96",
        cosmic_version=cosmic_version,
        genome_build=build,
        assay_context=effective_assay,
        source_path=str(zip_path),
        internal_filename=internal_name,
        sha256=sha,
        exome_adjusted=False,
    )
    _REFERENCE_CACHE[cache_key] = ref
    return ref


def _read_zip_member(zip_path: pathlib.Path, member_name: str) -> bytes:
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        if member_name not in names:
            raise ReferenceUnavailableError(
                f"Expected file '{member_name}' not found in '{zip_path}'. Available: {names}"
            )
        return zf.read(member_name)


def _check_expected_sha(filename: str, actual_sha: str, expected_map: Dict[str, str]) -> None:
    expected = expected_map.get(filename)
    if expected and expected.lower() != actual_sha.lower():
        raise CosmicReferenceError(
            f"SHA-256 mismatch for '{filename}': expected {expected}, got {actual_sha}."
        )
