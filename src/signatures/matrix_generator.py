"""SBS96 and ID83 mutational matrix generation via SigProfilerMatrixGenerator."""

from __future__ import annotations

import pathlib
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.schemas.variants import NormalizedVariant
from src.signatures.cosmic_loader import (
    CANONICAL_ID83_CONTEXTS,
    CANONICAL_SBS96_CONTEXTS,
)


class MatrixGenerationError(Exception):
    """Raised when mutational matrix generation fails."""


class ReferenceGenomeNotInstalledError(MatrixGenerationError):
    """Raised when required SigProfilerMatrixGenerator reference genome assets are missing."""


@dataclass
class MatrixGenerationResult:
    """Generated and channel-aligned SBS96 and ID83 spectra for a sample."""

    sample_id: str
    genome_build: str
    assay_type: str
    sbs96_vector: pd.Series  # indexed strictly by CANONICAL_SBS96_CONTEXTS
    id83_vector: pd.Series  # indexed strictly by CANONICAL_ID83_CONTEXTS
    sbs_mutation_count: int
    id_mutation_count: int
    mnv_excluded_count: int
    sbs96_matrix_path: Optional[str] = None
    id83_matrix_path: Optional[str] = None
    qc_notes: List[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.qc_notes is None:
            self.qc_notes = []


def is_reference_genome_installed(
    genome_build: str,
    sigprofiler_volume: Optional[str | pathlib.Path] = None,
) -> bool:
    """Check whether SigProfilerMatrixGenerator reference genome files are installed."""
    from SigProfilerMatrixGenerator.scripts import reference_genome_manager

    vol = str(sigprofiler_volume) if sigprofiler_volume is not None else None
    manager = reference_genome_manager.ReferenceGenomeManager(vol)
    return bool(manager.is_genome_installed(genome_build))


def _write_spmg_vcf(
    variants: List[NormalizedVariant],
    vcf_path: pathlib.Path,
    genome_build: str,
) -> Tuple[int, int, int]:
    """Write retained SNPs and simple INDELs to a clean single-sample VCF for SPMG.

    Genuine MNVs (DNP/TNP/ONP) and COMPLEX variants are intentionally NOT split
    into independent SBS events and are excluded from SBS96/ID83 input VCFs.
    """
    snp_count = 0
    indel_count = 0
    mnv_excluded = 0

    lines = [
        "##fileformat=VCFv4.2",
        f"##reference={genome_build}",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]

    for v in variants:
        if not v.is_retained:
            continue
        vtype = (v.variant_type or "").upper()
        ref = v.reference_allele.upper()
        alt = v.alternate_allele.upper()

        if vtype == "SNP" and len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT":
            snp_count += 1
            lines.append(f"{v.chromosome}\t{v.start_position}\t.\t{ref}\t{alt}\t.\tPASS\t.")
        elif vtype in {"INS", "DEL"}:
            # Ensure VCF anchor format for SPMG
            if ref != "-" and alt != "-" and len(ref) != len(alt):
                indel_count += 1
                lines.append(f"{v.chromosome}\t{v.start_position}\t.\t{ref}\t{alt}\t.\tPASS\t.")
            else:
                mnv_excluded += 1
        elif vtype in {"DNP", "TNP", "ONP", "COMPLEX"}:
            mnv_excluded += 1

    vcf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return snp_count, indel_count, mnv_excluded


def _align_matrix_series(
    raw_df: Optional[pd.DataFrame],
    sample_id: str,
    canonical_contexts: tuple[str, ...],
    family_name: str,
) -> pd.Series:
    """Extract sample column from SPMG DataFrame and align strictly to canonical contexts."""
    if raw_df is None or raw_df.empty:
        return pd.Series(0, index=list(canonical_contexts), dtype="int64", name=sample_id)

    df = raw_df.copy()
    df.index = [str(idx).strip() for idx in df.index]

    missing_ctx = [c for c in canonical_contexts if c not in df.index]
    if missing_ctx:
        raise MatrixGenerationError(
            f"Generated {family_name} matrix is missing {len(missing_ctx)} expected contexts: {missing_ctx[:5]}"
        )

    if sample_id in df.columns:
        col = df[sample_id]
    elif len(df.columns) == 1:
        col = df.iloc[:, 0]
    else:
        raise MatrixGenerationError(
            f"Sample '{sample_id}' not found in generated {family_name} columns {list(df.columns)}."
        )

    aligned = col.loc[list(canonical_contexts)].fillna(0).astype("int64")
    aligned.name = sample_id
    return aligned


def generate_mutational_matrices(
    variants: List[NormalizedVariant],
    sample_id: str,
    genome_build: str,
    assay_type: str = "WGS",
    output_dir: Optional[str | pathlib.Path] = None,
    bed_file: Optional[str | pathlib.Path] = None,
    sigprofiler_volume: Optional[str | pathlib.Path] = None,
) -> MatrixGenerationResult:
    """Generate aligned SBS96 and ID83 mutation count matrices using SigProfilerMatrixGenerator."""
    from SigProfilerMatrixGenerator.scripts import SigProfilerMatrixGeneratorFunc as matGen

    vol = str(pathlib.Path(sigprofiler_volume).resolve()) if sigprofiler_volume is not None else None
    if not is_reference_genome_installed(genome_build, vol):
        raise ReferenceGenomeNotInstalledError(
            f"SigProfilerMatrixGenerator reference genome '{genome_build}' is not installed "
            f"(volume={vol or 'default'}). Run 'python scripts/setup_references.py --genome {genome_build}' first."
        )

    retained = [v for v in variants if v.is_retained and v.sample_id == sample_id]
    qc_notes: List[str] = []

    if not retained:
        sbs_vec = pd.Series(0, index=list(CANONICAL_SBS96_CONTEXTS), dtype="int64", name=sample_id)
        id_vec = pd.Series(0, index=list(CANONICAL_ID83_CONTEXTS), dtype="int64", name=sample_id)
        qc_notes.append("No retained somatic variants for sample; emitted zero-count SBS96 and ID83 spectra.")
        res = MatrixGenerationResult(
            sample_id=sample_id,
            genome_build=genome_build,
            assay_type=assay_type,
            sbs96_vector=sbs_vec,
            id83_vector=id_vec,
            sbs_mutation_count=0,
            id_mutation_count=0,
            mnv_excluded_count=0,
            qc_notes=qc_notes,
        )
        _save_matrix_outputs(res, output_dir)
        return res

    use_exome = assay_type.strip().upper() in {"WES", "WXS", "EXOME"}
    bed_arg = str(pathlib.Path(bed_file).resolve()) if bed_file is not None else None

    with tempfile.TemporaryDirectory(prefix="med03_spmg_") as tmp_dir:
        tmp_path = pathlib.Path(tmp_dir)
        in_dir = tmp_path / "input"
        out_dir = tmp_path / "spmg_out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        # SPMG names samples after the filename stem before the first '.'
        safe_stem = sample_id.replace(".", "_")
        vcf_file = in_dir / f"{safe_stem}.vcf"
        snp_n, indel_n, mnv_excl = _write_spmg_vcf(retained, vcf_file, genome_build)

        if mnv_excl > 0:
            qc_notes.append(
                f"Preserved {mnv_excl} MNV/complex variant(s) in normalized_variants.tsv without splitting into SBS96."
            )

        if snp_n == 0 and indel_n == 0:
            sbs_vec = pd.Series(0, index=list(CANONICAL_SBS96_CONTEXTS), dtype="int64", name=sample_id)
            id_vec = pd.Series(0, index=list(CANONICAL_ID83_CONTEXTS), dtype="int64", name=sample_id)
            qc_notes.append("No eligible SNPs or simple indels after normalization.")
            res = MatrixGenerationResult(
                sample_id=sample_id,
                genome_build=genome_build,
                assay_type=assay_type,
                sbs96_vector=sbs_vec,
                id83_vector=id_vec,
                sbs_mutation_count=0,
                id_mutation_count=0,
                mnv_excluded_count=mnv_excl,
                qc_notes=qc_notes,
            )
            _save_matrix_outputs(res, output_dir)
            return res

        matrices = matGen.SigProfilerMatrixGeneratorFunc(
            project="med03",
            reference_genome=genome_build,
            path_to_input_files=str(in_dir),
            exome=use_exome,
            bed_file=bed_arg,
            chrom_based=False,
            plot=False,
            tsb_stat=False,
            seqInfo=False,
            volume=vol,
            output_directory=str(out_dir),
        )

    raw_sbs = matrices.get("96") if isinstance(matrices, dict) else None
    raw_id = matrices.get("ID") if isinstance(matrices, dict) else None

    sbs_vec = _align_matrix_series(raw_sbs, safe_stem, CANONICAL_SBS96_CONTEXTS, "SBS96")
    sbs_vec.name = sample_id
    id_vec = _align_matrix_series(raw_id, safe_stem, CANONICAL_ID83_CONTEXTS, "ID83")
    id_vec.name = sample_id

    sbs_total = int(sbs_vec.sum())
    id_total = int(id_vec.sum())
    if snp_n > 0 and sbs_total < snp_n:
        qc_notes.append(
            f"SigProfilerMatrixGenerator retained {sbs_total}/{snp_n} SNP(s) (others outside target/BED/valid context)."
        )
    if indel_n > 0 and id_total < indel_n:
        qc_notes.append(
            f"SigProfilerMatrixGenerator retained {id_total}/{indel_n} indel(s) in ID83."
        )

    res = MatrixGenerationResult(
        sample_id=sample_id,
        genome_build=genome_build,
        assay_type=assay_type,
        sbs96_vector=sbs_vec,
        id83_vector=id_vec,
        sbs_mutation_count=sbs_total,
        id_mutation_count=id_total,
        mnv_excluded_count=mnv_excl,
        qc_notes=qc_notes,
    )
    _save_matrix_outputs(res, output_dir)
    return res


def _save_matrix_outputs(
    res: MatrixGenerationResult, output_dir: Optional[str | pathlib.Path]
) -> None:
    if output_dir is None:
        return
    out = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sbs_path = out / "sbs96_matrix.tsv"
    id_path = out / "id83_matrix.tsv"

    sbs_df = res.sbs96_vector.to_frame()
    sbs_df.index.name = "MutationType"
    sbs_df.to_csv(sbs_path, sep="\t")

    id_df = res.id83_vector.to_frame()
    id_df.index.name = "MutationType"
    id_df.to_csv(id_path, sep="\t")

    res.sbs96_matrix_path = str(sbs_path)
    res.id83_matrix_path = str(id_path)
