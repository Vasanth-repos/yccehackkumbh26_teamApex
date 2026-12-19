"""MAF and compressed MAF (.maf / .maf.gz) parser for MED-03."""

from __future__ import annotations

import csv
import gzip
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.preprocessing.normalization import normalize_genome_build


class MafFormatError(ValueError):
    """Raised when a MAF file is malformed or missing mandatory columns."""


@dataclass
class RawVariantRecord:
    """Raw parsed variant record prior to coordinate normalization and QC."""

    sample_id: str
    chromosome: str
    start_position: int
    end_position: int
    reference_allele: str
    alternate_allele: str
    original_variant_id: str
    source_format: str
    is_maf: bool = False
    gene_symbol: Optional[str] = None
    variant_classification: Optional[str] = None
    variant_type: Optional[str] = None
    ref_read_count: Optional[int] = None
    alt_read_count: Optional[int] = None
    total_depth: Optional[int] = None
    vaf: Optional[float] = None
    mutation_status: Optional[str] = None
    filter_status: Optional[str] = None
    declared_build: Optional[str] = None
    tumor_purity: Optional[float] = None
    major_copy_number: Optional[float] = None
    minor_copy_number: Optional[float] = None
    total_copy_number: Optional[float] = None
    ensembl_gene_id: Optional[str] = None
    transcript_id: Optional[str] = None
    protein_id: Optional[str] = None
    hgvsp_short: Optional[str] = None
    info_somatic_flag: Optional[bool] = None
    info_origin: Optional[str] = None
    multiallelic_split: bool = False
    genotype: Optional[str] = None


_COLUMN_ALIASES: Dict[str, List[str]] = {
    "chromosome": ["Chromosome", "Chrom", "CHR", "chrom", "chr"],
    "start": ["Start_Position", "Start_position", "Start", "POS", "pos"],
    "end": ["End_Position", "End_position", "End"],
    "ref": ["Reference_Allele", "Reference", "Ref", "REF", "ref"],
    "alt2": ["Tumor_Seq_Allele2", "Alternate_Allele", "Alt", "ALT", "alt"],
    "alt1": ["Tumor_Seq_Allele1"],
    "sample": ["Tumor_Sample_Barcode", "Sample_ID", "sample_id", "Sample"],
    "gene": ["Hugo_Symbol", "Gene_Symbol", "Gene", "SYMBOL"],
    "classification": ["Variant_Classification", "Consequence"],
    "variant_type": ["Variant_Type"],
    "ref_count": ["t_ref_count", "Reference_Read_Count", "ref_count"],
    "alt_count": ["t_alt_count", "Alternate_Read_Count", "alt_count"],
    "depth": ["t_depth", "Total_Depth", "DP", "depth"],
    "vaf": ["VAF", "t_vaf", "AF", "Tumor_VAF"],
    "mutation_status": ["Mutation_Status"],
    "filter": ["FILTER", "Filter"],
    "build": ["NCBI_Build", "Genome_Build", "Assembly", "genome_build"],
    "purity": ["tumor_purity", "Tumor_Purity", "purity"],
    "major_cn": ["major_copy_number", "Major_CN", "tcn_major", "major_cn"],
    "minor_cn": ["minor_copy_number", "Minor_CN", "tcn_minor", "minor_cn"],
    "total_cn": ["total_cn", "Total_CN", "total_copy_number", "tcn", "TCN", "CN"],
    "ensembl_gene_id": ["ENSEMBL", "Ensembl_Gene_ID", "ensembl_gene_id", "Gene"],
    "transcript_id": ["Transcript_ID", "Feature", "transcript_id"],
    "protein_id": ["ENSP", "protein_id"],
    "hgvsp_short": ["HGVSp_Short", "HGVSp", "Protein_Change", "AAChange"],
    "db_id": ["dbSNP_RS", "ID", "Variant_ID"],
}


def _find_col(header_map: Dict[str, str], logical_name: str) -> Optional[str]:
    for alias in _COLUMN_ALIASES.get(logical_name, []):
        if alias in header_map:
            return header_map[alias]
        if alias.lower() in header_map:
            return header_map[alias.lower()]
    return None


def _safe_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in {".", "NA", "na", "nan", "NaN", "None", ""}:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in {".", "NA", "na", "nan", "NaN", "None", ""}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in {".", "NA", "na", "nan", "NaN", "None"}:
        return None
    return s


def parse_maf(
    input_path: pathlib.Path,
    selected_sample_id: Optional[str] = None,
) -> Tuple[List[RawVariantRecord], Optional[str], List[str]]:
    """Parse a MAF or compressed MAF file into raw variant records.

    Returns ``(records, detected_genome_build, parse_warnings)``.
    """
    opener = gzip.open if input_path.suffix.lower() == ".gz" else open
    warnings: List[str] = []
    records: List[RawVariantRecord] = []
    detected_builds: set[str] = set()

    with opener(input_path, "rt", encoding="utf-8", errors="replace") as fh:
        # Skip comment/metadata lines starting with '#'
        header_line: Optional[str] = None
        for line in fh:
            stripped = line.rstrip("\r\n")
            if not stripped.strip() or stripped.startswith("#"):
                continue
            header_line = stripped
            break

        if header_line is None:
            raise MafFormatError(f"MAF file '{input_path}' is empty or has no header row.")

        headers = header_line.split("\t")
        if len(headers) < 4:
            raise MafFormatError(
                f"MAF header in '{input_path}' must be tab-delimited with at least 4 columns; got {len(headers)}."
            )

        header_map: Dict[str, str] = {}
        for h in headers:
            h_clean = h.strip()
            header_map[h_clean] = h_clean
            header_map[h_clean.lower()] = h_clean

        col_chr = _find_col(header_map, "chromosome")
        col_start = _find_col(header_map, "start")
        col_ref = _find_col(header_map, "ref")
        col_alt2 = _find_col(header_map, "alt2")
        col_alt1 = _find_col(header_map, "alt1")

        missing_mandatory = []
        if not col_chr:
            missing_mandatory.append("Chromosome")
        if not col_start:
            missing_mandatory.append("Start_Position")
        if not col_ref:
            missing_mandatory.append("Reference_Allele")
        if not col_alt2 and not col_alt1:
            missing_mandatory.append("Tumor_Seq_Allele2 (or Alternate_Allele)")
        if missing_mandatory:
            raise MafFormatError(
                f"MAF file '{input_path}' is missing mandatory column(s): {', '.join(missing_mandatory)}"
            )

        col_end = _find_col(header_map, "end")
        col_sample = _find_col(header_map, "sample")
        col_gene = _find_col(header_map, "gene")
        col_class = _find_col(header_map, "classification")
        col_vtype = _find_col(header_map, "variant_type")
        col_rc = _find_col(header_map, "ref_count")
        col_ac = _find_col(header_map, "alt_count")
        col_dp = _find_col(header_map, "depth")
        col_vaf = _find_col(header_map, "vaf")
        col_mstat = _find_col(header_map, "mutation_status")
        col_filt = _find_col(header_map, "filter")
        col_build = _find_col(header_map, "build")
        col_purity = _find_col(header_map, "purity")
        col_maj_cn = _find_col(header_map, "major_cn")
        col_min_cn = _find_col(header_map, "minor_cn")
        col_tot_cn = _find_col(header_map, "total_cn")
        col_ensg = _find_col(header_map, "ensembl_gene_id")
        col_tx = _find_col(header_map, "transcript_id")
        col_prot = _find_col(header_map, "protein_id")
        col_hgvsp = _find_col(header_map, "hgvsp_short")
        col_db_id = _find_col(header_map, "db_id")

        reader = csv.DictReader(fh, fieldnames=headers, delimiter="\t")
        for row_idx, row in enumerate(reader, start=2):
            if not row or all(v is None or str(v).strip() == "" for v in row.values()):
                continue
            if None in row and row[None]:
                raise MafFormatError(
                    f"Malformed MAF row {row_idx} in '{input_path}': extra tab-delimited fields."
                )

            sample_val = _clean_str(row.get(col_sample)) if col_sample else None
            if not sample_val:
                sample_val = selected_sample_id or input_path.stem.split(".")[0]
            if selected_sample_id and sample_val != selected_sample_id:
                continue

            chrom_raw = _clean_str(row.get(col_chr))
            start_val = _safe_int(row.get(col_start))
            ref_raw = _clean_str(row.get(col_ref))
            if not chrom_raw or start_val is None or not ref_raw:
                raise MafFormatError(
                    f"Malformed MAF row {row_idx} in '{input_path}': missing Chromosome, Start_Position, or Reference_Allele."
                )

            end_val = _safe_int(row.get(col_end)) if col_end else None
            if end_val is None:
                end_val = start_val if ref_raw == "-" else start_val + len(ref_raw) - 1

            alt2_raw = _clean_str(row.get(col_alt2)) if col_alt2 else None
            alt1_raw = _clean_str(row.get(col_alt1)) if col_alt1 else None
            alt_raw = alt2_raw
            if not alt_raw or alt_raw.upper() == ref_raw.upper():
                if alt1_raw and alt1_raw.upper() != ref_raw.upper():
                    alt_raw = alt1_raw
            if not alt_raw:
                raise MafFormatError(
                    f"Malformed MAF row {row_idx} in '{input_path}': missing alternate allele."
                )

            raw_build = _clean_str(row.get(col_build)) if col_build else None
            if raw_build:
                norm_b = normalize_genome_build(raw_build)
                if norm_b:
                    detected_builds.add(norm_b)
                else:
                    warnings.append(f"Unrecognized NCBI_Build value '{raw_build}' at row {row_idx}.")

            db_id = _clean_str(row.get(col_db_id)) if col_db_id else None
            orig_id = db_id or f"{sample_val}:{chrom_raw}:{start_val}:{ref_raw}>{alt_raw}"

            ensg_val = _clean_str(row.get(col_ensg)) if col_ensg else None
            if ensg_val and col_ensg == col_gene and not ensg_val.upper().startswith("ENSG"):
                ensg_val = None

            records.append(
                RawVariantRecord(
                    sample_id=sample_val,
                    chromosome=chrom_raw,
                    start_position=start_val,
                    end_position=end_val,
                    reference_allele=ref_raw,
                    alternate_allele=alt_raw,
                    original_variant_id=orig_id,
                    source_format="MAF",
                    is_maf=True,
                    gene_symbol=_clean_str(row.get(col_gene)) if col_gene else None,
                    variant_classification=_clean_str(row.get(col_class)) if col_class else None,
                    variant_type=_clean_str(row.get(col_vtype)) if col_vtype else None,
                    ref_read_count=_safe_int(row.get(col_rc)) if col_rc else None,
                    alt_read_count=_safe_int(row.get(col_ac)) if col_ac else None,
                    total_depth=_safe_int(row.get(col_dp)) if col_dp else None,
                    vaf=_safe_float(row.get(col_vaf)) if col_vaf else None,
                    mutation_status=_clean_str(row.get(col_mstat)) if col_mstat else None,
                    filter_status=_clean_str(row.get(col_filt)) if col_filt else None,
                    declared_build=normalize_genome_build(raw_build) if raw_build else None,
                    tumor_purity=_safe_float(row.get(col_purity)) if col_purity else None,
                    major_copy_number=_safe_float(row.get(col_maj_cn)) if col_maj_cn else None,
                    minor_copy_number=_safe_float(row.get(col_min_cn)) if col_min_cn else None,
                    total_copy_number=_safe_float(row.get(col_tot_cn)) if col_tot_cn else None,
                    ensembl_gene_id=ensg_val,
                    transcript_id=_clean_str(row.get(col_tx)) if col_tx else None,
                    protein_id=_clean_str(row.get(col_prot)) if col_prot else None,
                    hgvsp_short=_clean_str(row.get(col_hgvsp)) if col_hgvsp else None,
                )
            )

    if len(detected_builds) > 1:
        raise MafFormatError(
            f"Conflicting genome builds detected inside MAF file '{input_path}': {sorted(detected_builds)}"
        )
    file_build = next(iter(detected_builds)) if detected_builds else None
    return records, file_build, warnings
