"""Quality control, filtering, VAF calculation, and preprocessing orchestration."""

from __future__ import annotations

import csv
import gzip
import json
import pathlib
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from src.preprocessing.maf_parser import MafFormatError, RawVariantRecord, parse_maf
from src.preprocessing.normalization import (
    GenomeReferenceReader,
    normalize_chromosome,
    normalize_genome_build,
    normalize_variant_alleles,
    validate_reference_allele,
)
from src.preprocessing.vcf_parser import (
    VcfFormatError,
    VcfSampleSelectionError,
    parse_vcf,
)
from src.schemas.variants import NormalizedVariant, PreprocessingSummary


class PreprocessingError(Exception):
    """Base error for input preprocessing failures."""


class MalformedInputError(PreprocessingError):
    """Raised when an input file cannot be parsed or lacks mandatory fields."""


class GenomeBuildError(PreprocessingError):
    """Raised when genome build is missing or conflicting."""


class SampleSelectionError(PreprocessingError):
    """Raised when multi-sample selection fails."""


_SYNONYMOUS_TERMS = {
    "silent",
    "synonymous_variant",
    "synonymous",
    "synonymous_snv",
}

_DEFAULT_EXCLUDED_FILTERS = {
    "LOW_QUAL",
    "REJECT",
    "FAIL",
    "ARTIFACT",
    "GERMLINE_RISK",
    "PANEL_OF_NORMALS",
    "STRAND_ARTIFACT",
    "OXOG",
    "CONTAINED",
    "DUPLICATE",
}

_DEFAULT_NON_SOMATIC = {
    "germline",
    "common_germline",
    "rare_germline",
    "wildtype",
    "normal",
    "falsepositive",
    "false_positive",
}


def detect_file_format(input_path: pathlib.Path) -> str:
    """Detect whether an input path is MAF or VCF (plain or gzipped)."""
    name_lower = input_path.name.lower()
    if name_lower.endswith(".vcf") or name_lower.endswith(".vcf.gz"):
        return "VCF"
    if (
        name_lower.endswith(".maf")
        or name_lower.endswith(".maf.gz")
        or name_lower.endswith(".tsv")
        or name_lower.endswith(".txt")
        or name_lower.endswith(".tsv.gz")
    ):
        return "MAF"

    opener = gzip.open if name_lower.endswith(".gz") else open
    try:
        with opener(input_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("##fileformat=VCF") or line.startswith("#CHROM"):
                    return "VCF"
                if not line.startswith("#") and "\t" in line:
                    return "MAF"
    except OSError as exc:
        raise MalformedInputError(f"Cannot read input file '{input_path}': {exc}") from exc
    raise MalformedInputError(f"Unsupported or unrecognized variant file format: '{input_path}'.")


def _load_bed_intervals(bed_path: pathlib.Path) -> Dict[str, List[Tuple[int, int]]]:
    """Load 0-based half-open BED intervals converted to 1-based closed intervals."""
    if not bed_path.exists():
        raise MalformedInputError(f"Capture/callable BED file not found: '{bed_path}'.")
    intervals: Dict[str, List[Tuple[int, int]]] = {}
    with open(bed_path, "rt", encoding="utf-8") as fh:
        for line_num, line in enumerate(fh, start=1):
            s = line.strip()
            if not s or s.startswith(("#", "track", "browser")):
                continue
            parts = s.split("\t")
            if len(parts) < 3:
                parts = s.split()
            if len(parts) < 3:
                raise MalformedInputError(f"Malformed BED line {line_num} in '{bed_path}'.")
            chrom = normalize_chromosome(parts[0])
            if chrom is None:
                continue
            try:
                start_0 = int(parts[1])
                end_1 = int(parts[2])
            except ValueError as exc:
                raise MalformedInputError(
                    f"Invalid BED coordinates at line {line_num} in '{bed_path}'."
                ) from exc
            if end_1 <= start_0:
                continue
            intervals.setdefault(chrom, []).append((start_0 + 1, end_1))
    for chrom in intervals:
        intervals[chrom].sort()
    return intervals


def _position_in_bed(
    chrom: str, start: int, end: int, intervals: Dict[str, List[Tuple[int, int]]]
) -> bool:
    ranges = intervals.get(chrom)
    if not ranges:
        return False
    # Binary search for interval overlap
    lo, hi = 0, len(ranges) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        r_start, r_end = ranges[mid]
        if end < r_start:
            hi = mid - 1
        elif start > r_end:
            lo = mid + 1
        else:
            return True
    return False


def _resolve_assay_type(metadata: Dict[str, Any], warnings: List[str]) -> str:
    raw_assay = metadata.get("assay_type")
    bed_file = metadata.get("bed_file")
    if raw_assay:
        assay_u = str(raw_assay).strip().upper()
        if assay_u in {"WGS", "WHOLE_GENOME", "GENOME"}:
            return "WGS"
        if assay_u in {"WES", "WXS", "EXOME", "WHOLE_EXOME"}:
            return "WES"
        if assay_u in {"TARGETED", "PANEL"}:
            return "TARGETED"
    if bed_file:
        warnings.append(
            "Assay type was not explicitly declared; inferred 'WES' context from supplied capture BED file."
        )
        return "WES"
    warnings.append(
        "Assay type is ambiguous (neither assay_type nor capture BED provided); defaulting to WGS reference signatures with uncertainty flag."
    )
    return "UNKNOWN"


def _compute_vaf(
    raw_vaf: Optional[float],
    ref_count: Optional[int],
    alt_count: Optional[int],
    total_depth: Optional[int],
) -> Tuple[Optional[float], Optional[int]]:
    """Calculate VAF from validated read counts when available, returning (vaf, depth)."""
    resolved_depth = total_depth
    if ref_count is not None and alt_count is not None:
        if ref_count >= 0 and alt_count >= 0:
            summed = ref_count + alt_count
            if resolved_depth is None or resolved_depth < summed:
                resolved_depth = summed
            if resolved_depth > 0:
                return round(alt_count / resolved_depth, 6), resolved_depth
    if alt_count is not None and resolved_depth is not None and resolved_depth > 0 and alt_count >= 0:
        if alt_count <= resolved_depth:
            return round(alt_count / resolved_depth, 6), resolved_depth
    if raw_vaf is not None and 0.0 <= raw_vaf <= 1.0:
        return round(raw_vaf, 6), resolved_depth
    return None, resolved_depth


def _filter_is_failed(filter_status: Optional[str], excluded_flags: set[str]) -> Optional[str]:
    if not filter_status:
        return None
    tokens = {t.strip().upper() for t in filter_status.replace(",", ";").split(";") if t.strip()}
    if not tokens or tokens <= {"PASS", "."}:
        return None
    matched = tokens & excluded_flags
    if matched:
        return f"failed_filter:{','.join(sorted(matched))}"
    return f"non_pass_filter:{','.join(sorted(tokens))}"


def preprocess_variants(
    input_path: str | pathlib.Path,
    metadata: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    output_dir: Optional[str | pathlib.Path] = None,
) -> Tuple[List[NormalizedVariant], PreprocessingSummary]:
    """Parse, normalize, validate, and QC-filter variants from a MAF or VCF file.

    Args:
        input_path: Path to MAF/VCF (plain or gzipped).
        metadata: Sample & assay metadata (``genome_build``, ``sample_id``, ``assay_type``,
            ``tumor_purity``, ``major_copy_number``, ``minor_copy_number``, ``bed_file``,
            ``reference_fasta``).
        config: Module 1 configuration dict.
        output_dir: Optional directory to write ``normalized_variants.tsv`` and
            ``preprocessing_report.json``.

    Returns:
        Tuple of ``(all_normalized_variants, PreprocessingSummary)``.
        Retained somatic variants have ``variant.is_retained == True``.
    """
    path = pathlib.Path(input_path)
    if not path.exists() or not path.is_file():
        raise MalformedInputError(f"Input variant file does not exist: '{path}'.")

    meta = dict(metadata or {})
    cfg = dict(config or {})
    qc_cfg = cfg.get("preprocessing", {})
    ref_cfg = cfg.get("references", {})

    file_format = detect_file_format(path)
    selected_sample = meta.get("tumor_sample_id") or meta.get("sample_id")

    try:
        if file_format == "VCF":
            raw_records, file_build, header_samples, parse_warnings = parse_vcf(
                path, selected_sample_id=selected_sample
            )
        else:
            raw_records, file_build, parse_warnings = parse_maf(
                path, selected_sample_id=selected_sample
            )
            header_samples = []
    except (VcfFormatError, MafFormatError) as exc:
        raise MalformedInputError(str(exc)) from exc
    except VcfSampleSelectionError as exc:
        raise SampleSelectionError(str(exc)) from exc

    # Resolve & strictly validate genome build (never silently guess!)
    declared_meta_build = normalize_genome_build(meta.get("genome_build"))
    if meta.get("genome_build") and declared_meta_build is None:
        raise GenomeBuildError(
            f"Unsupported genome build in metadata: '{meta.get('genome_build')}'. Expected GRCh37/hg19 or GRCh38/hg38."
        )
    if declared_meta_build and file_build and declared_meta_build != file_build:
        raise GenomeBuildError(
            f"Genome build mismatch: metadata declares '{declared_meta_build}' but input file declares '{file_build}'."
        )
    genome_build = declared_meta_build or file_build
    if genome_build is None:
        raise GenomeBuildError(
            "Genome build was not declared in metadata['genome_build'] or file headers; refusing to guess."
        )

    warnings: List[str] = list(parse_warnings)
    assay_type = _resolve_assay_type(meta, warnings)

    bed_intervals: Optional[Dict[str, List[Tuple[int, int]]]] = None
    if meta.get("bed_file"):
        bed_intervals = _load_bed_intervals(pathlib.Path(meta["bed_file"]))

    sig_volume = meta.get("sigprofiler_volume") or ref_cfg.get("sigprofiler_volume")
    fasta_path = meta.get("reference_fasta")
    ref_reader = GenomeReferenceReader(
        genome_build=genome_build,
        sigprofiler_volume=sig_volume,
        fasta_path=fasta_path,
    )
    if not ref_reader.is_available:
        warnings.append(
            f"Reference sequence assets for {genome_build} are not installed; reference allele validation skipped."
        )

    excluded_flags = {f.upper() for f in qc_cfg.get("excluded_filter_flags", _DEFAULT_EXCLUDED_FILTERS)}
    non_somatic_terms = {t.lower() for t in qc_cfg.get("non_somatic_statuses", _DEFAULT_NON_SOMATIC)}
    low_vaf_thresh = float(qc_cfg.get("low_vaf_warn_threshold", 0.05))
    germ_lo, germ_hi = qc_cfg.get("possible_germline_vaf_range", [0.40, 0.60])
    min_alt_support = int(qc_cfg.get("min_alt_reads_support", 2))

    # Metadata-level optional purity / CN (only used if variant lacks row-level value)
    meta_purity = meta.get("tumor_purity")
    if meta_purity is not None:
        try:
            meta_purity = float(meta_purity)
        except (TypeError, ValueError) as exc:
            raise MalformedInputError(f"Invalid tumor_purity value: {meta_purity!r}") from exc
        if not (0.0 < meta_purity <= 1.0):
            raise MalformedInputError(
                f"tumor_purity must be in (0, 1], got {meta_purity}."
            )
    meta_maj_cn = meta.get("major_copy_number")
    meta_min_cn = meta.get("minor_copy_number")

    normalized_all: List[NormalizedVariant] = []
    seen_keys: set[Tuple[str, str, int, str, str]] = set()
    excluded_by_reason: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    variant_type_counts: Counter[str] = Counter()
    samples_detected: set[str] = set(header_samples)
    duplicates_removed = 0
    ref_mismatches = 0
    synonymous_retained = 0
    low_vaf_retained = 0
    possible_germline_flagged = 0
    multiallelic_split_count = 0

    for raw in raw_records:
        samples_detected.add(raw.sample_id)
        if raw.multiallelic_split:
            multiallelic_split_count += 1

        qc_flags: List[str] = []
        if raw.multiallelic_split:
            qc_flags.append("MULTIALLELIC_SPLIT")

        norm_chrom = normalize_chromosome(raw.chromosome)
        if norm_chrom is None:
            reason = "unsupported_chromosome"
            excluded_by_reason[reason] += 1
            warning_counts[reason] += 1
            normalized_all.append(
                NormalizedVariant(
                    sample_id=raw.sample_id,
                    chromosome=raw.chromosome,
                    start_position=raw.start_position,
                    end_position=raw.end_position,
                    reference_allele=raw.reference_allele,
                    alternate_allele=raw.alternate_allele,
                    genome_build=genome_build,
                    original_variant_id=raw.original_variant_id,
                    normalized_variant_id=f"{genome_build}:{raw.chromosome}:{raw.start_position}:{raw.reference_allele}>{raw.alternate_allele}",
                    gene_symbol=raw.gene_symbol,
                    variant_classification=raw.variant_classification,
                    variant_type=raw.variant_type,
                    original_chromosome=raw.chromosome,
                    original_start=raw.start_position,
                    original_reference=raw.reference_allele,
                    original_alternate=raw.alternate_allele,
                    qc_flags=["UNSUPPORTED_CHROMOSOME"],
                    is_retained=False,
                    exclusion_reason=reason,
                )
            )
            continue

        if raw.start_position < 1 or raw.end_position < raw.start_position:
            raise MalformedInputError(
                f"Invalid genomic coordinates ({raw.chromosome}:{raw.start_position}-{raw.end_position})."
            )

        # Normalize alleles & coordinates
        try:
            norm_start, norm_end, norm_ref, norm_alt, vtype = normalize_variant_alleles(
                chrom=norm_chrom,
                start=raw.start_position,
                end=raw.end_position,
                ref=raw.reference_allele,
                alt=raw.alternate_allele,
                is_maf=raw.is_maf,
                ref_reader=ref_reader,
            )
        except ValueError as exc:
            reason = "malformed_allele"
            excluded_by_reason[reason] += 1
            warning_counts[reason] += 1
            normalized_all.append(
                NormalizedVariant(
                    sample_id=raw.sample_id,
                    chromosome=norm_chrom,
                    start_position=raw.start_position,
                    end_position=raw.end_position,
                    reference_allele=raw.reference_allele,
                    alternate_allele=raw.alternate_allele,
                    genome_build=genome_build,
                    original_variant_id=raw.original_variant_id,
                    normalized_variant_id=f"{genome_build}:{norm_chrom}:{raw.start_position}:{raw.reference_allele}>{raw.alternate_allele}",
                    qc_flags=["MALFORMED_ALLELE"],
                    is_retained=False,
                    exclusion_reason=reason,
                )
            )
            continue

        if norm_ref == norm_alt:
            reason = "ref_equals_alt"
            excluded_by_reason[reason] += 1
            continue

        # Validate reference allele against reference genome (never silently correct!)
        ref_valid = validate_reference_allele(norm_chrom, norm_start, norm_ref, ref_reader)
        if ref_valid is False:
            ref_mismatches += 1
            qc_flags.append("REFERENCE_MISMATCH")
            warning_counts["reference_allele_mismatch"] += 1

        vaf, resolved_depth = _compute_vaf(
            raw.vaf, raw.ref_read_count, raw.alt_read_count, raw.total_depth
        )

        # Determine retention vs exclusion
        exclusion_reason: Optional[str] = None
        if ref_valid is False:
            exclusion_reason = "reference_allele_mismatch"

        # Non-somatic filter
        if exclusion_reason is None and raw.mutation_status:
            if raw.mutation_status.strip().lower() in non_somatic_terms:
                exclusion_reason = f"non_somatic_status:{raw.mutation_status.strip()}"
        if exclusion_reason is None and raw.info_somatic_flag is False:
            exclusion_reason = "non_somatic_vcf_flag"

        # Quality filter
        if exclusion_reason is None:
            filt_reason = _filter_is_failed(raw.filter_status, excluded_flags)
            if filt_reason:
                exclusion_reason = filt_reason

        # BED callable-region filter
        if exclusion_reason is None and bed_intervals is not None:
            if not _position_in_bed(norm_chrom, norm_start, norm_end, bed_intervals):
                exclusion_reason = "outside_callable_bed"

        # Duplicate check (strictly per sample_id!)
        dedup_key = (raw.sample_id, norm_chrom, norm_start, norm_ref, norm_alt)
        if exclusion_reason is None and dedup_key in seen_keys:
            exclusion_reason = "duplicate_variant_in_sample"
            duplicates_removed += 1
        elif exclusion_reason is None:
            seen_keys.add(dedup_key)

        # Preserve supported low-VAF somatic mutations & check read support if read counts exist
        if exclusion_reason is None and vaf is not None and vaf < low_vaf_thresh:
            if raw.alt_read_count is not None and raw.alt_read_count < min_alt_support:
                exclusion_reason = "insufficient_alt_read_support"
            else:
                qc_flags.append("LOW_VAF_PRESERVED")
                low_vaf_retained += 1
                warning_counts["low_vaf_preserved"] += 1

        # Flag possible germline contamination when VAF ~ 0.5 without somatic confirmation
        is_confirmed_somatic = bool(
            (raw.mutation_status and raw.mutation_status.strip().lower() == "somatic")
            or raw.info_somatic_flag is True
        )
        if (
            exclusion_reason is None
            and vaf is not None
            and germ_lo <= vaf <= germ_hi
            and not is_confirmed_somatic
        ):
            qc_flags.append("POSSIBLE_GERMLINE_UNCONFIRMED")
            possible_germline_flagged += 1
            warning_counts["possible_germline_unconfirmed"] += 1

        # Preserve synonymous mutations explicitly
        if (
            exclusion_reason is None
            and raw.variant_classification
            and raw.variant_classification.strip().lower() in _SYNONYMOUS_TERMS
        ):
            qc_flags.append("SYNONYMOUS_PRESERVED")
            synonymous_retained += 1

        if vtype in {"DNP", "TNP", "ONP"}:
            qc_flags.append("MNV_PRESERVED_NOT_SPLIT")

        is_retained = exclusion_reason is None
        if not is_retained:
            excluded_by_reason[exclusion_reason] += 1
        else:
            variant_type_counts[vtype] += 1

        # Normalize unresolved gene/consequence tokens & somatic confirmation
        clean_gene = raw.gene_symbol
        if clean_gene and clean_gene.strip().lower() in {".", "unknown", "intergenic", "na", "none"}:
            clean_gene = None

        confirmed_somatic: Optional[bool]
        if raw.mutation_status and raw.mutation_status.strip().lower() in non_somatic_terms:
            confirmed_somatic = False
        elif raw.info_somatic_flag is False:
            confirmed_somatic = False
        elif is_confirmed_somatic:
            confirmed_somatic = True
        else:
            confirmed_somatic = None

        norm_id = f"{genome_build}:{norm_chrom}:{norm_start}:{norm_ref}>{norm_alt}"
        normalized_all.append(
            NormalizedVariant(
                sample_id=raw.sample_id,
                chromosome=norm_chrom,
                start_position=norm_start,
                end_position=norm_end,
                reference_allele=norm_ref,
                alternate_allele=norm_alt,
                genome_build=genome_build,
                original_variant_id=raw.original_variant_id,
                normalized_variant_id=norm_id,
                gene_symbol=clean_gene,
                variant_classification=raw.variant_classification,
                variant_type=vtype,
                ref_read_count=raw.ref_read_count,
                alt_read_count=raw.alt_read_count,
                total_depth=resolved_depth,
                vaf=vaf,
                mutation_status=raw.mutation_status,
                filter_status=raw.filter_status,
                tumor_purity=raw.tumor_purity if raw.tumor_purity is not None else meta_purity,
                major_copy_number=(
                    raw.major_copy_number if raw.major_copy_number is not None else meta_maj_cn
                ),
                minor_copy_number=(
                    raw.minor_copy_number if raw.minor_copy_number is not None else meta_min_cn
                ),
                total_copy_number=raw.total_copy_number,
                ensembl_gene_id=raw.ensembl_gene_id,
                transcript_id=raw.transcript_id,
                protein_id=raw.protein_id,
                hgvsp_short=raw.hgvsp_short,
                is_confirmed_somatic=confirmed_somatic,
                original_chromosome=raw.chromosome,
                original_start=raw.start_position,
                original_reference=raw.reference_allele,
                original_alternate=raw.alternate_allele,
                reference_validated=ref_valid,
                qc_flags=qc_flags,
                is_retained=is_retained,
                exclusion_reason=exclusion_reason,
            )
        )

    retained_variants = [v for v in normalized_all if v.is_retained]
    if ref_mismatches > 0:
        warnings.append(
            f"Excluded {ref_mismatches} variant(s) due to reference allele mismatch against {genome_build}."
        )
    if possible_germline_flagged > 0:
        warnings.append(
            f"Flagged {possible_germline_flagged} variant(s) with VAF in [{germ_lo}, {germ_hi}] and unconfirmed somatic status as possible germline contamination."
        )

    # Track missing optional fields across retained variants (never invented)
    missing_optional: List[str] = []
    if not retained_variants or all(v.vaf is None for v in retained_variants):
        missing_optional.append("vaf")
    if not retained_variants or all(v.total_depth is None for v in retained_variants):
        missing_optional.append("total_sequencing_depth")
    if not retained_variants or all(v.tumor_purity is None for v in retained_variants):
        missing_optional.append("tumor_purity")
    if (not retained_variants or all(v.major_copy_number is None and v.total_copy_number is None for v in retained_variants)) and not meta.get("seg_file"):
        missing_optional.append("copy_number")
    if not meta.get("bed_file"):
        missing_optional.append("callable_bed_file")

    effective_selected = selected_sample or (
        sorted(samples_detected)[0] if len(samples_detected) == 1 else None
    )

    out_variants_path: Optional[str] = None
    out_report_path: Optional[str] = None
    summary = PreprocessingSummary(
        input_path=str(path),
        file_format=file_format,
        genome_build=genome_build,
        assay_type=assay_type,
        total_records_read=len(raw_records),
        retained_records=len(retained_variants),
        excluded_records=len(normalized_all) - len(retained_variants),
        samples_detected=sorted(samples_detected),
        selected_sample_id=effective_selected,
        variant_type_counts=dict(variant_type_counts),
        excluded_by_reason=dict(excluded_by_reason),
        qc_warning_counts=dict(warning_counts),
        qc_warnings=warnings,
        missing_optional_fields=missing_optional,
        reference_validation_performed=ref_reader.is_available,
        reference_mismatches=ref_mismatches,
        duplicates_removed=duplicates_removed,
        synonymous_retained=synonymous_retained,
        low_vaf_retained=low_vaf_retained,
        possible_germline_flagged=possible_germline_flagged,
        multiallelic_split_count=multiallelic_split_count,
    )

    if output_dir is not None:
        out_dir = pathlib.Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        tsv_path = out_dir / "normalized_variants.tsv"
        report_path = out_dir / "preprocessing_report.json"
        _write_normalized_tsv(tsv_path, retained_variants)
        summary.output_variants_path = str(tsv_path)
        summary.output_report_path = str(report_path)
        report_path.write_text(json.dumps(summary.to_dict(), indent=2), encoding="utf-8")

    return normalized_all, summary


_TSV_COLUMNS = [
    "sample_id",
    "chromosome",
    "start_position",
    "end_position",
    "reference_allele",
    "alternate_allele",
    "gene_symbol",
    "variant_classification",
    "variant_type",
    "ref_read_count",
    "alt_read_count",
    "total_depth",
    "vaf",
    "mutation_status",
    "filter_status",
    "genome_build",
    "tumor_purity",
    "major_copy_number",
    "minor_copy_number",
    "original_variant_id",
    "normalized_variant_id",
    "reference_validated",
    "qc_flags",
    "total_copy_number",
    "ensembl_gene_id",
    "transcript_id",
    "protein_id",
    "hgvsp_short",
    "is_confirmed_somatic",
]


def _write_normalized_tsv(tsv_path: pathlib.Path, variants: List[NormalizedVariant]) -> None:
    with open(tsv_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(_TSV_COLUMNS)
        for v in variants:
            writer.writerow(
                [
                    v.sample_id,
                    v.chromosome,
                    v.start_position,
                    v.end_position,
                    v.reference_allele,
                    v.alternate_allele,
                    "" if v.gene_symbol is None else v.gene_symbol,
                    "" if v.variant_classification is None else v.variant_classification,
                    "" if v.variant_type is None else v.variant_type,
                    "" if v.ref_read_count is None else v.ref_read_count,
                    "" if v.alt_read_count is None else v.alt_read_count,
                    "" if v.total_depth is None else v.total_depth,
                    "" if v.vaf is None else v.vaf,
                    "" if v.mutation_status is None else v.mutation_status,
                    "" if v.filter_status is None else v.filter_status,
                    v.genome_build,
                    "" if v.tumor_purity is None else v.tumor_purity,
                    "" if v.major_copy_number is None else v.major_copy_number,
                    "" if v.minor_copy_number is None else v.minor_copy_number,
                    v.original_variant_id,
                    v.normalized_variant_id,
                    "" if v.reference_validated is None else v.reference_validated,
                    ";".join(v.qc_flags),
                    "" if v.total_copy_number is None else v.total_copy_number,
                    "" if v.ensembl_gene_id is None else v.ensembl_gene_id,
                    "" if v.transcript_id is None else v.transcript_id,
                    "" if v.protein_id is None else v.protein_id,
                    "" if v.hgvsp_short is None else v.hgvsp_short,
                    "" if v.is_confirmed_somatic is None else v.is_confirmed_somatic,
                ]
            )
