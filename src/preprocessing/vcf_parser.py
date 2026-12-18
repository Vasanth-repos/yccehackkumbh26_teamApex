"""VCF and compressed VCF (.vcf / .vcf.gz) parser for MED-03."""

from __future__ import annotations

import gzip
import pathlib
import re
from typing import Dict, List, Optional, Tuple

from src.preprocessing.maf_parser import RawVariantRecord
from src.preprocessing.normalization import normalize_genome_build


class VcfFormatError(ValueError):
    """Raised when a VCF file violates VCF header or field requirements."""


class VcfSampleSelectionError(ValueError):
    """Raised when tumour sample selection in a multi-sample VCF is ambiguous or missing."""


_MANDATORY_VCF_COLS = ["#CHROM", "POS", "ID", "REF", "ALT", "QUAL", "FILTER", "INFO"]


def _parse_info(info_str: str) -> Dict[str, str]:
    info: Dict[str, str] = {}
    if not info_str or info_str == ".":
        return info
    for token in info_str.split(";"):
        if not token:
            continue
        if "=" in token:
            k, v = token.split("=", 1)
            info[k.strip()] = v.strip()
        else:
            info[token.strip()] = "TRUE"
    return info


def _parse_format_sample(fmt_str: str, sample_str: str) -> Dict[str, str]:
    keys = fmt_str.split(":")
    vals = sample_str.split(":")
    return {k: vals[i] if i < len(vals) else "." for i, k in enumerate(keys)}


def _safe_int_token(val: Optional[str]) -> Optional[int]:
    if val is None or val in {".", "", "NA"}:
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


def _safe_float_token(val: Optional[str]) -> Optional[float]:
    if val is None or val in {".", "", "NA"}:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _extract_csq_metadata(info_dict: Dict[str, str], alt_allele: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Extract gene, consequence, and origin from CIViC/VEP-like CSQ strings if present."""
    csq = info_dict.get("CSQ")
    gene = info_dict.get("GN") or info_dict.get("GENE") or info_dict.get("Hugo_Symbol")
    consequence: Optional[str] = None
    origin: Optional[str] = None
    if csq:
        entries = csq.split(",")
        for entry in entries:
            parts = entry.split("|")
            if len(parts) >= 3:
                if not consequence and parts[1]:
                    consequence = parts[1].split("&")[0]
                if not gene and parts[2]:
                    gene = parts[2]
                if len(parts) >= 25 and not origin and parts[24]:
                    origin = parts[24]
                break
    return gene, consequence, origin


def parse_vcf(
    input_path: pathlib.Path,
    selected_sample_id: Optional[str] = None,
) -> Tuple[List[RawVariantRecord], Optional[str], List[str], List[str]]:
    """Parse a VCF or compressed VCF file into raw variant records.

    Handles single-sample, multi-sample (explicit tumour selection), site-only VCFs,
    FORMAT read-count fields (AD, DP, AF, AO/RO), and multiallelic ALT splitting.

    Returns ``(records, detected_genome_build, samples_in_header, parse_warnings)``.
    """
    opener = gzip.open if input_path.suffix.lower() == ".gz" else open
    warnings: List[str] = []
    records: List[RawVariantRecord] = []
    detected_build: Optional[str] = None
    tumor_header_hint: Optional[str] = None
    header_cols: Optional[List[str]] = None
    saw_fileformat = False

    with opener(input_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue
            if line.startswith("##"):
                if line.startswith("##fileformat="):
                    saw_fileformat = True
                elif line.startswith("##reference="):
                    ref_val = line.split("=", 1)[1]
                    b = normalize_genome_build(ref_val)
                    if b:
                        detected_build = b
                elif line.startswith("##contig=") and detected_build is None:
                    m = re.search(r"assembly=([^,>]+)", line, flags=re.IGNORECASE)
                    if m:
                        b = normalize_genome_build(m.group(1))
                        if b:
                            detected_build = b
                elif line.lower().startswith("##tumor_sample="):
                    tumor_header_hint = line.split("=", 1)[1].strip()
                continue

            if line.startswith("#CHROM"):
                header_cols = line.split("\t")
                if len(header_cols) < 8 or header_cols[:8] != _MANDATORY_VCF_COLS:
                    raise VcfFormatError(
                        f"VCF header in '{input_path}' must start with tab-delimited columns {_MANDATORY_VCF_COLS}; got {header_cols[:8]}."
                    )
                break

            raise VcfFormatError(
                f"Malformed VCF '{input_path}': encountered data line before #CHROM header at line {line_num}."
            )

        if header_cols is None:
            raise VcfFormatError(f"VCF file '{input_path}' is missing the #CHROM header line.")
        if not saw_fileformat:
            warnings.append("VCF header is missing ##fileformat line.")

        sample_names = header_cols[9:] if len(header_cols) > 9 else []
        target_sample_idx: Optional[int] = None
        effective_sample_id: str

        if len(sample_names) == 0:
            # Site-only VCF (e.g. CIViC accepted VCF)
            effective_sample_id = selected_sample_id or input_path.stem.split(".")[0]
        elif len(sample_names) == 1:
            if selected_sample_id and selected_sample_id != sample_names[0]:
                raise VcfSampleSelectionError(
                    f"Requested sample '{selected_sample_id}' not found in VCF samples {sample_names}."
                )
            target_sample_idx = 0
            effective_sample_id = sample_names[0]
        else:
            # Multi-sample VCF: require explicit selection or ##tumor_sample header
            candidate = selected_sample_id or tumor_header_hint
            if candidate is None:
                raise VcfSampleSelectionError(
                    f"Multi-sample VCF contains samples {sample_names}; please specify metadata['sample_id'] explicitly."
                )
            if candidate not in sample_names:
                raise VcfSampleSelectionError(
                    f"Requested tumour sample '{candidate}' not found in VCF sample columns {sample_names}."
                )
            target_sample_idx = sample_names.index(candidate)
            effective_sample_id = candidate

        # Re-open/continue reading variant lines from the same file handle
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 8:
                raise VcfFormatError(
                    f"Malformed VCF record in '{input_path}': expected >= 8 columns, got {len(fields)}."
                )
            if len(sample_names) > 0 and len(fields) < 9 + len(sample_names):
                raise VcfFormatError(
                    f"Malformed VCF record in '{input_path}': expected {9 + len(sample_names)} columns for samples, got {len(fields)}."
                )

            chrom, pos_str, var_id, ref, alt_field, _qual, filt, info_str = fields[:8]
            try:
                pos = int(pos_str)
            except ValueError as exc:
                raise VcfFormatError(f"Invalid POS '{pos_str}' in VCF '{input_path}'.") from exc

            if alt_field in {".", "*"} or not alt_field:
                continue

            info_dict = _parse_info(info_str)
            fmt_dict: Dict[str, str] = {}
            if target_sample_idx is not None:
                fmt_str = fields[8]
                sample_str = fields[9 + target_sample_idx]
                fmt_dict = _parse_format_sample(fmt_str, sample_str)

            gt = fmt_dict.get("GT")
            if gt is not None and gt in {"0/0", "0|0", "./.", ".|."}:
                # Skip homozygous reference or uncalled genotype in selected tumour sample
                continue

            alts = [a.strip() for a in alt_field.split(",") if a.strip() and a.strip() != "*"]
            if not alts:
                continue
            is_multiallelic = len(alts) > 1

            # Extract sample-level read depths
            ad_vals: Optional[List[Optional[int]]] = None
            if "AD" in fmt_dict and fmt_dict["AD"] not in {".", ""}:
                ad_vals = [_safe_int_token(x) for x in fmt_dict["AD"].split(",")]

            ao_vals: Optional[List[Optional[int]]] = None
            if "AO" in fmt_dict and fmt_dict["AO"] not in {".", ""}:
                ao_vals = [_safe_int_token(x) for x in fmt_dict["AO"].split(",")]
            ro_val = _safe_int_token(fmt_dict.get("RO"))

            af_vals: Optional[List[Optional[float]]] = None
            if "AF" in fmt_dict and fmt_dict["AF"] not in {".", ""}:
                af_vals = [_safe_float_token(x) for x in fmt_dict["AF"].split(",")]
            elif "VAF" in fmt_dict and fmt_dict["VAF"] not in {".", ""}:
                af_vals = [_safe_float_token(x) for x in fmt_dict["VAF"].split(",")]
            elif "AF" in info_dict and info_dict["AF"] not in {".", ""}:
                af_vals = [_safe_float_token(x) for x in info_dict["AF"].split(",")]

            dp_val = _safe_int_token(fmt_dict.get("DP")) or _safe_int_token(info_dict.get("DP"))

            info_somatic: Optional[bool] = None
            if "SOMATIC" in info_dict:
                info_somatic = True
            elif "GERMLINE" in info_dict:
                info_somatic = False

            for alt_idx, alt in enumerate(alts):
                # If GT explicitly calls only specific alleles (e.g. 0/1 or 0/2), skip uncalled alt alleles
                if gt is not None and ("/" in gt or "|" in gt):
                    gt_tokens = re.split(r"[/|]", gt)
                    called_alleles = {t for t in gt_tokens if t.isdigit()}
                    if called_alleles and str(alt_idx + 1) not in called_alleles:
                        continue

                ref_cnt: Optional[int] = None
                alt_cnt: Optional[int] = None
                if ad_vals and len(ad_vals) > alt_idx + 1:
                    ref_cnt = ad_vals[0]
                    alt_cnt = ad_vals[alt_idx + 1]
                elif ao_vals and alt_idx < len(ao_vals):
                    alt_cnt = ao_vals[alt_idx]
                    ref_cnt = ro_val

                vaf_val = af_vals[alt_idx] if af_vals and alt_idx < len(af_vals) else None
                gene, consequence, origin = _extract_csq_metadata(info_dict, alt)

                mut_status: Optional[str] = None
                if origin:
                    mut_status = origin
                elif info_somatic is True:
                    mut_status = "Somatic"
                elif info_somatic is False:
                    mut_status = "Germline"

                orig_id = (
                    var_id
                    if var_id and var_id != "."
                    else f"{effective_sample_id}:{chrom}:{pos}:{ref}>{alt}"
                )
                if is_multiallelic and var_id and var_id != ".":
                    orig_id = f"{var_id}_{alt_idx + 1}"

                records.append(
                    RawVariantRecord(
                        sample_id=effective_sample_id,
                        chromosome=chrom,
                        start_position=pos,
                        end_position=pos + len(ref) - 1,
                        reference_allele=ref,
                        alternate_allele=alt,
                        original_variant_id=orig_id,
                        source_format="VCF",
                        is_maf=False,
                        gene_symbol=gene,
                        variant_classification=consequence,
                        ref_read_count=ref_cnt,
                        alt_read_count=alt_cnt,
                        total_depth=dp_val,
                        vaf=vaf_val,
                        mutation_status=mut_status,
                        filter_status=filt if filt != "." else "PASS",
                        declared_build=detected_build,
                        info_somatic_flag=info_somatic,
                        info_origin=origin,
                        multiallelic_split=is_multiallelic,
                        genotype=gt,
                    )
                )

    return records, detected_build, sample_names, warnings
