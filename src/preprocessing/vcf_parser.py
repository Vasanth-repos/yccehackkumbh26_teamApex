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


def _clean_token(val: Optional[str]) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in {".", "NA", "na", "nan", "NaN", "None", "null", "NULL"}:
        return None
    return s


def _safe_int_token(val: Optional[str]) -> Optional[int]:
    s = _clean_token(val)
    if s is None:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _safe_float_token(val: Optional[str]) -> Optional[float]:
    s = _clean_token(val)
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_annotation_format_fields(header_line: str) -> Optional[List[str]]:
    """Extract pipe-delimited field schema from ##INFO=<ID=CSQ|ANN,...Format: ...>."""
    m = re.search(r"Format:\s*['\"]?([^'\">]+)['\"]?", header_line, flags=re.IGNORECASE)
    if not m:
        return None
    fields = [tok.strip() for tok in m.group(1).split("|") if tok.strip()]
    return fields or None


def _extract_csq_metadata(
    info_dict: Dict[str, str],
    alt_allele: str,
    csq_fields: Optional[List[str]] = None,
    ann_fields: Optional[List[str]] = None,
) -> Dict[str, Optional[str]]:
    """Extract gene symbol, Ensembl ID, transcript, protein, HGVSp, consequence, origin from INFO/CSQ/ANN."""
    gene = _clean_token(info_dict.get("GN") or info_dict.get("GENE") or info_dict.get("Hugo_Symbol") or info_dict.get("SYMBOL"))
    if gene and gene.lower() in {"unknown", "intergenic", "none"}:
        gene = None
    consequence = _clean_token(info_dict.get("CONSEQUENCE") or info_dict.get("Consequence") or info_dict.get("Variant_Classification"))
    origin = _clean_token(info_dict.get("ORIGIN"))
    ensg = _clean_token(info_dict.get("ENSG") or info_dict.get("ENSEMBL") or info_dict.get("GENE_ID"))
    transcript = _clean_token(info_dict.get("TRANSCRIPT") or info_dict.get("TRANSCRIPT_ID"))
    protein = _clean_token(info_dict.get("PROTEIN") or info_dict.get("PROTEIN_ID") or info_dict.get("ENSP"))
    hgvsp = _clean_token(info_dict.get("HGVSP") or info_dict.get("HGVSp_Short"))

    def _parse_pipe_records(raw_val: Optional[str], field_names: Optional[List[str]], default_layout: str) -> None:
        nonlocal gene, consequence, origin, ensg, transcript, protein, hgvsp
        if not raw_val:
            return
        entries = raw_val.split(",")
        chosen_parts: Optional[List[str]] = None
        for entry in entries:
            parts = entry.split("|")
            if parts and parts[0] and alt_allele and parts[0].strip().upper() == alt_allele.strip().upper():
                chosen_parts = parts
                break
            if chosen_parts is None:
                chosen_parts = parts
        if not chosen_parts:
            return
        if field_names:
            mapped = {fn.lower(): _clean_token(chosen_parts[i]) for i, fn in enumerate(field_names) if i < len(chosen_parts)}
            consequence = consequence or mapped.get("consequence") or mapped.get("annotation")
            gene = gene or mapped.get("symbol") or mapped.get("gene_name") or mapped.get("hugo_symbol")
            g_id = mapped.get("gene") or mapped.get("gene_id")
            if not ensg and g_id and g_id.upper().startswith("ENSG"):
                ensg = g_id
            transcript = transcript or mapped.get("feature") or mapped.get("feature_id") or mapped.get("transcript_id")
            protein = protein or mapped.get("ensp") or mapped.get("protein_id")
            hgvsp = hgvsp or mapped.get("hgvsp") or mapped.get("hgvsp_short") or mapped.get("hgvs.p")
            origin = origin or mapped.get("origin")
        elif default_layout == "csq":
            if len(chosen_parts) >= 3:
                consequence = consequence or _clean_token(chosen_parts[1].split("&")[0])
                gene = gene or _clean_token(chosen_parts[2])
                if len(chosen_parts) >= 4 and not ensg:
                    cand = _clean_token(chosen_parts[3])
                    if cand and cand.upper().startswith("ENSG"):
                        ensg = cand
                if len(chosen_parts) >= 25 and not origin:
                    origin = _clean_token(chosen_parts[24])
        elif default_layout == "ann":
            # SnpEff standard: Allele|Annotation|Impact|Gene_Name|Gene_ID|Feature_Type|Feature_ID|...
            if len(chosen_parts) >= 4:
                consequence = consequence or _clean_token(chosen_parts[1].split("&")[0])
                gene = gene or _clean_token(chosen_parts[3])
            if len(chosen_parts) >= 5 and not ensg:
                cand = _clean_token(chosen_parts[4])
                if cand and cand.upper().startswith("ENSG"):
                    ensg = cand
            if len(chosen_parts) >= 7 and not transcript:
                transcript = _clean_token(chosen_parts[6])
            if len(chosen_parts) >= 11 and not hgvsp:
                hgvsp = _clean_token(chosen_parts[10])

    _parse_pipe_records(info_dict.get("CSQ"), csq_fields, "csq")
    _parse_pipe_records(info_dict.get("ANN"), ann_fields, "ann")
    if consequence and "&" in consequence:
        consequence = consequence.split("&")[0].strip()

    return {
        "gene": gene,
        "consequence": consequence,
        "origin": origin,
        "ensembl_gene_id": ensg,
        "transcript_id": transcript,
        "protein_id": protein,
        "hgvsp_short": hgvsp,
    }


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
    csq_fields: Optional[List[str]] = None
    ann_fields: Optional[List[str]] = None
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
                elif line.startswith("##INFO=<ID=CSQ"):
                    csq_fields = _parse_annotation_format_fields(line)
                elif line.startswith("##INFO=<ID=ANN"):
                    ann_fields = _parse_annotation_format_fields(line)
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

            info_status_raw = _clean_token(info_dict.get("STATUS") or info_dict.get("SOMATIC_STATUS") or info_dict.get("MUTATION_STATUS"))
            info_somatic: Optional[bool] = None
            if info_status_raw:
                st_l = info_status_raw.lower()
                if "germline" in st_l or st_l in {"normal", "wildtype", "inherited"}:
                    info_somatic = False
                elif "somatic" in st_l:
                    info_somatic = True
            if info_somatic is None:
                if "SOMATIC" in info_dict and str(info_dict["SOMATIC"]).upper() not in {"0", "FALSE"}:
                    info_somatic = True
                elif "GERMLINE" in info_dict and str(info_dict["GERMLINE"]).upper() not in {"0", "FALSE"}:
                    info_somatic = False

            purity_val = _safe_float_token(
                fmt_dict.get("PURITY") or fmt_dict.get("TUMOR_PURITY") or info_dict.get("PURITY") or info_dict.get("TUMOR_PURITY")
            )
            tot_cn_val = _safe_float_token(
                fmt_dict.get("CN") or fmt_dict.get("TCN") or info_dict.get("CN") or info_dict.get("TCN") or info_dict.get("TOTAL_CN")
            )
            maj_cn_val = _safe_float_token(fmt_dict.get("MAJOR_CN") or info_dict.get("MAJOR_CN"))
            min_cn_val = _safe_float_token(fmt_dict.get("MINOR_CN") or info_dict.get("MINOR_CN"))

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
                ann_meta = _extract_csq_metadata(info_dict, alt, csq_fields=csq_fields, ann_fields=ann_fields)
                gene = ann_meta["gene"]
                consequence = ann_meta["consequence"]
                origin = ann_meta["origin"]

                mut_status: Optional[str] = None
                if info_status_raw:
                    mut_status = info_status_raw
                elif origin:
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
                        tumor_purity=purity_val,
                        major_copy_number=maj_cn_val,
                        minor_copy_number=min_cn_val,
                        total_copy_number=tot_cn_val,
                        ensembl_gene_id=ann_meta["ensembl_gene_id"],
                        transcript_id=ann_meta["transcript_id"],
                        protein_id=ann_meta["protein_id"],
                        hgvsp_short=ann_meta["hgvsp_short"],
                        info_somatic_flag=info_somatic,
                        info_origin=origin,
                        multiallelic_split=is_multiallelic,
                        genotype=gt,
                    )
                )

    return records, detected_build, sample_names, warnings
