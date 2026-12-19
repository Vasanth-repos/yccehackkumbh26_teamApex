"""Purity, ploidy, WGD, and allele-specific local copy-number lookup for Module 3."""

from __future__ import annotations

import csv
import gzip
import math
import pathlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.pathways.string_loader import is_git_lfs_pointer
from src.preprocessing.normalization import normalize_chromosome
from src.schemas.variants import NormalizedVariant


@dataclass(frozen=True)
class SamplePurityPloidy:
    """Resolved sample-level purity, ploidy, and genome-doubling metadata."""

    purity: Optional[float]
    purity_source: str
    ploidy: Optional[float]
    genome_doublings: Optional[int]
    wgd_detected: Optional[bool]


@dataclass(frozen=True)
class CopyNumberSegment:
    """1-based closed genomic interval with allele-specific copy numbers."""

    chrom: str
    start: int
    end: int
    major_cn: float
    minor_cn: float
    source: str


def _parse_opt_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s in {".", "NA", "na", "nan", "NaN", "None"}:
        return None
    try:
        v = float(s)
        return v if v == v else None
    except ValueError:
        return None


def _parse_opt_int(val: Any) -> Optional[int]:
    f = _parse_opt_float(val)
    return int(round(f)) if f is not None else None


def lookup_tcga_absolute_sample(
    sample_id: str,
    table_path: pathlib.Path,
) -> Optional[SamplePurityPloidy]:
    """Look up verified TCGA sample purity/ploidy/WGD without reading unpulled LFS pointers."""
    if not sample_id or not table_path.exists() or is_git_lfs_pointer(table_path):
        return None

    sid_u = sample_id.strip().upper()
    prefix15 = sid_u[:15]
    prefix12 = sid_u[:12]
    exact_match: Optional[Dict[str, str]] = None
    prefix15_match: Optional[Dict[str, str]] = None
    prefix12_match: Optional[Dict[str, str]] = None

    with open(table_path, "rt", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            row_sample = (row.get("sample") or "").strip().upper()
            row_arr = (row.get("array") or "").strip().upper()
            if row_sample == sid_u or row_arr == sid_u:
                exact_match = row
                break
            if not prefix15_match and (row_arr == prefix15 or row_sample.startswith(prefix15)):
                prefix15_match = row
            elif not prefix12_match and row_sample.startswith(prefix12):
                prefix12_match = row

    chosen = exact_match or prefix15_match or prefix12_match
    if not chosen:
        return None
    status = (chosen.get("call status") or "").strip().lower()
    if status and status not in {"called", "ok", "pass"}:
        return None

    pur = _parse_opt_float(chosen.get("purity"))
    pld = _parse_opt_float(chosen.get("ploidy"))
    gd = _parse_opt_int(chosen.get("Genome doublings"))
    if pur is not None and not (0.0 < pur <= 1.0):
        pur = None
    return SamplePurityPloidy(
        purity=pur,
        purity_source="tcga_absolute_table" if pur is not None else "missing",
        ploidy=pld,
        genome_doublings=gd,
        wgd_detected=(gd >= 1) if gd is not None else (pld >= 2.9 if pld is not None else None),
    )


def _normalize_seg_chrom(raw_chrom: str) -> Optional[str]:
    s = raw_chrom.strip()
    if s.endswith(".0"):
        s = s[:-2]
    if s == "23":
        return "X"
    if s == "24":
        return "Y"
    return normalize_chromosome(s)


def load_segments_for_sample(
    seg_path: pathlib.Path,
    sample_id: Optional[str] = None,
) -> Dict[str, List[CopyNumberSegment]]:
    """Load allele-specific segments from custom `.seg` or TCGA ABSOLUTE `abs_segtabs`.

    Never silently crashes on missing files or Git LFS pointer stubs.
    """
    if not seg_path.exists() or is_git_lfs_pointer(seg_path):
        return {}

    opener = gzip.open if seg_path.name.lower().endswith(".gz") else open
    segments: Dict[str, List[CopyNumberSegment]] = {}
    sid_u = sample_id.strip().upper() if sample_id else None
    prefix15 = sid_u[:15] if sid_u else None
    seg_src = "tcga_abs_segtabs" if "abs_segtabs" in seg_path.name.lower() else "seg_file"

    with opener(seg_path, "rt", encoding="utf-8", errors="replace") as fh:
        header_line = fh.readline().rstrip("\r\n")
        if not header_line:
            return {}
        cols = [c.strip() for c in header_line.split("\t")]
        col_l = {c.lower(): i for i, c in enumerate(cols)}

        idx_sample = next((col_l[k] for k in ("sample", "sample_id", "array") if k in col_l), None)
        idx_chr = next((col_l[k] for k in ("chromosome", "chrom", "chr") if k in col_l), None)
        idx_start = next((col_l[k] for k in ("start", "start.bp", "start_position", "loc.start") if k in col_l), None)
        idx_end = next((col_l[k] for k in ("end", "end.bp", "end_position", "loc.end") if k in col_l), None)
        idx_maj = next(
            (col_l[k] for k in ("major_copy_number", "major_cn", "modal_hscn_2", "modal_h2", "h2", "cna_maj") if k in col_l),
            None,
        )
        idx_min = next(
            (col_l[k] for k in ("minor_copy_number", "minor_cn", "modal_hscn_1", "modal_h1", "h1", "cna_min") if k in col_l),
            None,
        )
        idx_tot = next((col_l[k] for k in ("modal_total_cn", "total_cn", "tcn") if k in col_l), None)

        if idx_chr is None or idx_start is None or idx_end is None:
            return {}

        for line in fh:
            if sid_u and idx_sample == 0 and prefix15:
                # Fast prefilter avoids splitting ~2M unrelated TCGA rows
                if prefix15 not in line[:48].upper():
                    continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) <= max(idx_chr, idx_start, idx_end):
                continue
            if sid_u and idx_sample is not None:
                row_s = parts[idx_sample].strip().upper()
                if (
                    row_s != sid_u
                    and not (prefix15 and row_s.startswith(prefix15))
                    and not (row_s and sid_u.startswith(row_s))
                ):
                    continue
            chrom = _normalize_seg_chrom(parts[idx_chr])
            if not chrom:
                continue
            st = _parse_opt_int(parts[idx_start])
            en = _parse_opt_int(parts[idx_end])
            if st is None or en is None or en < st:
                continue

            v1 = _parse_opt_float(parts[idx_maj]) if idx_maj is not None and idx_maj < len(parts) else None
            v2 = _parse_opt_float(parts[idx_min]) if idx_min is not None and idx_min < len(parts) else None
            vtot = _parse_opt_float(parts[idx_tot]) if idx_tot is not None and idx_tot < len(parts) else None

            if v1 is not None and v2 is not None:
                maj = max(v1, v2)
                min_c = min(v1, v2)
            elif vtot is not None and vtot >= 0.0:
                maj = max(1.0, round(vtot / 2.0 + 0.001, 2))
                min_c = max(0.0, vtot - maj)
            else:
                continue

            segments.setdefault(chrom, []).append(
                CopyNumberSegment(
                    chrom=chrom,
                    start=st,
                    end=en,
                    major_cn=max(0.0, maj),
                    minor_cn=max(0.0, min_c),
                    source=seg_src,
                )
            )

    for chrom in segments:
        segments[chrom].sort(key=lambda s: (s.start, s.end))
    return segments


def _lookup_segment_cn(
    chrom: str,
    pos: int,
    segments: Dict[str, List[CopyNumberSegment]],
) -> Optional[CopyNumberSegment]:
    segs = segments.get(normalize_chromosome(chrom) or chrom)
    if not segs:
        return None
    lo, hi = 0, len(segs) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s = segs[mid]
        if pos < s.start:
            hi = mid - 1
        elif pos > s.end:
            lo = mid + 1
        else:
            return s
    return None


def resolve_sample_purity_ploidy(
    sample_id: str,
    variants: List[NormalizedVariant],
    metadata: Dict[str, Any],
    repo_root: pathlib.Path,
    ref_cfg: Dict[str, Any],
) -> SamplePurityPloidy:
    """Resolve sample purity, ploidy, and WGD strictly from observed sources (never guesses)."""
    meta_pur = _parse_opt_float(metadata.get("tumor_purity"))
    meta_pld = _parse_opt_float(metadata.get("ploidy"))
    meta_gd = _parse_opt_int(metadata.get("genome_doublings"))

    if meta_pur is not None and 0.0 < meta_pur <= 1.0:
        wgd = (meta_gd >= 1) if meta_gd is not None else (meta_pld >= 2.9 if meta_pld is not None else None)
        return SamplePurityPloidy(
            purity=meta_pur,
            purity_source="input_metadata",
            ploidy=meta_pld,
            genome_doublings=meta_gd,
            wgd_detected=wgd,
        )

    var_purs = [v.tumor_purity for v in variants if v.tumor_purity is not None and 0.0 < v.tumor_purity <= 1.0]
    if var_purs:
        avg_pur = float(sum(var_purs) / len(var_purs))
        wgd = (meta_gd >= 1) if meta_gd is not None else (meta_pld >= 2.9 if meta_pld is not None else None)
        return SamplePurityPloidy(
            purity=round(avg_pur, 6),
            purity_source="variant_table",
            ploidy=meta_pld,
            genome_doublings=meta_gd,
            wgd_detected=wgd,
        )

    abs_table = repo_root / str(ref_cfg.get("tcga_absolute_table", "TCGA_mastercalls.abs_tables_JSedit.fixed.txt"))
    tcga_info = lookup_tcga_absolute_sample(sample_id, abs_table)
    if tcga_info is not None:
        return tcga_info

    return SamplePurityPloidy(
        purity=None,
        purity_source="missing",
        ploidy=meta_pld,
        genome_doublings=meta_gd,
        wgd_detected=(meta_gd >= 1) if meta_gd is not None else (meta_pld >= 2.9 if meta_pld is not None else None),
    )


def resolve_variant_copy_number(
    variant: NormalizedVariant,
    segments: Dict[str, List[CopyNumberSegment]],
    sample_ploidy: Optional[float],
    wgd_detected: Optional[bool],
) -> Tuple[float, float, str]:
    """Return ``(major_cn, minor_cn, cn_source)`` with explicit uncertainty if missing."""
    if variant.major_copy_number is not None and variant.minor_copy_number is not None:
        maj = max(float(variant.major_copy_number), float(variant.minor_copy_number))
        min_c = min(float(variant.major_copy_number), float(variant.minor_copy_number))
        return max(0.0, maj), max(0.0, min_c), "input_variant"

    if variant.major_copy_number is not None and variant.minor_copy_number is None:
        return max(1.0, float(variant.major_copy_number)), 1.0, "input_variant_partial"

    if variant.total_copy_number is not None and variant.total_copy_number >= 0.0:
        tcn = float(variant.total_copy_number)
        if tcn < 0.5:
            return 0.0, 0.0, "input_variant_total_cn"
        maj = float(math.ceil(tcn / 2.0)) if tcn >= 1.0 else max(0.0, tcn)
        min_c = max(0.0, tcn - maj)
        return max(0.0, maj), max(0.0, min_c), "input_variant_total_cn"

    seg = _lookup_segment_cn(variant.chromosome, variant.start_position, segments)
    if seg is not None:
        return seg.major_cn, seg.minor_cn, seg.source

    if wgd_detected or (sample_ploidy is not None and sample_ploidy >= 2.9):
        return 2.0, 2.0, "assumed_wgd_tetraploid_cn4"

    return 1.0, 1.0, "assumed_diploid_cn2"
