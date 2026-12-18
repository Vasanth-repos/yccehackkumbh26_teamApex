"""Cancer Hotspots lookup across SNV-hotspots v2, Per-Allele, and Hotspot Residues."""

from __future__ import annotations

import csv
import pathlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.preprocessing.normalization import normalize_chromosome

_POS_TOKEN_RE = re.compile(r"^([^:]+):(\d+)(?:_\d+)?$")
_PROT_POS_RE = re.compile(r"^p\.[A-Za-z*]+(\d+)([A-Za-z*=]+)?")


@dataclass(frozen=True)
class HotspotMatch:
    """Matched Cancer Hotspots evidence for a somatic variant."""

    level: str  # exact_locus | residue
    hugo_symbol: str
    amino_acid_position: Optional[int]
    samples_count: int
    qvalue: Optional[float]
    tumor_types: List[str] = field(default_factory=list)


class HotspotCatalogue:
    """In-memory index over materialized Cancer Hotspots CSV catalogues."""

    def __init__(self) -> None:
        self.by_locus: Dict[Tuple[str, int], List[HotspotMatch]] = {}
        self.by_residue: Dict[Tuple[str, int], HotspotMatch] = {}
        self.by_allele: Dict[Tuple[str, int, str], HotspotMatch] = {}
        self.available: bool = False
        self.sources: List[str] = []

    def match(
        self,
        chromosome: str,
        start_position: int,
        gene_symbol: Optional[str] = None,
        hgvsp_short: Optional[str] = None,
    ) -> Optional[HotspotMatch]:
        """Match a variant by exact GRCh37 locus first, then by gene + protein residue."""
        norm_c = normalize_chromosome(chromosome)
        if norm_c is not None:
            locus_hits = self.by_locus.get((norm_c, int(start_position)))
            if locus_hits:
                if gene_symbol:
                    g_u = gene_symbol.strip().upper()
                    for h in locus_hits:
                        if h.hugo_symbol.upper() == g_u:
                            return h
                return max(locus_hits, key=lambda h: h.samples_count)

        if gene_symbol and hgvsp_short:
            m = _PROT_POS_RE.match(hgvsp_short.strip())
            if m:
                pos_aa = int(m.group(1))
                alt_aa = (m.group(2) or "").strip()
                g_u = gene_symbol.strip().upper()
                if alt_aa and (g_u, pos_aa, alt_aa) in self.by_allele:
                    return self.by_allele[(g_u, pos_aa, alt_aa)]
                if (g_u, pos_aa) in self.by_residue:
                    return self.by_residue[(g_u, pos_aa)]
        return None


def _parse_tumor_types(raw: str) -> List[str]:
    types: List[str] = []
    for part in (raw or "").split("|"):
        token = part.split(":")[0].strip()
        if token and token not in types:
            types.append(token)
    return types[:8]


def load_hotspot_catalogue(
    repo_root: pathlib.Path,
    hotspots_v2_path: Optional[str | pathlib.Path] = None,
    per_allele_path: Optional[str | pathlib.Path] = None,
    residues_path: Optional[str | pathlib.Path] = None,
) -> HotspotCatalogue:
    """Load Cancer Hotspots CSV catalogues from repository root."""
    cat = HotspotCatalogue()

    v2_file = pathlib.Path(hotspots_v2_path) if hotspots_v2_path else repo_root / "hotspots_v2(SNV-hotspots).csv"
    if not v2_file.is_absolute():
        v2_file = repo_root / v2_file
    if v2_file.exists() and v2_file.stat().st_size > 200:
        cat.sources.append(v2_file.name)
        seen_v2: set[Tuple[str, int]] = set()
        with open(v2_file, "rt", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                gene = (row.get("Hugo_Symbol") or "").strip().upper()
                if not gene:
                    continue
                aa_raw = (row.get("Amino_Acid_Position") or "").strip()
                try:
                    aa_pos = int(float(aa_raw)) if aa_raw else None
                except ValueError:
                    aa_pos = None
                try:
                    mut_cnt = int(float(row.get("Mutation_Count") or 0))
                except ValueError:
                    mut_cnt = 0
                try:
                    qval = float(row.get("qvalue")) if row.get("qvalue") not in (None, "", "NA") else None
                except ValueError:
                    qval = None
                ttypes = _parse_tumor_types(row.get("Detailed_Cancer_Types") or row.get("Organ_Types") or "")

                match_obj = HotspotMatch(
                    level="exact_locus",
                    hugo_symbol=gene,
                    amino_acid_position=aa_pos,
                    samples_count=mut_cnt,
                    qvalue=qval,
                    tumor_types=ttypes,
                )
                for tok in (row.get("Genomic_Position") or "").split("|"):
                    m = _POS_TOKEN_RE.match(tok.strip())
                    if not m:
                        continue
                    chrom = normalize_chromosome(m.group(1))
                    pos = int(m.group(2))
                    if chrom is None:
                        continue
                    cat.by_locus.setdefault((chrom, pos), []).append(match_obj)

                if aa_pos is not None and (gene, aa_pos) not in seen_v2:
                    seen_v2.add((gene, aa_pos))
                    cat.by_residue[(gene, aa_pos)] = HotspotMatch(
                        level="residue",
                        hugo_symbol=gene,
                        amino_acid_position=aa_pos,
                        samples_count=mut_cnt,
                        qvalue=qval,
                        tumor_types=ttypes,
                    )

    res_file = pathlib.Path(residues_path) if residues_path else repo_root / "hotspots_v3(Hotspot_Residues).csv"
    if not res_file.is_absolute():
        res_file = repo_root / res_file
    if res_file.exists() and res_file.stat().st_size > 200:
        cat.sources.append(res_file.name)
        with open(res_file, "rt", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                gene = (row.get("Hugo_Symbol") or "").strip().upper()
                pos_raw = (row.get("Codon_Position") or "").strip()
                if not gene or not pos_raw:
                    continue
                try:
                    aa_pos = int(float(pos_raw))
                except ValueError:
                    continue
                try:
                    msk_cnt = int(float(row.get("# mut in MSK") or 0))
                    tcga_cnt = int(float(row.get("# mut in TCGA") or 0))
                    cnt = max(msk_cnt, tcga_cnt)
                except ValueError:
                    cnt = 0
                try:
                    qval = float(row.get("Q value")) if row.get("Q value") not in (None, "", "NA") else None
                except ValueError:
                    qval = None
                ttypes = _parse_tumor_types(row.get("Samples") or "")
                cat.by_residue.setdefault(
                    (gene, aa_pos),
                    HotspotMatch(
                        level="residue",
                        hugo_symbol=gene,
                        amino_acid_position=aa_pos,
                        samples_count=cnt,
                        qvalue=qval,
                        tumor_types=ttypes,
                    ),
                )

    allele_file = pathlib.Path(per_allele_path) if per_allele_path else repo_root / "hotspots(Per Allele).csv"
    if not allele_file.is_absolute():
        allele_file = repo_root / allele_file
    if allele_file.exists() and allele_file.stat().st_size > 200:
        cat.sources.append(allele_file.name)
        with open(allele_file, "rt", encoding="utf-8", errors="replace", newline="") as fh:
            lines = fh.readlines()
        start_idx = 0
        for idx, line in enumerate(lines[:5]):
            if line.startswith("Hugo_Symbol,"):
                start_idx = idx
                break
        reader = csv.DictReader(lines[start_idx:])
        for row in reader:
            gene = (row.get("Hugo_Symbol") or "").strip().upper()
            pos_raw = (row.get("Amino_Acid_Position") or "").strip()
            var_aa = (row.get("Variant_Amino_Acid") or "").strip()
            if not gene or not pos_raw or not var_aa:
                continue
            try:
                aa_pos = int(float(pos_raw))
            except ValueError:
                continue
            comp = row.get("Tumor_Type_Composition") or ""
            total_c = 0
            ttypes: List[str] = []
            for part in comp.split("|"):
                if ":" in part:
                    tname, tcnt = part.split(":", 1)
                    ttypes.append(tname.strip())
                    try:
                        total_c += int(float(tcnt))
                    except ValueError:
                        pass
            cat.by_allele[(gene, aa_pos, var_aa)] = HotspotMatch(
                level="residue",
                hugo_symbol=gene,
                amino_acid_position=aa_pos,
                samples_count=total_c,
                qvalue=None,
                tumor_types=ttypes[:8],
            )

    cat.available = bool(cat.by_locus or cat.by_residue or cat.by_allele)
    return cat
