"""Variant coordinate, allele, chromosome, and reference normalization."""

from __future__ import annotations

import gzip
import pathlib
from typing import Dict, Optional, Tuple

# Binary encoding used by SigProfilerMatrixGenerator tsb/<genome>/<chrom>.txt files:
# lower 2 bits encode nucleotide (0=A, 1=C, 2=G, 3=T); values >= 16 encode N.
_TSB_BYTE_TO_BASE = {
    0: "A",
    1: "C",
    2: "G",
    3: "T",
    4: "A",
    5: "C",
    6: "G",
    7: "T",
    8: "A",
    9: "C",
    10: "G",
    11: "T",
    12: "A",
    13: "C",
    14: "G",
    15: "T",
    16: "N",
    17: "N",
    18: "N",
    19: "N",
}
_TSB_TRANS = bytes.maketrans(
    bytes(range(256)),
    bytes(ord(_TSB_BYTE_TO_BASE.get(b, "N")) for b in range(256)),
)

_CANONICAL_CHROMS = {str(i) for i in range(1, 23)} | {"X", "Y", "MT"}

_NCBI_TO_CHROM: Dict[str, str] = {
    # GRCh37 RefSeq accessions
    "NC_000001.10": "1",
    "NC_000002.11": "2",
    "NC_000003.11": "3",
    "NC_000004.11": "4",
    "NC_000005.9": "5",
    "NC_000006.11": "6",
    "NC_000007.13": "7",
    "NC_000008.10": "8",
    "NC_000009.11": "9",
    "NC_000010.10": "10",
    "NC_000011.9": "11",
    "NC_000012.11": "12",
    "NC_000013.10": "13",
    "NC_000014.8": "14",
    "NC_000015.9": "15",
    "NC_000016.9": "16",
    "NC_000017.10": "17",
    "NC_000018.9": "18",
    "NC_000019.9": "19",
    "NC_000020.10": "20",
    "NC_000021.8": "21",
    "NC_000022.10": "22",
    "NC_000023.10": "X",
    "NC_000024.9": "Y",
    "NC_012920.1": "MT",
    # GRCh38 RefSeq accessions
    "NC_000001.11": "1",
    "NC_000002.12": "2",
    "NC_000003.12": "3",
    "NC_000004.12": "4",
    "NC_000005.10": "5",
    "NC_000006.12": "6",
    "NC_000007.14": "7",
    "NC_000008.11": "8",
    "NC_000009.12": "9",
    "NC_000010.11": "10",
    "NC_000011.10": "11",
    "NC_000012.12": "12",
    "NC_000013.11": "13",
    "NC_000014.9": "14",
    "NC_000015.10": "15",
    "NC_000016.10": "16",
    "NC_000017.11": "17",
    "NC_000018.10": "18",
    "NC_000019.10": "19",
    "NC_000020.11": "20",
    "NC_000021.9": "21",
    "NC_000022.11": "22",
    "NC_000023.11": "X",
    "NC_000024.10": "Y",
}

_BUILD_ALIASES: Dict[str, str] = {
    "grch37": "GRCh37",
    "hg19": "GRCh37",
    "37": "GRCh37",
    "b37": "GRCh37",
    "ncbi37": "GRCh37",
    "grch37-lite": "GRCh37",
    "grch38": "GRCh38",
    "hg38": "GRCh38",
    "38": "GRCh38",
    "b38": "GRCh38",
    "ncbi38": "GRCh38",
}

_VALID_DNA = set("ACGTN")


def normalize_genome_build(raw_build: Optional[str]) -> Optional[str]:
    """Normalize genome build strings to ``GRCh37`` or ``GRCh38``.

    Returns ``None`` if input is empty or unrecognized.
    """
    if raw_build is None:
        return None
    cleaned = str(raw_build).strip().lower()
    if not cleaned or cleaned in {".", "na", "none", "unknown"}:
        return None
    if cleaned in _BUILD_ALIASES:
        return _BUILD_ALIASES[cleaned]
    for alias, canonical in _BUILD_ALIASES.items():
        if alias in cleaned:
            return canonical
    return None


def normalize_chromosome(raw_chrom: Optional[str]) -> Optional[str]:
    """Normalize chromosome names to canonical Ensembl-style labels (1-22, X, Y, MT).

    Returns ``None`` for unrecognized, decoy, or unplaced contigs.
    """
    if raw_chrom is None:
        return None
    chrom = str(raw_chrom).strip()
    if not chrom:
        return None
    if chrom in _NCBI_TO_CHROM:
        return _NCBI_TO_CHROM[chrom]
    if chrom.lower().startswith("chr"):
        chrom = chrom[3:]
    chrom_upper = chrom.upper()
    if chrom_upper in {"M", "MT"}:
        return "MT"
    if chrom_upper in _CANONICAL_CHROMS:
        return chrom_upper
    return None


class GenomeReferenceReader:
    """Fast 1-based reference sequence reader backed by SigProfiler tsb or FASTA."""

    def __init__(
        self,
        genome_build: str,
        sigprofiler_volume: Optional[str | pathlib.Path] = None,
        fasta_path: Optional[str | pathlib.Path] = None,
    ) -> None:
        self.genome_build = genome_build
        self._tsb_dir: Optional[pathlib.Path] = None
        self._fasta_seqs: Optional[Dict[str, str]] = None
        self._available = False

        if fasta_path is not None and pathlib.Path(fasta_path).exists():
            self._fasta_seqs = self._load_fasta(pathlib.Path(fasta_path))
            self._available = bool(self._fasta_seqs)
            return

        candidate_dirs = []
        if sigprofiler_volume is not None:
            candidate_dirs.append(pathlib.Path(sigprofiler_volume) / "tsb" / genome_build)
            candidate_dirs.append(
                pathlib.Path(sigprofiler_volume)
                / "references"
                / "chromosomes"
                / "tsb"
                / genome_build
            )
        try:
            from SigProfilerMatrixGenerator.scripts import ref_install

            ref_dir = ref_install.reference_dir(
                secondary_chromosome_install_dir=sigprofiler_volume
            )
            candidate_dirs.append(ref_dir.get_tsb_dir() / genome_build)
        except Exception:
            pass

        for cdir in candidate_dirs:
            if cdir.is_dir() and (cdir / "1.txt").exists():
                self._tsb_dir = cdir
                self._available = True
                break

    @property
    def is_available(self) -> bool:
        """Whether local reference sequence assets are available for validation."""
        return self._available

    @staticmethod
    def _load_fasta(path: pathlib.Path) -> Dict[str, str]:
        seqs: Dict[str, list[str]] = {}
        current_chrom: Optional[str] = None
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    raw_name = line[1:].split()[0]
                    current_chrom = normalize_chromosome(raw_name)
                    if current_chrom is not None:
                        seqs.setdefault(current_chrom, [])
                elif current_chrom is not None:
                    seqs[current_chrom].append(line.upper())
        return {k: "".join(v) for k, v in seqs.items()}

    def get_sequence(self, chrom: str, start_1based: int, length: int) -> Optional[str]:
        """Fetch a 1-based reference sequence slice of length ``length``."""
        if not self._available or start_1based < 1 or length < 1:
            return None
        norm_chrom = normalize_chromosome(chrom)
        if norm_chrom is None:
            return None

        if self._fasta_seqs is not None:
            seq = self._fasta_seqs.get(norm_chrom)
            if seq is None or start_1based - 1 + length > len(seq):
                return None
            return seq[start_1based - 1 : start_1based - 1 + length]

        assert self._tsb_dir is not None
        chrom_file = self._tsb_dir / f"{norm_chrom}.txt"
        if not chrom_file.exists():
            return None
        file_size = chrom_file.stat().st_size
        offset = start_1based - 1
        if offset + length > file_size:
            return None
        with open(chrom_file, "rb") as fh:
            fh.seek(offset)
            raw_bytes = fh.read(length)
        if len(raw_bytes) != length:
            return None
        return raw_bytes.translate(_TSB_TRANS).decode("ascii")


def classify_variant_type(ref: str, alt: str) -> str:
    """Classify a normalized variant into SNP, INS, DEL, DNP, TNP, ONP, or COMPLEX."""
    if ref == "-" or (len(ref) == 1 and len(alt) > 1 and alt.startswith(ref)):
        return "INS"
    if alt == "-" or (len(alt) == 1 and len(ref) > 1 and ref.startswith(alt)):
        return "DEL"
    if len(ref) == 1 and len(alt) == 1:
        return "SNP"
    if len(ref) == len(alt):
        if len(ref) == 2:
            return "DNP"
        if len(ref) == 3:
            return "TNP"
        return "ONP"
    if len(ref) < len(alt):
        return "INS" if ref[0] == alt[0] and len(ref) == 1 else "COMPLEX"
    return "DEL" if ref[0] == alt[0] and len(alt) == 1 else "COMPLEX"


def normalize_variant_alleles(
    chrom: str,
    start: int,
    end: int,
    ref: str,
    alt: str,
    is_maf: bool = False,
    ref_reader: Optional[GenomeReferenceReader] = None,
) -> Tuple[int, int, str, str, str]:
    """Normalize alleles and coordinates using Tan et al. (2015) parsimony & left-alignment.

    Returns ``(norm_start, norm_end, norm_ref, norm_alt, variant_type)``.
    """
    ref_u = ref.strip().upper()
    alt_u = alt.strip().upper()

    if not ref_u or not alt_u:
        raise ValueError("Empty reference or alternate allele.")

    # Convert MAF dash-encoded indels to VCF anchor representation when possible
    if is_maf:
        if ref_u == "-" and alt_u != "-":
            # MAF insertion: Start_Position is the base immediately preceding insertion
            if ref_reader is not None and ref_reader.is_available and start >= 1:
                anchor = ref_reader.get_sequence(chrom, start, 1)
                if anchor and anchor in "ACGT":
                    ref_u = anchor
                    alt_u = anchor + alt_u
                    end = start
            vtype = "INS"
            if ref_u == "-":
                return start, max(start, end), ref_u, alt_u, vtype
        elif alt_u == "-" and ref_u != "-":
            # MAF deletion: Start_Position is the first deleted base
            if ref_reader is not None and ref_reader.is_available and start > 1:
                anchor = ref_reader.get_sequence(chrom, start - 1, 1)
                if anchor and anchor in "ACGT":
                    start = start - 1
                    ref_u = anchor + ref_u
                    alt_u = anchor
                    end = start + len(ref_u) - 1
            vtype = "DEL"
            if alt_u == "-":
                return start, max(start, end), ref_u, alt_u, vtype

    # Validate nucleotides
    if any(ch not in _VALID_DNA for ch in ref_u) or any(ch not in _VALID_DNA for ch in alt_u):
        raise ValueError(f"Unsupported allele characters: REF={ref_u}, ALT={alt_u}")

    # Parsimonious trimming (Tan et al. 2015)
    pos = start
    r = ref_u
    a = alt_u

    # Left-align & right-trim indels when reference sequence is available
    changed = True
    while changed:
        changed = False
        if len(r) > 0 and len(a) > 0 and r[-1] == a[-1]:
            if len(r) > 1 and len(a) > 1:
                r = r[:-1]
                a = a[:-1]
                changed = True
            elif (
                ref_reader is not None
                and ref_reader.is_available
                and pos > 1
                and len(r) != len(a)
            ):
                prev_base = ref_reader.get_sequence(chrom, pos - 1, 1)
                if prev_base and prev_base in "ACGT":
                    r = prev_base + r[:-1]
                    a = prev_base + a[:-1]
                    pos -= 1
                    changed = True

    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        pos += 1

    vtype = classify_variant_type(r, a)
    norm_end = pos + len(r) - 1
    return pos, norm_end, r, a, vtype


def validate_reference_allele(
    chrom: str,
    start: int,
    ref: str,
    ref_reader: Optional[GenomeReferenceReader],
) -> Optional[bool]:
    """Check whether ``ref`` matches the declared reference genome at ``(chrom, start)``.

    Returns:
        ``True`` if verified match, ``False`` if mismatch, ``None`` if reference unavailable
        or ``ref == '-'``.
    """
    if ref == "-" or ref_reader is None or not ref_reader.is_available:
        return None
    expected = ref_reader.get_sequence(chrom, start, len(ref))
    if expected is None:
        return None
    if "N" in expected and "N" not in ref.upper():
        return False
    return expected.upper() == ref.upper()
