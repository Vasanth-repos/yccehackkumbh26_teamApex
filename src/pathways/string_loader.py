"""STRING v12.5 (Homo sapiens, 9606) reference dataset validation and loaders."""

from __future__ import annotations

import gzip
import hashlib
import pathlib
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Set, Tuple


class StringDatasetError(RuntimeError):
    """Raised when required STRING v12.5 reference files are missing or malformed."""


@dataclass(frozen=True)
class StringProteinInfo:
    """Metadata record from ``9606.protein.info.v12.5.txt.gz``."""

    string_id: str
    preferred_name: str
    protein_size_aa: int
    annotation: str


def is_git_lfs_pointer(path: pathlib.Path) -> bool:
    """Return True if ``path`` appears to be an unpulled Git LFS pointer."""
    if not path.exists() or path.stat().st_size > 1024:
        return False
    try:
        head = path.read_bytes()[:128].decode("utf-8", errors="ignore")
    except OSError:
        return False
    return head.startswith("version https://git-lfs.github.com/spec/v1")


def compute_file_sha256(path: pathlib.Path) -> str:
    """Compute SHA-256 hex digest of a reference file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_string_files(string_dir: pathlib.Path, species_id: int = 9606, version: str = "12.5") -> Dict[str, Dict[str, object]]:
    """Verify presence, non-LFS-pointer status, size, and SHA-256 of STRING files."""
    if species_id != 9606:
        raise StringDatasetError(f"Only Homo sapiens (9606) is supported; got {species_id}.")
    expected = {
        "links": string_dir / f"9606.protein.links.v{version}.txt.gz",
        "physical_links": string_dir / f"9606.protein.physical.links.detailed.v{version}.txt.gz",
        "info": string_dir / f"9606.protein.info.v{version}.txt.gz",
        "aliases": string_dir / f"9606.protein.aliases.v{version}.txt.gz",
        "enrichment_terms": string_dir / f"9606.protein.enrichment.terms.v{version}.txt.gz",
    }
    manifest: Dict[str, Dict[str, object]] = {}
    for key, p in expected.items():
        if not p.exists():
            raise StringDatasetError(f"Missing STRING v{version} dataset file '{p}'.")
        if is_git_lfs_pointer(p):
            raise StringDatasetError(
                f"STRING file '{p}' is an unpulled Git LFS pointer ({p.stat().st_size} bytes). Run 'git lfs pull' first."
            )
        manifest[key] = {
            "path": str(p),
            "size_bytes": int(p.stat().st_size),
            "sha256": compute_file_sha256(p),
        }
    return manifest


def load_string_protein_info(info_path: pathlib.Path) -> Dict[str, StringProteinInfo]:
    """Load ``9606.protein.info.v12.5.txt.gz`` keyed by ``string_protein_id``."""
    if not info_path.exists() or is_git_lfs_pointer(info_path):
        raise StringDatasetError(f"Invalid STRING protein info file: '{info_path}'.")
    proteins: Dict[str, StringProteinInfo] = {}
    with gzip.open(info_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        if len(header) < 3 or "string_protein_id" not in header[0]:
            raise StringDatasetError(f"Unexpected header in '{info_path}': {header}")
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            sid = parts[0].strip()
            pname = parts[1].strip()
            if not sid.startswith("9606.") or not pname:
                continue
            try:
                psize = int(parts[2])
            except ValueError:
                psize = 0
            ann = parts[3].strip() if len(parts) > 3 else ""
            proteins[sid] = StringProteinInfo(
                string_id=sid,
                preferred_name=pname,
                protein_size_aa=psize,
                annotation=ann,
            )
    if not proteins:
        raise StringDatasetError(f"No Homo sapiens (9606) proteins loaded from '{info_path}'.")
    return proteins


def load_string_aliases(
    aliases_path: pathlib.Path,
    valid_string_ids: Optional[Set[str]] = None,
) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, Set[str]]]:
    """Parse ``9606.protein.aliases.v12.5.txt.gz`` into structured identifier lookup maps.

    Returns ``(hgnc_symbol_map, prev_or_alias_symbol_map, ensembl_gene_map, entrez_map)``
    where each key is uppercased and maps to the set of candidate STRING protein IDs.
    """
    if not aliases_path.exists() or is_git_lfs_pointer(aliases_path):
        raise StringDatasetError(f"Invalid STRING aliases file: '{aliases_path}'.")

    hgnc_symbol_map: Dict[str, Set[str]] = {}
    alias_symbol_map: Dict[str, Set[str]] = {}
    ensembl_gene_map: Dict[str, Set[str]] = {}
    entrez_map: Dict[str, Set[str]] = {}

    with gzip.open(aliases_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        if len(header) < 3 or "string_protein_id" not in header[0]:
            raise StringDatasetError(f"Unexpected header in '{aliases_path}': {header}")
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            sid = parts[0].strip()
            if not sid.startswith("9606."):
                continue
            if valid_string_ids is not None and sid not in valid_string_ids:
                continue
            alias = parts[1].strip()
            if not alias:
                continue
            sources = set(parts[2].split())
            alias_u = alias.upper()

            if "Ensembl_HGNC_symbol" in sources or "BioMart_HUGO" in sources:
                hgnc_symbol_map.setdefault(alias_u, set()).add(sid)
            if (
                "Ensembl_HGNC_prev_symbol" in sources
                or "Ensembl_HGNC_alias_symbol" in sources
                or "Ensembl_HGNC" in sources
            ):
                alias_symbol_map.setdefault(alias_u, set()).add(sid)
            if (
                "Ensembl_HGNC_ensembl_gene_id" in sources
                or "Ensembl_gene" in sources
                or alias_u.startswith("ENSG")
            ):
                clean_ensg = alias_u.split(".", 1)[0]
                ensembl_gene_map.setdefault(clean_ensg, set()).add(sid)
            if "Ensembl_HGNC_entrez_id" in sources or "Ensembl_EntrezGene" in sources:
                entrez_map.setdefault(alias_u, set()).add(sid)

    return hgnc_symbol_map, alias_symbol_map, ensembl_gene_map, entrez_map


def iter_string_links(
    links_path: pathlib.Path,
    combined_score_threshold: int = 700,
) -> Iterator[Tuple[str, str, int]]:
    """Stream validated ``(protein1, protein2, combined_score)`` records above threshold."""
    if not links_path.exists() or is_git_lfs_pointer(links_path):
        raise StringDatasetError(f"Invalid STRING links file: '{links_path}'.")
    with gzip.open(links_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip().split()
        if len(header) < 3 or header[0] != "protein1" or header[1] != "protein2":
            raise StringDatasetError(f"Unexpected header in '{links_path}': {header}")
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            p1, p2, s_raw = parts[0], parts[1], parts[2]
            if not (p1.startswith("9606.") and p2.startswith("9606.")):
                continue
            try:
                score = int(s_raw)
            except ValueError:
                continue
            if score >= combined_score_threshold:
                yield p1, p2, score


def load_physical_edge_pairs(
    physical_path: pathlib.Path,
    combined_score_threshold: int = 700,
) -> Set[Tuple[str, str]]:
    """Load undirected canonical pairs ``(min_id, max_id)`` supported by physical links."""
    if not physical_path.exists() or is_git_lfs_pointer(physical_path):
        raise StringDatasetError(f"Invalid STRING physical links file: '{physical_path}'.")
    pairs: Set[Tuple[str, str]] = set()
    with gzip.open(physical_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip().split()
        if "protein1" not in header or "combined_score" not in header:
            raise StringDatasetError(f"Unexpected header in '{physical_path}': {header}")
        score_idx = header.index("combined_score")
        for line in fh:
            parts = line.split()
            if len(parts) <= score_idx:
                continue
            p1, p2 = parts[0], parts[1]
            if p1 == p2 or not (p1.startswith("9606.") and p2.startswith("9606.")):
                continue
            try:
                score = int(parts[score_idx])
            except ValueError:
                continue
            if score >= combined_score_threshold:
                pairs.add((p1, p2) if p1 < p2 else (p2, p1))
    return pairs
