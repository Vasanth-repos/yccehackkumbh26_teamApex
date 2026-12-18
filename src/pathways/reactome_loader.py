"""Reactome human pathway membership, hierarchy, complex, and EWAS loaders."""

from __future__ import annotations

import pathlib
import zipfile
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.pathways.string_loader import compute_file_sha256, is_git_lfs_pointer


class ReactomeDatasetError(RuntimeError):
    """Raised when required Reactome files are missing or malformed."""


@dataclass
class ReactomePathwayInfo:
    """Validated Homo sapiens Reactome pathway definition and references."""

    pathway_id: str
    pathway_name: str
    genes: Set[str] = field(default_factory=set)
    parent_ids: List[str] = field(default_factory=list)
    child_ids: List[str] = field(default_factory=list)
    hierarchy_depth: int = 0
    top_level_pathway_ids: List[str] = field(default_factory=list)
    complex_count: int = 0
    ewas_count: int = 0


@dataclass
class ReactomeReference:
    """Complete parsed Homo sapiens Reactome knowledge base."""

    pathways: Dict[str, ReactomePathwayInfo]
    gene_to_pathways: Dict[str, Set[str]]
    all_reactome_genes: Set[str]
    roots: List[str]
    manifest: Dict[str, Dict[str, object]]


def verify_reactome_files(
    repo_root: pathlib.Path,
    gmt_zip: str = "ReactomePathways.gmt.zip",
    pathways_txt: str = "ReactomePathways.txt",
    relations_txt: str = "ReactomePathwaysRelation.txt",
    complex_txt: str = "Complex_2_Pathway_human.txt",
    ewas_txt: str = "Ewas2Pathway_human.txt",
) -> Dict[str, Dict[str, object]]:
    """Verify Reactome dataset files exist, are real files, and compute SHA-256."""
    files = {
        "gmt_zip": repo_root / gmt_zip,
        "pathways_txt": repo_root / pathways_txt,
        "relations_txt": repo_root / relations_txt,
        "complex_txt": repo_root / complex_txt,
        "ewas_txt": repo_root / ewas_txt,
    }
    manifest: Dict[str, Dict[str, object]] = {}
    for key, p in files.items():
        if not p.exists():
            raise ReactomeDatasetError(f"Missing Reactome dataset file '{p}'.")
        if is_git_lfs_pointer(p):
            raise ReactomeDatasetError(f"Reactome file '{p}' is an unpulled Git LFS pointer.")
        manifest[key] = {
            "path": str(p),
            "size_bytes": int(p.stat().st_size),
            "sha256": compute_file_sha256(p),
        }
    return manifest


def load_reactome_reference(
    repo_root: pathlib.Path,
    species: str = "Homo sapiens",
    id_prefix: str = "R-HSA-",
) -> ReactomeReference:
    """Load human Reactome pathways, hierarchy DAG, gene sets, complexes, and EWAS counts."""
    manifest = verify_reactome_files(repo_root)

    # 1. Pathway list & canonical names filtered to Homo sapiens
    pathway_names: Dict[str, str] = {}
    p_txt = pathlib.Path(str(manifest["pathways_txt"]["path"]))
    with open(p_txt, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            pid, pname, sp = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if sp == species and pid.startswith(id_prefix):
                pathway_names[pid] = pname

    # 2. Gene sets from ReactomePathways.gmt.zip
    pathways: Dict[str, ReactomePathwayInfo] = {}
    gmt_path = pathlib.Path(str(manifest["gmt_zip"]["path"]))
    with zipfile.ZipFile(gmt_path, "r") as zf:
        gmt_names = [n for n in zf.namelist() if n.endswith(".gmt")]
        if not gmt_names:
            raise ReactomeDatasetError(f"No .gmt entry inside '{gmt_path}'.")
        with zf.open(gmt_names[0], "r") as raw_f:
            for raw_line in raw_f:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                pname_gmt = parts[0].strip()
                pid = parts[1].strip()
                if not pid.startswith(id_prefix):
                    continue
                genes = {g.strip().upper() for g in parts[2:] if g.strip()}
                if not genes:
                    continue
                canonical_name = pathway_names.get(pid, pname_gmt)
                pathways[pid] = ReactomePathwayInfo(
                    pathway_id=pid,
                    pathway_name=canonical_name,
                    genes=genes,
                )

    if not pathways:
        raise ReactomeDatasetError(f"No {species} ({id_prefix}*) gene sets found in '{gmt_path}'.")

    # Also keep non-GMT parent nodes only when needed for hierarchy traversal
    all_parents: Dict[str, List[str]] = {}
    all_children: Dict[str, List[str]] = {}
    rel_path = pathlib.Path(str(manifest["relations_txt"]["path"]))
    with open(rel_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            parent, child = parts[0].strip(), parts[1].strip()
            if parent.startswith(id_prefix) and child.startswith(id_prefix):
                all_children.setdefault(parent, []).append(child)
                all_parents.setdefault(child, []).append(parent)

    # Identify Reactome root pathways and compute shortest hierarchy depth via BFS
    all_nodes = set(all_parents) | set(all_children) | set(pathways)
    roots = sorted(n for n in all_nodes if n not in all_parents)
    depths: Dict[str, int] = {}
    q: deque[str] = deque()
    for r in roots:
        depths[r] = 0
        q.append(r)
    while q:
        curr = q.popleft()
        d = depths[curr]
        for ch in all_children.get(curr, []):
            if ch not in depths:
                depths[ch] = d + 1
                q.append(ch)

    for pid, info in pathways.items():
        info.parent_ids = sorted(set(all_parents.get(pid, [])))
        info.child_ids = sorted(set(all_children.get(pid, [])))
        info.hierarchy_depth = depths.get(pid, 0)

    # 3. Supporting biological references: Complex_2_Pathway_human.txt & Ewas2Pathway_human.txt
    complex_counts: Dict[str, int] = {}
    top_levels: Dict[str, Set[str]] = {}
    c_path = pathlib.Path(str(manifest["complex_txt"]["path"]))
    with open(c_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        if len(header) >= 3 and "pathway" in header:
            pw_idx = header.index("pathway")
            top_idx = header.index("top_level_pathway") if "top_level_pathway" in header else None
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= pw_idx:
                    continue
                pid = parts[pw_idx].strip()
                if pid in pathways:
                    complex_counts[pid] = complex_counts.get(pid, 0) + 1
                    if top_idx is not None and len(parts) > top_idx and parts[top_idx].strip():
                        top_levels.setdefault(pid, set()).add(parts[top_idx].strip())

    ewas_counts: Dict[str, int] = {}
    e_path = pathlib.Path(str(manifest["ewas_txt"]["path"]))
    with open(e_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().rstrip("\r\n").split("\t")
        if len(header) >= 2 and "pathway" in header:
            pw_idx = header.index("pathway")
            top_idx = header.index("top_level_pathway") if "top_level_pathway" in header else None
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= pw_idx:
                    continue
                pid = parts[pw_idx].strip()
                if pid in pathways:
                    ewas_counts[pid] = ewas_counts.get(pid, 0) + 1
                    if top_idx is not None and len(parts) > top_idx and parts[top_idx].strip():
                        top_levels.setdefault(pid, set()).add(parts[top_idx].strip())

    gene_to_pathways: Dict[str, Set[str]] = {}
    all_genes: Set[str] = set()
    for pid, info in pathways.items():
        info.complex_count = complex_counts.get(pid, 0)
        info.ewas_count = ewas_counts.get(pid, 0)
        info.top_level_pathway_ids = sorted(top_levels.get(pid, set()))
        for g in info.genes:
            all_genes.add(g)
            gene_to_pathways.setdefault(g, set()).add(pid)

    return ReactomeReference(
        pathways=pathways,
        gene_to_pathways=gene_to_pathways,
        all_reactome_genes=all_genes,
        roots=roots,
        manifest=manifest,
    )
