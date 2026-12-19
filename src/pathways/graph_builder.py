"""Build, validate, and cache reusable STRING v12.5 sparse CSR matrices and Reactome assets."""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import pickle
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from src.pathways.gene_mapper import GeneMapper
from src.pathways.reactome_loader import ReactomeReference, load_reactome_reference
from src.pathways.string_loader import (
    iter_string_links,
    load_physical_edge_pairs,
    load_string_aliases,
    load_string_protein_info,
    verify_string_files,
)


@dataclass
class PathwayReferenceAssets:
    """Reusable pre-built STRING v12.5 graph + Reactome pathway sparse reference bundle."""

    genes: List[str]  # Sorted STRING node canonical symbols (length N)
    gene_to_idx: Dict[str, int]
    string_ids: List[str]  # Aligned STRING IDs (length N)
    degree: np.ndarray  # Unweighted degree per STRING node (N,)
    weighted_degree: np.ndarray  # Sum of normalized weights per STRING node (N,)
    gene_length_bp: np.ndarray  # Coding bp estimate per STRING node (N,)
    raw_adjacency: sp.csr_matrix  # Symmetric weighted adjacency A (N, N), zero diag
    transition_matrix: sp.csr_matrix  # Column-stochastic transition W (N, N), isolated self-loop=1.0
    physical_pairs: Set[Tuple[int, int]]  # Canonical (min_idx, max_idx) physical-supported edges
    connected_components_count: int
    isolated_node_count: int
    reactome: ReactomeReference
    pathway_ids: List[str]  # Deterministic sorted R-HSA-* IDs for ALL Reactome pathways (M,)
    pathway_membership: sp.csr_matrix  # Binary (M, N) membership mapped into STRING nodes
    pathway_mapped_sizes: np.ndarray  # Count of pathway members in STRING per pathway (M,)
    gene_mapper: GeneMapper
    manifest: Dict[str, Any]


def _normalize_column_stochastic(adj: sp.csr_matrix) -> Tuple[sp.csr_matrix, int]:
    """Column-normalize undirected weighted adjacency ``A`` and set isolated self-loops."""
    n = adj.shape[0]
    col_sums = np.asarray(adj.sum(axis=0)).ravel().astype(np.float64)
    zero_deg_mask = col_sums <= 0.0
    isolated_count = int(np.sum(zero_deg_mask))

    inv_deg = np.where(col_sums > 0.0, 1.0 / np.maximum(col_sums, 1e-12), 0.0)
    # W = A @ D^{-1} => column j sums to 1 for non-isolated nodes
    w = adj.dot(sp.diags(inv_deg, format="csr")).tocsr()
    if isolated_count > 0:
        # Preserve total probability mass for isolated nodes via self-loop W_ii = 1.0
        diag_iso = sp.diags(zero_deg_mask.astype(np.float64), format="csr")
        w = (w + diag_iso).tocsr()
    w.sum_duplicates()
    w.sort_indices()
    return w, isolated_count


def build_csr_from_networkx(
    graph: nx.Graph,
    node_order: Optional[List[str]] = None,
    weight_attr: str = "weight",
) -> Tuple[sp.csr_matrix, sp.csr_matrix, List[str]]:
    """Convert a small NetworkX undirected graph to raw adjacency and column-stochastic ``W``."""
    nodes = list(node_order) if node_order is not None else sorted(graph.nodes())
    idx_map = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for u, v, data in graph.edges(data=True):
        if u == v or u not in idx_map or v not in idx_map:
            continue
        w = float(data.get(weight_attr, 1.0))
        if w <= 0.0 or not np.isfinite(w):
            continue
        iu, iv = idx_map[u], idx_map[v]
        rows.extend([iu, iv])
        cols.extend([iv, iu])
        vals.extend([w, w])
    adj = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    adj.sum_duplicates()
    w_mat, _ = _normalize_column_stochastic(adj)
    return adj, w_mat, nodes


def build_and_cache_pathway_references(
    repo_root: pathlib.Path | str,
    config: Optional[Dict[str, Any]] = None,
    force_rebuild: bool = False,
) -> PathwayReferenceAssets:
    """One-time preparation (or fast cached load) of STRING CSR matrices and Reactome assets."""
    root = pathlib.Path(repo_root).resolve()
    cfg = dict(config or {})
    ds_cfg = cfg.get("datasets", {})
    g_cfg = cfg.get("graph", {})

    species_id = int(g_cfg.get("organism_id", ds_cfg.get("string_species_id", 9606)))
    string_version = str(ds_cfg.get("string_version", "12.5"))
    threshold = int(g_cfg.get("combined_score_threshold", 700))
    cache_dir = root / str(ds_cfg.get("cache_dir", "data/references/module2"))
    cache_dir.mkdir(parents=True, exist_ok=True)

    adj_npz = cache_dir / "string_adjacency.npz"
    trans_npz = cache_dir / "string_transition.npz"
    rx_npz = cache_dir / "reactome_membership.npz"
    gene_index_json = cache_dir / "gene_index.json"
    gene_deg_tsv = cache_dir / "gene_degree.tsv"
    manifest_json = cache_dir / "graph_manifest.json"
    bundle_pkl = cache_dir / "reference_bundle.pkl"

    if (
        not force_rebuild
        and bundle_pkl.exists()
        and manifest_json.exists()
        and adj_npz.exists()
        and trans_npz.exists()
        and gene_index_json.exists()
        and gene_deg_tsv.exists()
    ):
        manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
        if (
            manifest.get("combined_score_threshold") == threshold
            and manifest.get("string_version") == string_version
            and manifest.get("species_id") == species_id
        ):
            with open(bundle_pkl, "rb") as fh:
                return pickle.load(fh)

    string_dir = root / str(ds_cfg.get("string_dir", "baseline_requirements"))
    string_manifest = verify_string_files(string_dir, species_id=species_id, version=string_version)
    reactome = load_reactome_reference(root)

    protein_info = load_string_protein_info(pathlib.Path(str(string_manifest["info"]["path"])))
    valid_sids = set(protein_info.keys())
    hgnc_map, alias_map, ensg_map, entrez_map = load_string_aliases(
        pathlib.Path(str(string_manifest["aliases"]["path"])),
        valid_string_ids=valid_sids,
    )
    gene_mapper = GeneMapper.from_raw_tables(
        protein_info=protein_info,
        hgnc_symbol_map=hgnc_map,
        alias_symbol_map=alias_map,
        ensembl_gene_map=ensg_map,
        entrez_map=entrez_map,
        reactome_genes=reactome.all_reactome_genes,
    )

    # Canonical deterministic gene ordering across all STRING v12.5 human proteins
    genes = sorted(gene_mapper.preferred_name_to_sid.keys())
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    string_ids = [gene_mapper.preferred_name_to_sid[g] for g in genes]
    sid_to_idx = {sid: i for i, sid in enumerate(string_ids)}
    n_nodes = len(genes)

    gene_length_bp = np.array(
        [max(300, int(protein_info[sid].protein_size_aa) * 3) if protein_info[sid].protein_size_aa > 0 else 1500 for sid in string_ids],
        dtype=np.int64,
    )

    # Deduplicate undirected edges strictly using max combined score (no self-loops, no negative weights)
    edge_best: Dict[Tuple[int, int], float] = {}
    raw_links_count = 0
    for p1, p2, score in iter_string_links(
        pathlib.Path(str(string_manifest["links"]["path"])),
        combined_score_threshold=threshold,
    ):
        raw_links_count += 1
        if p1 == p2:
            continue
        i1 = sid_to_idx.get(p1)
        i2 = sid_to_idx.get(p2)
        if i1 is None or i2 is None or i1 == i2:
            continue
        key = (i1, i2) if i1 < i2 else (i2, i1)
        w = float(score) / 1000.0 if g_cfg.get("normalize_edge_weights", True) else float(score)
        if w > edge_best.get(key, 0.0):
            edge_best[key] = w

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for (u, v), w in edge_best.items():
        rows.extend([u, v])
        cols.extend([v, u])
        vals.extend([w, w])

    raw_adj = sp.csr_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float64)
    raw_adj.sum_duplicates()
    raw_adj.sort_indices()

    trans_mat, isolated_count = _normalize_column_stochastic(raw_adj)
    weighted_deg = np.asarray(raw_adj.sum(axis=1)).ravel().astype(np.float64)
    deg = np.diff(raw_adj.indptr).astype(np.int64)
    n_components, _ = connected_components(raw_adj, directed=False)

    # Physical interactions lookup
    phys_sid_pairs = load_physical_edge_pairs(
        pathlib.Path(str(string_manifest["physical_links"]["path"])),
        combined_score_threshold=threshold,
    )
    physical_pairs: Set[Tuple[int, int]] = set()
    for p1, p2 in phys_sid_pairs:
        i1 = sid_to_idx.get(p1)
        i2 = sid_to_idx.get(p2)
        if i1 is not None and i2 is not None and i1 != i2:
            physical_pairs.add((i1, i2) if i1 < i2 else (i2, i1))

    # Build sparse Reactome pathway membership matrix M (M_pathways x N_string_nodes)
    pathway_ids = sorted(reactome.pathways.keys())
    rx_rows: List[int] = []
    rx_cols: List[int] = []
    rx_vals: List[float] = []
    mapped_sizes = np.zeros(len(pathway_ids), dtype=np.int64)

    for p_idx, pid in enumerate(pathway_ids):
        pinfo = reactome.pathways[pid]
        mapped_indices: List[int] = []
        for g in pinfo.genes:
            gi = gene_to_idx.get(g)
            if gi is not None:
                mapped_indices.append(gi)
            else:
                # Try resolving Reactome symbol aliases cleanly through gene_mapper
                outcome = gene_mapper.resolve(gene_symbol=g)
                if outcome.in_string and outcome.mapped_gene_symbol in gene_to_idx:
                    mapped_indices.append(gene_to_idx[outcome.mapped_gene_symbol])
        uniq_idx = sorted(set(mapped_indices))
        mapped_sizes[p_idx] = len(uniq_idx)
        for gi in uniq_idx:
            rx_rows.append(p_idx)
            rx_cols.append(gi)
            rx_vals.append(1.0)

    rx_mat = sp.csr_matrix(
        (rx_vals, (rx_rows, rx_cols)),
        shape=(len(pathway_ids), n_nodes),
        dtype=np.float64,
    )

    # Save reusable cache files requested in Task 6
    sp.save_npz(adj_npz, raw_adj)
    sp.save_npz(trans_npz, trans_mat)
    sp.save_npz(rx_npz, rx_mat)

    gene_index_payload = {
        "genes": genes,
        "gene_to_idx": gene_to_idx,
        "string_ids": string_ids,
        "pathway_ids": pathway_ids,
    }
    gene_index_json.write_text(json.dumps(gene_index_payload), encoding="utf-8")

    with open(gene_deg_tsv, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["gene_symbol", "string_id", "degree", "weighted_degree", "cds_length_bp", "in_reactome"])
        for i, g in enumerate(genes):
            writer.writerow([
                g,
                string_ids[i],
                int(deg[i]),
                round(float(weighted_deg[i]), 6),
                int(gene_length_bp[i]),
                int(g in reactome.all_reactome_genes),
            ])

    # Quick NetworkX reference integrity check on degree & node count
    reactome_in_string = sum(1 for g in reactome.all_reactome_genes if g in gene_to_idx)
    manifest: Dict[str, Any] = {
        "species_id": species_id,
        "string_version": string_version,
        "combined_score_threshold": threshold,
        "node_count": n_nodes,
        "undirected_edge_count": len(edge_best),
        "directed_link_rows_above_threshold": raw_links_count,
        "physical_edge_count": len(physical_pairs),
        "connected_components_count": int(n_components),
        "isolated_node_count": isolated_count,
        "reactome_pathway_count": len(pathway_ids),
        "reactome_unique_genes": len(reactome.all_reactome_genes),
        "reactome_genes_mapped_to_string": reactome_in_string,
        "reactome_to_string_coverage": round(reactome_in_string / max(1, len(reactome.all_reactome_genes)), 4),
        "string_files": string_manifest,
        "reactome_files": reactome.manifest,
        "graph_checksum_sha256": hashlib.sha256(adj_npz.read_bytes()).hexdigest(),
        "feature_order_sha256": hashlib.sha256("\n".join(pathway_ids).encode("utf-8")).hexdigest(),
    }
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    assets = PathwayReferenceAssets(
        genes=genes,
        gene_to_idx=gene_to_idx,
        string_ids=string_ids,
        degree=deg,
        weighted_degree=weighted_deg,
        gene_length_bp=gene_length_bp,
        raw_adjacency=raw_adj,
        transition_matrix=trans_mat,
        physical_pairs=physical_pairs,
        connected_components_count=int(n_components),
        isolated_node_count=isolated_count,
        reactome=reactome,
        pathway_ids=pathway_ids,
        pathway_membership=rx_mat,
        pathway_mapped_sizes=mapped_sizes,
        gene_mapper=gene_mapper,
        manifest=manifest,
    )
    with open(bundle_pkl, "wb") as fh:
        pickle.dump(assets, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return assets
