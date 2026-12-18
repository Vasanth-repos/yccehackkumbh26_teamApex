"""STRING v12.5 protein mapping, separate functional/physical subgraphs, and propagation."""

from __future__ import annotations

import gzip
import pathlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx

from src.schemas.module2_results import AnnotatedVariant, StringGraphSummary, StringNetworkEdge


class StringReference:
    """In-memory STRING v12.5 gene-to-protein mapper and file paths."""

    def __init__(
        self,
        info_path: Optional[pathlib.Path],
        aliases_path: Optional[pathlib.Path],
        links_path: Optional[pathlib.Path],
        physical_links_path: Optional[pathlib.Path],
    ) -> None:
        self.info_path = info_path
        self.aliases_path = aliases_path
        self.links_path = links_path
        self.physical_links_path = physical_links_path

        self.preferred_to_id: Dict[str, str] = {}
        self.id_to_preferred: Dict[str, str] = {}
        self.alias_to_ids: Dict[str, List[str]] = {}
        self.available: bool = False

    def map_genes(
        self, gene_symbols: Sequence[str]
    ) -> Tuple[Dict[str, str], List[str], Dict[str, List[str]]]:
        """Map gene symbols to STRING protein IDs, preserving ambiguity records."""
        mapped: Dict[str, str] = {}
        unmapped: List[str] = []
        ambiguities: Dict[str, List[str]] = {}

        for raw in sorted({g.strip().upper() for g in gene_symbols if g and g.strip()}):
            if raw in self.preferred_to_id:
                mapped[raw] = self.preferred_to_id[raw]
                continue
            cands = self.alias_to_ids.get(raw, [])
            if len(cands) == 1:
                mapped[raw] = cands[0]
            elif len(cands) > 1:
                mapped[raw] = cands[0]
                ambiguities[raw] = list(cands[:5])
            else:
                unmapped.append(raw)

        return mapped, unmapped, ambiguities


def _is_materialized_file(path: pathlib.Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as fh:
        head = fh.read(40)
    return not head.startswith(b"version https://git-lfs.github.com/spec/")


def load_string_reference(
    repo_root: pathlib.Path,
    info_gz: Optional[str | pathlib.Path] = None,
    aliases_gz: Optional[str | pathlib.Path] = None,
    links_gz: Optional[str | pathlib.Path] = None,
    physical_links_gz: Optional[str | pathlib.Path] = None,
    needed_aliases: Optional[set[str]] = None,
) -> StringReference:
    """Load STRING v12.5 human protein info and optional alias map."""
    def _res(p: Optional[str | pathlib.Path], default_rel: str) -> pathlib.Path:
        cand = pathlib.Path(p) if p else repo_root / default_rel
        return cand if cand.is_absolute() else repo_root / cand

    info_p = _res(info_gz, "baseline_requirements/9606.protein.info.v12.5.txt.gz")
    alias_p = _res(aliases_gz, "baseline_requirements/9606.protein.aliases.v12.5.txt.gz")
    links_p = _res(links_gz, "baseline_requirements/9606.protein.links.v12.5.txt.gz")
    phys_p = _res(physical_links_gz, "baseline_requirements/9606.protein.physical.links.detailed.v12.5.txt.gz")

    ref = StringReference(
        info_path=info_p if _is_materialized_file(info_p) else None,
        aliases_path=alias_p if _is_materialized_file(alias_p) else None,
        links_path=links_p if _is_materialized_file(links_p) else None,
        physical_links_path=phys_p if _is_materialized_file(phys_p) else None,
    )

    if ref.info_path is None:
        return ref

    with gzip.open(ref.info_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline()
        for line in fh:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            pid = parts[0].strip()
            pname = parts[1].strip().upper()
            if pid and pname:
                ref.id_to_preferred[pid] = pname
                ref.preferred_to_id.setdefault(pname, pid)

    if ref.aliases_path is not None and (needed_aliases is None or len(needed_aliases) > 0):
        target_upper = {a.strip().upper() for a in needed_aliases} if needed_aliases is not None else None
        with gzip.open(ref.aliases_path, "rt", encoding="utf-8", errors="replace") as fh:
            fh.readline()
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 2:
                    continue
                pid = parts[0].strip()
                alias_u = parts[1].strip().upper()
                if target_upper is not None and alias_u not in target_upper:
                    continue
                if alias_u not in ref.preferred_to_id:
                    bucket = ref.alias_to_ids.setdefault(alias_u, [])
                    if pid not in bucket:
                        bucket.append(pid)

    ref.available = bool(ref.id_to_preferred)
    return ref


def _load_seed_subgraph(
    links_path: Optional[pathlib.Path],
    seed_ids: set[str],
    id_to_gene: Dict[str, str],
    score_threshold: int,
    graph_type: str,
    is_detailed: bool = False,
) -> Tuple[nx.Graph, List[StringNetworkEdge]]:
    """Stream STRING links file and build 1-hop subgraph around mutated seed proteins."""
    graph = nx.Graph()
    for pid in seed_ids:
        graph.add_node(id_to_gene.get(pid, pid))

    edges: List[StringNetworkEdge] = []
    if links_path is None or not seed_ids:
        return graph, edges

    seen_pairs: set[Tuple[str, str]] = set()
    with gzip.open(links_path, "rt", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip().split()
        idx_score = len(header) - 1
        idx_exp = header.index("experimental") if "experimental" in header else -1
        idx_db = header.index("database") if "database" in header else -1

        for line in fh:
            parts = line.split()
            if len(parts) <= idx_score:
                continue
            p1, p2 = parts[0], parts[1]
            if p1 not in seed_ids and p2 not in seed_ids:
                continue
            try:
                score = int(parts[idx_score])
            except ValueError:
                continue
            if score < score_threshold:
                continue

            g1 = id_to_gene.get(p1, p1)
            g2 = id_to_gene.get(p2, p2)
            if g1 == g2:
                continue
            pair_k = (min(g1, g2), max(g1, g2))
            if pair_k in seen_pairs:
                continue
            seen_pairs.add(pair_k)

            exp_s = int(parts[idx_exp]) if is_detailed and idx_exp >= 0 else None
            db_s = int(parts[idx_db]) if is_detailed and idx_db >= 0 else None

            graph.add_edge(g1, g2, weight=score / 1000.0, combined_score=score)
            edges.append(
                StringNetworkEdge(
                    source_gene=g1,
                    target_gene=g2,
                    graph_type=graph_type,
                    combined_score=score,
                    experimental_score=exp_s,
                    database_score=db_s,
                )
            )

    return graph, edges


def _run_random_walk_propagation(
    graph: nx.Graph,
    seed_weights: Dict[str, float],
    alpha: float = 0.50,
    n_iter: int = 20,
) -> Dict[str, float]:
    """Random-walk-with-restart propagation over weighted STRING subgraph."""
    if graph.number_of_nodes() == 0 or not seed_weights:
        return {}
    nodes = list(graph.nodes())
    total_seed = sum(max(0.0, seed_weights.get(n, 0.0)) for n in nodes)
    if total_seed <= 0.0:
        return {}

    p0 = {n: max(0.0, seed_weights.get(n, 0.0)) / total_seed for n in nodes}
    p = dict(p0)

    # Row-normalize transition weights
    adj: Dict[str, List[Tuple[str, float]]] = {}
    for u in nodes:
        nbrs = [(v, float(graph[u][v].get("weight", 1.0))) for v in graph.neighbors(u)]
        wsum = sum(w for _, w in nbrs)
        adj[u] = [(v, w / wsum) for v, w in nbrs] if wsum > 0 else []

    for _ in range(n_iter):
        next_p = {n: alpha * p0[n] for n in nodes}
        for u, val in p.items():
            if val <= 0.0:
                continue
            nbrs = adj[u]
            if not nbrs:
                next_p[u] += (1.0 - alpha) * val
            else:
                for v, w in nbrs:
                    next_p[v] += (1.0 - alpha) * val * w
        p = next_p

    return {k: round(v, 6) for k, v in p.items()}


def build_string_subgraphs(
    annotated_variants: Sequence[AnnotatedVariant],
    string_ref: StringReference,
    config: Optional[Dict[str, Any]] = None,
) -> StringGraphSummary:
    """Build separate STRING functional & physical graphs and propagate variant scores."""
    cfg = dict(config or {})
    net_cfg = cfg.get("string_network", {})
    func_thr = int(net_cfg.get("functional_score_threshold", 700))
    phys_thr = int(net_cfg.get("physical_score_threshold", 400))
    alpha = float(net_cfg.get("propagation_restart_alpha", 0.50))
    n_iter = int(net_cfg.get("propagation_iterations", 20))
    max_nbrs = int(net_cfg.get("max_neighbor_genes", 30))

    seed_weights: Dict[str, float] = {}
    for v in annotated_variants:
        if v.gene_symbol and v.functional_impact_weight > 0.20:
            g = v.gene_symbol.strip().upper()
            seed_weights[g] = max(seed_weights.get(g, 0.0), v.priority_score)

    if not seed_weights:
        for v in annotated_variants:
            if v.gene_symbol:
                g = v.gene_symbol.strip().upper()
                seed_weights[g] = max(seed_weights.get(g, 0.0), v.priority_score)

    mapped, unmapped, ambiguities = string_ref.map_genes(list(seed_weights.keys()))
    id_to_gene = dict(string_ref.id_to_preferred)
    for g, pid in mapped.items():
        id_to_gene[pid] = g
    seed_ids = set(mapped.values())

    g_func, edges_func = _load_seed_subgraph(
        string_ref.links_path, seed_ids, id_to_gene, func_thr, "functional", is_detailed=False
    )
    g_phys, edges_phys = _load_seed_subgraph(
        string_ref.physical_links_path, seed_ids, id_to_gene, phys_thr, "physical", is_detailed=True
    )

    prop_scores = _run_random_walk_propagation(g_func, seed_weights, alpha=alpha, n_iter=n_iter)
    seed_set = set(mapped.keys())
    neighbors = [
        {"gene_symbol": g, "propagation_score": sc, "functional_degree": int(g_func.degree(g))}
        for g, sc in sorted(prop_scores.items(), key=lambda x: -x[1])
        if g not in seed_set
    ][:max_nbrs]

    # Sort edges cleanly by combined score descending and retain top edges for JSON readability
    all_edges = sorted(edges_func + edges_phys, key=lambda e: -e.combined_score)

    return StringGraphSummary(
        mapped_genes=mapped,
        unmapped_genes=unmapped,
        mapping_ambiguities=ambiguities,
        functional_nodes=g_func.number_of_nodes(),
        functional_edges=g_func.number_of_edges(),
        physical_nodes=g_phys.number_of_nodes(),
        physical_edges=g_phys.number_of_edges(),
        seed_gene_propagation_scores=prop_scores,
        top_neighbor_genes=neighbors,
        edges=all_edges[:500],
    )
