"""Build and verify reusable STRING v12.5 and Reactome pathway reference assets for Module 2."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pathways.graph_builder import build_and_cache_pathway_references
from src.pathways.pipeline import load_module2_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare cached STRING v12.5 & Reactome references for Module 2.")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if cached assets already exist.")
    args = parser.parse_args()

    cfg = load_module2_config()
    t0 = time.perf_counter()
    assets = build_and_cache_pathway_references(REPO_ROOT, config=cfg, force_rebuild=args.force)
    elapsed = time.perf_counter() - t0

    m = assets.manifest
    print(f"[OK] Module 2 reference assets prepared in {elapsed:.2f}s")
    print(f"  STRING v{m['string_version']} (species {m['species_id']}, threshold >= {m['combined_score_threshold']})")
    print(f"  Nodes: {m['node_count']} | Undirected Edges: {m['undirected_edge_count']} | Physical Edges: {m['physical_edge_count']}")
    print(f"  Connected Components: {m['connected_components_count']} | Isolated Nodes: {m['isolated_node_count']}")
    print(f"  Reactome Pathways (R-HSA-*): {m['reactome_pathway_count']} | Unique Genes: {m['reactome_unique_genes']}")
    print(f"  Reactome -> STRING Mapping Coverage: {m['reactome_genes_mapped_to_string']}/{m['reactome_unique_genes']} ({m['reactome_to_string_coverage']:.2%})")
    print(f"  Graph Checksum (SHA-256): {m['graph_checksum_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
