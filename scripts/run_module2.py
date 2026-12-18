"""CLI entrypoint to execute MED-03 Module 2 from Module 1 outputs."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.network.pipeline import run_module2
from src.schemas.module2_results import Module2Result


def _print_report(res: Module2Result) -> None:
    print("\n" + "=" * 120)
    ct = res.cancer_type or "Pan-cancer (unspecified)"
    print(
        f"MED-03 MODULE 2 — MUTATION, NETWORK & PATHWAY INTELLIGENCE | "
        f"Sample: {res.sample_id} | Build: {res.genome_build} | Cancer Type: {ct} | Runtime: {res.execution_time_seconds:.2f}s"
    )
    print("=" * 120)

    vs = res.variant_summary
    print(
        f"\nVariant Summary — {vs['total_variants']} variants across {vs['unique_genes']} genes | "
        f"Hotspots: {vs['hotspot_hits']} | MC3 Matches: {vs['mc3_matched_variants']} | Rare Somatic: {vs['rare_somatic_candidates']}"
    )
    print("-" * 120)
    print(f"{'Gene':<10} {'Locus':<18} {'Change':<8} {'Class':<18} {'Tier':<28} {'Hotspot':<10} {'MC3 Count':>9}")
    print("-" * 120)
    for v in res.prioritized_variants[:15]:
        locus = f"chr{v.chromosome}:{v.start_position}"
        chg = f"{v.reference_allele}>{v.alternate_allele}"
        hs_str = f"YES ({v.hotspot_samples_count})" if v.hotspot_match else "no"
        mc3_str = str(v.mc3_pancan_count) if v.mc3_matched else "-"
        print(
            f"{(v.gene_symbol or '-'):<10} {locus:<18} {chg:<8} "
            f"{(v.variant_classification or '-'):<18} {v.priority_tier:<28} {hs_str:<10} {mc3_str:>9}"
        )
    print("-" * 120)

    sn = res.string_network
    print(
        f"\nSTRING v12.5 Protein Network — Mapped Genes: {len(sn.mapped_genes)} | "
        f"Functional Graph: {sn.functional_nodes} nodes / {sn.functional_edges} edges | "
        f"Physical Graph: {sn.physical_nodes} nodes / {sn.physical_edges} edges"
    )
    if sn.top_neighbor_genes:
        top_n_str = ", ".join(f"{n['gene_symbol']} ({n['propagation_score']:.4f})" for n in sn.top_neighbor_genes[:8])
        print(f"  Top Propagated Neighbors: {top_n_str}")

    print("\nPrioritized Reactome Pathways (Homo sapiens)")
    print("-" * 120)
    print(f"{'Rank':<6} {'Pathway ID':<15} {'Pathway Name':<44} {'Hits':>5} {'FDR q-val':>11} {'Score':>8}  {'Hit Genes'}")
    print("-" * 120)
    if not res.prioritized_pathways:
        print("  (No Reactome pathways matched mutated genes.)")
    else:
        for p in res.prioritized_pathways[:12]:
            pname = p.pathway_name[:42] + ".." if len(p.pathway_name) > 44 else p.pathway_name
            genes_s = ", ".join(p.hit_genes[:5]) + ("..." if len(p.hit_genes) > 5 else "")
            print(
                f"{p.weighted_rank:<6} {p.pathway_id:<15} {pname:<44} {p.n_hit_genes:>5} "
                f"{p.fdr_qvalue:>11.3e} {p.impact_weighted_score:>8.3f}  {genes_s}"
            )
    print("-" * 120)

    if res.integrated_hypotheses:
        print("\nModule 1 -> Module 2 Integrated Hypotheses")
        print("-" * 120)
        for h in res.integrated_hypotheses:
            print(f"  [{h.concordance_strength.upper()}] {h.hypothesis_title}")
            print(f"      {h.evidence_summary}")
            print(f"      Pathways: {', '.join(h.module2_pathways[:4])}")
            print(f"      Note: {h.limitations}")

    if res.quality_warnings:
        print("\nQuality & Data Availability Warnings")
        print("-" * 120)
        for w in res.quality_warnings:
            print(f"  ! {w}")

    print("\nGenerated Outputs")
    print("-" * 120)
    print(f"  JSON Result          : {res.output_files.get('module2_result_json')}")
    print(f"  Prioritized Variants : {res.output_files.get('prioritized_variants_tsv')}")
    print(f"  Prioritized Pathways : {res.output_files.get('prioritized_pathways_tsv')}")
    print(f"  STRING Interactions  : {res.output_files.get('string_interactions_tsv')}")
    print("=" * 120 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run MED-03 Module 2 (Mutation Intelligence, STRING Network & Reactome Pathways) from Module 1 outputs."
    )
    parser.add_argument("--module1-dir", default=None, help="Directory containing Module 1 outputs (module1_result.json & normalized_variants.tsv).")
    parser.add_argument("--module1-json", default=None, help="Path to Module 1 module1_result.json.")
    parser.add_argument("--variants-tsv", default=None, help="Direct path to Module 1 normalized_variants.tsv.")
    parser.add_argument("--cancer-type", default=None, help="Optional TCGA cancer type code (e.g., COADREAD, LUAD, BRCA).")
    parser.add_argument("--config", default=None, help="Optional YAML config override file.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    parser.add_argument("--json-only", action="store_true", help="Print only compact JSON summary to stdout.")
    args = parser.parse_args()

    if not args.module1_dir and not args.module1_json and not args.variants_tsv:
        print("[ERROR] Provide --module1-dir, --module1-json, or --variants-tsv.", file=sys.stderr)
        return 1

    try:
        res = run_module2(
            module1_dir=args.module1_dir,
            module1_json=args.module1_json,
            variants_tsv=args.variants_tsv,
            cancer_type=args.cancer_type,
            config=args.config,
            output_dir=args.output_dir,
        )
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.json_only:
        summary = {
            "sample_id": res.sample_id,
            "genome_build": res.genome_build,
            "cancer_type": res.cancer_type,
            "variant_summary": res.variant_summary,
            "top_variants": [v.to_dict() for v in res.prioritized_variants[:10]],
            "top_pathways": [p.to_dict() for p in res.prioritized_pathways[:10]],
            "integrated_hypotheses": [h.to_dict() for h in res.integrated_hypotheses],
            "output_files": res.output_files,
            "execution_time_seconds": res.execution_time_seconds,
        }
        print(json.dumps(summary, indent=2))
    else:
        _print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
