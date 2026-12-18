"""CLI runner for MED-03 Module 2 (Network-Aware Pathway Aggregation)."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any, Dict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pathways.pipeline import load_module2_config, run_module2


def _print_terminal_report(res: Any) -> None:
    print("\n" + "=" * 86)
    print(f" MED-03 MODULE 2 — NETWORK-AWARE PATHWAY AGGREGATION | SAMPLE: {res.sample_id}")
    print("=" * 86)
    print(
        f" Status: {res.module_status.upper()} | Build: {res.genome_build} | "
        f"Variants (Retained/Input): {res.retained_mutation_count}/{res.input_mutation_count}"
    )
    print(
        f" Mapped Genes: {res.mapped_gene_count} "
        f"(STRING={res.string_mapped_gene_count}, Reactome={res.reactome_mapped_gene_count}, "
        f"Coverage={res.gene_mapping_coverage:.1%})"
    )
    print(
        f" RWR: converged={res.rwr_diagnostics['converged']} "
        f"(iter={res.rwr_diagnostics['iterations']}, mass={res.rwr_diagnostics['mass_sum']:.6f}) | "
        f"Permutations={res.permutation_diagnostics['n_permutations']} | "
        f"FDR<=0.05={res.permutation_diagnostics['significant_fdr_05_count']}"
    )
    print("-" * 86)
    print(" TOP PRIORITIZED REACTOME PATHWAYS (Matched-Null FDR q-value ranking)")
    print("-" * 86)
    print(f" {'Rk':<3} {'Pathway ID':<14} {'Z':>6} {'FDR q':>10} {'Dir':>4} {'Status':<23} {'Pathway Name'}")
    print("-" * 86)
    for pw in res.ranked_pathways[:12]:
        z = pw.network_evidence.normalized_enrichment_z
        qv = pw.network_evidence.fdr_q_value
        z_s = f"{z:.2f}" if z is not None else "NA"
        q_s = f"{qv:.2e}" if qv is not None else "NA"
        hier = " [H]" if pw.is_hierarchy_redundant else ""
        print(
            f" {pw.rank:<3} {pw.pathway_id:<14} {z_s:>6} {q_s:>10} "
            f"{pw.direct_evidence.direct_mutated_gene_count:>4} {pw.confidence_status:<23} "
            f"{pw.pathway_name[:32]}{hier}"
        )
    if res.module1_concordance.module1_available:
        print("-" * 86)
        print(f" Module 1 Concordance (post-hoc only): {res.module1_concordance.summary}")
    print("-" * 86)
    print(f" Output Directory: {pathlib.Path(res.output_files.get('module2_result_json', '')).parent}")
    print(f" Runtime: {res.execution_time_seconds:.2f} s\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute MED-03 Module 2 pathway aggregation pipeline.")
    parser.add_argument("--input", help="Path to raw .maf / .vcf file (processed via shared preprocessing).")
    parser.add_argument("--normalized-variants", help="Path to Module 1 normalized_variants.tsv.")
    parser.add_argument("--module1-dir", help="Path to Module 1 job output directory.")
    parser.add_argument("--module1-json", help="Optional Module 1 module1_result.json for post-hoc concordance.")
    parser.add_argument("--genome-build", help="Genome build override (GRCh37 / GRCh38).")
    parser.add_argument("--sample-id", help="Tumor sample ID.")
    parser.add_argument("--bed-file", help="Optional callable/capture BED intervals.")
    parser.add_argument("--permutations", type=int, help="Matched permutation count (default from config).")
    parser.add_argument("--gseapy-compare", action="store_true", help="Run optional GSEApy local direct comparator.")
    parser.add_argument("--config", help="Optional path to module2.yaml.")
    parser.add_argument("--output-dir", default="outputs/module2/latest_run", help="Output directory.")
    args = parser.parse_args()

    if not any([args.input, args.normalized_variants, args.module1_dir]):
        parser.error("Provide one of --input, --normalized-variants, or --module1-dir.")

    cfg = load_module2_config(args.config)
    meta: Dict[str, Any] = {}
    if args.genome_build:
        meta["genome_build"] = args.genome_build
    if args.sample_id:
        meta["sample_id"] = args.sample_id
    if args.bed_file:
        meta["bed_file"] = args.bed_file

    res = run_module2(
        normalized_variants=args.normalized_variants,
        metadata=meta,
        config=cfg,
        input_path=args.input,
        module1_dir=args.module1_dir,
        module1_json=args.module1_json,
        output_dir=args.output_dir,
        n_permutations=args.permutations,
        include_gseapy_comparison=args.gseapy_compare,
    )
    _print_terminal_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
