"""CLI runner for MED-03 Module 3 (Clonal Evolution Tree & CCF Inference)."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any, Dict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.clones.pipeline import load_module3_config, run_module3


def _print_terminal_report(res: Any) -> None:
    print("\n" + "=" * 88)
    print(f" MED-03 MODULE 3 — CLONAL EVOLUTION & TRUNK-BRANCH TREE | SAMPLE: {res.sample_id}")
    print("=" * 88)
    pur_s = f"{res.tumor_purity:.2f} ({res.purity_source})" if res.tumor_purity is not None else "MISSING"
    pld_s = f"{res.sample_ploidy:.2f}" if res.sample_ploidy is not None else "NA"
    print(
        f" Status: {res.module_status.upper()} | Purity: {pur_s} | Ploidy: {pld_s} | WGD: {res.wgd_detected}"
    )
    print(
        f" Variants: {res.ccf_evaluable_count}/{res.input_mutation_count} CCF-evaluable "
        f"(Clonal={res.clonal_mutation_count}, Subclonal={res.subclonal_mutation_count}, Indeterminate={res.indeterminate_mutation_count})"
    )
    print(
        f" Clones: {res.n_clones} (Subclones={res.n_subclones}) | "
        f"Candidate Trees: {res.n_valid_candidate_trees} [{res.tree_uniqueness_status}]"
    )
    if res.primary_tree:
        print("-" * 88)
        print(f" HIERARCHICAL CLONAL EVOLUTION TREE (Primary {res.primary_tree.tree_id}: {res.primary_tree.topology_type})")
        print("-" * 88)
        for line in res.primary_tree.ascii_tree.splitlines():
            print(f"  {line}")
    if res.clones:
        print("-" * 88)
        print(f" {'Clone ID':<12} {'Role':<8} {'CCF':>6} {'95% CI':>15} {'N':>4} {'Depth':>7} {'Timing'}")
        print("-" * 88)
        for c in res.clones:
            role = "TRUNK" if c.is_trunk else ("TAIL" if c.is_low_vaf_or_neutral_tail else "BRANCH")
            ci_s = f"[{c.ccf_ci_lower:.2f}-{c.ccf_ci_upper:.2f}]"
            dp_s = f"{c.mean_read_depth:.1f}x" if c.mean_read_depth is not None else "NA"
            print(f" {c.clone_id:<12} {role:<8} {c.mean_ccf:>6.3f} {ci_s:>15} {c.mutation_count:>4} {dp_s:>7} {c.timing_summary}")
    if res.trap_mitigations_applied:
        print("-" * 88)
        print(" Trap Mitigations Active:")
        for t in res.trap_mitigations_applied[:4]:
            print(f"  - {t}")
    if res.quality_warnings:
        print("-" * 88)
        print(" Warnings:")
        for w in res.quality_warnings[:4]:
            print(f"  ! {w}")
    print("-" * 88)
    print(f" Output Directory: {pathlib.Path(res.output_files.get('module3_result_json', '')).parent}")
    print(f" Runtime: {res.execution_time_seconds:.3f} s\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute MED-03 Module 3 clonal evolution pipeline.")
    parser.add_argument("--input", help="Path to raw .maf / .vcf variant file.")
    parser.add_argument("--normalized-variants", help="Path to Module 1/2 normalized_variants.tsv.")
    parser.add_argument("--seg-file", help="Optional allele-specific copy number .seg file.")
    parser.add_argument("--module1-dir", help="Optional Module 1 directory for variant table & read-only context.")
    parser.add_argument("--module2-dir", help="Optional Module 2 directory for read-only pathway timing annotation.")
    parser.add_argument("--tumor-purity", type=float, help="Sample tumor purity in (0, 1].")
    parser.add_argument("--ploidy", type=float, help="Sample ploidy (e.g. 2.0 or 3.8).")
    parser.add_argument("--genome-doublings", type=int, help="Whole-genome doubling count (0, 1, ...).")
    parser.add_argument("--genome-build", help="Genome build (GRCh37 / GRCh38).")
    parser.add_argument("--sample-id", help="Sample ID.")
    parser.add_argument("--config", help="Optional module3.yaml path.")
    parser.add_argument("--output-dir", default="outputs/module3/latest_run", help="Output directory.")
    args = parser.parse_args()

    if not any([args.input, args.normalized_variants, args.module1_dir, args.module2_dir]):
        parser.error("Provide one of --input, --normalized-variants, --module1-dir, or --module2-dir.")

    cfg = load_module3_config(args.config)
    meta: Dict[str, Any] = {}
    if args.tumor_purity is not None:
        meta["tumor_purity"] = args.tumor_purity
    if args.ploidy is not None:
        meta["ploidy"] = args.ploidy
    if args.genome_doublings is not None:
        meta["genome_doublings"] = args.genome_doublings
    if args.genome_build:
        meta["genome_build"] = args.genome_build
    if args.sample_id:
        meta["sample_id"] = args.sample_id

    res = run_module3(
        normalized_variants=args.normalized_variants,
        metadata=meta,
        config=cfg,
        input_path=args.input,
        seg_file=args.seg_file,
        module1_dir=args.module1_dir,
        module2_dir=args.module2_dir,
        output_dir=args.output_dir,
    )
    _print_terminal_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
