"""CLI runner executing the complete MED-03 V5 Modules 1->6 Pan-Cancer pipeline."""

from __future__ import annotations

import argparse
import pathlib
import sys
from typing import Any, Dict

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.reporting.orchestrator import run_full_pipeline


def _print_summary(rep: Dict[str, Any]) -> None:
    m1 = rep["module1_signatures"]
    m2 = rep["module2_pathways"]
    m3 = rep["module3_subtype"]
    m4 = rep["module4_clones"]
    m5 = rep["module5_resistance"]
    m6 = rep["module6_concordance"]

    print("\n" + "=" * 96)
    print(f" MED-03 V5 FULL GENOMIC INTELLIGENCE ENGINE | SAMPLE: {rep['sample_id']} ({rep['genome_build']} {rep['assay_type']})")
    print("=" * 96)
    print(f" [M1 Signatures]    SBS={m1.get('sbs_result_status')} (n={m1.get('sbs96_mutation_count')}) | ID={m1.get('id_result_status')} (n={m1.get('id83_mutation_count')})")
    top_pw = (m2.get("ranked_pathways") or [{}])[0]
    print(f" [M2 Pathways]      Status={m2.get('module_status')} | Cov={float(m2.get('gene_mapping_coverage') or 0):.1%} | Top={top_pw.get('pathway_id')} {top_pw.get('pathway_name')}")
    top_sub = (m3.get("calibrated_probabilities") or [{}])[0]
    print(f" [M3 V5 Subtype]    Status={m3.get('prediction_status')} | Subtype={m3.get('predicted_subtype') or 'ABSTAINED'} (p={top_sub.get('probability')})")
    print(f" [M4 Clonal Tree]   Status={m4.get('module_status')} | Clones={len(m4.get('clones') or [])} | Trees={len(m4.get('candidate_trees') or [])} | Purity={m4.get('tumor_purity')}")
    top_rot = (m5.get("rotational_plans") or [{}])[0]
    rot_drugs = " <-> ".join(top_rot.get("drugs") or [])
    rot_str = f"{rot_drugs} (red={top_rot.get('relative_burden_reduction_vs_mono')})" if rot_drugs else "N/A"
    print(f" [M5 Resistance]    Status={m5.get('module_status')} | CIViC={len(m5.get('civic_matches') or [])} | Top Rotation={rot_str}")
    print(f" [M6 Concordance]   Axes={len(m6.get('concordant_biological_axes') or [])} | Cautions={len(m6.get('disagreements_and_cautions') or [])}")
    print("-" * 96)
    print(f" Report JSON:    {rep.get('report_json')}")
    print(f" Interactive UI: {rep.get('dashboard_html')}")
    print(f" Total Runtime:  {rep.get('total_runtime_seconds'):.2f} s\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute full Modules 1-6 MED-03 genomic intelligence pipeline.")
    parser.add_argument("--input", required=True, help="Input .maf / .maf.gz or .vcf / .vcf.gz file.")
    parser.add_argument("--seg", help="Optional .seg allele-specific copy number file.")
    parser.add_argument("--genome-build", default="GRCh37")
    parser.add_argument("--assay-type", default="WES")
    parser.add_argument("--sample-id", help="Optional tumor sample ID.")
    parser.add_argument("--purity", type=float, help="Optional tumor purity in (0, 1].")
    parser.add_argument("--cancer-type", help="Optional TCGA code (e.g. BRCA, LUAD, UCEC).")
    parser.add_argument("--n-permutations", type=int, default=200, help="Module 2 matched permutations (default 200).")
    parser.add_argument("--output-dir", help="Output directory (defaults to outputs/full_pipeline/<sample_id>).")
    args = parser.parse_args()

    meta: Dict[str, Any] = {"genome_build": args.genome_build, "assay_type": args.assay_type}
    if args.sample_id:
        meta["sample_id"] = args.sample_id
    if args.purity is not None:
        meta["tumor_purity"] = args.purity

    rep = run_full_pipeline(
        input_path=args.input,
        metadata=meta,
        seg_file=args.seg,
        cancer_type=args.cancer_type,
        output_dir=args.output_dir,
        n_permutations=args.n_permutations,
    )
    _print_summary(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
