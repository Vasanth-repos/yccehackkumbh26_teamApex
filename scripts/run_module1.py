"""CLI entrypoint to execute MED-03 Module 1 on a MAF or VCF file."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.signatures.pipeline import run_module1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MED-03 Module 1 Mutational Signature Recovery.")
    parser.add_argument("--input", required=True, help="Path to input MAF or VCF (.maf/.maf.gz/.vcf/.vcf.gz).")
    parser.add_argument("--genome-build", required=True, help="Declared genome build (GRCh37/hg19 or GRCh38/hg38).")
    parser.add_argument("--sample-id", default=None, help="Sample / tumour sample ID (required for multi-sample inputs).")
    parser.add_argument("--assay-type", default=None, help="Assay type: WGS, WES, or TARGETED.")
    parser.add_argument("--bed-file", default=None, help="Optional capture/callable-region BED file.")
    parser.add_argument("--tumor-purity", type=float, default=None, help="Optional tumour purity (0-1).")
    parser.add_argument("--config", default=None, help="Optional YAML config override file.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    parser.add_argument("--bootstrap-resamples", type=int, default=None, help="Override bootstrap resamples.")
    parser.add_argument("--no-plots", action="store_true", help="Disable plot file generation.")
    parser.add_argument("--json-only", action="store_true", help="Print only JSON summary to stdout.")
    args = parser.parse_args()

    metadata = {
        "genome_build": args.genome_build,
    }
    if args.sample_id:
        metadata["sample_id"] = args.sample_id
    if args.assay_type:
        metadata["assay_type"] = args.assay_type
    if args.bed_file:
        metadata["bed_file"] = args.bed_file
    if args.tumor_purity is not None:
        metadata["tumor_purity"] = args.tumor_purity

    config_override = {}
    if args.bootstrap_resamples is not None:
        config_override.setdefault("bootstrap", {})["n_resamples"] = args.bootstrap_resamples
    if args.no_plots:
        config_override.setdefault("output", {})["generate_plots"] = False

    if args.config:
        # Load base+override via run_module1 config path, or pass dict
        import yaml

        file_cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8")) or {}
        for k, v in config_override.items():
            file_cfg.setdefault(k, {}).update(v)
        cfg_arg = file_cfg
    else:
        cfg_arg = config_override or None

    res = run_module1(
        input_path=args.input,
        metadata=metadata,
        config=cfg_arg,
        output_dir=args.output_dir,
    )
    summary = {
        "sample_id": res.sample_id,
        "genome_build": res.genome_build,
        "assay_type": res.assay_type,
        "sbs96_mutation_count": res.sbs96_mutation_count,
        "id83_mutation_count": res.id83_mutation_count,
        "sbs_result_status": res.sbs_result_status,
        "id_result_status": res.id_result_status,
        "sbs_reconstruction_cosine": res.sbs_reconstruction.cosine_similarity,
        "id_reconstruction_cosine": res.id_reconstruction.cosine_similarity,
        "top_sbs_exposures": [
            {
                "signature": e.signature_id,
                "exposure": e.relative_exposure,
                "ci_95": [e.ci_lower, e.ci_upper],
                "stability": e.bootstrap_stability,
                "status": e.interpretation_status,
                "collinear_with": e.collinear_with,
            }
            for e in sorted(res.sbs_exposures, key=lambda x: -x.relative_exposure)
            if e.relative_exposure >= 0.02
        ],
        "top_id_exposures": [
            {
                "signature": e.signature_id,
                "exposure": e.relative_exposure,
                "ci_95": [e.ci_lower, e.ci_upper],
                "stability": e.bootstrap_stability,
                "status": e.interpretation_status,
                "collinear_with": e.collinear_with,
            }
            for e in sorted(res.id_exposures, key=lambda x: -x.relative_exposure)
            if e.relative_exposure >= 0.02
        ],
        "biological_interpretations": [
            {
                "process_name": b.process_name,
                "supporting_signatures": b.supporting_signatures,
                "combined_relative_exposure": b.combined_relative_exposure,
                "confidence_level": b.confidence_level,
                "evidence_summary": b.evidence_summary,
            }
            for b in res.biological_interpretations
        ],
        "quality_warnings": res.quality_warnings,
        "output_files": {
            "module1_result_json": res.output_files.get("module1_result_json"),
            "normalized_variants_tsv": res.output_files.get("normalized_variants_tsv"),
            "preprocessing_report_json": res.output_files.get("preprocessing_report_json"),
            "sbs96_matrix_tsv": res.output_files.get("sbs96_matrix_tsv"),
            "id83_matrix_tsv": res.output_files.get("id83_matrix_tsv"),
            "job_dir": res.output_files.get("job_dir"),
        },
        "execution_time_seconds": res.execution_time_seconds,
    }

    if not args.json_only:
        print("\n================ MED-03 MODULE 1 FINAL RESULT ================")
        print(f"Sample: {res.sample_id} | Build: {res.genome_build} | Assay: {res.assay_type} | Runtime: {res.execution_time_seconds:.2f}s")
        sbs_cos = f"{res.sbs_reconstruction.cosine_similarity:.4f}" if res.sbs_reconstruction.cosine_similarity is not None else "N/A"
        id_cos = f"{res.id_reconstruction.cosine_similarity:.4f}" if res.id_reconstruction.cosine_similarity is not None else "N/A"
        print(f"SBS96: {res.sbs96_mutation_count} mutations | Status: {res.sbs_result_status} | Recon Cosine: {sbs_cos}")
        for item in summary["top_sbs_exposures"]:
            col = f" | collinear={item['collinear_with']}" if item["collinear_with"] else ""
            print(f"  - {item['signature']:<7s} {item['exposure']*100:6.2f}%  (95% CI {item['ci_95'][0]:.3f}-{item['ci_95'][1]:.3f}, stab={item['stability']}, {item['status']}{col})")
        print(f"ID83:  {res.id83_mutation_count} mutations | Status: {res.id_result_status} | Recon Cosine: {id_cos}")
        for item in summary["top_id_exposures"]:
            col = f" | collinear={item['collinear_with']}" if item["collinear_with"] else ""
            print(f"  - {item['signature']:<7s} {item['exposure']*100:6.2f}%  (95% CI {item['ci_95'][0]:.3f}-{item['ci_95'][1]:.3f}, stab={item['stability']}, {item['status']}{col})")
        print("Inferred Biological Processes (COSMIC v3.6):")
        if summary["biological_interpretations"]:
            for b in summary["biological_interpretations"]:
                print(f"  * {b['process_name']} ({', '.join(b['supporting_signatures'])}; conf={b['confidence_level']})")
                print(f"    {b['evidence_summary']}")
        else:
            print("  * None inferred above threshold.")
        if res.quality_warnings:
            print("Quality Warnings:")
            for w in res.quality_warnings:
                print(f"  ! {w}")
        print("Output Files:")
        print(f"  JSON Result: {res.output_files.get('module1_result_json')}")
        print(f"  Variants TSV: {res.output_files.get('normalized_variants_tsv')}")
        print(f"  Job Directory: {res.output_files.get('job_dir')}")
        print("==============================================================")
        print("\nJSON Summary:")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
