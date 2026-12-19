"""CLI entrypoint to execute MED-03 Module 1 on a MAF or VCF file."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.quality_control import (
    GenomeBuildError,
    MalformedInputError,
    SampleSelectionError,
)
from src.schemas.signature_results import Module1Result, SignatureExposure
from src.signatures.interpretation import get_cosmic_etiology
from src.signatures.matrix_generator import ReferenceGenomeNotInstalledError
from src.signatures.pipeline import run_module1


def _etiology_label(sig_id: str) -> str:
    entry = get_cosmic_etiology(sig_id)
    if entry is not None:
        return entry.process_name
    return "Uncharacterized / rare COSMIC v3.6 signature"


def _format_family_table(
    title: str,
    mutation_count: int,
    status: str,
    recon_cos: float | None,
    exposures: List[SignatureExposure],
) -> List[str]:
    cos_str = f"{recon_cos:.4f}" if recon_cos is not None else "N/A"
    lines = [
        f"\n{title} — {mutation_count:,} mutations  (status: {status} | reconstruction cosine: {cos_str})",
        "-" * 116,
        f"{'Signature':<10} {'Contribution':>12} {'Est. mutations':>16}   {'95% CI':<15} {'Status':<12} {'COSMIC v3.6 Etiology'}",
        "-" * 116,
    ]
    active = [
        e for e in sorted(exposures, key=lambda x: -x.relative_exposure)
        if e.relative_exposure >= 0.02
    ]
    if not active:
        lines.append(f"(No signatures >= 2% contribution; family status is '{status}')")
    else:
        for e in active:
            ci_str = (
                f"{e.ci_lower * 100:4.1f}%-{e.ci_upper * 100:4.1f}%"
                if e.ci_lower is not None and e.ci_upper is not None
                else "N/A"
            )
            est_muts = round(e.estimated_mutations)
            et = _etiology_label(e.signature_id)
            if e.collinear_with:
                et += f" [collinear: {', '.join(e.collinear_with)}]"
            lines.append(
                f"{e.signature_id:<10} {e.relative_exposure * 100:>11.1f}% {est_muts:>16,}   {ci_str:<15} {e.interpretation_status:<12} {et}"
            )
    lines.append("-" * 116)
    return lines


def _print_report(res: Module1Result) -> None:
    print("\n" + "=" * 116)
    print(
        f"MED-03 MODULE 1 — SOMATIC MUTATIONAL SIGNATURE REPORT | "
        f"Sample: {res.sample_id} | Build: {res.genome_build} | Assay: {res.assay_type} | Runtime: {res.execution_time_seconds:.2f}s"
    )
    print("=" * 116)

    for line in _format_family_table(
        "SBS analysis",
        res.sbs96_mutation_count,
        res.sbs_result_status,
        res.sbs_reconstruction.cosine_similarity,
        res.sbs_exposures,
    ):
        print(line)

    for line in _format_family_table(
        "INDEL analysis",
        res.id83_mutation_count,
        res.id_result_status,
        res.id_reconstruction.cosine_similarity,
        res.id_exposures,
    ):
        print(line)

    print("\nBiological Conclusion (COSMIC v3.6)")
    print("-" * 116)
    if res.biological_interpretations:
        for b in res.biological_interpretations:
            tag = "[UNCERTAIN]" if "low" in b.confidence_level or "ambiguous" in b.confidence_level or b.is_artifact_warning else "[PRIMARY/ACTIVE]"
            print(f"  {tag} {b.process_name} (confidence: {b.confidence_level})")
            for sig_id in b.supporting_signatures:
                entry = get_cosmic_etiology(sig_id)
                if entry is not None:
                    print(f"      - {sig_id}: {entry.process_name} — {entry.summary}")
            print(f"      Note: {b.limitations}")
    else:
        print("  Insufficient mutational evidence to infer biological processes.")

    if res.quality_warnings:
        print("\nQuality & Collinearity Warnings")
        print("-" * 116)
        for w in res.quality_warnings:
            print(f"  ! {w}")

    print("\nGenerated Outputs")
    print("-" * 116)
    print(f"  JSON Result     : {res.output_files.get('module1_result_json')}")
    print(f"  Variants TSV    : {res.output_files.get('normalized_variants_tsv')}")
    print(f"  Preproc Report  : {res.output_files.get('preprocessing_report_json')}")
    print(f"  SBS96 Matrix    : {res.output_files.get('sbs96_matrix_tsv')}")
    print(f"  ID83 Matrix     : {res.output_files.get('id83_matrix_tsv')}")
    print(f"  Job Directory   : {res.output_files.get('job_dir')}")
    print("=" * 116 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MED-03 Module 1 Mutational Signature Recovery.")
    parser.add_argument("--input", required=True, help="Path to input MAF or VCF (.maf/.maf.gz/.vcf/.vcf.gz).")
    parser.add_argument(
        "--genome-build",
        default=None,
        help="Declared genome build (GRCh37/hg19 or GRCh38/hg38). Omit to read from input file headers.",
    )
    parser.add_argument("--sample-id", default=None, help="Sample / tumour sample ID (required for multi-sample inputs).")
    parser.add_argument("--assay-type", default=None, help="Assay type: WGS, WES, or TARGETED.")
    parser.add_argument("--bed-file", default=None, help="Optional capture/callable-region BED file.")
    parser.add_argument("--tumor-purity", type=float, default=None, help="Optional tumour purity (0-1).")
    parser.add_argument("--config", default=None, help="Optional YAML config override file.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory.")
    parser.add_argument("--bootstrap-resamples", type=int, default=None, help="Override bootstrap resamples.")
    parser.add_argument("--no-plots", action="store_true", help="Disable plot file generation.")
    parser.add_argument("--json-only", action="store_true", help="Print only compact JSON summary to stdout.")
    args = parser.parse_args()

    metadata = {}
    if args.genome_build:
        metadata["genome_build"] = args.genome_build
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
        import yaml

        file_cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8")) or {}
        for k, v in config_override.items():
            file_cfg.setdefault(k, {}).update(v)
        cfg_arg = file_cfg
    else:
        cfg_arg = config_override or None

    try:
        res = run_module1(
            input_path=args.input,
            metadata=metadata,
            config=cfg_arg,
            output_dir=args.output_dir,
        )
    except GenomeBuildError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        print(
            "[HINT] Use the genome build matching the input file (e.g. --genome-build GRCh37) "
            "or omit --genome-build to read it from the file header/columns.",
            file=sys.stderr,
        )
        return 1
    except ReferenceGenomeNotInstalledError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        print(
            "[HINT] Install the missing reference genome first: "
            ".\\.venv\\Scripts\\python.exe scripts/setup_references.py --genome GRCh37",
            file=sys.stderr,
        )
        return 1
    except (SampleSelectionError, MalformedInputError, FileNotFoundError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    if args.json_only:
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
                    "estimated_mutations": round(e.estimated_mutations, 2),
                    "status": e.interpretation_status,
                    "etiology": _etiology_label(e.signature_id),
                }
                for e in sorted(res.sbs_exposures, key=lambda x: -x.relative_exposure)
                if e.relative_exposure >= 0.02
            ],
            "top_id_exposures": [
                {
                    "signature": e.signature_id,
                    "exposure": e.relative_exposure,
                    "estimated_mutations": round(e.estimated_mutations, 2),
                    "status": e.interpretation_status,
                    "etiology": _etiology_label(e.signature_id),
                }
                for e in sorted(res.id_exposures, key=lambda x: -x.relative_exposure)
                if e.relative_exposure >= 0.02
            ],
            "biological_interpretations": [b.to_dict() for b in res.biological_interpretations],
            "module1_result_json": res.output_files.get("module1_result_json"),
            "execution_time_seconds": res.execution_time_seconds,
        }
        print(json.dumps(summary, indent=2))
    else:
        _print_report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
