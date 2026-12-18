"""MED-03 Hackathon Judge & Reproduction Entrypoint.

Required CLI Contract (Task 22):
    python run_eval.py --input <judge_file> --manifest <sample_manifest.json>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.preprocessing.quality_control import (
    GenomeBuildError,
    MalformedInputError,
    SampleSelectionError,
)
from src.reporting.orchestrator import load_platform_cache, run_full_pipeline


def _normalize_manifest(raw: Dict[str, Any], repo_root: pathlib.Path) -> Dict[str, Any]:
    """Normalize arbitrary judge manifest keys into canonical pipeline metadata."""
    meta = dict(raw)
    if "purity" in meta and "tumor_purity" not in meta:
        meta["tumor_purity"] = meta["purity"]
    if "sample" in meta and "sample_id" not in meta:
        meta["sample_id"] = meta["sample"]
    if "build" in meta and "genome_build" not in meta:
        meta["genome_build"] = meta["build"]
    if "assay" in meta and "assay_type" not in meta:
        meta["assay_type"] = meta["assay"]
    seg = meta.get("seg_file")
    if seg:
        sp = pathlib.Path(str(seg))
        if not sp.is_absolute():
            sp = (repo_root / sp).resolve()
        meta["seg_file"] = str(sp)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Execute full MED-03 Pan-Cancer Genomic Intelligence pipeline (Modules 1-6) on a MAF/VCF input."
    )
    parser.add_argument("--input", required=True, help="Path to input somatic MAF, MAF.GZ, VCF, or VCF.GZ file.")
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional path to sample_manifest.json with genome_build, assay_type, sample_id, tumor_purity, cancer_type, seg_file.",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory (defaults to outputs/full_pipeline/<sample_id>).")
    parser.add_argument("--n-permutations", type=int, default=200, help="Matched pathway permutations for Module 2 (default: 200).")
    parser.add_argument("--fast", action="store_true", help="Enable fast mode (30 bootstrap resamples, skip slow PNG writes).")
    args = parser.parse_args()

    in_path = pathlib.Path(args.input).resolve()
    manifest_data: Dict[str, Any] = {}
    if args.manifest:
        man_path = pathlib.Path(args.manifest).resolve()
        if not man_path.exists():
            print(json.dumps({"status": "invalid_input", "error": f"Manifest file not found: {man_path}"}, indent=2))
            return 2
        manifest_data = json.loads(man_path.read_text(encoding="utf-8"))
        manifest_data = _normalize_manifest(manifest_data, REPO_ROOT)

    sample_id = str(manifest_data.get("sample_id") or in_path.stem.split(".")[0])
    out_dir = pathlib.Path(args.output_dir).resolve() if args.output_dir else (REPO_ROOT / "outputs" / "full_pipeline" / f"eval_{sample_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {k: v for k, v in manifest_data.items() if k not in {"seg_file", "cancer_type", "output_dir"}}
    seg_file = manifest_data.get("seg_file")
    cancer_type = manifest_data.get("cancer_type")

    if not in_path.exists():
        err_rep = {
            "schema_version": "v5.0-full-platform",
            "status": "invalid_input",
            "sample_id": sample_id,
            "error_type": "FileNotFoundError",
            "error": f"Input variant file not found: {in_path}",
        }
        err_p = out_dir / "full_pipeline_report.json"
        err_p.write_text(json.dumps(err_rep, indent=2), encoding="utf-8")
        print(json.dumps(err_rep, indent=2))
        return 2

    t0 = time.perf_counter()
    try:
        cache = load_platform_cache(REPO_ROOT)
        report = run_full_pipeline(
            input_path=in_path,
            metadata=meta,
            seg_file=seg_file,
            cancer_type=cancer_type,
            output_dir=out_dir,
            n_permutations=int(args.n_permutations),
            fast_interactive=bool(args.fast),
            cache=cache,
            repo_root=REPO_ROOT,
        )
    except (GenomeBuildError, MalformedInputError, SampleSelectionError, ValueError) as exc:
        err_rep = {
            "schema_version": "v5.0-full-platform",
            "status": "invalid_input",
            "sample_id": sample_id,
            "input_file": str(in_path),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "runtime_seconds": round(time.perf_counter() - t0, 3),
        }
        err_p = out_dir / "full_pipeline_report.json"
        err_p.write_text(json.dumps(err_rep, indent=2), encoding="utf-8")
        print(f"[INVALID_INPUT] {type(exc).__name__}: {exc}")
        print(f"Structured report saved -> {err_p}")
        return 2

    conc = report.get("module6_concordance") or {}
    m3 = report.get("module3_subtype") or {}
    m4 = report.get("module4_clones") or {}
    print("=" * 72)
    print(f"MED-03 Evaluation Complete: Sample={report.get('sample_id')} | Build={report.get('genome_build')} | Assay={report.get('assay_type')}")
    print(f"Module Statuses : {json.dumps(conc.get('module_statuses', {}))}")
    print(f"Subtype (M3 V5) : {m3.get('predicted_subtype')} ({m3.get('prediction_status')})")
    print(f"Clones (M4)     : {len(m4.get('clones') or [])} clusters ({m4.get('module_status')})")
    print(f"Oncology Board  : {len(conc.get('oncology_board') or [])} cited statement(s)")
    print(f"Total Runtime   : {report.get('total_runtime_seconds')}s")
    print(f"Report JSON     : {report.get('report_json')}")
    print(f"Dashboard HTML  : {report.get('dashboard_html')}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
