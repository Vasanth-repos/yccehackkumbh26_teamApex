"""Generate deterministic Tier 1 synthetic benchmark suites and manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks import (
    generate_evidence_benchmark,
    generate_null_tumor_benchmark,
    generate_planted_clone_benchmark,
)


def _write_json(path: pathlib.Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_tsv(path: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8", newline="\n")
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=fieldnames,
            delimiter="\t",
            lineterminator="\n",
            restval="",
        )
        writer.writeheader()
        for row in rows:
            flat = {
                k: (";".join(str(x) for x in v) if isinstance(v, list) else v)
                for k, v in row.items()
            }
            writer.writerow(flat)


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Generate planted-clone, null-tumor, and CIViC evidence synthetic "
            "benchmarks with deterministic seeds and SHA-256 manifest."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="data/synthetic_benchmarks",
        help="Output directory relative to repo root (default: data/synthetic_benchmarks).",
    )
    parser.add_argument("--clone-seed", type=int, default=202612)
    parser.add_argument("--null-seed", type=int, default=202613)
    parser.add_argument("--evidence-per-category", type=int, default=10)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    clone_data = generate_planted_clone_benchmark(seed=args.clone_seed)
    null_data = generate_null_tumor_benchmark(REPO_ROOT, seed=args.null_seed)
    evidence_data = generate_evidence_benchmark(
        REPO_ROOT, cases_per_category=args.evidence_per_category
    )

    generated: List[pathlib.Path] = []
    for path, payload in (
        (out_dir / "planted_clone_truth.json", clone_data),
        (out_dir / "null_tumor_benchmark.json", null_data),
        (out_dir / "evidence_benchmark.json", evidence_data),
    ):
        _write_json(path, payload)
        generated.append(path)

    for path, rows in (
        (out_dir / "planted_clone_variants.tsv", clone_data["variants"]),
        (out_dir / "null_tumor_flags_variants.tsv", null_data["flags_passenger_variants"]),
        (out_dir / "evidence_test_cases.tsv", evidence_data["test_cases"]),
    ):
        _write_tsv(path, rows)
        generated.append(path)

    manifest = {
        "schema_version": "1.0.0",
        "seeds": {
            "planted_clone": args.clone_seed,
            "null_tumor": args.null_seed,
        },
        "summary": {
            "planted_clone_samples": clone_data["n_samples"],
            "planted_clone_variants": clone_data["n_variants"],
            "null_flat_samples": len(null_data["flat_spectrum_samples"]),
            "null_low_burden_samples": len(null_data["low_burden_samples"]),
            "null_flags_samples": len(null_data["flags_passenger_samples"]),
            "null_flags_variants": len(null_data["flags_passenger_variants"]),
            "evidence_cases": evidence_data["n_cases"],
            "evidence_counts_by_category": evidence_data["counts_by_category"],
        },
        "files": [
            {
                "path": p.name,
                "size_bytes": p.stat().st_size,
                "sha256": _sha256(p),
            }
            for p in sorted(generated, key=lambda x: x.name)
        ],
    }
    manifest_path = out_dir / "manifest.json"
    _write_json(manifest_path, manifest)

    print(f"Generated {len(generated)} benchmark files + manifest.json -> {out_dir}")
    print(json.dumps(manifest["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
