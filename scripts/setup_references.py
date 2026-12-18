"""Explicit reference genome setup script for SigProfilerMatrixGenerator."""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.signatures.matrix_generator import is_reference_genome_installed
from src.signatures.pipeline import load_module1_config


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Explicitly install or verify SigProfilerMatrixGenerator reference genomes."
    )
    parser.add_argument(
        "--genome",
        default="GRCh37",
        choices=["GRCh37", "GRCh38"],
        help="Target reference genome build (default: GRCh37).",
    )
    parser.add_argument(
        "--volume",
        default=None,
        help="Optional directory for storing reference genome files (defaults to configs/module1.yaml).",
    )
    parser.add_argument(
        "--offline-dir",
        default=None,
        help="Optional directory containing a pre-downloaded <genome>.tar.gz archive.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check installation status without downloading.",
    )
    args = parser.parse_args()

    cfg = load_module1_config(repo_root=REPO_ROOT)
    vol = args.volume or cfg.get("references", {}).get("sigprofiler_volume")
    vol_path = pathlib.Path(vol)
    if not vol_path.is_absolute():
        vol_path = REPO_ROOT / vol_path

    if is_reference_genome_installed(args.genome, str(vol_path)):
        print(f"[OK] Reference genome '{args.genome}' is installed and checksum-verified at '{vol_path}'.")
        return 0

    if args.check_only:
        print(f"[MISSING] Reference genome '{args.genome}' is NOT installed at '{vol_path}'.")
        return 1

    vol_path.mkdir(parents=True, exist_ok=True)
    from SigProfilerMatrixGenerator import install as genInstall

    print(f"Installing reference genome '{args.genome}' into '{vol_path}'...")
    if args.offline_dir:
        genInstall.install(
            args.genome,
            ftp=False,
            offline_files_path=str(pathlib.Path(args.offline_dir).resolve()),
            volume=str(vol_path),
        )
    else:
        genInstall.install(args.genome, ftp=True, volume=str(vol_path))

    if is_reference_genome_installed(args.genome, str(vol_path)):
        print(f"[OK] Successfully installed '{args.genome}' at '{vol_path}'.")
        return 0

    print(f"[ERROR] Reference genome '{args.genome}' installation verification failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
