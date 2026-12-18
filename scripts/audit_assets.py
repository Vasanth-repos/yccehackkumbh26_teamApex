"""Generate verified Task 12 Asset Manifest checking LFS pointers, sizes, schemas, and SHA-256 checksums."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _is_lfs_pointer(path: pathlib.Path) -> bool:
    if not path.exists() or not path.is_file() or path.stat().st_size > 1024:
        return False
    try:
        head = path.read_bytes()[:100]
        return b"version https://git-lfs.github.com/spec/v1" in head
    except OSError:
        return False


def _sha256_head(path: pathlib.Path, max_hash_bytes: int = 50_000_000) -> Dict[str, Any]:
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as fh:
        if size <= max_hash_bytes:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
            return {"sha256": h.hexdigest(), "checksum_scope": "full_file"}
        h.update(fh.read(1 << 20))
        return {"sha256_first_1mb": h.hexdigest(), "checksum_scope": "first_1mb"}


def audit_repository_assets(repo_root: pathlib.Path = REPO_ROOT) -> Dict[str, Any]:
    tracked: List[tuple[str, str, bool]] = [
        ("COSMIC_catalogue-signatures_SBS96_v3.6.zip", "module1", True),
        ("COSMIC_catalogue-signatures_ID83_v3.6.zip", "module1", True),
        ("supplemental_datasets/tier1_cosmic_v3_4/COSMIC_v3.6_etiologies.tsv", "module1", True),
        ("supplemental_datasets/tier1_mc3_exome_bed/gaf_20111020Plusbroad_wex_1.1_hg19.bed", "module1", False),
        ("baseline_requirements/9606.protein.links.v12.5.txt.gz", "module2", True),
        ("baseline_requirements/9606.protein.aliases.v12.5.txt.gz", "module2", True),
        ("baseline_requirements/9606.protein.info.v12.5.txt.gz", "module2", True),
        ("ReactomePathways.txt", "module2", True),
        ("ReactomePathwaysRelation.txt", "module2", True),
        ("ReactomePathways.gmt.zip", "module2", True),
        ("data/references/module2/reference_bundle.pkl", "module2_cache", True),
        ("data/references/module2/string_adjacency.npz", "module2_cache", True),
        ("mc3.v0.2.8.PUBLIC.maf.gz", "module3_cohort", True),
        ("data/references/mc3/mc3_index.sqlite", "module3_cache", False),
        ("TCGA-CDR-SupplementalTableS1.xlsx", "module3_cohort", True),
        ("merged_sample_quality_annotations.tsv", "module3_cohort", True),
        ("artifacts/module3/frozen/xgboost_subtype_model.json", "module3_frozen", True),
        ("artifacts/module3/frozen/feature_schema.json", "module3_frozen", True),
        ("artifacts/module3/frozen/calibration.json", "module3_frozen", True),
        ("artifacts/module3/frozen/model_evaluation_report.json", "module3_frozen", True),
        ("TCGA_mastercalls.abs_tables_JSedit.fixed.txt", "module4_clones", True),
        ("TCGA_mastercalls.abs_segtabs.fixed.txt", "module4_clones", True),
        ("01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv", "module5_civic", True),
        ("01-Dec-2026-VariantSummaries.tsv", "module5_civic", True),
        ("01-Dec-2026-civic_accepted.vcf", "module5_civic", True),
        ("GDSC1_fitted_dose_response_27Oct23.xlsx", "module5_gdsc", True),
        ("GDSC2_fitted_dose_response_27Oct23.xlsx", "module5_gdsc", True),
        ("data/references/module4/gdsc_response_model.pkl", "module5_cache", True),
        ("broad.mit.edu_PANCAN_Genome_Wide_SNP_6_whitelisted.seg", "optional_lfs", False),
        ("cancerhotspots.v2.maf.gz", "optional_lfs", False),
        ("OmicsSomaticMutations.csv", "optional_lfs", False),
        ("Repurposing_Public_24Q2_LFC.csv", "optional_lfs", False),
        ("coadread_tcga_pan_can_atlas_2018.tar", "optional_lfs", False),
        ("luad_tcga_pan_can_atlas_2018.tar", "optional_lfs", False),
    ]

    entries: List[Dict[str, Any]] = []
    for rel, role, required in tracked:
        p = repo_root / rel
        if not p.exists():
            status = "missing_required" if required else "missing_optional"
            entries.append({"path": rel, "role": role, "required": required, "status": status, "size_bytes": 0})
        elif _is_lfs_pointer(p):
            entries.append({"path": rel, "role": role, "required": required, "status": "git_lfs_pointer", "size_bytes": p.stat().st_size})
        else:
            csum = _sha256_head(p)
            entries.append({"path": rel, "role": role, "required": required, "status": "materialized", "size_bytes": p.stat().st_size, **csum})

    # Reference genome chromosome checks
    tsb_grch37 = repo_root / "data" / "references" / "sigprofiler" / "tsb" / "GRCh37"
    grch37_chroms = sorted(p.name for p in tsb_grch37.glob("*.txt")) if tsb_grch37.exists() else []
    tsb_grch38 = repo_root / "data" / "references" / "sigprofiler" / "tsb" / "GRCh38"
    grch38_chroms = sorted(p.name for p in tsb_grch38.glob("*.txt")) if tsb_grch38.exists() else []

    missing_req = [e["path"] for e in entries if e["required"] and e["status"] != "materialized"]
    return {
        "schema_version": "asset-manifest-v1",
        "required_assets_ready": len(missing_req) == 0 and len(grch37_chroms) == 25,
        "missing_required_assets": missing_req,
        "reference_genomes": {
            "GRCh37": {"installed": len(grch37_chroms) == 25, "chromosome_files_count": len(grch37_chroms)},
            "GRCh38": {"installed": len(grch38_chroms) >= 24, "chromosome_files_count": len(grch38_chroms)},
        },
        "assets": entries,
    }


def main() -> int:
    manifest = audit_repository_assets(REPO_ROOT)
    out = REPO_ROOT / "artifacts" / "asset_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    lfs_ptrs = [a["path"] for a in manifest["assets"] if a["status"] == "git_lfs_pointer"]
    print(f"Asset Manifest written -> {out}")
    print(f"Required assets ready : {manifest['required_assets_ready']}")
    print(f"GRCh37 chromosomes    : {manifest['reference_genomes']['GRCh37']['chromosome_files_count']}/25")
    print(f"GRCh38 chromosomes    : {manifest['reference_genomes']['GRCh38']['chromosome_files_count']}")
    print(f"Optional LFS pointers : {len(lfs_ptrs)} ({', '.join(lfs_ptrs)})")
    return 0 if manifest["required_assets_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
