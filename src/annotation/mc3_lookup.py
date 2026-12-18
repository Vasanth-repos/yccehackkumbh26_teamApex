"""TCGA MC3 cohort recurrence lookup with SQLite caching and quality-filtered denominators."""

from __future__ import annotations

import csv
import gzip
import json
import pathlib
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from src.preprocessing.normalization import normalize_chromosome


@dataclass(frozen=True)
class Mc3VariantMatch:
    """TCGA MC3 cohort recurrence record for a somatic variant."""

    pancan_count: int
    pancan_frequency: Optional[float]
    cancer_count: Optional[int]
    cancer_frequency: Optional[float]
    hugo_symbol: Optional[str]
    variant_classification: Optional[str]
    hgvsp_short: Optional[str]


class Mc3Index:
    """Query handle over the local TCGA MC3 SQLite recurrence index."""

    def __init__(
        self,
        db_path: Optional[pathlib.Path],
        available: bool,
        pancan_denominator: int,
        cancer_denominators: Dict[str, int],
        source_name: str,
    ) -> None:
        self.db_path = db_path
        self.available = available
        self.pancan_denominator = pancan_denominator
        self.cancer_denominators = cancer_denominators
        self.source_name = source_name
        self._conn: Optional[sqlite3.Connection] = None

    def _get_conn(self) -> Optional[sqlite3.Connection]:
        if not self.available or self.db_path is None or not self.db_path.exists():
            return None
        if self._conn is None:
            self._conn = sqlite3.connect(str(self.db_path))
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def lookup_variant(
        self,
        chromosome: str,
        start_position: int,
        reference_allele: str,
        alternate_allele: str,
        cancer_type: Optional[str] = None,
    ) -> Optional[Mc3VariantMatch]:
        conn = self._get_conn()
        if conn is None:
            return None
        chrom = normalize_chromosome(chromosome)
        if chrom is None:
            return None
        row = conn.execute(
            "SELECT pancan_count, cancer_counts_json, hugo_symbol, variant_classification, hgvsp_short "
            "FROM mc3_variants WHERE chrom = ? AND pos = ? AND ref = ? AND alt = ?",
            (chrom, int(start_position), reference_allele.upper(), alternate_allele.upper()),
        ).fetchone()
        if row is None:
            return None

        pancan_cnt = int(row[0])
        c_counts: Dict[str, int] = json.loads(row[1]) if row[1] else {}
        pancan_freq = (
            round(pancan_cnt / self.pancan_denominator, 6)
            if self.pancan_denominator > 0
            else None
        )
        ct_u = cancer_type.strip().upper() if cancer_type else None
        c_cnt: Optional[int] = None
        c_freq: Optional[float] = None
        if ct_u:
            c_cnt = int(c_counts.get(ct_u, 0))
            denom = self.cancer_denominators.get(ct_u, 0)
            c_freq = round(c_cnt / denom, 6) if denom > 0 else None

        return Mc3VariantMatch(
            pancan_count=pancan_cnt,
            pancan_frequency=pancan_freq,
            cancer_count=c_cnt,
            cancer_frequency=c_freq,
            hugo_symbol=row[2],
            variant_classification=row[3],
            hgvsp_short=row[4],
        )


def _compute_tcga_denominators(
    tcga_cdr_xlsx: pathlib.Path,
    tcga_quality_tsv: pathlib.Path,
) -> Tuple[Dict[str, str], int, Dict[str, int]]:
    """Map TCGA patient barcodes to cancer types, excluding QC-flagged patients."""
    excluded_patients: set[str] = set()
    patient_type_from_qc: Dict[str, str] = {}

    if _is_materialized_file(tcga_quality_tsv):
        with open(tcga_quality_tsv, "rt", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                pbar = (row.get("patient_barcode") or "").strip()[:12]
                ctype = (row.get("cancer type") or "").strip().upper()
                if pbar and ctype:
                    patient_type_from_qc[pbar] = ctype
                if (row.get("Do_not_use") or "").strip().lower() == "true" and pbar:
                    excluded_patients.add(pbar)

    patient_to_cancer: Dict[str, str] = dict(patient_type_from_qc)
    if _is_materialized_file(tcga_cdr_xlsx):
        try:
            import pandas as pd

            df = pd.read_excel(tcga_cdr_xlsx, usecols=["bcr_patient_barcode", "type"])
            for _, r in df.iterrows():
                pbar = str(r.get("bcr_patient_barcode") or "").strip()[:12]
                ctype = str(r.get("type") or "").strip().upper()
                if pbar and ctype and ctype != "NAN":
                    patient_to_cancer[pbar] = ctype
        except Exception:
            pass

    eligible_counts: Counter[str] = Counter()
    for pbar, ctype in patient_to_cancer.items():
        if pbar not in excluded_patients:
            eligible_counts[ctype] += 1

    pancan_denom = sum(eligible_counts.values())
    return patient_to_cancer, pancan_denom, dict(eligible_counts)


def _is_materialized_file(path: pathlib.Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with open(path, "rb") as fh:
        head = fh.read(40)
    return not head.startswith(b"version https://git-lfs.github.com/spec/")


def ensure_mc3_index(
    repo_root: pathlib.Path,
    mc3_maf_gz: Optional[str | pathlib.Path] = None,
    sqlite_path: Optional[str | pathlib.Path] = None,
    tcga_cdr_xlsx: Optional[str | pathlib.Path] = None,
    tcga_quality_tsv: Optional[str | pathlib.Path] = None,
) -> Mc3Index:
    """Return an indexed MC3 handle, building the SQLite cache on first run if needed."""
    maf_p = pathlib.Path(mc3_maf_gz) if mc3_maf_gz else repo_root / "mc3.v0.2.8.PUBLIC.maf.gz"
    if not maf_p.is_absolute():
        maf_p = repo_root / maf_p

    db_p = pathlib.Path(sqlite_path) if sqlite_path else repo_root / "data/references/mc3/mc3_index.sqlite"
    if not db_p.is_absolute():
        db_p = repo_root / db_p

    cdr_p = pathlib.Path(tcga_cdr_xlsx) if tcga_cdr_xlsx else repo_root / "TCGA-CDR-SupplementalTableS1.xlsx"
    if not cdr_p.is_absolute():
        cdr_p = repo_root / cdr_p

    qc_p = pathlib.Path(tcga_quality_tsv) if tcga_quality_tsv else repo_root / "merged_sample_quality_annotations.tsv"
    if not qc_p.is_absolute():
        qc_p = repo_root / qc_p

    # Check if SQLite cache already exists and matches source file size
    maf_exists = _is_materialized_file(maf_p)
    if db_p.exists() and db_p.stat().st_size > 1024:
        try:
            conn = sqlite3.connect(str(db_p))
            meta = dict(conn.execute("SELECT key, value FROM mc3_meta").fetchall())
            conn.close()
            cached_size = int(meta.get("mc3_size", -1))
            if not maf_exists or cached_size == maf_p.stat().st_size:
                return Mc3Index(
                    db_path=db_p,
                    available=True,
                    pancan_denominator=int(meta.get("pancan_denominator", 0)),
                    cancer_denominators=json.loads(meta.get("cancer_denominators_json", "{}")),
                    source_name=maf_p.name,
                )
        except Exception:
            pass

    if not maf_exists:
        _, pancan_d, cancer_ds = _compute_tcga_denominators(cdr_p, qc_p)
        return Mc3Index(
            db_path=None,
            available=False,
            pancan_denominator=pancan_d,
            cancer_denominators=cancer_ds,
            source_name=maf_p.name,
        )

    patient_to_cancer, pancan_denom, cancer_denoms = _compute_tcga_denominators(cdr_p, qc_p)

    # Stream mc3.v0.2.8.PUBLIC.maf.gz once and build compact SQLite variant recurrence index
    variant_patients: Dict[Tuple[str, int, str, str], set[str]] = defaultdict(set)
    variant_meta: Dict[Tuple[str, int, str, str], Tuple[str, str, str]] = {}
    observed_patients: set[str] = set()

    with gzip.open(maf_p, "rt", encoding="utf-8", errors="replace") as fh:
        header_line = ""
        for line in fh:
            if not line.startswith("#"):
                header_line = line.rstrip("\r\n")
                break
        cols = header_line.split("\t")
        idx_map = {c: i for i, c in enumerate(cols)}
        i_chr = idx_map["Chromosome"]
        i_pos = idx_map["Start_Position"]
        i_ref = idx_map["Reference_Allele"]
        i_alt = idx_map["Tumor_Seq_Allele2"]
        i_samp = idx_map["Tumor_Sample_Barcode"]
        i_gene = idx_map["Hugo_Symbol"]
        i_vclass = idx_map["Variant_Classification"]
        i_hgvsp = idx_map.get("HGVSp_Short", -1)

        for raw in fh:
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) <= i_vclass:
                continue
            chrom = normalize_chromosome(parts[i_chr])
            if chrom is None:
                continue
            try:
                pos = int(parts[i_pos])
            except ValueError:
                continue
            ref = parts[i_ref].upper()
            alt = parts[i_alt].upper()
            pbar = parts[i_samp][:12]
            observed_patients.add(pbar)
            key = (chrom, pos, ref, alt)
            variant_patients[key].add(pbar)
            if key not in variant_meta:
                hgvsp = parts[i_hgvsp] if i_hgvsp >= 0 and i_hgvsp < len(parts) else ""
                variant_meta[key] = (parts[i_gene], parts[i_vclass], hgvsp)

    if pancan_denom == 0:
        pancan_denom = len(observed_patients)

    db_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_p.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(str(tmp_db))
    conn.execute("CREATE TABLE mc3_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute(
        "CREATE TABLE mc3_variants ("
        "chrom TEXT NOT NULL, pos INTEGER NOT NULL, ref TEXT NOT NULL, alt TEXT NOT NULL, "
        "pancan_count INTEGER NOT NULL, cancer_counts_json TEXT NOT NULL, "
        "hugo_symbol TEXT, variant_classification TEXT, hgvsp_short TEXT, "
        "PRIMARY KEY (chrom, pos, ref, alt))"
    )

    batch = []
    for key, pset in variant_patients.items():
        c_cnts: Counter[str] = Counter()
        for pbar in pset:
            ct = patient_to_cancer.get(pbar)
            if ct:
                c_cnts[ct] += 1
        gene, vclass, hgvsp = variant_meta[key]
        batch.append(
            (key[0], key[1], key[2], key[3], len(pset), json.dumps(dict(c_cnts)), gene, vclass, hgvsp)
        )
        if len(batch) >= 50_000:
            conn.executemany("INSERT INTO mc3_variants VALUES (?,?,?,?,?,?,?,?,?)", batch)
            batch.clear()
    if batch:
        conn.executemany("INSERT INTO mc3_variants VALUES (?,?,?,?,?,?,?,?,?)", batch)

    conn.executemany(
        "INSERT INTO mc3_meta VALUES (?,?)",
        [
            ("mc3_size", str(maf_p.stat().st_size)),
            ("pancan_denominator", str(pancan_denom)),
            ("cancer_denominators_json", json.dumps(cancer_denoms)),
        ],
    )
    conn.commit()
    conn.close()
    if db_p.exists():
        db_p.unlink()
    tmp_db.replace(db_p)

    return Mc3Index(
        db_path=db_p,
        available=True,
        pancan_denominator=pancan_denom,
        cancer_denominators=cancer_denoms,
        source_name=maf_p.name,
    )
