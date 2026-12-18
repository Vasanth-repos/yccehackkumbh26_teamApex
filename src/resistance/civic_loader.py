"""CIViC curated drug resistance/sensitivity loader and hierarchical clone mapper."""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from src.preprocessing.normalization import normalize_chromosome
from src.schemas.clone_results import SubclonalCluster, VariantCCFRecord
from src.schemas.resistance_results import CivicEvidenceMatch, CloneResistanceProfile


@dataclass
class CivicReferenceIndex:
    """Indexed lookup across CIViC VCF coordinates, variants, profiles, and evidence."""

    coord_to_vids: Dict[Tuple[str, int, str, str], Set[int]]
    vid_to_profile_ids: Dict[int, Set[int]]
    gene_to_profile_ids: Dict[str, Set[int]]
    profile_id_to_gene: Dict[int, str]
    evidence_by_profile_id: Dict[int, List[Dict[str, Any]]]
    manifest: Dict[str, Any]


def load_civic_reference(
    repo_root: pathlib.Path,
    evidence_tsv: str = "01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv",
    variants_tsv: str = "01-Dec-2026-VariantSummaries.tsv",
    civic_vcf: str = "01-Dec-2026-civic_accepted.vcf",
) -> CivicReferenceIndex:
    """Parse CIViC VCF + VariantSummaries + AcceptedClinicalEvidenceSummaries."""
    ev_path = repo_root / evidence_tsv
    var_path = repo_root / variants_tsv
    vcf_path = repo_root / civic_vcf

    for p in (ev_path, var_path, vcf_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing CIViC dataset file: '{p}'.")

    # 1. Coordinate index from GRCh37 civic_accepted.vcf
    coord_to_vids: Dict[Tuple[str, int, str, str], Set[int]] = {}
    with open(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 5:
                continue
            chrom = normalize_chromosome(parts[0])
            if not chrom:
                continue
            try:
                pos = int(parts[1])
                vid = int(parts[2])
            except ValueError:
                continue
            ref = parts[3].strip().upper()
            for alt in parts[4].split(","):
                alt_u = alt.strip().upper()
                if alt_u and alt_u != ".":
                    coord_to_vids.setdefault((chrom, pos, ref, alt_u), set()).add(vid)

    # 2. Variant -> Single Molecular Profile & Gene mapping
    var_df = pd.read_csv(
        var_path,
        sep="\t",
        usecols=[
            "variant_id", "feature_name", "gene", "chromosome", "start",
            "reference_bases", "variant_bases", "single_variant_molecular_profile_id",
        ],
        low_memory=False,
    )
    vid_to_profile_ids: Dict[int, Set[int]] = {}
    gene_to_profile_ids: Dict[str, Set[int]] = {}
    profile_id_to_gene: Dict[int, str] = {}

    for _, row in var_df.iterrows():
        vid_raw = row["variant_id"]
        mp_raw = row["single_variant_molecular_profile_id"]
        gene_raw = row["gene"] if pd.notna(row["gene"]) else row["feature_name"]
        if pd.isna(vid_raw) or pd.isna(mp_raw):
            continue
        vid = int(vid_raw)
        mp_id = int(mp_raw)
        vid_to_profile_ids.setdefault(vid, set()).add(mp_id)
        if pd.notna(gene_raw):
            g_u = str(gene_raw).strip().upper()
            if "::" not in g_u and g_u:
                gene_to_profile_ids.setdefault(g_u, set()).add(mp_id)
                profile_id_to_gene[mp_id] = g_u

        # Also index direct SNV coordinates from VariantSummaries if present
        if pd.notna(row["chromosome"]) and pd.notna(row["start"]) and pd.notna(row["reference_bases"]) and pd.notna(row["variant_bases"]):
            ch = normalize_chromosome(str(row["chromosome"]))
            try:
                p_start = int(float(row["start"]))
            except (ValueError, TypeError):
                p_start = -1
            if ch and p_start > 0:
                ref_b = str(row["reference_bases"]).strip().upper()
                alt_b = str(row["variant_bases"]).strip().upper()
                if ref_b not in {"NONE", "NA", ""} and alt_b not in {"NONE", "NA", ""}:
                    coord_to_vids.setdefault((ch, p_start, ref_b, alt_b), set()).add(vid)

    # 3. Accepted Predictive Sensitivity / Resistance evidence items
    ev_df = pd.read_csv(ev_path, sep="\t", low_memory=False)
    ev_df = ev_df[
        (ev_df["evidence_type"] == "Predictive")
        & ev_df["therapies"].notna()
        & (~ev_df["is_flagged"].fillna(False).astype(bool))
    ]

    evidence_by_profile_id: Dict[int, List[Dict[str, Any]]] = {}
    level_rank = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    for _, row in ev_df.iterrows():
        mp_raw = row["molecular_profile_id"]
        if pd.isna(mp_raw):
            continue
        mp_id = int(mp_raw)
        mp_name = str(row.get("molecular_profile", "")).strip()
        # Infer gene prefix for multi-variant profiles if missing
        if mp_id not in profile_id_to_gene and mp_name:
            first_tok = mp_name.split()[0].strip().upper()
            if first_tok and "::" not in first_tok:
                profile_id_to_gene[mp_id] = first_tok
                gene_to_profile_ids.setdefault(first_tok, set()).add(mp_id)

        sig = str(row.get("significance", "")).strip()
        if not sig or sig in {"N/A", "Uncertain Significance"}:
            continue
        ev_lvl = str(row.get("evidence_level", "D")).strip()
        evidence_by_profile_id.setdefault(mp_id, []).append({
            "evidence_id": int(row["evidence_id"]),
            "molecular_profile": mp_name,
            "therapy_raw": str(row["therapies"]).strip(),
            "significance": sig,
            "evidence_direction": str(row.get("evidence_direction", "")).strip(),
            "evidence_level": ev_lvl,
            "level_order": level_rank.get(ev_lvl, 9),
            "disease": str(row.get("disease", "")).strip(),
            "rating": int(row["rating"]) if pd.notna(row.get("rating")) else None,
            "evidence_statement": str(row.get("evidence_statement", ""))[:450],
            "citation": str(row.get("citation", "")) if pd.notna(row.get("citation")) else None,
            "civic_url": str(row.get("evidence_civic_url", "")) if pd.notna(row.get("evidence_civic_url")) else None,
        })

    for mp_id in evidence_by_profile_id:
        evidence_by_profile_id[mp_id].sort(key=lambda d: (d["level_order"], -(d["rating"] or 0), d["evidence_id"]))

    manifest = {
        "civic_indexed_coordinates": len(coord_to_vids),
        "civic_indexed_profiles": len(evidence_by_profile_id),
        "civic_predictive_evidence_rows": int(len(ev_df)),
    }
    return CivicReferenceIndex(
        coord_to_vids=coord_to_vids,
        vid_to_profile_ids=vid_to_profile_ids,
        gene_to_profile_ids=gene_to_profile_ids,
        profile_id_to_gene=profile_id_to_gene,
        evidence_by_profile_id=evidence_by_profile_id,
        manifest=manifest,
    )


_TCGA_TO_CIVIC_DISEASE_TERMS: Dict[str, Tuple[str, ...]] = {
    "LUAD": ("lung", "non-small cell", "adenocarcinoma", "nsclc"),
    "LUSC": ("lung", "squamous", "non-small cell", "nsclc"),
    "BRCA": ("breast",),
    "SKCM": ("melanoma", "skin"),
    "COAD": ("colorectal", "colon", "bowel"),
    "READ": ("colorectal", "rectal", "colon"),
    "COADREAD": ("colorectal", "colon", "rectal"),
    "UCEC": ("endometrial", "uterine", "uterus"),
    "KIRC": ("kidney", "renal", "clear cell"),
    "KIRP": ("kidney", "renal", "papillary"),
    "LGG": ("glioma", "astrocytoma", "oligodendroglioma", "brain"),
    "GBM": ("glioblastoma", "glioma", "brain"),
    "OV": ("ovarian", "ovary", "fallopian"),
    "PRAD": ("prostate",),
    "PAAD": ("pancrea",),
    "BLCA": ("bladder", "urothelial"),
    "STAD": ("gastric", "stomach"),
    "LIHC": ("hepatocellular", "liver"),
    "HNSC": ("head and neck", "squamous"),
    "THCA": ("thyroid",),
}


def _matches_disease_context(disease_str: str, cancer_type: Optional[str]) -> bool:
    if not cancer_type or not disease_str:
        return False
    ct = cancer_type.strip().upper()
    if not ct or ct in {"OTHER", "UNKNOWN"}:
        return False
    d_low = disease_str.strip().lower()
    if ct.lower() in d_low:
        return True
    terms = _TCGA_TO_CIVIC_DISEASE_TERMS.get(ct, ())
    return any(t in d_low for t in terms)


_TRUNCATING_CLASSES = {
    "nonsense_mutation",
    "stop_gained",
    "frame_shift_del",
    "frame_shift_ins",
    "frameshift_variant",
    "splice_site",
    "splice_donor_variant",
    "splice_acceptor_variant",
}

_NON_SNV_EPIGENETIC_KEYWORDS = (
    "methylation",
    "underexpression",
    "overexpression",
    "expression",
    "amplification",
    "fusion",
    "rearrangement",
    "copy number",
    "biallelic inactivation",
    "wild type",
    "wildtype",
)

_SPECIFIC_VARIANT_TOKEN_RE = re.compile(
    r"(?:c\.\d|p\.[a-z]\d|\*|fs|del|ins|dup|[a-z]\d+[a-z*]|rs\d+)",
    re.IGNORECASE,
)


def is_molecular_profile_compatible(
    molecular_profile: str,
    vr: VariantCCFRecord,
    is_exact_coord: bool,
) -> bool:
    """Validate whether an observed somatic alteration matches a CIViC molecular profile.

    Prevents gene-name-only mismatches such as pairing a missense SNP with promoter
    methylation, underexpression, loss/deletion, composite OR profiles, or a different
    amino-acid variant (e.g. ATM F1025L / MSH2 Loss / MLH1 Methylation).
    """
    if is_exact_coord:
        return True
    mp = str(molecular_profile or "").strip()
    mp_l = mp.lower()
    if not mp_l:
        return False

    # Reject epigenetic / RNA expression / CNV / multi-alteration composite profiles
    if any(kw in mp_l for kw in _NON_SNV_EPIGENETIC_KEYWORDS):
        return False
    if " or " in mp_l or " and " in mp_l or " not " in mp_l:
        return False
    # Reject specific named variants that failed exact coordinate matching
    parts = mp.split()
    tail = " ".join(parts[1:]) if len(parts) > 1 else ""
    if tail and _SPECIFIC_VARIANT_TOKEN_RE.search(tail):
        return False

    vc = (vr.variant_classification or "").strip().lower()
    is_truncating = vc in _TRUNCATING_CLASSES
    if any(tok in mp_l for tok in ("loss-of-function", "loss", "truncating")):
        return is_truncating

    # Require truncating/nonsynonymous protein-coding classification for generic "<GENE> Mutation"
    return vc not in {"", "silent", "synonymous_variant", "synonymous"} and "mutation" in mp_l


def map_civic_evidence_to_clonal_tree(
    civic_index: CivicReferenceIndex,
    variant_ccfs: List[VariantCCFRecord],
    clones: List[SubclonalCluster],
    max_matches_per_variant: int = 8,
    cancer_type: Optional[str] = None,
    require_exact_variant_match: bool = True,
    require_disease_match: bool = True,
) -> Tuple[List[CivicEvidenceMatch], List[CloneResistanceProfile]]:
    """Match patient mutations against CIViC and project sensitivity/resistance onto Trunk vs Branches.

    Strictly distinguishes ``exact_variant_match`` from ``gene_level_caution``.
    """
    clone_lookup: Dict[str, SubclonalCluster] = {c.clone_id: c for c in clones}
    matches: List[CivicEvidenceMatch] = []
    seen_keys: Set[Tuple[str, int, str]] = set()

    for vr in variant_ccfs:
        # Parse chrom:pos:ref>alt from normalized_variant_id
        parts = vr.normalized_variant_id.split(":")
        exact_mp_ids: Set[int] = set()
        if len(parts) >= 4 and ">" in parts[3]:
            chrom = normalize_chromosome(parts[1]) or parts[1]
            try:
                pos = int(parts[2])
            except ValueError:
                pos = vr.start_position
            ref_a, alt_a = parts[3].split(">", 1)
            vids = civic_index.coord_to_vids.get((chrom, pos, ref_a.upper(), alt_a.upper()), set())
            for vid in vids:
                exact_mp_ids.update(civic_index.vid_to_profile_ids.get(vid, set()))

        gene_u = vr.gene_symbol.strip().upper() if vr.gene_symbol else None
        gene_mp_ids: Set[int] = set()
        if gene_u and gene_u in civic_index.gene_to_profile_ids:
            gene_mp_ids = set(civic_index.gene_to_profile_ids[gene_u]) - exact_mp_ids

        cl_obj = clone_lookup.get(vr.assigned_clone_id or "")
        is_trunk = cl_obj.is_trunk if cl_obj else None
        cl_ccf = cl_obj.mean_ccf if cl_obj else vr.ccf_point_estimate

        def _collect(mp_ids: Set[int], fidelity: str, limit: int) -> None:
            is_exact = fidelity == "exact_variant_match"
            cands: List[Tuple[int, Dict[str, Any]]] = []
            for mp_id in sorted(mp_ids):
                for ev in civic_index.evidence_by_profile_id.get(mp_id, []):
                    if not is_molecular_profile_compatible(ev["molecular_profile"], vr, is_exact_coord=is_exact):
                        continue
                    if require_disease_match and not _matches_disease_context(ev["disease"], cancer_type):
                        continue
                    cands.append((mp_id, ev))
            cands.sort(
                key=lambda t: (
                    0 if _matches_disease_context(t[1]["disease"], cancer_type) else 1,
                    t[1]["level_order"],
                    -(t[1]["rating"] or 0),
                    t[1]["evidence_id"],
                )
            )
            # Track sensitivity & resistance quotas separately so abundant sensitivity rows never crowd out resistance!
            added_sens = 0
            added_res = 0
            for _, ev in cands:
                if ev["evidence_direction"] != "Supports":
                    continue
                sig_l = ev["significance"].lower()
                is_res_sig = ("resist" in sig_l) or ("reduced sensitivity" in sig_l)
                if is_res_sig and added_res >= limit:
                    continue
                if (not is_res_sig) and added_sens >= limit:
                    continue
                d_match = _matches_disease_context(ev["disease"], cancer_type)
                for th in [t.strip() for t in ev["therapy_raw"].split(",") if t.strip()]:
                    dedup = (vr.normalized_variant_id, ev["evidence_id"], th.upper())
                    if dedup in seen_keys:
                        continue
                    seen_keys.add(dedup)
                    matches.append(
                        CivicEvidenceMatch(
                            evidence_id=ev["evidence_id"],
                            molecular_profile=ev["molecular_profile"],
                            gene_symbol=gene_u or civic_index.profile_id_to_gene.get(_, ""),
                            matched_variant_id=vr.normalized_variant_id,
                            assigned_clone_id=vr.assigned_clone_id,
                            is_trunk=is_trunk,
                            clone_ccf=cl_ccf,
                            match_fidelity=fidelity,
                            therapy_name=th,
                            significance=ev["significance"],
                            evidence_direction=ev["evidence_direction"],
                            evidence_level=ev["evidence_level"],
                            disease=ev["disease"],
                            rating=ev["rating"],
                            evidence_statement=ev["evidence_statement"],
                            citation=ev["citation"],
                            civic_url=ev["civic_url"],
                            disease_context_match=d_match,
                            has_conflicting_evidence=False,
                        )
                    )
                    if is_res_sig:
                        added_res += 1
                    else:
                        added_sens += 1
                    if added_sens >= limit and added_res >= limit:
                        return

        if exact_mp_ids:
            _collect(exact_mp_ids, "exact_variant_match", max_matches_per_variant)
        if gene_mp_ids and not require_exact_variant_match:
            _collect(gene_mp_ids, "gene_level_caution", max_matches_per_variant)

    # Flag conflicting sensitivity vs resistance assertions for the same gene + therapy
    by_gene_therapy: Dict[Tuple[str, str], Set[str]] = {}
    for m in matches:
        sl = m.significance.lower()
        pol = "res" if ("resist" in sl or "reduced sensitivity" in sl) else ("sens" if ("sensitiv" in sl or "response" in sl) else "other")
        if pol != "other":
            by_gene_therapy.setdefault((m.gene_symbol.upper(), m.therapy_name.upper()), set()).add(pol)
    for m in matches:
        pols = by_gene_therapy.get((m.gene_symbol.upper(), m.therapy_name.upper()), set())
        if "res" in pols and "sens" in pols:
            m.has_conflicting_evidence = True

    # Summarize per-clone sensitivity vs resistance profiles
    profiles: List[CloneResistanceProfile] = []
    for cl in clones:
        cl_matches = [m for m in matches if m.assigned_clone_id == cl.clone_id]
        sens = sorted({
            m.therapy_name for m in cl_matches
            if "sensitiv" in m.significance.lower() or "response" in m.significance.lower()
        })
        res = sorted({
            m.therapy_name for m in cl_matches
            if "resist" in m.significance.lower() or "reduced sensitivity" in m.significance.lower()
        })
        exact_n = sum(1 for m in cl_matches if m.match_fidelity == "exact_variant_match")
        gene_n = sum(1 for m in cl_matches if m.match_fidelity == "gene_level_caution")
        if res:
            risk = (
                f"Clone {cl.clone_id} ({'TRUNK' if cl.is_trunk else 'BRANCH'}, CCF={cl.mean_ccf:.2f}) harbors "
                f"{len(res)} resistance-associated drug interaction(s): {', '.join(res[:5])}."
            )
        elif sens:
            risk = (
                f"Clone {cl.clone_id} ({'TRUNK' if cl.is_trunk else 'BRANCH'}, CCF={cl.mean_ccf:.2f}) carries "
                f"{len(sens)} sensitivity-linked drug association(s) with no explicit CIViC resistance detected."
            )
        else:
            risk = f"No direct CIViC therapeutic sensitivity or resistance matches on {cl.clone_id}."
        profiles.append(
            CloneResistanceProfile(
                clone_id=cl.clone_id,
                is_trunk=cl.is_trunk,
                mean_ccf=cl.mean_ccf,
                genes=list(cl.genes),
                sensitivity_therapies=sens[:20],
                resistance_therapies=res[:20],
                exact_matches_count=exact_n,
                gene_caution_matches_count=gene_n,
                risk_summary=risk,
            )
        )

    return matches, profiles
