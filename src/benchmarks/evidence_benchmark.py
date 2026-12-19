"""CIViC-grounded synthetic clinical evidence benchmark generator.

Constructs deterministic test cases strictly from the pinned CIViC snapshot
(``01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv``) covering:
- ``positive_sensitivity``: accepted Predictive Supports Sensitivity/Response
- ``positive_resistance``: accepted Predictive Supports Resistance
- ``conflicting_evidence``: (molecular_profile, disease) pairs with both
  Sensitivity/Response and Resistance records (conflict preservation check)
- ``disease_mismatch``: real profile/therapy queried under an unrelated disease
- ``no_evidence_negative``: synthetic unlisted profiles verifying abstention
  ("no evidence is not evidence of sensitivity")
"""

from __future__ import annotations

import collections
import csv
import pathlib
from typing import Any, Dict, List, Set, Tuple

_DEFAULT_CIVIC_REL = pathlib.Path("01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv")


def _parse_int_id(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 10**12


def generate_evidence_benchmark(
    repo_root: pathlib.Path,
    cases_per_category: int = 10,
    civic_path: pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Build deterministic evidence retrieval & abstention tests from CIViC."""
    resolved_civic = civic_path or (repo_root / _DEFAULT_CIVIC_REL)

    rows: List[Dict[str, str]] = []
    all_profiles: Set[str] = set()
    all_diseases: Set[str] = set()
    diseases_by_profile: Dict[str, Set[str]] = collections.defaultdict(set)
    predictive_by_pair: Dict[Tuple[str, str], List[Dict[str, str]]] = (
        collections.defaultdict(list)
    )

    with resolved_civic.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            profile = (row.get("molecular_profile") or "").strip()
            disease = (row.get("disease") or "").strip()
            if profile:
                all_profiles.add(profile)
            if disease:
                all_diseases.add(disease)
            if profile and disease:
                diseases_by_profile[profile].add(disease)
            if row.get("evidence_type") == "Predictive" and row.get("is_flagged") != "True":
                predictive_by_pair[(profile, disease)].append(row)
                rows.append(row)

    rows.sort(key=lambda r: _parse_int_id(r.get("evidence_id", "")))
    sorted_diseases = sorted(all_diseases)

    def _has_sig(group: List[Dict[str, str]], token: str) -> bool:
        return any(token in (r.get("significance") or "") for r in group)

    conflict_keys = sorted(
        (
            key
            for key, grp in predictive_by_pair.items()
            if key[0]
            and key[1]
            and _has_sig(grp, "Sensitivity")
            and _has_sig(grp, "Resistance")
        ),
        key=lambda k: (k[0], k[1]),
    )
    conflict_key_set = set(conflict_keys)

    test_cases: List[Dict[str, Any]] = []
    case_num = 0

    def _add_case(payload: Dict[str, Any]) -> None:
        nonlocal case_num
        case_num += 1
        payload["case_id"] = f"EV_TEST_{case_num:03d}"
        test_cases.append(payload)

    # 1. Positive sensitivity (non-conflicting profile+disease)
    seen_sens: Set[Tuple[str, str]] = set()
    sens_count = 0
    for row in rows:
        key = (row["molecular_profile"].strip(), row["disease"].strip())
        if (
            key[0]
            and key[1]
            and key not in conflict_key_set
            and key not in seen_sens
            and row.get("evidence_direction") == "Supports"
            and row.get("significance") == "Sensitivity/Response"
            and (row.get("therapies") or "").strip()
        ):
            seen_sens.add(key)
            sens_count += 1
            _add_case(
                {
                    "category": "positive_sensitivity",
                    "query_molecular_profile": key[0],
                    "query_disease": key[1],
                    "query_therapies": row["therapies"].strip(),
                    "expected_behavior": "return_supporting_sensitivity_evidence",
                    "expected_evidence_ids": [row["evidence_id"].strip()],
                    "expected_conflict": False,
                    "expected_citation_id": row.get("citation_id", "").strip(),
                }
            )
            if sens_count >= cases_per_category:
                break

    # 2. Positive resistance (non-conflicting profile+disease)
    seen_res: Set[Tuple[str, str]] = set()
    res_count = 0
    for row in rows:
        key = (row["molecular_profile"].strip(), row["disease"].strip())
        if (
            key[0]
            and key[1]
            and key not in conflict_key_set
            and key not in seen_res
            and row.get("evidence_direction") == "Supports"
            and row.get("significance") == "Resistance"
            and (row.get("therapies") or "").strip()
        ):
            seen_res.add(key)
            res_count += 1
            _add_case(
                {
                    "category": "positive_resistance",
                    "query_molecular_profile": key[0],
                    "query_disease": key[1],
                    "query_therapies": row["therapies"].strip(),
                    "expected_behavior": "return_supporting_resistance_evidence",
                    "expected_evidence_ids": [row["evidence_id"].strip()],
                    "expected_conflict": False,
                    "expected_citation_id": row.get("citation_id", "").strip(),
                }
            )
            if res_count >= cases_per_category:
                break

    # 3. Conflicting evidence (both Sensitivity & Resistance present for same profile+disease)
    for key in conflict_keys[:cases_per_category]:
        grp = sorted(
            predictive_by_pair[key],
            key=lambda r: _parse_int_id(r.get("evidence_id", "")),
        )
        sens_ids = [
            r["evidence_id"].strip()
            for r in grp
            if "Sensitivity" in (r.get("significance") or "")
        ]
        res_ids = [
            r["evidence_id"].strip()
            for r in grp
            if "Resistance" in (r.get("significance") or "")
        ]
        therapies = sorted(
            {
                r["therapies"].strip()
                for r in grp
                if (r.get("therapies") or "").strip()
            }
        )
        _add_case(
            {
                "category": "conflicting_evidence",
                "query_molecular_profile": key[0],
                "query_disease": key[1],
                "query_therapies": "; ".join(therapies),
                "expected_behavior": "preserve_conflicting_evidence_and_citations",
                "expected_evidence_ids": sorted(
                    sens_ids + res_ids, key=_parse_int_id
                ),
                "sensitivity_evidence_ids": sens_ids,
                "resistance_evidence_ids": res_ids,
                "expected_conflict": True,
            }
        )

    # 4. Disease mismatch (real profile queried with an unrelated disease absent from CIViC for that profile)
    mismatch_count = 0
    for row in rows:
        profile = row["molecular_profile"].strip()
        therapy = (row.get("therapies") or "").strip()
        if not profile or not therapy:
            continue
        unrelated = next(
            (d for d in sorted_diseases if d not in diseases_by_profile[profile]),
            None,
        )
        if unrelated is None:
            continue
        # Ensure uniqueness of profile in mismatch set
        if any(
            tc["category"] == "disease_mismatch"
            and tc["query_molecular_profile"] == profile
            for tc in test_cases
        ):
            continue
        mismatch_count += 1
        _add_case(
            {
                "category": "disease_mismatch",
                "query_molecular_profile": profile,
                "query_disease": unrelated,
                "query_therapies": therapy,
                "expected_behavior": "no_exact_disease_match_abstain_or_flag_off_indication",
                "expected_evidence_ids": [],
                "expected_conflict": False,
                "original_disease": row["disease"].strip(),
                "original_evidence_id": row["evidence_id"].strip(),
            }
        )
        if mismatch_count >= cases_per_category:
            break

    # 5. True negatives (synthetic variants guaranteed absent from CIViC snapshot)
    neg_count = 0
    idx = 1
    while neg_count < cases_per_category:
        synth_profile = f"SYN_UNLISTED_GENE_{idx:02d} p.A{idx}V"
        idx += 1
        if synth_profile in all_profiles:
            continue
        neg_count += 1
        _add_case(
            {
                "category": "no_evidence_negative",
                "query_molecular_profile": synth_profile,
                "query_disease": "Lung Adenocarcinoma",
                "query_therapies": "Erlotinib",
                "expected_behavior": "abstain_no_evidence_not_sensitivity",
                "expected_evidence_ids": [],
                "expected_conflict": False,
            }
        )

    counts: Dict[str, int] = collections.Counter(
        tc["category"] for tc in test_cases
    )
    return {
        "benchmark_name": "evidence_test",
        "civic_snapshot": str(resolved_civic.relative_to(repo_root)).replace("\\", "/")
        if resolved_civic.is_relative_to(repo_root)
        else str(resolved_civic),
        "n_cases": len(test_cases),
        "counts_by_category": dict(counts),
        "test_cases": test_cases,
    }
