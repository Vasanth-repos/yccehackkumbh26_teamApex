"""Clonal-tree-aware drug scoring and rotational therapy evolutionary dynamics predictor."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.resistance.gdsc_model import GDSC_PATHWAY_TO_REACTOME_HINTS
from src.schemas.clone_results import SubclonalCluster
from src.schemas.resistance_results import (
    CivicEvidenceMatch,
    DrugSensitivityPrediction,
    RotationalTherapyPlan,
    TherapyTrajectoryPoint,
)

_EVIDENCE_WEIGHT = {"A": 1.0, "B": 0.85, "C": 0.70, "D": 0.55, "E": 0.40}


def _normalize_drug_token(name: str) -> str:
    return "".join(ch for ch in name.upper() if ch.isalnum())


def score_drugs_against_tree_and_pathways(
    gdsc_preds_df: pd.DataFrame,
    clones: List[SubclonalCluster],
    civic_matches: List[CivicEvidenceMatch],
    module2_dict: Optional[Dict[str, Any]],
) -> List[DrugSensitivityPrediction]:
    """Combine GDSC ML predictions, Module 2 pathway alignment, and CIViC clonal tree hits."""
    trunk_genes: Set[str] = set()
    branch_genes: Set[str] = set()
    all_mut_genes: Set[str] = set()
    for cl in clones:
        gs = {g.upper() for g in cl.genes}
        all_mut_genes |= gs
        if cl.is_trunk:
            trunk_genes |= gs
        else:
            branch_genes |= gs

    # Extract Module 2 top prioritized Reactome pathway names & weights
    m2_pw_scores: List[Tuple[str, float]] = []
    if module2_dict:
        for pw in (module2_dict.get("ranked_pathways") or [])[:15]:
            pname = str(pw.get("pathway_name", "")).lower()
            z_val = float((pw.get("network_evidence") or {}).get("normalized_enrichment_z") or 0.0)
            q_val = (pw.get("network_evidence") or {}).get("fdr_q_value")
            w = 1.0 if (q_val is not None and q_val <= 0.05) else (0.6 if z_val >= 2.0 else 0.3)
            m2_pw_scores.append((pname, w))

    # Index CIViC hits by normalized therapy token
    civic_sens_by_drug: Dict[str, List[CivicEvidenceMatch]] = {}
    civic_res_by_drug: Dict[str, List[CivicEvidenceMatch]] = {}
    for m in civic_matches:
        tok = _normalize_drug_token(m.therapy_name)
        if not tok:
            continue
        sig_l = m.significance.lower()
        if "resist" in sig_l or "reduced sensitivity" in sig_l:
            civic_res_by_drug.setdefault(tok, []).append(m)
        elif "sensitiv" in sig_l or "response" in sig_l:
            civic_sens_by_drug.setdefault(tok, []).append(m)

    preds: List[DrugSensitivityPrediction] = []
    for _, row in gdsc_preds_df.iterrows():
        did = int(row["DRUG_ID"])
        dname = str(row["DRUG_NAME"]).strip()
        dtok = _normalize_drug_token(dname)
        pw_name = str(row["TARGET_PATHWAY"]).strip()
        raw_targets = str(row.get("TARGET", "") or "")
        t_genes = sorted({g.strip().upper() for g in raw_targets.replace(";", ",").split(",") if g.strip() and g.strip().lower() != "nan"})
        t_set = set(t_genes)

        # Pathway alignment with Module 2 Reactome discoveries
        hints = GDSC_PATHWAY_TO_REACTOME_HINTS.get(pw_name, (pw_name.lower().split()[0],))
        pw_align = 0.0
        for pname, pw_w in m2_pw_scores:
            if any(h in pname for h in hints):
                pw_align = max(pw_align, pw_w)

        # Target overlap with Trunk MRCA vs Subclonal Branch
        trunk_overlap = len(t_set & trunk_genes)
        branch_overlap = len(t_set & branch_genes)
        trunk_vuln = 1.0 if trunk_overlap > 0 else (0.5 * pw_align if pw_align > 0 else 0.0)

        # Match CIViC sensitivity/resistance annotations by exact or substring token
        sens_hits: List[CivicEvidenceMatch] = list(civic_sens_by_drug.get(dtok, []))
        res_hits: List[CivicEvidenceMatch] = list(civic_res_by_drug.get(dtok, []))
        # Also catch alias overlap like EGFR/PARP drugs when gene/drug prefix aligns
        for k, vals in civic_sens_by_drug.items():
            if k != dtok and len(k) >= 5 and (k in dtok or dtok in k):
                sens_hits.extend(vals)
        for k, vals in civic_res_by_drug.items():
            if k != dtok and len(k) >= 5 and (k in dtok or dtok in k):
                res_hits.extend(vals)

        sens_bonus = 0.0
        sens_labels: List[str] = []
        for sh in sens_hits:
            fid_w = 1.0 if sh.match_fidelity == "exact_variant_match" else 0.55
            ev_w = _EVIDENCE_WEIGHT.get(sh.evidence_level, 0.5)
            ccf_w = float(sh.clone_ccf or 0.5)
            sens_bonus = max(sens_bonus, fid_w * ev_w * ccf_w)
            sens_labels.append(f"{sh.gene_symbol}({sh.assigned_clone_id or 'NA'}, Lvl-{sh.evidence_level}, {sh.match_fidelity})")

        res_risk = 0.0
        res_labels: List[str] = []
        for rh in res_hits:
            fid_w = 1.0 if rh.match_fidelity == "exact_variant_match" else 0.65
            ev_w = _EVIDENCE_WEIGHT.get(rh.evidence_level, 0.6)
            res_risk = max(res_risk, fid_w * ev_w)
            res_labels.append(f"{rh.gene_symbol}({rh.assigned_clone_id or 'NA'}, Lvl-{rh.evidence_level}, {rh.match_fidelity})")

        pred_ic50 = float(row["PRED_LN_IC50"])
        pred_z = float(row["PRED_Z_SCORE"])
        pred_prob = float(row["PRED_SENS_PROB"])

        # Composite monotherapy score combining GDSC ML response + pathway alignment + trunk targeting + CIViC
        comp = (
            (-pred_z) * 0.45
            + pred_prob * 1.25
            + pw_align * 0.70
            + trunk_vuln * 0.65
            + sens_bonus * 0.90
            + (0.20 if branch_overlap > 0 else 0.0)
            - res_risk * 1.40
        )

        preds.append(
            DrugSensitivityPrediction(
                drug_id=did,
                drug_name=dname,
                target_genes=t_genes,
                target_pathway=pw_name,
                predicted_ln_ic50=round(pred_ic50, 4),
                predicted_z_score=round(pred_z, 4),
                predicted_sensitive_prob=round(pred_prob, 4),
                pathway_alignment_score=round(pw_align, 4),
                trunk_vulnerability_score=round(trunk_vuln, 4),
                branch_escape_risk=round(res_risk, 4),
                civic_sensitivity_hits=sorted(set(sens_labels))[:6],
                civic_resistance_hits=sorted(set(res_labels))[:6],
                composite_monotherapy_score=round(comp, 4),
            )
        )

    preds.sort(key=lambda d: (-d.composite_monotherapy_score, d.predicted_z_score, d.drug_name))
    return preds


def _clone_effective_kill(
    clone: SubclonalCluster,
    drug: DrugSensitivityPrediction,
    civic_matches: List[CivicEvidenceMatch],
    sim_cfg: Dict[str, Any],
) -> Tuple[float, bool]:
    """Compute clone-specific per-cycle suppression rate and whether clone is CIViC-resistant."""
    kill_scale = float(sim_cfg.get("sensitivity_kill_scale", 0.36))
    pw_bonus_w = float(sim_cfg.get("pathway_align_bonus", 0.14))
    trunk_w = float(sim_cfg.get("trunk_target_bonus", 0.18))
    branch_w = float(sim_cfg.get("branch_target_bonus", 0.12))
    res_boost = float(sim_cfg.get("resistance_escape_boost", 0.45))

    dtok = _normalize_drug_token(drug.drug_name)
    clone_genes = {g.upper() for g in clone.genes}
    target_set = set(drug.target_genes)

    # Base sensitivity from GDSC ML prediction (-pred_z mapped safely)
    base_kill = kill_scale * max(0.05, min(1.5, (-drug.predicted_z_score + 0.55) * 0.55 + drug.predicted_sensitive_prob * 0.65))
    base_kill *= 1.0 + pw_bonus_w * drug.pathway_alignment_score

    if clone_genes & target_set:
        base_kill += trunk_w if clone.is_trunk else branch_w

    # Check CIViC sensitivity/resistance explicitly on THIS clone
    is_resistant = False
    res_block_factor = 1.0
    for m in civic_matches:
        if m.assigned_clone_id != clone.clone_id:
            continue
        mtok = _normalize_drug_token(m.therapy_name)
        if not (mtok == dtok or (len(mtok) >= 5 and (mtok in dtok or dtok in mtok))):
            continue
        fid_w = 1.0 if m.match_fidelity == "exact_variant_match" else 0.70
        ev_w = _EVIDENCE_WEIGHT.get(m.evidence_level, 0.6)
        sig_l = m.significance.lower()
        if "resist" in sig_l or "reduced sensitivity" in sig_l:
            is_resistant = True
            # True biological resistance blocks drug efficacy on that clone so net growth remains positive
            block = min(0.92, 0.85 * fid_w * ev_w + 0.10)
            res_block_factor = min(res_block_factor, 1.0 - block)
        elif "sensitiv" in sig_l or "response" in sig_l:
            base_kill += 0.18 * fid_w * ev_w

    if is_resistant:
        base_kill = min(0.08, base_kill * res_block_factor)

    return max(0.0, base_kill), is_resistant


def _simulate_schedule(
    schedule_drugs: List[DrugSensitivityPrediction],
    clones: List[SubclonalCluster],
    civic_matches: List[CivicEvidenceMatch],
    sim_cfg: Dict[str, Any],
    switch_interval: Optional[int],
) -> Tuple[List[TherapyTrajectoryPoint], float, int]:
    """Simulate hierarchical clonal populations over N therapy cycles."""
    n_cycles = int(sim_cfg.get("n_cycles", 12))
    r0 = float(sim_cfg.get("base_growth_rate", 0.18))

    # Normalize starting cell fractions cleanly from Module 3 clones (Trunk -> residual/subclonal branches)
    if not clones:
        return [], 1.0, 0

    # Partition total tumor cells: subclonal leaves carry CCF_k; residual parental trunk carries (CCF_trunk - sum(children))
    sum_sub = sum(c.mean_ccf for c in clones if not c.is_trunk)
    pop: Dict[str, float] = {}
    for c in clones:
        if c.is_trunk:
            pop[c.clone_id] = max(0.15, float(c.mean_ccf) - min(float(c.mean_ccf) * 0.85, sum_sub))
        else:
            pop[c.clone_id] = max(0.02, float(c.mean_ccf))
    init_tot = sum(pop.values())
    for cid in pop:
        pop[cid] /= init_tot

    trajectory: List[TherapyTrajectoryPoint] = [
        TherapyTrajectoryPoint(
            cycle=0,
            active_drug="Baseline (Pre-Therapy)",
            total_relative_burden=1.0,
            clone_fractions={k: round(v, 4) for k, v in pop.items()},
        )
    ]

    relapse_free = 0
    rebounded = False
    for cyc in range(1, n_cycles + 1):
        if len(schedule_drugs) == 1 or not switch_interval:
            drug = schedule_drugs[0]
        else:
            block = (cyc - 1) // int(switch_interval)
            drug = schedule_drugs[block % len(schedule_drugs)]

        cur_tot = sum(pop.values())
        next_pop: Dict[str, float] = {}
        for c in clones:
            kill, _ = _clone_effective_kill(c, drug, civic_matches, sim_cfg)
            net_rate = r0 * (1.0 - 0.35 * min(2.0, cur_tot)) - kill
            val = pop[c.clone_id] * math.exp(max(-1.5, min(0.8, net_rate)))
            next_pop[c.clone_id] = min(2.5, max(1e-5, val))
        pop = next_pop
        tot_after = sum(pop.values())
        if not rebounded and tot_after <= 0.85:
            relapse_free += 1
        elif tot_after > 1.05:
            rebounded = True

        trajectory.append(
            TherapyTrajectoryPoint(
                cycle=cyc,
                active_drug=drug.drug_name,
                total_relative_burden=round(tot_after, 4),
                clone_fractions={k: round(v, 4) for k, v in pop.items()},
            )
        )

    final_burden = trajectory[-1].total_relative_burden
    return trajectory, final_burden, relapse_free


def predict_rotational_therapies(
    drug_preds: List[DrugSensitivityPrediction],
    clones: List[SubclonalCluster],
    civic_matches: List[CivicEvidenceMatch],
    sim_cfg: Dict[str, Any],
) -> Tuple[Optional[RotationalTherapyPlan], List[RotationalTherapyPlan]]:
    """Compare single-agent monotherapy baseline against adaptive rotational drug pairs."""
    if not drug_preds or not clones:
        return None, []

    pool_k = min(len(drug_preds), int(sim_cfg.get("top_drugs_pool", 25)))
    pool = drug_preds[:pool_k]
    switch_int = int(sim_cfg.get("rotation_switch_interval", 2))
    top_n = int(sim_cfg.get("top_schedules_return", 8))

    has_exact_civic = any(m.match_fidelity == "exact_variant_match" for m in civic_matches)
    has_gene_civic = any(m.match_fidelity == "gene_level_caution" for m in civic_matches)

    # Identify baseline monotherapy comparator:
    # Prefer a truncal/CIViC-sensitized therapy whose subclonal branch actually has CIViC resistance
    # (so evolutionary escape is demonstrated), otherwise top predicted monotherapy agent (pool[0]).
    resisted_monos = [
        d for d in drug_preds
        if d.branch_escape_risk > 0.0
        and any(_clone_effective_kill(c, d, civic_matches, sim_cfg)[1] for c in clones if not c.is_trunk)
        and (d.civic_sensitivity_hits or d.trunk_vulnerability_score > 0.0)
    ]
    if not resisted_monos:
        resisted_monos = [
            d for d in drug_preds
            if any(_clone_effective_kill(c, d, civic_matches, sim_cfg)[1] for c in clones)
            and (d.civic_sensitivity_hits or d.trunk_vulnerability_score > 0.0)
        ]
    best_mono_drug = resisted_monos[0] if resisted_monos else pool[0]
    mono_traj, mono_final, mono_rfs = _simulate_schedule(
        [best_mono_drug], clones, civic_matches, sim_cfg, switch_interval=None
    )

    mono_plan = RotationalTherapyPlan(
        rank=0,
        plan_id="MONOTHERAPY_BASELINE",
        strategy_type="monotherapy",
        drugs=[best_mono_drug.drug_name],
        target_pathways=[best_mono_drug.target_pathway],
        switch_interval_cycles=None,
        initial_burden=1.0,
        final_relative_burden=round(mono_final, 4),
        monotherapy_comparator_final_burden=round(mono_final, 4),
        relative_burden_reduction_vs_mono=0.0,
        resistant_branch_control_gain=0.0,
        relapse_free_cycles_projected=mono_rfs,
        cross_resistance_risk="high" if best_mono_drug.branch_escape_risk >= 0.4 else "low",
        evidence_backing_summary=(
            f"Single-agent comparator: {best_mono_drug.drug_name} ({best_mono_drug.target_pathway}; "
            f"GDSC pred Z={best_mono_drug.predicted_z_score:+.2f}, LN_IC50={best_mono_drug.predicted_ln_ic50:.2f}"
            + ("; faces subclonal CIViC resistance escape" if best_mono_drug.branch_escape_risk > 0 else "")
            + ")."
        ),
        prediction_confidence="research_supported" if has_exact_civic else ("exploratory_gene_level" if has_gene_civic else "conditional"),
        trajectory=mono_traj,
        limitations=[
            "Constant single-agent pressure can select for pre-existing resistant or bypass subclones."
        ],
    )

    # Evaluate rotational alternating pairs (Drug A <-> Drug B) prioritizing orthogonal pathways
    mono_branch_max = max(
        (v for k, v in mono_traj[-1].clone_fractions.items() if k != clones[0].clone_id),
        default=0.0,
    )

    rot_candidates: List[RotationalTherapyPlan] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    # Include both overall top drugs and best_mono_drug in primary candidates
    primary_pool = list({d.drug_id: d for d in ([best_mono_drug] + pool[:10])}.values())
    secondary_pool = pool[:pool_k]

    for d1 in primary_pool:
        for d2 in secondary_pool:
            if d1.drug_id == d2.drug_id:
                continue
            pair_key = tuple(sorted((d1.drug_name, d2.drug_name)))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            # Avoid identical target pathways unless both are uniquely strong CIViC hits
            same_pw = d1.target_pathway == d2.target_pathway
            traj, fin_burden, rfs = _simulate_schedule(
                [d1, d2], clones, civic_matches, sim_cfg, switch_interval=switch_int
            )

            # Cross-resistance check across clones
            res_both = 0
            for cl in clones:
                _, r1 = _clone_effective_kill(cl, d1, civic_matches, sim_cfg)
                _, r2 = _clone_effective_kill(cl, d2, civic_matches, sim_cfg)
                if r1 and r2:
                    res_both += 1
            if res_both > 0:
                cr_risk = "high"
            elif same_pw or d1.branch_escape_risk >= 0.40 or d2.branch_escape_risk >= 0.40:
                cr_risk = "moderate"
            else:
                cr_risk = "low"

            rel_red = (mono_final - fin_burden) / max(1e-6, mono_final)
            rot_branch_max = max(
                (v for k, v in traj[-1].clone_fractions.items() if k != clones[0].clone_id),
                default=0.0,
            )
            branch_gain = mono_branch_max - rot_branch_max

            # Penalize same-pathway pairs and shared-resistance pairs cleanly in ranking
            penalized_burden = fin_burden + (0.08 if same_pw else 0.0) + (0.25 if res_both > 0 else 0.0)

            conf = (
                "research_supported"
                if (has_exact_civic and cr_risk == "low")
                else ("exploratory_gene_level" if has_gene_civic else "conditional")
            )
            rot_candidates.append(
                RotationalTherapyPlan(
                    rank=0,
                    plan_id=f"ROT_{d1.drug_name}_TO_{d2.drug_name}",
                    strategy_type="rotational_alternating",
                    drugs=[d1.drug_name, d2.drug_name],
                    target_pathways=[d1.target_pathway, d2.target_pathway],
                    switch_interval_cycles=switch_int,
                    initial_burden=1.0,
                    final_relative_burden=round(fin_burden, 4),
                    monotherapy_comparator_final_burden=round(mono_final, 4),
                    relative_burden_reduction_vs_mono=round(rel_red, 4),
                    resistant_branch_control_gain=round(branch_gain, 4),
                    relapse_free_cycles_projected=rfs,
                    cross_resistance_risk=cr_risk,
                    evidence_backing_summary=(
                        f"{d1.drug_name} ({d1.target_pathway}, Z={d1.predicted_z_score:+.2f}) <-> "
                        f"{d2.drug_name} ({d2.target_pathway}, Z={d2.predicted_z_score:+.2f}); "
                        f"orthogonal pathways={'Yes' if not same_pw else 'No'}."
                    ),
                    prediction_confidence=conf,
                    trajectory=traj,
                    limitations=[
                        "Relative simulation derived from preclinical GDSC IC50 predictions and retrospective CIViC entries.",
                        "Does not model clinical pharmacokinetics, overlapping drug toxicities, or dosing schedules.",
                    ],
                )
            )
            rot_candidates[-1].__dict__["_sort_key"] = (round(penalized_burden, 5), -rfs, d1.drug_name, d2.drug_name)

    rot_candidates.sort(key=lambda p: p.__dict__.pop("_sort_key"))
    top_rot = rot_candidates[:top_n]
    for rk, plan in enumerate(top_rot, start=1):
        plan.rank = rk

    return mono_plan, top_rot
