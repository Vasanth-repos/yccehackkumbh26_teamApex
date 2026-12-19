"""Output contract and downstream feature schemas for MED-03 Module 4."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class CivicEvidenceMatch:
    """Curated CIViC evidence record anchored to a patient mutation & clonal tree node."""

    evidence_id: int
    molecular_profile: str
    gene_symbol: str
    matched_variant_id: str
    assigned_clone_id: Optional[str]
    is_trunk: Optional[bool]
    clone_ccf: Optional[float]
    match_fidelity: str            # "exact_variant_match", "protein_alias_match", "gene_level_caution"
    therapy_name: str
    significance: str              # "Sensitivity/Response", "Resistance", "Reduced Sensitivity", etc.
    evidence_direction: str        # "Supports", "Does Not Support"
    evidence_level: str            # "A", "B", "C", "D", "E"
    disease: str
    rating: Optional[int]
    evidence_statement: str
    citation: Optional[str]
    civic_url: Optional[str]
    disease_context_match: bool = False
    has_conflicting_evidence: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CloneResistanceProfile:
    """Aggregated CIViC sensitivity & resistance annotations per tree clone (Trunk vs Branch)."""

    clone_id: str
    is_trunk: bool
    mean_ccf: Optional[float]
    genes: List[str]
    sensitivity_therapies: List[str] = field(default_factory=list)
    resistance_therapies: List[str] = field(default_factory=list)
    exact_matches_count: int = 0
    gene_caution_matches_count: int = 0
    risk_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DrugSensitivityPrediction:
    """GDSC ML + CIViC multi-module drug sensitivity & resistance prediction per compound."""

    drug_id: int
    drug_name: str
    target_genes: List[str]
    target_pathway: str
    predicted_ln_ic50: float
    predicted_z_score: float
    predicted_sensitive_prob: float
    pathway_alignment_score: float      # Alignment with Module 2 prioritized Reactome pathways
    trunk_vulnerability_score: float
    branch_escape_risk: float           # Highest CIViC resistance / subclonal bypass across clones
    civic_sensitivity_hits: List[str] = field(default_factory=list)
    civic_resistance_hits: List[str] = field(default_factory=list)
    composite_monotherapy_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TherapyTrajectoryPoint:
    """One simulated cycle snapshot of clone fractions under a given regimen."""

    cycle: int
    active_drug: str
    total_relative_burden: float
    clone_fractions: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RotationalTherapyPlan:
    """Predicted monotherapy or adaptive rotational therapy schedule over the clonal hierarchy."""

    rank: int
    plan_id: str
    strategy_type: str              # "monotherapy" or "rotational_alternating"
    drugs: List[str]
    target_pathways: List[str]
    switch_interval_cycles: Optional[int]
    initial_burden: float
    final_relative_burden: float
    monotherapy_comparator_final_burden: float
    relative_burden_reduction_vs_mono: float
    resistant_branch_control_gain: float
    relapse_free_cycles_projected: int
    cross_resistance_risk: str      # "low", "moderate", "high"
    evidence_backing_summary: str
    prediction_confidence: str      # "research_supported", "exploratory_gene_level", "conditional"
    trajectory: List[TherapyTrajectoryPoint] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Module4Result:
    """Complete JSON-serializable output contract for MED-03 Module 4."""

    schema_version: str
    sample_id: str
    cancer_type_used: str
    msi_status_used: str
    module_status: str              # "supported", "conditional", "insufficient"
    civic_matches: List[CivicEvidenceMatch]
    clone_resistance_profiles: List[CloneResistanceProfile]
    drug_predictions: List[DrugSensitivityPrediction]
    monotherapy_baseline: Optional[RotationalTherapyPlan]
    rotational_plans: List[RotationalTherapyPlan]
    gdsc_cv_metrics: Dict[str, Any]
    feature_vector: Dict[str, Optional[float]]
    feature_names: List[str]
    missing_information: List[str]
    quality_warnings: List[str]
    disclaimer: str
    execution_time_seconds: float
    reference_versions: Dict[str, Any]
    output_files: Dict[str, Optional[str]] = field(default_factory=dict)
    plot_data: Dict[str, Any] = field(default_factory=dict)
    msi_status_provenance: str = "unconfirmed"
    msi_pattern_hint: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
