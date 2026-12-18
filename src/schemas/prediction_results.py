"""Output contracts and downstream schemas for MED-03 Module 3 (Frozen Subtype Prediction)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ClassProbabilityEntry:
    """Calibrated prediction probability for one supported cancer subtype."""

    subtype: str
    probability: float
    rank: int
    raw_score: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FeatureContribution:
    """Single interpretable signature or pathway contribution to a sample prediction."""

    feature_name: str
    source_module: str            # "module1_signature" or "module2_pathway"
    biological_identifier: str    # e.g. "SBS4" or "R-HSA-5358508"
    biological_label: str
    feature_value: Optional[float]
    contribution_magnitude: float
    contribution_direction: str   # "supports_predicted", "opposes_predicted", "magnitude_only"
    evidence_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OODGateSummary:
    """Scope-aware out-of-distribution and uncertainty gate diagnostics."""

    prediction_status: str        # "supported_prediction", "conditional_prediction", "out_of_distribution", "insufficient_features", "invalid_input"
    is_in_distribution: bool
    max_calibrated_probability: Optional[float]
    prediction_entropy: Optional[float]
    feature_distance_z: Optional[float]
    missing_feature_fraction: float
    sbs_mutation_count: int
    id_mutation_count: int
    pathway_gene_coverage: float
    gate_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Module3PredictionResult:
    """Complete JSON-serializable output contract for MED-03 Module 3."""

    schema_version: str
    sample_id: str
    model_version: str
    prediction_target: str
    prediction_status: str        # "supported_prediction", "conditional_prediction", "out_of_distribution", "insufficient_features", "invalid_input"
    supported_classes: List[str]
    predicted_subtype: Optional[str]
    calibrated_probabilities: List[ClassProbabilityEntry]
    ranked_predictions: List[str]
    confidence_level: str         # "moderate_research", "low_conditional", "abstained"
    ood_diagnostics: OODGateSummary
    missing_features: List[str]
    feature_coverage: Dict[str, Any]
    highlighted_signature_features: List[FeatureContribution]
    highlighted_pathway_features: List[FeatureContribution]
    explanation_summary: str
    model_limitations: List[str]
    upstream_module1_status: Optional[str]
    upstream_module2_status: Optional[str]
    execution_time_seconds: float
    reference_versions: Dict[str, Any]
    feature_schema_sha256: str
    output_files: Dict[str, Optional[str]] = field(default_factory=dict)
    plot_data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
