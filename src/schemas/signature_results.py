"""Output contract schemas for Module 1 (Mutational Signature Recovery)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SignatureExposure:
    """Estimated exposure and uncertainty metrics for one COSMIC signature."""

    signature_id: str
    estimated_mutations: float
    relative_exposure: float
    ci_lower: Optional[float]
    ci_upper: Optional[float]
    bootstrap_stability: Optional[float]
    interpretation_status: str
    reference_version: str
    is_potential_artifact: bool = False
    collinear_with: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class ReconstructionMetrics:
    """Spectrum reconstruction diagnostics for one mutation family."""

    mutation_family: str
    total_mutations: int
    cosine_similarity: Optional[float]
    l1_error: Optional[float]
    l2_error: Optional[float]
    rmse: Optional[float]
    relative_l1_error: Optional[float]
    kl_divergence: Optional[float]
    refinement_converged: bool
    refinement_fallback_used: bool
    residual_vector: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class BiologicalInterpretation:
    """Evidence-grounded biological process interpretation for recovered signatures."""

    process_name: str
    category: str
    supporting_signatures: List[str]
    combined_relative_exposure: float
    confidence_level: str
    evidence_summary: str
    limitations: str
    cosmic_version: str
    is_artifact_warning: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class Module1Result:
    """Complete JSON-serializable output contract for Module 1."""

    schema_version: str
    sample_id: str
    genome_build: str
    assay_type: str
    preprocessing_results: Dict[str, Any]
    sbs96_mutation_count: int
    id83_mutation_count: int
    sbs96_counts: Dict[str, int]
    id83_counts: Dict[str, int]
    sbs_exposures: List[SignatureExposure]
    id_exposures: List[SignatureExposure]
    sbs_reconstruction: ReconstructionMetrics
    id_reconstruction: ReconstructionMetrics
    sbs_result_status: str
    id_result_status: str
    biological_interpretations: List[BiologicalInterpretation]
    feature_vector: Dict[str, Optional[float]]
    feature_names: List[str]
    quality_warnings: List[str]
    missing_input_information: List[str]
    reference_versions: Dict[str, Any]
    execution_time_seconds: float
    reproducibility_metadata: Dict[str, Any]
    output_files: Dict[str, Optional[str]] = field(default_factory=dict)
    plot_data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)
