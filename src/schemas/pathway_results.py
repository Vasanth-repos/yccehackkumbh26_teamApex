"""Output contract and downstream feature schemas for MED-03 Module 2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class VariantImpactRecord:
    """Variant-level weighting and annotation provenance record."""

    normalized_variant_id: str
    sample_id: str
    chromosome: str
    start_position: int
    reference_allele: str
    alternate_allele: str
    raw_gene_symbol: Optional[str]
    raw_ensembl_gene_id: Optional[str]
    mapped_gene_symbol: Optional[str]
    mapped_string_id: Optional[str]
    mapping_status: str  # "mapped_string_and_reactome", "mapped_reactome_only", "mapped_string_only", "ambiguous", "unresolved"
    variant_consequence: Optional[str]
    variant_type: Optional[str]
    functional_prediction: Optional[str]
    population_af: Optional[float]
    vaf: Optional[float]
    total_depth: Optional[int]
    alt_read_count: Optional[int]
    impact_category: str
    impact_weight: float
    is_uncertain_consequence: bool
    is_low_vaf_preserved: bool
    annotation_source: str
    qc_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GeneSeedRecord:
    """Aggregated somatic mutation seed score for one mapped gene."""

    gene_symbol: str
    ensembl_gene_id: Optional[str]
    string_id: Optional[str]
    in_string: bool
    in_reactome: bool
    mutation_count: int
    damaging_mutation_count: int
    max_variant_weight: float
    sum_variant_weight: float
    bounded_seed_score: float
    normalized_seed_score: float
    gene_length_bp: Optional[int]
    length_source: str
    string_degree: int
    string_weighted_degree: float
    consequences: List[str] = field(default_factory=list)
    variant_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PropagatedGeneRecord:
    """RWR propagation output per gene preserving direct vs network status."""

    gene_symbol: str
    string_id: Optional[str]
    initial_seed_score: float
    propagated_score: float
    is_directly_mutated: bool
    supporting_seed_neighbors: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DirectPathwayEvidence:
    """Independent direct Reactome pathway aggregation & ORA statistics."""

    pathway_id: str
    pathway_name: str
    eligible_mapped_size: int
    reactome_total_size: int
    direct_mutated_gene_count: int
    weighted_mutation_hits: float
    direct_score: float
    gene_mapping_coverage: float
    ora_p_value: Optional[float]
    ora_q_value: Optional[float]
    directly_mutated_genes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class NetworkPathwayEvidence:
    """Network-aware RWR pathway scoring and bias-corrected permutation statistics."""

    pathway_id: str
    pathway_name: str
    raw_network_score: float
    null_mean: Optional[float]
    null_std: Optional[float]
    normalized_enrichment_z: Optional[float]
    empirical_p_value: Optional[float]
    fdr_q_value: Optional[float]
    ranking_stability: Optional[float]
    network_supported_genes: List[str] = field(default_factory=list)
    top_contributing_seeds: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RankedPathway:
    """Complete prioritized Reactome pathway record with deterministic explanation."""

    rank: int
    pathway_id: str
    pathway_name: str
    hierarchy_depth: Optional[int]
    parent_pathway_ids: List[str]
    is_hierarchy_redundant: bool
    redundant_with_pathway_id: Optional[str]
    confidence_status: str  # "statistically_supported", "exploratory_hypothesis", "uncertain_hypothesis", "insufficient_evidence"
    evidence_class: str  # "direct_and_network", "network_inferred", "direct_only"
    direct_evidence: DirectPathwayEvidence
    network_evidence: NetworkPathwayEvidence
    explanation_summary: str
    supporting_interactions: List[Dict[str, Any]] = field(default_factory=list)
    reactome_complex_count: int = 0
    reactome_ewas_count: int = 0
    assumptions: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class NetworkInteractionRecord:
    """Evidence-grounded STRING association edge in the focused subnetwork."""

    source_gene: str
    target_gene: str
    source_string_id: str
    target_string_id: str
    combined_score: int
    normalized_weight: float
    is_physical_supported: bool
    evidence_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Module1ConcordanceRecord:
    """Post-hoc concordance interface with Module 1 without altering Module 2 rankings."""

    module1_available: bool
    module1_influenced_ranking: bool
    detected_signature_processes: List[str]
    concordant_pairs: List[Dict[str, Any]] = field(default_factory=list)
    discordant_notes: List[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Module2Result:
    """Complete JSON-serializable output contract for MED-03 Module 2."""

    schema_version: str
    sample_id: str
    genome_build: Optional[str]
    module_status: str  # "supported", "conditional", "insufficient", "incomplete"
    input_mutation_count: int
    retained_mutation_count: int
    excluded_mutation_count: int
    excluded_variants_summary: Dict[str, int]
    valid_mutated_gene_count: int
    mapped_gene_count: int
    string_mapped_gene_count: int
    reactome_mapped_gene_count: int
    gene_mapping_coverage: float
    annotation_coverage_report: Dict[str, Any]
    variant_impact_scores: List[VariantImpactRecord]
    direct_gene_seed_scores: List[GeneSeedRecord]
    propagated_gene_scores: List[PropagatedGeneRecord]
    ranked_pathways: List[RankedPathway]
    relevant_network_interactions: List[NetworkInteractionRecord]
    module1_concordance: Module1ConcordanceRecord
    feature_vector: Dict[str, Optional[float]]
    feature_names: List[str]
    rwr_diagnostics: Dict[str, Any]
    permutation_diagnostics: Dict[str, Any]
    evidence_provenance: Dict[str, Any]
    missing_information: List[str]
    quality_warnings: List[str]
    execution_time_seconds: float
    reference_versions: Dict[str, Any]
    checksums: Dict[str, str]
    output_files: Dict[str, Optional[str]] = field(default_factory=dict)
    plot_data: Dict[str, Any] = field(default_factory=dict)
    non_redundant_pathway_groups: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
