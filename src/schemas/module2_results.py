"""Output contract schemas for MED-03 Module 2 (Annotation, Network & Pathway Intelligence)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AnnotatedVariant:
    """Somatic variant enriched with hotspot, TCGA MC3 recurrence, and priority evidence."""

    normalized_variant_id: str
    sample_id: str
    chromosome: str
    start_position: int
    end_position: int
    reference_allele: str
    alternate_allele: str
    gene_symbol: Optional[str] = None
    variant_classification: Optional[str] = None
    variant_type: Optional[str] = None
    vaf: Optional[float] = None
    total_depth: Optional[int] = None
    hotspot_match: bool = False
    hotspot_level: str = "none"  # exact_locus | residue | none
    hotspot_samples_count: Optional[int] = None
    hotspot_qvalue: Optional[float] = None
    hotspot_tumor_types: List[str] = field(default_factory=list)
    mc3_matched: bool = False
    mc3_pancan_count: int = 0
    mc3_pancan_frequency: Optional[float] = None
    mc3_cancer_count: Optional[int] = None
    mc3_cancer_frequency: Optional[float] = None
    mc3_dominant_consequence: Optional[str] = None
    mc3_hgvsp_short: Optional[str] = None
    rarity_category: str = "rare_somatic"  # hotspot_recurrent | mc3_recurrent_non_hotspot | rare_somatic | non_coding_or_unmapped
    functional_impact_weight: float = 0.25
    priority_score: float = 0.0
    priority_tier: str = "tier3_rare_candidate"
    evidence_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StringNetworkEdge:
    """One verified STRING interaction edge connecting mutated/neighbor proteins."""

    source_gene: str
    target_gene: str
    graph_type: str  # functional | physical
    combined_score: int
    experimental_score: Optional[int] = None
    database_score: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StringGraphSummary:
    """Summary of STRING v12.5 gene mapping and functional/physical subgraphs."""

    mapped_genes: Dict[str, str]
    unmapped_genes: List[str]
    mapping_ambiguities: Dict[str, List[str]]
    functional_nodes: int
    functional_edges: int
    physical_nodes: int
    physical_edges: int
    seed_gene_propagation_scores: Dict[str, float]
    top_neighbor_genes: List[Dict[str, Any]]
    edges: List[StringNetworkEdge] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PathwayPrioritizationRecord:
    """Ranked Reactome pathway enrichment and network-propagation record."""

    pathway_id: str
    pathway_name: str
    top_level_pathway: Optional[str]
    hit_genes: List[str]
    n_hit_genes: int
    pathway_size: int
    background_size: int
    raw_pvalue: float
    fdr_qvalue: float
    fold_enrichment: float
    impact_weighted_score: float
    network_propagated_score: float
    unweighted_rank: int
    weighted_rank: int
    supporting_variants_count: int
    signature_concordance_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class IntegratedHypothesis:
    """Cross-module hypothesis linking Module 1 signatures with Module 2 genes/pathways."""

    hypothesis_title: str
    module1_signatures: List[str]
    module1_process: str
    module2_genes: List[str]
    module2_pathways: List[str]
    concordance_strength: str  # concordant_hypothesis | exploratory_only
    evidence_summary: str
    limitations: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Module2Result:
    """Complete JSON-serializable output contract for MED-03 Module 2."""

    schema_version: str
    sample_id: str
    genome_build: str
    cancer_type: Optional[str]
    module1_result_path: Optional[str]
    normalized_variants_path: str
    module1_signature_context: Dict[str, Any]
    variant_summary: Dict[str, Any]
    prioritized_variants: List[AnnotatedVariant]
    string_network: StringGraphSummary
    prioritized_pathways: List[PathwayPrioritizationRecord]
    integrated_hypotheses: List[IntegratedHypothesis]
    quality_warnings: List[str]
    missing_input_information: List[str]
    reference_versions: Dict[str, Any]
    execution_time_seconds: float
    output_files: Dict[str, Optional[str]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
