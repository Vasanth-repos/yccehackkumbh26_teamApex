"""Output contract and downstream ML feature schemas for MED-03 Module 3."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class VariantCCFRecord:
    """Variant-level allele-specific copy-number & CCF posterior record."""

    normalized_variant_id: str
    sample_id: str
    chromosome: str
    start_position: int
    gene_symbol: Optional[str]
    variant_classification: Optional[str]
    ref_read_count: Optional[int]
    alt_read_count: Optional[int]
    total_depth: Optional[int]
    observed_vaf: Optional[float]
    tumor_purity_used: Optional[float]
    major_copy_number: float
    minor_copy_number: float
    total_copy_number: float
    copy_number_source: str         # "input_variant", "seg_file", "tcga_abs_segtabs", "assumed_diploid_cn2"
    estimated_multiplicity: int
    multiplicity_ambiguous: bool
    ccf_point_estimate: Optional[float]   # Posterior mean in [0, 1]
    ccf_map_estimate: Optional[float]     # MAP in [0, 1]
    ccf_ci_lower: Optional[float]
    ccf_ci_upper: Optional[float]
    clonal_probability: Optional[float]
    timing_class: str               # "early_clonal_pre_wgd", "clonal", "late_clonal_post_wgd", "subclonal", "indeterminate"
    assigned_clone_id: Optional[str]
    assignment_probability: Optional[float]
    ccf_status: str                 # "estimated", "conditional_assumed_cn", "conditional_low_depth", "unavailable_missing_purity", "unavailable_missing_counts"
    qc_flags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SubclonalCluster:
    """One inferred clonal or subclonal cell population."""

    clone_id: str                   # "C0_TRUNK", "C1_BRANCH", etc.
    clone_label: str
    is_trunk: bool
    mean_ccf: float
    ccf_ci_lower: float
    ccf_ci_upper: float
    mixture_weight: float           # Fraction of clustered mutations assigned here
    mutation_count: int
    mean_read_depth: Optional[float]
    is_low_vaf_or_neutral_tail: bool
    timing_summary: str
    variant_ids: List[str] = field(default_factory=list)
    genes: List[str] = field(default_factory=list)
    prioritized_pathway_genes: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TreeEdge:
    """Directed ancestor -> descendant edge in a clonal phylogeny."""

    parent_clone_id: str            # "NORMAL_DIPLOID" or clone_id
    child_clone_id: str
    parent_ccf: float
    child_ccf: float
    branch_length_ccf: float
    pigeonhole_slack: float
    edge_support_note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CandidateEvolutionTree:
    """A mathematically valid phylogenetic tree satisfying the Pigeonhole & Sum Rules."""

    tree_id: str
    rank: int
    topology_type: str              # "trunk_only", "linear_chain", "branched_parallel", "mixed_branching"
    root_clone_id: str
    edges: List[TreeEdge]
    pigeonhole_satisfied: bool
    max_sum_violation: float
    min_branch_slack: float
    posterior_plausibility: float   # Soft compatibility weight across valid candidates (sums to 1.0)
    ascii_tree: str
    biological_interpretation: str
    exclusive_clone_fractions: Dict[str, float] = field(default_factory=dict)
    inclusive_ccf_fractions: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CloneTimingConcordance:
    """Post-hoc read-only integration with Module 1 & Module 2 outputs."""

    module1_available: bool
    module2_available: bool
    trunk_pathway_hits: List[str]
    branch_pathway_hits: List[str]
    concordance_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Module3Result:
    """Complete JSON-serializable output contract for MED-03 Module 3."""

    schema_version: str
    sample_id: str
    genome_build: Optional[str]
    module_status: str              # "supported", "conditional", "insufficient"
    tumor_purity: Optional[float]
    purity_source: str              # "input_metadata", "variant_table", "tcga_absolute_table", "missing"
    sample_ploidy: Optional[float]
    genome_doublings: Optional[int]
    wgd_detected: Optional[bool]
    input_mutation_count: int
    ccf_evaluable_count: int
    clonal_mutation_count: int
    subclonal_mutation_count: int
    indeterminate_mutation_count: int
    n_clones: int
    n_subclones: int
    tree_uniqueness_status: str     # "unique", "ambiguous_multiple_valid_trees", "trunk_only", "insufficient"
    n_valid_candidate_trees: int
    primary_tree: Optional[CandidateEvolutionTree]
    candidate_trees: List[CandidateEvolutionTree]
    clones: List[SubclonalCluster]
    variant_ccfs: List[VariantCCFRecord]
    m1_m2_concordance: CloneTimingConcordance
    feature_vector: Dict[str, Optional[float]]
    feature_names: List[str]
    clustering_diagnostics: Dict[str, Any]
    trap_mitigations_applied: List[str]
    missing_information: List[str]
    quality_warnings: List[str]
    execution_time_seconds: float
    reference_versions: Dict[str, Any]
    output_files: Dict[str, Optional[str]] = field(default_factory=dict)
    plot_data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
