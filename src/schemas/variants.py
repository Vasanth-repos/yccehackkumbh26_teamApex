"""Normalized somatic variant schemas shared across MED-03 modules."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class NormalizedVariant:
    """Canonical representation of an input variant record.

    Missing optional fields remain explicitly ``None`` and are never imputed.
    """

    sample_id: str
    chromosome: str
    start_position: int
    end_position: int
    reference_allele: str
    alternate_allele: str
    genome_build: str
    original_variant_id: str
    normalized_variant_id: str
    gene_symbol: Optional[str] = None
    variant_classification: Optional[str] = None
    variant_type: Optional[str] = None
    ref_read_count: Optional[int] = None
    alt_read_count: Optional[int] = None
    total_depth: Optional[int] = None
    vaf: Optional[float] = None
    mutation_status: Optional[str] = None
    filter_status: Optional[str] = None
    tumor_purity: Optional[float] = None
    major_copy_number: Optional[float] = None
    minor_copy_number: Optional[float] = None
    total_copy_number: Optional[float] = None
    ensembl_gene_id: Optional[str] = None
    transcript_id: Optional[str] = None
    protein_id: Optional[str] = None
    hgvsp_short: Optional[str] = None
    is_confirmed_somatic: Optional[bool] = None
    original_chromosome: Optional[str] = None
    original_start: Optional[int] = None
    original_reference: Optional[str] = None
    original_alternate: Optional[str] = None
    reference_validated: Optional[bool] = None
    qc_flags: List[str] = field(default_factory=list)
    is_retained: bool = True
    exclusion_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class PreprocessingSummary:
    """Auditable summary of the preprocessing & QC run."""

    input_path: str
    file_format: str
    genome_build: str
    assay_type: str
    total_records_read: int
    retained_records: int
    excluded_records: int
    samples_detected: List[str]
    selected_sample_id: Optional[str]
    variant_type_counts: Dict[str, int]
    excluded_by_reason: Dict[str, int]
    qc_warning_counts: Dict[str, int]
    qc_warnings: List[str]
    missing_optional_fields: List[str]
    reference_validation_performed: bool
    reference_mismatches: int
    duplicates_removed: int
    synonymous_retained: int
    low_vaf_retained: int
    possible_germline_flagged: int
    multiallelic_split_count: int
    output_variants_path: Optional[str] = None
    output_report_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)
