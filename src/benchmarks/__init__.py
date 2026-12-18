"""Deterministic Tier 1 synthetic benchmark generators for MED-03.

Covers the three benchmark suites beyond Module 1 signature recovery:
- Planted-clone somatic mutation cohorts (CCF, purity, allele-specific CN, multiplicity)
- Null-tumor negative controls (flat SBS96 noise, ultra-low burden, FLAGS passengers)
- CIViC-grounded clinical evidence retrieval & conflict-preservation test cases
"""

from .evidence_benchmark import generate_evidence_benchmark
from .null_tumor import generate_null_tumor_benchmark
from .planted_clone import generate_planted_clone_benchmark

__all__ = [
    "generate_evidence_benchmark",
    "generate_null_tumor_benchmark",
    "generate_planted_clone_benchmark",
]
