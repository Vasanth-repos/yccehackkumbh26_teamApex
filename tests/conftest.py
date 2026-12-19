"""Shared pytest fixtures for MED-03 Module 1."""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def repo_root() -> pathlib.Path:
    return REPO_ROOT


@pytest.fixture()
def mini_fasta(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a small deterministic GRCh37-labeled FASTA for allele/indel validation tests."""
    # 1-based positions on chr1:
    # 1..10:  A C G T A A A A G C
    # 11..20: T T G G C C A T G C
    seq1 = "ACGTAAAAGCTTGGCCATGCACGTACGTACGT"
    seq2 = "TTTTCCCCAAAAGGGGACGTACGTACGTACGT"
    fa = tmp_path / "mini_grch37.fa"
    fa.write_text(f">1\n{seq1}\n>2\n{seq2}\n", encoding="utf-8")
    return fa
