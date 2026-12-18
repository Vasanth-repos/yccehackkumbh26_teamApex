"""Tests for COSMIC v3.6 reference loading and mutational matrix generation."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from src.schemas.variants import NormalizedVariant
from src.signatures.cosmic_loader import (
    CANONICAL_ID83_CONTEXTS,
    CANONICAL_SBS96_CONTEXTS,
    CosmicReferenceError,
    ReferenceUnavailableError,
    _validate_and_build_matrix,
    clear_cosmic_cache,
    load_cosmic_reference,
)
from src.signatures.matrix_generator import (
    generate_mutational_matrices,
    is_reference_genome_installed,
)


def test_cosmic_v36_loader_and_alignment(repo_root: pathlib.Path) -> None:
    clear_cosmic_cache()
    sbs37 = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    assert sbs37.matrix.shape == (96, 101)
    assert sbs37.contexts == CANONICAL_SBS96_CONTEXTS
    assert np.allclose(sbs37.matrix.sum(axis=0), 1.0)
    assert len(sbs37.sha256) == 64

    sbs37_wes = load_cosmic_reference("SBS96", "GRCh37", "WES", repo_root=repo_root)
    assert sbs37_wes.matrix.shape == (96, 101)
    assert sbs37_wes.exome_adjusted is True

    sbs38 = load_cosmic_reference("SBS96", "GRCh38", "WGS", repo_root=repo_root)
    assert sbs38.matrix.shape == (96, 101)

    id37 = load_cosmic_reference("ID83", "GRCh37", "WGS", repo_root=repo_root)
    assert id37.matrix.shape == (83, 25)
    assert id37.contexts == CANONICAL_ID83_CONTEXTS
    assert np.allclose(id37.matrix.sum(axis=0), 1.0)

    # GRCh38 ID83 is explicitly unavailable in collected COSMIC v3.6 archives
    with pytest.raises(ReferenceUnavailableError):
        load_cosmic_reference("ID83", "GRCh38", "WGS", repo_root=repo_root)


def test_cosmic_validator_rejects_malformed_and_aligns_shuffled(repo_root: pathlib.Path) -> None:
    sbs37 = load_cosmic_reference("SBS96", "GRCh37", "WGS", repo_root=repo_root)
    df = sbs37.to_dataframe().reset_index().rename(columns={"index": "Type"})
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    rebuilt = _validate_and_build_matrix(
        shuffled, "SBS96", "3.6", "GRCh37", "WGS", "test", "shuffled.txt", "abc", False
    )
    assert np.allclose(rebuilt.matrix, sbs37.matrix)

    # Negative value rejection
    bad_neg = df.copy()
    bad_neg.iloc[0, 1] = -0.1
    with pytest.raises(CosmicReferenceError):
        _validate_and_build_matrix(
            bad_neg, "SBS96", "3.6", "GRCh37", "WGS", "test", "bad.txt", "abc", False
        )

    # Non-finite rejection
    bad_nan = df.copy()
    bad_nan.iloc[0, 1] = np.nan
    with pytest.raises(CosmicReferenceError):
        _validate_and_build_matrix(
            bad_nan, "SBS96", "3.6", "GRCh37", "WGS", "test", "nan.txt", "abc", False
        )


def test_zero_mutation_matrix_generation(tmp_path: pathlib.Path, repo_root: pathlib.Path) -> None:
    vol = repo_root / "data" / "references" / "sigprofiler"
    if not is_reference_genome_installed("GRCh37", vol):
        pytest.skip("GRCh37 SigProfiler reference genome not installed yet.")
    res = generate_mutational_matrices(
        variants=[],
        sample_id="EMPTY_SAMPLE",
        genome_build="GRCh37",
        assay_type="WGS",
        output_dir=tmp_path,
        sigprofiler_volume=vol,
    )
    assert res.sbs_mutation_count == 0
    assert res.id_mutation_count == 0
    assert len(res.sbs96_vector) == 96
    assert len(res.id83_vector) == 83
    assert (tmp_path / "sbs96_matrix.tsv").exists()
    assert (tmp_path / "id83_matrix.tsv").exists()


def test_spmg_integration_sbs_and_id_classification(tmp_path: pathlib.Path, repo_root: pathlib.Path) -> None:
    vol = repo_root / "data" / "references" / "sigprofiler"
    if not is_reference_genome_installed("GRCh37", vol):
        pytest.skip("GRCh37 SigProfiler reference genome not installed yet.")

    from src.preprocessing.normalization import GenomeReferenceReader

    reader = GenomeReferenceReader("GRCh37", sigprofiler_volume=vol)
    # Pick 2 real positions on chr1 at 10,000,000+ where base is known
    seq = reader.get_sequence("1", 10_000_001, 500)
    assert seq is not None
    variants = []
    for offset, ch in enumerate(seq):
        if ch in {"C", "T"} and len(variants) < 3:
            pos = 10_000_001 + offset
            alt = "T" if ch == "C" else "C"
            variants.append(
                NormalizedVariant(
                    sample_id="SPMG_TEST",
                    chromosome="1",
                    start_position=pos,
                    end_position=pos,
                    reference_allele=ch,
                    alternate_allele=alt,
                    genome_build="GRCh37",
                    original_variant_id=f"v{offset}",
                    normalized_variant_id=f"GRCh37:1:{pos}:{ch}>{alt}",
                    variant_type="SNP",
                )
            )
    # Add a valid 1-bp deletion from real sequence
    for offset in range(1, len(seq) - 2):
        if seq[offset] in "ACGT" and seq[offset - 1] in "ACGT":
            pos = 10_000_001 + offset - 1
            r = seq[offset - 1 : offset + 1]
            a = seq[offset - 1]
            variants.append(
                NormalizedVariant(
                    sample_id="SPMG_TEST",
                    chromosome="1",
                    start_position=pos,
                    end_position=pos + 1,
                    reference_allele=r,
                    alternate_allele=a,
                    genome_build="GRCh37",
                    original_variant_id="indel1",
                    normalized_variant_id=f"GRCh37:1:{pos}:{r}>{a}",
                    variant_type="DEL",
                )
            )
            break

    res = generate_mutational_matrices(
        variants=variants,
        sample_id="SPMG_TEST",
        genome_build="GRCh37",
        assay_type="WGS",
        output_dir=tmp_path,
        sigprofiler_volume=vol,
    )
    assert res.sbs_mutation_count == 3
    assert res.id_mutation_count == 1
    assert tuple(res.sbs96_vector.index) == CANONICAL_SBS96_CONTEXTS
    assert tuple(res.id83_vector.index) == CANONICAL_ID83_CONTEXTS
