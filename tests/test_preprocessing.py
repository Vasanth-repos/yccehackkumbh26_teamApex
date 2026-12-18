"""Tests for shared preprocessing, MAF/VCF parsing, normalization, and QC."""

from __future__ import annotations

import gzip
import json
import pathlib

import pytest

from src.preprocessing import (
    GenomeBuildError,
    MalformedInputError,
    SampleSelectionError,
    preprocess_variants,
)


def test_valid_maf_and_gzipped_maf(tmp_path: pathlib.Path, mini_fasta: pathlib.Path) -> None:
    maf_content = (
        "#version 2.4\n"
        "Hugo_Symbol\tChromosome\tStart_Position\tEnd_Position\tReference_Allele\t"
        "Tumor_Seq_Allele1\tTumor_Seq_Allele2\tTumor_Sample_Barcode\tVariant_Classification\t"
        "Variant_Type\tt_ref_count\tt_alt_count\tt_depth\tMutation_Status\tFILTER\tNCBI_Build\n"
        "TP53\tchr1\t2\t2\tC\tC\tT\tSAMP1\tMissense_Mutation\tSNP\t70\t30\t100\tSomatic\tPASS\tGRCh37\n"
        "TTN\t1\t3\t3\tG\tG\tA\tSAMP1\tSilent\tSNP\t97\t3\t100\tSomatic\tPASS\tGRCh37\n"
    )
    maf_path = tmp_path / "sample.maf"
    maf_path.write_text(maf_content, encoding="utf-8")

    gz_path = tmp_path / "sample.maf.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(maf_content)

    for p in (maf_path, gz_path):
        out_dir = tmp_path / f"out_{p.name}"
        variants, summary = preprocess_variants(
            p,
            metadata={"genome_build": "GRCh37", "assay_type": "WES", "reference_fasta": str(mini_fasta)},
            output_dir=out_dir,
        )
        assert summary.retained_records == 2
        assert summary.synonymous_retained == 1
        assert summary.low_vaf_retained == 1
        assert summary.reference_validation_performed is True
        assert summary.reference_mismatches == 0
        assert (out_dir / "normalized_variants.tsv").exists()
        report = json.loads((out_dir / "preprocessing_report.json").read_text(encoding="utf-8"))
        assert report["selected_sample_id"] == "SAMP1"
        assert "LOW_VAF_PRESERVED" in variants[1].qc_flags
        assert "SYNONYMOUS_PRESERVED" in variants[1].qc_flags
        assert variants[1].vaf == pytest.approx(0.03)
        assert variants[0].tumor_purity is None  # missing stays None


def test_valid_vcf_multiallelic_and_multisample(tmp_path: pathlib.Path, mini_fasta: pathlib.Path) -> None:
    vcf_content = (
        "##fileformat=VCFv4.2\n"
        "##reference=GRCh37\n"
        "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n"
        "##FORMAT=<ID=AD,Number=R,Type=Integer,Description=\"Allelic depths\">\n"
        "##FORMAT=<ID=DP,Number=1,Type=Integer,Description=\"Depth\">\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tNORMAL\tTUMOR_01\n"
        "chr1\t2\trs1\tC\tT,G\t.\tPASS\tSOMATIC\tGT:AD:DP\t0/0:80,0,0:80\t0/1/2:50,30,20:100\n"
        "chr1\t5\t.\tAA\tA\t.\tPASS\t.\tGT:AD:DP\t0/0:50,0:50\t0/1:25,25:50\n"
        "chr1\t13\t.\tGG\tAA\t.\tPASS\tSOMATIC\tGT:AD:DP\t0/0:50,0:50\t0/1:40,10:50\n"
    )
    vcf_path = tmp_path / "multi.vcf.gz"
    with gzip.open(vcf_path, "wt", encoding="utf-8") as fh:
        fh.write(vcf_content)

    # Ambiguous multi-sample without sample_id must fail
    with pytest.raises(SampleSelectionError):
        preprocess_variants(vcf_path, metadata={"genome_build": "GRCh37"})

    variants, summary = preprocess_variants(
        vcf_path,
        metadata={"genome_build": "GRCh37", "sample_id": "TUMOR_01", "reference_fasta": str(mini_fasta)},
    )
    assert summary.retained_records == 4
    assert summary.multiallelic_split_count == 2
    assert summary.possible_germline_flagged == 1  # pos 5 has VAF=0.50 without SOMATIC flag
    assert variants[0].vaf == pytest.approx(0.30)
    assert variants[1].vaf == pytest.approx(0.20)
    assert variants[2].variant_type == "DEL"
    assert variants[3].variant_type == "DNP"
    assert "MNV_PRESERVED_NOT_SPLIT" in variants[3].qc_flags


def test_malformed_and_missing_columns(tmp_path: pathlib.Path) -> None:
    bad_maf = tmp_path / "bad.maf"
    bad_maf.write_text("Hugo_Symbol\tChromosome\tStart_Position\nTP53\t1\t10\n", encoding="utf-8")
    with pytest.raises(MalformedInputError):
        preprocess_variants(bad_maf, metadata={"genome_build": "GRCh37"})

    bad_vcf = tmp_path / "bad.vcf"
    bad_vcf.write_text("##fileformat=VCFv4.2\n1\t100\t.\tA\tG\t.\tPASS\t.\n", encoding="utf-8")
    with pytest.raises(MalformedInputError):
        preprocess_variants(bad_vcf, metadata={"genome_build": "GRCh37"})


def test_genome_build_errors(tmp_path: pathlib.Path) -> None:
    maf = tmp_path / "build.maf"
    maf.write_text(
        "Chromosome\tStart_Position\tReference_Allele\tTumor_Seq_Allele2\tNCBI_Build\n"
        "1\t10\tA\tG\tGRCh38\n",
        encoding="utf-8",
    )
    with pytest.raises(GenomeBuildError):
        preprocess_variants(maf, metadata={"genome_build": "GRCh37"})

    maf_nobuild = tmp_path / "nobuild.maf"
    maf_nobuild.write_text(
        "Chromosome\tStart_Position\tReference_Allele\tTumor_Seq_Allele2\n"
        "1\t10\tA\tG\n",
        encoding="utf-8",
    )
    with pytest.raises(GenomeBuildError):
        preprocess_variants(maf_nobuild, metadata={})


def test_reference_mismatch_dedup_and_indel_left_align(tmp_path: pathlib.Path, mini_fasta: pathlib.Path) -> None:
    # In mini_fasta chr1: 1..10 = ACGTAAAAGC; pos 5..8 is AAAA.
    # Deletion at pos 7 (AA->A) should left-align to pos 5 (AA->A)!
    # Also include duplicate at pos 2 (same sample vs different sample), non-somatic, and REF mismatch.
    maf = tmp_path / "qc.maf"
    maf.write_text(
        "Chromosome\tStart_Position\tEnd_Position\tReference_Allele\tTumor_Seq_Allele2\t"
        "Tumor_Sample_Barcode\tMutation_Status\tFILTER\n"
        "1\t2\t2\tC\tT\tS1\tSomatic\tPASS\n"
        "1\t2\t2\tC\tT\tS1\tSomatic\tPASS\n"
        "1\t2\t2\tC\tT\tS2\tSomatic\tPASS\n"
        "1\t2\t2\tG\tT\tS1\tSomatic\tPASS\n"
        "1\t3\t3\tG\tA\tS1\tGermline\tPASS\n"
        "1\t4\t4\tT\tA\tS1\tSomatic\tLOW_QUAL\n",
        encoding="utf-8",
    )
    variants, summary = preprocess_variants(
        maf,
        metadata={"genome_build": "GRCh37", "reference_fasta": str(mini_fasta)},
    )
    assert summary.duplicates_removed == 1
    assert summary.reference_mismatches == 1
    assert summary.retained_records == 2  # S1 pos2 and S2 pos2
    assert summary.excluded_by_reason["duplicate_variant_in_sample"] == 1
    assert summary.excluded_by_reason["reference_allele_mismatch"] == 1
    assert summary.excluded_by_reason["non_somatic_status:Germline"] == 1
    assert summary.excluded_by_reason["failed_filter:LOW_QUAL"] == 1

    # Indel left-alignment test via VCF
    vcf = tmp_path / "indel.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "1\t7\t.\tAA\tA\t.\tPASS\tSOMATIC\n",
        encoding="utf-8",
    )
    ivars, isum = preprocess_variants(
        vcf,
        metadata={"genome_build": "GRCh37", "reference_fasta": str(mini_fasta)},
    )
    assert isum.retained_records == 1
    assert ivars[0].start_position == 4
    assert ivars[0].reference_allele == "TA"
    assert ivars[0].alternate_allele == "T"


def test_bed_filtering_and_assay_inference(tmp_path: pathlib.Path) -> None:
    bed = tmp_path / "capture.bed"
    bed.write_text("chr1\t99\t200\n", encoding="utf-8")
    vcf = tmp_path / "bed_test.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "1\t150\t.\tC\tT\t.\tPASS\tSOMATIC\n"
        "1\t500\t.\tG\tA\t.\tPASS\tSOMATIC\n",
        encoding="utf-8",
    )
    _, summary = preprocess_variants(
        vcf,
        metadata={"genome_build": "GRCh37", "bed_file": str(bed)},
    )
    assert summary.assay_type == "WES"
    assert summary.retained_records == 1
    assert summary.excluded_by_reason["outside_callable_bed"] == 1


def test_tumor_purity_validation(tmp_path: pathlib.Path) -> None:
    vcf = tmp_path / "purity.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "1\t150\t.\tC\tT\t.\tPASS\tSOMATIC\n",
        encoding="utf-8",
    )
    for bad in (0.0, -0.2, 1.2, "invalid"):
        with pytest.raises(MalformedInputError):
            preprocess_variants(vcf, metadata={"genome_build": "GRCh37", "tumor_purity": bad})

    variants, summary = preprocess_variants(
        vcf, metadata={"genome_build": "GRCh37", "tumor_purity": 0.65}
    )
    assert variants[0].tumor_purity == pytest.approx(0.65)
    assert "tumor_purity" not in summary.missing_optional_fields

