"""Synthetic benchmarking, metrics, and SigProfilerAssignment cross-validation."""

from __future__ import annotations

import pathlib
import tempfile
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.preprocessing.normalization import GenomeReferenceReader
from src.signatures.cosmic_loader import CosmicReferenceMatrix, load_cosmic_reference
from src.signatures.likelihood_refinement import compute_cosine_similarity, refine_multinomial_mle
from src.signatures.matrix_generator import is_reference_genome_installed
from src.signatures.nnls_fitter import fit_nnls
from src.signatures.pipeline import load_module1_config, run_module1


@dataclass
class SyntheticMixtureSpec:
    """Ground-truth definition for a synthetic benchmark sample."""

    sample_id: str
    cohort_group: str
    mutation_family: str  # "SBS96" or "ID83"
    mutation_burden: int
    true_weights: Dict[str, float]
    include_low_vaf: bool = False
    omit_hotspots: bool = True


@dataclass
class SampleEvaluationRecord:
    """Evaluation metrics for one synthetic sample."""

    sample_id: str
    cohort_group: str
    mutation_family: str
    mutation_burden: int
    exposure_cosine_similarity: float
    reconstruction_cosine_similarity: float
    exposure_l1_error: float
    exposure_rmse: float
    reconstruction_l1_error: float
    detection_precision: float
    detection_recall: float
    runtime_seconds: float
    spa_exposure_cosine_similarity: Optional[float] = None
    spa_reconstruction_cosine_similarity: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_detection_precision_recall(
    true_vec: np.ndarray,
    est_vec: np.ndarray,
    threshold: float = 0.02,
) -> Tuple[float, float]:
    """Compute signature detection precision and recall above ``threshold``."""
    true_pos = true_vec >= threshold
    est_pos = est_vec >= threshold
    tp = int(np.sum(true_pos & est_pos))
    fp = int(np.sum((~true_pos) & est_pos))
    fn = int(np.sum(true_pos & (~est_pos)))
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 1.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    return precision, recall


def evaluate_exposure_recovery(
    true_weights: np.ndarray,
    est_weights: np.ndarray,
    observed_counts: np.ndarray,
    reconstructed_counts: np.ndarray,
    detection_threshold: float = 0.02,
) -> Dict[str, float]:
    """Compute exposure-vector and spectrum-reconstruction evaluation metrics."""
    exp_cos = compute_cosine_similarity(true_weights, est_weights) or 0.0
    rec_cos = compute_cosine_similarity(observed_counts, reconstructed_counts) or 0.0
    exp_l1 = float(np.sum(np.abs(true_weights - est_weights)))
    exp_rmse = float(np.sqrt(np.mean((true_weights - est_weights) ** 2)))
    rec_l1 = float(np.sum(np.abs(observed_counts - reconstructed_counts)))
    prec, rec = compute_detection_precision_recall(true_weights, est_weights, detection_threshold)
    return {
        "exposure_cosine_similarity": exp_cos,
        "reconstruction_cosine_similarity": rec_cos,
        "exposure_l1_error": exp_l1,
        "exposure_rmse": exp_rmse,
        "reconstruction_l1_error": rec_l1,
        "detection_precision": prec,
        "detection_recall": rec,
    }


def build_heldout_sbs_cohort() -> List[SyntheticMixtureSpec]:
    """Build held-out SBS96 synthetic evaluation cohort across all required regimes.

    Note: Uses distinct signature mixtures and an independent evaluation seed from
    development calibration.
    """
    mixtures = [
        ("single_sbs1", "single_signature", {"SBS1": 1.0}),
        ("single_sbs7a", "single_signature", {"SBS7a": 1.0}),
        ("two_apobec", "two_signature", {"SBS2": 0.55, "SBS13": 0.45}),
        ("two_clock", "two_signature", {"SBS1": 0.35, "SBS5": 0.65}),
        ("multi_smoking_clock_ros", "multi_signature", {"SBS4": 0.50, "SBS5": 0.30, "SBS1": 0.10, "SBS18": 0.10}),
        ("multi_platinum_apobec", "multi_signature", {"SBS31": 0.40, "SBS2": 0.25, "SBS13": 0.20, "SBS5": 0.15}),
        ("dna_repair_hrd", "dna_repair", {"SBS3": 0.55, "SBS5": 0.30, "SBS1": 0.15}),
        ("dna_repair_mmrd", "dna_repair", {"SBS6": 0.45, "SBS15": 0.35, "SBS1": 0.20}),
        ("dna_repair_pole", "dna_repair", {"SBS10a": 0.55, "SBS10b": 0.30, "SBS1": 0.15}),
        ("overlapping_mmrd", "highly_overlapping", {"SBS6": 0.40, "SBS15": 0.35, "SBS44": 0.25}),
        ("flat_mixed", "mixed_flat", {"SBS3": 0.40, "SBS5": 0.35, "SBS40a": 0.25}),
        ("low_vaf_no_hotspot", "low_vaf_non_hotspot", {"SBS2": 0.45, "SBS13": 0.35, "SBS1": 0.20}),
    ]
    specs: List[SyntheticMixtureSpec] = []
    for burden in (100, 500, 2000):
        for name, group, weights in mixtures:
            specs.append(
                SyntheticMixtureSpec(
                    sample_id=f"EVAL_{name}_N{burden}",
                    cohort_group=group,
                    mutation_family="SBS96",
                    mutation_burden=burden,
                    true_weights=weights,
                    include_low_vaf=(group == "low_vaf_non_hotspot"),
                    omit_hotspots=True,
                )
            )
    return specs


def build_heldout_id83_cohort() -> List[SyntheticMixtureSpec]:
    """Build held-out ID83 synthetic evaluation cohort across burdens and repair patterns."""
    mixtures = [
        ("single_id1", "single_signature", {"ID1": 1.0}),
        ("two_slippage", "two_signature", {"ID1": 0.55, "ID2": 0.45}),
        ("dna_repair_hrd_id", "dna_repair", {"ID6": 0.65, "ID8": 0.35}),
        ("dna_repair_mmrd_id", "dna_repair", {"ID1": 0.40, "ID2": 0.35, "ID7": 0.25}),
        ("multi_id_mix", "multi_signature", {"ID1": 0.30, "ID5": 0.35, "ID6": 0.35}),
    ]
    specs: List[SyntheticMixtureSpec] = []
    for burden in (50, 100, 500):
        for name, group, weights in mixtures:
            specs.append(
                SyntheticMixtureSpec(
                    sample_id=f"EVAL_{name}_N{burden}",
                    cohort_group=group,
                    mutation_family="ID83",
                    mutation_burden=burden,
                    true_weights=weights,
                )
            )
    return specs


def _weights_dict_to_vector(weights: Dict[str, float], ref: CosmicReferenceMatrix) -> np.ndarray:
    vec = np.zeros(len(ref.signature_names), dtype=np.float64)
    for sig_id, val in weights.items():
        if sig_id not in ref.signature_names:
            raise ValueError(f"Signature '{sig_id}' not found in COSMIC {ref.mutation_family} reference.")
        vec[ref.signature_names.index(sig_id)] = float(val)
    total = float(vec.sum())
    if total <= 0.0:
        raise ValueError("True weights must sum to > 0.")
    return vec / total


def _run_sigprofiler_assignment_batch(
    count_matrix_df: pd.DataFrame,
    reference: CosmicReferenceMatrix,
    genome_build: str,
) -> Dict[str, np.ndarray]:
    """Run SigProfilerAssignment.Analyzer.cosmic_fit for independent benchmark comparison."""
    from SigProfilerAssignment import Analyzer

    results: Dict[str, np.ndarray] = {}
    with tempfile.TemporaryDirectory(prefix="med03_spa_bench_") as td:
        td_path = pathlib.Path(td)
        mat_path = td_path / "counts.txt"
        out_path = td_path / "spa_out"
        df_out = count_matrix_df.copy()
        df_out.index.name = "MutationType"
        df_out.to_csv(mat_path, sep="\t")

        Analyzer.cosmic_fit(
            samples=str(mat_path),
            output=str(out_path),
            input_type="matrix",
            context_type="96" if reference.mutation_family == "SBS96" else "ID",
            collapse_to_SBS96=(reference.mutation_family == "SBS96"),
            genome_build=genome_build,
            cosmic_version=float(reference.cosmic_version),
            make_plots=False,
            verbose=False,
            cpu=1,
        )
        act_path = (
            out_path
            / "Assignment_Solution"
            / "Activities"
            / "Assignment_Solution_Activities.txt"
        )
        act_df = pd.read_csv(act_path, sep="\t").set_index("Samples")
        for sample_id in count_matrix_df.columns:
            if sample_id in act_df.index:
                row = act_df.loc[sample_id].astype(float)
                s = float(row.sum())
                vec = np.array(
                    [float(row.get(sig, 0.0)) / s if s > 0 else 0.0 for sig in reference.signature_names],
                    dtype=np.float64,
                )
                results[sample_id] = vec
            else:
                results[sample_id] = np.zeros(len(reference.signature_names), dtype=np.float64)
    return results


def run_benchmark_a_matrix(
    specs: Optional[Sequence[SyntheticMixtureSpec]] = None,
    genome_build: str = "GRCh37",
    assay_type: str = "WGS",
    seed: int = 202604,
    compare_with_spa: bool = True,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Benchmark A (Matrix-level recovery) on held-out SBS96 and ID83 synthetic mixtures."""
    cfg = config or load_module1_config()
    if specs is None:
        specs = build_heldout_sbs_cohort() + build_heldout_id83_cohort()

    rng = np.random.default_rng(seed)
    sbs_ref = load_cosmic_reference("SBS96", genome_build=genome_build, assay_type=assay_type, config=cfg)
    id_ref = load_cosmic_reference("ID83", genome_build="GRCh37", assay_type=assay_type, config=cfg)

    records: List[SampleEvaluationRecord] = []
    counts_by_family: Dict[str, Dict[str, np.ndarray]] = {"SBS96": {}, "ID83": {}}
    true_by_sample: Dict[str, Tuple[np.ndarray, np.ndarray, CosmicReferenceMatrix]] = {}

    for spec in specs:
        ref = sbs_ref if spec.mutation_family == "SBS96" else id_ref
        true_w = _weights_dict_to_vector(spec.true_weights, ref)
        counts = rng.multinomial(spec.mutation_burden, ref.matrix @ true_w).astype(np.float64)
        counts_by_family[spec.mutation_family][spec.sample_id] = counts.astype(int)
        true_by_sample[spec.sample_id] = (true_w, counts, ref)

        t0 = time.perf_counter()
        nnls_res = fit_nnls(counts, ref)
        refined = refine_multinomial_mle(nnls_res, ref, config=cfg)
        elapsed = time.perf_counter() - t0

        metrics = evaluate_exposure_recovery(
            true_weights=true_w,
            est_weights=refined.relative_exposures,
            observed_counts=counts,
            reconstructed_counts=refined.reconstructed_spectrum,
        )
        records.append(
            SampleEvaluationRecord(
                sample_id=spec.sample_id,
                cohort_group=spec.cohort_group,
                mutation_family=spec.mutation_family,
                mutation_burden=spec.mutation_burden,
                runtime_seconds=round(elapsed, 4),
                **metrics,
            )
        )

    if compare_with_spa:
        for fam, ref in (("SBS96", sbs_ref), ("ID83", id_ref)):
            fam_counts = counts_by_family[fam]
            if not fam_counts:
                continue
            mat_df = pd.DataFrame(fam_counts, index=list(ref.contexts))
            spa_weights = _run_sigprofiler_assignment_batch(
                mat_df, ref, genome_build="GRCh37" if fam == "ID83" else genome_build
            )
            for rec in records:
                if rec.mutation_family != fam:
                    continue
                tw, cnt, _ = true_by_sample[rec.sample_id]
                sw = spa_weights[rec.sample_id]
                rec.spa_exposure_cosine_similarity = compute_cosine_similarity(tw, sw) or 0.0
                rec.spa_reconstruction_cosine_similarity = (
                    compute_cosine_similarity(cnt, (ref.matrix @ sw) * float(cnt.sum())) or 0.0
                )

    return _summarize_benchmark(records, benchmark_name="Benchmark A (Matrix-Level)")


def _complement(base: str) -> str:
    return {"A": "T", "T": "A", "C": "G", "G": "C"}.get(base, "N")


def _build_trinucleotide_position_index(
    ref_reader: GenomeReferenceReader,
    chromosomes: Sequence[str] = ("1", "2", "3"),
    max_per_context: int = 400,
) -> Dict[str, List[Tuple[str, int, str]]]:
    """Scan installed GRCh37 chromosomes to index real genomic sites per pyrimidine context."""
    index: Dict[str, List[Tuple[str, int, str]]] = {}
    for chrom in chromosomes:
        # Read a 2.5 Mb window starting at 10,000,000 (well inside euchromatic region)
        start_base = 10_000_000
        seq = ref_reader.get_sequence(chrom, start_base, 2_500_000)
        if not seq:
            continue
        for offset in range(1, len(seq) - 1):
            tri = seq[offset - 1 : offset + 2]
            if "N" in tri:
                continue
            center = tri[1]
            if center in {"C", "T"}:
                key = tri
                strand = "+"
            else:
                key = _complement(tri[2]) + _complement(center) + _complement(tri[0])
                strand = "-"
            bucket = index.setdefault(key, [])
            if len(bucket) < max_per_context:
                bucket.append((chrom, start_base + offset, strand))
        if len(index) == 32 and all(len(v) >= max_per_context for v in index.values()):
            break
    return index


def _find_indel_anchors(
    ref_reader: GenomeReferenceReader,
    chromosomes: Sequence[str] = ("1", "2", "3"),
) -> Tuple[List[Tuple[str, int, str, str]], List[Tuple[str, int, str, str]]]:
    """Find distinct real GRCh37 genomic positions supporting 1-bp C/T homopolymer del/ins."""
    start_base = 10_000_000
    dels: List[Tuple[str, int, str, str]] = []
    inss: List[Tuple[str, int, str, str]] = []
    toggle = True
    for chrom in chromosomes:
        seq = ref_reader.get_sequence(chrom, start_base, 1_500_000) or ""
        i = 2
        while i < len(seq) - 10 and (len(dels) < 200 or len(inss) < 200):
            base = seq[i]
            if base in {"C", "T"}:
                run_len = 1
                while i + run_len < len(seq) and seq[i + run_len] == base:
                    run_len += 1
                if run_len >= 3 and seq[i - 1] != "N":
                    anchor = seq[i - 1]
                    pos = start_base + i - 1
                    if toggle and len(dels) < 200:
                        dels.append((chrom, pos, anchor + base, anchor))
                        toggle = False
                    elif len(inss) < 200:
                        inss.append((chrom, pos, anchor, anchor + base))
                        toggle = True
                    i += run_len + 2
                    continue
            i += 1
        if len(dels) >= 200 and len(inss) >= 200:
            break
    return dels, inss


def _build_id83_homopolymer_index(
    ref_reader: GenomeReferenceReader,
    chromosomes: Sequence[str] = ("1", "2", "3"),
    max_per_channel: int = 250,
) -> Dict[str, List[Tuple[str, int, str, str]]]:
    """Index real GRCh37 1-bp C/T homopolymer coordinates per ID83 channel."""
    index: Dict[str, List[Tuple[str, int, str, str]]] = {}
    start_base = 10_000_000
    for chrom in chromosomes:
        seq = ref_reader.get_sequence(chrom, start_base, 2_500_000) or ""
        i = 2
        while i < len(seq) - 10:
            prev_b = seq[i - 1]
            b = seq[i]
            if prev_b in "ACGT" and b in {"C", "T"} and prev_b != b:
                run = 1
                while i + run < len(seq) and seq[i + run] == b:
                    run += 1
                pos = start_base + i - 1
                del_k = min(run - 1, 5)
                del_ctx = f"1:Del:{b}:{del_k}"
                del_bucket = index.setdefault(del_ctx, [])
                if len(del_bucket) < max_per_channel:
                    del_bucket.append((chrom, pos, prev_b + b, prev_b))

                ins_k = min(run, 5)
                ins_ctx = f"1:Ins:{b}:{ins_k}"
                ins_bucket = index.setdefault(ins_ctx, [])
                if len(ins_bucket) < max_per_channel:
                    ins_bucket.append((chrom, pos, prev_b, prev_b + b))
                i += run + 2
                continue

            # 1:Ins:<C|T>:0 -> insert C/T after non-homopolymer anchor followed by a different base
            if prev_b in "ACGT" and b in "ACGT":
                for ins_b in ("C", "T"):
                    comp = _complement(ins_b)
                    if prev_b not in (ins_b, comp) and b not in (ins_b, comp):
                        ctx0 = f"1:Ins:{ins_b}:0"
                        bkt0 = index.setdefault(ctx0, [])
                        if len(bkt0) < max_per_channel:
                            bkt0.append((chrom, start_base + i - 1, prev_b, prev_b + ins_b))
            i += 1
    return index


def generate_synthetic_vcf_from_spectrum(
    sample_id: str,
    sbs_counts: Optional[np.ndarray],
    sbs_ref: CosmicReferenceMatrix,
    ref_reader: GenomeReferenceReader,
    tri_index: Dict[str, List[Tuple[str, int, str]]],
    out_vcf_path: pathlib.Path,
    rng: np.random.Generator,
    include_low_vaf: bool = False,
    indel_anchors: Optional[Tuple[List[Tuple[str, int, str, str]], List[Tuple[str, int, str, str]]]] = None,
    n_indels: int = 0,
    id_counts: Optional[np.ndarray] = None,
    id_ref: Optional[CosmicReferenceMatrix] = None,
    id_index: Optional[Dict[str, List[Tuple[str, int, str, str]]]] = None,
) -> None:
    """Generate a coordinate-valid GRCh37 VCF matching sampled COSMIC SBS96 / ID83 spectra."""
    lines = [
        "##fileformat=VCFv4.2",
        "##reference=GRCh37",
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=AD,Number=R,Type=Integer,Description="Allelic depths">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Read depth">',
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample_id}",
    ]
    used_loci: set[Tuple[str, int]] = set()
    variant_rows: List[Tuple[str, int, str, str, str, int, int, int]] = []

    if sbs_counts is not None:
        for ctx, cnt in zip(sbs_ref.contexts, sbs_counts):
            c_int = int(cnt)
            if c_int <= 0:
                continue
            # ctx format: L[R>A]R_flank
            left, pyr_ref, pyr_alt, right = ctx[0], ctx[2], ctx[4], ctx[6]
            tri = left + pyr_ref + right
            candidates = tri_index.get(tri, [])
            if not candidates:
                continue
            chosen_idxs = rng.integers(0, len(candidates), size=c_int * 3)
            placed = 0
            for idx in chosen_idxs:
                chrom, pos, strand = candidates[int(idx)]
                if (chrom, pos) in used_loci:
                    continue
                used_loci.add((chrom, pos))
                ref_b = pyr_ref if strand == "+" else _complement(pyr_ref)
                alt_b = pyr_alt if strand == "+" else _complement(pyr_alt)
                if include_low_vaf and placed == 0:
                    dp, alt_ad = 100, 3  # 0.03 VAF supported low-VAF variant
                else:
                    dp = 80
                    alt_ad = int(rng.integers(20, 45))
                ref_ad = dp - alt_ad
                variant_rows.append((chrom, pos, ref_b, alt_b, "SOMATIC", ref_ad, alt_ad, dp))
                placed += 1
                if placed >= c_int:
                    break

    if id_counts is not None and id_ref is not None and id_index is not None:
        for ctx, cnt in zip(id_ref.contexts, id_counts):
            c_int = int(cnt)
            if c_int <= 0:
                continue
            candidates = id_index.get(ctx, [])
            if not candidates:
                continue
            chosen_idxs = rng.integers(0, len(candidates), size=c_int * 4)
            placed = 0
            for idx in chosen_idxs:
                chrom, pos, r_seq, a_seq = candidates[int(idx)]
                if (chrom, pos) in used_loci:
                    continue
                used_loci.add((chrom, pos))
                variant_rows.append((chrom, pos, r_seq, a_seq, "SOMATIC", 50, 25, 75))
                placed += 1
                if placed >= c_int:
                    break

    if n_indels > 0 and indel_anchors is not None:
        dels, inss = indel_anchors
        del_target = n_indels // 2
        ins_target = n_indels - del_target
        del_added = 0
        for chrom, pos, r_seq, a_seq in dels:
            if del_added >= del_target:
                break
            if (chrom, pos) in used_loci:
                continue
            used_loci.add((chrom, pos))
            variant_rows.append((chrom, pos, r_seq, a_seq, "SOMATIC", 50, 25, 75))
            del_added += 1
        ins_added = 0
        for chrom, pos, r_seq, a_seq in inss:
            if ins_added >= ins_target:
                break
            if (chrom, pos) in used_loci:
                continue
            used_loci.add((chrom, pos))
            variant_rows.append((chrom, pos, r_seq, a_seq, "SOMATIC", 50, 25, 75))
            ins_added += 1

    variant_rows.sort(key=lambda r: (int(r[0]) if r[0].isdigit() else 99, r[1]))
    for idx, (chrom, pos, r_seq, a_seq, info_tag, ref_ad, alt_ad, dp) in enumerate(variant_rows, start=1):
        lines.append(
            f"{chrom}\t{pos}\tsyn_{idx}\t{r_seq}\t{a_seq}\t.\tPASS\t{info_tag}\tGT:AD:DP\t0/1:{ref_ad},{alt_ad}:{dp}"
        )

    out_vcf_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_benchmark_b_end_to_end(
    genome_build: str = "GRCh37",
    seed: int = 202609,
    sigprofiler_volume: Optional[str | pathlib.Path] = None,
    compare_with_spa: bool = True,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run Benchmark B (Full End-to-End VCF -> Preprocessing -> SPMG -> Fitting -> Eval)."""
    cfg = config or load_module1_config()
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    vol = sigprofiler_volume or cfg.get("references", {}).get("sigprofiler_volume")
    if vol and not pathlib.Path(vol).is_absolute():
        vol = str(repo_root / vol)

    if not is_reference_genome_installed(genome_build, vol):
        return {
            "benchmark_name": "Benchmark B (End-to-End VCF Pipeline)",
            "status": "skipped_reference_not_installed",
            "reason": f"SigProfilerMatrixGenerator reference '{genome_build}' is not installed.",
            "n_samples": 0,
        }

    ref_reader = GenomeReferenceReader(genome_build=genome_build, sigprofiler_volume=vol)
    tri_index = _build_trinucleotide_position_index(ref_reader)
    indel_anchors = _find_indel_anchors(ref_reader)
    id_index = _build_id83_homopolymer_index(ref_reader)
    sbs_ref = load_cosmic_reference("SBS96", genome_build=genome_build, assay_type="WGS", config=cfg)
    id_ref = load_cosmic_reference("ID83", genome_build="GRCh37", assay_type="WGS", config=cfg)

    e2e_specs = [
        SyntheticMixtureSpec("E2E_single_sbs1_N500", "single_signature", "SBS96", 500, {"SBS1": 1.0}),
        SyntheticMixtureSpec("E2E_apobec_N500", "two_signature", "SBS96", 500, {"SBS2": 0.55, "SBS13": 0.45}),
        SyntheticMixtureSpec("E2E_hrd_N1000", "dna_repair", "SBS96", 1000, {"SBS3": 0.55, "SBS5": 0.30, "SBS1": 0.15}),
        SyntheticMixtureSpec("E2E_mmrd_N1000", "dna_repair", "SBS96", 1000, {"SBS6": 0.50, "SBS15": 0.35, "SBS1": 0.15}),
        SyntheticMixtureSpec("E2E_smoking_lowvaf_N500", "low_vaf_non_hotspot", "SBS96", 500, {"SBS4": 0.60, "SBS5": 0.25, "SBS1": 0.15}, include_low_vaf=True),
        SyntheticMixtureSpec("E2E_flat_N1500", "mixed_flat", "SBS96", 1500, {"SBS3": 0.40, "SBS5": 0.35, "SBS40a": 0.25}),
        SyntheticMixtureSpec("E2E_id1_N150", "single_signature", "ID83", 150, {"ID1": 1.0}),
        SyntheticMixtureSpec("E2E_id_slippage_N200", "two_signature", "ID83", 200, {"ID1": 0.55, "ID2": 0.45}),
        SyntheticMixtureSpec("E2E_id_smoking_N250", "multi_signature", "ID83", 250, {"ID1": 0.40, "ID2": 0.25, "ID3": 0.35}),
    ]

    rng = np.random.default_rng(seed)
    records: List[SampleEvaluationRecord] = []
    mat_by_family: Dict[str, Dict[str, np.ndarray]] = {"SBS96": {}, "ID83": {}}
    true_lookup: Dict[str, Tuple[np.ndarray, np.ndarray, CosmicReferenceMatrix]] = {}

    with tempfile.TemporaryDirectory(prefix="med03_e2e_bench_") as td:
        td_path = pathlib.Path(td)
        for spec in e2e_specs:
            ref = sbs_ref if spec.mutation_family == "SBS96" else id_ref
            true_w = _weights_dict_to_vector(spec.true_weights, ref)
            if spec.mutation_family == "SBS96":
                sbs_sampled = rng.multinomial(spec.mutation_burden, sbs_ref.matrix @ true_w)
                id_sampled = None
                n_anc_indels = 30 if "hrd" in spec.sample_id else 0
            else:
                # Sample across indexed homopolymer channels to preserve valid GRCh37 coordinates
                probs = id_ref.matrix @ true_w
                mask = np.array([1.0 if ctx in id_index else 0.0 for ctx in id_ref.contexts], dtype=np.float64)
                masked_p = probs * mask
                masked_p = masked_p / float(masked_p.sum())
                id_sampled = rng.multinomial(spec.mutation_burden, masked_p)
                sbs_sampled = None
                n_anc_indels = 0

            vcf_path = td_path / f"{spec.sample_id}.vcf"
            generate_synthetic_vcf_from_spectrum(
                sample_id=spec.sample_id,
                sbs_counts=sbs_sampled,
                sbs_ref=sbs_ref,
                ref_reader=ref_reader,
                tri_index=tri_index,
                out_vcf_path=vcf_path,
                rng=rng,
                include_low_vaf=spec.include_low_vaf,
                indel_anchors=indel_anchors if n_anc_indels > 0 else None,
                n_indels=n_anc_indels,
                id_counts=id_sampled,
                id_ref=id_ref,
                id_index=id_index,
            )

            job_out = td_path / f"out_{spec.sample_id}"
            run_cfg = {
                "bootstrap": {"n_resamples": 25, "seed": 42},
                "output": {"generate_plots": False},
            }
            res = run_module1(
                input_path=vcf_path,
                metadata={
                    "sample_id": spec.sample_id,
                    "genome_build": genome_build,
                    "assay_type": "WGS",
                    "sigprofiler_volume": vol,
                },
                config=run_cfg,
                output_dir=job_out,
            )

            if spec.mutation_family == "SBS96":
                obs_vec = np.array([res.sbs96_counts[c] for c in sbs_ref.contexts], dtype=np.float64)
                est_map = {e.signature_id: e.relative_exposure for e in res.sbs_exposures}
            else:
                obs_vec = np.array([res.id83_counts[c] for c in id_ref.contexts], dtype=np.float64)
                est_map = {e.signature_id: e.relative_exposure for e in res.id_exposures}

            est_w = np.array([est_map.get(s, 0.0) for s in ref.signature_names], dtype=np.float64)
            rec_vec = (ref.matrix @ est_w) * float(obs_vec.sum())
            mat_by_family[spec.mutation_family][spec.sample_id] = obs_vec.astype(int)
            true_lookup[spec.sample_id] = (true_w, obs_vec, ref)

            metrics = evaluate_exposure_recovery(
                true_weights=true_w,
                est_weights=est_w,
                observed_counts=obs_vec,
                reconstructed_counts=rec_vec,
            )
            records.append(
                SampleEvaluationRecord(
                    sample_id=spec.sample_id,
                    cohort_group=spec.cohort_group,
                    mutation_family=spec.mutation_family,
                    mutation_burden=int(obs_vec.sum()),
                    runtime_seconds=res.execution_time_seconds,
                    **metrics,
                )
            )

        if compare_with_spa:
            for fam, ref in (("SBS96", sbs_ref), ("ID83", id_ref)):
                fam_mats = mat_by_family[fam]
                if not fam_mats:
                    continue
                mat_df = pd.DataFrame(fam_mats, index=list(ref.contexts))
                spa_weights = _run_sigprofiler_assignment_batch(
                    mat_df, ref, genome_build="GRCh37" if fam == "ID83" else genome_build
                )
                for rec in records:
                    if rec.mutation_family != fam:
                        continue
                    tw, obs_v, r_ref = true_lookup[rec.sample_id]
                    sw = spa_weights[rec.sample_id]
                    rec.spa_exposure_cosine_similarity = compute_cosine_similarity(tw, sw) or 0.0
                    rec.spa_reconstruction_cosine_similarity = (
                        compute_cosine_similarity(obs_v, (r_ref.matrix @ sw) * float(obs_v.sum())) or 0.0
                    )

    return _summarize_benchmark(records, benchmark_name="Benchmark B (End-to-End VCF Pipeline)")


def _summarize_benchmark(records: List[SampleEvaluationRecord], benchmark_name: str) -> Dict[str, Any]:
    if not records:
        return {"benchmark_name": benchmark_name, "n_samples": 0, "records": []}

    exp_cos_all = [r.exposure_cosine_similarity for r in records]
    rec_cos_all = [r.reconstruction_cosine_similarity for r in records]
    runtimes = [r.runtime_seconds for r in records]

    by_family: Dict[str, Any] = {}
    for fam in sorted({r.mutation_family for r in records}):
        sub = [r for r in records if r.mutation_family == fam]
        fc = [r.exposure_cosine_similarity for r in sub]
        rc = [r.reconstruction_cosine_similarity for r in sub]
        spa_c = [r.spa_exposure_cosine_similarity for r in sub if r.spa_exposure_cosine_similarity is not None]
        by_family[fam] = {
            "n_samples": len(sub),
            "mean_exposure_cosine": round(float(np.mean(fc)), 4),
            "median_exposure_cosine": round(float(np.median(fc)), 4),
            "fraction_ge_0_90": round(float(np.mean([x >= 0.90 for x in fc])), 4),
            "mean_reconstruction_cosine": round(float(np.mean(rc)), 4),
            "mean_exposure_l1_error": round(float(np.mean([r.exposure_l1_error for r in sub])), 4),
            "mean_detection_precision": round(float(np.mean([r.detection_precision for r in sub])), 4),
            "mean_detection_recall": round(float(np.mean([r.detection_recall for r in sub])), 4),
            "spa_mean_exposure_cosine": round(float(np.mean(spa_c)), 4) if spa_c else None,
            "spa_fraction_ge_0_90": round(float(np.mean([x >= 0.90 for x in spa_c])), 4) if spa_c else None,
        }

    by_burden: Dict[str, Any] = {}
    for b in sorted({r.mutation_burden for r in records}):
        sub = [r for r in records if r.mutation_burden == b]
        fc = [r.exposure_cosine_similarity for r in sub]
        spa_c = [r.spa_exposure_cosine_similarity for r in sub if r.spa_exposure_cosine_similarity is not None]
        by_burden[str(b)] = {
            "n_samples": len(sub),
            "mean_exposure_cosine": round(float(np.mean(fc)), 4),
            "median_exposure_cosine": round(float(np.median(fc)), 4),
            "fraction_ge_0_90": round(float(np.mean([x >= 0.90 for x in fc])), 4),
            "spa_mean_exposure_cosine": round(float(np.mean(spa_c)), 4) if spa_c else None,
        }

    spa_all = [r.spa_exposure_cosine_similarity for r in records if r.spa_exposure_cosine_similarity is not None]

    return {
        "benchmark_name": benchmark_name,
        "status": "completed",
        "n_samples": len(records),
        "mean_exposure_cosine": round(float(np.mean(exp_cos_all)), 4),
        "median_exposure_cosine": round(float(np.median(exp_cos_all)), 4),
        "fraction_ge_0_90": round(float(np.mean([x >= 0.90 for x in exp_cos_all])), 4),
        "mean_reconstruction_cosine": round(float(np.mean(rec_cos_all)), 4),
        "mean_runtime_seconds": round(float(np.mean(runtimes)), 4),
        "spa_mean_exposure_cosine": round(float(np.mean(spa_all)), 4) if spa_all else None,
        "spa_fraction_ge_0_90": round(float(np.mean([x >= 0.90 for x in spa_all])), 4) if spa_all else None,
        "by_family": by_family,
        "by_burden": by_burden,
        "records": [r.to_dict() for r in records],
    }
