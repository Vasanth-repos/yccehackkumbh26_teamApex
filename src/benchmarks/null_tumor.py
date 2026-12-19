"""Synthetic null-tumor negative-control benchmark generator.

Generates three negative-control cohorts grounded in repository data:
1. ``null_flat_spectrum``: uniform random SBS96 spectra (N=500) testing that
   signature fitting does not hallucinate confident repair signatures.
2. ``null_low_burden``: ultra-low mutation counts (N < 20) testing the
   ``insufficient`` abstention threshold from ``configs/module1.yaml``.
3. ``null_flags_passenger``: passenger-only variants drawn from the top 50
   ranked FLAGS genes (Shyr et al. 2014 / 2017 correction) with no drivers.
"""

from __future__ import annotations

import pathlib
import random
from typing import Any, Dict, List, Sequence, Tuple

_DEFAULT_FLAGS_REL = pathlib.Path(
    "supplemental_datasets/tier3_flags/12920_2017_309_MOESM3_ESM.txt"
)
_DEFAULT_SBS_REL = pathlib.Path(
    "supplemental_datasets/tier1_cosmic_v3_4/COSMIC_v3.4_SBS_GRCh37.txt"
)
_DEFAULT_LOW_BURDENS: Tuple[int, ...] = (5, 8, 12, 15, 19)
_CHROMOSOMES: Tuple[str, ...] = tuple(str(i) for i in range(1, 23))
_NUCLEOTIDES: Tuple[str, ...] = ("A", "C", "G", "T")


def load_top_flags_genes(flags_path: pathlib.Path, top_k: int = 50) -> List[str]:
    """Load the top ``top_k`` gene symbols from the ranked FLAGS table."""
    genes: List[str] = []
    with flags_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            gene = stripped.split("\t", 1)[0].strip()
            if gene:
                genes.append(gene)
            if len(genes) >= top_k:
                break
    if len(genes) < top_k:
        raise ValueError(
            f"Expected at least {top_k} FLAGS genes in {flags_path}, found {len(genes)}"
        )
    return genes


def load_sbs96_contexts(cosmic_sbs_path: pathlib.Path) -> List[str]:
    """Load canonical 96 trinucleotide mutation contexts from a COSMIC SBS matrix."""
    contexts: List[str] = []
    with cosmic_sbs_path.open("r", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            raise ValueError(f"Empty COSMIC SBS file: {cosmic_sbs_path}")
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            contexts.append(stripped.split("\t", 1)[0].strip())
    if len(contexts) != 96:
        raise ValueError(
            f"Expected 96 SBS contexts in {cosmic_sbs_path}, found {len(contexts)}"
        )
    return contexts


def _sample_uniform_counts(rng: random.Random, n_contexts: int, total: int) -> List[int]:
    """Multinomial draw with uniform probability 1 / n_contexts."""
    counts = [0] * n_contexts
    for _ in range(total):
        counts[rng.randrange(n_contexts)] += 1
    return counts


def generate_null_tumor_benchmark(
    repo_root: pathlib.Path,
    seed: int = 202613,
    n_flat_samples: int = 5,
    flat_mutation_burden: int = 500,
    low_burdens: Sequence[int] = _DEFAULT_LOW_BURDENS,
    n_flags_samples: int = 3,
    variants_per_flags_sample: int = 40,
    flags_top_k: int = 50,
    flags_path: pathlib.Path | None = None,
    cosmic_sbs_path: pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Generate deterministic null-tumor negative-control cohorts."""
    rng = random.Random(seed)
    resolved_flags = flags_path or (repo_root / _DEFAULT_FLAGS_REL)
    resolved_sbs = cosmic_sbs_path or (repo_root / _DEFAULT_SBS_REL)

    contexts = load_sbs96_contexts(resolved_sbs)
    flags_genes = load_top_flags_genes(resolved_flags, top_k=flags_top_k)

    flat_samples: List[Dict[str, Any]] = []
    for i in range(1, n_flat_samples + 1):
        counts = _sample_uniform_counts(rng, len(contexts), flat_mutation_burden)
        flat_samples.append(
            {
                "sample_id": f"SYN_NULL_FLAT_{i:02d}",
                "cohort": "null_flat_spectrum",
                "total_mutations": flat_mutation_burden,
                "expected_status": "abstain_or_no_dominant_repair_signature",
                "expected_true_signatures": [],
                "context_counts": dict(zip(contexts, counts)),
            }
        )

    low_burden_samples: List[Dict[str, Any]] = []
    for i, burden in enumerate(low_burdens, start=1):
        if burden >= 20:
            raise ValueError(
                f"low_burdens entries must be < 20 (insufficient threshold), got {burden}"
            )
        counts = _sample_uniform_counts(rng, len(contexts), burden)
        low_burden_samples.append(
            {
                "sample_id": f"SYN_NULL_LOWBURDEN_{i:02d}",
                "cohort": "null_low_burden",
                "total_mutations": burden,
                "expected_status": "insufficient",
                "expected_true_signatures": [],
                "context_counts": dict(zip(contexts, counts)),
            }
        )

    flags_samples: List[Dict[str, Any]] = []
    flags_variants: List[Dict[str, Any]] = []
    var_idx = 0
    for i in range(1, n_flags_samples + 1):
        sample_id = f"SYN_NULL_FLAGS_{i:02d}"
        flags_samples.append(
            {
                "sample_id": sample_id,
                "cohort": "null_flags_passenger",
                "total_mutations": variants_per_flags_sample,
                "expected_driver_count": 0,
                "expected_clonal_structure": "passenger_background_only",
            }
        )
        for _ in range(variants_per_flags_sample):
            var_idx += 1
            gene = rng.choice(flags_genes)
            chrom = _CHROMOSOMES[rng.randrange(len(_CHROMOSOMES))]
            pos = 500_000 + rng.randrange(50_000_000)
            ref = rng.choice(_NUCLEOTIDES)
            alt = rng.choice([b for b in _NUCLEOTIDES if b != ref])
            total_depth = rng.randint(60, 140)
            # Background low-to-moderate passenger VAFs without planted driver clones
            p_vaf = rng.uniform(0.06, 0.28)
            alt_reads = sum(1 for _ in range(total_depth) if rng.random() < p_vaf)
            ref_reads = total_depth - alt_reads
            flags_variants.append(
                {
                    "sample_id": sample_id,
                    "variant_id": f"{sample_id}_V{var_idx:04d}",
                    "chromosome": chrom,
                    "start_position": pos,
                    "end_position": pos,
                    "reference_allele": ref,
                    "alternate_allele": alt,
                    "genome_build": "GRCh37",
                    "gene_symbol": gene,
                    "variant_classification": rng.choice(
                        ("Missense_Mutation", "Silent")
                    ),
                    "ref_read_count": ref_reads,
                    "alt_read_count": alt_reads,
                    "total_depth": total_depth,
                    "vaf": round(alt_reads / total_depth, 6),
                    "is_flags_passenger": True,
                }
            )

    return {
        "benchmark_name": "null_tumor",
        "seed": seed,
        "sources": {
            "sbs96_contexts": str(resolved_sbs.relative_to(repo_root)).replace("\\", "/")
            if resolved_sbs.is_relative_to(repo_root)
            else str(resolved_sbs),
            "flags_gene_list": str(resolved_flags.relative_to(repo_root)).replace("\\", "/")
            if resolved_flags.is_relative_to(repo_root)
            else str(resolved_flags),
        },
        "sbs96_contexts": contexts,
        "flags_top_k_genes": flags_genes,
        "flat_spectrum_samples": flat_samples,
        "low_burden_samples": low_burden_samples,
        "flags_passenger_samples": flags_samples,
        "flags_passenger_variants": flags_variants,
    }
