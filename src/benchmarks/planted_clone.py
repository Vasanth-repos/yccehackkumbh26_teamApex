"""Synthetic planted-clone somatic mutation benchmark generator.

Generates deterministic tumor variant tables with known purity, local
allele-specific copy number (major/minor CN), mutation multiplicity,
cancer cell fraction (CCF), clone cluster assignment, and parent-child
tree topology using only the Python standard library.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class CloneSpec:
    """Ground-truth definition of a synthetic clone cluster."""

    cluster_id: str
    parent_cluster_id: Optional[str]
    true_ccf: float
    n_mutations: int


@dataclass(frozen=True)
class ScenarioSpec:
    """Ground-truth definition of a synthetic planted-clone tumor."""

    sample_id: str
    purity: float
    mean_depth: int
    cn_states: Tuple[Tuple[int, int, int], ...]  # (major_cn, minor_cn, multiplicity)
    clones: Tuple[CloneSpec, ...]


DEFAULT_SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        sample_id="SYN_CLONE_DIPLOID_3C",
        purity=0.70,
        mean_depth=120,
        cn_states=((1, 1, 1),),
        clones=(
            CloneSpec("C1_clonal", None, 1.00, 45),
            CloneSpec("C2_subclone_a", "C1_clonal", 0.55, 35),
            CloneSpec("C3_subclone_b", "C2_subclone_a", 0.22, 25),
        ),
    ),
    ScenarioSpec(
        sample_id="SYN_CLONE_LOH_2C",
        purity=0.65,
        mean_depth=150,
        cn_states=((1, 1, 1), (2, 0, 1), (2, 0, 2)),
        clones=(
            CloneSpec("C1_clonal", None, 1.00, 50),
            CloneSpec("C2_subclone", "C1_clonal", 0.40, 35),
        ),
    ),
    ScenarioSpec(
        sample_id="SYN_CLONE_LOW_PURITY_2C",
        purity=0.30,
        mean_depth=180,
        cn_states=((1, 1, 1),),
        clones=(
            CloneSpec("C1_clonal", None, 1.00, 40),
            CloneSpec("C2_subclone", "C1_clonal", 0.45, 30),
        ),
    ),
    ScenarioSpec(
        sample_id="SYN_CLONE_GAIN_3C",
        purity=0.80,
        mean_depth=120,
        cn_states=((1, 1, 1), (2, 1, 1), (2, 1, 2)),
        clones=(
            CloneSpec("C1_clonal", None, 1.00, 40),
            CloneSpec("C2_subclone_a", "C1_clonal", 0.60, 30),
            CloneSpec("C3_subclone_b", "C1_clonal", 0.25, 25),
        ),
    ),
)

_NUCLEOTIDES: Tuple[str, ...] = ("A", "C", "G", "T")
_CHROMOSOMES: Tuple[str, ...] = tuple(str(i) for i in range(1, 23))


def expected_vaf(
    purity: float,
    ccf: float,
    major_cn: int,
    minor_cn: int,
    multiplicity: int,
) -> float:
    """Compute theoretical bulk VAF from purity, CCF, local CN, and multiplicity."""
    if not (0.0 < purity <= 1.0):
        raise ValueError(f"purity must be in (0, 1], got {purity}")
    if not (0.0 <= ccf <= 1.0):
        raise ValueError(f"ccf must be in [0, 1], got {ccf}")
    total_cn = major_cn + minor_cn
    if total_cn < 1:
        raise ValueError(f"total_cn must be >= 1, got {total_cn}")
    if not (1 <= multiplicity <= max(major_cn, 1)):
        raise ValueError(
            f"multiplicity ({multiplicity}) must be in [1, max(major_cn, 1)={max(major_cn, 1)}]"
        )
    denom = purity * total_cn + 2.0 * (1.0 - purity)
    return (purity * ccf * multiplicity) / denom


def _sample_poisson(rng: random.Random, lam: float) -> int:
    """Sample a Poisson(lam) integer via Knuth (small lam) or normal approx."""
    if lam <= 0.0:
        return 0
    if lam < 30.0:
        l_thresh = math.exp(-lam)
        k = 0
        p = 1.0
        while p > l_thresh:
            k += 1
            p *= rng.random()
        return k - 1
    # Normal approximation rounded & clamped for larger depths (>= 30)
    return max(10, int(round(rng.gauss(lam, math.sqrt(lam)))))


def _sample_binomial(rng: random.Random, n: int, p: float) -> int:
    """Sample Binomial(n, p) exactly using independent Bernoulli draws."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    return sum(1 for _ in range(n) if rng.random() < p)


def generate_planted_clone_benchmark(
    seed: int = 202612,
    scenarios: Sequence[ScenarioSpec] = DEFAULT_SCENARIOS,
    genome_build: str = "GRCh37",
) -> Dict[str, Any]:
    """Generate deterministic planted-clone mutation records and ground truth."""
    rng = random.Random(seed)
    variants: List[Dict[str, Any]] = []
    truth_samples: List[Dict[str, Any]] = []
    variant_counter = 0

    for sc in scenarios:
        sample_edges = [
            {"parent": cl.parent_cluster_id, "child": cl.cluster_id}
            for cl in sc.clones
            if cl.parent_cluster_id is not None
        ]
        truth_samples.append(
            {
                "sample_id": sc.sample_id,
                "genome_build": genome_build,
                "purity": sc.purity,
                "mean_depth": sc.mean_depth,
                "clones": [asdict(cl) for cl in sc.clones],
                "tree_edges": sample_edges,
            }
        )

        for cl in sc.clones:
            for idx in range(cl.n_mutations):
                variant_counter += 1
                chrom = _CHROMOSOMES[(variant_counter - 1) % len(_CHROMOSOMES)]
                pos = 1_000_000 + ((variant_counter * 13_729) % 50_000_000)
                ref = rng.choice(_NUCLEOTIDES)
                alt = rng.choice([b for b in _NUCLEOTIDES if b != ref])

                # Multiplicity > 1 applies only to clonal mutations (present before copy gain)
                if cl.true_ccf >= 0.999:
                    major_cn, minor_cn, mult = rng.choice(sc.cn_states)
                else:
                    major_cn, minor_cn, _ = rng.choice(sc.cn_states)
                    mult = 1

                exp_vaf = expected_vaf(sc.purity, cl.true_ccf, major_cn, minor_cn, mult)
                total_depth = max(30, _sample_poisson(rng, float(sc.mean_depth)))
                alt_reads = _sample_binomial(rng, total_depth, exp_vaf)
                ref_reads = total_depth - alt_reads
                obs_vaf = alt_reads / total_depth

                variants.append(
                    {
                        "sample_id": sc.sample_id,
                        "variant_id": f"{sc.sample_id}_V{variant_counter:04d}",
                        "chromosome": chrom,
                        "start_position": pos,
                        "end_position": pos,
                        "reference_allele": ref,
                        "alternate_allele": alt,
                        "genome_build": genome_build,
                        "gene_symbol": f"SYN_GENE_{((variant_counter - 1) % 60) + 1:02d}",
                        "variant_classification": "Missense_Mutation",
                        "ref_read_count": ref_reads,
                        "alt_read_count": alt_reads,
                        "total_depth": total_depth,
                        "vaf": round(obs_vaf, 6),
                        "tumor_purity": sc.purity,
                        "major_copy_number": major_cn,
                        "minor_copy_number": minor_cn,
                        "true_cluster_id": cl.cluster_id,
                        "true_parent_cluster_id": cl.parent_cluster_id or "",
                        "true_ccf": cl.true_ccf,
                        "true_multiplicity": mult,
                        "expected_vaf": round(exp_vaf, 6),
                    }
                )

    return {
        "benchmark_name": "planted_clone",
        "seed": seed,
        "genome_build": genome_build,
        "n_samples": len(scenarios),
        "n_variants": len(variants),
        "samples": truth_samples,
        "variants": variants,
    }
