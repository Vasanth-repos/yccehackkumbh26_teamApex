# MED-03 Module 2 — Network-Aware Pathway Aggregation

> **Scope**: Independent somatic pathway prioritization via functional impact weighting, STRING v12.5 (`9606`) sparse Random Walk with Restart (RWR), Reactome human pathway aggregation, and gene-length/degree-matched permutation validation. Designed as a reproducible research prototype, not a clinically validated diagnostic tool.

---

## 1. Scientific Methodology & Pipeline Stages

1. **Shared Input Normalization (`src/preprocessing/quality_control.py`)**: Accepts either `NormalizedVariant` tables from Module 1 or raw `.maf` / `.vcf` files independently of Module 1 signature recovery. Retains valid low-VAF variants (`LOW_VAF_PRESERVED`), rare/non-hotspot mutations, and synonymous variants, while recording exclusion reasons (`excluded_variants_summary`) and missing fields explicitly.
2. **Deterministic Gene Mapping (`src/pathways/gene_mapper.py`)**: Maps HGNC symbols, previous/alias symbols, Ensembl `ENSG` IDs, and Entrez IDs against STRING `9606` preferred names and Reactome gene sets without duplicating ambiguous aliases. Genes absent from STRING but present in Reactome (`mapped_reactome_only`) remain active in direct Reactome analysis. Local offline VEP CLI availability is checked without external upload.
3. **Variant Impact Weighting & Bounded Aggregation (`src/pathways/variant_weighting.py`)**:
   - Frozen weights (`configs/module2.yaml`, `v1.0-frozen`): `stop_gained=1.00`, `frameshift=1.00`, `essential_splice=0.90`, `damaging_missense=0.70`, `uncertain_missense=0.25`, `benign_missense=0.10`, `synonymous=0.00`.
   - Never penalizes low VAF, never classifies all missense or rare alleles as damaging.
   - Bounded saturating gene-level seed score: $s_g = \min\big(c,\; w_{\max} + \alpha \tanh(\sum_{v \neq \max} w_v)\big)$ with $\alpha=0.25$, $c=1.25$.
4. **STRING v12.5 Sparse Graph (`src/pathways/graph_builder.py`)**:
   - `19,699` human proteins, `282,864` undirected edges (`combined_score >= 700`), `145,815` physical edges, `2,256` components (`2,174` isolated nodes preserved with transition self-loop $W_{ii}=1.0$ for mass conservation).
5. **Independent Direct Reactome Analysis (`src/pathways/direct_enrichment.py`)**: Computes direct pathway size-normalized scores, exact hypergeometric over-representation p-values, Benjamini-Hochberg FDR q-values, and optional offline `gseapy` comparator results across all `2,874` `R-HSA-*` gene sets.
6. **Sparse CSR Random Walk with Restart (`src/pathways/rwr.py`)**:
   - Update rule: $\mathbf{p}^{(t+1)} = (1 - r)\mathbf{W}\mathbf{p}^{(t)} + r\mathbf{s}$ ($r=0.50$, tolerance $10^{-6}$, max iterations `1000`).
   - Verified against `networkx.pagerank(..., alpha=1-r)` to $< 10^{-6}$ L$\infty$ difference.
7. **Bias-Corrected Matched Permutations (`src/pathways/bias_correction.py`, `src/pathways/permutation.py`)**:
   - Samples `B = 10,000` random seed vectors matching observed seed count, exact seed weight distribution, gene CDS length bin (`5` quantile strata), and STRING weighted degree bin (`5` connected quantile strata + separate isolated pool).
   - Finite-sample empirical p-value $p = (1 + \#\{\text{null} \ge \text{obs}\}) / (B + 1)$ and Benjamini-Hochberg FDR across all `1,715` eligible Reactome pathways (`5 <= size <= 500`).
   - Uses two-stage exact RWR + `float32` adjoint operator refinement so `B = 10,000` completes in ~`3.1–3.9 s` per sample.
8. **Explainability, Plots & Module 3 Interface (`src/pathways/explainability.py`, `visualization.py`, `pathway_scoring.py`)**:
   - Per-seed RWR pathway contributions, Leave-One-Seed-Out (LOSO) stability, hierarchy redundancy (`ReactomePathwaysRelation.txt`), focused STRING subnetworks, and 7 Plotly HTML visualizations + structured dashboard `plot_data`.
   - Fixed-order `11,496`-element feature vector (`4 × 2,874` pathways: `net_score`, `z`, `fdr_q`, `direct_score`) compatible with Module 3 training and inference.
   - Read-only `module1_concordance` check (`module1_influenced_ranking = False`).

---

## 2. Exact Execution Commands

```powershell
# 1. One-time reference cache construction (STRING v12.5 + Reactome)
.\.venv\Scripts\python.exe scripts/setup_pathway_references.py

# 2. Run Module 2 directly on a MAF or VCF file (GRCh37)
.\.venv\Scripts\python.exe scripts/run_module2.py --input tests/fixtures/module2_sample_nonhotspot.maf --genome-build GRCh37 --gseapy-compare --output-dir outputs/module2/demo_nonhotspot_mmrd

# 3. Run Module 2 seamlessly from a Module 1 job directory (optional post-hoc concordance)
.\.venv\Scripts\python.exe scripts/run_module2.py --module1-dir outputs/module1/demo_maf_mmrd/run_out --output-dir outputs/module2/from_module1_mmrd

# 4. Run full stress-test & ablation benchmark (Cases 1-15, B=10,000 permutations)
.\.venv\Scripts\python.exe scripts/benchmark_module2.py --permutations 10000

# 5. Run full test suite (Module 1 + Module 2)
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 3. Module 3 Integration Instructions

Consume `module2_result.json` or call `run_module2(...)`:
- Use `result.feature_names` (length `11,496`, checksum `result.checksums["feature_order_sha256"]`) and `result.feature_vector` (explicit `None` denotes unavailable features vs numerical `0.0`).
- Combine with `result.gene_mapping_coverage`, `result.module_status`, and `result.rwr_diagnostics`.
- Do **not** filter features to top-5 pathways before tabular ML cohort ingestion; `feature_names` is fixed identically across all patients.

---

## 4. Known Scientific Limitations

1. **Approximate gene length in absence of capture BED**: Without `metadata["bed_file"]`, gene length is approximated from STRING protein amino-acid length (`3 × aa`) rather than sample-specific callable exonic territory.
2. **STRING confidence vs causal effect size**: High `combined_score` reflects evidence of functional/physical association, not directionality, enzymatic gain/loss, or clinical pathway failure probability.
3. **Hierarchical redundancy**: Deeply nested Reactome terms share overlapping gene sets; `[H]` / `is_hierarchy_redundant` flags parent/child overlaps without suppressing any pathway from downstream `feature_vector`.
4. **Research prototype boundary**: No clinical outcome or therapy prediction is validated at Module 2 alone.
