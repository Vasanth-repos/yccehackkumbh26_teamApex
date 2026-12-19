# MED-03 Module 1 — Somatic Mutational Signature Recovery & Uncertainty Quantification

> **Research Prototype Disclaimer**: MED-03 is a computational oncology research prototype, not a clinically validated diagnostic or treatment-prescribing system. Mutational signatures represent statistical associations and do not establish causative gene defects or therapeutic recommendations.

---

## 1. Module Objective

Module 1 implements production-grade somatic variant ingestion, quality control, mutational spectrum matrix generation (**SBS96** and **ID83**), **COSMIC v3.6** reference-constrained signature decomposition (**NNLS + Multinomial Likelihood Refinement**), bootstrap uncertainty quantification, evidence-grounded biological interpretation, scientific visualizations, and a stable downstream feature contract for Modules 2–4.

---

## 2. Exact Scientific Workflow

1. **Shared Input & Preprocessing Layer** (`src/preprocessing/`):
   - Auto-detects `.maf`, `.maf.gz`, `.vcf`, `.vcf.gz`.
   - Validates mandatory columns/headers, declared genome build (`GRCh37` or `GRCh38`—never silently guessed), and selects the target tumour sample in multi-sample VCFs.
   - Normalizes chromosome labels, parses/splits multiallelic `ALT` records with paired `AD`/`AO`/`AF`, normalizes/left-aligns indels (Tan et al. 2015), preserves MNVs (`DNP`/`TNP`/`ONP`) without splitting into SBS events, validates `REF` alleles against the declared reference sequence, removes per-sample duplicates, filters non-somatic/failed-filter variants, retains synonymous (`Silent`) and supported low-VAF somatic variants, and flags unconfirmed near-0.5 VAF variants as possible germline contamination.
   - Outputs `normalized_variants.tsv` and `preprocessing_report.json`.
2. **Mutational Matrix Generation** (`src/signatures/matrix_generator.py`):
   - Delegates trinucleotide SBS96 and indel ID83 classification to `SigProfilerMatrixGenerator`.
   - Aligns all channels strictly by context label to canonical 96 SBS and 83 ID definitions.
   - Outputs `sbs96_matrix.tsv` and `id83_matrix.tsv`.
3. **COSMIC v3.6 Reference Handling** (`src/signatures/cosmic_loader.py`):
   - Loads verified COSMIC v3.6 matrices from repository archives (`COSMIC_catalogue-signatures_SBS96_v3.6.zip`, `COSMIC_catalogue-signatures_ID83_v3.6.zip`) and exome-adjusted COSMIC v3.6 references for WES (`COSMIC_v3.6_SBS_GRCh37_exome.txt`, `COSMIC_v3.6_SBS_GRCh38_exome.txt`).
   - Validates context labels, dimensions, non-negativity, column normalization, and SHA-256 checksums.
   - Explicitly marks `ID83` on `GRCh38` as unavailable without failing valid `SBS96` analysis.
4. **Two-Stage Signature Decomposition** (`src/signatures/nnls_fitter.py`, `src/signatures/likelihood_refinement.py`):
   - **Stage 1 (NNLS)**: Non-negative least squares (`scipy.optimize.nnls`) over the full COSMIC reference matrix.
   - **Stage 2 (Multinomial MLE)**: Constrained multinomial maximum-likelihood / KL-divergence optimization (monotone EM + SLSQP simplex polish) with BIC likelihood-ratio active-set selection (`2 * delta_NLL > max(5.0, 1.5 * log(N))`) and 1-for-1 collinear neighbor exchange. Falls back explicitly to Stage 1 NNLS if numerical refinement fails.
   - Fits SBS96 and ID83 **independently**.
5. **Bootstrap & Uncertainty Quantification** (`src/signatures/bootstrap.py`):
   - Performs configurable multinomial bootstrap resampling (default `100` resamples, deterministic seed `42`).
   - Computes 95% confidence intervals, bootstrap selection stability, pairwise/empirical collinearity diagnostics, sequencing-artifact flags, and family-level statuses (`supported`, `conditional`, `insufficient`, `invalid`).
6. **Biological Interpretation** (`src/signatures/interpretation.py`):
   - Maps recovered signatures deterministically to COSMIC v3.6 etiologies (HRD-associated, MMRd-associated, polymerase proofreading, BER, APOBEC, clock-like, exogenous/therapy, and sequencing artifacts) while retaining confidence limitations and ambiguity.
7. **Scientific Visualizations** (`src/signatures/visualization.py`):
   - Uses `SigProfilerPlotting` (`plotSBS`, `plotID`) for observed and reconstructed SBS96/ID83 spectra, and `matplotlib` for exposure bar charts, 95% CI forest plots, bootstrap stability charts, observed-vs-reconstructed comparisons, and per-channel residual plots (PNG + SVG), alongside structured JSON `plot_data`.

---

## 3. Integrated Open-Source Packages

| Package | Version | Role in Module 1 |
|---|---|---|
| `SigProfilerMatrixGenerator` | `1.6.0` | Sequence-context extraction and SBS96/ID83 matrix generation |
| `SigProfilerAssignment` | `1.1.6` | Independent benchmark comparison and COSMIC v3.6 exome reference source |
| `SigProfilerPlotting` | `1.6.0` | Publication-style SBS96 and ID83 spectrum plots |
| `SigProfilerSimulator` | `1.3.3` | Synthetic mutation simulation support |
| `scipy` | `1.18.1` | `scipy.optimize.nnls` Stage 1 solver & `SLSQP` optimization |
| `numpy` / `pandas` | `2.5.5` / `3.1.2` | Numerical arrays, data tables, matrix alignment |
| `matplotlib` / `plotly` | `3.11.2` / `7.2.0` | Exposure, CI, stability, and residual visualizations |
| `PyYAML` / `pytest` | `6.0.5` / `9.2.0` | Configuration loading and automated testing |

---

## 4. Installation & Reference Genome Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Reference genome installation is an **explicit setup step** (never triggered silently during inference):

```powershell
# Check status
.\.venv\Scripts\python.exe scripts/setup_references.py --genome GRCh37 --check-only

# Download and verify GRCh37 into data/references/sigprofiler (gitignored)
.\.venv\Scripts\python.exe scripts/setup_references.py --genome GRCh37

# Optional offline installation from a pre-downloaded GRCh37.tar.gz directory
.\.venv\Scripts\python.exe scripts/setup_references.py --genome GRCh37 --offline-dir path/to/archives
```

---

## 5. Required Inputs & Supported Formats

- **Variant files**: `.maf`, `.maf.gz`, `.vcf`, `.vcf.gz`
- **Mandatory metadata**:
  - `genome_build`: `"GRCh37"` (`hg19`) or `"GRCh38"` (`hg38`)
  - `sample_id` (or `tumor_sample_id`): required when input contains multiple samples
- **Optional metadata**:
  - `assay_type`: `"WGS"`, `"WES"`, or `"TARGETED"`
  - `bed_file`: callable-region or capture BED file (used to infer `WES` context if `assay_type` omitted and restrict variants to target intervals)
  - `tumor_purity`, `major_copy_number`, `minor_copy_number` (preserved without fabrication when missing)

---

## 6. Execution & Benchmark Commands

### Run Module 1 via CLI

```powershell
# VCF / gzipped VCF
.\.venv\Scripts\python.exe scripts/run_module1.py `
  --input path/to/sample.vcf.gz `
  --genome-build GRCh37 `
  --sample-id TUMOR_01 `
  --assay-type WGS `
  --output-dir outputs/module1/my_sample

# MAF / gzipped MAF (optional purity/copy-number omitted cleanly)
.\.venv\Scripts\python.exe scripts/run_module1.py `
  --input path/to/sample.maf `
  --genome-build GRCh37 `
  --sample-id TUMOR_01 `
  --assay-type WES
```

Supported optional flags: `--bed-file`, `--tumor-purity` (`(0, 1]`), `--config`, `--output-dir`, `--bootstrap-resamples`, `--no-plots`.

### Run Module 1 from Python

```python
from src.signatures import run_module1

result = run_module1(
    input_path="path/to/sample.vcf.gz",
    metadata={"sample_id": "TUMOR_01", "genome_build": "GRCh37", "assay_type": "WGS"},
)
print(result.sbs_result_status, result.id_result_status)
print(result.feature_vector["SBS2"], result.feature_vector["ID6"])
```

### Run Held-Out Synthetic Benchmarks

```powershell
# Matrix-level + End-to-End VCF benchmarks (vs SigProfilerAssignment)
.\.venv\Scripts\python.exe scripts/benchmark_module1.py
```

### Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 7. Output Schema & Downstream Integration (Modules 2–4)

`run_module1(...)` returns a `Module1Result` dataclass and writes `module1_result.json` with:
- `schema_version`, `sample_id`, `genome_build`, `assay_type`
- `preprocessing_results` (pointing to `normalized_variants.tsv` & `preprocessing_report.json` for Modules 2 and 4 without re-parsing raw MAF/VCF inputs)
- `sbs96_mutation_count`, `id83_mutation_count`, `sbs96_counts`, `id83_counts`
- `sbs_exposures`, `id_exposures` (per-signature mutation counts, relative exposures, 95% CIs, bootstrap stability, collinearity neighbors, artifact flags, interpretation status)
- `sbs_reconstruction`, `id_reconstruction` (cosine similarity, L1/L2/RMSE, KL divergence, residuals, convergence/fallback flags)
- `sbs_result_status`, `id_result_status` (`supported`, `conditional`, `insufficient`, `invalid`)
- `feature_vector` / `feature_names`: fixed-order COSMIC signature dictionary for Module 3. **Missingness (`None` / `null`) when a family is `insufficient`/`invalid` is strictly separated from valid `0.0` exposures.**

---

## 8. Scientific Limitations & Troubleshooting

- **Low mutation burden**: Samples with `< 20` SBS or `< 10` ID mutations are marked `insufficient` (`20–49` SBS / `10–24` ID marked `conditional`) because sampling noise dominates signature separation.
- **Collinear COSMIC v3.6 signatures**: Pairs such as `SBS4`/`SBS100` (`cos=0.94`), `SBS5`/`SBS40c` (`cos=0.91`), and `SBS3`/`SBS5`/`SBS40a` overlap heavily; high spectrum reconstruction cosine similarity does not guarantee unique exposure weights.
- **GRCh38 ID83 gap**: COSMIC v3.6 in the repository only provides `COSMIC_v3.6_ID_GRCh37.txt`; GRCh38 runs preserve SBS96 fitting while marking ID83 as `insufficient` due to missing reference.
- **Git LFS datasets**: Large cohort/knowledge-base files (`mc3.v0.2.8.PUBLIC.maf.gz`, STRING networks, DepMap/PRISM, TCGA ABSOLUTE segments) are stored as Git LFS pointers for Modules 2–4 and are not required to execute Module 1.
- **Troubleshooting**:
  - `ReferenceGenomeNotInstalledError`: Run `.\.venv\Scripts\python.exe scripts/setup_references.py --genome GRCh37` (or verify with `--check-only`).
  - `GenomeBuildError`: Pass explicit `--genome-build` / `metadata["genome_build"]` (`GRCh37` or `GRCh38`) matching file headers.
  - `SampleSelectionError`: Pass `--sample-id` / `metadata["sample_id"]` for multi-sample MAF/VCF inputs.
  - `MalformedInputError` on `tumor_purity`: Ensure `--tumor-purity` / `metadata["tumor_purity"]` is a finite float strictly in `(0, 1]` or omit it when unavailable.
