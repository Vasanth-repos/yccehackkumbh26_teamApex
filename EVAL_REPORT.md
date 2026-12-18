# MED-03 Evaluation Report

> **Scope**: Module 1 (Somatic Mutational Signature Recovery) measured evaluation report. Modules 2–6 are pending implementation and marked explicitly as pending.

---

## 1. Module 1 Evaluation Configuration

- **COSMIC Version**: `3.6`
  - `COSMIC_v3.6_SBS_GRCh37.txt` (`(96, 101)`, SHA-256: `282126c3ba21a2eab89b43f249865461df516891149a85e699188622f2111623`)
  - `COSMIC_v3.6_SBS_GRCh38.txt` (`(96, 101)`, SHA-256: `a93e33d45fdace6e08778f80ca87c6d784da71a6eb4fa9cf7775380f6daffec7`)
  - `COSMIC_v3.6_SBS_GRCh37_exome.txt` (`(96, 101)`, SHA-256: `aa72d4d9223848d6975b85639487df05febb28ea5af6cad612ea8e004dcb258c`)
  - `COSMIC_v3.6_SBS_GRCh38_exome.txt` (`(96, 101)`, SHA-256: `db8f4364180eaa395005e9c8b1f2fd6c01c38ea095bafe87f4a53dc8da865f71`)
  - `COSMIC_v3.6_ID_GRCh37.txt` (`(83, 25)`, SHA-256: `0dd53f8f18a7c7d8f631a128300b3f52fecbda99c29bcd3f66df1ed7b9f7579b`)
- **Reference Genome Status**:
  - `GRCh37`: **Installed and checksum-verified** at `data/references/sigprofiler` (`scripts/setup_references.py --genome GRCh37 --check-only` returns `[OK]`). All 25 chromosome `tsb` binary files (`1`–`22`, `X`, `Y`, `MT`) are readable.
  - `GRCh38`: Not installed locally (optional; GRCh38 SBS96 works with GRCh38 assets when installed, while GRCh38 ID83 remains `insufficient` because no GRCh38 ID83 matrix is present in COSMIC v3.6).
- **Primary Engine**: SciPy `nnls` (Stage 1) + Constrained Multinomial MLE with BIC-LRT active-set selection & collinear exchange (Stage 2)
- **Independent Benchmark Comparator**: `SigProfilerAssignment==1.1.6` (`Analyzer.cosmic_fit`, `cosmic_version=3.6`)
- **Random Seeds**:
  - Development calibration / diagnostic seed: `777`
  - Held-out Benchmark A seed: `202604`
  - Held-out Benchmark B seed: `202609`
  - Bootstrap inference default seed: `42` (`100` resamples)

---

## 2. Benchmark A — Matrix-Level Held-Out Synthetic Cohort (51 Samples)

Generated via multinomial sampling from ground-truth COSMIC v3.6 signature mixtures across single-signature, two-signature, multi-signature, DNA-repair (HRD, MMRd, POLE), highly overlapping, and mixed-flat cohorts at mutation burdens `N ∈ {100, 500, 2000}` (SBS96) and `N ∈ {50, 100, 500}` (ID83).

### Overall Summary

| Metric | Module 1 (NNLS + Multinomial MLE) | SigProfilerAssignment (`v1.1.6`) | Target |
|---|---|---|---|
| Samples evaluated | `51` (`36` SBS96 + `15` ID83) | `51` | — |
| **Mean Exposure-Vector Cosine Similarity** | **`0.9539`** | `0.9385` | `>= 0.90` |
| **Median Exposure-Vector Cosine Similarity** | **`0.9972`** | — | `>= 0.90` |
| **Fraction Achieving >= 0.90** | **`92.16%` (47/51)** | `88.24%` (45/51) | — |
| Mean Reconstruction Cosine Similarity | `0.9722` | — | — |
| Average Fit Runtime / Sample | `0.0272 s` | — | — |

### Performance by Signature Family

| Family | Samples | Mean Exposure Cosine | Median Exposure Cosine | Fraction >= 0.90 | Mean Reconstruction Cosine | Detection Precision | Detection Recall | SPA Mean Cosine |
|---|---|---|---|---|---|---|---|---|
| **SBS96** | `36` | **`0.9375`** | `0.9968` | `88.89%` | `0.9684` | `0.9338` | `0.8912` | `0.9188` |
| **ID83** | `15` | **`0.9934`** | `0.9989` | `100.0%` | `0.9813` | `1.0000` | `1.0000` | `0.9858` |

### Performance by Mutation Burden

| Mutation Burden | Samples | Mean Exposure Cosine | Median Exposure Cosine | Fraction >= 0.90 | SPA Mean Cosine |
|---|---|---|---|---|---|
| `50` (ID83) | `5` | `0.9917` | `0.9964` | `100.0%` | `0.9679` |
| `100` (12 SBS96 + 5 ID83) | `17` | `0.8777` | `0.9832` | `76.47%` | `0.8841` |
| `500` (12 SBS96 + 5 ID83) | `17` | `0.9879` | `0.9964` | `100.0%` | `0.9435` |
| `2000` (12 SBS96) | `12` | `0.9980` | `0.9995` | `100.0%` | `0.9962` |

---

## 3. Benchmark B — End-to-End VCF Pipeline (GRCh37, 9 Samples)

- **Status**: **Completed** (`outputs/module1/benchmark_report.json`).
- **Workflow**: Coordinate-valid synthetic GRCh37 VCFs (including a DNA-repair HRD mixture and a non-hotspot low-VAF sample) → `preprocess_variants` → GRCh37 reference allele validation → `SigProfilerMatrixGenerator` → COSMIC v3.6 matching → Stage 1 NNLS + Stage 2 Multinomial MLE → Bootstrap & Evaluation. Ground truth is never exposed to the inference pipeline. `SBS96` (`6` samples) and `ID83` (`3` samples) are evaluated independently.

### Overall Summary

| Metric | Module 1 (End-to-End VCF) | SigProfilerAssignment (`v1.1.6`) | Target |
|---|---|---|---|
| Samples evaluated | `9` (`6` SBS96 + `3` ID83) | `9` | — |
| **Mean Exposure-Vector Cosine Similarity** | **`0.9984`** | `0.9785` | `>= 0.90` |
| **Median Exposure-Vector Cosine Similarity** | **`0.9991`** | — | `>= 0.90` |
| **Fraction Achieving >= 0.90** | **`100.0%` (9/9)** | `88.89%` (8/9) | — |
| Mean Reconstruction Cosine Similarity | `0.9893` | — | — |
| Average End-to-End Runtime / Sample | `19.1428 s` | — | — |

### Performance by Signature Family

| Family | Samples | Mean Exposure Cosine | Median Exposure Cosine | Fraction >= 0.90 | Mean Reconstruction Cosine | Detection Precision | Detection Recall | SPA Mean Cosine |
|---|---|---|---|---|---|---|---|---|
| **SBS96** | `6` | **`0.9987`** | `0.9991` | `100.0%` | `0.9846` | `1.0000` | `1.0000` | `0.9694` |
| **ID83** | `3` | **`0.9978`** | `0.9991` | `100.0%` | `0.9986` | `1.0000` | `1.0000` | `0.9965` |

### Per-Sample End-to-End Results

| Sample ID | Family | Cohort Group | Burden | Exposure Cosine | Reconstruction Cosine | SPA Exposure Cosine | Runtime (s) |
|---|---|---|---|---|---|---|---|
| `E2E_single_sbs1_N500` | `SBS96` | `single_signature` | `500` | `1.0000` | `0.9947` | `0.9978` | `12.94` |
| `E2E_apobec_N500` | `SBS96` | `two_signature` | `500` | `0.9990` | `0.9990` | `0.9992` | `13.19` |
| `E2E_hrd_N1000` | `SBS96` | `dna_repair` | `1000` | `0.9992` | `0.9691` | `0.9956` | `29.07` |
| `E2E_mmrd_N1000` | `SBS96` | `dna_repair` | `1000` | `0.9961` | `0.9975` | `0.9954` | `25.37` |
| `E2E_smoking_lowvaf_N500` | `SBS96` | `low_vaf_non_hotspot` | `500` | `0.9979` | `0.9691` | `0.9989` | `32.70` |
| `E2E_flat_N1500` | `SBS96` | `mixed_flat` | `1500` | `0.9999` | `0.9785` | `0.8296` | `20.31` |
| `E2E_id1_N150` | `ID83` | `single_signature` | `150` | `1.0000` | `0.9995` | `1.0000` | `12.63` |
| `E2E_id_slippage_N200` | `ID83` | `two_signature` | `200` | `0.9991` | `0.9990` | `0.9988` | `12.87` |
| `E2E_id_smoking_N250` | `ID83` | `multi_signature` | `250` | `0.9943` | `0.9971` | `0.9909` | `13.19` |

---

## 4. Low Mutation Burden Investigation (Development Seed `777`)

An independent development-only diagnostic (`seed=777`, distinct from held-out Benchmarks A/B) evaluated burdens `N ∈ {50, 100, 200, 500, 1000}` across flat/HRD, MMRd, APOBEC, and smoking mixtures:
- **Root causes at `N <= 100`**:
  1. Stage 2 Multinomial MLE converged cleanly (`converged=True`, `fallback_used=False`) across all burdens, so failures at `N=100` (`0.8777` in Benchmark A; `0.6757` on the harder dev subset) are **not** optimization failures.
  2. Flat and collinear COSMIC v3.6 SBS96 profiles (`SBS3`~`SBS40c` `cos=0.829`, `SBS5`~`SBS40c` `cos=0.911`, `SBS6`~`SBS15` `cos=0.861`, `SBS4`~`SBS100` `cos=0.942`) exhibit weak identifiability under `N <= 100` Poisson sampling noise (both Module 1 and `SigProfilerAssignment` drop below `0.80` on `N=100` flat/HRD mixtures, recovering `> 0.99` at `N >= 500`).
- **Uncertainty safeguards verified**:
  - `src/signatures/bootstrap.py` checks **global COSMIC v3.6 spectral collinearity** (`cos >= 0.85` across all reference signatures, so masked partners like `SBS4`~`SBS100` or `SBS6`~`SBS15` are always flagged in `collinear_with`) and downgrades `family_status` to `"conditional"` whenever major signatures (`>= 0.15`) have bootstrap stability `< 0.60` or 95% CI width `>= 0.60`.

---

## 5. Automated Test Results & Real CLI Verification

- **`pytest -v`**: **`25 passed, 0 skipped`** (`84.19s`), with all GRCh37 `SigProfilerMatrixGenerator` and end-to-end VCF tests executing without skips.
- **Real CLI runs verified**:
  - **VCF** (`outputs/module1/demo_apobec_hrd/run_out/`): `DEMO_APOBEC_01` (`500` SBS96 + `30` ID83, `31` low-VAF variants preserved, missing purity/CN recorded cleanly, `28` PNG+SVG plots).
  - **MAF** (`outputs/module1/demo_maf_mmrd/run_out/`): `DEMO_MAF_MMRD_01` (`450` SBS96 + `120` ID83, `40` low-VAF and `1` `Silent` variant preserved, missing purity/CN recorded cleanly, `sbs_recon=0.9871`, `id_recon=0.9965`, `28` PNG+SVG plots).
- **Git LFS Dataset Scope**: The repository contains 21 Git LFS pointers (MC3 MAF, Cancer Hotspots MAF, STRING networks, DepMap/PRISM, TCGA ABSOLUTE segments, Reactome diagrams). None are required for Module 1 validation and remain unpulled for Modules 2–4.

---

## 6. Known Limitations (Module 1)

1. **Low mutation burden (`N <= 100`) on overlapping/flat SBS signatures**: Under `N = 100` mutations, Poisson variance limits separability between spectrally overlapping signatures (e.g. `SBS3`/`SBS5`/`SBS40a`/`SBS40c`, `SBS6`/`SBS15`/`SBS44`, and `SBS4`/`SBS100` with cosine `0.9425`); Module 1 flags these via global collinearity detection, wide-CI checks, bootstrap stability, and `conditional`/`insufficient` statuses.
2. **GRCh38 ID83 unavailability**: The collected COSMIC v3.6 ID83 archive only includes `COSMIC_v3.6_ID_GRCh37.txt`; GRCh38 runs preserve SBS96 fitting while marking ID83 as `insufficient`.
3. **Benchmark B ID83 scope**: Benchmark B ID83 end-to-end VCF mixtures are sampled over the 24 real GRCh37 1-bp `C`/`T` homopolymer channels (`1:Del`/`1:Ins`) mapped cleanly from GRCh37 coordinates.
4. **Research prototype boundary**: Signature recovery is statistical and does not diagnose clinical HRD/MMRd or recommend therapies.

---

## 7. Pending Modules (Out of Scope for Module 1)

- **Module 2** (Variant annotation, MC3 recurrence, protein network & Reactome pathway prioritization): Pending.
- **Module 3** (Clonal evolution / CCF / candidate trees): Pending.
- **Module 4** (Resistance evidence & experimental drug-response modeling): Pending.
- **Modules 5–6** (Longitudinal forecasting, clinical validation & dashboard): Pending.
