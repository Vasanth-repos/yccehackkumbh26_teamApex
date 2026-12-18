# MED-03 Evaluation Report

> **Scope**: Module 1 (Somatic Mutational Signature Recovery) measured evaluation report. Modules 2–6 are pending implementation and marked explicitly as pending.

---

## 1. Module 1 Evaluation Configuration

- **COSMIC Version**: `3.6`
  - `COSMIC_v3.6_SBS_GRCh37.txt` (SHA-256: `282126c3ba21a2eab89b43f249865461df516891149a85e699188622f2111623`)
  - `COSMIC_v3.6_SBS_GRCh38.txt` (SHA-256: `a93e33d45fdace6e08778f80ca87c6d784da71a6eb4fa9cf7775380f6daffec7`)
  - `COSMIC_v3.6_ID_GRCh37.txt` (SHA-256: `0dd53f8f18a7c7d8f631a128300b3f52fecbda99c29bcd3f66df1ed7b9f7579b`)
- **Primary Engine**: SciPy `nnls` (Stage 1) + Constrained Multinomial MLE with BIC-LRT active-set selection & collinear exchange (Stage 2)
- **Independent Benchmark Comparator**: `SigProfilerAssignment==1.1.6` (`Analyzer.cosmic_fit`, `cosmic_version=3.6`)
- **Random Seeds**:
  - Development calibration seed: `777`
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
| Average Fit Runtime / Sample | `0.1064 s` | — | — |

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

## 3. Benchmark B — End-to-End VCF Pipeline (GRCh37)

- **Status**: Pending completion of `GRCh37.tar.gz` download (`SigProfilerMatrixGenerator` reference genome setup). Will be executed and updated immediately once `GRCh37` installation finishes.

---

## 4. Automated Test Results (`pytest`)

- Latest run: `17 passed, 4 skipped` (`4.57s`), where the `4` skipped tests require the `GRCh37` SigProfiler reference genome currently downloading.

---

## 5. Known Limitations (Module 1)

1. **Low mutation burden (`N <= 100`) on overlapping/flat SBS signatures**: Under `N = 100` mutations, Poisson variance limits separability between spectrally overlapping signatures (e.g. `SBS3`/`SBS5`/`SBS40a`, `SBS6`/`SBS15`/`SBS44`, and `SBS4`/`SBS100` with cosine `0.9425`); Module 1 mitigates false certainty via bootstrap stability checks and `conditional`/`insufficient` statuses.
2. **GRCh38 ID83 unavailability**: The collected COSMIC v3.6 ID83 archive only includes `COSMIC_v3.6_ID_GRCh37.txt`; GRCh38 runs preserve SBS96 fitting while marking ID83 as `insufficient`.
3. **Research prototype boundary**: Signature recovery is statistical and does not diagnose clinical HRD/MMRd or recommend therapies.

---

## 6. Pending Modules (Out of Scope for Module 1)

- **Module 2** (Variant annotation, MC3 recurrence, protein network & Reactome pathway prioritization): Pending.
- **Module 3** (Clonal evolution / CCF / candidate trees): Pending.
- **Module 4** (Resistance evidence & experimental drug-response modeling): Pending.
- **Modules 5–6** (Longitudinal forecasting, clinical validation & dashboard): Pending.
