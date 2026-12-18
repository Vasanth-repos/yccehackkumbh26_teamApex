# MED-03 Module 3 — Frozen Supervised Cancer Subtype Prediction (V5)

> **Research Prototype Disclaimer**: Module 3 is a research predictive modeling engine evaluating biological representation value against a canonical Top-10 oncogene presence baseline. It is **not** a clinically validated diagnostic system. Calibrated probabilities and SHAP feature attributions reflect computational associations on TCGA WES data rather than clinical causality.

---

## 1. Prediction Task & Cohort Construction

- **Task**: 10-class supervised multiclass classification (`XGBClassifier`, `objective="multi:softprob"`) over curated human cancer histological subtypes (`TCGA-CDR-SupplementalTableS1.xlsx`, column `histological_type`).
- **Supported Classes (`10`)** and Patient Counts (`3,222` unique patients):
  1. `Infiltrating Ductal Carcinoma`: `679`
  2. `Lung Adenocarcinoma`: `500`
  3. `Lung Squamous Cell Carcinoma`: `477`
  4. `Endometrioid endometrial adenocarcinoma`: `395`
  5. `Kidney Clear Cell Renal Carcinoma`: `356`
  6. `Kidney Papillary Renal Cell Carcinoma`: `266`
  7. `Astrocytoma`: `153`
  8. `Infiltrating Lobular Carcinoma`: `144`
  9. `Oligodendroglioma`: `141`
  10. `Serous endometrial adenocarcinoma`: `111`
- **Cohort Filtering & Leakage Prevention (`scripts/prepare_training_cohort.py`)**:
  - Total MC3 barcodes scanned: `10,295` (`GRCh37`).
  - Excluded records: `14,486` (`6,818` no eligible CDR label, `6,431` excluded/low-N classes, `925` missing/ambiguous histology, `240` `<30` mutations, `57` redacted, `15` duplicate patient aliquots keeping highest mutation burden).
  - Patient-grouped 7-fold `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)` split:
    - **Training**: `2,301` patients (`~71.4%`)
    - **Development**: `460` patients (`~14.3%`)
    - **Held-Out Test**: `461` patients (`~14.3%`)
    - Verified **zero `patient_id` overlap** across all splits (`train ∩ dev = ∅`, `train ∩ test = ∅`, `dev ∩ test = ∅`).

---

## 2. Reproducible Upstream Feature Architecture

For each eligible MC3 patient (`scripts/build_module3_features.py`, `runtime=1003.06s`):
- **Module 1 Features (`126`)**: `101` normalized COSMIC v3.6 `SBS96` exposures + `25` normalized `ID83` exposures via Stage 1 NNLS + Stage 2 Multinomial MLE refinement (`SigProfilerMatrixGenerator` WES exome mode). Note: `56` structural-length (`>200 bp`) MC3 INDEL records across the cohort were omitted solely from SPMG INDEL VCF batching to prevent upstream $O(L^2)$ microhomology stalls while preserving all coding consequences for Module 2 and baseline extraction. `NaN` explicitly marks insufficient mutation classes rather than fabricating `0.0`.
- **Module 2 Features (`5,748`)**: `2,874` Reactome RWR network scores (`m2_pw_<R-HSA-ID>_net`, STRING v12.5 CSR `r=0.50`) + `2,874` Reactome direct weighted scores (`m2_pw_<R-HSA-ID>_dir`). Mean gene mapping coverage: `88.47%`.
- **Training-Only Feature Selection**: Zero-variance columns dropped and top `600` pathway features selected strictly using `X_train, y_train` ANOVA F-statistics (`fit_train_only_feature_selector`), yielding **`726` frozen model features** (`126` M1 + `600` M2, `selected_feature_schema_sha256: 9e1a26bd00dca77b71194a1a66d00e8a655353a08e081c9aeb7ecffd4fa21699`).

---

## 3. Model Selection, Calibration & OOD Gating

- **Selected Model E Hyperparameters (tuned strictly on `dev` mlogloss)**: `n_estimators=500`, `max_depth=3`, `learning_rate=0.06`, `min_child_weight=5`, `subsample=0.85`, `colsample_bytree=0.40`, `reg_alpha=0.2`, `reg_lambda=1.5`, `best_iteration=280`, class-balanced sample weights (`compute_sample_weight("balanced", y_train)`).
- **Development Temperature Calibration**: Scalar `T = 0.977175` reduced `dev` ECE from `0.0626` to `0.0497` (`dev` mlogloss `0.9040 -> 0.9038`).
- **Frozen Scope-Aware Inference Gate (`configs/module3.yaml` + `dev` quantiles)**:
  - Rejects incompatible builds (`GRCh38` / non-`GRCh37` WES) as `invalid_input`.
  - Flags `<15` SBS mutations, `<40%` M2 gene coverage, or `>35%` missing selected features as `insufficient_features` (`abstained`).
  - Flags `feature_distance_z > 5.0744` (`dev 99.5%`) or `prediction_entropy > 1.8472` (`dev 99%`) as `out_of_distribution` (`abstained`).
  - Separates `supported_prediction` (`max_prob >= 0.50`, `SBS >= 30`) from `conditional_prediction` (`0.35 <= max_prob < 0.50`).

---

## 4. Held-Out Test Evaluation (`N_test = 461`)

| Model Variant | Macro OVR AUROC | Macro F1 | Balanced Acc | LogLoss | Brier | ECE | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| `MODEL_A_Top10_LogReg` | `0.6454` | `0.1542` | `0.2169` | `2.1415` | `0.8525` | `0.0327` | `100.00%` |
| `MODEL_B_Top10_XGBoost` | `0.6953` | `0.1474` | `0.1831` | `1.8822` | `0.7889` | `0.0291` | `100.00%` |
| `MODEL_C_M1_Signatures_Only` | `0.8756` | `0.4257` | `0.4419` | `1.4204` | `0.6617` | `0.0566` | `100.00%` |
| `MODEL_D_M2_Pathways_Only` | `0.9288` | `0.6456` | `0.6254` | `1.0317` | `0.4880` | `0.0664` | `100.00%` |
| `MODEL_E_Combined_Uncalibrated` | `0.9465` | `0.6617` | `0.6458` | `0.9205` | `0.4424` | `0.0556` | `100.00%` |
| **`MODEL_E_Combined_Calibrated`** | **`0.9464`** | **`0.6617`** | **`0.6458`** | **`0.9206`** | **`0.4423`** | **`0.0515`** | **`100.00%`** |
| `MODEL_E_Selective_Supported` | `0.9560` | `0.6799` | `0.6699` | `0.8490` | `0.4153` | `0.0365` | `88.94%` |

- **Predictive Lift (300 patient-grouped bootstrap resamples)**:
  - vs. `MODEL_A_Top10_LogReg`: **`+0.3011` AUROC** (`95% CI [0.2725, 0.3315]`).
  - vs. `MODEL_B_Top10_XGBoost`: **`+0.2512` AUROC** (`95% CI [0.2242, 0.2769]`).
- **Held-Out Test OOD Gate Counts (`461`)**: `supported_prediction=319`, `conditional_prediction=91`, `insufficient_features=45`, `out_of_distribution=6`.

---

## 5. Exact Reproduction & Inference Commands

```powershell
# 1. Cohort harmonization & patient-grouped 70/15/15 split
.\.venv\Scripts\python.exe scripts/prepare_training_cohort.py

# 2. Extract real Module 1 + Module 2 + Top-10 Oncogene features
.\.venv\Scripts\python.exe -u scripts/build_module3_features.py

# 3. Train Models A-E, calibrate on dev, freeze artifacts, evaluate held-out test
.\.venv\Scripts\python.exe -u scripts/train_module3.py

# 4. Print frozen held-out benchmark summary
.\.venv\Scripts\python.exe scripts/benchmark_module3.py

# 5. Run standalone unseen MAF/VCF inference (or precomputed --module1-dir / --module2-dir)
.\.venv\Scripts\python.exe scripts/run_module3.py --input <path/to/sample.maf> --genome-build GRCh37 --assay-type WES --output-dir outputs/module3/sample_run
```

---

## 6. Known Limitations

1. Trained strictly on TCGA Pan-Cancer **GRCh37 Whole-Exome Sequencing (WES)** (`mc3.v0.2.8.PUBLIC.maf.gz`); non-GRCh37 builds fail the compatibility gate (`invalid_input`), and WGS intergenic calls or low-burden samples (`<15` SBS) trigger `insufficient_features`.
2. Classes represent curated histological subtypes rather than expression-derived PAM50/CMS subtypes because matched RNA-seq subtypes are not bundled locally.
3. Optional experimental cell-line IC50 regression (GDSC/DepMap) is out of scope for this frozen diagnostic subtype release and left for downstream translational exploration.
