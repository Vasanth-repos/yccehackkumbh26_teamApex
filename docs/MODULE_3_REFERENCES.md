# MED-03 Module 3 — Reference Datasets, Schemas, Checksums & Tooling

> All datasets and model dependencies documented below were directly verified in `C:\Users\LENOVO\Documents\YCCE_ag` on branch `feat/module-3-predictive-model`. No patient records are transmitted externally.

---

## 1. TCGA Cohort, Clinical & Quality Metadata Resources

| File | Size (bytes) | SHA-256 | Release / Source / License | Schema / Columns Used | Status / Notes |
|---|---:|---|---|---|---|
| `mc3.v0.2.8.PUBLIC.maf.gz` | `753,339,089` | `cb0caa0e3a80a24cc4ccaaacc95c690a4032cc87c8ac78519a5b33f3aa3f6b81` | TCGA PanCanAtlas MC3 v0.2.8 Public Release (Ellrott et al., *Cell Systems* 2018; NIH/NCI GDC Open Access) | `Tumor_Sample_Barcode`, `Hugo_Symbol`, `Chromosome`, `Start_Position`, `End_Position`, `Reference_Allele`, `Tumor_Seq_Allele2`, `Variant_Classification`, `Variant_Type`, `NCBI_Build`, `FILTER`, `t_depth`, `t_alt_count` | Present locally (gzip-compressed MAF) |
| `TCGA-CDR-SupplementalTableS1.xlsx` | `2,945,129` | `ea594c0fbb6731477c7ac511fab449ca9c38b0d42d269591ed9f5c4090e75a5a` | TCGA Pan-Cancer Clinical Data Resource v1.0 (Liu et al., *Cell* 2018; Open Supplemental Data) | `bcr_patient_barcode`, `type`, `histological_type`, `Redaction` | Present locally; source of the frozen 10-class `histological_type` target |
| `merged_sample_quality_annotations.tsv` | `8,542,983` | `eec72b93f3f851628cc3695fa4d270540d0088f87ea2955c1accd` | TCGA PanCanAtlas Sample QC Whitelist Annotations (NCI GDC Open Access) | `aliquot_barcode`, `patient_barcode`, `Do_not_use` | Present locally; excludes flagged aliquots (`Do_not_use == True`) |
| `coadread_tcga_pan_can_atlas_2018.tar` | `133` (pointer) | — | cBioPortal TCGA PanCanAtlas 2018 (Git LFS pointer) | — | Not pulled (`TCGA MC3` + `TCGA-CDR` already provide complete curated cohort labels & WES calls) |
| `luad_tcga_pan_can_atlas_2018.tar` | `133` (pointer) | — | cBioPortal TCGA PanCanAtlas 2018 (Git LFS pointer) | — | Not pulled (already covered within `mc3.v0.2.8.PUBLIC.maf.gz`) |

- **Upstream Git Integration Dependency**: Branched directly from `feat/module-2-pathway-aggregation` (`3dc5a70`), which includes verified Module 1 (`feat/module-1-signature-recovery`) and Module 2 implementations without modifying or merging teammate branches prematurely.

---

## 2. Upstream Module Dependencies

### Module 1 (`src/signatures/`, COSMIC v3.6 + `SigProfilerMatrixGenerator==1.6.0`)
- Genome build: `GRCh37`, assay: `WES` (`exome=True`).
- Signature decomposition features (`126` ordered columns):
  - `101` normalized COSMIC v3.6 `SBS96` signature exposures (`m1_SBS1`, ..., `m1_SBS109`).
  - `25` normalized COSMIC v3.6 `ID83` signature exposures (`m1_ID1`, ..., `m1_ID25`).
- Zero vs. unavailable separation: when a mutation class is insufficient/unavailable, exposure features remain explicit `NaN` rather than fabricated `0.0`.

### Module 2 (`src/pathways/`, STRING v12.5 + Reactome `R-HSA-*`)
- Network propagation: Random Walk with Restart (`r = 0.50`, `tolerance = 1e-6`, `max_iterations = 1000`) over STRING v12.5 `Homo sapiens` (`9606`, `combined_score >= 700`) CSR graph (`19,699` nodes, `282,864` undirected edges).
- Pathway features (`5,748` ordered columns across `2,874` Reactome pathways):
  - `m2_pw_<R-HSA-ID>_net`: length-normalized propagated pathway score (`RWR` without Monte Carlo permutation overhead during cohort feature extraction).
  - `m2_pw_<R-HSA-ID>_dir`: functionally weighted direct mutated pathway hit score.

---

## 3. Open-Source Libraries Integrated

- `xgboost==3.4.1` (`XGBClassifier`, `objective="multi:softprob"`, `tree_method="hist"`, JSON model serialization)
- `scikit-learn==1.10.0` (`StratifiedGroupKFold`, `SimpleImputer`, `LogisticRegression`, `roc_auc_score`, `f1_score`, `balanced_accuracy_score`, `log_loss`, `permutation_importance`)
- `scipy==1.18.1` (`scipy.special.softmax`, `scipy.optimize.minimize_scalar` for dev-fitted temperature scaling)
- `shap==0.54.1` (`shap.TreeExplainer` for per-sample signature & pathway contribution attribution)
- `pyarrow==26.0.1` (`features.parquet` typed columnar storage)
- `pandas==3.1.2`, `numpy==2.5.5`, `duckdb==2.0.1`, `plotly==7.2.0`, `matplotlib==3.11.2`, `PyYAML==6.0.5`, `pytest==9.2.0`

---

## 4. Predefined Frozen Top-10 Canonical Oncogene Baseline

Ten canonical cancer driver genes (`configs/module3.yaml::top10_oncogenes.genes`), frozen prior to held-out test evaluation:

`KRAS`, `NRAS`, `HRAS`, `BRAF`, `EGFR`, `PIK3CA`, `ERBB2`, `MYC`, `AKT1`, `KIT`

Each indicator is encoded as `1.0` (at least one retained non-synonymous somatic mutation in the gene), `0.0` (no non-synonymous mutation detected in an annotated coding call set), or `NaN` (gene symbol annotations completely missing).
