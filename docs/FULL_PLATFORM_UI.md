# MED-03 Pan-Cancer Genomic Intelligence Workstation (Modules 1–6 & Interactive UI)

> **Research Prototype Notice**: This integrated platform combines mutational signatures, protein interaction networks, supervised subtype prediction, clonal phylogenetics, and preclinical therapeutic/resistance evidence strictly for research and decision-support exploration.

---

## 1. End-to-End Platform Architecture (`feat/v5-integrated-platform`)

```text
Input (.maf / .maf.gz / .vcf / .vcf.gz + optional .seg / purity)
  │
  ├─ Shared Variant QC & Reference Allele Validation (`src/preprocessing/`)
  │
  ├─► Module 1 (`src/signatures/`): COSMIC v3.6 SBS96 + ID83 NNLS -> Multinomial MLE -> Bootstrap CIs
  ├─► Module 2 (`src/pathways/`): STRING v12.5 Random Walk with Restart + Reactome Direct & Permuted FDR
  ├─► Module 3 (`src/prediction/`): V5 Frozen XGBoost Subtype Classifier + Dev Calibration + OOD Gate + TreeSHAP
  ├─► Module 4 (`src/clones/`): CN-Calibrated CCF + Binomial EM Clones + Pigeonhole Trunk-Branch Tree + Muller Fishplot
  ├─► Module 5 (`src/resistance/`): CIViC Clonal Resistance Mapping + GDSC ML Sensitivity + Rotational Therapy Simulation
  └─► Module 6 (`src/reporting/`): Cross-Module Biological Concordance Hub + FastAPI Workstation + Standalone HTML Export
```

---

## 2. Launching the Interactive Oncology Workstation UI

### Option A — Single-Click Live FastAPI Server (Recommended)
Run `run_dashboard.bat` or execute:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.server:app --host 127.0.0.1 --port 8050
```
Open **http://127.0.0.1:8050** in your browser to:
- Switch across pre-verified `.maf` and `.vcf` patient runs (`TCGA_05_4405_LUAD`, `TRUNK_BRANCH_BRCA`, `APOBEC_VCF_WGS`) instantaneously.
- Upload any new `.maf`, `.maf.gz`, `.vcf`, or `.vcf.gz` file via **+ Analyze MAF / VCF**, configure build (`GRCh37`/`GRCh38`), assay (`WES`/`WGS`), or purity, and track live Modules 1–6 execution progress.
- Explore 7 dedicated views:
  1. **Tumor Board & Concordance (`Module 6`)**
  2. **Mutational Signatures (`Module 1`: SBS96/ID83 spectra, 95% CIs, biological etiologies)**
  3. **Networks & Pathways (`Module 2`: STRING v12.5 evidence subnetwork, FDR Z-score bars, Reactome table)**
  4. **V5 Subtype Classifier (`Module 3`: 10-class calibrated probabilities, OOD gate diagnostics, TreeSHAP drivers, TCGA AUROC benchmark lift)**
  5. **Clonal Tree & Fishplot (`Module 4`: Interactive SVG Trunk-and-Branch Phylogenetic Tree + Nested Muller Fishplot)**
  6. **Resistance & Rotation (`Module 5`: CIViC clonal table, GDSC IC50 Z-scores, Rotational Therapy Trajectory)**
  7. **QC, Variants & Provenance**

### Option B — CLI Full Pipeline + Offline Standalone HTML
```powershell
.\.venv\Scripts\python.exe scripts/run_full_pipeline.py --input outputs/module3/heldout_patient_nonhotspot.maf --genome-build GRCh37 --assay-type WES --cancer-type LUAD --output-dir outputs/full_pipeline/TCGA_05_4405_LUAD
```
Every run automatically saves both `full_pipeline_report.json` and a self-contained single-file `dashboard.html`.
