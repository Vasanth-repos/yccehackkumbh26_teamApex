# MED-03 Module 4 — Clonal-Tree Drug Resistance & Adaptive Rotational Therapy Predictor

> **Scope**: Integrates Modules 1–3 with curated CIViC (1 Dec 2026) predictive evidence and cross-validated GDSC (`242,035` cell-line experiments) ML sensitivity modeling to map drug resistance onto the Trunk–Branch hierarchy and evaluate rotational vs monotherapy clonal dynamics. Strictly a preclinical research prototype, not clinically validated for patient prescription.

---

## 1. Architecture & Components

1. **CIViC Clonal-Tree Resistance Mapper (`src/resistance/civic_loader.py`)**:
   - Combines `01-Dec-2026-civic_accepted.vcf`, `01-Dec-2026-VariantSummaries.tsv`, and `01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv` (`5,030` accepted clinical entries, `2,933` predictive).
   - Evaluates separate quotas for `Sensitivity/Response` and `Resistance`/`Reduced Sensitivity` per variant so high-volume sensitivity rows never hide resistance alerts.
   - Tracks **`exact_variant_match`** separately from **`gene_level_caution`** and assigns every hit to its Module 3 clone (`C0_TRUNK` vs `C1_BRANCH`, ...).
2. **Leak-Free GDSC ML Response Predictor (`src/resistance/gdsc_model.py`)**:
   - Trained on **`242,035` GDSC dose-response assays** (`295` drugs, `969` cell lines from `archive (2).zip`).
   - Evaluated via **5-fold `GroupKFold(COSMIC_ID)`** with inside-fold Empirical-Bayes smoothed priors (zero cell-line leakage):
     - `LN_IC50` RMSE: `1.4695` (`Drug-Mean Baseline`) $\to$ **`1.3203`** (`HistGradientBoostingRegressor`), Pearson $r = 0.8784$, Spearman $\rho = 0.8298$.
     - Sensitivity Classification (`Z_SCORE <= -1.0`) AUROC: `0.5284` (Baseline) $\to$ **`0.7582`** (**`+0.2298` AUROC lift**).
   - Maps GDSC `TARGET_PATHWAY` deterministically to Module 2 prioritized Reactome pathways and incorporates Module 1 MSI state (`MSI-H` vs `MSS/MSI-L`).
3. **Evolutionary Rotational Therapy Simulator (`src/resistance/rotation_predictor.py`)**:
   - Simulates `12` relative therapy cycles across Module 3's Trunk & Branch clonal populations.
   - Models CIViC-confirmed drug resistance on specific subclones (`res_block_factor`), exposing monotherapy selective sweep / relapse vs alternating orthogonal rotational pairs (`Drug A <-> Drug B` switching every `2` cycles).
4. **Visualizations (`src/resistance/visualization.py`)**:
   - Generates `clonal_resistance_tree.html`, `monotherapy_vs_rotation_fishplot.html`, `rotational_schedule_ranking.html`, and `gdsc_model_cv_calibration.html`.

---

## 2. Exact Execution Commands

```powershell
# 1. Train & 5-fold GroupKFold-validate the GDSC ML model (cached locally)
.\.venv\Scripts\python.exe scripts/train_module4_model.py

# 2. Run Module 4 chained onto Modules 1/2/3 outputs
.\.venv\Scripts\python.exe scripts/run_module4.py --module2-dir outputs/module2/demo_nonhotspot_mmrd --module3-dir outputs/module3/demo_trunk_branch --cancer-type COADREAD --msi-status MSI-H --output-dir outputs/module4/demo_mmrd_rotation

# 3. Run Module 4 on the real TCGA LUAD clonal tree
.\.venv\Scripts\python.exe scripts/run_module4.py --module3-dir outputs/module3/real_tcga_sample/run_out --cancer-type LUAD --output-dir outputs/module4/real_tcga_luad_rotation

# 4. Run Module 4 resistance & rotational benchmark
.\.venv\Scripts\python.exe scripts/benchmark_module4.py
```
