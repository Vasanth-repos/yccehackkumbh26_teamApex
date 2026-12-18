# MED-03 Module 3 — Clonal Evolution Tree & Subclonal CCF Inference

> **Scope**: Copy-number-calibrated Cancer Cell Fraction (CCF) inference, exact Binomial EM subclonal clustering, Pigeonhole & Sum-Rule candidate phylogenetic tree enumeration (**Trunk + Branches**), hierarchical tree visualizations, and anti-trap safeguards.

---

## 1. Scientific Architecture & Essential Features

1. **Purity, Ploidy & Allele-Specific Copy Number (`src/clones/copy_number.py`)**:
   - Consumes explicit `tumor_purity`, `ploidy`, `genome_doublings`, variant-level `major_copy_number` / `minor_copy_number`, custom `.seg` files (`Modal_H1`/`Modal_H2`, `major_cn`/`minor_cn`, or `Modal_Total_CN`), and local TCGA ABSOLUTE metadata (`TCGA_mastercalls.abs_tables_JSedit.fixed.txt`).
   - Guards against unpulled Git LFS pointer files via `is_git_lfs_pointer()`.
2. **Exact Binomial CCF Posterior (`src/clones/ccf_estimator.py`)**:
   - Uses $\text{VAF} = \frac{\rho \cdot m \cdot \text{CCF}}{\rho \cdot C_T + 2(1 - \rho)}$ rather than treating raw VAF as CCF.
   - Evaluates Binomial likelihood across a 101-point CCF grid $[0.01, 1.00]$ and candidate multiplicities $m \in \{1, \dots, \max(1, q_{\text{maj}})\}$.
   - Reports posterior mean, MAP, 95% credible intervals, clonal probability, multiplicity ambiguity, and evolutionary timing (`early_clonal_pre_cn_gain_or_wgd`, `clonal`, `late_clonal_post_cn_gain_or_wgd`, `subclonal`, `indeterminate`).
3. **Binomial EM Subclonal Clustering (`src/clones/clustering.py`)**:
   - Fits a Binomial mixture model directly on observed `(alt_read_count, total_depth)` parameterized through each variant's locus-specific calibration factor $\phi_i = \frac{\rho m_i}{\rho C_{T,i} + 2(1-\rho)}$.
   - Selects clone count $K$ via BIC (`bic_improvement_threshold = 6.0`), merges peaks closer than `0.12` CCF, and requires `>= 2` variants per subclone.
4. **Pigeonhole & Sum-Rule Tree Enumeration (`src/clones/tree_builder.py`)**:
   - Enforces ancestor ordering ($\text{CCF}_{\text{parent}} \ge \text{CCF}_{\text{child}} - 0.05$) and Sum Rule ($\sum_{v \in \text{children}(u)} \text{CCF}_v \le \text{CCF}_u + 0.06$).
   - Enumerates **all** valid candidate phylogenies (`linear_chain`, `branched_parallel`, `mixed_branching`, `trunk_only`), scores posterior plausibility across valid trees, renders an ASCII hierarchical Trunk-and-Branch diagram, and preserves non-uniqueness explicitly (`ambiguous_multiple_valid_trees`).
   - Maps Module 1 / Module 2 genes/pathways onto `Trunk` vs `Branches` **read-only** without altering clustering or tree selection.
5. **Hierarchical Trunk-and-Branch Visualizations (`src/clones/visualization.py`)**:
   - Produces 5 interactive Plotly HTML charts (`clonal_tree_hierarchy.html`, `candidate_trees_gallery.html`, `ccf_distribution_and_clusters.html`, `clone_ccf_forest.html`, `subclonal_architecture_ribbon.html`) plus structured `plot_data` JSON (`nodes`, `edges`, `candidate_trees`) ready for future UI enhancement.

---

## 2. Scientific Traps Mitigated

1. **Equating raw VAF with CCF**: Calibrated via purity $\rho$, copy number $C_T$, and multiplicity $m$.
2. **Silent purity / CN fabrication**: Missing purity triggers `insufficient` abstention (`ccf = None`); missing CN segments trigger `conditional` status with explicit `assumed_diploid_cn2` / `assumed_wgd_tetraploid_cn4` disclosure.
3. **WGD pre- vs post-doubling multiplicity splitting**: Enumerates $m \in [1, q_{\text{maj}}]$ so pre-WGD (`m=2`) and diploid (`m=1`) clonal mutations unify near `CCF=1.0` instead of forming phantom 50% subclones.
4. **Low-depth Binomial noise over-splitting**: Direct Binomial EM + BIC gain gate + `0.12` CCF minimum separation prevents shallow depth variance from fracturing a monoclonal trunk.
5. **Single-sample phylogenetic non-uniqueness**: Never presents one arbitrary tree as uniquely true when both linear and parallel branching satisfy the Sum Rule (`candidate_trees` + side-by-side `candidate_trees_gallery.html`).
6. **Neutral evolution low-VAF tail**: Preserves low-VAF variants rather than dropping them, while flagging diffuse passenger low-CCF clusters (`is_low_vaf_or_neutral_tail = True`).

---

## 3. Exact Execution Commands

```powershell
# 1. Run Module 3 end-to-end on a MAF/VCF + copy-number segments (+ optional Module 2 link)
.\.venv\Scripts\python.exe scripts/run_module3.py --input tests/fixtures/module3_sample_trunk_branch.maf --seg-file tests/fixtures/module3_sample_trunk_branch.seg --tumor-purity 0.78 --ploidy 2.0 --genome-build GRCh37 --module2-dir outputs/module2/demo_nonhotspot_mmrd --output-dir outputs/module3/demo_trunk_branch

# 2. Run the 10-case evolutionary & scientific trap benchmark
.\.venv\Scripts\python.exe scripts/benchmark_module3.py

# 3. Run full test suite (Modules 1 + 2 + 3)
.\.venv\Scripts\python.exe -m pytest -v
```
