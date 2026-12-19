# Pan-Cancer Genomic Intelligence Engine

## Overview

A research-oriented bioinformatics system that analyzes patient somatic mutations beyond fixed hotspot panels. It integrates mutation annotation, mutational signature decomposition, protein interaction networks, pathway impact prioritization, clonal evolution inference and drug resistance evidence.

The initial reference cohort is TCGA's 33 cancer types. Coverage does not imply validated predictions for every cancer subtype. This is a proposed research prototype, not an autonomous diagnostic or treatment system.

## Objectives

1. Identify recurrent and rare somatic variants.
2. Decompose mutation spectra into reference mutational signatures.
3. Prioritize pathways potentially affected by multiple mutations.
4. Infer subclonal populations and candidate evolutionary trees.
5. Retrieve known drug resistance evidence and investigate future resistance hypotheses.
6. Report evidence provenance, uncertainty and insufficient-data conditions.

## Dataset inventory and mapping

| Dataset | Required resources | Purpose | Role |
|---|---|---|---|
| [TCGA MC3](https://gdc.cancer.gov/about-data/publications/mc3-2017) | `mc3.v0.2.8.PUBLIC.maf.gz` | Patient mutations, cohort frequencies, read counts where available | Primary input / reference |
| Cancer Hotspots | `hotspots(Per Allele).csv` | Recurrent protein substitutions and tumour-type composition | Lookup |
| [TCGA Clinical](https://gdc.cancer.gov/about-data/publications/pancanatlas) | `TCGA-CDR-SupplementalTableS1.xlsx`, follow-up and sample quality annotations | Cancer type, clinical outcomes and sample QC | Metadata / evaluation |
| [Ensembl VEP](https://github.com/Ensembl/ensembl-vep) | Matching GRCh37 software and cache | Transcript and variant consequence annotation | Feature generation |
| [dbNSFP](https://sites.google.com/site/jpopgen/dbNSFP) | Compatible functional prediction tables | SIFT, PolyPhen and other variant impact scores | Optional features |
| [STRING](https://string-db.org/cgi/download) | Human detailed functional and physical links, protein info, aliases, enrichment terms | Protein association graph and gene-to-protein mapping | Knowledge base |
| [Reactome](https://reactome.org/download-data) | Pathway gene sets, pathway list, hierarchy, UniProt mappings, complexes, EWAS | Gene/protein-to-pathway and reaction mapping | Knowledge base |
| [COSMIC Signatures](https://cancer.sanger.ac.uk/signatures/downloads/) | SBS96, DBS78, ID83; optional CN48 | Reference mutation spectra | Mathematical reference |
| [hg19](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/) | `hg19.fa.gz` | Reference alleles and sequence context | Sequence reference |
| [TCGA ABSOLUTE](https://gdc.cancer.gov/about-data/publications/pancanatlas) | `TCGA_mastercalls.abs_segtabs.fixed.txt`, `TCGA_mastercalls.abs_tables_JSedit.fixed.txt`, gene-level CNA | Local copy number, purity, ploidy | Clonal inference input |
| [TRACERx](https://zenodo.org/records/7822002) | Processed evolution data; [metastasis data](https://zenodo.org/records/7649257) | Multi-region mutation clusters and evolutionary benchmarks, where provided | Validation |
| [CIViC](https://civicdb.org/releases/main) | Features, Variants, Molecular Profiles, Accepted EID, Variant Groups, Accepted AID TSVs and accepted VCF | Curated mutation–drug evidence | Clinical knowledge base |
| [GDSC](https://cellmodelpassports.sanger.ac.uk/downloads/gdsc) | GDSC1/2 IC50, compound annotations, model metadata, mutations and CNA | Experimental drug response | Supervised training |
| [DepMap](https://depmap.org/portal/data_page/?tab=allData) | Model and profile metadata, somatic mutations, CNA, expression, CRISPR gene effect/dependency; optional PRISM | Gene dependencies and experimental vulnerabilities | Features / experimental targets |
| [Cell Model Passports](https://cellmodelpassports.sanger.ac.uk/downloads) | Model/gene lists, Mutations All, RNA-seq, CNV, fitness scores | Complementary cell-line genomic and functional data | Integration / validation |
| [GENIE BPC](https://www.synapse.org/genie) | Genomic profiles, treatment histories, outcomes and repeat sequencing where available | Clinical response and temporal risk evaluation | Clinical development / validation |
| [GSE186901](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE186901) and other longitudinal studies | Study-specific expression or genomic profiles and treatment metadata | Treatment-associated molecular changes | Conditional temporal validation |

The table describes the intended data sources. The inventory below lists files actually present in this repository; resources named only in the table or later sections are still planned. Avoid duplicate GDSC/DepMap/Cell Model Passports records.

### Files currently in this repository

All paths are relative to the repository root. Large files are stored with Git LFS.

| Source | Collected files | Use |
|---|---|---|
| TCGA mutations and hotspots | `mc3.v0.2.8.PUBLIC.maf.gz`<br>`cancerhotspots.v2.maf.gz`<br>`hotspots(Per Allele).csv`<br>`hotspots_v2(SNV-hotspots).csv`<br>`hotspots_v3(Hotspot_Residues).csv` | Somatic variants and recurrent mutation lookups. |
| TCGA clinical and copy number | `TCGA-CDR-SupplementalTableS1.xlsx`<br>`merged_sample_quality_annotations.tsv`<br>`broad.mit.edu_PANCAN_Genome_Wide_SNP_6_whitelisted.seg`<br>`TCGA_mastercalls.abs_segtabs.fixed.txt`<br>`TCGA_mastercalls.abs_tables_JSedit.fixed.txt` | Outcomes, sample quality, copy-number segments, purity and ploidy. |
| TCGA cancer-specific packages | `coadread_tcga_pan_can_atlas_2018.tar`<br>`luad_tcga_pan_can_atlas_2018.tar`<br>`LINK_TO_MUTATIONAL_DATA.txt` | COAD/READ and LUAD project archives; the text file is a pointer to mutation data. Verify archive contents before use. |
| STRING baseline | `baseline_requirements/9606.protein.links.v12.5.txt.gz`<br>`baseline_requirements/9606.protein.physical.links.detailed.v12.5.txt.gz`<br>`baseline_requirements/9606.protein.info.v12.5.txt.gz`<br>`baseline_requirements/9606.protein.aliases.v12.5.txt.gz`<br>`baseline_requirements/9606.protein.enrichment.terms.v12.5.txt.gz` | Human protein associations, identifiers and enrichment terms. |
| STRING advanced | `Advanced_features/9606.protein.regulatory.links.detailed.v12.5.txt.gz`<br>`Advanced_features/9606.protein.regulatory.events.v12.5.txt.gz`<br>`Advanced_features/9606.protein.network.embeddings.v12.5.h5`<br>`Advanced_features/9606.protein.sequence.embeddings.v12.5.h5`<br>`Advanced_features/9606.clusters.proteins.v12.5.txt.gz`<br>`Advanced_features/9606.clusters.info.v12.5.txt.gz`<br>`Advanced_features/9606.clusters.tree.v12.5.txt.gz` | Regulatory links, embeddings and protein clusters. |
| Reactome | `ReactomePathways.txt`<br>`ReactomePathwaysRelation.txt`<br>`ReactomePathways.gmt.zip`<br>`Complex_2_Pathway_human.txt`<br>`Ewas2Pathway_human.txt`<br>`diagrams.svg.tgz` | Pathway names, hierarchy, gene sets, complex/EWAS links and diagrams. |
| COSMIC signatures | `COSMIC_catalogue-signatures_SBS96_v3.6.zip`<br>`COSMIC_catalogue-signatures_DBS78_v3.6.zip`<br>`COSMIC_catalogue-signatures_ID83_v3.6.zip`<br>`COSMIC_catalogue-signatures_SV32_v3.6.zip` | SBS96, DBS78, ID83 and structural-variant signature references. The SBS96 archive contains GRCh37 and GRCh38 tables; ID83 contains a GRCh37 table. |
| CIViC (1 Dec 2026) | `01-Dec-2026-FeatureSummaries.tsv`<br>`01-Dec-2026-VariantSummaries.tsv`<br>`01-Dec-2026-MolecularProfileSummaries.tsv`<br>`01-Dec-2026-AcceptedClinicalEvidenceSummaries.tsv`<br>`01-Dec-2026-VariantGroupSummaries.tsv`<br>`01-Dec-2026-AcceptedAssertionSummaries.tsv`<br>`01-Dec-2026-civic_accepted.vcf` | Curated molecular and clinical evidence. |
| GDSC | `GDSC1_fitted_dose_response_27Oct23.xlsx`<br>`GDSC2_fitted_dose_response_27Oct23.xlsx`<br>`Cell_Lines_Details.xlsx`<br>`archive (2).zip` | Cell-line dose response and metadata. The archive contains `GDSC_DATASET.csv`, `GDSC2-dataset.csv`, `Compounds-annotation.csv` and another copy of `Cell_Lines_Details.xlsx`; avoid counting that copy twice. |
| DepMap and PRISM | `Model.csv`<br>`OmicsProfiles.csv`<br>`OmicsSomaticMutations.csv`<br>`Repurposing_Public_24Q2_LFC.csv`<br>`Repurposing_Public_24Q2_Cell_Line_Meta_Data.csv`<br>`Repurposing_Public_24Q2_Treatment_Meta_Data.csv` | Cell-line identity, mutations and PRISM response/metadata. |

Planned resources not present include the GRCh37 reference genome, VEP cache/software, dbNSFP tables, TRACERx benchmarks, GENIE BPC data, and several copy-number, expression and dependency files named below. Verify release compatibility and file schemas before joining datasets.

## Individual dataset and file purposes
This inventory expands the dataset mapping above. Entries are discussed or proposed resources, not a verified list of downloaded files. Names may vary by release; controlled-access resources require authorization.
### 1. TCGA patient and mutation data
| File or resource | Specific project purpose |
|---|---|
| MC3 MAF | Patient-level somatic variants, cohort frequencies, mutation read counts and rare variant candidates. |
| Cancer Hotspots – Per Allele | Recognize recurrent protein substitutions; absence is not evidence of harmlessness. |
| TCGA CDR | Cancer type, clinical endpoints and outcome associations. |
| Clinical follow-up | Longitudinal clinical outcomes where available. |
| Sample quality annotations | Identify samples unsuitable for reliable analysis. |

### 2. STRING protein networks
| File or resource | Specific project purpose |
|---|---|
| protein.links.detailed | Weighted functional association graph. |
| protein.physical.links.detailed | Physical protein associations. |
| protein.info | Protein identifiers and descriptions. |
| protein.aliases | Map gene symbols and external identifiers to STRING IDs. |
| protein.enrichment.terms | Functional annotations for enrichment. |
| protein.regulatory.links.detailed | Regulatory relationships where supported. |
| protein.regulatory.events | Specific regulatory events where available. |
| protein.network.embeddings | Optional graph ML features. |
| protein.sequence.embeddings | Optional sequence-based ML features. |
| clusters.proteins | Protein community membership. |
| clusters.info | Community descriptions. |
| clusters.tree | Community hierarchy. |

### 3. Reactome pathways
| File or resource | Specific project purpose |
|---|---|
| Complete List of Pathways | Pathway IDs and names. |
| Pathways Hierarchy Relationship | Parent and child pathways. |
| Reactome Pathways Gene Set | Gene-to-pathway membership and enrichment. |
| Complexes to Pathways (Human) | Protein complex participation. |
| EWAS to Pathways (Human) | Specific molecular forms and annotated variants. |
| UniProt to All Pathways | Protein-to-pathway mapping. |
| UniProt to All Reactions | Protein-to-reaction mapping. |
| Protein Role Reaction | Reaction roles where available. |
| Disease Variant EWAS Mapping | Known disease-associated molecular forms where available. |

### 4. COSMIC and reference genome
| File or resource | Specific project purpose |
|---|---|
| SBS96 | Single-base substitution signature fitting. |
| DBS78 | Double-base substitution signature fitting. |
| ID83 | Insertion/deletion signature fitting. |
| CN48 | Optional copy-number signature analysis with suitable segments. |
| Signature aetiology | Explain known or proposed mutational processes. |
| hg19.fa.gz | Validate reference alleles and extract sequence context for GRCh37 variants. |

### 5. Ensembl VEP and dbNSFP
| File or resource | Specific project purpose |
|---|---|
| GRCh37 VEP cache | Transcript and consequence annotations. |
| VEP software | Annotate normalized patient variants using a matching cache release. |
| dbNSFP | Optional functional prediction and conservation features. |
| SIFT / PolyPhen | Estimate potential effects of amino acid substitutions; not proof of pathogenicity. |
| Conservation scores | Identify evolutionarily conserved positions. |

### 6. TCGA ABSOLUTE and copy number
| File or resource | Specific project purpose |
|---|---|
| TCGA_mastercalls.abs_segtabs.fixed.txt | Local allele-specific copy number. |
| TCGA_mastercalls.abs_tables_JSedit.fixed.txt | Tumour purity and ploidy. |
| all_thresholded.by_genes_whitelisted.tsv | Gene-level amplification and deletion. |
| MC3 read counts | Estimate VAF; combine with purity, local copy number and mutation multiplicity to infer CCF. |

### 7. TRACERx
| File or resource | Specific project purpose |
|---|---|
| figurecode.zip | Reproduce published tumour evolution analyses and benchmark available processed data. |
| metsFigures.zip | Investigate metastatic evolution. |
| Multi-region WES | Compare mutations across tumour regions. |
| Multi-region RNA sequencing | Compare expression across regions. |
| Longitudinal ctDNA | Track detectable variants over time. |
| Published clonal assignments | Benchmark clustering. |
| Published phylogenetic trees | Benchmark candidate tree inference; primarily lung cancer. |

### 8. CIViC
| File or resource | Specific project purpose |
|---|---|
| Features TSV | Gene and molecular feature metadata. |
| Variants TSV | Specific variant annotations. |
| Molecular Profiles TSV | Single and combined variant profiles. |
| Accepted EID TSV | Reviewed clinical evidence, including predictive resistance and sensitivity evidence. |
| Variant Groups TSV | Related variant groups. |
| Accepted AID TSV | Reviewed clinical assertions. |
| Accepted Variants VCF | Coordinate-based matching after assembly and allele normalization. |

### 9. GDSC
| File or resource | Specific project purpose |
|---|---|
| GDSC1 IC50 Data | Experimental response training labels. |
| GDSC2 IC50 Data | Additional experimental response labels; account for assay differences. |
| Compound Annotation | Drug identifiers, targets and mechanisms. |
| Model List | Cell-line and cancer type mapping. |
| Mutations All | Full reported mutation features. |
| Mutations Summary | Known driver mutation features. |
| CNV Gene Data | Copy-number features. |

### 10. DepMap
| File or resource | Specific project purpose |
|---|---|
| Model.csv | Cell-line identity and cancer type. |
| OmicsSomaticMutations.csv | Somatic mutation features. |
| OmicsCNGeneWGS.csv | Gene copy-number features. |
| CRISPRGeneEffect.csv | Growth effects of gene knockout. |
| CRISPRGeneDependency.csv | Dependency probabilities. |
| Gene Expression TPM | Expression and pathway activity features. |
| OmicsProfiles.csv | Map omics profiles to model identifiers. |
| PRISM LFC | Optional experimental drug response labels. |
| PRISM Treatment Info | Drug and treatment metadata. |
| PRISM Cell Line Info | Cell-line mapping. |

### 11. Sanger Cell Model Passports
| File or resource | Specific project purpose |
|---|---|
| Model List | Cell-line identification. |
| Model Dataset Availability | Check available modalities for each model. |
| Gene List | Gene identifier mapping. |
| Cancer Driver Genes | Known driver gene annotation. |
| Cancer Driver Mutations | Known driver variant annotation. |
| Mutations All | Rare and non-driver mutation features. |
| RNA-Seq Summary | Expression features. |
| CNV Gene Data WGS | Genome-derived copy-number features. |
| CNV Gene Data WES | Exome-derived copy-number features. |
| CRISPR Fitness Scores | Gene knockout effects. |
| Target Priority Scores | Candidate target prioritization. |
| Supplementary Information | Experiment metadata. |

### 12. GENIE BPC and longitudinal studies
| File or resource | Specific project purpose |
|---|---|
| Patient genomic profiles | Clinical variant matching. |
| Treatment history and dates | Construct therapy exposure timelines. |
| Disease progression and follow-up | Evaluate clinical outcomes and time-to-event models. |
| Repeated sequencing | Identify acquired mutations where available. |
| GSE186901 | Investigate treatment-associated expression changes after verifying study design. |
| Pre/post-treatment samples | Compare molecular states across treatment. |
| Resistant tumour samples | Investigate resistance-associated mechanisms. |
| Serial genomic samples | Evaluate temporal variant and subclone changes where supported. |

### Integration safeguards
- Use STRING associations and Reactome membership to prioritize pathway hypotheses, not to prove pathway collapse.
- Fit COSMIC signatures only with sufficient mutation counts and compatible reference contexts.
- Infer candidate clonal trees rather than a unique history from single-time-point bulk data.
- Keep CIViC clinical evidence separate from GDSC/DepMap experimental predictions.
- Deduplicate overlapping cell-line datasets; do not treat shared experiments as independent validation.
- GENIE and longitudinal studies support clinical evaluation only where relevant endpoints and temporal data exist.
- Verify file schemas, releases, licensing and actual download status before implementation.

## System architecture

```mermaid
flowchart TD
 A[Patient MAF or VCF] --> B[QC and variant normalization]
 B --> C[Mutation annotation: MC3, Hotspots, VEP]
 B --> D[Signature fitting: hg19, COSMIC]
 C --> E[Protein graph: STRING]
 E --> F[Pathway prioritization: Reactome]
 B --> G[Clonal inference: read counts, purity, CNA]
 G --> H[Candidate trees: TRACERx benchmarks]
 C --> I[Resistance evidence: CIViC]
 F --> J[Experimental response: GDSC, DepMap]
 H --> K[Integrated evidence report]
 D --> K
 F --> K
 I --> K
 J --> K
 L[GENIE BPC and longitudinal studies] --> M[Clinical and temporal validation]
 M --> K
```

## Module specifications

### 1. Mutation intelligence
- Input: normalized variants, cancer type, sample identifiers and read counts.
- Use MC3 for cancer-specific recurrence frequencies with appropriate sample denominators; distinguish rare from merely absent in the hotspot catalogue.
- Match hotspots using compatible gene, transcript and protein substitution identifiers.
- Annotate consequences using VEP and optional dbNSFP. Preserve conflicting predictions and missing scores.
- Output: variant table, recurrence estimates, functional annotations and prioritized candidates. Functional predictions do not establish pathogenicity.

### 2. Mutational signature decomposition
- Validate reference alleles against the matching genome assembly; extract trinucleotide context for SBS96.
- Construct mutation count vectors and fit non-negative contributions using COSMIC references and SigProfilerAssignment or NNLS.
- Use exome-appropriate signatures/opportunity correction; only fit DBS, ID or CN signatures when suitable inputs exist.
- Output: signature contributions, reconstruction error, stability and uncertainty. Abstain for insufficient mutation counts or poor fits. Signatures do not prove individual exposures.

### 3. Protein network and pathway intelligence
- Map variants to genes and proteins through stable identifiers; retain mapping ambiguity.
- Build separate functional association and physical interaction graphs from STRING; retain evidence scores and provenance.
- Map affected genes/proteins to Reactome pathways and reactions.
- Apply enrichment tests using an appropriate callable-gene background and multiple-testing correction. Explore network propagation and functional-impact weighting with sensitivity analysis.
- Output: ranked potentially affected pathways, contributing variants, interaction neighborhoods and evidence. Association confidence is not mutation damage severity; pathway collapse requires independent functional support.

### 4. Clonal evolution
- Compute VAF = alternate read count / total depth where valid.
- Combine local allele-specific copy number, tumour purity and mutation multiplicity to estimate cancer cell fractions with uncertainty.
- Cluster mutations using PyClone-VI or a comparable method; infer candidate trees using Pairtree or an appropriate phylogenetic method.
- Benchmark against TRACERx multi-region data and simulations. Report alternative plausible trees rather than inventing a unique history.
- Output: clone clusters, estimated prevalence, candidate trees and uncertainty. Low-frequency clones may be absent from filtered MAFs; missing read counts or purity can prevent inference.

### 5. Drug resistance intelligence
- Retrieve accepted CIViC evidence by normalized variant, molecular profile, disease, therapy and evidence direction. Preserve conflicting evidence and citations.
- Join GDSC drug response measurements with compatible cell-line genomic features. Train baseline regularized regression, random forest or XGBoost models against IC50/AUC, not arbitrary clinical resistance labels.
- Use DepMap CRISPR gene effects and dependencies to investigate potential vulnerabilities and bypass pathways.
- Output: known resistance/sensitivity associations, experimental response estimates and candidate mechanisms. No evidence is not evidence of sensitivity.

### 6. Longitudinal forecasting and clinical validation
- Construct timelines from GENIE BPC and suitable longitudinal studies: baseline genomic profile, treatment exposure, follow-up and repeat sequencing where available.
- Define prediction time, outcome, censoring and eligible cohorts before training. Use time-to-event or temporal models only when adequate data exist.
- Distinguish progression from proven molecular resistance. Expression-only studies cannot establish mutation acquisition.
- Output: calibrated risk estimates for validated cohorts or an explicit insufficient-evidence result. TRACERx is mainly lung cancer; GENIE BPC covers selected cancers, not all 33 TCGA types.

## Integration keys

| Join | Key |
|---|---|
| MC3 ↔ clinical | TCGA patient barcode |
| MC3 ↔ ABSOLUTE | Sample identifier and genomic locus |
| MC3 ↔ VEP / CIViC | Assembly, chromosome, position, REF, ALT; normalize alleles |
| MC3 ↔ hotspots | Gene, compatible transcript and protein change |
| VEP ↔ STRING ↔ Reactome | Verified Ensembl / UniProt / gene identifiers |
| MC3 ↔ COSMIC | Reference sequence context |
| GDSC ↔ DepMap / Passports | Verified COSMIC, Cellosaurus or model ID crosswalk |
| GENIE ↔ treatment records | Study-specific patient ID and dates |

Never join patient IDs to cell-line IDs as if they describe the same individual. Harmonize features at the biological or model level instead. Track genome builds, releases, source identifiers and mapping failures.

## Proposed technology stack

- Python, Polars/Pandas, DuckDB and Parquet for data processing.
- NetworkX for initial graph analysis; optional graph database for larger queries.
- VEP, SigProfilerAssignment, PyClone-VI and Pairtree for specialized bioinformatics.
- scikit-learn, XGBoost and survival-analysis libraries for statistical models.
- FastAPI and a web dashboard for research workflows and report generation.

## Implemented repository structure

```text
yccehackkumbh26_teamApex/
  app/                     # FastAPI workstation server & warm interactive HTML dashboard
    server.py
    dashboard_template.html
  src/                     # Core MED-03 V5 modular bioinformatics & ML packages
    preprocessing/         # Shared MAF/VCF parsing, normalization & QC
    signatures/            # Module 1: COSMIC v3.6 SBS96/ID83 NNLS + MLE + bootstrap
    pathways/              # Module 2: STRING v12.5 + Reactome RWR + matched permutations
    prediction/            # Module 3: Frozen V5 XGBoost subtype classifier & OOD gate
    clones/                # Module 4: Purity/CN-calibrated CCF, clustering & clonal trees
    resistance/            # Module 5: CIViC evidence matching, GDSC ML & rotation simulator
    reporting/             # Module 6: Cross-module concordance, MD/HTML export & orchestrator
    schemas/               # Frozen dataclass schemas across modules
    benchmarks/            # Synthetic truth generators (evidence, null tumor, planted clones)
  scripts/                 # CLI runners, benchmark scripts, model trainers & asset audits
  configs/                 # Frozen YAML configurations (module1-4, clones)
  module1/                 # Standalone Module 1 batch launchers & sample MAF/VCF inputs
  tests/                   # Automated unit, integration, stress & UI verification tests
  docs/                    # Module guides and reference documentation
  artifacts/               # Frozen M3 XGBoost weights, calibration, OOD & asset manifests
  data/                    # Reference caches (gitignored) & synthetic benchmark truth sets
  outputs/                 # Generated reports, benchmarks, figures & standalone dashboards
  run_eval.py              # Single-command judge evaluation CLI (Modules 1-6)
  start_dashboard.bat      # Smart FastAPI oncology dashboard launcher (port 8050)
  run_dashboard.bat        # Alias launcher calling start_dashboard.bat
  EVAL_REPORT.md           # Verified benchmark metrics, ablation tables & test counts
```

## Implementation roadmap

1. Inventory downloads, verify checksums where supplied, schemas, releases, licensing and sample coverage.
2. Normalize mutation, clinical and identifier data; create a reproducible manifest.
3. Implement variant annotation and SBS signature fitting.
4. Build STRING graphs and Reactome pathway prioritization.
5. Implement purity/copy-number-aware clone inference and benchmark candidate trees.
6. Integrate CIViC and train experimental drug-response baselines.
7. Evaluate clinical/temporal models only on suitable cohorts.
8. Integrate reports, evidence citations, abstention rules and privacy controls.

## Evaluation plan

| Module | Metrics |
|---|---|
| Annotation | Mapping coverage, concordance, unresolved variant rate |
| Signatures | Reconstruction error, cosine similarity, exposure recovery on simulations |
| Rare variants | Precision, recall, AUPRC on independent curated benchmarks |
| Pathways | Corrected enrichment significance, benchmark recovery, sensitivity to background |
| Clones | CCF error, adjusted Rand index, uncertainty coverage |
| Trees | Topology and ancestor–descendant agreement on suitable benchmarks |
| Drug response | MAE, RMSE, Spearman correlation |
| Clinical risk | C-index, calibration, time-dependent AUC, AUPRC where appropriate |
| System | Runtime, evidence coverage, abstention rate |

Split data by patient or cell line before training; prevent duplicate experiments, related samples and future information from leaking into evaluation. Report cancer-specific results and external validation separately. Do not claim measured performance before experiments are run.

## Reliability, privacy and limitations

- Use de-identified data, local or access-controlled storage, least privilege and appropriate data-use agreements. Do not commit patient files or controlled-access data to Git.
- Preserve original data, source versions, evidence citations and transformation logs.
- Public masked mutation files can omit genuine low-frequency variants; do not claim exhaustive detection.
- Single-time-point bulk sequencing cannot uniquely reconstruct tumour history.
- Cell-line sensitivity and gene dependencies do not establish patient-specific clinical response.
- Future resistance forecasting is research-stage and requires suitable longitudinal clinical validation.
- Report missing inputs, conflicting evidence, out-of-distribution cases and uncertainty rather than generating unsupported conclusions.
- The system is for research and decision-support exploration, not diagnosis, prescribing or autonomous treatment decisions.

## Project status & Verified Quickstart (`integration/med03-final-e2e`)

All core MED-03 V5 modules (**Shared Preprocessing, Modules 1–6, Unified Pipeline Orchestrator, `run_eval.py` Judge CLI, and FastAPI Interactive Oncology Workstation**) are integrated and verified on branch `integration/med03-final-e2e`.

See detailed architecture, dataset checksums, ablation studies, and stress-test results in:
- [`EVAL_REPORT.md`](EVAL_REPORT.md)
- [`artifacts/asset_manifest.json`](artifacts/asset_manifest.json)
- [`docs/MODULE_1.md`](docs/MODULE_1.md), [`docs/MODULE_2.md`](docs/MODULE_2.md), [`docs/MODULE_3.md`](docs/MODULE_3.md), [`docs/CLONAL_EVOLUTION.md`](docs/CLONAL_EVOLUTION.md), [`docs/MODULE_4.md`](docs/MODULE_4.md), [`docs/FULL_PLATFORM_UI.md`](docs/FULL_PLATFORM_UI.md)

### Verified Windows Setup & Execution Commands

```powershell
# 1. Create environment & install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Verify/install GRCh37 reference genome & build STRING/Reactome + Asset Manifest
.\.venv\Scripts\python.exe scripts/setup_references.py --genome GRCh37 --check-only
.\.venv\Scripts\python.exe scripts/setup_pathway_references.py
.\.venv\Scripts\python.exe scripts/audit_assets.py

# 3. Required Judge Evaluation CLI (single-command end-to-end Modules 1-6)
.\.venv\Scripts\python.exe run_eval.py --input <judge_file.maf|vcf> --manifest <sample_manifest.json>

# 4. Launch Interactive FastAPI Oncology Workstation (http://127.0.0.1:8050)
.\run_dashboard.bat

# 5. Reproduce Benchmarks & Automated Validation
.\.venv\Scripts\python.exe scripts/benchmark_module1.py
.\.venv\Scripts\python.exe scripts/benchmark_module2.py
.\.venv\Scripts\python.exe scripts/benchmark_module3.py
.\.venv\Scripts\python.exe scripts/benchmark_module4.py
.\.venv\Scripts\python.exe scripts/run_stress_suite.py
.\.venv\Scripts\python.exe -m pytest -v
```

> **Dataset & Research Scope Note**: Core reference assets (`COSMIC v3.6`, `GRCh37` SigProfiler genome, `STRING v12.5`, `Reactome`, `TCGA MC3`, `TCGA-CDR`, `ABSOLUTE` tables/segments, `CIViC 01-Dec-2026`, `GDSC1/2`, and frozen `Module 3 XGBoost` artifacts) are materialized and verified in [`artifacts/asset_manifest.json`](artifacts/asset_manifest.json). Six large optional Git LFS archive pointers (`cancerhotspots.v2.maf.gz`, `coadread/luad_tcga_pan_can_atlas_2018.tar`, `OmicsSomaticMutations.csv`, `Repurposing_Public_24Q2_LFC.csv`, `broad.mit.edu_PANCAN_Genome_Wide_SNP_6_whitelisted.seg`) are not required for V5 execution and remain unpulled. This system is a research prototype, not a clinical diagnostic or treatment-prescribing tool.
