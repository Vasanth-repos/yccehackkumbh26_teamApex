# Supplemental Datasets

Open-access missing datasets downloaded from official sources to fill gaps identified across Tiers 1–3, plus SHA-256 checksums for these files and the existing `01-Dec-2026-*` CIViC snapshot in the repository root.

## Downloaded in this folder

| Tier | Folder / File | Source | Notes |
|---|---|---|---|
| **Tier 1** | `tier1_mc3_exome_bed/gencode.v19.basic.exome.bed` | https://api.gdc.cancer.gov/data/7f0d3ab9-8bef-4e3b-928a-6090caae885b | GDC MC3-2017 basic exome target BED (GRCh37 / hg19) |
| **Tier 1** | `tier1_mc3_exome_bed/gaf_20111020Plusbroad_wex_1.1_hg19.bed` | https://api.gdc.cancer.gov/data/b1e303a5-a542-4389-8ddb-1d151218be75 | GDC MC3-2017 exome capture BED (GRCh37 / hg19) |
| **Tier 1** | `tier1_cosmic_v3_4/COSMIC_v3.4_*.txt` (11 files) & `COSMIC_v3.6_*` missing exome/DBS/CN companions (6 files) | https://github.com/AlexandrovLab/SigProfilerAssignment (BSD-2-Clause) | Loadable COSMIC v3.4 (SBS96/ID83/DBS78/CN/SV) + v3.6 exome/DBS/CN matrices for GRCh37/GRCh38 |
| **Tier 1** | `tier1_cosmic_v3_4/COSMIC_v3.6_etiologies.tsv` | Exported from `src/signatures/interpretation.py` (`feat/module-1-signature-recovery`) | Standalone 43-row TSV of COSMIC v3.6 signature etiologies || **Tier 1** | `SHA256SUMS.txt` | Generated locally | SHA-256 checksums for existing root `01-Dec-2026-*` CIViC files + all files under `supplemental_datasets/` |
| **Tier 2** | `tier2_bailey2018/Bailey2018_Cell_1-s2.0-S009286741830237X-mmc1.xlsx` | https://ars.els-cdn.com/content/image/1-s2.0-S009286741830237X-mmc1.xlsx | Bailey et al., *Cell* 2018 (doi:10.1016/j.cell.2018.02.060), Tables S1–S7 (299 driver genes) |
| **Tier 2** | `tier2_hgnc/hgnc_complete_set.txt` | https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt | Complete HGNC approved symbols, aliases, previous symbols, Entrez/Ensembl IDs |
| **Tier 2** | `tier2_liftover/hg19ToHg38.over.chain.gz` | https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz | UCSC liftOver chain (hg19 → hg38, LFS-tracked via `*.gz`) |
| **Tier 2** | `tier2_liftover/hg38ToHg19.over.chain.gz` | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/liftOver/hg38ToHg19.over.chain.gz | UCSC liftOver chain (hg38 → hg19, LFS-tracked via `*.gz`) |
| **Tier 2** | `tier2_subtypes_ucec/data_clinical_patient.txt` | https://github.com/cBioPortal/datahub (`public/ucec_tcga_pan_can_atlas_2018`) | Contains `SUBTYPE` (`UCEC_CN_HIGH`, `UCEC_MSI`, `UCEC_CN_LOW`, `UCEC_POLE`) |
| **Tier 2** | `tier2_subtypes_ucec/data_clinical_sample.txt` | https://github.com/cBioPortal/datahub (`public/ucec_tcga_pan_can_atlas_2018`) | Sample-level clinical metadata for UCEC PanCanAtlas 2018 |
| **Tier 3** | `tier3_flags/12920_2017_309_MOESM1_ESM.txt` | Figshare (`10.6084/m9.figshare.5649073`) | Shyr et al. FLAGS (2017 correction), Additional file 1 (Table S1) |
| **Tier 3** | `tier3_flags/12920_2017_309_MOESM3_ESM.txt` | Figshare (`10.6084/m9.figshare.5649115`) | Shyr et al. FLAGS (2017 correction), Additional file 3 (Table S4: full ranked FLAGS list starting with `TTN`, `MUC16`, `OBSCN`) |
| **Tier 3** | `tier3_tcga_cell_of_origin/tcga_pancancer_082115.vep.filter_whitelisted.context.maf.signatures.txt` | https://api.gdc.cancer.gov/data/8eb11916-2fba-492c-b470-44385f990f69 | GDC PanCan-CellOfOrigin signature calls |
| **Tier 3** | `tier3_tcga_cell_of_origin/SupplementalTable_S1.xlsx` | https://api.gdc.cancer.gov/data/c42e02a7-cc23-46bd-9959-f0e17b76a312 | Cell-of-Origin RNA/DNA methylation stemness scores |
| **Tier 3** | `tier3_tcga_cell_of_origin/mutation-load-updated.txt` | https://api.gdc.cancer.gov/data/ff3f962c-3573-44ae-a8f4-e5ac0aea64b6 | PanCanAtlas silent/non-silent mutation load per Mb |
| **Tier 3** | `tier3_cell_model_passports/model_list_latest.csv` | https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv | Sanger Cell Model Passports model crosswalk (SIDM ↔ DepMap `ACH-*` / CCLE / COSMIC) |

## Not committed automatically (manual / local / deferred)

| Tier | Dataset | Reason | Action / Link |
|---|---|---|---|
| **Tier 1** | COSMIC ID83 GRCh38 (if published) & official Sanger etiology CSV | Requires registered account login; note neither v3.4 nor v3.6 includes `ID_GRCh38` in `SigProfilerAssignment` (use `ID_GRCh37`) | https://cancer.sanger.ac.uk/signatures/downloads/ |
| **Tier 1** | Reference genomes (`hg19`/`GRCh37`, `hg38` FASTA + `.fai`) | ~3 GB each; intentionally excluded by `.gitignore` on `feat/module-1-signature-recovery` | https://www.ensembl.org/info/data/ftp/index.html or run `python scripts/setup_references.py --genome GRCh37` / `GRCh38` |
| **Tier 1** | Planted-clone, null-tumor & evidence synthetic generators | Code to author (signature Benchmarks A & B already exist on `feat/module-1-signature-recovery`) | Implement in code branches |
| **Tier 2** | DepMap copy number (`OmicsCNGeneWGS.csv`) | `depmap.org` download endpoint is gated by Cloudflare Turnstile verification | Download manually in browser from https://depmap.org/portal/data_page/ |
| **Tier 3** | gnomAD reduced AF table (`AF >= 0.1%`) | Full VCFs are multi-GB; pre-filter locally instead of downloading/committing full VCFs | https://gnomad.broadinstitute.org/downloads |
| **Tier 3** | ClinVar (`variant_summary.txt.gz`) | ~438 MB (459,755,069 bytes) gzipped; skipped from automatic push to protect Git LFS quota (~4.94 GB already used) | https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz |
| **Tier 3** | PCAWG signature exposures (Alexandrov 2020) | `dcc.icgc.org` portal retired in June 2024; Synapse requires account login | https://www.synapse.org (`syn11738669` / `syn11726601`) or https://docs.icgc-argo.org/docs/data-access/icgc-25k-data |
