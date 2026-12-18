# MED-03 Module 2 — Mutation, Protein Network & Pathway Intelligence

Module 2 continues directly from **Module 1** outputs (`module1_result.json` + `normalized_variants.tsv`), enriching somatic variants without re-parsing raw MAF/VCF inputs.

## Folder Structure

```text
module2/
├── README.md                           # This guide
├── run_module2.bat                     # Interactive / CLI launcher consuming Module 1 outputs
├── run_tests.bat                       # Runs Module 2 pytest suite (tests/test_module2.py)
└── sample_inputs/                      # Ready-to-run GRCh37 cancer-gene MAF for Module 1 -> 2 demos
    └── sample_crc_mmrd_hotspots.maf    # Real GRCh37 loci in BRAF, PIK3CA, KRAS, TP53, MLH1, MSH2, APC + MMRd spectrum
```

### Core Implementation (`../src/`)
- **Annotation & Recurrence** (`../src/annotation/`):
  - `hotspots_lookup.py` — Cancer Hotspots v2 / Per-Allele / Residues matching
  - `mc3_lookup.py` — TCGA MC3 recurrence with SQLite caching & quality-filtered denominators (`TCGA-CDR` + `merged_sample_quality_annotations.tsv`)
  - `prioritizer.py` — Variant impact & rarity tiering (distinguishing rare somatic variants from hotspot-absent)
- **Networks & Pathways** (`../src/network/`):
  - `string_graph.py` — Separate STRING v12.5 functional (`>=700`) and physical (`>=400`) subgraphs + random-walk propagation
  - `reactome_enrichment.py` — `Homo sapiens` (`R-HSA-*`) hypergeometric enrichment, BH FDR, impact-weighted & propagated ranking
  - `pipeline.py` — End-to-end `run_module2(...)` orchestrator & Module 1 signature concordance hypotheses
- **Schemas & CLI**: `../src/schemas/module2_results.py`, `../configs/module2.yaml`, `../scripts/run_module2.py`

## Quick Execution (Module 1 → Module 2)

```bat
REM Step 1: Run Module 1 on a sample MAF
module1\run_module1.bat module2\sample_inputs\sample_crc_mmrd_hotspots.maf GRCh37 WGS

REM Step 2: Launch Module 2 interactively (auto-lists Module 1 runs) or pass the Module 1 output directory
module2\run_module2.bat
```
