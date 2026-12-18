# MED-03 Module 2 — Reference Datasets, Schemas, Checksums & Tooling

> All files listed below were directly verified in `C:\Users\LENOVO\Documents\YCCE_ag` on branch `feat/module-2-pathway-aggregation`. No patient records are transmitted externally; Ensembl VEP is checked strictly for offline local installation (`local_ensembl_vep_cli`).

---

## 1. STRING v12.5 (`Homo sapiens`, Taxonomy ID `9606`)

Source directory: `baseline_requirements/`

| File | Size (bytes) | SHA-256 | Schema / Columns Used | Role in Module 2 |
|---|---:|---|---|---|
| `9606.protein.links.v12.5.txt.gz` | `62,813,591` | `3d6894ef3a0a8578b70421b7d6bac159c41ed2f6c1b5da21ab7fabb4ac21cd25` | Space-delimited: `protein1`, `protein2`, `combined_score` | Weighted human protein-protein association graph (`combined_score >= 700`) |
| `9606.protein.info.v12.5.txt.gz` | `1,970,090` | `144de4b0d98c6a7dfde6ddc2591cf88657f27b989eadff4f501450c3ed1f0f1c` | Tab-delimited: `#string_protein_id`, `preferred_name`, `protein_size`, `annotation` | Canonical gene names (`19,699` proteins) & CDS length approximation (`protein_size * 3` bp) |
| `9606.protein.aliases.v12.5.txt.gz` | `19,777,800` | `b65f730b993ed0c1bd72edf4565d3d425db42861101b29699704810e8f125680` | Tab-delimited: `#string_protein_id`, `alias`, `source` | Strict unambiguous HGNC/Ensembl (`ENSG`)/Entrez alias resolution |
| `9606.protein.physical.links.detailed.v12.5.txt.gz` | `9,087,654` | `1afece499d2508d46148f647a245b5fd4e9de89b63b64665331c8bdf8622224a` | Space-delimited: `protein1`, `protein2`, `experimental`, `database`, `textmining`, `combined_score` | Annotating physical interaction evidence in subnetworks (`145,815` physical edges `>= 700`) |
| `9606.protein.enrichment.terms.v12.5.txt.gz` | `45,938,869` | `1db2f7f955d9fd0d8984d30911ebfd2abd7690e8ab1a6d1ce278355078a79f45` | Tab-delimited: `#string_protein_id`, `category`, `term`, `description` | Verified auxiliary functional metadata |

### Built STRING Reference Graph Summary (`data/references/module2/graph_manifest.json`)
- **Nodes (`19,699`)**: Full `9606.protein.info.v12.5` protein universe (`2,174` isolated nodes preserved with transition self-loops `W_ii = 1.0`).
- **Undirected Weighted Edges (`combined_score >= 700`)**: `282,864` (from `565,728` symmetric directed rows; self-loops removed; weights normalized to `(0, 1]`).
- **Connected Components**: `2,256`.
- **Graph Adjacency SHA-256 (`string_adjacency.npz`)**: `52f07499d4a9971d497f26e7cdd7261b4e052d30e524fc91d504cae99a4459c8`.

---

## 2. Reactome Human Knowledge Base (`Homo sapiens`, `R-HSA-*`)

Source directory: repository root

| File | Size (bytes) | SHA-256 | Schema / Content Verified | Role in Module 2 |
|---|---:|---|---|---|
| `ReactomePathways.gmt.zip` | `300,128` | `6056fcd95dc8f09740c8bb64c2765bea1386ce91b9b19cd10bcd45d30451805c` | Zip containing `ReactomePathways.gmt` (`Name`, `R-HSA-*`, tab-separated genes) | `2,874` human gene sets covering `12,015` unique genes |
| `ReactomePathways.txt` | `1,620,355` | `d991c140a6f9034800f6a835c96a784ba567aafe8ac815c20a9f9cf1beab2e9d` | Tab-delimited: `pathway_id`, `pathway_name`, `species` | `2,889` `Homo sapiens` canonical pathway names |
| `ReactomePathwaysRelation.txt` | `659,366` | `42051371385f923adf9fb255c4a693d5ddc23a6f6026f62bde46df894d53cd06` | Tab-delimited DAG edges: `parent_id`, `child_id` | `2,905` human parent-child edges (`29` root pathways, `2,038` leaves) |
| `Complex_2_Pathway_human.txt` | `1,203,634` | `7e875ec17b792e2685a802a18a080d6d123b58af9d652bb91e19aeac477060d8` | Tab-delimited: `complex`, `pathway`, `top_level_pathway` | Supporting protein complex counts per Reactome pathway |
| `Ewas2Pathway_human.txt` | `3,492,279` | `ff6c775afe8225fdf0e85848d9a88dc65a25471e90bf3064981ba4ee01af4e8f` | Tab-delimited: `ewas`, `pathway`, `top_level_pathway` | Supporting Reactome EWAS entity reference counts |

- **Reactome → STRING Gene Mapping Coverage**: `11,203 / 12,015` (`93.24%`). The remaining `812` Reactome-only genes are explicitly preserved in direct pathway analysis (`direct_score` & hypergeometric ORA) rather than silently dropped.

---

## 3. Variant Annotation & Preprocessing Resources

- **Shared Module 1 Normalization (`src/preprocessing/quality_control.py`)**: Normalizes MAF, VCF (multi-allelic splitting, left-alignment, `PASS`/quality filtering), low-VAF retention, and `GRCh37` reference allele validation (`data/references/sigprofiler`, already verified for Module 1).
- **MAF / VCF Annotation Ingestion**: Reuses `Variant_Classification`, `Consequence`, `Gene` (`ENSG`), `SIFT`, `PolyPhen`, `IMPACT`, `ExAC_AF` / `GMAF` / `AF`, and VCF `INFO/CSQ` or `INFO/ANN` tags when present; flags missing annotations explicitly without guessing.
- **Offline Ensembl VEP Check**: `check_local_vep_availability()` verifies whether a local `vep` CLI exists (currently absent on this host → recorded cleanly in `missing_information`). No patient genomic records are sent to remote servers.

---

## 4. Open-Source Libraries Integrated

- `networkx==3.7` (reference graph construction checks, Personalized PageRank validation, focused subnetwork layout)
- `scipy==1.18.1` (`csr_matrix` / `csc_matrix`, sparse `W` transitions, `hypergeom.sf`, `connected_components`)
- `statsmodels==0.15.0` (`multipletests(..., method="fdr_bh")` for Benjamini-Hochberg FDR)
- `gseapy==1.3.2` (`gp.enrich` strictly as an offline direct-ORA comparator against local Reactome sets)
- `duckdb==2.0.1`, `numpy==2.5.5`, `pandas==3.1.2`, `plotly==7.2.0`, `PyYAML==6.0.5`, `pytest==9.2.0`
