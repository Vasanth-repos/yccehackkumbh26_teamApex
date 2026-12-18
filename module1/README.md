# MED-03 Module 1 — Presentation & Execution Hub

This folder provides a clean entry point for navigating sample `.maf`/`.vcf` inputs and running **Module 1 (Somatic Mutational Signature Recovery)** without modifying the shared `src/` package architecture.

## Folder Structure

```text
module1/
├── README.md                               # This guide
├── run_module1.bat                         # Interactive / CLI Windows launcher for any .maf or .vcf
├── run_tests.bat                           # Runs full pytest suite (25 tests)
├── run_benchmarks.bat                      # Runs Benchmarks A & B
└── sample_inputs/                          # Ready-to-run GRCh37 genomic input files
    ├── sample_01_smoking_wgs.maf           # 580 variants (Tobacco SBS4/ID3 + Clock-like)
    ├── sample_02_mmrd_wgs.maf              # 570 variants (MMRd SBS6/SBS15 + Slippage ID1/ID2)
    ├── sample_03_apobec_wgs.vcf            # 530 variants (APOBEC SBS2/SBS13 + Clock-like)
    └── sample_04_wes_minimal.maf           # 3 variants (tests insufficient-burden safety guard)
```

### Shared Repository Modules (Architecture Preserved)
- Preprocessing & normalization: `../src/preprocessing/`
- Output schemas: `../src/schemas/`
- Signature recovery, bootstrap & interpretation: `../src/signatures/`
- Configuration: `../configs/module1.yaml`
- CLI & setup scripts: `../scripts/`
- Tests: `../tests/`
- Documentation & evaluation: `../docs/MODULE_1.md`, `../EVAL_REPORT.md`
- Generated results (timestamped, never overwritten): `../outputs/module1/`

## Quick Execution

### 1. Interactive Menu (Double-click or run without arguments)
```bat
module1\run_module1.bat
```

### 2. Direct One-Line Execution with Any `.maf` / `.vcf`
```bat
module1\run_module1.bat module1\sample_inputs\sample_01_smoking_wgs.maf GRCh37 WGS
```

### 3. Run Tests or Benchmarks
```bat
module1\run_tests.bat
module1\run_benchmarks.bat
```
