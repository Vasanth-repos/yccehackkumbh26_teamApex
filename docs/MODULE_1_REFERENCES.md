# Module 1 Reference Provenance, Licenses & Citations

## 1. COSMIC Mutational Signatures v3.6 Assets

| Asset | Archive / Source | Internal File | Shape | SHA-256 |
|---|---|---|---|---|
| COSMIC v3.6 SBS96 (GRCh37 WGS) | `COSMIC_catalogue-signatures_SBS96_v3.6.zip` | `COSMIC_v3.6_SBS_GRCh37.txt` | `(96, 101)` | `282126c3ba21a2eab89b43f249865461df516891149a85e699188622f2111623` |
| COSMIC v3.6 SBS96 (GRCh38 WGS) | `COSMIC_catalogue-signatures_SBS96_v3.6.zip` | `COSMIC_v3.6_SBS_GRCh38.txt` | `(96, 101)` | `a93e33d45fdace6e08778f80ca87c6d784da71a6eb4fa9cf7775380f6daffec7` |
| COSMIC v3.6 ID83 (GRCh37 WGS) | `COSMIC_catalogue-signatures_ID83_v3.6.zip` | `COSMIC_v3.6_ID_GRCh37.txt` | `(83, 25)` | `0dd53f8f18a7c7d8f631a128300b3f52fecbda99c29bcd3f66df1ed7b9f7579b` |
| COSMIC v3.6 SBS96 (GRCh37 WES) | `SigProfilerAssignment==1.1.6` bundled data | `COSMIC_v3.6_SBS_GRCh37_exome.txt` | `(96, 101)` | `aa72d4d9223848d6...` (runtime verified) |
| COSMIC v3.6 SBS96 (GRCh38 WES) | `SigProfilerAssignment==1.1.6` bundled data | `COSMIC_v3.6_SBS_GRCh38_exome.txt` | `(96, 101)` | `db8f4364180eaa39...` (runtime verified) |

> **Note**: No GRCh38-compatible COSMIC v3.6 ID83 matrix is present in `COSMIC_catalogue-signatures_ID83_v3.6.zip` or `SigProfilerAssignment==1.1.6`.

## 2. Integrated Software Packages & Licenses

| Package | Version | License | Scientific Citation |
|---|---|---|---|
| `SigProfilerMatrixGenerator` | `1.6.0` | BSD-2-Clause | Bergstrom EN et al., *BMC Genomics* 20, 685 (2019) |
| `SigProfilerAssignment` | `1.1.6` | BSD-2-Clause | Diaz-Gay M et al., *Bioinformatics* 39(12), btad756 (2023) |
| `SigProfilerPlotting` | `1.6.0` | BSD-2-Clause | Alexandrov Lab / SigProfilerSuite |
| `SigProfilerSimulator` | `1.3.3` | BSD-2-Clause | Bergstrom EN et al., *BMC Bioinformatics* 21, 130 (2020) |
| `SciPy` | `1.18.1` | BSD-3-Clause | Virtanen P et al., *Nature Methods* 17, 261–272 (2020) |
| `NumPy` | `2.5.5` | BSD-3-Clause | Harris CR et al., *Nature* 585, 357–362 (2020) |
| `Pandas` | `3.1.2` | BSD-3-Clause | McKinney W, *Proc. 9th Python in Science Conf.* (2010) |
| `Matplotlib` | `3.11.2` | PSF / Matplotlib License | Hunter JD, *Comput. Sci. Eng.* 9(3), 90–95 (2007) |
| `Plotly` | `7.2.0` | MIT | Plotly Technologies Inc. |
| `PyYAML` | `6.0.5` | MIT | PyYAML Contributors |
| `pytest` | `9.2.0` | MIT | pytest-dev |

## 3. COSMIC Catalogue Citation

- Alexandrov LB et al., *The repertoire of mutational signatures in human cancer*, *Nature* 578, 94–101 (2020).
- COSMIC Mutational Signatures Catalogue v3.6 (Wellcome Sanger Institute, https://cancer.sanger.ac.uk/signatures/).
- Variant normalization follows Tan A, Abecasis GR, Kang HM, *Unified representation of genetic variants*, *Bioinformatics* 31(13), 2202–2204 (2015).
