# What can the load capacity factor show about growth and sustainability? Replication package

Data, code and results for the article *What can the load capacity factor show about growth and sustainability? A decomposition and a turning-point audit for Latin America and the Caribbean*, by Alexis Polibio Gaona Albito (Universidad Técnica Particular de Loja; Universidad Complutense de Madrid) and Jimmy Bladimir Mena Trelles (Universidad Estatal Amazónica).

The package reproduces every table and figure of the article and of its Supplementary File S1 from public data. It contains the minimal dataset, the code of every stage, the calibration files and seeds of the simulations, and the result tables. Version 1.1 adds the analyses of the revised article (`run_revision.sh`, `code/revision/`, `results/revision/`, `data/external/`) and maps every result to the numbering of the article as submitted.

## Contents

| Folder or file | Content |
|---|---|
| `data/` | Minimal dataset (`lcf_lac_panel.csv`, `lcf_lac_landtype.csv`, `ppp_kappa.csv`), codebooks, source register and SHA-256 checksums |
| `data/external/` | Inputs of the revision analyses: footprint accounts, 2025 edition; urban population share. Two further inputs are not redistributed (see *Revision analyses*) |
| `code/` | Scripts numbered in execution order (`s01`–`s12`), shared modules, simulation grids, unit tests (`code/tests/`) and `compare_tables.py` |
| `code/revision/` | Scripts of the revision analyses (`r01`–`r07`) and `compare_docx.py` |
| `results/` | Result tables by stage; `results/revision/` holds the outputs of `run_revision.sh` |
| `run_all.sh` | Rebuilds every table and figure of the main analysis (about 0.5 CPU hours) |
| `run_revision.sh` | Rebuilds the revision analyses, including the critical values for total income (about 0.5 CPU hours); run after `run_all.sh` |
| `run_simulations.sh` | Re-runs every Monte Carlo stage of the main analysis (several CPU hours) |
| `VERIFICATION.md` | Checks that the code reproduces the results |
| `CHRONOLOGY.md` | When each analysis was specified, and the role it plays in the article |

## Data

`data/lcf_lac_panel.csv` is a country-year panel with 1,584 rows: 24 economies over 1960–2025 and 104 variables. The economies are the 21 of the balanced panel plus Jamaica, El Salvador and Venezuela. `data/lcf_lac_landtype.csv` holds biocapacity and the production footprint by land type for the same economies, 1961–2023. `data/codebook.csv` and `data/codebook_landtype.csv` define every variable, its unit, its source and its construction. `data/sources.csv` records the version, release date, licence, DOI and URL of each source.

| Source | Version | Licence |
|---|---|---|
| National Ecological Footprint and Biocapacity Accounts (Lo et al., 2026) | 2026 edition, version 1.0 | CC BY-SA 4.0 |
| V-Dem Country-Year Dataset (Coppedge et al., 2026) | v16 | CC BY-SA 4.0 |
| World Development Indicators | updated 8 October 2026 | CC BY 4.0 |
| World Population Prospects | 2024 | CC BY 3.0 IGO |
| Penn World Table | 11.0 | CC BY 4.0 |
| Maddison Project Database (Bolt and van Zanden, 2024) | 2023 | CC BY 4.0 |
| ILOSTAT, ILO modelled estimates | November 2025 | CC BY 4.0 |
| Worldwide Governance Indicators | 2025 revision | CC BY 4.0 |

Notes on the data:
- The LCF and its components are computed from totals in global hectares, not from the per capita values published by the accounts, which are rounded to two decimals.
- Income is GDP per capita at constant 2021 PPP dollars: ln y = ln(κ · GDP per capita at constant 2015 dollars). The conversion factors κ are in `ppp_kappa.csv`.
- For Trinidad and Tobago, income uses the population of the World Population Prospects 2024, because the WDI population series has a break in 2005. `ln_y_ppa2021_wdi` keeps the WDI population for comparison.
- Column names follow the working names of the database. Some are Spanish (`anio`, year; `pais`, economy; `bloque`, block); `codebook.csv` translates them.
- Series that are not openly licensed were used in no result of the article and are not distributed.
- `data/external/` holds the inputs of the revision analyses (see *Revision analyses* below).

## Requirements

Python 3.13 with NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5, arch 8.0.0, matplotlib 3.11.2, openpyxl 3.1.5, mpmath 1.4.1 and python-docx 1.2.0 (`requirements.txt`). The results were produced with these versions on Linux. Across platforms and linear-algebra libraries the last digits of floating-point results can differ: the comparison scripts therefore require text cells to be identical and allow numeric cells a relative difference of 1e-9 (main analysis) or 1e-6 (revision analyses, where some turning points outside the income range are of order 1e15 or more). No reported figure is affected (`VERIFICATION.md`).

```
pip install -r requirements.txt
bash run_all.sh 2        # 2 = number of processes
bash run_revision.sh 2
```

`run_all.sh` rebuilds the decomposition, the estimates, the sensitivities, the diagnostics and the audit tables. It also regenerates with their seeds the 314,000 replications behind the corrected critical values c_iZ of the main tests and stops if the aggregated tables do not agree with those in `results/country_cv/`. The other Monte Carlo stages are read from their frozen outputs in `results/`. `run_simulations.sh` re-runs them; with `--recalibrate` it also re-runs the calibration of the simulations.

`run_revision.sh` copies the frozen outputs in `results/revision/` to `work/revision_frozen/`, re-runs every revision stage and compares each new output with its frozen copy.

## Where each result comes from

Numbering of the article as submitted (version 1.1). `results/paper/` keeps the tables printed by `s12a` and `s12b` with the numbering of an earlier version of the manuscript: its Tables 1–4 are Tables 2–5 of the article, its Tables A1–A7 are Tables S22–S28 and its Tables A9–A11 are Tables S29–S31.

| Article | Script(s) | Result file(s) |
|---|---|---|
| Table 1 (samples) | `s07c`; `r06` (consumption accounts, 2026 edition) | `results/estimation/A_pais.csv`, `results/revision/r06/r06_curve_details.csv` |
| Table 2, Figure 1, Section 4.1; Tables S27–S28 | `s06a`, `s06c` | `results/decomposition/` |
| Table 3 | `s07c`, `s11c`, `s11g`; simulated c_iZ: `s05a`–`s05b` | `results/estimation/A_pais.csv`, `results/audit/country_summary.csv` |
| Table 4 | `s07c`, `s11c` | `results/estimation/A_pais.csv`, `results/audit/fieller_coverage.csv`, `multiplicity.csv` |
| Table 5, Section 4.4 | `s07c`, `s09c`, `s10a`; block critical values: `s04a`–`s04b` | `results/estimation/A_bloques.csv`, `results/sensitivity/TA2_bloques.csv`, `results/robustness/cd_test.csv` |
| Section 4.2 (curvature) | `s08b`, `s08c`, `s11c`; `r01` (slope decomposition and curve without the population term); `r04` (total income) | `results/curvature/`, `results/components/T4.csv`, `results/audit/curvature_contribution_se.csv`, `direct_regression.csv`, `results/revision/r01/`, `results/revision/r04/` |
| Table 6, Section 4.5 | `s09c`, `s10b`, `s10d`–`s10h`, `s11c` | `results/sensitivity/TA0_conservacion.csv`, `results/robustness/`, `results/audit/drift_diagnostics.csv` |
| Section 4.6, Figure 2 | `s11b`, `s11d`; `r03` (revision noise) | `results/audit/min_detectable_depth.csv`, `power_by_T_summary.csv`, `results/revision/r03/r03_E6_noise_ratio.csv` |
| Tables A1–A2 and S1–S21 of File S1; Texts S3 and S5 | `r01`–`r07` | `results/revision/` (Word tables: `results/revision/docx/`; their Tables A3–A14 are Tables S10–S21 of File S1) |
| Tables S22–S26; Text S4 | `s11c`, `s11d`, `s11f` | `results/audit/` |
| Tables S29–S31 | `s07b`, `s10b`, `s10d`–`s10h` | `results/robustness/`, `results/estimation/income_diagnostics.csv` |
| Text S5 (control) | `s08b`, `s08g`, `s09d`; `r05` | `results/components/T5.csv`, `results/sensitivity/TA4_SI.csv`, `results/revision/r05/` |

Tables 7 and A3 contain no computed values.

The calibration of the simulations (`s01`), the base design (`s02`), the persistence zones (`s03`), the block critical values (`s04`) and the country critical values (`s05`) use only income and the control, never the LCF or its components. The same holds for the critical values for total income (`r04`).

## Revision analyses

| Stage | Content | Inputs |
|---|---|---|
| `r01` | Coefficients to four decimals, deterministic terms (S-D1, S-V4), curve without the population term, consumption accounts (2026 edition), slopes of the units outside the balanced panel, decomposition of the slopes | `results/` |
| `r02` | Population-weighted aggregates | `results/` |
| `r03`, `r03b`, `r03c` | 2025 edition of the accounts: revisions, decomposition, specification (4) on production and consumption accounts, curvature, 1961–2022 window, revision noise | `data/external/NEFBA2025_bulk_v1_0.xlsx` |
| `r04`, `r04b` | Total income X = ln y + ln P as regressor, with persistence zones and critical values re-simulated for its process (same grids and seeds as `s03` and `s05`) | `results/calibration/calibration.json` |
| `r05`, `r05b` | Energy use per capita and urban population share as second controls; density diagnostic | Our World in Data energy dataset (not redistributed), `data/external/wdi_urban_share.csv` |
| `r05c`, `r05d` | Shares and density of cities by degree of urbanisation as second controls | World Urbanization Prospects 2025 (not redistributed) |
| `r06` | Turning point, Fieller set and slopes at the ends of the sample of every curve of the revision, with checks against the stored results | outputs of `r01`–`r05` |
| `r07` | Word tables of Appendix A and of Tables S1–S9 | outputs of `r01`–`r06` |

**World Urbanization Prospects 2025.** The database declares no licence and is governed by the terms of use of the United Nations, so it is not redistributed. To re-run `r05c` and `r05d`, download `WUP2025-DB-DEGURBA-Level1-Population-Surface-Data.csv.gz` from https://population.un.org/wup/downloads and place it in `data/external/`; the file used has SHA-256 `851cb5c271334e4a566816d2ad313f3730034645b6b732629ac626746692d8e4`. Without it, `run_revision.sh` keeps the frozen outputs of these two stages.

**Energy use.** The variable `energy_per_capita` of the Our World in Data energy dataset compiles data from the Energy Institute Statistical Review of World Energy and the U.S. Energy Information Administration, which remain subject to the terms of their providers, so the file is not redistributed. To re-run `r05`, `r06` and `r07`, download `owid-energy-data.csv` from https://github.com/owid/energy-data and place it in `data/external/`. The results use the file downloaded on 10 November 2026 (SHA-256 `266f2e2baad7975351bc9bb4aa061d22b1da9fe4c47d51d2ac6071e01e171f76`); the dataset is updated over time, and that version can be retrieved from the history of the repository. Without the file, `run_revision.sh` keeps the frozen outputs of stages 4 and 5.

## Seeds

Every simulation draws from `numpy.random.SeedSequence` with a fixed base seed and a spawn key per chunk, written in the grid of each stage (`code/grid_*.json` or the `grid()` function of each script):
- 20261110: base design;
- 20261114: calibration of the control;
- 20261115: persistence zones, block and country critical values, robustness and audit;
- 20261116: synthetic checks of the sensitivities.

Chunks are written as `.npz` files under `work/` and runs can be resumed.

## Labels used in the code and in the result tables

| Label | Meaning |
|---|---|
| A | Specification (4): ln LCF on ln y, (ln y)², the control, intercept and trend, 1961–2023 |
| A-c | Specification (4) with the consumption LCF (12 economies) |
| B | Secondary specification with self-employment, 1992–2023 (10 economies) |
| S-V1 to S-V4 | Windows 1990–2023, 1991–2023, 1961–2025 and 1961–2019 |
| S-M1 to S-M4 | Samples: South America; without economies with footprint flag +; Venezuela; Jamaica and El Salvador |
| S-R1 to S-R3 | Breaks: dollarisation step of Ecuador; moving-window break detector; 1991–2023 |
| S-C1, S-C2 | Control as a stationary predetermined regressor (HAC variance); curve without the control |
| R-Y1 to R-Y3b | Income from the Penn World Table (rgdpna), Maddison (1961–2022), the Penn World Table (rgdpo) and the same over 1980–2023 |
| S-K1, S-K2 | Quadratic-spectral kernel with Andrews bandwidth; Bartlett kernel with Newey–West bandwidth |
| S-T2 | Quadratic trend (1, t, t²) |
| S-I | Eight alternative V-Dem measures of the control |
| A-z | Additional controls (agricultural land, trade, resource rents, hydroelectricity, agricultural value added) |
| FF-a, FF-b, FF-c | Functional form: cubic, linear spline, ARDL |
| C1 to C11, P1 to P6 | Reading rules fixed before estimation (Lind–Mehlum, Fieller, cointegration, kernel, zone, power, control, blocks) |
| Z1, Z2, Z3 | Persistence zones of the equilibrium error |
| D1, D2 | Dynamics of the control in the simulations: iid and MA(0.5) increments |
| Sets M, E, C, R, X | Simulation sets: map, evaluation, calibration, robustness, unit-root error |
| V0, V1, … | Internal numerical checks written to the `*_checks.txt` files |

## Licences

The code is released under the MIT licence (`LICENSE`). The data in `data/` and the tables in `results/` derive from sources distributed under CC BY-SA 4.0, so they are released under the same licence (`LICENSE-DATA.md`), with attribution to the original sources listed there. The energy data of Our World in Data and the World Urbanization Prospects 2025 database are not redistributed.

## Citation

See `CITATION.cff`.
