# Chronology of the analyses

This file records when each analysis reported in the article was specified, so that readers can check that the main tests and their critical values did not depend on the estimated curves. The article (Section 3.2 and Table A3 of File S1) describes the same analyses by role; internal labels in the code use the older terms "confirmatory" (main tests) and "flexible" (additional checks).

| Analysis | Role in the article | Specified on | Article section |
|---|---|---|---|
| Window 1961–2023, sample, specification (4), estimator, deterministic terms | Main test | 10 Nov 2026 | 3.1, 3.4 |
| Accounting decomposition by component and subperiod | Main (descriptive) | 10 Nov 2026 | 4.1 |
| Turning point, nominal Fieller set, slopes at the extremes, C_T cointegration test with tabulated critical values, reading rules (including: an economy whose cointegration test rejects does not support conclusions on the curve) | Main test | 10 Nov 2026 | 4.3 |
| Block curves with robust covariance and corrected block Fieller sets | Main (descriptive) | 10 Nov 2026 | 4.4 |
| Component curves (BC, EF), consumption footprint, controls, self-employment specification | Sensitivity (descriptive) | 10 Nov 2026 | 4.2, Text S5 |
| Sensitivities: windows, income sources, kernels, control treatment, trend omitted (S-D1), functional form, institutional measures | Sensitivity (descriptive) | 10 Nov 2026 | 4.4, 4.5 |
| ADF and KPSS tests of income | Diagnostic | 10 Nov 2026 | 4.5 |
| Size-corrected Lind–Mehlum critical values by zone, simulated from income and the control without the LCF (replacing nominal critical values) | Main test | 15 Nov 2026, before any curve was estimated | 3.5 |
| Exact decomposition of the curvature; quadratic trend | Additional check | 15 Nov 2026, before any curve was estimated | 4.2, 4.5 |
| Quadratic trend with re-simulated critical values; IM-OLS; two-step critical values; robustness of size | Additional check | 23 Nov 2026 | 4.5 |
| Fourier unit-root tests; CD statistic | Diagnostic | 23 Nov 2026 | 4.4, 4.5 |
| Fieller sets at c_iZ; multiplicity (Holm adjustment of the C_T tests specified on 10 Nov 2026); size and power of C_T with simulated critical values; drift diagnostics | Additional check | 23 Nov 2026 | 4.3, 4.5, 4.6 |
| Standard errors of curvature contributions; direct regression with ln P and ln BC | Additional check | 23 Nov 2026 | 4.2 |
| Minimum detectable depth; power against series length; corrected values for Jamaica, El Salvador and Venezuela | Additional check | 23 Nov 2026 | 4.3, 4.6 |
| Land-type decomposition | Additional check (descriptive) | 23 Nov 2026 | 4.1 |
| Dependent variable without population, total income, 2025 edition and its consumption accounts, weighted aggregates, energy use, urbanisation; turning points and slopes of all sensitivities | Sensitivity (descriptive) | 27–28 Nov 2026 | 4.2, 4.5, Text S5 |

Note on the cointegration rule. The rule was specified with tabulated critical values for the C_T test, which are oversized at the observed persistence; with them the test rejects in Argentina, Colombia, Costa Rica, Mexico, Nicaragua and Paraguay. With simulated, size-corrected critical values it rejects in Costa Rica and Paraguay (and in Venezuela, outside the balanced panel). Costa Rica, the only economy that rejects the Lind–Mehlum null at its corrected critical value, fails the cointegration test under both versions; none of the other economies rejects the Lind–Mehlum null, so the version of the rule does not change any conclusion (`results/audit/ct_size_power.csv`).
