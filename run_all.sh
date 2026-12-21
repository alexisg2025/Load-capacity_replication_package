#!/usr/bin/env bash
# Reproduces every table and figure of the paper from data/ and the frozen simulation outputs in results/.
# It also regenerates, with their seeds, the replications behind the corrected critical values c_iZ of the main tests
# (about 0.5 CPU hours) and checks that the aggregated tables agree with the frozen ones: text cells must be
# identical and numeric cells may differ only by floating-point noise (relative tolerance 1e-9).
#
# Usage:  bash run_all.sh [n_processes]
set -euo pipefail
cd "$(dirname "$0")"
R="$PWD"
N="${1:-2}"
mkdir -p data/derived work results/{decomposition,estimation,components,curvature,sensitivity,robustness,audit,country_cv,figures,paper}
run() { echo "== python3 $*"; python3 "$@"; }

# 1. Exact decomposition of the LCF (Table 1, Tables A6-A7, Figure 1)
rm -f results/decomposition/decomposition.csv results/decomposition/decomposition.xlsx results/decomposition/decomposition_sha256.txt \
      results/figures/decomposition/*.svg
run code/s06a_decomposition.py
run code/s06b_verify_decomposition.py
run code/s06c_landtype_decomposition.py data/lcf_lac_landtype.csv results/decomposition/decomposition.csv results/decomposition

# 2. Load capacity curve, specification (4) (Tables 2-4)
run code/s07a_extract_estimation.py "$R"
run code/s07b_income_diagnostics.py "$R"
run code/s07c_estimation.py "$R"
run code/s07d_tables_estimation.py "$R"
run code/s07e_figures_estimation.py "$R"

# 3. Components, curvature decomposition, consumption and self-employment (Sections 4.2 and 4.8)
run code/s08a_extract_components.py "$R"
run code/s08b_components.py "$R"
run code/s08c_curvature_decomposition.py "$R"
run code/s08d_verify_curvature.py "$R"
run code/s08e_verify_curvature_mp.py "$R" HTI
run code/s08f_consumption.py "$R"
run code/s08g_self_employment.py "$R"
run code/s08h_tables_components.py "$R"
run code/s08i_figures_curvature.py "$R"

# 4. Sensitivities (Sections 4.4-4.5)
run code/s09a_extract_sensitivity_1.py "$R"
run code/s09b_extract_sensitivity_2.py "$R"
run code/s09c_sensitivity_1.py "$R"
run code/s09d_sensitivity_2.py "$R"
run code/s09e_tables_sensitivity.py "$R"
run code/s09f_figures_sensitivity.py "$R"

# 5. Cross-sectional dependence and unit roots with smooth breaks (Section 4.4, Table A11)
run code/s10a_cross_section_dependence.py "$R"
run code/s10b_fourier_unit_root.py "$R"

# 6. Country-level critical values c_iZ: sets E, C and R regenerated with their seeds
run code/s05a_sim_country_cv.py run code/grid_country_cv.json results/calibration/calibration.json work/country_cv E "$N"
run code/s05a_sim_country_cv.py run code/grid_country_cv.json results/calibration/calibration.json work/country_cv C "$N"
run code/s05a_sim_country_cv.py run code/grid_country_cv.json results/calibration/calibration.json work/country_cv R "$N"
run code/s05b_aggregate_country_cv.py code/grid_country_cv.json work/country_cv results/calibration/calibration.json \
    results/zones/zone_map.json results/zones/zone_evaluation.csv work/country_cv_check
for f in country_cv.csv country_cv_readings.csv country_cv_viability.csv country_cv_size_power.csv; do
    python3 code/compare_tables.py "results/country_cv/$f" "work/country_cv_check/$f"
done

# 7. Audit of identification (Tables A1-A3, Section 4.6) and country summary (Table 2)
run code/s11a_calibrate_extra_units.py "$R" results/audit
run code/s11c_audit_checks.py "$R" work/country_cv results/audit
run code/s11f_nominal_size.py "$R"
run code/s11g_country_summary.py "$R"

# 8. Tables and figures of the paper
run code/s12a_paper_tables.py "$R"
run code/s12b_paper_figures.py "$R"

# 9. Unit tests of the estimation library
run code/tests/test_fmols.py
echo "done"
