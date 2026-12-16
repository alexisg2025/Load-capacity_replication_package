#!/usr/bin/env bash
# Reproduces the analyses added in the revision of the article (version 1.1): deterministic terms, the curve
# without the population term, consumption accounts, weighted aggregates, the 2025 edition of the accounts,
# total income with its own simulated critical values, energy use and urbanisation as second controls, the turning
# point, Fieller set and slopes at the ends of the sample of every curve, and the tables of Appendix A and of
# Tables S1-S21 of File S1.
#
# Run run_all.sh first.  The frozen outputs shipped in results/revision/ are copied to work/revision_frozen/ and
# every new output is compared with them: text cells must be identical and numeric cells may differ only by
# floating-point noise (relative tolerance 1e-6, which absorbs degenerate turning points of order 1e15 and above).
# Stage 3 re-runs the simulation of the critical values for total income (about 0.5 CPU hours).
#
# The World Urbanization Prospects 2025 file is not redistributed (see README.md).  If it is not found at
# data/external/WUP2025-DB-DEGURBA-Level1-Population-Surface-Data.csv.gz, stage 4b is skipped and the frozen
# outputs of r05c and r05d are used.  The energy file of Our World in Data is not redistributed either; if
# data/external/owid-energy-data.csv is absent, stages 4 and 5 are skipped and their frozen outputs are used.
#
# Usage:  bash run_revision.sh [n_processes]
set -euo pipefail
cd "$(dirname "$0")"
R="$PWD"
N="${1:-2}"
run() { echo "== python3 $*"; python3 "$@"; }
X=data/external/NEFBA2025_bulk_v1_0.xlsx
OWID=data/external/owid-energy-data.csv
URB=data/external/wdi_urban_share.csv
WUP=data/external/WUP2025-DB-DEGURBA-Level1-Population-Surface-Data.csv.gz
FROZEN=work/revision_frozen
test -f results/estimation/A_pais.csv && test -f data/derived/estimation_extract.csv || { echo "run run_all.sh first"; exit 1; }
rm -rf "$FROZEN" && mkdir -p work && cp -r results/revision "$FROZEN"

# 1. Results assembled from the package outputs; weighted aggregates
run code/revision/r01_existing_results.py "$R"
run code/revision/r02_weighted_aggregates.py "$R"

# 2. 2025 edition of the accounts: alternative package roots, specification (4), components and curvature
run code/revision/r03_edition_2025.py "$R" "$X" "$R/work/alt_e25"
for A in prod cons; do
    ALT="$R/work/alt_e25_$A"
    ln -sfn "$R/code" "$ALT/code"
    run code/s07c_estimation.py "$ALT"
    run code/s08b_components.py "$ALT"
    run code/s08c_curvature_decomposition.py "$ALT"
done
run code/revision/r03b_edition_summary.py "$R" "$R/work/alt_e25"
run code/revision/r03c_edition_landtype_window.py "$R" "$X"

# 3. Total income X = ln y + ln P: zones and country critical values re-simulated, curve and curvature
ALT="$R/work/alt_ing"; W="$R/work/ing"
run code/revision/r04_ing_simulation.py "$R" "$ALT" "$W" prep
run code/revision/r04_ing_simulation.py "$R" "$ALT" "$W" zones "$N"
run code/s03b_aggregate_zones.py code/grid_zones.json "$W/zones" "$ALT/results/calibration/calibration.json" \
    results/sim_base/rho_hat.csv "$ALT/results/zones" --respaldo
run code/revision/r04_ing_simulation.py "$R" "$ALT" "$W" cv "$N"
run code/s05b_aggregate_country_cv.py code/grid_country_cv.json "$W/country_cv" "$ALT/results/calibration/calibration.json" \
    "$ALT/results/zones/zone_map.json" "$ALT/results/zones/zone_evaluation.csv" "$ALT/results/country_cv"
run code/s07c_estimation.py "$ALT"
run code/s08b_components.py "$ALT"
run code/s08c_curvature_decomposition.py "$ALT"
run code/revision/r04b_ing_summary.py "$R" "$ALT"
mkdir -p results/revision/r04/ing_sim
cp "$ALT/results/calibration/calibration.json" results/revision/r04/ing_sim/calibration_ing.json
cp "$ALT/results/zones/zone_map.json" "$ALT/results/zones/zone_evaluation.csv" results/revision/r04/ing_sim/
cp "$ALT"/results/country_cv/country_cv*.csv results/revision/r04/ing_sim/
cp "$ALT/results/estimation/A_pais.csv" results/revision/r04/ing_sim/ING_pais.csv
cp "$ALT/results/curvature/curvature.csv" results/revision/r04/ing_sim/ING_curvature.csv

if [[ ! -f "$OWID" ]]; then
    echo "energy file not found: stages 4 and 5 skipped; frozen outputs kept"
    rm -rf results/revision/r05 results/revision/r06 results/revision/docx
    cp -r "$FROZEN/r05" "$FROZEN/r06" "$FROZEN/docx" results/revision/
    SKIP45=1
else
    SKIP45=0
fi

# 4. Energy use and urbanisation as second controls
if [[ "$SKIP45" == 0 ]]; then
run code/revision/r05_controls.py "$R" "$OWID" "$URB"
run code/revision/r05b_density_diagnostic.py data/derived/components_extract.csv results/revision/r05/r05b_density_diagnostic.csv
if [[ -f "$WUP" ]]; then
    run code/revision/r05c_prepare_wup.py "$R" "$WUP"
    run code/revision/r05d_controls_wup.py "$R"
else
    echo "WUP 2025 file not found: stage 4b skipped; frozen outputs of r05c and r05d kept"
    cp "$FROZEN"/r05/r05c_wup_diagnostics.csv "$FROZEN"/r05/r05d_controls_wup.csv results/revision/r05/
fi

# 5. Turning point, Fieller set and end slopes of every curve; tables of Appendix A and File S1
T=results/revision/tables
rm -rf "$T" && mkdir -p "$T/ing_sim"
cp results/revision/r0[1-5]/*.csv "$T"/
cp results/revision/r04/ing_sim/* "$T/ing_sim/"
run code/revision/r06_curve_details.py "$R" "$T" "$OWID" "$URB"
mkdir -p results/revision/r06 && cp "$T/r06_curve_details.csv" "$T/r06_validation.txt" results/revision/r06/
run code/revision/r07_supplement_appendix.py "$T" results/revision/docx
fi

# 6. Comparison with the frozen outputs
FAIL=0
while IFS= read -r f; do
    rel="${f#$FROZEN/}"
    case "$rel" in tables/*|docx/*) continue ;; esac
    python3 code/compare_tables.py "$f" "results/revision/$rel" 1e-6 || FAIL=1
done < <(find "$FROZEN" \( -name '*.csv' -o -name '*.json' \) | sort)
python3 code/revision/compare_docx.py "$FROZEN/docx/appendix_A.docx" results/revision/docx/appendix_A.docx || FAIL=1
python3 code/revision/compare_docx.py "$FROZEN/docx/supplementary_S1.docx" results/revision/docx/supplementary_S1.docx || FAIL=1
[[ "$FAIL" == 0 ]] && echo "done: every output agrees with the frozen copy" || { echo "DIFFERENCES FOUND"; exit 1; }
