#!/usr/bin/env bash
# Re-runs every Monte Carlo stage of the paper with its seeds and overwrites the frozen outputs in results/.
# The total cost is several CPU hours (the country-level critical values alone take about 0.5 CPU hours).
# Run run_all.sh afterwards to rebuild the tables that depend on these outputs.
#
# Usage:  bash run_simulations.sh [n_processes] [--recalibrate]
#
# --recalibrate also re-runs the calibration of the simulations (stage 1).  The frozen calibration files
# were produced on another platform; re-running stage 1 reproduces them up to the last binary digit
# (relative differences below 4e-15), which can change individual replications downstream.  Without
# the option, the simulations use the frozen calibration files, as in the paper.
set -euo pipefail
cd "$(dirname "$0")"
R="$PWD"
N="${1:-2}"
CAL=results/calibration
mkdir -p data/derived work results/{sim_base,zones,block_cv,country_cv,robustness,audit}
run() { echo "== python3 $*"; python3 "$@"; }

# 1. Calibration of the simulations (optional)
if [[ "${2:-}" == "--recalibrate" ]]; then
    run code/s01a_calibrate_income.py "$R"
    run code/s01b_calibrate_control.py "$R"
    run code/s01c_calibrate_processes.py "$R"
    run code/s01d_extract_control.py "$R"
    run code/s01e_control_measurement.py data/derived/control_extract.csv $CAL/calibration_processes.json $CAL
    run code/s01f_control_persistence.py data/derived/control_extract.csv $CAL/calibration_processes.json $CAL
    run code/s01g_final_calibration.py $CAL/calibration_processes.json data/derived/control_extract.csv \
        $CAL/control_persistence.csv $CAL/calibration.json
fi

# 2. Base design: power of the nominal procedure, break detector and distribution of rho_hat
run code/s02b_sim_base.py code/grid_base.json work/sim_base "$N"
run code/s02c_aggregate_base.py work/sim_base results/sim_base
run code/s02d_sim_break_detector.py cv 50000 results/sim_base/break_detector_cv.csv
run code/s02d_sim_break_detector.py val 2000 results/sim_base/break_detector_cv.csv results/sim_base/break_detector_val.csv
run code/s02d_sim_break_detector.py fs 2000 results/sim_base/break_detector_cv.csv results/sim_base/break_detector_fs.csv
run code/s02e_sim_rho_hat.py 300 results/sim_base/rho_hat.csv

# 3. Persistence zones
run code/s03a_sim_zones.py run code/grid_zones.json $CAL/calibration.json work/zones "$N"
run code/s03b_aggregate_zones.py code/grid_zones.json work/zones $CAL/calibration.json results/sim_base/rho_hat.csv results/zones --respaldo

# 4. Block-level critical values
run code/s04a_sim_block_cv.py run 1 $CAL/calibration.json work/block_D1 "$N"
run code/s04a_sim_block_cv.py run 2 $CAL/calibration.json work/block_D2 "$N"
run code/s04b_aggregate_block_cv.py work/block_D1 work/block_D2 $CAL/calibration.json results/zones/zone_map.json results/block_cv

# 5. Country-level critical values c_iZ (confirmatory)
for S in E C R; do
    run code/s05a_sim_country_cv.py run code/grid_country_cv.json $CAL/calibration.json work/country_cv $S "$N"
done
run code/s05b_aggregate_country_cv.py code/grid_country_cv.json work/country_cv $CAL/calibration.json \
    results/zones/zone_map.json results/zones/zone_evaluation.csv results/country_cv

# 6. Robustness of size and alternative procedures (Tables A9 and A10)
run code/s10c_sim_high_persistence.py $CAL/calibration.json work/high_persistence "$N"
run code/s10d_size_robustness.py "$R" work/country_cv results/robustness "$N"
run code/s10e_two_step_cv.py "$R" work/country_cv work/high_persistence results/robustness
run code/s10f_two_step_apply.py "$R" work/country_cv work/high_persistence results/robustness
for EST in t2 im; do
    for S in M C E R; do
        run code/s10g_sim_alt_estimators.py $EST $CAL/calibration.json work/alt_$EST $S "$N"
    done
    run code/s10h_aggregate_alt_estimators.py $EST "$R" work/alt_$EST results/robustness
done

# 7. Audit of identification: C_T with rho = 1, units outside the panel, power against T
run code/s11a_calibrate_extra_units.py "$R" results/audit
mkdir -p work/audit_alc work/audit_pot
run code/s11b_sim_audit.py grid alc work/audit_alc/grid.json code/grid_country_cv.json
run code/s11b_sim_audit.py run work/audit_alc/grid.json $CAL/calibration.json work/audit_alc "$N"
run code/s11d_aggregate_audit.py alc "$R" work/audit_alc work/country_cv results/audit
J=1
for U in JAM SLV VEN VEN_MPD; do
    mkdir -p work/unit_$U
    run code/s11b_sim_audit.py grid u$J work/unit_$U/grid.json
    run code/s11b_sim_audit.py run work/unit_$U/grid.json results/audit/cal_$U.json work/unit_$U "$N"
    run code/s11d_aggregate_audit.py unit "$R" $U work/unit_$U results/audit
    run code/s11e_trend_extra_units.py run $U $J results/audit/cal_$U.json work/t2_$U "$N"
    run code/s11e_trend_extra_units.py agrega "$R" $U work/t2_$U results/audit
    J=$((J + 1))
done
run code/s11b_sim_audit.py grid pot work/audit_pot/grid.json
run code/s11b_sim_audit.py run work/audit_pot/grid.json $CAL/calibration.json work/audit_pot "$N"
run code/s11d_aggregate_audit.py pot "$R" work/audit_pot results/audit
echo "done"
