"""Final calibration of the simulations: phi of the median-unbiased inversion, empirical
innovations of the control (xi_emp) and the treatment of the control in FM-OLS (z_fm = False for
the economies classified as stationary).

Usage:  python s01g_final_calibration.py <calibration_processes.json> <control_extract.csv> <control_persistence.csv> <out.json>
Output: results/calibration/calibration.json
"""
import csv
import json
import sys

import numpy as np

T = 63


def main(cal_path, ctl_path, ru_path, out):
    cal = json.load(open(cal_path))
    ctl = list(csv.DictReader(open(ctl_path, encoding="utf-8")))
    ru = {r["iso3"]: r for r in csv.DictReader(open(ru_path))}
    t = np.arange(1, T + 1, dtype=float)
    new = dict(cal)
    for k in ("phi_mu", "phi_lo", "phi_hi"):
        new[k + "_base"] = cal[k]
    new["phi_mu"], new["phi_lo"], new["phi_hi"], new["xi_emp"], new["z_fm"], new["control_rule"] = [], [], [], [], [], []
    for c in cal["panel"]:
        z = np.array([float(x["v2x_pubcorr"]) for x in ctl if x["iso3"] == c])
        X = np.column_stack([np.ones(T), t, z[:-1]])
        coef, *_ = np.linalg.lstsq(X, z[1:], rcond=None)
        e = z[1:] - X @ coef
        e = (e - e.mean()) / e.std()
        r = ru[c]
        new["phi_mu"].append(float(r["phi_tilde_emp"]))
        new["phi_lo"].append(float(r["phi_lo_emp"]))
        new["phi_hi"].append(float(r["phi_hi_emp"]))
        new["xi_emp"].append(sorted(float(v) for v in e))
        new["z_fm"].append(r["regla"] != "R2")
        new["control_rule"].append(r["regla"])
    new["control_note"] = ("phi of the median-unbiased inversion with resampled residuals, control innovations "
                        "resampled (Gaussian copula with empirical marginals), z_fm = False under R2")
    json.dump(new, open(out, "w"), indent=1)
    print("R2 (z_fm = False):", [c for c, f in zip(cal["panel"], new["z_fm"]) if not f])


if __name__ == "__main__":
    main(*sys.argv[1:5])
