"""Finite-sample distribution of rho_hat, the OLS coefficient of u+_t on u+_{t-1} (no intercept),
with u+ the FM-OLS residuals of the country regression (intercept and trend).

Usage: python s02e_sim_rho_hat.py <reps> <out.csv>
Output: rho_hat.csv
"""
import csv
import json
import os
import sys

import numpy as np

import dgp_income as D
import fmols as g

ROOT = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(ROOT, "..", "results", "sim_base")
RHOS = (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
QS = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)


def rho_hat(u):
    return float(u[1:] @ u[:-1] / (u[:-1] @ u[:-1]))


def main(reps, out):
    rows = []
    for T in (33, 63):
        mu, sd = D.calibration_arrays(os.path.join(TAB, "income_calibration.csv"), T)
        x0 = np.array(json.load(open(os.path.join(TAB, "income_x0.json")))["T33" if T <= 40 else "T63"])
        mid, R = D.design_range(T, mu, sd, x0, np.random.default_rng(7 + T), 4000)
        for j, rho in enumerate(RHOS):
            rng = np.random.default_rng(np.random.SeedSequence(20261110, spawn_key=(111, T, j)))
            G = D.DGP(T, mu, sd, x0, mid, R, rho, rho, 0.3, "i", 2.0)
            est = []
            for _ in range(reps):
                y, x, z, b1, b2 = G.draw(rng)
                for i in range(21):
                    r = g.fm_unit(y[:, i], x[:, i], q=2, det="ct")
                    est.append(rho_hat(r["up"]))
            q = np.quantile(est, QS)
            rows.append(dict(T=T, rho=rho, reps=reps, n=len(est), mean=round(float(np.mean(est)), 4),
                             **{f"q{p}": round(float(v), 4) for p, v in zip(QS, q)}))
            print(T, rho, rows[-1]["q0.5"], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
