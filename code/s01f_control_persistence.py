"""Unit-root contrast of the control with its empirical increments: bootstrap under phi = 1 and
median-unbiased inversion with resampled residuals; classification of each economy (rules R1-R3).

Usage:  python s01f_control_persistence.py <control_extract.csv> <calibration_processes.json> <out_dir>
Outputs: control_persistence.csv, control_m_phi_resampled.csv
"""
import csv
import json
import os
import sys

import numpy as np

SEED = 20261115
T = 63
B5 = 9999
R6 = 2000
GRID = np.round(np.arange(0, 101) / 100, 2)
BURN = 100
t = np.arange(1, T + 1, dtype=float)
D = np.column_stack([np.ones(T), t])
M = np.eye(T) - D @ np.linalg.pinv(D)


def phi_hat(z):
    y = z[..., 1:] @ M.T
    x = z[..., :-1] @ M.T
    return np.sum(x * y, axis=-1) / np.sum(x * x, axis=-1)


def fit(z):
    X = np.column_stack([D, z[:-1]])
    coef, *_ = np.linalg.lstsq(X, z[1:], rcond=None)
    return coef[2], z[1:] - X @ coef


def blocks(dz, rng, n, L=5):
    starts = rng.integers(0, len(dz) - L + 1, (n, -(-len(dz) // L)))
    idx = (starts[..., None] + np.arange(L)).reshape(n, -1)[:, :len(dz)]
    return dz[idx]


def main(path, cal_path, out):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    cal = json.load(open(cal_path))
    res, mrows = [], []
    for i, c in enumerate(cal["panel"]):
        z = np.array([float(x["v2x_pubcorr"]) for x in rows if x["iso3"] == c])
        assert len(z) == T + 1
        ph, eps = fit(z)
        if abs(ph - phi_hat(z)) > 1e-10 or abs(ph - cal["phi_ols"][i]) > 1e-9:
            raise SystemExit(f"{c}: phi_hat differs from block design calibration")
        dz = np.diff(z)
        rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(11, 5, i)))
        zb = z[0] + np.concatenate([np.zeros((B5, 1)), np.cumsum(dz[rng.integers(0, T, (B5, T))], axis=1)], axis=1)
        p5 = (1 + np.sum(phi_hat(zb) <= ph)) / (B5 + 1)
        rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(11, 7, i)))
        zb = z[0] + np.concatenate([np.zeros((B5, 1)), np.cumsum(blocks(dz, rng, B5), axis=1)], axis=1)
        p7 = (1 + np.sum(phi_hat(zb) <= ph)) / (B5 + 1)
        rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(11, 6, i)))
        e = eps - eps.mean()
        draws = e[rng.integers(0, T, (R6, BURN + T + 1))]
        q = np.zeros((len(GRID), 3))
        for k, phi in enumerate(GRID):
            zz = np.zeros((R6, BURN + T + 1))
            if phi < 1:
                for s in range(1, BURN + T + 1):
                    zz[:, s] = phi * zz[:, s - 1] + draws[:, s]
                zs = zz[:, BURN:]
            else:
                zs = np.concatenate([np.zeros((R6, 1)), np.cumsum(draws[:, BURN + 1:], axis=1)], axis=1)
            q[k] = np.quantile(phi_hat(zs), [0.05, 0.50, 0.95])
            mrows.append(dict(iso3=c, phi=GRID[k], q05=repr(q[k, 0]), q50=repr(q[k, 1]), q95=repr(q[k, 2])))

        def inv(col, v):
            qs = q[:, col]
            if v >= qs[-1]:
                return 1.0
            if v <= qs[0]:
                return 0.0
            mono = np.maximum.accumulate(qs)
            return float(np.interp(v, mono, GRID))
        phi_emp, phi_lo, phi_hi = inv(1, ph), inv(2, ph), inv(0, ph)
        incl1 = bool(ph >= q[-1, 0])
        rej5 = bool(p5 < 0.05)
        regla = "R1" if (not rej5 and incl1) else ("R2" if (rej5 and not incl1) else "R3")
        mono_ok = bool(np.all(np.diff(q[:, 1]) > 0))
        res.append(dict(iso3=c, phi_ols=repr(float(ph)), phi_tilde_base=cal["phi_mu"][i],
                        anios_sin_cambio=int((dz == 0).sum()),
                        p_E5=repr(float(p5)), p_E7=repr(float(p7)),
                        phi_tilde_emp=repr(phi_emp), phi_lo_emp=repr(phi_lo), phi_hi_emp=repr(phi_hi),
                        q05_phi1=repr(float(q[-1, 0])), ic90_incluye_1=incl1, mediana_monotona=mono_ok,
                        E5_rechaza=rej5, E7_rechaza=bool(p7 < 0.05), regla=regla))
        r = res[-1]
        print(f"{c}: phi_ols {ph:.3f} (block design phi~ {cal['phi_mu'][i]:.3f}); p_E5 {p5:.4f} p_E7 {p7:.4f}; "
              f"phi~emp {phi_emp:.3f} [{phi_lo:.3f}; {phi_hi:.3f}]; {regla}", flush=True)
    os.makedirs(out, exist_ok=True)
    for name, rr in (("control_persistence.csv", res), ("control_m_phi_resampled.csv", mrows)):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rr)
    print({k: sum(r["regla"] == k for r in res) for k in ("R1", "R2", "R3")})


if __name__ == "__main__":
    main(*sys.argv[1:4])
