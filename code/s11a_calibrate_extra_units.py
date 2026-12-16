"""Calibration of the units outside the balanced panel: Jamaica, El Salvador, Venezuela (WDI) and
Venezuela (Maddison), with their own T.  Only income and the control are read.  The general code
reproduces calibration.json for Bolivia and Ecuador before any new unit is calibrated.

Usage:  python s11a_calibrate_extra_units.py <package_root> <out_dir>
Outputs: cal_<unit>.json, calibrate_extra_units_log.txt
"""
import csv
import json
import math
import os
import sys

import numpy as np

SEED = 20261115
B5, R6, BURN = 9999, 2000, 100
GRID = np.round(np.arange(0, 101) / 100, 2)
ROOT, OUT = sys.argv[1], sys.argv[2]
EXTRACT = os.path.join(ROOT, "data/derived/sensitivity_extract_1.csv")
CAL = os.path.join(ROOT, "results/calibration/calibration.json")

UNITS = [
    ("JAM", "JAM", "ln_y_ppa2021", "id", None, 2023, 101),
    ("SLV", "SLV", "ln_y_ppa2021", "id", None, 2023, 102),
    ("VEN", "VEN", "wdi_kd", "log", 1960, 2014, 103),
    ("VEN_MPD", "VEN", "ln_mpd_gdppc", "id", 1960, 2014, 104),
]


def num(v):
    return float(v) if v not in ("", None) else np.nan


def calibrate(x, z, idx):
    T = len(z) - 1
    t = np.arange(1, T + 1, dtype=float)
    D = np.column_stack([np.ones(T), t])
    Mx = np.eye(T) - D @ np.linalg.pinv(D)

    def phi_hat(zz):
        y = zz[..., 1:] @ Mx.T
        xl = zz[..., :-1] @ Mx.T
        return np.sum(xl * y, axis=-1) / np.sum(xl * xl, axis=-1)

    dx = np.diff(x)
    mu, sd = float(dx.mean()), float(dx.std(ddof=1))
    X = np.column_stack([D, z[:-1]])
    coef, *_ = np.linalg.lstsq(X, z[1:], rcond=None)
    eps = z[1:] - X @ coef
    ph = float(coef[2])
    sig = float(math.sqrt(eps @ eps / (T - 3)))
    cor = float(np.corrcoef(eps, dx - dx.mean())[0, 1])
    r_par = float(np.clip(math.sqrt(1.25) * cor, -0.95, 0.95))
    dz = np.diff(z)
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(11, 5, idx)))
    zb = z[0] + np.concatenate([np.zeros((B5, 1)), np.cumsum(dz[rng.integers(0, T, (B5, T))], axis=1)], axis=1)
    p5 = (1 + np.sum(phi_hat(zb) <= ph)) / (B5 + 1)
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(11, 6, idx)))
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

    def inv(col, v):
        qs = q[:, col]
        if v >= qs[-1]:
            return 1.0
        if v <= qs[0]:
            return 0.0
        return float(np.interp(v, np.maximum.accumulate(qs), GRID))

    incl1 = bool(ph >= q[-1, 0])
    rej5 = bool(p5 < 0.05)
    regla = "R1" if (not rej5 and incl1) else ("R2" if (rej5 and not incl1) else "R3")
    xi = (eps - eps.mean()) / eps.std()
    return dict(T=T, mu=mu, sd=sd, x0=float(x[0]), phi_ols=ph, phi_mu=inv(1, ph), phi_lo=inv(2, ph),
                phi_hi=inv(0, ph), sigma=sig, r=r_par, corr_eps_dx=cor, p_E5=float(p5), regla=regla,
                z_fm=regla != "R2", xi_emp=sorted(float(v) for v in xi))


def main():
    rows = list(csv.DictReader(open(EXTRACT, encoding="utf-8")))
    data = {}
    for r in rows:
        data.setdefault(r["iso3"], {})[int(r["anio"])] = r
    cal = json.load(open(CAL))
    os.makedirs(OUT, exist_ok=True)
    log = []
    worst = 0.0
    for c in ("BOL", "ECU"):
        i = cal["panel"].index(c)
        yrs = range(1960, 2024)
        x = np.array([num(data[c][y]["ln_y_ppa2021"]) for y in yrs])
        z = np.array([num(data[c][y]["v2x_pubcorr"]) for y in yrs])
        k = calibrate(x, z, i)
        for key in ("mu", "sd", "x0", "phi_mu", "phi_lo", "phi_hi", "sigma", "r"):
            worst = max(worst, abs(k[key] - cal[key][i]))
        worst = max(worst, float(np.max(np.abs(np.array(k["xi_emp"]) - np.array(cal["xi_emp"][i])))))
        if k["z_fm"] != bool(cal["z_fm"][i]):
            worst = np.inf
    ok = worst <= 1e-9
    log.append(f"V-CAL BOL y ECU frente a calibration.json: max|dif| {worst:.2e} -> {'OK' if ok else 'FALLA'}")
    print(log[-1])
    if not ok:
        raise SystemExit(1)
    summary = []
    for name, iso, col, tr, y0, y1, idx in UNITS:
        d = data[iso]
        if y0 is None:
            y0 = min(y for y in d if d[y][col] != "")
        yrs = range(y0, y1 + 1)
        x = np.array([num(d[y][col]) for y in yrs])
        if tr == "log":
            x = np.log(x)
        z = np.array([num(d[y]["v2x_pubcorr"]) for y in yrs])
        if np.isnan(x).any() or np.isnan(z).any():
            raise SystemExit(f"{name}: missing values in {y0}-{y1}")
        k = calibrate(x, z, idx)
        out = dict(panel=[name], iso3=iso, ingreso=col, transformacion=tr, window=f"{y0 + 1}-{y1}",
                   anio_inicial=y0, T=k["T"],
                   **{key: [k[key]] for key in ("mu", "sd", "x0", "phi_ols", "phi_mu", "phi_lo", "phi_hi",
                                                "sigma", "r", "corr_eps_dx", "p_E5")},
                   control_rule=[k["regla"]], z_fm=[k["z_fm"]], xi_emp=[k["xi_emp"]], indice_semilla=idx)
        json.dump(out, open(os.path.join(OUT, f"cal_{name}.json"), "w"), indent=1)
        summary.append(f"{name}: {y0 + 1}-{y1} (T = {k['T']}), ingreso {col} ({tr}); mu {k['mu']:.4f} sd {k['sd']:.4f}; "
                       f"phi_ols {k['phi_ols']:.3f} phi~ {k['phi_mu']:.3f} [{k['phi_lo']:.3f}; {k['phi_hi']:.3f}]; "
                       f"p_E5 {k['p_E5']:.4f} {k['regla']} z_fm {k['z_fm']}; sigma {k['sigma']:.4f} r {k['r']:.3f}")
        print(summary[-1])
    open(os.path.join(OUT, "calibrate_extra_units_log.txt"), "w", encoding="utf-8").write("\n".join(log + summary) + "\n")


if __name__ == "__main__":
    main()
