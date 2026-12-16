"""Calibration of the regressor processes of the simulations (income and the corruption control).

  income : mu_i, sd_i of Delta ln y (1961-2023) and x0_i = ln y in 1960, with the WDI income series
           ln_y_ppa2021_wdi (s01c_calibrate_processes.py recalibrates with the main series
           ln_y_ppa2021, which differs only for Trinidad and Tobago)
  control: z_t = a + b t + phi z_{t-1} + eps_t (OLS, 1961-2023); median-unbiased phi by inversion
           of the simulated median of the OLS estimator (Andrews, 1993); 90 % bounds, innovation
           scale, correlation with income growth and mean measurement interval (HPD).
Only income and the control are read; no footprint, biocapacity or LCF series.

Usage:  python s01b_calibrate_control.py <package_root>
Outputs (results/calibration/): m_phi.csv, control_processes.csv, calibration_control.json,
        calibrate_control_log.txt
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
MASTER = ROOT / "data/lcf_lac_panel.csv"
SHA_REF = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
BASE = ROOT / "results/sim_base"
OUT = ROOT / "results/calibration"

PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
COLS = ["iso3", "anio", "bloque", "u_panel21", "v_principal", "ln_y_ppa2021_wdi", "v2x_pubcorr",
        "v2x_pubcorr_codelow", "v2x_pubcorr_codehigh", "finst_snr_v2x_pubcorr"]
Y0, Y1 = 1960, 2023
T = Y1 - Y0
GRID = np.round(np.arange(0, 101) / 100, 2)
REPS_M = 50000
SEED = 20261114

LOG = []


def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def annihilator(n):
    t = np.arange(1, n + 1, dtype=float)
    D = np.column_stack([np.ones(n), t])
    return np.eye(n) - D @ np.linalg.pinv(D)


def phi_ols_many(Z, P):
    yl = Z[:, 1:] @ P.T
    xl = Z[:, :-1] @ P.T
    return np.sum(yl * xl, axis=1) / np.sum(xl * xl, axis=1)


def m_phi_table():
    P = annihilator(T)
    rows = []
    e = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(1,))).standard_normal((REPS_M, T + 1))
    for phi in GRID:
        Z = np.zeros((REPS_M, T + 1))
        Z[:, 0] = e[:, 0] / math.sqrt(1 - phi ** 2) if phi < 1 else 0.0
        for t in range(1, T + 1):
            Z[:, t] = phi * Z[:, t - 1] + e[:, t]
        est = phi_ols_many(Z, P)
        q05, q50, q95 = np.quantile(est, [0.05, 0.50, 0.95])
        rows.append(dict(phi=float(phi), q05=float(q05), q50=float(q50), q95=float(q95),
                         mean=float(est.mean()), reps=REPS_M))
    for key in ("q05", "q50", "q95"):
        v = np.array([r[key] for r in rows])
        if not np.all(np.diff(v) > 0):
            raise SystemExit(f"m(phi): {key} is not strictly increasing; enlarge REPS_M")
    return rows


def invert(value, qs):
    if value >= qs[-1]:
        return 1.0
    if value <= qs[0]:
        return 0.0
    return float(np.interp(value, qs, GRID))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sha = sha256(MASTER)
    log(f"V0 SHA-256 master: {sha} {'OK' if sha == SHA_REF else 'FALLA'}")
    if sha != SHA_REF:
        raise SystemExit("SHA-256 of the master base differs from the reference")
    data = {c: {} for c in PANEL}
    blocks = {}
    with open(MASTER, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        missing = [c for c in COLS if c not in rd.fieldnames]
        if missing:
            raise SystemExit(f"columns not found: {missing}")
        for row in rd:
            r = {c: row[c] for c in COLS}
            if r["iso3"] not in data or r["u_panel21"] == "" or float(r["u_panel21"]) != 1:
                continue
            yr = int(r["anio"])
            if Y0 <= yr <= Y1:
                data[r["iso3"]][yr] = r
                blocks[r["iso3"]] = r["bloque"]

    def series(c, col):
        return np.array([float(data[c][y][col]) for y in range(Y0, Y1 + 1)])

    for c in PANEL:
        yrs = sorted(data[c])
        if yrs != list(range(Y0, Y1 + 1)):
            raise SystemExit(f"{c}: incomplete years")
        for y in range(Y0 + 1, Y1 + 1):
            if float(data[c][y]["v_principal"]) != 1:
                raise SystemExit(f"{c} {y}: v_principal != 1")
        for col in ("ln_y_ppa2021_wdi", "v2x_pubcorr", "v2x_pubcorr_codelow", "v2x_pubcorr_codehigh"):
            if any(data[c][y][col] == "" for y in range(Y0, Y1 + 1)):
                raise SystemExit(f"{c}: missing {col}")
    log("V1 21 economias completas en 1960-2023 (ln_y_ppa2021, v2x_pubcorr y limites HPD): OK")

    cal = {r["iso3"]: r for r in csv.DictReader(open(BASE / "income_calibration.csv"))
           if r["ventana"] == "1961-2023"}
    x0c7 = dict(zip(*[json.load(open(BASE / "income_x0.json"))[k] for k in ("panel", "T63")]))
    inc, dmax = {}, [0.0, 0.0, 0.0]
    for c in PANEL:
        x = series(c, "ln_y_ppa2021_wdi")
        dx = np.diff(x)
        mu, sd = float(dx.mean()), float(dx.std(ddof=1))
        inc[c] = dict(mu=mu, sd=sd, x0=float(x[0]), dx=dx)
        dmax[0] = max(dmax[0], abs(mu - float(cal[c]["mu"])))
        dmax[1] = max(dmax[1], abs(sd - float(cal[c]["sd"])))
        dmax[2] = max(dmax[2], abs(x[0] - x0c7[c]))
    ok2 = dmax[0] <= 5e-7 and dmax[1] <= 5e-7 and dmax[2] <= 1e-5
    log(f"V2 ingreso frente a la calibracion base: |dmu| max {dmax[0]:.2e}, |dsd| max {dmax[1]:.2e} "
        f", |dx0| max {dmax[2]:.2e}: {'OK' if ok2 else 'FALLA'}")
    if not ok2:
        raise SystemExit("income calibration differs from the base calibration")

    log(f"m(phi): rejilla 0,00-1,00, {REPS_M} replicas comunes a todos los puntos, semilla {SEED}, spawn_key (1,)")
    mrows = m_phi_table()
    q05 = np.array([r["q05"] for r in mrows])
    q50 = np.array([r["q50"] for r in mrows])
    q95 = np.array([r["q95"] for r in mrows])
    with open(OUT / "m_phi.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mrows[0]))
        w.writeheader()
        w.writerows(mrows)
    log(f"m(phi): mediana en phi = 0,90: {q50[90]:.4f}; en phi = 1: {q50[100]:.4f}")

    t = np.arange(1, T + 1, dtype=float)
    Dreg = np.column_stack([np.ones(T), t])
    P = annihilator(T)
    rows, eps_all = [], []
    for c in PANEL:
        z = series(c, "v2x_pubcorr")
        X = np.column_stack([Dreg, z[:-1]])
        coef, *_ = np.linalg.lstsq(X, z[1:], rcond=None)
        eps = z[1:] - X @ coef
        a, b, ph = (float(v) for v in coef)
        sig = float(math.sqrt(eps @ eps / (T - 3)))
        dx = inc[c]["dx"]
        cor = float(np.corrcoef(eps, dx - dx.mean())[0, 1])
        r_par = float(np.clip(math.sqrt(1.25) * cor, -0.95, 0.95))
        ac1 = float(eps[1:] @ eps[:-1] / (eps @ eps))
        lo = series(c, "v2x_pubcorr_codelow")[1:]
        hi = series(c, "v2x_pubcorr_codehigh")[1:]
        s_hpd = float(np.mean((hi - lo) / 2))
        snr_col = data[c][Y1]["finst_snr_v2x_pubcorr"]
        snr = float(snr_col) if snr_col != "" else float("nan")
        resid = P @ z[1:]
        snr_re = float(np.std(resid, ddof=1) / s_hpd)
        sig_star = sig * math.sqrt(max(1 - snr ** -2, 0.0)) if snr > 0 else 0.0
        eps_all.append(eps)
        rows.append(dict(iso3=c, bloque=blocks[c], mu=inc[c]["mu"], sd=inc[c]["sd"], x0=inc[c]["x0"],
                         phi_ols=ph, phi_mu=invert(ph, q50), phi_lo=invert(ph, q95), phi_hi=invert(ph, q05),
                         sigma=sig, a=a, b=b, eps_ac1=ac1, corr_eps_dx=cor, r=r_par, s_hpd=s_hpd,
                         snr=snr, snr_recalc=snr_re, sigma_star=sig_star,
                         z1960=float(z[0]), z2023=float(z[-1])))
    dsnr = max(abs(r["snr"] - r["snr_recalc"]) for r in rows)
    log(f"V3 SNR recalculado frente a finst_snr_v2x_pubcorr: |dif| max {dsnr:.2e} "
        f"{'OK' if dsnr <= 1e-9 else 'FALLA'}")
    if dsnr > 1e-9:
        raise SystemExit("SNR recomputation differs from the master base")

    E = np.array(eps_all)
    DX = np.array([inc[c]["dx"] for c in PANEL])
    iu = np.triu_indices(len(PANEL), 1)
    ce = float(np.corrcoef(E)[iu].mean())
    cx = float(np.corrcoef(DX)[iu].mean())
    log(f"Diagnostico: correlacion transversal media de eps (control) {ce:.3f}; de Delta x {cx:.3f}")

    with open(OUT / "control_processes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    js = dict(panel=PANEL, T=T, window="1961-2023", source_sha256=SHA_REF,
              thresholds_note="zones from rho_hat.csv of the base design (T = 63)",
              cross_corr_eps=ce, cross_corr_dx=cx,
              **{k: [r[k] for r in rows] for k in rows[0] if k not in ("iso3", "bloque")},
              bloque=[r["bloque"] for r in rows])
    json.dump(js, open(OUT / "calibration_control.json", "w"), indent=1)
    for r in rows:
        log(f"{r['iso3']}: phi_ols {r['phi_ols']:.4f} phi_mu {r['phi_mu']:.4f} "
            f"[{r['phi_lo']:.4f}; {r['phi_hi']:.4f}] sigma {r['sigma']:.5f} r {r['r']:.3f} "
            f"snr {r['snr']:.3f}")
    (OUT / "calibrate_control_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
