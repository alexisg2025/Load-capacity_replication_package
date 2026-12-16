"""Calibration file of the persistence-zone and block simulations (calibration_processes.json).

Same computations as s01b_calibrate_control.py; the m(phi) table is taken from m_phi.csv, since it
depends only on T and the deterministic terms.

Usage:  python s01c_calibrate_processes.py <package_root>
Outputs (results/calibration/): calibration_processes.json, control_processes_final.csv,
        calibrate_processes_log.txt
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
CTRL = ROOT / "results/calibration"
OUT = ROOT / "results/calibration"

PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
COLS = ["iso3", "anio", "bloque", "u_panel21", "v_principal", "ln_y_ppa2021", "v2x_pubcorr",
        "v2x_pubcorr_codelow", "v2x_pubcorr_codehigh", "finst_snr_v2x_pubcorr"]
Y0, Y1 = 1960, 2023
T = Y1 - Y0
GRID = np.round(np.arange(0, 101) / 100, 2)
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


def invert(value, qs):
    if value >= qs[-1]:
        return 1.0
    if value <= qs[0]:
        return 0.0
    return float(np.interp(value, qs, GRID))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sha = sha256(MASTER)
    if sha != SHA_REF:
        raise SystemExit(f"SHA-256 of the panel dataset differs from the reference: {sha}")
    log(f"V0 SHA-256 panel dataset: {sha} OK")
    data, blocks = {c: {} for c in PANEL}, {}
    with open(MASTER, encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            r = {c: row[c] for c in COLS}
            if r["iso3"] in data and r["u_panel21"] == "1" and Y0 <= int(r["anio"]) <= Y1:
                data[r["iso3"]][int(r["anio"])] = r
                blocks[r["iso3"]] = r["bloque"]

    def series(c, col):
        return np.array([float(data[c][y][col]) for y in range(Y0, Y1 + 1)])

    for c in PANEL:
        if sorted(data[c]) != list(range(Y0, Y1 + 1)):
            raise SystemExit(f"{c}: incomplete years")
    log("V1 21 economias completas en 1960-2023: OK")

    mrows = list(csv.DictReader(open(CTRL / "m_phi.csv")))
    q05, q50, q95 = (np.array([float(r[k]) for r in mrows]) for k in ("q05", "q50", "q95"))
    old = {r["iso3"]: r for r in csv.DictReader(open(CTRL / "control_processes.csv"))}

    t = np.arange(1, T + 1, dtype=float)
    Dreg = np.column_stack([np.ones(T), t])
    rows, dmax_inc, dmax_ctl, dmax_r = [], 0.0, 0.0, 0.0
    for c in PANEL:
        x = series(c, "ln_y_ppa2021")
        dx = np.diff(x)
        mu, sd = float(dx.mean()), float(dx.std(ddof=1))
        z = series(c, "v2x_pubcorr")
        X = np.column_stack([Dreg, z[:-1]])
        coef, *_ = np.linalg.lstsq(X, z[1:], rcond=None)
        eps = z[1:] - X @ coef
        ph = float(coef[2])
        sig = float(math.sqrt(eps @ eps / (T - 3)))
        cor = float(np.corrcoef(eps, dx - dx.mean())[0, 1])
        r_par = float(np.clip(math.sqrt(1.25) * cor, -0.95, 0.95))
        lo = series(c, "v2x_pubcorr_codelow")[1:]
        hi = series(c, "v2x_pubcorr_codehigh")[1:]
        s_hpd = float(np.mean((hi - lo) / 2))
        snr = float(data[c][Y1]["finst_snr_v2x_pubcorr"])
        sig_star = sig * math.sqrt(max(1 - snr ** -2, 0.0)) if snr > 0 else 0.0
        row = dict(iso3=c, bloque=blocks[c], mu=mu, sd=sd, x0=float(x[0]), phi_ols=ph,
                   phi_mu=invert(ph, q50), phi_lo=invert(ph, q95), phi_hi=invert(ph, q05),
                   sigma=sig, corr_eps_dx=cor, r=r_par, s_hpd=s_hpd, snr=snr, sigma_star=sig_star)
        rows.append(row)
        o = old[c]
        if c != "TTO":
            for k in ("mu", "sd", "x0"):
                dmax_inc = max(dmax_inc, abs(row[k] - float(o[k])))
            dmax_r = max(dmax_r, abs(row["r"] - float(o["r"])))
        for k in ("phi_mu", "phi_lo", "phi_hi", "sigma", "s_hpd", "snr", "sigma_star"):
            dmax_ctl = max(dmax_ctl, abs(row[k] - float(o[k])))
    ok = dmax_inc <= 1e-12 and dmax_ctl <= 1e-12 and dmax_r <= 1e-12
    log(f"V2 frente a block design: ingreso (20 economias sin TTO) |dif| max {dmax_inc:.2e}; "
        f"control (21) |dif| max {dmax_ctl:.2e}; r (sin TTO) |dif| max {dmax_r:.2e}: {'OK' if ok else 'FALLA'}")
    if not ok:
        raise SystemExit("calibration differs from block design beyond TTO")
    tto, o = rows[PANEL.index("TTO")], old["TTO"]
    log(f"TTO (final frente a calibracion del control): mu {tto['mu']:.6f} ({float(o['mu']):.6f}); sd {tto['sd']:.6f} "
        f"({float(o['sd']):.6f}); x0 {tto['x0']:.6f} ({float(o['x0']):.6f}); r {tto['r']:.4f} ({float(o['r']):.4f})")

    with open(OUT / "control_processes_final.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    js = dict(panel=PANEL, T=T, window="1961-2023", source_sha256=SHA_REF,
              **{k: [r[k] for r in rows] for k in rows[0] if k not in ("iso3", "bloque")},
              bloque=[r["bloque"] for r in rows])
    json.dump(js, open(OUT / "calibration_processes.json", "w"), indent=1)
    (OUT / "calibrate_processes_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
