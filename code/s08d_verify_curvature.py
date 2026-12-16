"""Independent recomputation of the curvature decomposition without fmols.py (check V4).

Usage:  python s08d_verify_curvature.py <package_root>
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]


def rd(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def bartlett_lrv(W, M):
    T, n = W.shape
    G0 = np.zeros((n, n))
    for t in range(T):
        G0 += np.outer(W[t], W[t])
    G0 /= T
    De = G0.copy()
    for j in range(1, M):
        Gj = np.zeros((n, n))
        for t in range(T - j):
            Gj += np.outer(W[t], W[t + j])
        De += (1.0 - j / M) * Gj / T
    return De + De.T - G0, De


def fmols(y, x, z, zfm, M):
    T = len(y) - 1
    t = np.arange(1, T + 1, dtype=float)
    D = np.column_stack([np.ones(T), t])
    X = np.column_stack([x[1:], x[1:] ** 2, z[1:]])
    res = lambda a: a - D @ np.linalg.lstsq(D, a, rcond=None)[0]
    Xr = np.column_stack([res(X[:, j]) for j in range(X.shape[1])])
    yr = res(y[1:])
    b_ols = np.linalg.solve(Xr.T @ Xr, Xr.T @ yr)
    u = yr - Xr @ b_ols
    V = [np.diff(x)] + ([np.diff(z)] if zfm else [])
    V = np.column_stack(V)
    V = V - V.mean(axis=0)
    Om, De = bartlett_lrv(np.column_stack([u, V]), M)
    a = np.linalg.solve(Om[1:, 1:], Om[1:, 0])
    lam = De[1:, 0] - De[1:, 1:].T @ a
    corr = np.array([lam[0] * T, lam[0] * 2 * np.sum(x[1:]), lam[1] * T if zfm else 0.0])
    yplus = res(y[1:] - V @ a)
    return np.linalg.solve(Xr.T @ Xr, Xr.T @ yplus - corr)


def main():
    rows = []
    with open(ROOT / "data/derived/components_extract.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["iso3"] in PANEL and 1960 <= int(r["anio"]) <= 2023:
                rows.append(r)
    cal = json.load(open(ROOT / "results/calibration/calibration.json"))
    zfm = dict(zip(cal["panel"], [bool(v) for v in cal["z_fm"]]))
    M = {r["iso3"]: int(r["M_LCF"]) for r in rd(ROOT / "results/estimation/M_LCF.csv")}
    ref = {r["iso3"]: r for r in rd(ROOT / "results/curvature/curvature.csv")}
    worst_ref = worst_sum = 0.0
    for c in PANEL:
        rr = sorted([r for r in rows if r["iso3"] == c], key=lambda r: int(r["anio"]))
        f = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rr])
        x, z = f("ln_y_ppa2021"), f("v2x_pubcorr")
        pob = np.log(1000.0 * f("nefba_pop_miles"))
        deps = {"LCF": f("ln_lcf_p"), "BC": f("ln_bc_tot"), "Pob": pob, "EF": f("ln_efp_tot") - pob}
        th = {k: fmols(v, x, z, zfm[c], M[c]) for k, v in deps.items()}
        xlo, xhi = float(np.min(x[1:])), float(np.max(x[1:]))
        for name, fn in (("b1", lambda b: b[0]), ("b2", lambda b: b[1]),
                         ("s_xmin", lambda b: b[0] + 2 * b[1] * xlo), ("s_xmax", lambda b: b[0] + 2 * b[1] * xhi)):
            tot, cb, cp, ce = fn(th["LCF"]), fn(th["BC"]), -fn(th["Pob"]), -fn(th["EF"])
            worst_sum = max(worst_sum, abs(tot - (cb + cp + ce)))
            for part, v in (("LCF", tot), ("c_BC", cb), ("c_Pob", cp), ("c_EF", ce)):
                worst_ref = max(worst_ref, abs(v - float(ref[c][f"{name}_{part}"])))
    line1 = f"V4 recalculo independiente (sin fmols) frente a curvature.csv, 21 paises: max|dif| {worst_ref:.2e}"
    line2 = f"V4 suma exacta (5) con el recalculo independiente: max|err| {worst_sum:.2e}"
    print(line1)
    print(line2)
    with open(ROOT / "results/curvature/curvature_verification.txt", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("Check V4 (auxiliares/s08d_verify_curvature.py)\n" + line1 + "\n" + line2 + "\n")


if __name__ == "__main__":
    main()
