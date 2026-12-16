"""Recomputation of the curvature decomposition with 50-digit arithmetic (mpmath) for one economy.

Usage:  python s08e_verify_curvature_mp.py <package_root> [ISO3]
"""
import csv
import json
import sys
from pathlib import Path

import mpmath as mp

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
C = sys.argv[2] if len(sys.argv) > 2 else "HTI"
mp.mp.dps = 50


def rd(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fm(y, x, z, zfm, M):
    T = len(y) - 1
    X = mp.matrix(T, 5)
    for t in range(T):
        X[t, 0], X[t, 1], X[t, 2], X[t, 3], X[t, 4] = 1, t + 1, x[t + 1], x[t + 1] ** 2, z[t + 1]
    Y = mp.matrix([y[t + 1] for t in range(T)])
    XtX = X.T * X
    u = Y - X * mp.lu_solve(XtX, X.T * Y)
    cols = [[u[t] for t in range(T)]]
    for s in ([x, z] if zfm else [x]):
        d = [s[t + 1] - s[t] for t in range(T)]
        m = sum(d) / T
        cols.append([a - m for a in d])
    n = len(cols)
    G = lambda j: mp.matrix([[sum(cols[a][t] * cols[b][t + j] for t in range(T - j)) / T for b in range(n)]
                             for a in range(n)])
    G0 = G(0)
    De = G0.copy()
    for j in range(1, M):
        De += (1 - mp.mpf(j) / M) * G(j)
    Om = De + De.T - G0
    a = mp.lu_solve(Om[1:, 1:], Om[1:, 0])
    lam = De[1:, 0] - De[1:, 1:].T * a
    yp = mp.matrix([Y[t] - sum(cols[k + 1][t] * a[k] for k in range(n - 1)) for t in range(T)])
    corr = mp.matrix([0, 0, lam[0] * T, lam[0] * 2 * sum(x[1:]), lam[1] * T if zfm else 0])
    th = mp.lu_solve(XtX, X.T * yp - corr)
    return th[2], th[3]


def main():
    rows = sorted([r for r in rd(ROOT / "data/derived/components_extract.csv") if r["iso3"] == C],
                  key=lambda r: int(r["anio"]))
    cal = json.load(open(ROOT / "results/calibration/calibration.json"))
    zfm = dict(zip(cal["panel"], [bool(v) for v in cal["z_fm"]]))[C]
    M = {r["iso3"]: int(r["M_LCF"]) for r in rd(ROOT / "results/estimation/M_LCF.csv")}[C]
    ref = {r["iso3"]: r for r in rd(ROOT / "results/curvature/curvature.csv")}[C]
    f = lambda k: [mp.mpf(r[k]) if r[k] != "" else None for r in rows]
    x, z = f("ln_y_ppa2021"), f("v2x_pubcorr")
    pob = [None] + [mp.log(1000 * v) for v in f("nefba_pop_miles")[1:]]
    efp = f("ln_efp_tot")
    deps = {"LCF": (f("ln_lcf_p"), 1, "LCF"), "BC": (f("ln_bc_tot"), 1, "c_BC"),
            "Pob": (pob, -1, "c_Pob"), "EF": ([None] + [efp[i] - pob[i] for i in range(1, len(rows))], -1, "c_EF")}
    lines = [f"V4 en multiprecision (mpmath {mp.__version__}, 50 digitos), {C}, M = {M}"]
    worst = worst_rel = 0.0
    for k, (y, sg, nm) in deps.items():
        b1, b2 = fm(y, x, z, zfm, M)
        for o, v in (("b1", b1), ("b2", b2)):
            r = float(ref[f"{o}_{nm}"])
            d = abs(float(sg * v) - r)
            worst, worst_rel = max(worst, d), max(worst_rel, d / abs(r))
            lines.append(f"  {k:3s} {o}: multiprecision {mp.nstr(sg * v, 18)}; fmols {r!r}; |dif| {d:.2e}")
    lines.append(f"  max|dif| de fmols frente a 50 digitos: {worst:.2e} (relativa {worst_rel:.2e})")
    print("\n".join(lines))
    with open(ROOT / "results/curvature/curvature_verification_mp.txt", "w", encoding="utf-8", newline="\n") as fo:
        fo.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
