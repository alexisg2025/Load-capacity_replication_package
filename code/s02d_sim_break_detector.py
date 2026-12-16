"""Critical values and finite-sample behaviour of the self-normalised moving-window detector of
Knorre, Wagner and Grupe (2021), eq. (29), with weights g(s) = s^5 (intercept and trend) or s^3
(intercept only); calibration fraction 30/63 (1961-1990 of 1961-2023).

Usage: python s02d_sim_break_detector.py cv <reps> <out.csv>
       python s02d_sim_break_detector.py val <reps> <cv.csv> <out.csv>
       python s02d_sim_break_detector.py fs <reps> <cv.csv> <out.csv>
Outputs: break_detector_cv.csv, break_detector_val.csv, break_detector_fs.csv
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np

import dgp_income as D
import fmols as g

ROOT = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(ROOT, "..", "results", "sim_base")
M_FRAC = 30 / 63
WINDOWS = (0.1, 0.2, 0.3)
LEVELS = (0.90, 0.95, 0.975, 0.99)


def cv_part(reps, out):
    G = 1000
    m = int(math.floor(M_FRAC * G))
    rows = []
    for det in ("ct", "c"):
        for k in (1, 2, 3):
            rng = np.random.default_rng(np.random.SeedSequence(20261110, spawn_key=(77, k, det == "ct")))
            t0 = time.time()
            sup = {n: np.empty(reps) for n in WINDOWS}
            tt = np.arange(1, G + 1) / G
            Dm = np.column_stack([np.ones(G), tt]) if det == "ct" else np.ones((G, 1))
            for r in range(reps):
                e = rng.standard_normal((G, 1 + k))
                x = np.cumsum(e[:, 1]) / math.sqrt(G)
                cols = [Dm, x, x ** 2]
                if k > 1:
                    cols.append(np.cumsum(e[:, 2:], axis=0) / math.sqrt(G))
                Z = np.column_stack(cols)
                u = e[:, 0]
                b = np.linalg.lstsq(Z[:m], u[:m], rcond=None)[0]
                S = np.cumsum(u - Z @ b)
                for n in WINDOWS:
                    sup[n][r] = g.knorre_stat(S, m, n, det)[0]
            for n in WINDOWS:
                q = np.quantile(sup[n], LEVELS)
                rows.append(dict(det=det, k_I1=k, m=round(M_FRAC, 4), n=n, reps=reps, G=G,
                                 **{f"q{lv}": round(float(v), 4) for lv, v in zip(LEVELS, q)}))
            print(det, k, f"{time.time() - t0:.0f}s", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fs_part(reps, cvfile, out):
    cv = {(r["det"], int(r["k_I1"]), float(r["n"])): float(r["q0.95"]) for r in csv.DictReader(open(cvfile))}
    T, m_obs, tb = 63, 30, 40
    mu, sd = D.calibration_arrays(os.path.join(TAB, "income_calibration.csv"), T)
    x0 = np.array(json.load(open(os.path.join(TAB, "income_x0.json")))["T63"])
    mid, R = D.design_range(T, mu, sd, x0, np.random.default_rng(7 + T), 4000)
    rows = []
    cvfs = {}
    cid = 0
    for kz in (0, 1):
        for rho in (0.0, 0.3, 0.6, 0.9):
            for brk in ("none", "level", "slope"):
                cid += 1
                rng = np.random.default_rng(np.random.SeedSequence(20261110, spawn_key=(88, cid)))
                G = D.DGP(T, mu, sd, x0, mid, R, rho, rho, 0.3, "i", 2.0, kz=kz)
                rej = {n: [] for n in WINDOWS}
                delay = {n: [] for n in WINDOWS}
                sups = {n: [] for n in WINDOWS}
                t0 = time.time()
                for _ in range(reps):
                    y, x, z, b1, b2 = G.draw(rng)
                    after = (np.arange(T + 1) >= tb)[:, None]
                    if brk == "level":
                        y = y + 2.0 * after
                    elif brk == "slope":
                        y = y + 0.5 * b2 * (x ** 2 - x[tb] ** 2) * after
                    for i in range(21):
                        S, _ = g.knorre_path(y[:, i], x[:, i], z[:, i, :] if kz else None, 2, "ct", m_obs)
                        for n in WINDOWS:
                            stat, _, h = g.knorre_stat(S, m_obs, n, "ct")
                            c = cv[("ct", 1 + kz, n)]
                            rj = stat > c
                            rej[n].append(rj)
                            sups[n].append(stat)
                            if rj and brk != "none":
                                first = m_obs + 1 + int(np.argmax(h > c))
                                delay[n].append(first - tb)
                for n in WINDOWS:
                    if brk == "none":
                        cvfs[(kz, rho, n)] = float(np.quantile(sups[n], 0.95))
                    rows.append(dict(kz=kz, rho1=rho, rho2=rho, rho3=0.3, brk=brk, n=n, reps=reps,
                                     rej_cv_limit=round(float(np.mean(rej[n])), 4),
                                     cv_limit=cv[("ct", 1 + kz, n)],
                                     cv_finite_95=round(cvfs[(kz, rho, n)], 2),
                                     rej_size_corrected=round(float(np.mean(np.array(sups[n]) > cvfs[(kz, rho, n)])), 4),
                                     median_delay=float(np.median(delay[n])) if delay[n] else ""))
                print(kz, rho, brk, f"{time.time() - t0:.0f}s", flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def val_part(reps, cvfile, out):
    cv = {(r["det"], int(r["k_I1"]), float(r["n"])): float(r["q0.95"]) for r in csv.DictReader(open(cvfile))}
    T, m_obs = 630, 300
    rows = []
    for det, drift in (("ct", 0.0), ("c", 0.0), ("ct", 0.02)):
        rng = np.random.default_rng(np.random.SeedSequence(20261110, spawn_key=(99, det == "ct", int(drift * 100))))
        rej = {n: 0 for n in WINDOWS}
        for _ in range(reps):
            e = rng.standard_normal((T + 1, 2))
            x = 9 + np.cumsum(drift + 0.04 * e[:, 1])
            y = -20 * x + 1.1 * x ** 2 + e[:, 0]
            S, _ = g.knorre_path(y, x, None, 2, det, m_obs)
            for n in WINDOWS:
                rej[n] += g.knorre_stat(S, m_obs, n, det)[0] > cv[(det, 1, n)]
        for n in WINDOWS:
            rows.append(dict(det=det, drift=drift, T=T, m_obs=m_obs, n=n, reps=reps,
                             size_5pct=round(rej[n] / reps, 4)))
        print(det, flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "cv":
        cv_part(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "val":
        val_part(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        fs_part(int(sys.argv[2]), sys.argv[3], sys.argv[4])
