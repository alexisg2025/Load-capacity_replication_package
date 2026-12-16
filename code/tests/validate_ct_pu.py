"""Validation of the C_T and P_u implementations against Wagner (2023), Tables 6 and 7 (T = 1000,
iid errors, Bartlett kernel, Andrews bandwidth).  Seed 20261110.

Usage: python tests/validate_ct_pu.py
"""
import os as _os
import sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path.insert(0, _os.path.join(_HERE, ".."))

import csv
import sys
import time

import numpy as np

import fmols as g

OUT = sys.argv[1] if len(sys.argv) > 1 else _os.path.join(_HERE, "..", "..", "results", "sim_base", "ct_pu_validation.csv")
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
T = 1000
CONF = [("ct", 1, 0), ("ct", 2, 0), ("ct", 3, 0), ("c", 1, 0), ("ct", 1, 1)]


def one(rng, det, m, kw, spurious):
    e = rng.standard_normal((T + 1, 1 + m + kw))
    x = np.cumsum(e[:, 1])
    z = np.cumsum(e[:, 2:1 + m], axis=0) if m > 1 else None
    w = e[:, 1 + m:] if kw else None
    u = np.cumsum(e[:, 0]) if spurious else e[:, 0]
    y = u if spurious else 0.5 * x + 0.1 * x ** 2 + u
    r = g.fm_unit(y, x, z, w, 2, det)
    return g.ct_stat(r), (g.pu_stat(r) if kw == 0 else np.nan)


def main():
    rng = np.random.default_rng(20261110)
    rows = []
    for det, m, kw in CONF:
        t0 = time.time()
        ct0 = np.array([one(rng, det, m, kw, False)[0] for _ in range(REPS)])
        pu1 = np.array([one(rng, det, m, kw, True)[1] for _ in range(REPS)]) if kw == 0 else None
        for lev in (0.90, 0.95):
            rows.append(dict(stat="C_T", det=det, m=m, kw=kw, quantile=lev,
                             simulated=round(float(np.quantile(ct0, lev)), 4),
                             table=g.CT_CV[(det, m)][lev], reps=REPS, T=T))
            if pu1 is not None:
                rows.append(dict(stat="P_u", det=det, m=m, kw=kw, quantile=lev,
                                 simulated=round(float(np.quantile(pu1, lev)), 4),
                                 table=g.PU_CV[(det, m)][lev], reps=REPS, T=T))
        print(det, m, kw, f"{time.time() - t0:.0f}s", flush=True)
    with open(OUT, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
