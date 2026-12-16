"""Constants and routines of the persistence-zone Monte Carlo (series length, grid of rho, rho3,
dynamics D1 and D2 of the control, seeds, rho_hat).  Specification (4): intercept, trend, x, x^2
and the control.  D1: iid increments of the control; D2: MA(0.5) increments.

Sets: M (map of rho_hat medians, common random numbers across rho within each dynamic,
spawn key (1, D, c)) and E (evaluation, independent seeds (2, D, k, c)).

Usage:  python simcore_zones.py grid <grid_zones.json>
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import fmols as g
import dgp_control as F

warnings.filterwarnings("ignore")
SEED = 20261115
T = 63
RHOS = [round(0.05 * k, 2) for k in range(19)]
RHO3 = 0.3
CHUNK = 1000
REPS = 2000
DYN = {1: dict(ma=0.0, scale=1.0), 2: dict(ma=0.5, scale=1 / math.sqrt(1.25))}


def build_grid():
    out = []
    for D in (1, 2):
        for k, rho in enumerate(RHOS):
            for c in range(REPS // CHUNK):
                out.append(dict(id=f"M_D{D}_r{k:02d}_{c}", set="M", D=D, rho=rho, k=k, reps=CHUNK,
                                key=[1, D, c]))
                out.append(dict(id=f"E_D{D}_r{k:02d}_{c}", set="E", D=D, rho=rho, k=k, reps=CHUNK,
                                key=[2, D, k, c]))
    return out


def make_dgp(cal, D, rho):
    p = DYN[D]
    return F.DGPControl(T, cal["mu"], cal["sd"], cal["x0"], cal["phi_mu"],
                    np.array(cal["sigma"]) * p["scale"], cal["r"], rho, rho, RHO3, 1.0, p["ma"])


def rho_hat(u):
    return float(u[1:] @ u[:-1] / (u[:-1] @ u[:-1]))


def run_chunk(ch, cal):
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=tuple(ch["key"])))
    G = make_dgp(cal, ch["D"], ch["rho"])
    N, R = G.N, ch["reps"]
    nan = np.full
    res = dict(b=nan((R, N, 2), np.nan), v=nan((R, N, 3), np.nan), xr=nan((R, N, 2), np.nan),
               rh=nan((R, N), np.nan), tg=nan((R, N), np.nan), se=nan((R, N), np.nan),
               fail=np.zeros(R, bool))
    for rep in range(R):
        x, z, u = G.draw(rng)
        try:
            for i in range(N):
                r = g.fm_unit(u[:, i], x[:, i], z[:, i][:, None], None, 2, "ct")
                V = r["V"]
                res["b"][rep, i] = r["theta"][:2]
                res["v"][rep, i] = (V[0, 0], V[0, 1], V[1, 1])
                res["xr"][rep, i] = (r["x"].min(), r["x"].max())
                res["rh"][rep, i] = rho_hat(r["up"])
                res["se"][rep, i] = math.sqrt(V[2, 2])
                res["tg"][rep, i] = r["theta"][2] / res["se"][rep, i]
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
            res["fail"][rep] = True
    res["seconds"] = np.array(time.time() - t0)
    return res


def worker(args):
    ch, cal_path, out_dir = args
    fn = os.path.join(out_dir, ch["id"] + ".npz")
    if os.path.exists(fn):
        return ch["id"], 0.0
    cal = json.load(open(cal_path))
    res = run_chunk(ch, cal)
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        json.dump(build_grid(), open(sys.argv[2], "w"), indent=0)
