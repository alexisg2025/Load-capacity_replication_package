"""Monte Carlo of the persistence zones: country statistics of specification (4) under the
resampled control process (dgp_control_resampled.py) and z_fm by economy.  Grid, sets and seeds
are those of simcore_zones.py.

Usage:  python s03a_sim_zones.py run <grid_zones.json> <calibration.json> <out_dir> [n_processes]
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
import simcore_zones as C
from dgp_control_resampled import DGPControlResampled

warnings.filterwarnings("ignore")


def make_dgp(cal, D, rho):
    p = C.DYN[D]
    return DGPControlResampled(C.T, cal["mu"], cal["sd"], cal["x0"], cal["phi_mu"],
                   np.array(cal["sigma"]) * p["scale"], cal["r"], rho, rho, C.RHO3, 1.0, p["ma"],
                   xi_emp=cal.get("xi_emp"))


def run_chunk(ch, cal):
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence(C.SEED, spawn_key=tuple(ch["key"])))
    G = make_dgp(cal, ch["D"], ch["rho"])
    N, R = G.N, ch["reps"]
    zfm = cal.get("z_fm", [True] * N)
    nan = np.full
    res = dict(b=nan((R, N, 2), np.nan), v=nan((R, N, 3), np.nan), xr=nan((R, N, 2), np.nan),
               rh=nan((R, N), np.nan), tg=nan((R, N), np.nan), se=nan((R, N), np.nan),
               fail=np.zeros(R, bool))
    for rep in range(R):
        x, z, u = G.draw(rng)
        try:
            for i in range(N):
                r = g.fm_unit(u[:, i], x[:, i], z[:, i][:, None], None, 2, "ct", z_fm=bool(zfm[i]))
                V = r["V"]
                res["b"][rep, i] = r["theta"][:2]
                res["v"][rep, i] = (V[0, 0], V[0, 1], V[1, 1])
                res["xr"][rep, i] = (r["x"].min(), r["x"].max())
                res["rh"][rep, i] = C.rho_hat(r["up"])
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
    res = run_chunk(ch, json.load(open(cal_path)))
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    grid = json.load(open(sys.argv[2]))
    if cmd == "run":
        cal_path, out_dir = sys.argv[3], sys.argv[4]
        nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        os.makedirs(out_dir, exist_ok=True)
        from multiprocessing import Pool
        with Pool(nproc) as p:
            for cid, sec in p.imap_unordered(worker, [(c, cal_path, out_dir) for c in grid]):
                print(cid, round(sec, 1), flush=True)
