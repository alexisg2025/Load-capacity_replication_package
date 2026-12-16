"""Monte Carlo of the size-corrected Lind-Mehlum critical values c_iZ by country and persistence zone.
Country statistics of specification (4) only, with y = u (the LCF is never used).

Sets:
  E  evaluation: the set E of the zone simulation regenerated with its seeds (2, D, k, c); used first
     to validate against zone_evaluation.csv and then to evaluate size.
  C  calibration: 19 values of rho x D1, D2 x 5,000 replications, seeds (10, D, c), chunks of 1,000.
  R  robustness: variants phi_lo, phi_hi, rho2_0, su_005, rho in {0.15, 0.45, 0.90}, D1 and D2,
     2,000 replications per cell, seeds (11, r, D, k).

Usage:  python s05a_sim_country_cv.py grid <grid_zones.json> <grid_country_cv.json>
        python s05a_sim_country_cv.py run <grid_country_cv.json> <calibration.json> <chunk_dir> <set: E|C|R> [n_processes]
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
import s03a_sim_zones as E1
from dgp_control_resampled import DGPControlResampled

warnings.filterwarnings("ignore")
REPS_C, CHUNK_C = 5000, 1000
REPS_R = 2000
RHO_R = (0.15, 0.45, 0.90)
VARIANTS = ("phi_lo", "phi_hi", "rho2_0", "su_005")


def build_grid(grid_zones):
    out = [dict(ch) for ch in grid_zones if ch["set"] == "E"]
    for D in (1, 2):
        for k, rho in enumerate(C.RHOS):
            for c in range(REPS_C // CHUNK_C):
                out.append(dict(id=f"C_D{D}_r{k:02d}_{c}", set="C", D=D, rho=rho, k=k, reps=CHUNK_C,
                                key=[10, D, c]))
    for r, var in enumerate(VARIANTS):
        for D in (1, 2):
            for rho in RHO_R:
                k = C.RHOS.index(rho)
                out.append(dict(id=f"R_{var}_D{D}_r{k:02d}", set="R", variant=var, D=D, rho=rho, k=k,
                                reps=REPS_R, key=[11, r, D, k]))
    return out


def make_dgp_variant(cal, ch):
    p = C.DYN[ch["D"]]
    phi = np.array(cal["phi_mu"])
    rho2, s_u = ch["rho"], 1.0
    if ch["variant"] == "phi_lo":
        phi = np.array(cal["phi_lo"])
    elif ch["variant"] == "phi_hi":
        phi = np.array(cal["phi_hi"])
    elif ch["variant"] == "rho2_0":
        rho2 = 0.0
    elif ch["variant"] == "su_005":
        s_u = 0.05
    return DGPControlResampled(C.T, cal["mu"], cal["sd"], cal["x0"], phi, np.array(cal["sigma"]) * p["scale"],
                   cal["r"], ch["rho"], rho2, C.RHO3, s_u, p["ma"], xi_emp=cal.get("xi_emp"))


def run_chunk_variant(ch, cal):
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence(C.SEED, spawn_key=tuple(ch["key"])))
    G = make_dgp_variant(cal, ch)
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
    cal = json.load(open(cal_path))
    res = run_chunk_variant(ch, cal) if ch["set"] == "R" else E1.run_chunk(ch, cal)
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        json.dump(build_grid(json.load(open(sys.argv[2]))), open(sys.argv[3], "w"), indent=0)
    elif cmd == "run":
        grid = json.load(open(sys.argv[2]))
        cal_path, out_dir, which = sys.argv[3], sys.argv[4], sys.argv[5]
        nproc = int(sys.argv[6]) if len(sys.argv) > 6 else 2
        os.makedirs(out_dir, exist_ok=True)
        todo = [(c, cal_path, out_dir) for c in grid if c["set"] == which]
        from multiprocessing import Pool
        with Pool(nproc) as p:
            for cid, sec in p.imap_unordered(worker, todo):
                print(cid, round(sec, 1), flush=True)
