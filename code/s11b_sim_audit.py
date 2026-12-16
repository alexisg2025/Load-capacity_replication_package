"""Monte Carlo of the audit of identification: regenerated country-level sets with rho = 1 (power
of C_T against no cointegration), new units (JAM, SLV, VEN, VEN-M) and the power analysis for
T in {63, 100, 150, 200} with oracle critical values (Sections 4.3, 4.6, 4.7; Tables A3-A5).
Base seed 20261115; keys are documented in grid().

Usage:  python s11b_sim_audit.py grid <family> <out_grid.json> [grid_country_cv.json]
        python s11b_sim_audit.py run <grid.json> <calibration.json> <chunk_dir> [n_processes]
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
from scipy.special import ndtr

warnings.filterwarnings("ignore")
RHOS = C.RHOS
RHO_POT = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
T_POT = [63, 100, 150, 200]


class DGPC14(DGPControlResampled):

    def __init__(self, *args, unit_root=False, **kw):
        super().__init__(*args, **kw)
        self.unit_root = unit_root

    def draw(self, rng):
        if not self.unit_root:
            return super().draw(rng)
        T, N, B = self.T, self.N, self.burn
        n = T + 1 + B + 1
        e = rng.standard_normal((n, N)) @ self.L.T
        eta = rng.standard_normal((n, N)) @ self.L.T
        xi = rng.standard_normal((n, N)) @ self.L.T
        if self.xi_emp is not None:
            U = ndtr(xi)
            for i, v in enumerate(self.xi_emp):
                xi[:, i] = v[np.minimum((U[:, i] * len(v)).astype(int), len(v) - 1)]
        rng.uniform(-0.05, 0.05, N)
        r2 = self.rho2 + rng.uniform(-0.05, 0.05, N) if self.rho2 > 0 else np.zeros(N)
        zeta = self.r * eta + np.sqrt(1 - self.r ** 2) * xi
        shock = e + r2 * (eta + zeta)
        zz = np.zeros((n, N))
        dz = self.sigma * (zeta + self.ma * np.vstack([np.zeros((1, N)), zeta[:-1]]))
        for t in range(1, n):
            zz[t] = self.phi * zz[t - 1] + dz[t]
        u = np.cumsum(shock[B + 1:], axis=0)
        u = self.s_u * (u - u[0])
        z = zz[B + 1:]
        z = np.where(self.phi >= 1, z - z[0], z)
        c = self.sd / math.sqrt(1.25)
        v = c * (eta[1:] + 0.5 * eta[:-1])[B:]
        x = self.x0 + np.cumsum(self.mu + v, axis=0)
        x = x - x[0] + self.x0
        return x, z, u


def make_dgp(cal, D, rho, T, unit_root=False):
    p = C.DYN[D]
    return DGPC14(T, cal["mu"], cal["sd"], cal["x0"], cal["phi_mu"],
                  np.array(cal["sigma"]) * p["scale"], cal["r"], rho, rho, C.RHO3, 1.0, p["ma"],
                  xi_emp=cal.get("xi_emp"), unit_root=unit_root)


def build_grid(family, grid_cv=None):
    out = []
    if family == "alc":
        for ch in json.load(open(grid_cv)):
            if ch["set"] in ("C", "E"):
                out.append(dict(ch, T=63))
        for D in (1, 2):
            for c in range(2):
                out.append(dict(id=f"X_D{D}_{c}", set="X", D=D, rho=0.9, k=-1, reps=1000, key=[41, D, c], T=63))
    elif family.startswith("u"):
        j = int(family[1:])
        for D in (1, 2):
            for k, rho in enumerate(RHOS):
                for c in range(2):
                    out.append(dict(id=f"M_D{D}_r{k:02d}_{c}", set="M", D=D, rho=rho, k=k, reps=1000,
                                    key=[30, j, 1, D, c]))
                    out.append(dict(id=f"E_D{D}_r{k:02d}_{c}", set="E", D=D, rho=rho, k=k, reps=1000,
                                    key=[30, j, 3, D, k, c]))
                for c in range(5):
                    out.append(dict(id=f"C_D{D}_r{k:02d}_{c}", set="C", D=D, rho=rho, k=k, reps=1000,
                                    key=[30, j, 2, D, c]))
            for c in range(2):
                out.append(dict(id=f"X_D{D}_{c}", set="X", D=D, rho=0.9, k=-1, reps=1000, key=[30, j, 4, D, c]))
    elif family == "pot":
        for T in T_POT:
            for D in (1, 2):
                for k, rho in enumerate(RHO_POT):
                    for c in range(2):
                        out.append(dict(id=f"P_T{T}_D{D}_r{k}_{c}", set="P", D=D, rho=rho, k=k, reps=1000,
                                        key=[40, T, D, k, c], T=T))
    else:
        raise SystemExit("family: alc, u<j> or pot")
    return out


def run_chunk(ch, cal):
    t0 = time.time()
    T = int(ch.get("T", cal["T"]))
    rng = np.random.default_rng(np.random.SeedSequence(C.SEED, spawn_key=tuple(ch["key"])))
    G = make_dgp(cal, ch["D"], ch["rho"], T, unit_root=(ch["set"] == "X"))
    N, R = G.N, ch["reps"]
    zfm = cal.get("z_fm", [True] * N)
    nan = np.full
    res = dict(b=nan((R, N, 2), np.nan), v=nan((R, N, 3), np.nan), xr=nan((R, N, 2), np.nan),
               xq=nan((R, N, 2), np.nan), rh=nan((R, N), np.nan), ct=nan((R, N), np.nan),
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
                res["xq"][rep, i] = np.quantile(r["x"], [0.05, 0.95])
                res["rh"][rep, i] = C.rho_hat(r["up"])
                res["ct"][rep, i] = g.ct_stat(r)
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
    np.savez_compressed(fn + ".tmp.npz", **res)
    os.replace(fn + ".tmp.npz", fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        json.dump(build_grid(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else None),
                  open(sys.argv[3], "w"), indent=0)
    elif cmd == "run":
        grid = json.load(open(sys.argv[2]))
        cal_path, out_dir = sys.argv[3], sys.argv[4]
        n = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        os.makedirs(out_dir, exist_ok=True)
        todo = [(c, cal_path, out_dir) for c in grid]
        from multiprocessing import Pool
        with Pool(n) as p:
            for cid, s in p.imap_unordered(worker, todo):
                print(cid, round(s, 1), flush=True)
