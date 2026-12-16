"""Monte Carlo of the block-level critical values (group-mean FM-OLS with robust covariance) under
the resampled control process, dynamics D1 and D2.  Seeds: SeedSequence(20261115, spawn_key=(4, D)
+ chunk key).

Usage:  python s04a_sim_block_cv.py run <D> <calibration.json> <out_dir> [n_processes]
Outputs: <out_dir>/*.npz, sbar_D<D>.json, grid_block_D<D>.json
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__))
import fmols as g
import simcore_block as S
from dgp_control_resampled import DGPControlResampled

S.SEED = 20261115
DYN = {1: dict(ma=0.0, scale=1.0), 2: dict(ma=0.5, scale=1 / math.sqrt(1.25))}


def load_cal(path):
    S.CAL = os.path.abspath(path)
    return S.load_cal()


def make_dgp(cal, ch, D):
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
    return DGPControlResampled(S.T, cal["mu"], cal["sd"], cal["x0"], phi, np.array(cal["sigma"]) * DYN[D]["scale"],
                   cal["r"], ch["rho"], rho2, ch["rho3"], s_u, DYN[D]["ma"], xi_emp=cal.get("xi_emp"))


def run_chunk(ch, cal, sb, D):
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence(S.SEED, spawn_key=tuple(ch["key"])))
    rng_me = np.random.default_rng(np.random.SeedSequence(S.SEED, spawn_key=tuple([6] + ch["key"])))
    G = make_dgp(cal, ch, D)
    N, R, T = G.N, ch["reps"], S.T
    zfm = [bool(v) for v in cal.get("z_fm", [True] * N)]
    W = S.block_weight_matrix(cal["labels"])
    members = [np.nonzero(W[b] != 0)[0] for b in range(4)]
    snr = np.array(cal["snr"])
    me_set = np.nonzero(snr >= 1)[0]
    ratio = np.array(cal["sigma_star"]) / np.array(cal["sigma"])
    gam_me = 0.5 / (sb * ratio)
    s_hpd = np.array(cal["s_hpd"])
    nan = np.full
    res = dict(tg=nan((R, N), np.nan), se=nan((R, N), np.nan), rh=nan((R, N), np.nan),
               tme=nan((R, N), np.nan), rhme=nan((R, N), np.nan),
               bb=nan((R, 6, 2), np.nan), vv=nan((R, 6, 3), np.nan), xr=nan((R, 4, 2), np.nan),
               fail=np.zeros(R, bool))
    for rep in range(R):
        x, z, u = G.draw(rng)
        m = rng_me.standard_normal((T + 1, N)) * s_hpd if ch["me"] else None
        try:
            units = []
            for i in range(N):
                r = g.fm_unit(u[:, i], x[:, i], z[:, i][:, None], None, 2, "ct", z_fm=zfm[i])
                units.append(r)
                se = math.sqrt(r["V"][2, 2])
                res["tg"][rep, i] = r["theta"][2] / se
                res["se"][rep, i] = se
                res["rh"][rep, i] = S.rho_hat(r["up"])
            for b, (bb, VV) in enumerate(S.robust_block_cov(units, W)):
                res["bb"][rep, b] = bb[:2]
                res["vv"][rep, b] = (VV[0, 0], VV[0, 1], VV[1, 1])
            for b in range(4):
                xs = np.concatenate([units[i]["x"] for i in members[b]])
                res["xr"][rep, b] = (xs.min(), xs.max())
            if ch["me"]:
                for i in me_set:
                    zs = z[:, i] * ratio[i]
                    ya = u[:, i] + gam_me[i] * zs
                    ra = g.fm_unit(ya, x[:, i], (zs + m[:, i])[:, None], None, 2, "ct", z_fm=zfm[i])
                    res["tme"][rep, i] = ra["theta"][2] / math.sqrt(ra["V"][2, 2])
                    res["rhme"][rep, i] = S.rho_hat(ra["up"])
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
            res["fail"][rep] = True
    res["seconds"] = np.array(time.time() - t0)
    return res


def sbar_resampled(cal, D, reps=10000):
    rng = np.random.default_rng(np.random.SeedSequence(20261115, spawn_key=(5, 10 + D)))
    phi = np.array(cal["phi_mu"])
    sig = np.array(cal["sigma"]) * DYN[D]["scale"]
    r = np.array(cal["r"])
    ma, T, N, B = DYN[D]["ma"], S.T, len(phi), 100
    xe = [np.asarray(v) for v in cal["xi_emp"]]
    Dm = np.column_stack([np.ones(T), np.arange(1, T + 1)])
    P = np.eye(T) - Dm @ np.linalg.pinv(Dm)
    z = np.zeros((reps, N))
    zprev = np.zeros((reps, N))
    zs = np.zeros((reps, T, N))
    for t in range(1, T + 1 + B):
        U = ndtr(rng.standard_normal((reps, N)))
        xi = np.column_stack([xe[i][np.minimum((U[:, i] * len(xe[i])).astype(int), len(xe[i]) - 1)] for i in range(N)])
        zeta = r * rng.standard_normal((reps, N)) + np.sqrt(1 - r ** 2) * xi
        z = phi * z + sig * (zeta + ma * zprev)
        zprev = zeta
        if t >= B + 1:
            zs[:, t - B - 1] = z
    return np.median(np.stack([np.std(zs[:, :, i] @ P.T, axis=1, ddof=1) for i in range(N)], axis=1), axis=0)


def grid(D, prefix=4):
    gr = S.build_grid()
    for ch in gr:
        ch["key"] = [prefix, D] + ch["key"]
    return gr


def worker(args):
    ch, out_dir, cal_path, sb_path, D = args
    fn = os.path.join(out_dir, ch["id"] + ".npz")
    if os.path.exists(fn):
        return ch["id"], 0.0
    res = run_chunk(ch, load_cal(cal_path), np.array(json.load(open(sb_path))["sbar"]), D)
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        D, cal_path, out_dir = int(sys.argv[2]), sys.argv[3], sys.argv[4]
        nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        os.makedirs(out_dir, exist_ok=True)
        cal = load_cal(cal_path)
        sb = [float(v) for v in sbar_resampled(cal, D)]
        sb_path = os.path.join(out_dir, f"sbar_D{D}.json")
        json.dump(dict(panel=cal["panel"], sbar=sb, seed=[20261115, 5, 10 + D], reps=10000,
                       note="median of sd(P z_i) with the control process of DGPControlResampled, dynamic D"),
                  open(sb_path, "w"), indent=1)
        g_ = grid(D)
        json.dump(g_, open(os.path.join(out_dir, f"grid_block_D{D}.json"), "w"), indent=0)
        from multiprocessing import Pool
        with Pool(nproc) as p:
            for cid, sec in p.imap_unordered(worker, [(c, out_dir, cal_path, sb_path, D) for c in g_]):
                print(cid, round(sec, 1), flush=True)
