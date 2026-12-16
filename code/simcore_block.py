"""Core routines of the block-level Monte Carlo: grid, replications and statistics per replication
(country t of the control coefficient, its standard error and rho_hat; coefficients and robust
covariance of the six blocks; income extremes of each block).  Used by s04a_sim_block_cv.py.

Usage:  python simcore_block.py grid <grid.json>
        python simcore_block.py sbar <sbar.json>
        python simcore_block.py run <grid.json> <out_dir> [n_processes]
"""
import csv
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
TAB = os.path.join(HERE, "..", "results")
CAL = os.path.join(TAB, "calibration", "calibration_control.json")
RHO_HAT = os.path.join(TAB, "sim_base", "rho_hat.csv")
SEED = 20261114
T = 63
REPS = 2000
RHO_EVAL = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
RHO_UP = [0.15, 0.45, 0.9]
RHO3 = [0.0, 0.3, 0.6]
ROBUST = ["phi_lo", "phi_hi", "rho2_0", "su_005"]
BLOCKS = ["CAN", "CAN6", "resto", "ALL21", "CAN-CHL", "CAN-MEX"]


def load_cal():
    c = json.load(open(CAL))
    lab = np.array(["CAN" if b == "CAN" else b for b in c["bloque"]])
    c["labels"] = lab
    return c


def zone_thresholds():
    q = {float(r["rho"]): float(r["q0.5"]) for r in csv.DictReader(open(RHO_HAT)) if r["T"] == "63"}
    return q[0.15], q[0.45]


def block_weight_matrix(lab):
    N = len(lab)
    W = np.zeros((len(BLOCKS), N))
    W[0] = g.block_weights(lab, "CAN")
    W[1] = np.where(np.isin(lab, ["CAN", "CHL", "MEX"]), 1 / 6, 0.0)
    W[2] = g.block_weights(lab, "resto")
    W[3] = np.full(N, 1 / N)
    W[4] = g.block_weights(lab, "CAN", "CHL")
    W[5] = g.block_weights(lab, "CAN", "MEX")
    return W


def build_grid():
    chunks = []
    for k, (rho, r3) in enumerate([(a, b) for a in RHO_UP for b in RHO3]):
        for c in range(5):
            chunks.append(dict(id=f"cal_{k:02d}_{c}", kind="cal", rho=rho, rho3=r3, variant="central",
                               me=False, reps=REPS, key=[2, k, c]))
    for k, (rho, r3) in enumerate([(a, b) for a in RHO_EVAL for b in RHO3]):
        chunks.append(dict(id=f"eval_{k:02d}", kind="eval", rho=rho, rho3=r3, variant="central",
                           me=rho in RHO_UP, reps=REPS, key=[3, k]))
    for k, (var, rho) in enumerate([(v, a) for v in ROBUST for a in RHO_UP]):
        chunks.append(dict(id=f"rob_{k:02d}", kind="rob", rho=rho, rho3=0.3, variant=var,
                           me=False, reps=REPS, key=[4, k]))
    return chunks


def sbar(cal, reps=10000):
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(5,)))
    phi, sig = np.array(cal["phi_mu"]), np.array(cal["sigma"])
    N, B = len(phi), 100
    D = np.column_stack([np.ones(T), np.arange(1, T + 1)])
    P = np.eye(T) - D @ np.linalg.pinv(D)
    z = np.zeros((reps, N))
    out = np.zeros((reps, N))
    zs = np.zeros((reps, T, N))
    for t in range(1, T + 1 + B):
        z = phi * z + sig * rng.standard_normal((reps, N))
        if t >= B + 1:
            zs[:, t - B - 1] = z
    for i in range(N):
        out[:, i] = np.std(zs[:, :, i] @ P.T, axis=1, ddof=1)
    return np.median(out, axis=0)


def robust_block_cov(units, W, kernel="bartlett", rule="andrews"):
    N = len(units)
    p = units[0]["q"] + units[0]["kz"]
    U = np.column_stack([r["u"] for r in units])
    Vv = np.column_stack([r["v"] for r in units])
    M = g.bandwidth(np.column_stack([U, Vv]), kernel, rule)
    E = np.empty((N, units[0]["T"]))
    for i, r in enumerate(units):
        Om = g.lrv(np.column_stack([r["u"], r["v"]]), kernel, rule, M)[0]
        E[i] = r["u"] - r["v"] @ np.linalg.solve(Om[1:, 1:], Om[1:, 0])
    Tn = E.shape[1]
    k = g.kernel_weights(Tn, M, kernel)
    O = E @ E.T / Tn
    for j in np.nonzero(k)[0] + 1:
        G = E[:, :-j] @ E[:, j:].T / Tn
        O += k[j - 1] * (G + G.T)
    Bm = np.array([r["A"][:p, :] @ r["Zt"].T for r in units])
    TH = np.array([r["theta"][:p] for r in units])
    out = []
    for w in W:
        Wij = np.outer(w, w) * O
        C = np.einsum("ij,jbt->ibt", Wij, Bm)
        V = np.einsum("iat,ibt->ab", Bm, C)
        out.append((w @ TH, V))
    return out


def rho_hat(u):
    return float(u[1:] @ u[:-1] / (u[:-1] @ u[:-1]))


def make_dgp(cal, ch):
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
    return F.DGPControl(T, cal["mu"], cal["sd"], cal["x0"], phi, cal["sigma"], cal["r"],
                    ch["rho"], rho2, ch["rho3"], s_u)


def run_chunk(ch, cal, sb):
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=tuple(ch["key"])))
    rng_me = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=tuple([6] + ch["key"])))
    G = make_dgp(cal, ch)
    N, R = G.N, ch["reps"]
    W = block_weight_matrix(cal["labels"])
    lab = cal["labels"]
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
                r = g.fm_unit(u[:, i], x[:, i], z[:, i][:, None], None, 2, "ct")
                units.append(r)
                se = math.sqrt(r["V"][2, 2])
                res["tg"][rep, i] = r["theta"][2] / se
                res["se"][rep, i] = se
                res["rh"][rep, i] = rho_hat(r["up"])
            for b, (bb, VV) in enumerate(robust_block_cov(units, W)):
                res["bb"][rep, b] = bb[:2]
                res["vv"][rep, b] = (VV[0, 0], VV[0, 1], VV[1, 1])
            for b in range(4):
                xs = np.concatenate([units[i]["x"] for i in members[b]])
                res["xr"][rep, b] = (xs.min(), xs.max())
            if ch["me"]:
                for i in me_set:
                    zs = z[:, i] * ratio[i]
                    ya = u[:, i] + gam_me[i] * zs
                    ra = g.fm_unit(ya, x[:, i], (zs + m[:, i])[:, None], None, 2, "ct")
                    res["tme"][rep, i] = ra["theta"][2] / math.sqrt(ra["V"][2, 2])
                    res["rhme"][rep, i] = rho_hat(ra["up"])
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
            res["fail"][rep] = True
    res["seconds"] = np.array(time.time() - t0)
    return res


def worker(args):
    ch, out_dir = args
    fn = os.path.join(out_dir, ch["id"] + ".npz")
    if os.path.exists(fn):
        return ch["id"], 0.0
    cal = load_cal()
    sb = np.array(json.load(open(os.path.join(TAB, "calibration", "sbar_control.json")))["sbar"])
    res = run_chunk(ch, cal, sb)
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, **res)
    os.replace(tmp, fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "grid":
        json.dump(build_grid(), open(sys.argv[2], "w"), indent=0)
    elif cmd == "sbar":
        cal = load_cal()
        s = sbar(cal)
        json.dump(dict(panel=cal["panel"], sbar=[float(v) for v in s], reps=10000,
                       seed=[SEED, 5], note="median over replications of sd(P z_i), t = 1..T"),
                  open(sys.argv[2], "w"), indent=1)
    elif cmd == "run":
        grid = json.load(open(sys.argv[2]))
        out_dir = sys.argv[3]
        nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 2
        os.makedirs(out_dir, exist_ok=True)
        todo = [(c, out_dir) for c in grid]
        if nproc == 1:
            for a in todo:
                print(*worker(a), flush=True)
        else:
            from multiprocessing import Pool
            with Pool(nproc) as p:
                for cid, sec in p.imap_unordered(worker, todo):
                    print(cid, round(sec, 1), flush=True)
