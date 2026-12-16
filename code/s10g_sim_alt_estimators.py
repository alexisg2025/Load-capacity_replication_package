"""Monte Carlo of the alternative procedures (Table A10): est = t2, FM-OLS with deterministic terms
(1, t, t^2); est = im, integrated modified OLS (Vogelsang and Wagner, 2014) with the long-run
variance from the OLS residuals of the levels equation (Bartlett kernel, Andrews bandwidth).
Sets M, C, E and R as in the country-level design.

Usage: python s10g_sim_alt_estimators.py <est> <calibration.json> <chunk_dir> <set: M|C|E|R> [n_processes]
"""
import json, math, os, sys, time, warnings
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore")
import fmols as g
import simcore_zones as C
import s03a_sim_zones as E1
import s05a_sim_country_cv as L

_K = None


def fm_t2(y, x, z, zfm):
    global _K
    if _K is None:
        sys.argv = [sys.argv[0], os.path.join(HERE, "..")]
        import components_core as K
        _K = K
    r = _K.fm_c9(y, x, z[:, None], [zfm], _K.det_t2(len(y) - 1), "ct2")
    return r["theta"][:2], r["V"][:2, :2], r["x"], r["up"]


def im_unit(y, x, z, zfm):
    T = len(y) - 1
    xs, ys, zs = x[1:], y[1:], z[1:]
    t = np.arange(1, T + 1, dtype=float)
    D = np.column_stack([np.ones(T), t])
    X = np.column_stack([xs, xs ** 2, zs])
    S = np.column_stack([np.cumsum(D, 0), np.cumsum(X, 0), xs, zs])
    Sy = np.cumsum(ys)
    SS = S.T @ S
    Si = np.linalg.inv(SS)
    th = Si @ (S.T @ Sy)
    W = np.column_stack([D, X])
    u = ys - W @ np.linalg.lstsq(W, ys, rcond=None)[0]
    dv = [np.diff(x)[:, None]] + ([np.diff(z)[:, None]] if zfm else [])
    v = np.column_stack(dv)
    v = v - v.mean(0)
    Om, _, _ = g.lrv(np.column_stack([u, v]), "bartlett", "andrews")
    w = Om[0, 0] - Om[0, 1:] @ np.linalg.solve(Om[1:, 1:], Om[1:, 0])
    SSc = np.cumsum(S, 0)
    Cm = SSc[-1][None, :] - np.vstack([np.zeros((1, S.shape[1])), SSc[:-1]])
    V = w * Si @ (Cm.T @ Cm) @ Si
    return th[2:4], V[2:4, 2:4], xs, u


EST = {"t2": fm_t2, "im": im_unit}


def grid(est):
    k0 = 12 if est == "t2" else 16
    out = []
    for D in (1, 2):
        for k, rho in enumerate(C.RHOS):
            for c in range(2):
                out.append(dict(id=f"M_D{D}_r{k:02d}_{c}", set="M", D=D, rho=rho, k=k, reps=1000, key=[k0, 1, D, c]))
                out.append(dict(id=f"E_D{D}_r{k:02d}_{c}", set="E", D=D, rho=rho, k=k, reps=1000, key=[k0, 3, D, k, c]))
            for c in range(5):
                out.append(dict(id=f"C_D{D}_r{k:02d}_{c}", set="C", D=D, rho=rho, k=k, reps=1000, key=[k0, 2, D, c]))
    for r, var in enumerate(L.VARIANTS):
        for D in (1, 2):
            for rho in L.RHO_R:
                k = C.RHOS.index(rho)
                for c in range(2):
                    out.append(dict(id=f"R_{var}_D{D}_r{k:02d}_{c}", set="R", variant=var, D=D, rho=rho, k=k,
                                    reps=1000, key=[k0, 4, r, D, k, c]))
    return out


def run_chunk(ch, cal, est):
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence(C.SEED, spawn_key=tuple(ch["key"])))
    G = L.make_dgp_variant(cal, ch) if ch["set"] == "R" else E1.make_dgp(cal, ch["D"], ch["rho"])
    N, R = G.N, ch["reps"]
    zfm = cal["z_fm"]
    f = EST[est]
    res = dict(b=np.full((R, N, 2), np.nan), v=np.full((R, N, 3), np.nan), xr=np.full((R, N, 2), np.nan),
               rh=np.full((R, N), np.nan), fail=np.zeros(R, bool))
    for rep in range(R):
        x, z, u = G.draw(rng)
        try:
            for i in range(N):
                b, V, xs, e = f(u[:, i], x[:, i], z[:, i], bool(zfm[i]))
                res["b"][rep, i] = b
                res["v"][rep, i] = (V[0, 0], V[0, 1], V[1, 1])
                res["xr"][rep, i] = (xs.min(), xs.max())
                res["rh"][rep, i] = C.rho_hat(e)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
            res["fail"][rep] = True
    res["seconds"] = np.array(time.time() - t0)
    return res


def worker(a):
    ch, cal_path, out_dir, est = a
    fn = os.path.join(out_dir, ch["id"] + ".npz")
    if os.path.exists(fn):
        return ch["id"], 0.0
    res = run_chunk(ch, json.load(open(cal_path)), est)
    np.savez_compressed(fn + ".tmp.npz", **res)
    os.replace(fn + ".tmp.npz", fn)
    return ch["id"], float(res["seconds"])


if __name__ == "__main__":
    est, cal, out, which = sys.argv[1:5]
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    os.makedirs(out, exist_ok=True)
    gr = grid(est)
    json.dump(gr, open(os.path.join(out, f"grid_{est}.json"), "w"), indent=0)
    from multiprocessing import Pool
    with Pool(n) as p:
        for cid, s in p.imap_unordered(worker, [(c, cal, out, est) for c in gr if c["set"] == which]):
            print(cid, round(s, 1), flush=True)
