"""Size of the confirmatory critical values c_iZ under error dynamics not used to compute them
(Table A9): AR(2), ARMA(1,1), level and slope breaks, bootstrap draws of rho and rho = 0.95, 0.975
(with a U(-0.02, 0.02) perturbation).

Usage: python s10d_size_robustness.py <package_root> <country_cv_chunks> <out_dir> [n_processes]
"""
import csv, json, math, os, sys, time
import numpy as np

ROOT = sys.argv[1]
import fmols as g
import simcore_zones as C
from dgp_control_resampled import DGPControlResampled
from scipy.special import ndtr

CELLS = ["R-AR2a", "R-AR2b", "R-ARMAa", "R-ARMAb", "R-r95", "R-r975", "R-B1", "R-B2", "R-boot"]
REPS, CHUNK = 2000, 500
GRID_BOOT = [round(0.05 * k, 2) for k in range(20)]


class DGPM4(DGPControlResampled):
    def __init__(self, *a, cell="R-AR2a", rho_boot=None, **kw):
        super().__init__(*a, **kw)
        self.cell, self.rho_boot = cell, rho_boot

    def draw(self, rng):
        T, N, B = self.T, self.N, self.burn
        n = T + 1 + B + 1
        e = rng.standard_normal((n, N)) @ self.L.T
        eta = rng.standard_normal((n, N)) @ self.L.T
        xi = rng.standard_normal((n, N)) @ self.L.T
        if self.xi_emp is not None:
            U = ndtr(xi)
            for i, v in enumerate(self.xi_emp):
                xi[:, i] = v[np.minimum((U[:, i] * len(v)).astype(int), len(v) - 1)]
        cell = self.cell
        if cell in ("R-r95", "R-r975"):
            r1 = (0.95 if cell == "R-r95" else 0.975) + rng.uniform(-0.02, 0.02, N)
        elif cell in ("R-B1", "R-B2"):
            r1 = 0.6 + rng.uniform(-0.05, 0.05, N)
        elif cell == "R-boot":
            r1 = np.array([rng.choice(GRID_BOOT, p=w) for w in self.rho_boot])
        else:
            r1 = None
        r2 = 0.6 + rng.uniform(-0.05, 0.05, N)
        zeta = self.r * eta + np.sqrt(1 - self.r ** 2) * xi
        shock = e + r2 * (eta + zeta)
        u = np.zeros((n, N))
        zz = np.zeros((n, N))
        dz = self.sigma * (zeta + self.ma * np.vstack([np.zeros((1, N)), zeta[:-1]]))
        for t in range(1, n):
            if cell == "R-AR2a":
                u[t] = 1.2 * u[t - 1] - 0.3 * (u[t - 2] if t > 1 else 0) + shock[t]
            elif cell == "R-AR2b":
                u[t] = 0.5 * u[t - 1] + 0.3 * (u[t - 2] if t > 1 else 0) + shock[t]
            elif cell == "R-ARMAa":
                u[t] = 0.7 * u[t - 1] + shock[t] + 0.3 * shock[t - 1]
            elif cell == "R-ARMAb":
                u[t] = 0.9 * u[t - 1] + shock[t] - 0.3 * shock[t - 1]
            else:
                u[t] = r1 * u[t - 1] + shock[t]
            zz[t] = self.phi * zz[t - 1] + dz[t]
        u = self.s_u * u[B + 1:]
        if cell in ("R-B1", "R-B2"):
            sd = u.std(axis=0)
            tt = np.arange(T + 1)
            if cell == "R-B1":
                u = u + (tt >= 40)[:, None] * sd[None, :]
            else:
                u = u + (np.maximum(tt - 40, 0) / (T - 40))[:, None] * sd[None, :]
        z = zz[B + 1:]
        z = np.where(self.phi >= 1, z - z[0], z)
        c = self.sd / math.sqrt(1.25)
        v = c * (eta[1:] + 0.5 * eta[:-1])[B:]
        x = self.x0 + np.cumsum(self.mu + v, axis=0)
        x = x - x[0] + self.x0
        return x, z, u


def boot_weights(chunks):
    import s05b_aggregate_country_cv as A
    grid = json.load(open(os.path.join(ROOT, "code/grid_country_cv.json")))
    Cc = A.load(grid, chunks, "C")
    gx_path = os.path.join(os.path.dirname(chunks), "high_persistence", "grid_high_persistence.json")
    if os.path.exists(gx_path):
        Cc.update(A.load(json.load(open(gx_path)), os.path.dirname(gx_path), "C"))
    obs = {r["iso3"]: float(r["rho_hat"]) for r in csv.DictReader(open(os.path.join(ROOT, "results/estimation/A_pais.csv"))) if r["espec"] == "A"}
    cal = json.load(open(os.path.join(ROOT, "results/calibration/calibration.json")))
    W = []
    for i, c in enumerate(cal["panel"]):
        dens = []
        for k in range(len(GRID_BOOT)):
            rh = Cc[("", 1, k)]["rh"][:, i]
            h = 1.06 * rh.std() * len(rh) ** (-0.2)
            dens.append(float(np.mean(np.exp(-0.5 * ((obs[c] - rh) / h) ** 2)) / h))
        w = np.array(dens); w = w / w.sum()
        W.append(w)
    return W


def run_chunk(args):
    cell, D, k, cal, Wb = args
    p = C.DYN[D]
    G = DGPM4(C.T, cal["mu"], cal["sd"], cal["x0"], cal["phi_mu"], np.array(cal["sigma"]) * p["scale"],
              cal["r"], 0.6, 0.6, C.RHO3, 1.0, p["ma"], xi_emp=cal.get("xi_emp"), cell=cell, rho_boot=Wb)
    rng = np.random.default_rng(np.random.SeedSequence(C.SEED, spawn_key=(13, CELLS.index(cell), D, k)))
    N = G.N
    zfm = cal["z_fm"]
    out = dict(b=np.full((CHUNK, N, 2), np.nan), v=np.full((CHUNK, N, 3), np.nan), xr=np.full((CHUNK, N, 2), np.nan),
               rh=np.full((CHUNK, N), np.nan), fail=np.zeros(CHUNK, bool))
    for rep in range(CHUNK):
        x, z, u = G.draw(rng)
        try:
            for i in range(N):
                r = g.fm_unit(u[:, i], x[:, i], z[:, i][:, None], None, 2, "ct", z_fm=bool(zfm[i]))
                V = r["V"]
                out["b"][rep, i] = r["theta"][:2]
                out["v"][rep, i] = (V[0, 0], V[0, 1], V[1, 1])
                out["xr"][rep, i] = (r["x"].min(), r["x"].max())
                out["rh"][rep, i] = C.rho_hat(r["up"])
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
            out["fail"][rep] = True
    return cell, D, k, out


def main():
    chunks, outdir = sys.argv[2], sys.argv[3]
    nproc = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    cal = json.load(open(os.path.join(ROOT, "results/calibration/calibration.json")))
    Wb = boot_weights(chunks)
    jobs = [(cell, D, k, cal, Wb) for cell in CELLS for D in (1, 2) for k in range(REPS // CHUNK)]
    from multiprocessing import Pool
    res = {}
    t0 = time.time()
    with Pool(nproc) as p:
        for cell, D, k, o in p.imap_unordered(run_chunk, jobs):
            key = (cell, D)
            if key in res:
                for a in o:
                    res[key][a] = np.concatenate([res[key][a], o[a]])
            else:
                res[key] = o
    import s05b_aggregate_country_cv as A
    mapa = json.load(open(os.path.join(ROOT, "results/zones/zone_map.json")))
    zoner = A.Zoner(mapa)
    cv = {(r["iso3"], int(r["zona"])): float(r["c_iz"]) for r in csv.DictReader(open(os.path.join(ROOT, "results/country_cv/country_cv_readings.csv")))}
    rows = []
    for (cell, D), d in sorted(res.items()):
        ok = ~d["fail"]
        dd = {a: d[a][ok] for a in ("b", "v", "xr", "rh")}
        zc = zoner.zones(dd["rh"])
        tlo, thi, _, _ = A.extremes(dd)
        n = len(dd["rh"])
        for i, c in enumerate(cal["panel"]):
            for z in (1, 2, 3):
                cc = cv[(c, z)]
                m = zc[:, i] == z
                nz = int(m.sum())
                if np.isnan(cc) or nz == 0:
                    continue
                rlo, rhi = tlo[m, i] < -cc, thi[m, i] > cc
                cond = float(max(rlo.mean(), rhi.mean()))
                joint = float(max(rlo.sum(), rhi.sum()) / n)
                rows.append(dict(celda=cell, D=D, iso3=c, zona=z, n_zona=nz, n=n, c_iZ=cc, tamano_cond=cond,
                                 tamano_conj=joint, criterio="cond" if nz >= 200 else "conj",
                                 supera_7_5=(cond > 0.075) if nz >= 200 else (joint > 0.005)))
    with open(os.path.join(outdir, "size_robustness.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"M4 terminado en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
