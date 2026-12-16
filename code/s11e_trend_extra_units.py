"""Curve with deterministic terms (1, t, t^2) and re-simulated critical values for the units outside
the balanced panel (Table 2, column with t^2).

Usage: python s11e_trend_extra_units.py run <unit> <j> <calibration.json> <chunk_dir> [n_processes]
       python s11e_trend_extra_units.py agrega <package_root> <unit> <chunk_dir> <out_dir>
"""
import json, math, os, sys, time, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
warnings.filterwarnings("ignore")
import s11b_sim_audit as S
RHOS = S.RHOS


def grid(j):
    out = []
    for D in (1, 2):
        for k, rho in enumerate(RHOS):
            for c in range(2):
                out.append(dict(id=f"M_D{D}_r{k:02d}_{c}", set="M", D=D, rho=rho, k=k, reps=1000, key=[32, j, 1, D, c]))
                out.append(dict(id=f"E_D{D}_r{k:02d}_{c}", set="E", D=D, rho=rho, k=k, reps=1000, key=[32, j, 3, D, k, c]))
            for c in range(5):
                out.append(dict(id=f"C_D{D}_r{k:02d}_{c}", set="C", D=D, rho=rho, k=k, reps=1000, key=[32, j, 2, D, c]))
    return out


def run_chunk(ch, cal):
    import s10g_sim_alt_estimators as A
    t0 = time.time()
    rng = np.random.default_rng(np.random.SeedSequence(S.C.SEED, spawn_key=tuple(ch["key"])))
    G = S.make_dgp(cal, ch["D"], ch["rho"], int(cal["T"]))
    R = ch["reps"]
    res = dict(b=np.full((R, 1, 2), np.nan), v=np.full((R, 1, 3), np.nan), xr=np.full((R, 1, 2), np.nan),
               rh=np.full((R, 1), np.nan), fail=np.zeros(R, bool))
    zfm = bool(cal["z_fm"][0])
    for rep in range(R):
        x, z, u = G.draw(rng)
        try:
            b, V, xs, e = A.fm_t2(u[:, 0], x[:, 0], z[:, 0], zfm)
            res["b"][rep, 0] = b
            res["v"][rep, 0] = (V[0, 0], V[0, 1], V[1, 1])
            res["xr"][rep, 0] = (xs.min(), xs.max())
            res["rh"][rep, 0] = S.C.rho_hat(e)
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
            res["fail"][rep] = True
    res["seconds"] = np.array(time.time() - t0)
    return res


def worker(a):
    ch, cal_path, out = a
    fn = os.path.join(out, ch["id"] + ".npz")
    if os.path.exists(fn):
        return ch["id"], 0.0
    r = run_chunk(ch, json.load(open(cal_path)))
    np.savez_compressed(fn + ".tmp.npz", **r)
    os.replace(fn + ".tmp.npz", fn)
    return ch["id"], float(r["seconds"])


def agrega(root, unit, cdir, out):
    import csv
    sys.argv = [sys.argv[0], root]
    import s05b_aggregate_country_cv as AL
    import s10g_sim_alt_estimators as A
    cal = json.load(open(os.path.join(root, "results/audit", f"cal_{unit}.json")))
    grid = json.load(open(os.path.join(cdir, "grid.json")))
    cells = {}
    for ch in grid:
        d = dict(np.load(os.path.join(cdir, ch["id"] + ".npz")))
        key = (ch["set"], ch["D"], ch["k"])
        if key in cells:
            for k in d:
                cells[key][k] = cells[key][k] + d[k] if k == "seconds" else np.concatenate([cells[key][k], d[k]])
        else:
            cells[key] = d
    nfail = 0
    for d in cells.values():
        ok = ~d["fail"]
        nfail += int((~ok).sum())
        for k in ("b", "v", "xr", "rh"):
            d[k] = d[k][ok]
    med = {D: np.array([np.median(cells[("M", D, k)]["rh"], axis=0) for k in range(19)]) for D in (1, 2)}
    kmax = {}
    for D in (1, 2):
        nz = np.nonzero(np.diff(med[D], axis=0)[:, 0] <= 0)[0]
        kmax[D] = [int(nz[0]) if len(nz) else 18]
    mapa = dict(rho=RHOS, panel=[unit], mediana_D1=med[1].T.tolist(), mediana_D2=med[2].T.tolist(),
                kmax_D1=kmax[1], kmax_D2=kmax[2])
    json.dump(mapa, open(os.path.join(out, f"mapa_t2_{unit}.json"), "w"))
    zoner = AL.Zoner(mapa)
    pre = {}
    for D in (1, 2):
        for k in range(19):
            d = cells[("C", D, k)]
            tlo, thi, _, _ = AL.extremes(d)
            pre[(D, k)] = (zoner.zones(d["rh"]), tlo, thi)
    cv = {}
    for z in (1, 2, 3):
        best = -np.inf
        for (zc, tlo, thi) in pre.values():
            m = zc[:, 0] == z
            if m.sum() < AL.NMIN:
                continue
            best = max(best, -np.nanquantile(tlo[m, 0], 0.05), np.nanquantile(thi[m, 0], 0.95))
        cv[z] = best if np.isfinite(best) else np.nan
    w1 = {z: 0.0 for z in (1, 2, 3)}
    p3 = {z: np.nan for z in (1, 2, 3)}
    s1645 = 0.0
    for D in (1, 2):
        for k in range(19):
            d = cells[("E", D, k)]
            zc = zoner.zones(d["rh"])
            tlo, thi, plo, phi_ = AL.extremes(d)
            s1645 = max(s1645, float(max((tlo[:, 0] < -AL.Z).mean(), (thi[:, 0] > AL.Z).mean())))
            for z in (1, 2, 3):
                m = zc[:, 0] == z
                if m.sum() < AL.NMIN or not np.isfinite(cv[z]):
                    continue
                cc = cv[z]
                w1[z] = max(w1[z], float(max((tlo[m, 0] < -cc).mean(), (thi[m, 0] > cc).mean())))
                if abs(RHOS[k] - AL.RHO_BAR[z]) < 1e-9:
                    pw = float(((plo[m, 0] < -cc) & (phi_[m, 0] > cc)).mean())
                    p3[z] = pw if np.isnan(p3[z]) else min(p3[z], pw)
    rows = {r["iso3"] + r["anio"]: r for r in csv.DictReader(open(os.path.join(root, "data/derived/sensitivity_extract_1.csv"), encoding="utf-8"))}
    y0 = int(cal["anio_inicial"]); yrs = range(y0, y0 + int(cal["T"]) + 1); iso = cal["iso3"]
    f = lambda v: float(v) if v != "" else np.nan
    y = np.array([f(rows[f"{iso}{t}"]["ln_lcf_p"]) for t in yrs])
    x = np.array([f(rows[f"{iso}{t}"][cal["ingreso"]]) for t in yrs])
    if cal["transformacion"] == "log":
        x = np.log(x)
    z_ = np.array([f(rows[f"{iso}{t}"]["v2x_pubcorr"]) for t in yrs])
    b, V, xs, e = A.fm_t2(y, x, z_, bool(cal["z_fm"][0]))
    rh = float(S.C.rho_hat(e))
    zone = int(zoner.zones(np.array([[rh]]))[0, 0])
    lo, hi = float(xs.min()), float(xs.max())
    tl = (b[0] + 2 * b[1] * lo) / math.sqrt(V[0, 0] + 4 * lo * V[0, 1] + 4 * lo ** 2 * V[1, 1])
    th = (b[0] + 2 * b[1] * hi) / math.sqrt(V[0, 0] + 4 * hi * V[0, 1] + 4 * hi ** 2 * V[1, 1])
    cc = cv[zone]
    tp = -b[0] / (2 * b[1])
    res = dict(unidad=unit, iso3=iso, ventana=cal["window"], estimador="t2", b1=b[0], b2=b[1], se_b2=math.sqrt(V[1, 1]),
               giro_ln=tp, giro_usd=math.exp(tp) if abs(tp) < 50 else np.inf, giro_dentro=bool(lo <= tp <= hi and b[1] > 0),
               t_xmin=tl, t_xmax=th, rho_hat=rh, zona=zone, c=cc, c_Z1=cv[1], c_Z2=cv[2], c_Z3=cv[3],
               tamano_max_E=w1[zone], viable_V1=bool(np.isfinite(cc) and w1[zone] <= AL.V1_SIZE),
               potencia_d2_rho_bar=p3[zone], tamano_max_1645=s1645,
               rechaza_c=bool(tl < -cc and th > cc) if np.isfinite(cc) else "", rechaza_1645=bool(tl < -AL.Z and th > AL.Z),
               fallos_sim=nfail)
    with open(os.path.join(out, f"t2_unit_{unit}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res.keys()), lineterminator="\n"); w.writeheader(); w.writerow(res)
    cpu = sum(float(d["seconds"]) for d in cells.values())
    print(f"{unit}: b2 {b[1]:.4f} (se {math.sqrt(V[1, 1]):.4f}), giro dentro {res['giro_dentro']}, t {tl:.2f}/{th:.2f}, "
          f"zona {zone}, c {cc:.2f}, tamano E {w1[zone]:.3f}, rechaza c {res['rechaza_c']}, 1,645 {res['rechaza_1645']}, "
          f"fallos {nfail}, CPU {cpu / 60:.1f} min")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        unit, j, cal, out = sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
        n = int(sys.argv[6]) if len(sys.argv) > 6 else 2
        os.makedirs(out, exist_ok=True)
        g = grid(j)
        json.dump(g, open(os.path.join(out, "grid.json"), "w"))
        from multiprocessing import Pool
        with Pool(n) as p:
            for cid, s in p.imap_unordered(worker, [(c, cal, out) for c in g]):
                pass
        print("hecho", unit)
    elif sys.argv[1] == "agrega":
        agrega(*sys.argv[2:6])
