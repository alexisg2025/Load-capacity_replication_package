"""Aggregation of s10g_sim_alt_estimators.py: zone map, critical values c_iZ by economy and zone,
size, coverage and power, and application to the data (Table A10, Table 2 column with t^2).

Usage: python s10h_aggregate_alt_estimators.py <est> <package_root> <chunk_dir> <out_dir>
"""
import csv, json, math, os, sys
import numpy as np

est, ROOT, CD, OUT = sys.argv[1:5]
sys.argv = [sys.argv[0]]
import s05b_aggregate_country_cv as A
import s10g_sim_alt_estimators as S

cal = json.load(open(os.path.join(ROOT, "results/calibration/calibration.json")))
PANEL = cal["panel"]; N = len(PANEL)
RHOS = [round(0.05 * k, 2) for k in range(19)]
grid = json.load(open(os.path.join(CD, f"grid_{est}.json")))


def load(grid, cdir, which):
    cells = {}
    for ch in grid:
        if ch["set"] != which:
            continue
        d = dict(np.load(os.path.join(cdir, ch["id"] + ".npz")))
        key = (ch.get("variant", ""), ch["D"], ch["k"])
        if key in cells:
            for k in d:
                cells[key][k] = cells[key][k] + d[k] if k == "seconds" else np.concatenate([cells[key][k], d[k]])
        else:
            cells[key] = d
    for d in cells.values():
        ok = ~d["fail"]
        d["nfail"] = int((~ok).sum())
        for k in ("b", "v", "xr", "rh"):
            d[k] = d[k][ok]
    return cells


M = load(grid, CD, "M"); Cc = load(grid, CD, "C"); E = load(grid, CD, "E"); R = load(grid, CD, "R")

med = {D: np.array([np.median(M[("", D, k)]["rh"], axis=0) for k in range(19)]) for D in (1, 2)}
kmax = {D: [18] * N for D in (1, 2)}
for D in (1, 2):
    dif = np.diff(med[D], axis=0)
    for i in range(N):
        nz = np.nonzero(dif[:, i] <= 0)[0]
        kmax[D][i] = int(nz[0]) if len(nz) else 18
mapa = dict(rho=RHOS, panel=PANEL, mediana_D1=med[1].T.tolist(), mediana_D2=med[2].T.tolist(),
            kmax_D1=kmax[1], kmax_D2=kmax[2])
json.dump(mapa, open(os.path.join(OUT, f"mapa_{est}.json"), "w"))
zoner = A.Zoner(mapa)

pre = {}
for D in (1, 2):
    for k in range(19):
        d = Cc[("", D, k)]
        tlo, thi, _, _ = A.extremes(d)
        pre[(D, k)] = (zoner.zones(d["rh"]), tlo, thi)
cv = {}
for i in range(N):
    for z in (1, 2, 3):
        best = -np.inf
        for D in (1, 2):
            for k in range(19):
                zc, tlo, thi = pre[(D, k)]
                m = zc[:, i] == z
                if m.sum() < A.NMIN:
                    continue
                best = max(best, -np.nanquantile(tlo[m, i], 0.05), np.nanquantile(thi[m, i], 0.95))
        cv[(i, z)] = best if np.isfinite(best) else np.nan

rows = []
v1 = {(i, z): True for i in range(N) for z in (1, 2, 3)}
v2 = {(i, z): True for i in range(N) for z in (1, 2, 3)}
w1 = {(i, z): 0.0 for i in range(N) for z in (1, 2, 3)}
p3 = {(i, z): np.nan for i in range(N) for z in (1, 2, 3)}
s1645 = {i: 0.0 for i in range(N)}
for lab, cells, flag, thr in (("E", E, v1, A.V1_SIZE), ("R", R, v2, A.V2_SIZE)):
    for key, d in sorted(cells.items()):
        var, D, k = key
        zc = zoner.zones(d["rh"])
        tlo, thi, plo, phi_ = A.extremes(d)
        n = len(d["rh"])
        for i, c in enumerate(PANEL):
            if lab == "E":
                s1645[i] = max(s1645[i], float(max((tlo[:, i] < -A.Z).mean(), (thi[:, i] > A.Z).mean())))
            for z in (1, 2, 3):
                cc = cv[(i, z)]
                m = zc[:, i] == z
                nz = int(m.sum())
                if np.isnan(cc):
                    continue
                rlo, rhi = tlo[m, i] < -cc, thi[m, i] > cc
                sc = float(max(rlo.mean(), rhi.mean())) if nz else np.nan
                sj = float(max(rlo.sum(), rhi.sum()) / n)
                pw = float(((plo[m, i] < -cc) & (phi_[m, i] > cc)).mean()) if nz else np.nan
                rows.append(dict(conjunto=lab, variante=var, iso3=c, D=D, rho=RHOS[k], zona=z, n_zona=nz, c=cc,
                                 tamano_cond=sc, tamano_conj=sj, potencia_d2=pw))
                if nz >= A.NMIN:
                    flag[(i, z)] &= sc <= thr
                    if lab == "E":
                        w1[(i, z)] = max(w1[(i, z)], sc)
                else:
                    flag[(i, z)] &= sj <= A.JOINT
                if lab == "E" and abs(RHOS[k] - A.RHO_BAR[z]) < 1e-9 and nz >= A.NMIN:
                    p3[(i, z)] = pw if np.isnan(p3[(i, z)]) else min(p3[(i, z)], pw)
with open(os.path.join(OUT, f"{est}_tam_pot.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
vrows = []
for i, c in enumerate(PANEL):
    for z in (1, 2, 3):
        cc = cv[(i, z)]
        vrows.append(dict(iso3=c, zona=z, c=cc, V1=v1[(i, z)], tamano_max_E=w1[(i, z)], V2=v2[(i, z)],
                          potencia_d2=p3[(i, z)], viable=bool((not np.isnan(cc)) and v1[(i, z)] and v2[(i, z)]),
                          tamano_max_1645=s1645[i]))
with open(os.path.join(OUT, f"{est}_viabilidad.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(vrows[0].keys())); w.writeheader(); w.writerows(vrows)

d8 = {c: {} for c in PANEL}
for r in csv.DictReader(open(os.path.join(ROOT, "data/derived/estimation_extract.csv"), encoding="utf-8")):
    d8[r["iso3"]][int(r["anio"])] = r
apl = []
for i, c in enumerate(PANEL):
    yrs = range(1960, 2024)
    y = np.array([float(d8[c][t]["ln_lcf_p"]) if d8[c][t]["ln_lcf_p"] else np.nan for t in yrs])
    x = np.array([float(d8[c][t]["ln_y_ppa2021"]) for t in yrs])
    z = np.array([float(d8[c][t]["v2x_pubcorr"]) for t in yrs])
    b, V, xs, e = S.EST[est](y, x, z, bool(cal["z_fm"][i]))
    rh = np.array([[S.C.rho_hat(e)] * N])
    zone = int(zoner.zones(rh)[0, i])
    lo, hi = float(xs.min()), float(xs.max())
    sl = b[0] + 2 * b[1] * lo; sh = b[0] + 2 * b[1] * hi
    tl = sl / math.sqrt(V[0, 0] + 4 * lo * V[0, 1] + 4 * lo ** 2 * V[1, 1])
    th = sh / math.sqrt(V[0, 0] + 4 * hi * V[0, 1] + 4 * hi ** 2 * V[1, 1])
    cc = cv[(i, zone)]
    via = next(v["viable"] for v in vrows if v["iso3"] == c and v["zona"] == zone)
    tp = -b[0] / (2 * b[1])
    apl.append(dict(iso3=c, estimador=est, b1=b[0], b2=b[1], giro_ln=tp, giro_usd=math.exp(tp) if abs(tp) < 50 else np.inf,
                    giro_dentro=bool(lo <= tp <= hi and b[1] > 0), t_xmin=tl, t_xmax=th, rho_hat=float(rh[0, 0]),
                    zona=zone, c=cc, viable=via, rechaza_c=bool(tl < -cc and th > cc) if np.isfinite(cc) else "",
                    rechaza_1645=bool(tl < -A.Z and th > A.Z)))
with open(os.path.join(OUT, f"{est}_aplicacion.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(apl[0].keys())); w.writeheader(); w.writerows(apl)
print("hecho", est)
