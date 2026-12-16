"""Two-step critical values (McCloskey, 2017): confidence set for rho by inversion of rho_hat
(alpha1 = 0.01) and second-stage critical value (alpha2 = 0.04); size and power (Table A10).

Usage: python s10e_two_step_cv.py <package_root> <country_cv_chunks> <high_persistence_chunks> <out_dir>
"""
import csv, json, math, os, sys
import numpy as np

ROOT, CL, CX, OUT = sys.argv[1:5]
sys.argv = [sys.argv[0]]
import s05b_aggregate_country_cv as A

A1, A2 = 0.01, 0.04
cal = json.load(open(os.path.join(ROOT, "results/calibration/calibration.json")))
mapa = json.load(open(os.path.join(ROOT, "results/zones/zone_map.json")))
PANEL = cal["panel"]
N = len(PANEL)
RHOS = mapa["rho"] + [0.95]
K = len(RHOS)
grid = json.load(open(os.path.join(ROOT, "code/grid_country_cv.json")))
gx = json.load(open(os.path.join(CX, "grid_high_persistence.json")))
Cc = A.load(grid, CL, "C")
Ec = A.load(grid, CL, "E")
Cc.update({k: v for k, v in A.load(gx, CX, "C").items()})
Ec.update({k: v for k, v in A.load(gx, CX, "E").items()})
os.makedirs(OUT, exist_ok=True)

zoner = A.Zoner(mapa)
ref = {(r["iso3"], int(r["zona"])): float(r["c_iz"]) for r in csv.DictReader(open(os.path.join(ROOT, "results/country_cv/country_cv.csv")))}
pre = {}
for D in (1, 2):
    for k in range(19):
        d = Cc[("", D, k)]
        tlo, thi, _, _ = A.extremes(d)
        pre[(D, k)] = (zoner.zones(d["rh"]), tlo, thi)
maxd = 0.0
for i, c in enumerate(PANEL):
    for z in (1, 2, 3):
        best = -np.inf
        for D in (1, 2):
            for k in range(19):
                zc, tlo, thi = pre[(D, k)]
                m = zc[:, i] == z
                if m.sum() < A.NMIN:
                    continue
                best = max(best, -np.quantile(tlo[m, i], 0.05), np.quantile(thi[m, i], 0.95))
        if np.isfinite(best) and not math.isnan(ref[(c, z)]):
            maxd = max(maxd, abs(best - ref[(c, z)]))

qlo = np.empty((2, K, N)); qhi = np.empty((2, K, N)); c2 = np.empty((2, K, N))
for D in (1, 2):
    for k in range(K):
        d = Cc[("", D, k)]
        tlo, thi, _, _ = A.extremes(d)
        qlo[D - 1, k] = np.quantile(d["rh"], A1 / 2, axis=0)
        qhi[D - 1, k] = np.quantile(d["rh"], 1 - A1 / 2, axis=0)
        c2[D - 1, k] = np.maximum(-np.nanquantile(tlo, A2, axis=0), np.nanquantile(thi, 1 - A2, axis=0))


def cs_mask(r, i):
    m = np.zeros((len(r), K), bool)
    for D in (0, 1):
        m |= (r[:, None] >= qlo[D, :, i][None, :]) & (r[:, None] <= qhi[D, :, i][None, :])
    return m


def cB(r, i):
    m = cs_mask(r, i)
    empty = ~m.any(axis=1)
    m[empty] = True
    cmax = np.max(np.where(m, np.maximum(c2[0, :, i], c2[1, :, i])[None, :], -np.inf), axis=1)
    up = np.array([RHOS[np.nonzero(row)[0].max()] for row in m])
    return cmax, up, empty


rows, p0 = [], []
for D in (1, 2):
    for k in range(K):
        d = Ec[("", D, k)]
        tlo, thi, plo, phi_ = A.extremes(d)
        for i, c in enumerate(PANEL):
            cc, up, empty = cB(d["rh"][:, i], i)
            rlo, rhi = tlo[:, i] < -cc, thi[:, i] > cc
            rows.append(dict(iso3=c, D=D, rho=RHOS[k], n=len(cc), tamano=float(max(rlo.mean(), rhi.mean())),
                             potencia_d2=float(((plo[:, i] < -cc) & (phi_[:, i] > cc)).mean()),
                             c_B_mediana=float(np.median(cc)), cs_vacio=float(empty.mean()),
                             cs_sup_ge_085=float((up >= 0.85 - 1e-9).mean())))
with open(os.path.join(OUT, "two_step_size_power.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

summ = []
for c in PANEL:
    r = [x for x in rows if x["iso3"] == c]
    sh45 = max(x["cs_sup_ge_085"] for x in r if abs(x["rho"] - 0.45) < 1e-9)
    sh70 = max(x["cs_sup_ge_085"] for x in r if abs(x["rho"] - 0.70) < 1e-9)
    smax = max(x["tamano"] for x in r if x["rho"] <= 0.90 + 1e-9)
    smax95 = max(x["tamano"] for x in r if abs(x["rho"] - 0.95) < 1e-9)
    pw = {z: min(x["potencia_d2"] for x in r if abs(x["rho"] - z) < 1e-9) for z in (0.15, 0.45, 0.90)}
    summ.append(dict(iso3=c, P0_cs_sup085_rho045=sh45, P0_cs_sup085_rho070=sh70, tamano_max_rho_le090=smax,
                     tamano_rho095=smax95, V1=smax <= 0.06, potencia_d2_rho015=pw[0.15], potencia_d2_rho045=pw[0.45],
                     potencia_d2_rho090=pw[0.90]))
with open(os.path.join(OUT, "two_step_cv.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summ[0].keys())); w.writeheader(); w.writerows(summ)
nfail = sum(1 for s in summ if s["P0_cs_sup085_rho045"] > 0.80)
with open(os.path.join(OUT, "two_step_checks.txt"), "w", encoding="utf-8") as f:
    f.write(f"Validacion: max |c_iZ recalculado - country_cv.csv| = {maxd:.3e}\n")
    f.write(f"P0: economias con P(extremo superior del CS >= 0,85 | rho = 0,45) > 0,80: {nfail} de {N}\n")
    f.write("P0 -> " + ("A2 SIN GANANCIA" if nfail > N / 2 else "A2 se evalua completa") + "\n")
print(open(os.path.join(OUT, "two_step_checks.txt")).read())
