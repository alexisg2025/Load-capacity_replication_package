"""Low-cost checks of the audit (Sections 4.2, 4.3, 4.5): drift diagnostics (share of the variance of
x^2 explained by {1, t, t^2}), Fieller sets at c_iZ with their coverage (Table A1), standard errors
of the curvature contributions, multiplicity corrections (Holm; Benjamini-Hochberg; Table A2), the
direct regression with ln P and ln BC, and a descriptive common-trend check.

Usage:  python s11c_audit_checks.py <package_root> <country_cv_chunks> <out_dir>
"""
import csv
import json
import math
import os
import sys

import numpy as np

ROOT, CH, OUT = sys.argv[1:4]
sys.argv = [sys.argv[0], ROOT]
import components_core as K
import s05b_aggregate_country_cv as AL
from scipy import stats

E8, g = K.E, K.g
PANEL, CAN = K.PANEL, K.CAN
TAB = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)
LOG = []


def log(s):
    print(s, flush=True)
    LOG.append(s)


def write(name, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


K.check_inputs()
rules = E8.Rules()
dat = K.load_extract()
A = {r["iso3"]: r for r in K.read_csv(os.path.join(TAB, "estimation/A_pais.csv")) if r["espec"] == "A"}
T2 = {r["iso3"]: r for r in K.read_csv(os.path.join(TAB, "robustness/t2_aplicacion.csv")) if r["estimador"] == "t2"}
Mlcf = {r["iso3"]: int(r["M_LCF"]) for r in K.read_csv(os.path.join(TAB, "estimation/M_LCF.csv"))}
f = float

fits, worst = {}, 0.0
for c in PANEL:
    r = K.fit_A(dat[c], c, "lcf", rules)
    fits[c] = r
    worst = max(worst, abs(r["theta"][0] - f(A[c]["b1"])), abs(r["theta"][1] - f(A[c]["b2"])),
                abs(r["V"][1, 1] - f(A[c]["se_b2"]) ** 2))
log(f"V0 A reproducida frente a A_pais.csv: max|dif| {worst:.2e} -> {'OK' if worst < 1e-10 else 'FALLA'}")
if worst >= 1e-10:
    raise SystemExit(1)

rows = []
for c in PANEL:
    d = dat[c]
    x, z = d["x"][1:64], d["z"][1:64]
    T = len(x)
    t = np.arange(1, T + 1, dtype=float)

    def r2(yv, Xm):
        Xm = np.column_stack(Xm)
        e = yv - Xm @ np.linalg.lstsq(Xm, yv, rcond=None)[0]
        return 1 - (e @ e) / np.sum((yv - yv.mean()) ** 2)
    X = np.column_stack([np.ones(T), t, x, x ** 2, z])
    Xs = X / np.linalg.norm(X, axis=0)
    sv = np.linalg.svd(Xs, compute_uv=False)
    one = np.ones(T)
    a, t2r = A[c], T2[c]
    b2A, b2T = f(a["b2"]), f(t2r["b2"])
    estable = bool(b2A > 0 and a["giro_dentro"] == "True" and b2T > 0 and t2r["giro_dentro"] == "True")
    rows.append(dict(iso3=c, kappa=float(sv[0] / sv[-1]), R2_x2_dado_1tx_z=r2(x ** 2, [one, t, x, z]),
                     R2_x2_dado_1tt2=r2(x ** 2, [one, t, t ** 2]), R2_x_dado_1t=r2(x, [one, t]),
                     b2_A=b2A, giro_dentro_A=a["giro_dentro"], b2_T2=b2T, giro_dentro_T2=t2r["giro_dentro"],
                     cambio_signo=bool(b2A * b2T < 0), lectura="estable frente a la tendencia" if estable else "no separable"))
write("drift_diagnostics.csv", rows)
log("drift: estables " + str([r["iso3"] for r in rows if r["lectura"].startswith("estable")]) +
    f"; kappa {min(r['kappa'] for r in rows):.0f}-{max(r['kappa'] for r in rows):.0f}; "
    f"R2(x2|1,t,t2) {min(r['R2_x2_dado_1tt2'] for r in rows):.3f}-{max(r['R2_x2_dado_1tt2'] for r in rows):.3f}")

grid = json.load(open(os.path.join(ROOT, "code/grid_country_cv.json")))
mapa = json.load(open(os.path.join(TAB, "zones/zone_map.json")))
zoner = AL.Zoner(mapa)
Ec = AL.load(grid, CH, "E")
Cc = AL.load(grid, CH, "C")
RH = mapa["rho"]
cvz = {(r["iso3"], int(r["zona"])): f(r["c_iz"]) for r in K.read_csv(os.path.join(TAB, "country_cv/country_cv_readings.csv"))}

PS = (0.25, 0.50, 0.75)
cov = {}
for (var, D, k), d in Ec.items():
    zc = zoner.zones(d["rh"])
    lo, hi = d["xr"][..., 0], d["xr"][..., 1]
    tt = [np.abs(AL.tstat(d["b"], d["v"], lo + p * (hi - lo))[0]) for p in PS]
    for i, c in enumerate(PANEL):
        Z = int(A[c]["zona_lm"])
        m = zc[:, i] == Z
        if m.sum() < AL.NMIN:
            continue
        for lab, cc in (("1645", AL.Z), ("ciZ", cvz[(c, Z)])):
            v = min(float((t_[m, i] <= cc).mean()) for t_ in tt)
            key = (c, lab)
            cov[key] = min(cov.get(key, 1.0), v)
rows = []
for c in PANEL:
    a = A[c]
    b = np.array([f(a["b1"]), f(a["b2"])])
    V = np.array([[f(a["se_b1"]) ** 2, f(a["cov_b1b2"])], [f(a["cov_b1b2"]), f(a["se_b2"]) ** 2]])
    Z = int(a["zona_lm"])
    cc = cvz[(c, Z)]
    k1, l1, h1 = E8.fieller_c(b, V, AL.Z)
    k2, l2, h2 = E8.fieller_c(b, V, cc)
    ex = lambda v: math.exp(v) if np.isfinite(v) and abs(v) < 700 else (0.0 if v == -np.inf else np.inf)
    rows.append(dict(iso3=c, zona=Z, c_iZ=cc, fieller_1645_tipo=k1, f1645_lo_usd=ex(l1), f1645_hi_usd=ex(h1),
                     cobertura_min_1645=cov.get((c, "1645"), np.nan),
                     fieller_ciZ_tipo=k2, fciZ_lo_usd=ex(l2), fciZ_hi_usd=ex(h2),
                     cobertura_min_ciZ=cov.get((c, "ciZ"), np.nan),
                     y_min_usd=f(a["y_min_usd"]), y_max_usd=f(a["y_max_usd"])))
write("fieller_coverage.csv", rows)
log("Fieller: tipos con c_iZ " + str({k: sum(r["fieller_ciZ_tipo"] == k for r in rows) for k in ("bounded", "two_rays", "real_line", "empty")}) +
    f"; cobertura minima con 1,645 {min(r['cobertura_min_1645'] for r in rows):.3f}-{max(r['cobertura_min_1645'] for r in rows):.3f}; "
    f"con c_iZ {min(r['cobertura_min_ciZ'] for r in rows):.3f}-{max(r['cobertura_min_ciZ'] for r in rows):.3f}")

pre = {}
for (var, D, k), d in Cc.items():
    tlo, thi, _, _ = AL.extremes(d)
    pre[(D, k)] = (zoner.zones(d["rh"]), tlo, thi)
prow = []
for i, c in enumerate(PANEL):
    a = A[c]
    Z = int(a["zona_lm"])
    s = min(-f(a["t_s_xmin"]), f(a["t_s_xmax"]))
    p = 0.0
    for (D, k), (zc, tlo, thi) in pre.items():
        m = zc[:, i] == Z
        if m.sum() < AL.NMIN:
            continue
        p = max(p, float((-tlo[m, i] >= s).mean()), float((thi[m, i] >= s).mean()))
    prow.append(dict(iso3=c, zona=Z, estadistico=s, c_iZ=cvz[(c, Z)], p_corregido=p,
                     p_nominal=float(1 - stats.norm.cdf(s)), rechaza_ciZ=a["lm_rechaza_ciZ"]))


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    n = len(p)
    adj = np.empty(n)
    run = 0.0
    for r, j in enumerate(o):
        run = max(run, min(1.0, (n - r) * p[j]))
        adj[j] = run
    return adj


def bh(p):
    p = np.asarray(p)
    n = len(p)
    o = np.argsort(p)[::-1]
    adj = np.empty(n)
    run = 1.0
    for r, j in enumerate(o):
        run = min(run, p[j] * n / (n - r))
        adj[j] = run
    return adj


pc = [r["p_corregido"] for r in prow]
for r, h, q in zip(prow, holm(pc), bh(pc)):
    r["p_holm"], r["p_bh"] = float(h), float(q)
    r["rechaza_holm"], r["rechaza_bh"] = bool(h <= 0.05), bool(q <= 0.05)
write("multiplicity.csv", prow)
log("multiplicity: p corregidos minimos " + ", ".join(f"{r['iso3']} {r['p_corregido']:.4f}" for r in sorted(prow, key=lambda r: r["p_corregido"])[:3]) +
    f"; rechazos Holm {sum(r['rechaza_holm'] for r in prow)}, BH {sum(r['rechaza_bh'] for r in prow)}")

rows, wv = [], 0.0
for c in PANEL:
    d = dat[c]
    M = Mlcf[c]
    R = {k: K.fit_A(d, c, k, rules, M=M) for k in ("lcf", "bc", "pob", "efpc")}
    r0 = R["lcf"]
    U = np.column_stack([R[k]["u"] for k in ("bc", "pob", "efpc")] + [r0["v"]])
    Om, _, Mu = g.lrv(U, "bartlett", "andrews", M)
    nv = r0["v"].shape[1]
    Ouu, Ouv, Ovv = Om[:3, :3], Om[:3, 3:], Om[3:, 3:]
    Ouv_v = Ouu - Ouv @ np.linalg.solve(Ovv, Ouv.T)
    Aq = r0["A"][:2, :2]
    th = np.array([R[k]["theta"][:2] for k in ("bc", "pob", "efpc")])
    w = np.array([1.0, -1.0, -1.0])
    for j, k in enumerate(("bc", "pob", "efpc")):
        wv = max(wv, abs(Ouv_v[j, j] - R[k]["om_uv"]) / abs(R[k]["om_uv"]))
    wv = max(wv, abs(w @ Ouv_v @ w - r0["om_uv"]) / abs(r0["om_uv"]))
    xs = r0["x"]
    xhi = float(xs.max())

    def var_lin(cb2, cslope):
        L = np.zeros((3, 2))
        for j in range(3):
            L[j, 1] += cb2[j]
            L[j, 0] += cslope[j]
            L[j, 1] += 2 * xhi * cslope[j]
        return float(sum(L[j] @ (Ouv_v[j, k] * Aq) @ L[k] for j in range(3) for k in range(3)))
    b2 = th[:, 1]
    cP = -b2[1]
    se_cP = math.sqrt(var_lin([0, -1, 0], [0, 0, 0]))
    tot = w @ b2
    h2 = cP - 0.5 * tot
    se_h2 = math.sqrt(var_lin([-0.5, -0.5, 0.5], [0, 0, 0]))
    sl = th[:, 0] + 2 * xhi * th[:, 1]
    contrib = w * sl
    jmax = int(np.argmax(contrib))
    diffs = {}
    for j, lab in ((0, "BC"), (2, "EF")):
        cs = np.zeros(3)
        cs[1], cs[j] = -1.0, -w[j]
        dv = contrib[1] - contrib[j]
        diffs[lab] = (dv, dv / math.sqrt(var_lin([0, 0, 0], cs)))
    rows.append(dict(iso3=c, M=M, b2_LCF=tot, c_BC=w[0] * b2[0], c_Pob=cP, c_EF=w[2] * b2[2], se_c_Pob=se_cP,
                     t_H1=cP / se_cP, p_H1=float(1 - stats.norm.cdf(cP / se_cP)),
                     H2_dif=h2, t_H2=h2 / se_h2, p_H2=float(1 - stats.norm.cdf(h2 / se_h2)),
                     pend_xmax_c_BC=contrib[0], pend_xmax_c_Pob=contrib[1], pend_xmax_c_EF=contrib[2],
                     mayor_contribuyente_xmax=["BC", "Pob", "EF"][jmax],
                     t_H4_Pob_menos_BC=diffs["BC"][1], t_H4_Pob_menos_EF=diffs["EF"][1]))
for r, h, q in zip(rows, holm([r["p_H1"] for r in rows]), bh([r["p_H1"] for r in rows])):
    r["p_H1_holm"], r["p_H1_bh"] = float(h), float(q)
write("curvature_contribution_se.csv", rows)
log(f"V-SUR diagonal y varianza de LCF reproducidas: max dif relativa {wv:.2e} -> {'OK' if wv < 1e-8 else 'FALLA'}")
log(f"contributions: H1 (c_Pob > 0) con t > 1,645 en {sum(r['t_H1'] > 1.645 for r in rows)} de 21; tras Holm {sum(r['p_H1_holm'] <= 0.05 for r in rows)}; "
    f"H2 con t > 1,645 en {sum(r['t_H2'] > 1.645 for r in rows)}; CAN H1 t: " +
    ", ".join(f"{r['iso3']} {r['t_H1']:.2f}" for r in rows if r["iso3"] in CAN))

rows = []
for c in PANEL:
    d = dat[c]
    s0, k = 1, 64
    zz = np.column_stack([d["z"][s0:k], d["pob"][s0:k], d["bc"][s0:k]])
    if np.isnan(zz).any() or np.isnan(d["lcf"][s0 + 1:k]).any():
        raise SystemExit(f"direct regression {c}: missing values")
    D = g.det_matrix(k - 1 - s0, "ct")
    r = K.fm_c9(d["lcf"][s0:k], d["x"][s0:k], zz, [rules.zfm[c], True, True], D, "ct", M=None)
    th, V = r["theta"], r["V"]
    xs = r["x"]
    L = E8.lm_c(th, V, float(xs.min()), float(xs.max()), AL.Z)
    tp = -th[0] / (2 * th[1])
    rows.append(dict(iso3=c, b2=th[1], se_b2=math.sqrt(V[1, 1]), giro_dentro=bool(th[1] > 0 and xs.min() <= tp <= xs.max()),
                     t_xmin=L["t_lo"], t_xmax=L["t_hi"], rechaza_1645=L["reject"],
                     d_Pob=th[3], t_dPob_igual_m1=(th[3] + 1) / math.sqrt(V[3, 3]),
                     d_BC=th[4], t_dBC_igual_1=(th[4] - 1) / math.sqrt(V[4, 4]), b2_A=f(A[c]["b2"])))
write("direct_regression.csv", rows)
log(f"direct regression: b2 > 0 con giro dentro en {sum(r['giro_dentro'] for r in rows)} de 21; L-M con 1,645 rechaza en "
    f"{[r['iso3'] for r in rows if r['rechaza_1645']]}; |t(d_Pob = -1)| > 1,96 en {sum(abs(r['t_dPob_igual_m1']) > 1.96 for r in rows)}")

THETA = [0.25, 0.5, 0.75] + [round(1.25 + 0.25 * j, 2) for j in range(8)]
rows = []
for blk, members in (("CAN", CAN), ("CAN6", CAN + ["CHL", "MEX"])):
    T = 63
    t = np.arange(1, T + 1, dtype=float)
    best = None
    for th_ in THETA:
        cols, yv = [], []
        n = len(members)
        for j, c in enumerate(members):
            d = dat[c]
            x = d["x"][1:64]
            blkc = np.zeros((T, 4 * n))
            blkc[:, 4 * j:4 * j + 4] = np.column_stack([np.ones(T), t, x, x ** 2])
            cols.append(np.column_stack([t ** th_, blkc]))
            yv.append(d["lcf"][1:64])
        X, yv = np.vstack(cols), np.concatenate(yv)
        bb, *_ = np.linalg.lstsq(X, yv, rcond=None)
        ssr = float(np.sum((yv - X @ bb) ** 2))
        if best is None or ssr < best[1]:
            best = (th_, ssr, bb)
    th_, ssr, bb = best
    for j, c in enumerate(members):
        b1, b2 = bb[1 + 4 * j + 2], bb[1 + 4 * j + 3]
        xs = dat[c]["x"][1:64]
        tp = -b1 / (2 * b2)
        rows.append(dict(bloque=blk, theta=th_, tau_g=bb[0], ssr=ssr, iso3=c, b2=b2, b2_A=f(A[c]["b2"]),
                         giro_dentro=bool(b2 > 0 and xs.min() <= tp <= xs.max()),
                         pend_xmin=b1 + 2 * b2 * xs.min(), pend_xmax=b1 + 2 * b2 * xs.max()))
write("common_trend.csv", rows)
for blk in ("CAN", "CAN6"):
    rr = [r for r in rows if r["bloque"] == blk]
    log(f"A5 {blk}: theta {rr[0]['theta']}, tau_g {rr[0]['tau_g']:.4g}; b2 " + ", ".join(f"{r['iso3']} {r['b2']:.3f} (A {r['b2_A']:.3f})" for r in rr))

open(os.path.join(OUT, "audit_checks_log.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
