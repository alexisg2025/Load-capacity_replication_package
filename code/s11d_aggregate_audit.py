"""Aggregation of s11b_sim_audit.py and application to the data: size and power of C_T (Table A3),
minimum detectable depth (Table A4), power against series length (Table A5, Figure 2) and the new
units (Tables 2-3).

Usage:  python s11d_aggregate_audit.py alc  <package_root> <audit_chunks> <country_cv_chunks> <out_dir>
        python s11d_aggregate_audit.py unit <package_root> <unit> <unit_chunks> <out_dir>
        python s11d_aggregate_audit.py pot  <package_root> <power_chunks> <out_dir>
"""
import csv
import json
import math
import os
import sys

import numpy as np

ARGS = sys.argv[:]
PART = ARGS[1]
ROOT = ARGS[2]
sys.argv = [sys.argv[0], ROOT]
import s05b_aggregate_country_cv as AL
import fmols as g

TAB = os.path.join(ROOT, "results")
RHOS = [round(0.05 * k, 2) for k in range(19)]
RHO_BAR = AL.RHO_BAR
Z = AL.Z
NMIN = AL.NMIN


def write(out, name, rows):
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def load(grid, cdir, which, keyf):
    cells = {}
    for ch in grid:
        if ch["set"] != which:
            continue
        d = dict(np.load(os.path.join(cdir, ch["id"] + ".npz")))
        key = keyf(ch)
        if key in cells:
            for k in d:
                cells[key][k] = cells[key][k] + d[k] if k == "seconds" else np.concatenate([cells[key][k], d[k]])
        else:
            cells[key] = d
    for d in cells.values():
        ok = ~d["fail"]
        d["nfail"] = int((~ok).sum())
        for k in ("b", "v", "xr", "xq", "rh", "ct", "tg", "se"):
            if k in d:
                d[k] = d[k][ok]
    return cells


def tt(d, lo, hi):
    tlo, selo = AL.tstat(d["b"], d["v"], lo)
    thi, sehi = AL.tstat(d["b"], d["v"], hi)
    return tlo, thi, selo, sehi


def dstar(tlo, thi, selo, sehi, R, c):
    return np.maximum.reduce([(tlo + c) * R * selo / 4, (c - thi) * R * sehi / 4, np.zeros_like(tlo)])


def sigma_s(rho, r):
    if rho == 0:
        return 1.0
    return math.sqrt(1 + (rho ** 2 + 0.05 ** 2 / 3) * (2 + 2 * r))


def cv_rule(pre, i, z):
    best = -np.inf
    for key, (zc, a, b) in pre.items():
        m = zc[:, i] == z
        if m.sum() < NMIN:
            continue
        best = max(best, float(-np.nanquantile(a[m, i], 0.05)), float(np.nanquantile(b[m, i], 0.95)))
    return best if np.isfinite(best) else np.nan


def ct_cv_rule(pre_ct, i, z):
    best = -np.inf
    for key, (zc, ct) in pre_ct.items():
        m = zc[:, i] == z
        if m.sum() < NMIN:
            continue
        best = max(best, float(np.nanquantile(ct[m, i], 0.95)))
    return best if np.isfinite(best) else np.nan


def depth_tables(Ec, zoner, panel, cv, zone_of, rt_of, rvals, label):
    rows = []
    for i, c in enumerate(panel):
        Zc = zone_of[c]
        cc = cv[(i, Zc)]
        q = {}
        for (D, k), d in Ec.items():
            zc = zoner.zones(d["rh"])
            m = zc[:, i] == Zc
            if m.sum() < NMIN or not np.isfinite(cc):
                continue
            lo, hi = d["xr"][m, i, 0], d["xr"][m, i, 1]
            tlo, thi, selo, sehi = tt({"b": d["b"][m, i], "v": d["v"][m, i]}, lo, hi)
            ds = dstar(tlo, thi, selo, sehi, hi - lo, cc) / sigma_s(RHOS[k], rvals[i])
            q[(D, k)] = (float(np.quantile(ds, 0.5)), float(np.quantile(ds, 0.8)), float(np.mean(ds <= 2 / sigma_s(RHOS[k], rvals[i]))))
        kb = RHOS.index(RHO_BAR[Zc])
        at_bar = [q[(D, kb)] for D in (1, 2) if (D, kb) in q]
        rt = rt_of.get(c, np.nan)

        def interp(col):
            vals = []
            for D in (1, 2):
                ks = sorted(k for (DD, k) in q if DD == D)
                if not ks or not np.isfinite(rt):
                    continue
                xs = [RHOS[k] for k in ks]
                vals.append(float(np.interp(rt, xs, [q[(D, k)][col] for k in ks])))
            return max(vals) if vals else np.nan
        rows.append(dict(iso3=c, conjunto=label, zona=Zc, c=cc, rho_bar=RHO_BAR[Zc], rho_tilde=rt,
                         delta50_rho_bar=max(a[0] for a in at_bar) if at_bar else np.nan,
                         delta80_rho_bar=max(a[1] for a in at_bar) if at_bar else np.nan,
                         delta50_rho_tilde=interp(0), delta80_rho_tilde=interp(1)))
    return rows


def part_alc(c14, cvr, out):
    os.makedirs(out, exist_ok=True)
    LOG = []
    grid = json.load(open(os.path.join(c14, "grid.json")))
    gcv = json.load(open(os.path.join(ROOT, "code/grid_country_cv.json")))
    worst, nch = 0.0, 0
    for ch in grid:
        if ch["set"] not in ("C", "E"):
            continue
        a = np.load(os.path.join(c14, ch["id"] + ".npz"))
        b = np.load(os.path.join(cvr, ch["id"] + ".npz"))
        if not np.array_equal(a["fail"], b["fail"]):
            worst = np.inf
        ok = ~a["fail"]
        for k in ("b", "v", "xr", "rh"):
            worst = max(worst, float(np.nanmax(np.abs(a[k][ok] - b[k][ok]))))
        nch += 1
    LOG.append(f"V-EXT {nch} trozos C y E regenerados frente a country-level design: max|dif| {worst:.2e} -> {'OK' if worst == 0 else 'FALLA'}")
    print(LOG[-1])
    if worst != 0:
        raise SystemExit(1)
    cal = json.load(open(os.path.join(TAB, "calibration/calibration.json")))
    panel = cal["panel"]
    N = len(panel)
    mapa = json.load(open(os.path.join(TAB, "zones/zone_map.json")))
    zoner = AL.Zoner(mapa)
    Cc = load(grid, c14, "C", lambda ch: (ch["D"], ch["k"]))
    Ec = load(grid, c14, "E", lambda ch: (ch["D"], ch["k"]))
    Xc = load(grid, c14, "X", lambda ch: ch["D"])
    A = {r["iso3"]: r for r in read_csv(os.path.join(TAB, "estimation/A_pais.csv")) if r["espec"] == "A"}
    T2 = {r["pais"]: r for r in read_csv(os.path.join(TAB, "estimation/T2.csv"))}
    cvz = {(panel.index(r["iso3"]), int(r["zona"])): float(r["c_iz"]) for r in read_csv(os.path.join(TAB, "country_cv/country_cv_readings.csv"))}
    zone_of = {c: int(A[c]["zona_lm"]) for c in panel}
    rt_of = {c: float(A[c]["rho_tilde"]) for c in panel}
    pre = {}
    for key, d in Cc.items():
        tlo, thi, _, _ = tt(d, d["xr"][..., 0], d["xr"][..., 1])
        pre[key] = (zoner.zones(d["rh"]), tlo, thi)
    dc = max(abs(cv_rule(pre, i, z) - cvz[(i, z)]) for i in range(N) for z in (1, 2, 3) if np.isfinite(cvz[(i, z)]))
    LOG.append(f"c_iZ recalculado con los conjuntos regenerados: max|dif| {dc:.2e}")
    print(LOG[-1])
    drows = depth_tables(Ec, zoner, panel, cvz, zone_of, rt_of, cal["r"], "E")
    for r in drows:
        a = A[r["iso3"]]
        r["d_hat_C9"] = float(T2[r["iso3"]]["C9_d_hat"])
        r["sigma_eps"] = float(a["sigma_eps"])
        r["profundidad50_log_rho_tilde"] = r["delta50_rho_tilde"] * r["sigma_eps"]
        r["profundidad_estimada_log"] = (float(a["b2"]) * float(a["R"]) ** 2 / 4)
        r["giro_dentro_A"] = a["giro_dentro"]
    write(out, "min_detectable_depth.csv", drows)
    LOG.append("depth delta50 en rho_tilde: " + ", ".join(f"{r['iso3']} {r['delta50_rho_tilde']:.1f} (d_hat {r['d_hat_C9']:.2f})" for r in drows))
    preq = {}
    for key, d in Cc.items():
        tlo, thi, _, _ = tt(d, d["xq"][..., 0], d["xq"][..., 1])
        preq[key] = (zoner.zones(d["rh"]), tlo, thi)
    cvq = {(i, z): cv_rule(preq, i, z) for i in range(N) for z in (1, 2, 3)}
    v1q = {}
    for (D, k), d in Ec.items():
        zc = zoner.zones(d["rh"])
        tlo, thi, _, _ = tt(d, d["xq"][..., 0], d["xq"][..., 1])
        for i in range(N):
            for z in (1, 2, 3):
                m = zc[:, i] == z
                if m.sum() < NMIN or not np.isfinite(cvq[(i, z)]):
                    continue
                s = max(float((tlo[m, i] < -cvq[(i, z)]).mean()), float((thi[m, i] > cvq[(i, z)]).mean()))
                v1q[(i, z)] = max(v1q.get((i, z), 0.0), s)
    import components_core as K
    E8 = K.E
    rules = E8.Rules()
    dat = K.load_extract()
    erows = []
    for i, c in enumerate(panel):
        r = K.fit_A(dat[c], c, "lcf", rules)
        b, V, xs = r["theta"], r["V"], r["x"]
        qlo, qhi = (float(v) for v in np.quantile(xs, [0.05, 0.95]))
        z = zone_of[c]
        L = E8.lm_c(b, V, qlo, qhi, cvq[(i, z)])
        L16 = E8.lm_c(b, V, qlo, qhi, Z)
        erows.append(dict(iso3=c, zona=z, y_p05_usd=math.exp(qlo), y_p95_usd=math.exp(qhi),
                          y_min_usd=float(A[c]["y_min_usd"]), t_p05=L["t_lo"], t_p95=L["t_hi"], c_q=cvq[(i, z)],
                          tamano_max_E=v1q.get((i, z), np.nan), viable_V1=bool(v1q.get((i, z), 1) <= AL.V1_SIZE),
                          rechaza_c_q=L["reject"], rechaza_1645=L16["reject"], rechaza_ciZ_A=A[c]["lm_rechaza_ciZ"],
                          en_CAN=c in K.CAN))
    write(out, "extremes_quantiles.csv", erows)
    can = [r for r in erows if r["en_CAN"]]
    LOG.append(f"extremes: c_q {min(r['c_q'] for r in erows):.2f}-{max(r['c_q'] for r in erows):.2f}; rechazos con c_q {[r['iso3'] for r in erows if r['rechaza_c_q']]}; "
               f"con 1,645 {[r['iso3'] for r in erows if r['rechaza_1645']]}; CAN sin ECU: rechazos {[r['iso3'] for r in can if r['iso3'] != 'ECU' and r['rechaza_c_q']]}")
    zfm = [bool(v) for v in cal["z_fm"]]
    tab = {i: g.CT_CV[("ct", 2 if zfm[i] else 1)][0.95] for i in range(N)}
    prect = {key: (zoner.zones(d["rh"]), d["ct"]) for key, d in Cc.items()}
    cvct = {(i, z): ct_cv_rule(prect, i, z) for i in range(N) for z in (1, 2, 3)}
    size = {}
    for (D, k), d in Ec.items():
        zc = zoner.zones(d["rh"])
        for i in range(N):
            for z in (1, 2, 3):
                m = zc[:, i] == z
                if m.sum() < NMIN:
                    continue
                s = float((d["ct"][m, i] > tab[i]).mean())
                sc = float((d["ct"][m, i] > cvct[(i, z)]).mean()) if np.isfinite(cvct[(i, z)]) else np.nan
                o = size.get((i, z), (0.0, 0.0))
                size[(i, z)] = (max(o[0], s), max(o[1], sc))
    crows = []
    for i, c in enumerate(panel):
        z = zone_of[c]
        pw_t, pw_c = [], []
        for D, d in Xc.items():
            pw_t.append(float((d["ct"][:, i] > tab[i]).mean()))
            pw_c.append(float((d["ct"][:, i] > cvct[(i, z)]).mean()))
        ct_obs = float(A[c]["C_T"])
        crows.append(dict(iso3=c, zona=z, C_T=ct_obs, cv_tabla=tab[i], cv_corregido=cvct[(i, z)],
                          tamano_max_tabla=size.get((i, z), (np.nan,))[0], tamano_max_corregido=size.get((i, z), (np.nan, np.nan))[1],
                          potencia_rho1_tabla=min(pw_t), potencia_rho1_corregido=min(pw_c),
                          rechaza_tabla=bool(ct_obs > tab[i]), rechaza_corregido=bool(ct_obs > cvct[(i, z)])))
    write(out, "ct_size_power.csv", crows)
    LOG.append(f"C_T: tamano max con tabla {min(r['tamano_max_tabla'] for r in crows):.3f}-{max(r['tamano_max_tabla'] for r in crows):.3f}; "
               f"potencia (rho = 1) con valor corregido {min(r['potencia_rho1_corregido'] for r in crows):.3f}-{max(r['potencia_rho1_corregido'] for r in crows):.3f}; "
               f"rechazos con tabla {[r['iso3'] for r in crows if r['rechaza_tabla']]}; con corregido {[r['iso3'] for r in crows if r['rechaza_corregido']]}")
    cpu = sum(float(d["seconds"]) for d in list(Cc.values()) + list(Ec.values()) + list(Xc.values()))
    LOG.append(f"CPU de los conjuntos regenerados: {cpu / 3600:.2f} h")
    open(os.path.join(out, "audit_extension_log.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
    print("\n".join(LOG))


def part_unit(unit, cdir, out):
    os.makedirs(out, exist_ok=True)
    cal = json.load(open(os.path.join(TAB, "audit", f"cal_{unit}.json")))
    grid = json.load(open(os.path.join(cdir, "grid.json")))
    M = load(grid, cdir, "M", lambda ch: (ch["D"], ch["k"]))
    Cc = load(grid, cdir, "C", lambda ch: (ch["D"], ch["k"]))
    Ec = load(grid, cdir, "E", lambda ch: (ch["D"], ch["k"]))
    Xc = load(grid, cdir, "X", lambda ch: ch["D"])
    med = {D: np.array([np.median(M[(D, k)]["rh"], axis=0) for k in range(19)]) for D in (1, 2)}
    kmax = {}
    for D in (1, 2):
        dif = np.diff(med[D], axis=0)
        nz = np.nonzero(dif[:, 0] <= 0)[0]
        kmax[D] = [int(nz[0]) if len(nz) else 18]
    mapa = dict(rho=RHOS, panel=[unit], mediana_D1=med[1].T.tolist(), mediana_D2=med[2].T.tolist(),
                kmax_D1=kmax[1], kmax_D2=kmax[2])
    json.dump(mapa, open(os.path.join(out, f"mapa_{unit}.json"), "w"))
    zoner = AL.Zoner(mapa)
    pre = {}
    for key, d in Cc.items():
        tlo, thi, _, _ = tt(d, d["xr"][..., 0], d["xr"][..., 1])
        pre[key] = (zoner.zones(d["rh"]), tlo, thi)
    cv = {(0, z): cv_rule(pre, 0, z) for z in (1, 2, 3)}
    v1, p3, s1645 = {}, {}, 0.0
    for (D, k), d in Ec.items():
        zc = zoner.zones(d["rh"])
        tlo, thi, selo, sehi = tt(d, d["xr"][..., 0], d["xr"][..., 1])
        s1645 = max(s1645, float(max((tlo[:, 0] < -Z).mean(), (thi[:, 0] > Z).mean())))
        for z in (1, 2, 3):
            m = zc[:, 0] == z
            if m.sum() < NMIN or not np.isfinite(cv[(0, z)]):
                continue
            cc = cv[(0, z)]
            v1[z] = max(v1.get(z, 0.0), float(max((tlo[m, 0] < -cc).mean(), (thi[m, 0] > cc).mean())))
            if abs(RHOS[k] - RHO_BAR[z]) < 1e-9:
                R = d["xr"][m, 0, 1] - d["xr"][m, 0, 0]
                ds = dstar(tlo[m, 0], thi[m, 0], selo[m, 0], sehi[m, 0], R, cc)
                pw = float((ds <= 2).mean())
                p3[z] = pw if z not in p3 else min(p3[z], pw)
    zfm = bool(cal["z_fm"][0])
    tab = g.CT_CV[("ct", 2 if zfm else 1)][0.95]
    prect = {key: (zoner.zones(d["rh"]), d["ct"]) for key, d in Cc.items()}
    cvct = {z: ct_cv_rule(prect, 0, z) for z in (1, 2, 3)}
    rows = {r["iso3"] + r["anio"]: r for r in read_csv(os.path.join(ROOT, "data/derived/sensitivity_extract_1.csv"))}
    y0 = int(cal["anio_inicial"])
    y1 = y0 + int(cal["T"])
    yrs = range(y0, y1 + 1)
    iso = cal["iso3"]
    f = lambda v: float(v) if v != "" else np.nan
    yv = np.array([f(rows[f"{iso}{t}"]["ln_lcf_p"]) for t in yrs])
    xv = np.array([f(rows[f"{iso}{t}"][cal["ingreso"]]) for t in yrs])
    if cal["transformacion"] == "log":
        xv = np.log(xv)
    zv = np.array([f(rows[f"{iso}{t}"]["v2x_pubcorr"]) for t in yrs])
    r = g.fm_unit(yv, xv, zv[:, None], q=2, det="ct", kernel="bartlett", rule="andrews", z_fm=zfm, years=np.array(yrs)[1:])
    b, V, xs = r["theta"], r["V"], r["x"]
    import s07c_estimation as E8
    rh = E8.rho_hat(r["up"])
    rt = float(np.max([zoner.invert(np.array([[rh]]), D)[0, 0] for D in (1, 2)]))
    zone = int(zoner.zones(np.array([[rh]]))[0, 0])
    cc = cv[(0, zone)]
    lo, hi = float(xs.min()), float(xs.max())
    L = E8.lm_c(b, V, lo, hi, cc)
    L16 = E8.lm_c(b, V, lo, hi, Z)
    fk, flo, fhi = E8.fieller_c(b, V, Z)
    fk2, flo2, fhi2 = E8.fieller_c(b, V, cc)
    tp = -b[0] / (2 * b[1])
    ct = float(g.ct_stat(r))
    pu = E8.pu_var(r, start=1 if np.isnan(yv[0]) else 0)
    sig = E8.sig_eps(r["up"], rh)
    R = hi - lo
    dhat = b[1] * R ** 2 / (4 * sig)
    viable = bool(np.isfinite(cc) and v1.get(zone, 1.0) <= AL.V1_SIZE)
    drow = depth_tables(Ec, zoner, [unit], cv, {unit: zone}, {unit: rt}, cal["r"], "E")[0]
    pw_t = min(float((d["ct"][:, 0] > tab).mean()) for d in Xc.values())
    pw_c = min(float((d["ct"][:, 0] > cvct[zone]).mean()) for d in Xc.values()) if np.isfinite(cvct[zone]) else np.nan
    ex = lambda v: math.exp(v) if np.isfinite(v) and abs(v) < 700 else (0.0 if v == -np.inf else np.inf)
    res = dict(unidad=unit, iso3=iso, ventana=cal["window"], T=r["T"], ingreso=cal["ingreso"], z_fm=zfm,
               b1=b[0], b2=b[1], se_b2=math.sqrt(V[1, 1]), giro_usd=ex(tp), giro_dentro=bool(b[1] > 0 and lo <= tp <= hi),
               y_min=ex(lo), y_max=ex(hi), t_xmin=L["t_lo"], t_xmax=L["t_hi"], rho_hat=rh, rho_tilde=rt, zona=zone,
               c_iZ=cc, c_Z1=cv[(0, 1)], c_Z2=cv[(0, 2)], c_Z3=cv[(0, 3)], tamano_max_E=v1.get(zone, np.nan),
               viable_V1=viable, potencia_d2_rho_bar=p3.get(zone, np.nan), tamano_max_1645=s1645,
               rechaza_ciZ=L["reject"], rechaza_1645=L16["reject"],
               fieller_1645=fk, f1645_lo=ex(flo), f1645_hi=ex(fhi), fieller_ciZ=fk2, fciZ_lo=ex(flo2), fciZ_hi=ex(fhi2),
               C_T=ct, C_T_cv_tabla=tab, C_T_cv_corregido=cvct[zone], C_T_rechaza_tabla=bool(ct > tab),
               C_T_rechaza_corregido=bool(ct > cvct[zone]), C_T_potencia_rho1_corregido=pw_c, C_T_potencia_rho1_tabla=pw_t,
               P_u=pu, P_u_cv95=g.PU_CV[("ct", 2 if zfm else 1)][0.95], d_hat=dhat,
               delta50_rho_tilde=drow["delta50_rho_tilde"], delta50_rho_bar=drow["delta50_rho_bar"],
               M_ancho_banda=int(r["M"]))
    write(out, f"unit_{unit}.csv", [res])
    cpu = sum(float(d["seconds"]) for dd in (M, Cc, Ec, Xc) for d in dd.values())
    print(f"{unit}: T {r['T']}, b2 {b[1]:.3f}, giro dentro {res['giro_dentro']}, t {L['t_lo']:.2f}/{L['t_hi']:.2f}, zona {zone}, "
          f"c {cc:.2f} (Z1 {cv[(0, 1)]:.2f}, Z2 {cv[(0, 2)]:.2f}, Z3 {cv[(0, 3)]:.2f}), viable {viable}, rechaza c {L['reject']}, "
          f"1,645 {L16['reject']}; C_T {ct:.3f} tabla {tab:.3f} corregido {cvct[zone]:.3f}; delta50 {drow['delta50_rho_tilde']:.1f}; "
          f"d_hat {dhat:.2f}; CPU {cpu / 60:.1f} min")


def part_pot(cdir, out):
    os.makedirs(out, exist_ok=True)
    cal = json.load(open(os.path.join(TAB, "calibration/calibration.json")))
    panel = cal["panel"]
    grid = json.load(open(os.path.join(cdir, "grid.json")))
    P = load(grid, cdir, "P", lambda ch: (ch["T"], ch["D"], ch["k"]))
    rpot = [0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
    rows = []
    for T in (63, 100, 150, 200):
        for k, rho in enumerate(rpot):
            for i, c in enumerate(panel):
                cs, dd = [], {}
                for D in (1, 2):
                    d = P[(T, D, k)]
                    tlo, thi, selo, sehi = tt(d, d["xr"][..., 0], d["xr"][..., 1])
                    cs.append(max(float(-np.quantile(tlo[:, i], 0.05)), float(np.quantile(thi[:, i], 0.95))))
                    dd[D] = (tlo[:, i], thi[:, i], selo[:, i], sehi[:, i], d["xr"][:, i, 1] - d["xr"][:, i, 0])
                cc = max(cs)
                ss = sigma_s(rho, cal["r"][i])
                pw, d50 = {}, []
                for D in (1, 2):
                    a = dd[D]
                    ds = dstar(a[0], a[1], a[2], a[3], a[4], cc) / ss
                    d50.append(float(np.quantile(ds, 0.5)))
                    for dl in (1, 2, 4, 8):
                        pw[dl] = min(pw.get(dl, 1.0), float((ds <= dl).mean()))
                rows.append(dict(T=T, rho=rho, iso3=c, c_oraculo=cc, delta50=max(d50),
                                 potencia_delta1=pw[1], potencia_delta2=pw[2], potencia_delta4=pw[4], potencia_delta8=pw[8]))
    write(out, "power_by_T.csv", rows)
    summ = []
    for T in (63, 100, 150, 200):
        for rho in rpot:
            rr = [r for r in rows if r["T"] == T and r["rho"] == rho]
            summ.append(dict(T=T, rho=rho, c_mediana=float(np.median([r["c_oraculo"] for r in rr])),
                             delta50_mediana=float(np.median([r["delta50"] for r in rr])),
                             potencia_delta2_mediana=float(np.median([r["potencia_delta2"] for r in rr])),
                             potencia_delta4_mediana=float(np.median([r["potencia_delta4"] for r in rr]))))
    write(out, "power_by_T_summary.csv", summ)
    for s in summ:
        if s["rho"] in (0.15, 0.45, 0.9):
            print(f"T {s['T']} rho {s['rho']}: c {s['c_mediana']:.2f}, delta50 {s['delta50_mediana']:.1f}, "
                  f"potencia delta=2 {s['potencia_delta2_mediana']:.3f}, delta=4 {s['potencia_delta4_mediana']:.3f}")
    cpu = sum(float(d["seconds"]) for d in P.values())
    print(f"CPU {cpu / 3600:.2f} h")


if __name__ == "__main__":
    if PART == "alc":
        part_alc(ARGS[3], ARGS[4], ARGS[5])
    elif PART == "unit":
        part_unit(ARGS[3], ARGS[4], ARGS[5])
    elif PART == "pot":
        part_pot(ARGS[3], ARGS[4])
