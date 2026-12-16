"""Functional form (cubic with centred income, spline, ARDL), alternative V-Dem measures (S-I) and
additional controls (A-z) (Section 4.8).

Usage:  python s09d_sensitivity_2.py <package_root>
"""
import csv
import math
import sys

import numpy as np
from scipy import stats

import sensitivity_core as K

g, E = K.g, K.E
PANEL, CAN = K.PANEL, K.CAN
Z05 = K.Z05
EXTRACT_B = "data/derived/sensitivity_extract_2.csv"
EXTRACT_B_SHA = "13cb36d579ff305519d2c96d2a9d31f5be134297e0716bc8f81ef7702d5a62ca"
YEARS = np.arange(1960, 2024)
MEASURES = ["v2x_pubcorr", "v2excrptps", "v2exthftps", "v2clrspct", "v2cltrnslw", "v2svstterr",
            "v2x_rule", "v2x_corr", "v2x_execorr"]
SIGN = {m: (1.0 if m in ("v2x_pubcorr", "v2x_corr", "v2x_execorr") else -1.0) for m in MEASURES}
AZ = {"TA": ("wdi_agri_land_pct", "sv_ta"), "CO": ("wdi_trade_pct", "sv_co"), "RN": ("wdi_rents_pct", "sv_rn"),
      "HI": ("wdi_hydro_pct", "sv_hi"), "VA": ("wdi_va_agr_pct", "sv_va")}
DEPS = {"ln LCF^p": "lcf", "ln BC^tot": "bc", "ln EF^p,tot": "ef"}


def load_b():
    d = {}
    for r in K.read_csv(K.ROOT / EXTRACT_B):
        d.setdefault(r["iso3"], {})[int(r["anio"])] = r
    out = {}
    for c in PANEL:
        rr = [d[c][int(t)] for t in YEARS]
        col = lambda k: np.array([K._f(r[k]) for r in rr])
        o = dict(years=YEARS.copy(), x=col("ln_y_ppa2021"), lcf=col("ln_lcf_p"), bc=col("ln_bc_tot"),
                 ef=col("ln_efp_tot"), logit_se=col("logit_se_mod"), wgi=col("wgi_cc"), b10=K.is1(rr[0]["u_b10"]))
        for m in MEASURES:
            o["raw_" + m] = col(m)
            o["z_" + m] = col("z_" + m)
            o["snr_" + m] = K._f(rr[0]["finst_snr_" + m]) if rr[0]["finst_snr_" + m] else np.nan
            for s in ("codelow", "codehigh"):
                o[f"{s}_{m}"] = col(f"{m}_{s}")
        for k, (cname, flag) in AZ.items():
            o[cname] = col(cname)
            o[flag] = np.array([K.is1(r[flag]) for r in rr])
        o["sv_svstterr"] = np.array([K.is1(r["sv_svstterr"]) for r in rr])
        out[c] = o
    return out


def std_own(v, sign):
    w = v[1:64]
    return sign * (v - w.mean()) / w.std(ddof=1)


def fm_c10(y, x, z, zfm, D, q=2, det_label="ct", kernel="bartlett", rule="andrews", M=None, years=None):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    T = len(y) - 1
    kz = 0 if z is None else np.asarray(z, float).reshape(T + 1, -1).shape[1]
    z = None if z is None else np.asarray(z, float).reshape(T + 1, -1)
    zfm = [bool(v) for v in (zfm or [])]
    assert len(zfm) == kz
    xs = x[1:]
    X = np.column_stack([xs ** k for k in range(1, q + 1)] + ([z[1:]] if kz else []))
    P = g.projector(D)
    Zt = P @ X
    yt = P @ y[1:]
    A = np.linalg.inv(Zt.T @ Zt)
    th_ols = A @ (Zt.T @ yt)
    u = yt - Zt @ th_ols
    dI = [np.diff(x)[:, None]]
    if kz:
        dz = np.diff(z, axis=0)
        dI += [dz[:, [j]] for j in range(kz) if zfm[j]]
    v = np.column_stack(dI)
    v = v - v.mean(axis=0)
    Om, De, Mu = g.lrv(np.column_stack([u, v]), kernel, rule, M)
    Ovv, Ovu = Om[1:, 1:], Om[1:, 0]
    a = np.linalg.solve(Ovv, Ovu)
    lam = De[1:, 0] - De[1:, 1:].T @ a
    corr = [lam[0] * k * np.sum(xs ** (k - 1)) for k in range(1, q + 1)]
    pos = 1
    for j in range(kz):
        if zfm[j]:
            corr.append(lam[pos] * T)
            pos += 1
        else:
            corr.append(0.0)
    yplus = y[1:] - v @ a
    ytp = P @ yplus
    th = A @ (Zt.T @ ytp - np.array(corr))
    om_uv = Om[0, 0] - Ovu @ a
    up = ytp - Zt @ th
    V = om_uv * A
    yrs = np.arange(1, T + 1) if years is None else np.asarray(years)
    return dict(theta=th, V=V, A=A, om_uv=om_uv, a=a, u=u, v=v, up=up, Zt=Zt, T=T, q=q, kz=kz, kw=0, x=xs,
                M=Mu, Mw=None, theta_ols=th_ols, det=det_label, steps=(), years=yrs, y=y, xfull=x, z=z, w=None,
                kernel=kernel, rule=rule, D=D, Om=Om, De=De, zfm_vec=tuple(zfm))


def window(d, key_or_arr, y0, y1):
    i0 = int(np.nonzero(d["years"] == y0)[0][0])
    i1 = int(np.nonzero(d["years"] == y1)[0][0])
    return slice(i0, i1 + 1)


def ct_pu(r, m, det="ct"):
    ct = float(g.ct_stat(r))
    start = 1 if np.isnan(r["y"][0]) else 0
    pu = E.pu_var(r, start=start)
    o = dict(C_T=ct, C_T_cv95=g.CT_CV[(det, m)][0.95], P_u=pu, P_u_cv95=g.PU_CV[(det, m)][0.95], m_tablas=m)
    o["C3_C3b"] = "no sustentada" if ct > o["C_T_cv95"] else ("sustentada" if pu > o["P_u_cv95"] else "no concluyente")
    return o


def quad_row(c, r, label, refA, extra=None):
    b, V = r["theta"], r["V"]
    xs = r["x"]
    xlo, xhi = float(xs.min()), float(xs.max())
    T = r["T"]
    k = r["D"].shape[1] + r["q"] + r["kz"]
    cm = float(stats.t.ppf(0.95, T - k)) if T <= 40 else Z05
    tp = -b[0] / (2 * b[1])
    inside = bool(xlo <= tp <= xhi)
    L = E.lm_c(b, V, xlo, xhi, cm)
    L16 = E.lm_c(b, V, xlo, xhi, Z05)
    fk, flo, fhi = E.fieller_c(b, V, cm)
    o = dict(espec=label, iso3=c, anio_inicial=int(r["y0"]), T=T, k=k, M_ancho_banda=int(r["M"]),
             b1=b[0], b2=b[1], se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]), cov_b1b2=V[0, 1],
             x_min=xlo, x_max=xhi, ln_y_giro=tp, giro_dentro=inside, forma=K.forma(b[1], inside),
             s_xmin=L["s_lo"], t_s_xmin=L["t_lo"], s_xmax=L["s_hi"], t_s_xmax=L["t_hi"],
             c_principal=cm, c_principal_tipo=f"t_0,95({T - k})" if T <= 40 else "1,645",
             lm_rechaza_c_principal=L["reject"], lm_rechaza_1645=L16["reject"],
             c_iZ_A=refA["c_iZ"] if refA else np.nan,
             lm_rechaza_ciZ_A_ref=bool(L["t_lo"] < -refA["c_iZ"] and L["t_hi"] > refA["c_iZ"]) if refA else "",
             fieller_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi, rho_hat=E.rho_hat(r["up"]),
             lectura="descriptiva")
    for j in range(r["kz"]):
        o[f"gamma_{j + 1}"] = b[2 + j]
        o[f"se_gamma_{j + 1}"] = math.sqrt(V[2 + j, 2 + j])
        o[f"t_gamma_{j + 1}"] = b[2 + j] / math.sqrt(V[2 + j, 2 + j])
    if extra:
        o.update(extra)
    return o


def blocks_q(label, units, refs_ok=True):
    defs, cmps, _ = K.std_defs(list(units))
    names = list(units)
    U = [units[c] for c in names]
    T = U[0]["T"]
    k = U[0]["D"].shape[1] + U[0]["q"] + U[0]["kz"]
    cm, cn = (float(stats.t.ppf(0.95, T - k)), f"t_0,95({T - k})") if T <= 40 else (Z05, "1,645")
    rows = []
    for bname, mem in defs.items():
        wv = np.array([1.0 / len(mem) if c in mem else 0.0 for c in names])
        b, V, _ = g.block_estimate(U, weights=wv, robust=True)
        xs = np.concatenate([units[c]["x"] for c in mem])
        xlo, xhi = float(xs.min()), float(xs.max())
        tp = -b[0] / (2 * b[1])
        inside = bool(xlo <= tp <= xhi)
        L = E.lm_c(b, V, xlo, xhi, cm)
        fk, flo, fhi = E.fieller_c(b, V, cm)
        o = dict(espec=label, bloque=bname, N=len(mem), b1=b[0], b2=b[1], se_b1=math.sqrt(V[0, 0]),
                 se_b2=math.sqrt(V[1, 1]), ln_y_giro=tp, giro_dentro=inside, forma=K.forma(b[1], inside),
                 t_s_xmin=L["t_lo"], t_s_xmax=L["t_hi"], c_principal=cm, c_principal_tipo=cn,
                 lm_rechaza_c_principal=L["reject"], fieller_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi,
                 autovalor_min_V=float(np.linalg.eigvalsh(V).min()), lectura="descriptiva")
        for j in range(U[0]["kz"]):
            o[f"gamma_{j + 1}"] = b[2 + j]
            o[f"se_gamma_{j + 1}"] = math.sqrt(V[2 + j, 2 + j])
            o[f"t_gamma_{j + 1}"] = b[2 + j] / math.sqrt(V[2 + j, 2 + j])
        rows.append(o)
    return rows


def cubic_row(c, d, zfm):
    sl = window(d, None, 1960, 2023)
    x = d["x"][sl]
    cen = float(x[1:].mean())
    r = g.fm_unit(d["lcf"][sl], x - cen, d["z"][sl][:, None], q=3, det="ct", z_fm=zfm, years=YEARS[1:])
    ru = g.fm_unit(d["lcf"][sl], x, d["z"][sl][:, None], q=3, det="ct", z_fm=zfm, years=YEARS[1:])
    b, V = r["theta"], r["V"]
    xs = r["x"]
    lo, hi = float(xs.min()), float(xs.max())

    def slope(xc):
        rr = np.array([1.0, 2 * xc, 3 * xc ** 2])
        s = float(rr @ b[:3])
        return s, math.sqrt(float(rr @ V[:3, :3] @ rr))

    slo, selo = slope(lo)
    shi, sehi = slope(hi)
    grid = np.linspace(lo, hi, 2001)
    der = b[0] + 2 * b[1] * grid + 3 * b[2] * grid ** 2
    nchg = int(np.sum(np.diff(np.sign(der)) != 0))
    roots = np.roots([3 * b[2], 2 * b[1], b[0]])
    rin = sorted(float(z.real) + cen for z in roots if abs(z.imag) < 1e-12 and lo <= z.real <= hi)
    bu = ru["theta"]
    su_lo = bu[0] + 2 * bu[1] * (lo + cen) + 3 * bu[2] * (lo + cen) ** 2
    su_hi = bu[0] + 2 * bu[1] * (hi + cen) + 3 * bu[2] * (hi + cen) ** 2
    return dict(espec="FF-a cubica (ingreso centrado)", iso3=c, T=r["T"], centro_ln_y=cen, M_ancho_banda=int(r["M"]),
                b1_c=b[0], b2_c=b[1], b3_c=b[2], se_b3=math.sqrt(V[2, 2]), t_b3=b[2] / math.sqrt(V[2, 2]),
                b3_t_1645=bool(abs(b[2] / math.sqrt(V[2, 2])) >= Z05), gamma=b[3],
                s_xmin=slo, t_s_xmin=slo / selo, s_xmax=shi, t_s_xmax=shi / sehi,
                cambios_signo_derivada=nchg, raices_derivada_en_rango_ln_y=" ".join(f"{v:.6f}" for v in rin),
                patron=("U (pendiente negativa en x_min y positiva en x_max, t >= 1,645)"
                        if (slo / selo <= -Z05 and shi / sehi >= Z05) else "sin U con 1,645"),
                dif_pend_sin_centrar=max(abs(su_lo - slo), abs(su_hi - shi)), lectura="descriptiva; sin C_T ni P_u (p = 3)")


def spline_row(c, d):
    sl = window(d, None, 1960, 2023)
    y, x, z = d["lcf"][sl][1:], d["x"][sl][1:], d["z"][sl][1:]
    kn = float(np.median(x))
    X = np.column_stack([x, np.maximum(x - kn, 0.0), z])
    D = g.det_matrix(63, "ct")
    P = g.projector(D)
    Xt, yt = P @ X, P @ y
    A = np.linalg.inv(Xt.T @ Xt)
    b = A @ (Xt.T @ yt)
    e = yt - Xt @ b
    Om, _, M = g.lrv(Xt * e[:, None], "bartlett", "andrews")
    V = A @ (63 * Om) @ A
    R = np.array([[1.0, 0, 0], [1.0, 1.0, 0]])
    s = R @ b
    se = np.sqrt(np.diag(R @ V @ R.T))
    t = s / se
    pat = ("U (tramo inferior negativo y superior positivo, t >= 1,645)" if (t[0] <= -Z05 and t[1] >= Z05) else
           "sin U con 1,645")
    return dict(espec="FF-b spline lineal (MCO, HAC)", iso3=c, T=63, nudo_ln_y=kn, M_HAC=int(M),
                pendiente_inferior=s[0], t_inferior=t[0], pendiente_superior=s[1], t_superior=t[1],
                cambio_pendiente=b[1], t_cambio=b[1] / math.sqrt(V[1, 1]), gamma=b[2], patron=pat, lectura="descriptiva")


def ardl_row(c, d, sbar, se_sbar):
    yy, xx, zz = d["lcf"], d["x"], d["z"]
    t0 = int(np.nonzero(YEARS == 1963)[0][0])
    T = len(YEARS) - t0
    best = None
    for p in (1, 2):
        for qx in (0, 1, 2):
            for qz in (0, 1, 2):
                cols = [np.ones(T), np.arange(1, T + 1, dtype=float)]
                cols += [yy[t0 - j: t0 - j + T] for j in range(1, p + 1)]
                cols += [xx[t0 - j: t0 - j + T] for j in range(0, qx + 1)]
                cols += [zz[t0 - j: t0 - j + T] for j in range(0, qz + 1)]
                X = np.column_stack(cols)
                Y = yy[t0: t0 + T]
                bb = np.linalg.lstsq(X, Y, rcond=None)[0]
                e = Y - X @ bb
                s2 = float(e @ e / T)
                bic = T * math.log(s2) + X.shape[1] * math.log(T)
                if best is None or bic < best[0]:
                    best = (bic, p, qx, qz, X, Y, bb, e)
    bic, p, qx, qz, X, Y, bb, e = best
    kx = X.shape[1]
    s2u = float(e @ e / (T - kx))
    Vb = s2u * np.linalg.inv(X.T @ X)
    iy = list(range(2, 2 + p))
    ix = list(range(2 + p, 3 + p + qx))
    iz = list(range(3 + p + qx, 4 + p + qx + qz))
    den = 1 - bb[iy].sum()

    def lr(idx):
        th = bb[idx].sum() / den
        gr = np.zeros(kx)
        gr[idx] = 1 / den
        gr[iy] = bb[idx].sum() / den ** 2
        return th, math.sqrt(float(gr @ Vb @ gr))

    thx, sex = lr(ix)
    thz, sez = lr(iz)
    return dict(espec="FF-c ARDL lineal (MCO, BIC)", iso3=c, T=T, p=p, q_x=qx, q_z=qz, BIC=bic,
                ajuste=-den, theta_x_largo_plazo=thx, se_theta_x=sex, t_theta_x=thx / sex,
                theta_z_largo_plazo=thz, se_theta_z=sez, pendiente_media_A=sbar, se_pendiente_media_A=se_sbar,
                mismo_signo_A=bool(np.sign(thx) == np.sign(sbar)),
                lectura="robustez lineal; no es prueba de la U")


def main():
    shaA = K.check_inputs(K.EXTRACT_SHA)
    shaB = E.sha256(K.ROOT / EXTRACT_B)
    ref = sys.argv[2] if len(sys.argv) > 2 else EXTRACT_B_SHA
    if ref is not None and shaB != ref:
        raise SystemExit(f"SHA-256 mismatch in {EXTRACT_B}: {shaB}")
    rules = E.Rules()
    Arow = {r["iso3"]: r for r in K.read_csv(K.TAB / "estimation/A_pais.csv")}
    refA = {c: dict(zona=int(Arow[c]["zona_lm"]), c_iZ=float(Arow[c]["c_iZ"])) for c in PANEL}
    datA = K.load_extract()
    datB = load_b()
    for c in PANEL:
        datB[c]["z"] = datA[c]["z"][:64]
        if not np.array_equal(datB[c]["raw_v2x_pubcorr"], datB[c]["z"]):
            raise SystemExit(f"v2x_pubcorr differs between the extracts in {c}")
        if not (np.array_equal(datB[c]["x"], datA[c]["x"][:64]) and
                np.array_equal(datB[c]["lcf"][1:], datA[c]["y"][1:64])):
            raise SystemExit(f"income or ln_lcf_p differ between the extracts in {c}")
    val = [f"Checks of s09d_sensitivity_2.py; extracto I {shaA}; extracto II {shaB}",
           "Extractos I y II: ln_y_ppa2021, v2x_pubcorr y ln_lcf_p identicos en 1960-2023 (21 economias)"]

    import components_core as CC
    dmax, n = 0.0, 0
    rng = np.random.default_rng(20261116)
    for c in PANEL:
        d = datB[c]
        for det in ("ct", "c"):
            for q in (2, 3):
                zf = rules.zfm[c]
                r1 = g.fm_unit(d["lcf"], d["x"], d["z"][:, None], q=q, det=det, z_fm=zf)
                r2 = fm_c10(d["lcf"], d["x"], d["z"][:, None], [zf], g.det_matrix(63, det), q=q, det_label=det)
                dmax = max(dmax, float(np.max(np.abs(r1["theta"] - r2["theta"]))), float(np.max(np.abs(r1["V"] - r2["V"]))))
                n += 1
        z2 = np.column_stack([d["z"], np.cumsum(rng.normal(0, 0.05, 64))])
        for zf in ([True, False], [False, True], [True, True]):
            r1 = CC.fm_c9(d["lcf"], d["x"], z2, zf, g.det_matrix(63, "ct"), "ct")
            r2 = fm_c10(d["lcf"], d["x"], z2, zf, g.det_matrix(63, "ct"), q=2)
            dmax = max(dmax, float(np.max(np.abs(r1["theta"] - r2["theta"]))), float(np.max(np.abs(r1["V"] - r2["V"]))))
            n += 1
    val.append(f"V-c fm_c10 frente a fm_unit (q = 2, 3; c y ct) y frente a fm_c9 (dos controles con indicadores "
               f"distintos; serie sintetica, semilla 20261116): {n} casos, max|dif| {dmax:.2e}")
    if dmax != 0.0:
        raise SystemExit("V-c failed")

    form = []
    for c in PANEL:
        form.append(cubic_row(c, datB[c], rules.zfm[c]))
    for c in PANEL:
        form.append(spline_row(c, datB[c]))
    for c in PANEL:
        a = Arow[c]
        b1, b2 = float(a["b1"]), float(a["b2"])
        xb = float(datB[c]["x"][1:64].mean())
        rr = np.array([1.0, 2 * xb])
        Vb = np.array([[float(a["se_b1"]) ** 2, float(a["cov_b1b2"])], [float(a["cov_b1b2"]), float(a["se_b2"]) ** 2]])
        form.append(ardl_row(c, datB[c], b1 + 2 * b2 * xb, math.sqrt(float(rr @ Vb @ rr))))
    dc = max(r["dif_pend_sin_centrar"] for r in form if r["espec"].startswith("FF-a"))
    val.append(f"Cubica: diferencia maxima de las pendientes en los extremos entre la version centrada y sin centrar "
               f": {dc:.2e}")

    si, sib = [], {}
    for m in MEASURES:
        for ver in ("puntual", "codelow", "codehigh"):
            U = {}
            for c in PANEL:
                d = datB[c]
                if np.isnan(d["z_" + m]).any():
                    continue
                zv = d["z_" + m] if ver == "puntual" else std_own(d[f"{ver}_{m}"], SIGN[m])
                zf = rules.zfm[c] if m == "v2x_pubcorr" else True
                for dep, key in DEPS.items():
                    r = g.fm_unit(d[key], d["x"], zv[:, None], q=2, det="ct", z_fm=zf, years=YEARS[1:])
                    r["y0"] = 1960
                    o = quad_row(c, r, f"S-I {m} ({ver})", refA[c],
                                 dict(medida=m, version=ver, dependiente=dep, z_fm=zf, snr=d["snr_" + m]))
                    si.append(o)
                    if ver == "puntual":
                        sib[(m, dep, c)] = o
    for c in PANEL:
        d = datB[c]
        if np.isnan(d["z_v2exthftps"]).any() or np.isnan(d["z_v2excrptps"]).any():
            continue
        z2 = np.column_stack([d["z_v2excrptps"], d["z_v2exthftps"]])
        for dep, key in DEPS.items():
            r = g.fm_unit(d[key], d["x"], z2, q=2, det="ct", z_fm=True, years=YEARS[1:])
            r["y0"] = 1960
            o = quad_row(c, r, "S-I descomposicion A1 + A2", refA[c], dict(medida="v2excrptps + v2exthftps",
                         version="puntual", dependiente=dep, z_fm=True))
            o.update(ct_pu(r, 3))
            si.append(o)
    vg = 0.0
    for c in ("BRB", "DOM", "TTO"):
        sd = float(datB[c]["raw_v2x_pubcorr"][1:64].std(ddof=1))
        o = sib[("v2x_pubcorr", "ln LCF^p", c)]
        vg = max(vg, abs(o["b1"] - float(Arow[c]["b1"])), abs(o["b2"] - float(Arow[c]["b2"])),
                 abs(o["gamma_1"] - float(Arow[c]["gamma"]) * sd))
    val.append(f"V-g S-I, z_v2x_pubcorr en BRB, DOM y TTO (sin correccion del control) frente a A: "
               f"max|dif| {vg:.2e} (b1, b2 y gamma reescalado por la desviacion tipica)")
    if vg > 1e-10:
        raise SystemExit("V-g failed")
    four = ["v2x_pubcorr", "v2excrptps", "v2exthftps", "v2clrspct"]
    lect = []
    for c in PANEL:
        sg, cn, snr, miss = {}, {}, {}, []
        for m in four:
            if (m, "ln LCF^p", c) not in sib:
                miss.append(m)
                continue
            sg[m] = np.sign(sib[(m, "ln LCF^p", c)]["gamma_1"])
            tb, te = abs(sib[(m, "ln BC^tot", c)]["t_gamma_1"]), abs(sib[(m, "ln EF^p,tot", c)]["t_gamma_1"])
            cn[m] = "BC" if tb >= te else "EF"
            snr[m] = datB[c]["snr_" + m]
        out = dict(iso3=c, **{f"signo_{m}": int(sg[m]) if m in sg else "" for m in four},
                   **{f"canal_{m}": cn.get(m, "") for m in four}, **{f"snr_{m}": snr.get(m, np.nan) for m in four},
                   medidas_sin_variacion=" ".join(miss))
        for thr in (1.0, 0.5, 2.0):
            low = bool(miss) or any(snr[m] < thr for m in snr)
            if low or len(set(sg.values())) > 1:
                lab = "debilita"
            elif len(set(cn.values())) > 1:
                lab = "matiza"
            else:
                lab = "confirma"
            out[f"lectura_SNR_{thr}"] = lab
        lect.append(out)
    wg = []
    for c in PANEL:
        d = datB[c]
        ok = ~np.isnan(d["wgi"])
        rr = float(np.corrcoef(-d["wgi"][ok], d["raw_v2x_pubcorr"][ok])[0, 1]) if ok.sum() > 2 else np.nan
        wg.append(dict(iso3=c, anios=int(ok.sum()), corr_wgi_orientado_v2x_pubcorr=rr,
                       lectura="validez convergente, descriptiva (WGI usa V-Dem como fuente)"))

    az, azb = [], []
    for k, (cname, flag) in AZ.items():
        econ = [c for c in PANEL if datB[c][flag].any()]
        yrs_c = YEARS[datB[econ[0]][flag]]
        y0, y1 = int(yrs_c[0]), int(yrs_c[-1])
        sl = window(datB[econ[0]], None, y0, y1)
        T = y1 - y0
        Uz, Us = {}, {}
        for c in econ:
            d = datB[c]
            y, x, z, w = d["lcf"][sl], d["x"][sl], d["z"][sl], d[cname][sl]
            if np.isnan(w).any():
                raise SystemExit(f"A-z {k}: missing control in {c}")
            zf = rules.zfm[c]
            rz = fm_c10(y, x, np.column_stack([z, w]), [zf, True], g.det_matrix(T, "ct"), q=2, years=d["years"][sl][1:])
            rs = g.fm_unit(y, x, z[:, None], q=2, det="ct", z_fm=zf, years=d["years"][sl][1:])
            rz["y0"] = rs["y0"] = y0
            Uz[c], Us[c] = rz, rs
            oz = quad_row(c, rz, f"A-z {k}", refA[c], dict(control=cname, subventana=f"{y0 + 1}-{y1}"))
            os_ = quad_row(c, rs, f"A en {y0 + 1}-{y1}", refA[c])
            oz.update(ct_pu(rz, 3 if zf else 2))
            oz.update(b2_A_sub=os_["b2"], forma_A_sub=os_["forma"], cambia_forma=oz["forma"] != os_["forma"],
                      cambia_signo_b2=bool(np.sign(oz["b2"]) != np.sign(os_["b2"])),
                      nota=("E2: control con componente contable de BC^tot; gamma no se interpreta" if k == "TA" else ""))
            az.append(oz)
        azb += blocks_q(f"A-z {k}", Uz) + blocks_q(f"A en {y0 + 1}-{y1} (comparador de A-z {k})", Us)

    K.write("P2_forma_funcional.csv", form)
    K.write("P2_SI.csv", si)
    K.write("P2_SI_lectura.csv", lect)
    K.write("P2_SI_WGI.csv", wg)
    K.write("P2_Az.csv", az)
    K.write("P2_Az_bloques.csv", azb)
    open(K.OUT / "sensitivity_2_checks.txt", "w", encoding="utf-8", newline="\n").write("\n".join(val) + "\n")
    print("\n".join(val))


if __name__ == "__main__":
    main()
