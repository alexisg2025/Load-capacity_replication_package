"""Secondary specification with self-employment (logit of the modelled share) as a proxy for
informality, 10 economies, 1992-2023 (T = 32); Lind-Mehlum and Fieller with t_0.95(T - k), descriptive.

Usage:  python s08g_self_employment.py <package_root>
"""
import math

import numpy as np
from scipy import stats

import components_core as K

E, g = K.E, K.g
DEPS = {"LCF": ("lcf", "ln LCF^p"), "BC": ("bc", "ln BC^tot"), "EF": ("efp", "ln EF^p,tot")}
Y0, Y1 = 1991, 2023
NK = 6
SE_OF = {"b1": "se_b1", "b2": "se_b2", "gamma_pubcorr": "se_gamma_pubcorr", "gamma_logit": "se_gamma_logit",
         "s_xmin": "se_s_xmin", "s_xmax": "se_s_xmax"}


def fit_B(d, zfm_pc):
    i0, i1 = int(np.nonzero(d["years"] == Y0)[0][0]), int(np.nonzero(d["years"] == Y1)[0][0]) + 1
    sl = slice(i0, i1)
    Z = np.column_stack([d["z"][sl], d["logit"][sl]])
    assert not np.isnan(Z).any() and not np.isnan(d["x"][sl]).any()
    T = i1 - i0 - 1
    return lambda y: K.fm_c9(y[sl], d["x"][sl], Z, [zfm_pc, True], g.det_matrix(T, "ct"), "ct",
                             years=d["years"][i0 + 1:i1])


def power_ub(a2, c, dhat):
    col = f"{c}:lm_rej_tdf" if f"{c}:lm_rej_tdf" in a2[0] else "CORE6:lm_rej_tdf"
    rows = [r for r in a2 if r["T"] == "33" and r["curve"] == "i" and r["kz"] == "0" and r["det"] == "ct"
            and float(r["rho1"]) == 0.0]
    dg = sorted({float(r["d"]) for r in rows})
    P = [float(next(r[col] for r in rows if float(r["d"]) == d)) for d in dg]
    return float(np.interp(min(max(dhat, dg[0]), dg[-1]), dg, P)), col.split(":")[0]


def country_B(c, r, rules, refA, tcrit, a2):
    b, V = r["theta"], r["V"]
    xs = r["x"]
    xlo, xhi = float(xs.min()), float(xs.max())
    tp = -b[0] / (2 * b[1])
    L = E.lm_c(b, V, xlo, xhi, tcrit)
    L16 = E.lm_c(b, V, xlo, xhi, K.Z05)
    LA = E.lm_c(b, V, xlo, xhi, refA["c_iZ"])
    fk, flo, fhi = E.fieller_c(b, V, tcrit)
    nfm = sum(r["zfm_vec"])
    m = 1 + nfm
    ct = float(g.ct_stat(r))
    pu = float(g.pu_stat(r))
    rh = E.rho_hat(r["up"])
    se = E.sig_eps(r["up"], rh)
    dhat = b[1] * (xhi - xlo) ** 2 / (4 * se)
    o = dict(
        espec="B", iso3=c, T=r["T"], anios=f"{Y0 + 1}-{Y1}", det="ct", z_fm_pubcorr=r["zfm_vec"][0],
        z_fm_logit=r["zfm_vec"][1], M_ancho_banda=int(r["M"]),
        b1=b[0], b2=b[1], gamma_pubcorr=b[2], gamma_logit=b[3],
        se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]), cov_b1b2=V[0, 1],
        se_gamma_pubcorr=math.sqrt(V[2, 2]), se_gamma_logit=math.sqrt(V[3, 3]),
        t_gamma_pubcorr=b[2] / math.sqrt(V[2, 2]), t_gamma_logit=b[3] / math.sqrt(V[3, 3]),
        x_min=xlo, x_max=xhi, R=xhi - xlo, ln_y_giro=tp, y_giro_usd=math.exp(tp) if abs(tp) < 700 else np.inf,
        giro_dentro=bool(xlo <= tp <= xhi), pct_anios_bajo_giro=100 * float(np.mean(xs < tp)),
        pct_anios_sobre_giro=100 * float(np.mean(xs > tp)),
        s_xmin=L["s_lo"], se_s_xmin=L["se_lo"], t_s_xmin=L["t_lo"],
        s_xmax=L["s_hi"], se_s_xmax=L["se_hi"], t_s_xmax=L["t_hi"],
        lm_estadistico=L["stat"], t_crit=tcrit, gl=r["T"] - NK, lm_rechaza_tcrit=L["reject"],
        lm_rechaza_1645_ref=L16["reject"], zona_A_ref=refA["zona"], c_iZ_A_ref=refA["c_iZ"],
        lm_rechaza_ciZ_A_ref=LA["reject"],
        fieller_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi, fieller_valor_critico=tcrit,
        rho_hat=rh, sigma_eps=se, zona="sin zona",
        C_T=ct, C_T_cv95=g.CT_CV[("ct", m)][0.95], C_T_cv99=g.CT_CV[("ct", m)][0.99],
        P_u=pu, P_u_cv95=g.PU_CV[("ct", m)][0.95], m_tablas=m)
    o["C_T_rechaza"] = bool(ct > o["C_T_cv95"])
    o["P_u_rechaza"] = bool(pu > o["P_u_cv95"])
    o["C3_C3b"] = "no sustentada" if o["C_T_rechaza"] else ("sustentada" if o["P_u_rechaza"] else "no concluyente")
    o["forma"] = ("sin minimo (curvatura no convexa)" if b[1] <= 0 else
                  "U con giro dentro del rango" if o["giro_dentro"] else "P-1: U no identificable dentro de la muestra")
    o["P2"] = "Fieller no acotado" if fk != "bounded" else ""
    o["C9_d_hat"] = dhat
    if b[1] > 0 and not L["reject"]:
        pw, src = power_ub(a2, c, dhat)
        o["C9_potencia_cota_superior"] = pw
        o["C9_columna"] = src
        o["C9_lectura"] = "no informativo" if pw < 0.5 else "cota superior >= 0,5 (sin control ni persistencia)"
    else:
        o["C9_potencia_cota_superior"] = np.nan
        o["C9_columna"] = ""
        o["C9_lectura"] = "no aplica" + (" (curvatura no convexa)" if b[1] <= 0 else " (rechaza)")
    o["lectura"] = "descriptiva (C-4: tamano del t de gamma 22 % y de L-M 14,6-15,4 % con T = 33)"
    return o


def main():
    K.check_inputs()
    rules = E.Rules()
    dat = K.load_extract()
    b10 = [c for c in K.PANEL if dat[c]["b10"]]
    assert b10 == ["BOL", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "PAN", "TTO", "URY"]
    A = {r["iso3"]: r for r in K.read_csv(K.TAB / "estimation/A_pais.csv")}
    comp = {(r["dependiente"], r["iso3"]): r for r in K.read_csv(K.OUT9 / "comp_pais.csv")}
    a2 = rules.a2
    units, cres = {}, {}
    T = Y1 - Y0
    tcrit = float(stats.t.ppf(0.95, T - NK))
    for k, (key, name) in DEPS.items():
        us, cr = [], {}
        for c in b10:
            f = fit_B(dat[c], rules.zfm[c])
            r = f(dat[c][key])
            src = A[c] if k == "LCF" else comp[(name, c)]
            refA = dict(zona=int(src["zona_lm"]), c_iZ=float(src["c_iZ"]))
            o = dict(dependiente=name, **country_B(c, r, rules, refA, tcrit, a2))
            us.append(r)
            cr[c] = o
        units[k], cres[k] = us, cr
    can_b = [c for c in K.CAN if c in b10]
    resto_b = [c for c in b10 if c not in K.CAN + ["CHL", "MEX"]]
    defs = {"CAN-B": can_b, "CHL": ["CHL"], "resto-B": resto_b, "B-10": b10}
    comps = {"CAN-B-CHL": ("CAN-B", "CHL")}
    brows, qrows = [], []
    for k, (key, name) in DEPS.items():
        b, q = K.desc_blocks(units[k], b10, defs, comps, "B", crit=tcrit, crit_name=f"t_0,95({T - NK})")
        brows += [dict(dependiente=name, **r) for r in b]
        qrows += [dict(dependiente=name, **r) for r in q]
    coh = []
    for c in b10:
        L, B, F = cres["LCF"][c], cres["BC"][c], cres["EF"][c]
        row = dict(iso3=c, M_LCF=L["M_ancho_banda"], M_BC=B["M_ancho_banda"], M_EF=F["M_ancho_banda"])
        for t in SE_OF:
            dd = L[t] - (B[t] - F[t])
            row[f"D_{t}"] = dd
            row[f"D_{t}_sobre_se"] = dd / L[SE_OF[t]]
        coh.append(row)
    cohb = []
    by = {}
    for r in brows:
        by.setdefault(r["bloque"], {})[r["dependiente"]] = r
    for nme, d in by.items():
        L, B, F = d["ln LCF^p"], d["ln BC^tot"], d["ln EF^p,tot"]
        row = dict(bloque=nme, N=L["N"])
        for t, st in (("b1", "se_b1"), ("b2", "se_b2"), ("gamma1", "se_gamma1"), ("gamma2", "se_gamma2"),
                      ("s_xmin", "se_s_xmin"), ("s_xmax", "se_s_xmax")):
            dd = L[t] - (B[t] - F[t])
            row[f"D_{t}"] = dd
            row[f"D_{t}_sobre_se"] = dd / L[st]
        cohb.append(row)
    out = K.OUT9
    K.write(out, "B_pais.csv", [cres[k][c] for k in DEPS for c in b10])
    K.write(out, "B_bloques.csv", brows)
    K.write(out, "B_Q5.csv", qrows)
    K.write(out, "B_coherencia_pais.csv", coh)
    K.write(out, "B_coherencia_bloques.csv", cohb)
    line = (f"B: 10 economias ({' '.join(b10)}), {Y0 + 1}-{Y1} (T = {T}), t_0,95({T - NK}) = {tcrit:.6f}; "
            f"m de las tablas de Wagner: " + ", ".join(f"{c} {cres['LCF'][c]['m_tablas']}" for c in b10))
    with open(out / "self_employment_checks.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("Log of s08g_self_employment.py\n" + line + "\n")
    print(line)


if __name__ == "__main__":
    main()
