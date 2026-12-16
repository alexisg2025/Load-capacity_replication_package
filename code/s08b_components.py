"""Specification (4) with ln BC^tot and ln EF^p,tot as dependent variables (Section 4.2): country
and block estimates, additive coherence with the LCF equation and the control coefficient by component
(Section 4.8).

Usage:  python s08b_components.py <package_root>
"""
import math

import numpy as np

import components_core as K

E, g = K.E, K.g
DEPS = {"LCF": "lcf", "BC": "bc", "EF": "efp"}
DEP_NAME = {"LCF": "ln LCF^p", "BC": "ln BC^tot", "EF": "ln EF^p,tot"}
COH = ["b1", "b2", "gamma", "s_xmin", "s_xmax"]
SE_OF = {"b1": "se_b1", "b2": "se_b2", "gamma": "se_gamma", "s_xmin": "se_s_xmin", "s_xmax": "se_s_xmax"}


def estimate(dat, rules):
    units, cres, labs, zones = {}, {}, {}, {}
    for k, key in DEPS.items():
        us, cr, lb, zn = [], {}, [], {}
        for c in K.PANEL:
            r = K.fit_A(dat[c], c, key, rules)
            o = E.country(c, r, rules, "A")
            o = dict(dependiente=DEP_NAME[k], **o)
            l = E.labels(o, rules)
            l = dict(dependiente=DEP_NAME[k], **l)
            v = rules.vfsc.get(("t_gamma", c, o["zona_lm"]))
            l["C10_tamano_condicional_cgamma_V1"] = max(float(v["tam_D1"]), float(v["tam_D2"])) if v else np.nan
            us.append(r)
            cr[c] = o
            lb.append(l)
            zn[c] = o["zona_lm"]
        units[k], cres[k], labs[k], zones[k] = us, cr, lb, zn
    return units, cres, labs, zones


def coherence(cres):
    rows = []
    for c in K.PANEL:
        L, B, F = cres["LCF"][c], cres["BC"][c], cres["EF"][c]
        row = dict(iso3=c, M_LCF=L["M_ancho_banda"], M_BC=B["M_ancho_banda"], M_EF=F["M_ancho_banda"])
        for t in COH:
            dd = L[t] - (B[t] - F[t])
            row[f"D_{t}"] = dd
            row[f"D_{t}_sobre_se"] = dd / L[SE_OF[t]]
        row["giro_LCF_ln"] = L["ln_y_giro"]
        row["giro_BC_ln"] = B["ln_y_giro"]
        row["giro_EF_ln"] = F["ln_y_giro"]
        rows.append(row)
    return rows


def coherence_blocks(brows):
    by = {}
    for r in brows:
        by.setdefault(r["bloque"], {})[r["dependiente"]] = r
    rows = []
    for name, d in by.items():
        L, B, F = d[DEP_NAME["LCF"]], d[DEP_NAME["BC"]], d[DEP_NAME["EF"]]
        row = dict(bloque=name, N=L["N"])
        for t in ("b1", "b2", "gamma", "s_xmin", "s_xmax"):
            dd = L[t] - (B[t] - F[t])
            row[f"D_{t}"] = dd
            se = L.get(SE_OF[t], np.nan)
            row[f"D_{t}_sobre_se"] = dd / se if se else np.nan
        rows.append(row)
    return rows


def exact_check(dat, rules):
    M = {r["iso3"]: int(r["M_LCF"]) for r in K.read_csv(K.TAB / "estimation/M_LCF.csv")}
    worst = 0.0
    for c in K.PANEL:
        rl = K.fit_A(dat[c], c, "lcf", rules, M=M[c])
        rb = K.fit_A(dat[c], c, "bc", rules, M=M[c])
        re = K.fit_A(dat[c], c, "efp", rules, M=M[c])
        worst = max(worst, float(np.max(np.abs(rl["theta"] - (rb["theta"] - re["theta"])))))
    return worst


def main():
    K.check_inputs()
    rules = E.Rules()
    dat = K.load_extract()
    units, cres, labs, zones = estimate(dat, rules)
    val = []
    A = {r["iso3"]: r for r in K.read_csv(K.TAB / "estimation/A_pais.csv")}
    M = {r["iso3"]: r for r in K.read_csv(K.TAB / "estimation/M_LCF.csv")}
    worst, nm = 0.0, 0
    for c in K.PANEL:
        o = cres["LCF"][c]
        for k in ("b1", "b2", "gamma", "se_b1", "se_b2", "cov_b1b2", "se_gamma", "rho_hat", "C_T", "P_u",
                  "s_xmin", "s_xmax", "ln_y_giro"):
            worst = max(worst, abs(o[k] - float(A[c][k])))
        nm += int(o["M_ancho_banda"] != int(M[c]["M_LCF"]) or o["zona_lm"] != int(A[c]["zona_lm"]))
    val.append(f"V-a ecuacion del LCF reestimada con c9_extracto frente a A_pais.csv, 21 paises: "
               f"max|dif| {worst:.2e}; anchos de banda o zonas distintos: {nm}")
    p1 = {r["iso3"]: r for r in K.read_csv(K.TAB / "estimation/income_diagnostics.csv")}
    key_lo, key_hi = "x_min", "x_max"
    dr = max(max(abs(cres["BC"][c]["x_min"] - float(p1[c][key_lo])),
                 abs(cres["BC"][c]["x_max"] - float(p1[c][key_hi]))) for c in K.PANEL)
    val.append(f"V-d rango de ln y (1961-2023) frente a income_diagnostics.csv: max|dif| {dr:.2e}")
    ex = exact_check(dat, rules)
    val.append(f"Coherencia exacta con M comun (M^LCF_i): max|theta_LCF - (theta_BC - theta_EF)| {ex:.2e}")
    brows, qrows = [], []
    for k in ("BC", "EF", "LCF"):
        b, q = E.blocks("A", units[k], cres[k], rules, zones[k])
        brows += [dict(dependiente=DEP_NAME[k], **r) for r in b]
        qrows += [dict(dependiente=DEP_NAME[k], **r) for r in q]
    Ab = {r["bloque"]: r for r in K.read_csv(K.TAB / "estimation/A_bloques.csv")}
    wb = max(abs(r["b2"] - float(Ab[r["bloque"]]["b2"])) + abs(r["se_b2"] - float(Ab[r["bloque"]]["se_b2"]))
             for r in brows if r["dependiente"] == DEP_NAME["LCF"])
    val.append(f"Bloques del LCF recalculados frente a A_bloques.csv: max|dif| (b2 y se) {wb:.2e}")
    coh = coherence(cres)
    cohb = coherence_blocks(brows)
    q3 = []
    for k in ("LCF", "BC", "EF"):
        for c in K.PANEL:
            o = cres[k][c]
            l = next(x for x in labs[k] if x["iso3"] == c)
            q3.append(dict(dependiente=DEP_NAME[k], iso3=c, gamma=o["gamma"], se_gamma=o["se_gamma"],
                           t_gamma=o["t_gamma"], zona=o["zona_lm"], c_gamma_ref=l["C10_c_gamma_ref"],
                           tamano_condicional_cgamma_V1=l["C10_tamano_condicional_cgamma_V1"], nota_SNR=l["C10_nota"],
                           lectura="descriptiva"))
    out = K.OUT9
    K.write(out, "comp_pais.csv", [cres[k][c] for k in ("BC", "EF") for c in K.PANEL])
    K.write(out, "comp_etiquetas.csv", [l for k in ("BC", "EF") for l in labs[k]])
    K.write(out, "comp_bloques.csv", [r for r in brows if r["dependiente"] != DEP_NAME["LCF"]])
    K.write(out, "comp_Q5.csv", [r for r in qrows if r["dependiente"] != DEP_NAME["LCF"]])
    K.write(out, "coherencia_pais.csv", coh)
    K.write(out, "coherencia_bloques.csv", cohb)
    K.write(out, "Q3_A.csv", q3)
    K.write(out, "M_componentes.csv", [dict(iso3=c, M_LCF=cres["LCF"][c]["M_ancho_banda"],
                                            M_BC=cres["BC"][c]["M_ancho_banda"], M_EF=cres["EF"][c]["M_ancho_banda"],
                                            zona_LCF=zones["LCF"][c], zona_BC=zones["BC"][c], zona_EF=zones["EF"][c])
                                       for c in K.PANEL])
    val.append(K.validate_fm_c9(dat, rules))
    with open(out / "components_checks.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("Checks of s08b_components.py\n" + "\n".join(val) + "\n")
    print("\n".join(val))


if __name__ == "__main__":
    main()
