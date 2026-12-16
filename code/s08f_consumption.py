"""Specification (4) with the consumption LCF and its components, 12 economies (u_ac12).

Usage:  python s08f_consumption.py <package_root>
"""
import numpy as np

import components_core as K

E, g = K.E, K.g
DEPS = {"LCFc": ("lcfc", "ln LCF^c"), "EFc": ("efc", "ln EF^c,tot")}
SE_OF = {"b1": "se_b1", "b2": "se_b2", "gamma": "se_gamma", "s_xmin": "se_s_xmin", "s_xmax": "se_s_xmax"}


def main():
    K.check_inputs()
    rules = E.Rules()
    dat = K.load_extract()
    ac = [c for c in K.PANEL if dat[c]["ac"]]
    assert len(ac) == 12 and "ECU" not in ac
    units, cres, labs = {}, {}, []
    for k, (key, name) in DEPS.items():
        us, cr = [], {}
        for c in ac:
            r = K.fit_A(dat[c], c, key, rules)
            o = dict(dependiente=name, **E.country(c, r, rules, "A"))
            l = dict(dependiente=name, **E.labels(o, rules))
            v = rules.vfsc.get(("t_gamma", c, o["zona_lm"]))
            l["C10_tamano_condicional_cgamma_V1"] = max(float(v["tam_D1"]), float(v["tam_D2"])) if v else np.nan
            us.append(r)
            cr[c] = o
            labs.append(l)
        units[k], cres[k] = us, cr
    can_c = [c for c in K.CAN if c in ac]
    resto_c = [c for c in ac if c not in K.CAN + ["CHL", "MEX"]]
    defs = {"CAN-c": can_c, "CHL": ["CHL"], "MEX": ["MEX"], "resto-c": resto_c, "A-c-12": ac}
    comps = {"CAN-c-CHL": ("CAN-c", "CHL"), "CAN-c-MEX": ("CAN-c", "MEX")}
    brows, qrows = [], []
    for k, (key, name) in DEPS.items():
        b, q = K.desc_blocks(units[k], ac, defs, comps, "A-c")
        for r in b:
            mem = r["miembros"].split()
            r["zona_bloque_ref"] = max(cres[k][c]["zona_lm"] for c in mem)
        brows += [dict(dependiente=name, **r) for r in b]
        qrows += [dict(dependiente=name, **r) for r in q]
    comp = {r["iso3"]: r for r in K.read_csv(K.OUT9 / "comp_pais.csv") if r["dependiente"] == "ln BC^tot"}
    coh = []
    for c in ac:
        L, F = cres["LCFc"][c], cres["EFc"][c]
        row = dict(iso3=c, M_LCFc=L["M_ancho_banda"], M_BC=int(comp[c]["M_ancho_banda"]), M_EFc=F["M_ancho_banda"])
        for t in SE_OF:
            dd = L[t] - (float(comp[c][t]) - F[t])
            row[f"D_{t}"] = dd
            row[f"D_{t}_sobre_se"] = dd / L[SE_OF[t]]
        coh.append(row)
    Mc = {r["iso3"]: int(r["M_LCFc"]) for r in K.read_csv(K.OUTD / "M_LCFc.csv")}
    dM = sum(int(cres["LCFc"][c]["M_ancho_banda"] != Mc[c]) for c in ac)
    out = K.OUT9
    K.write(out, "Ac_pais.csv", [cres[k][c] for k in DEPS for c in ac])
    K.write(out, "Ac_etiquetas.csv", labs)
    K.write(out, "Ac_bloques.csv", brows)
    K.write(out, "Ac_Q5.csv", qrows)
    K.write(out, "Ac_coherencia_pais.csv", coh)
    line = (f"A-c: 12 economias ({' '.join(ac)}); M de ln LCF^c igual al de la version de consumo de curvature decomposition "
            f"(M_LCFc.csv) en {12 - dM} de 12")
    with open(out / "consumption_checks.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("Checks of s08f_consumption.py\n" + line + "\n")
    print(line)


if __name__ == "__main__":
    main()
