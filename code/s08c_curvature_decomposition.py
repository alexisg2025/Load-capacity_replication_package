"""Exact decomposition of the estimated curvature (Section 4.2).

(i) Because FM-OLS is linear in the dependent variable for a given bandwidth, estimating (4) for
ln BC, -ln P and -ln EF^pc with the bandwidth of the LCF equation (M_LCF.csv) yields curvature terms
that add up exactly to beta2 of the LCF; contributions, shares and block means.  (ii) Own curves of
ln P, ln EF^pc and of the residual-income term with their own Andrews bandwidth; specification with a
quadratic trend (S-T2); consumption version.  ln P = ln(1000 * nefba_pop_miles).

Usage:  python s08c_curvature_decomposition.py <package_root>
Outputs (results/curvature/): curvature.csv, curvature_blocks.csv, curvature_hypotheses.csv,
        curvature_own.csv, S_T2.csv, curvature_consumption.csv, M_LCFc.csv, curvature_checks.txt
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
import components_core as K

E, g = K.E, K.g
LANDTYPE = [("BC", "bc", +1), ("Pob", "pob", -1), ("EF", "efpc", -1)]
OBJ = ["b1", "b2", "s_xmin", "s_xmax"]
BLOCKS = {"CAN": K.CAN, "CHL": ["CHL"], "MEX": ["MEX"], "CAN6": K.CAN + ["CHL", "MEX"]}
RESTO = [c for c in K.PANEL if c not in K.CAN + ["CHL", "MEX"]]
BLOCKS.update({"resto": RESTO, "ALL21": list(K.PANEL), "resto-14": [c for c in RESTO if c != "HND"],
               "ALC-20": [c for c in K.PANEL if c != "HND"]})


def objs(r, xlo, xhi):
    b = r["theta"]
    return dict(b1=b[0], b2=b[1], s_xmin=b[0] + 2 * b[1] * xlo, s_xmax=b[0] + 2 * b[1] * xhi)


def decomposition(dat, rules, M, Arow, keys=("lcf", "bc", "pob", "efpc"), countries=None):
    rows, worst, worstM, units_lcf = [], 0.0, 0, {}
    for c in (countries or K.PANEL):
        d = dat[c]
        r = {k: K.fit_A(d, c, k, rules, M=M[c]) for k in keys}
        worstM = max(worstM, max(abs(int(r[k]["M"]) - M[c]) for k in keys))
        xs = r[keys[0]]["x"]
        xlo, xhi = float(xs.min()), float(xs.max())
        o = {k: objs(r[k], xlo, xhi) for k in keys}
        lcf, bc, pob, ef = keys
        row = dict(iso3=c, M_LCF=M[c], x_min=xlo, x_max=xhi)
        for t in OBJ:
            tot = o[lcf][t]
            cb, cp, ce = o[bc][t], -o[pob][t], -o[ef][t]
            worst = max(worst, abs(tot - (cb + cp + ce)))
            tt = Arow[c][t]
            row.update({f"{t}_LCF": tot, f"{t}_c_BC": cb, f"{t}_c_Pob": cp, f"{t}_c_EF": ce,
                        f"{t}_t_total": tt,
                        f"{t}_cuota_BC": K.cuota(cb, tot, tt), f"{t}_cuota_Pob": K.cuota(cp, tot, tt),
                        f"{t}_cuota_EF": K.cuota(ce, tot, tt)})
        rows.append(row)
        units_lcf[c] = r[lcf]
    return rows, worst, worstM, units_lcf


def t_totals_from_C8():
    A = {r["iso3"]: r for r in K.read_csv(K.TAB / "estimation/A_pais.csv")}
    return {c: dict(b1=float(A[c]["b1"]) / float(A[c]["se_b1"]), b2=float(A[c]["b2"]) / float(A[c]["se_b2"]),
                    s_xmin=float(A[c]["t_s_xmin"]), s_xmax=float(A[c]["t_s_xmax"])) for c in K.PANEL}, A


def block_means(rows):
    by = {r["iso3"]: r for r in rows}
    out = []
    for name, mem in BLOCKS.items():
        row = dict(bloque=name, N=len(mem), miembros=" ".join(mem), agregacion="media simple (descriptiva)")
        for t in OBJ:
            for part in ("LCF", "c_BC", "c_Pob", "c_EF"):
                row[f"{t}_{part}"] = float(np.mean([by[c][f"{t}_{part}"] for c in mem]))
        out.append(row)
    med = dict(bloque="ALL21 (mediana)", N=21, miembros=" ".join(K.PANEL), agregacion="mediana (H1)")
    for t in OBJ:
        for part in ("LCF", "c_BC", "c_Pob", "c_EF"):
            med[f"{t}_{part}"] = float(np.median([by[c][f"{t}_{part}"] for c in K.PANEL]))
    out.append(med)
    return out


def hypotheses(rows, A, own):
    by = {r["iso3"]: r for r in rows}
    out = []
    can_pos = [c for c in K.CAN if by[c]["b2_c_Pob"] > 0]
    med = float(np.median([by[c]["b2_c_Pob"] for c in K.PANEL]))
    n_can_le = len(K.CAN) - len(can_pos)
    if len(can_pos) >= 3 and med > 0:
        lec = "apoyada"
    elif n_can_le >= 3 and med <= 0:
        lec = "refutada"
    else:
        lec = "mixta"
    out.append(dict(hipotesis="H1", conjunto="BOL COL ECU PER; CHL; MEX; mediana ALC-21",
                    detalle=(f"-b2^Pob > 0 en la CAN: {len(can_pos)} de 4 ({' '.join(can_pos) or 'ninguna'}); "
                             f"CHL {by['CHL']['b2_c_Pob']:+.6f}; MEX {by['MEX']['b2_c_Pob']:+.6f}; "
                             f"mediana ALC-21 {med:+.6f}"), n=4, lectura=lec))
    s2 = [c for c in K.PANEL if float(A[c]["b2"]) > 0 and abs(float(A[c]["b2"]) / float(A[c]["se_b2"])) >= K.Z05]
    if not s2:
        out.append(dict(hipotesis="H2", conjunto="b2^LCF > 0 y |t| >= 1,645", detalle="conjunto vacio",
                        n=0, lectura="no evaluable"))
    else:
        big = [c for c in s2 if by[c]["b2_cuota_Pob"] > 50]
        lec = "apoyada" if len(big) > len(s2) / 2 else ("refutada" if len(s2) - len(big) > len(s2) / 2 else "mixta")
        out.append(dict(hipotesis="H2", conjunto="b2^LCF > 0 y |t| >= 1,645",
                        detalle="; ".join(f"{c} cuota Pob {by[c]['b2_cuota_Pob']:.1f} %" for c in s2),
                        n=len(s2), lectura=lec))
    s3 = [c for c in K.PANEL if A[c]["unidad_cv_viable"] == "True" and A[c]["lm_rechaza_ciZ"] == "True"]
    if not s3:
        out.append(dict(hipotesis="H3", conjunto="L-M rechaza para el LCF con c_iZ", detalle="conjunto vacio",
                        n=0, lectura="no evaluable"))
    else:
        norej = [c for c in s3 if not own[("YR", c)]["lm_rechaza_ciZ"]]
        lec = "apoyada" if len(norej) > len(s3) / 2 else ("refutada" if len(s3) - len(norej) > len(s3) / 2 else "mixta")
        det = "; ".join(f"{c}: Y^R zona Z{own[('YR', c)]['zona_lm']}, c = {own[('YR', c)]['c_iZ']:.3f}, "
                        f"t(xmin) {own[('YR', c)]['t_s_xmin']:+.3f}, t(xmax) {own[('YR', c)]['t_s_xmax']:+.3f}, "
                        f"rechaza {own[('YR', c)]['lm_rechaza_ciZ']}" for c in s3)
        if len(s3) == 1:
            lec += " (caso unico; no es un resultado de panel)"
        out.append(dict(hipotesis="H3", conjunto="L-M rechaza para el LCF con c_iZ", detalle=det,
                        n=len(s3), lectura=lec))
    s4 = [c for c in K.PANEL if float(A[c]["s_xmax"]) > 0]
    top = []
    other = []
    for c in s4:
        cs = {"BC": by[c]["s_xmax_c_BC"], "Pob": by[c]["s_xmax_c_Pob"], "EF": by[c]["s_xmax_c_EF"]}
        mx = max(cs, key=cs.get)
        (top if mx == "Pob" else other).append(f"{c} ({mx})")
    lec = ("apoyada" if len(top) > len(s4) / 2 else ("refutada" if len(other) > len(s4) / 2 else "mixta")) if s4 \
        else "no evaluable"
    out.append(dict(hipotesis="H4", conjunto="s^LCF(x_max) > 0",
                    detalle=f"poblacion mayor contribucion: {len(top)} ({' '.join(top)}); otro: {len(other)} ({' '.join(other)})",
                    n=len(s4), lectura=lec))
    return out


def own_curves(dat, rules):
    rows, labs, own = [], [], {}
    for k, key, name in (("Pob", "pob", "ln Pob"), ("EF", "efpc", "ln EF^pc"), ("YR", "yr", "Y^R")):
        for c in K.PANEL:
            r = K.fit_A(dat[c], c, key, rules)
            o = E.country(c, r, rules, "A")
            o = dict(dependiente=name, **o)
            l = dict(dependiente=name, **E.labels(o, rules))
            rows.append(o)
            labs.append(l)
            own[(k, c)] = o
    return rows, labs, own


def s_t2(dat, rules, A):
    rows = []
    for c in K.PANEL:
        d = dat[c]
        r = K.fm_c9(d["lcf"], d["x"], d["z"][:, None], [rules.zfm[c]], K.det_t2(63), "ct2",
                    years=d["years"][1:])
        b, V = r["theta"], r["V"]
        xs = r["x"]
        xlo, xhi = float(xs.min()), float(xs.max())
        L = E.lm_c(b, V, xlo, xhi, K.Z05)
        fk, flo, fhi = E.fieller_c(b, V, K.Z05)
        tp = -b[0] / (2 * b[1])
        rows.append(dict(espec="S-T2", iso3=c, T=r["T"], det="1, t, t^2", z_fm=rules.zfm[c], M_ancho_banda=int(r["M"]),
                         b1=b[0], b2=b[1], gamma=b[2], se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]),
                         t_b2=b[1] / math.sqrt(V[1, 1]), se_gamma=math.sqrt(V[2, 2]),
                         ln_y_giro=tp, y_giro_usd=math.exp(tp) if abs(tp) < 700 else np.inf,
                         giro_dentro=bool(xlo <= tp <= xhi), pct_anios_bajo_giro=100 * float(np.mean(xs < tp)),
                         s_xmin=L["s_lo"], se_s_xmin=L["se_lo"], t_s_xmin=L["t_lo"],
                         s_xmax=L["s_hi"], se_s_xmax=L["se_hi"], t_s_xmax=L["t_hi"],
                         lm_rechaza_1645_ref=L["reject"], fieller_1645_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi,
                         rho_hat=E.rho_hat(r["up"]),
                         b2_A=float(A[c]["b2"]), cambia_signo_b2=bool(np.sign(b[1]) != np.sign(float(A[c]["b2"]))),
                         s_xmax_A=float(A[c]["s_xmax"]),
                         cambia_signo_s_xmax=bool(np.sign(L["s_hi"]) != np.sign(float(A[c]["s_xmax"]))),
                         lectura="descriptiva"))
    return rows


def consumption(dat, rules):
    ac = [c for c in K.PANEL if dat[c]["ac"]]
    for c in ac:
        dat[c]["efcpc"] = dat[c]["efc"] - dat[c]["pob"]
    Mc, tt = {}, {}
    for c in ac:
        r = K.fit_A(dat[c], c, "lcfc", rules)
        Mc[c] = int(r["M"])
        b, V = r["theta"], r["V"]
        xs = r["x"]
        sl = [E.slope(b, V, float(v)) for v in (xs.min(), xs.max())]
        tt[c] = dict(b1=b[0] / math.sqrt(V[0, 0]), b2=b[1] / math.sqrt(V[1, 1]),
                     s_xmin=sl[0][0] / sl[0][1], s_xmax=sl[1][0] / sl[1][1])
    rows, worst, worstM, _ = decomposition(dat, rules, Mc, tt, keys=("lcfc", "bc", "pob", "efcpc"), countries=ac)
    return rows, worst, worstM, Mc


def main():
    K.check_inputs()
    rules = E.Rules()
    dat = K.load_extract()
    val = []
    v0 = max(float(np.nanmax(np.abs(dat[c]["lcf"] - (dat[c]["bc"] - dat[c]["pob"] - dat[c]["efpc"])))) for c in K.PANEL)
    val.append(f"V0 identidad (1) ln LCF^p = ln BC^tot - ln Pob - ln EF^pc, 1961-2023: max|err| {v0:.2e}")
    M = {r["iso3"]: int(r["M_LCF"]) for r in K.read_csv(K.TAB / "estimation/M_LCF.csv")}
    tt, A = t_totals_from_C8()
    rows, worst, worstM, ul = decomposition(dat, rules, M, tt)
    v1 = 0.0
    for c in K.PANEL:
        b, V = ul[c]["theta"], ul[c]["V"]
        v1 = max(v1, abs(b[0] - float(A[c]["b1"])), abs(b[1] - float(A[c]["b2"])), abs(b[2] - float(A[c]["gamma"])),
                 abs(math.sqrt(V[1, 1]) - float(A[c]["se_b2"])), abs(V[0, 1] - float(A[c]["cov_b1b2"])))
    val.append(f"V1 LCF con M = M^LCF_i frente a A_pais.csv: max|dif| {v1:.2e}")
    val.append(f"V2 (V-CD con los datos) suma exacta de b1, b2, s(x_min) y s(x_max), 21 paises: max|err| {worst:.2e}")
    val.append(f"V3 M^LCF_i usado en las cuatro ecuaciones (max|M - M^LCF_i|): {worstM}")
    blk = block_means(rows)
    own_rows, own_labs, own = own_curves(dat, rules)
    comp = {(r["iso3"]): r for r in K.read_csv(K.OUT9 / "comp_pais.csv") if r["dependiente"] == "ln BC^tot"}
    v5 = 0.0
    for c in K.PANEL:
        r = K.fit_A(dat[c], c, "bc", rules)
        v5 = max(v5, abs(r["theta"][0] - float(comp[c]["b1"])), abs(r["theta"][1] - float(comp[c]["b2"])),
                 abs(math.sqrt(r["V"][1, 1]) - float(comp[c]["se_b2"])))
    val.append(f"V5 curva propia de ln BC^tot frente a comp_pais.csv (paso 6): max|dif| {v5:.2e}")
    hyp = hypotheses(rows, A, own)
    st2 = s_t2(dat, rules, A)
    crow, cworst, cworstM, Mc = consumption(dat, rules)
    val.append(f"Version de consumo, 12 economias: suma exacta max|err| {cworst:.2e}; "
               f"max|M - M^LCFc_i| {cworstM}")
    out = K.OUTD
    K.write(out, "curvature.csv", rows)
    K.write(out, "curvature_blocks.csv", blk)
    K.write(out, "curvature_hypotheses.csv", hyp)
    K.write(out, "curvature_own.csv", own_rows)
    K.write(out, "curvature_own_labels.csv", own_labs)
    K.write(out, "S_T2.csv", st2)
    K.write(out, "curvature_consumption.csv", crow)
    K.write(out, "M_LCFc.csv", [dict(iso3=c, M_LCFc=Mc[c]) for c in Mc])
    with open(out / "curvature_checks.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("Checks of s08c_curvature_decomposition.py\n" + "\n".join(val) + "\n")
    print("\n".join(val))
    for h in hyp:
        print(h["hipotesis"], h["lectura"], "|", h["detalle"])


if __name__ == "__main__":
    main()
