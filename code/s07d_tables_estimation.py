"""Summary tables T2, T3 and T6 from the outputs of s07c_estimation.py.

Usage:  python s07d_tables_estimation.py <package_root>
"""
import csv
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
D = ROOT / "results/estimation"
ROLE = {"BOL": "CAN", "COL": "CAN", "ECU": "CAN", "PER": "CAN", "CHL": "contraste", "MEX": "comparador"}
ORDER = ["BOL", "COL", "ECU", "PER", "CHL", "MEX", "ARG", "BRA", "BRB", "CRI", "DOM", "GTM", "GUY",
         "HND", "HTI", "NIC", "PAN", "PRY", "SUR", "TTO", "URY"]
FIE = {"bounded": "intervalo", "two_rays": "dos semirrectas", "real_line": "recta real", "empty": "vacio"}


def rd(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def n(v, k=4):
    if v in ("", None):
        return ""
    x = float(v)
    if math.isnan(x):
        return ""
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return f"{x:.{k}f}"


def usd(v):
    if v in ("", None):
        return ""
    x = float(v)
    if math.isnan(x):
        return ""
    if math.isinf(x) or x > 1e7:
        return ">1e7" if x > 0 else ""
    return f"{x:.0f}"


def fie_text(kind, lo, hi):
    k = FIE.get(kind, kind)
    if kind == "bounded":
        return k, n(lo, 3), n(hi, 3)
    if kind == "two_rays":
        return k, f"(-inf, {n(lo, 3)}]", f"[{n(hi, 3)}, inf)"
    return k, "", ""


def write(name, rows):
    with open(D / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def t2():
    P = {r["iso3"]: r for r in rd(D / "A_pais.csv")}
    L = {r["iso3"]: r for r in rd(D / "A_etiquetas.csv")}
    rows = []
    for c in ORDER:
        p, l = P[c], L[c]
        fk, flo, fhi = fie_text(p["fieller_tipo"], p["fieller_lo_ln"], p["fieller_hi_ln"])
        rows.append({
            "pais": c, "grupo": ROLE.get(c, "resto"),
            "b1": n(p["b1"], 6), "se_b1": n(p["se_b1"], 6), "b2": n(p["b2"], 6), "se_b2": n(p["se_b2"], 6),
            "gamma": n(p["gamma"], 6), "se_gamma": n(p["se_gamma"], 6),
            "ln_y_giro": n(p["ln_y_giro"], 4), "y_giro_usd": usd(p["y_giro_usd"]),
            "rango_ln_y": f"[{n(p['x_min'], 4)}; {n(p['x_max'], 4)}]",
            "rango_usd": f"[{usd(p['y_min_usd'])}; {usd(p['y_max_usd'])}]", "forma": l["forma"],
            "fieller90_tipo": fk, "fieller90_lo_ln": flo, "fieller90_hi_ln": fhi,
            "s_xmin": n(p["s_xmin"]), "se_s_xmin": n(p["se_s_xmin"]), "t_xmin": n(p["t_s_xmin"], 2),
            "s_xmax": n(p["s_xmax"]), "se_s_xmax": n(p["se_s_xmax"]), "t_xmax": n(p["t_s_xmax"], 2),
            "pct_anios_bajo_giro": n(p["pct_anios_bajo_giro"], 1), "pct_anios_sobre_giro": n(p["pct_anios_sobre_giro"], 1),
            "LM_c_iZ": n(p["c_iZ"], 2), "LM_rechaza_c_iZ": p["lm_rechaza_ciZ"], "LM_rechaza_1645": p["lm_rechaza_1645"],
            "C1_lectura_LM": l["C1_lind_mehlum"], "C2_lectura_Fieller": l["C2_fieller"],
            "C_T": n(p["C_T"]), "C_T_cv95": n(p["C_T_cv95"]), "P_u": n(p["P_u"], 2), "P_u_cv95": n(p["P_u_cv95"], 2),
            "m_tablas": p["m_tablas"], "C3b": l["C3_C3b_cointegracion"],
            "rho_hat": n(p["rho_hat"], 3), "rho_tilde": n(p["rho_tilde"], 3), "zona": "Z" + p["zona_lm"],
            "C7_cobertura_fieller": n(l["c7_cobertura_fieller"], 3), "C7_tamano_LM_1645": n(l["c7_tamano_lm_1645"], 3),
            "C7_potencia_LM_d2_1645": n(l["c7_potencia_lm_d2_1645"], 3),
            "cv_tamano_max": n(l["cv_tamano_max_E"], 3), "cv_potencia_d2": n(l["cv_potencia_d2_rho_bar"], 3),
            "C9_d_hat": n(l["C9_d_hat"], 2), "C9_potencia_tabA2": n(l["C9_potencia_tabA2"], 3),
            "C9_lectura": l["C9_lectura"], "C10_t_gamma": n(p["t_gamma"], 2), "C10": l["C10_gamma"],
            "P3": l["P3"], "P6": l["P6"], "M_LCF": p["M_ancho_banda"], "nota": l["nota_HND"]})
    write("T2.csv", rows)
    return rows


def t3():
    B = rd(D / "A_bloques.csv")
    rows = []
    for b in B:
        fk, flo, fhi = fie_text(b["fieller_1645_tipo"], b["fieller_1645_lo"], b["fieller_1645_hi"])
        if b["fieller_corr_viable"] == "True":
            ck, clo, chi = fie_text(b["fieller_corr_tipo"], b["fieller_corr_lo"], b["fieller_corr_hi"])
        else:
            ck = clo = chi = ""
        rows.append({
            "bloque": b["bloque"], "N": b["N"], "zona": "Z" + b["zona_bloque"],
            "sensibilidad_H_C8_12": "si" if b["sensibilidad_HC8_12"] == "True" else "",
            "b1_medio": n(b["b1"], 6), "se_b1": n(b["se_b1"], 6), "b2_medio": n(b["b2"], 6), "se_b2": n(b["se_b2"], 6),
            "ln_y_giro": n(b["ln_y_giro"], 4), "y_giro_usd": usd(b["y_giro_usd"]),
            "giro_dentro": b["giro_dentro"], "rango_ln_y": f"[{n(b['x_min'], 4)}; {n(b['x_max'], 4)}]",
            "t_xmin": n(b["t_s_xmin"], 2), "t_xmax": n(b["t_s_xmax"], 2),
            "LM_1645_rechaza": b["lm_rechaza_1645"], "LM_c_ref": n(b["c_LM_ref"], 2), "LM_lectura": b["lm_lectura"],
            "fieller_1645_tipo": fk, "fieller_1645_lo": flo, "fieller_1645_hi": fhi,
            "c_F": n(b["c_F"], 2), "fieller_corr_tipo": ck, "fieller_corr_lo": clo, "fieller_corr_hi": chi,
            "fieller_lectura": b["fieller_lectura"],
            "giros_signif_n": b["n_giros_signif"], "giros_signif": b["giros_signif"],
            "media_giros_usd": usd(b["media_giros_usd"]), "mediana_giros_usd": usd(b["mediana_giros_usd"]),
            "autovalor_min_Vbb": f"{float(b['autovalor_min_Vbb']):.3e}", "C5_recalculado": b["recalculado_C5"]})
    for q in rd(D / "A_Q5.csv"):
        rows.append({"bloque": "Q5 " + q["comparacion"], "zona": "Z" + q["zona"],
                     "b1_medio": n(q["d_b1"], 6), "se_b1": n(q["se_d_b1"], 6), "b2_medio": n(q["d_b2"], 6),
                     "se_b2": n(q["se_d_b2"], 6),
                     "LM_lectura": f"Wald {n(q['wald'], 2)}; p chi2(2) {n(q['p_chi2_2'], 4)}; c_W ref {n(q['c_W_ref'], 2)}",
                     "fieller_lectura": q["lectura"], "autovalor_min_Vbb": f"{float(q['autovalor_min']):.3e}"})
    keys = list(rows[0])
    write("T3.csv", [{k: r.get(k, "") for k in keys} for r in rows])


def t6():
    P = rd(D / "A_pais.csv") + rd(D / "sens_pais.csv")
    B = rd(D / "A_bloques.csv") + rd(D / "sens_bloques.csv")
    Q = rd(D / "A_Q5.csv") + rd(D / "sens_Q5.csv")
    rows = []
    units = ORDER + ["CAN", "CHL*", "MEX*", "CAN6", "resto", "ALL21", "resto-14", "ALC-20"]
    for u in units:
        for spec in ("A", "S-V4", "S-D1"):
            if u in ORDER:
                p = next(r for r in P if r["iso3"] == u and r["espec"] == spec)
                kind, lo, hi = p["fieller_tipo"], p["fieller_lo_ln"], p["fieller_hi_ln"]
                extra = dict(C_T=n(p["C_T"]), C_T_rechaza=p["C_T_rechaza"], P_u=n(p["P_u"], 2),
                             P_u_rechaza=p["P_u_rechaza"], rho_hat=n(p["rho_hat"], 3), M=p["M_ancho_banda"])
                lab = "pais"
            else:
                name = u.rstrip("*")
                p = next(r for r in B if r["bloque"] == name and r["espec"] == spec)
                kind, lo, hi = p["fieller_1645_tipo"], p["fieller_1645_lo"], p["fieller_1645_hi"]
                extra = dict(C_T="", C_T_rechaza="", P_u="", P_u_rechaza="", rho_hat="", M="")
                lab = "bloque" if not u.endswith("*") else "bloque (N = 1, covarianza robusta)"
            fk, flo, fhi = fie_text(kind, lo, hi)
            rows.append(dict(unidad=u.rstrip("*"), tipo=lab, espec=spec, T=p.get("T", ""), b1=n(p["b1"], 6), b2=n(p["b2"], 6),
                             ln_y_giro=n(p["ln_y_giro"], 4), y_giro_usd=usd(p["y_giro_usd"]),
                             giro_dentro=p["giro_dentro"], t_xmin=n(p["t_s_xmin"], 2), t_xmax=n(p["t_s_xmax"], 2),
                             LM_1645_rechaza=p["lm_rechaza_1645"], fieller90_1645=fk, fieller_lo=flo, fieller_hi=fhi,
                             **extra))
    for q in Q:
        rows.append(dict(unidad="Q5 " + q["comparacion"], tipo="comparacion", espec=q["espec"], b1=n(q["d_b1"], 6),
                         b2=n(q["d_b2"], 6), ln_y_giro=f"Wald {n(q['wald'], 2)}", y_giro_usd=f"p {n(q['p_chi2_2'], 4)}"))
    keys = list(rows[0])
    write("T6.csv", [{k: r.get(k, "") for k in keys} for r in rows])


if __name__ == "__main__":
    t2()
    t3()
    t6()
    print("T2.csv, T3.csv y T6.csv escritas")
