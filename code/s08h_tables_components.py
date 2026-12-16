"""Summary tables T4, T4_bloques, T5, T_Ac, T_B and curvature.xlsx.

Usage:  python s08h_tables_components.py <package_root>
"""
import csv
import sys
from pathlib import Path

import openpyxl

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
import s07d_tables_estimation as T8

D9 = ROOT / "results/components"
DD = ROOT / "results/curvature"
n, usd, fie_text = T8.n, T8.usd, T8.fie_text
ORDER, ROLE = T8.ORDER, T8.ROLE


def rd(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(folder, name, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(folder / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def country_row(p, l):
    fk, flo, fhi = fie_text(p["fieller_tipo"], p["fieller_lo_ln"], p["fieller_hi_ln"])
    c = p["iso3"]
    return {
        "dependiente": p["dependiente"], "pais": c, "grupo": ROLE.get(c, "resto"),
        "b1": n(p["b1"], 6), "se_b1": n(p["se_b1"], 6), "b2": n(p["b2"], 6), "se_b2": n(p["se_b2"], 6),
        "gamma": n(p["gamma"], 6), "se_gamma": n(p["se_gamma"], 6),
        "ln_y_giro": n(p["ln_y_giro"], 4), "y_giro_usd": usd(p["y_giro_usd"]),
        "rango_ln_y": f"[{n(p['x_min'], 4)}; {n(p['x_max'], 4)}]", "forma": l["forma"],
        "fieller90_tipo": fk, "fieller90_lo_ln": flo, "fieller90_hi_ln": fhi,
        "s_xmin": n(p["s_xmin"]), "se_s_xmin": n(p["se_s_xmin"]), "t_xmin": n(p["t_s_xmin"], 2),
        "s_xmax": n(p["s_xmax"]), "se_s_xmax": n(p["se_s_xmax"]), "t_xmax": n(p["t_s_xmax"], 2),
        "pct_anios_bajo_giro": n(p["pct_anios_bajo_giro"], 1), "pct_anios_sobre_giro": n(p["pct_anios_sobre_giro"], 1),
        "zona_propia": "Z" + p["zona_lm"], "rho_hat": n(p["rho_hat"], 3), "rho_tilde": n(p["rho_tilde"], 3),
        "LM_c_iZ": n(p["c_iZ"], 2), "LM_rechaza_c_iZ": p["lm_rechaza_ciZ"], "LM_rechaza_1645": p["lm_rechaza_1645"],
        "C1_lectura_LM": l["C1_lind_mehlum"], "C2_lectura_Fieller": l["C2_fieller"],
        "C_T": n(p["C_T"]), "C_T_cv95": n(p["C_T_cv95"]), "P_u": n(p["P_u"], 2), "P_u_cv95": n(p["P_u_cv95"], 2),
        "m_tablas": p["m_tablas"], "C3b": l["C3_C3b_cointegracion"],
        "C7_cobertura_fieller": n(l["c7_cobertura_fieller"], 3), "C7_tamano_LM_1645": n(l["c7_tamano_lm_1645"], 3),
        "cv_tamano_max": n(l["cv_tamano_max_E"], 3), "cv_potencia_d2": n(l["cv_potencia_d2_rho_bar"], 3),
        "C9_d_hat": n(l["C9_d_hat"], 2), "C9_potencia_tabA2": n(l["C9_potencia_tabA2"], 3), "C9_lectura": l["C9_lectura"],
        "P3": l["P3"], "P6": l["P6"], "M": p["M_ancho_banda"], "nota": l["nota_HND"]}


def t4():
    P = rd(D9 / "comp_pais.csv")
    L = {(r["dependiente"], r["iso3"]): r for r in rd(D9 / "comp_etiquetas.csv")}
    C = {r["iso3"]: r for r in rd(D9 / "coherencia_pais.csv")}
    rows = []
    for dep in ("ln BC^tot", "ln EF^p,tot"):
        for c in ORDER:
            p = next(r for r in P if r["dependiente"] == dep and r["iso3"] == c)
            rows.append(country_row(p, L[(dep, c)]))
    for c in ORDER:
        k = C[c]
        rows.append({"dependiente": "discrepancia aditiva D = LCF - (BC - EF), anchos de banda propios", "pais": c,
                     "grupo": ROLE.get(c, "resto"), "b1": n(k["D_b1"], 6), "b2": n(k["D_b2"], 6),
                     "gamma": n(k["D_gamma"], 6), "s_xmin": n(k["D_s_xmin"]), "s_xmax": n(k["D_s_xmax"]),
                     "se_b1": f"D/se {n(k['D_b1_sobre_se'], 2)}", "se_b2": f"D/se {n(k['D_b2_sobre_se'], 2)}",
                     "se_gamma": f"D/se {n(k['D_gamma_sobre_se'], 2)}", "t_xmin": n(k["D_s_xmin_sobre_se"], 2),
                     "t_xmax": n(k["D_s_xmax_sobre_se"], 2),
                     "M": f"M_LCF {k['M_LCF']}; M_BC {k['M_BC']}; M_EF {k['M_EF']}"})
    write(D9, "T4.csv", rows)
    B = rd(D9 / "comp_bloques.csv")
    CB = {r["bloque"]: r for r in rd(D9 / "coherencia_bloques.csv")}
    brows = []
    for b in B:
        fk, flo, fhi = fie_text(b["fieller_1645_tipo"], b["fieller_1645_lo"], b["fieller_1645_hi"])
        ck, clo, chi = fie_text(b["fieller_corr_tipo"], b["fieller_corr_lo"], b["fieller_corr_hi"]) \
            if b["fieller_corr_viable"] == "True" else ("", "", "")
        brows.append({
            "dependiente": b["dependiente"], "bloque": b["bloque"], "N": b["N"], "zona": "Z" + b["zona_bloque"],
            "sensibilidad_H_C8_12": "si" if b["sensibilidad_HC8_12"] == "True" else "",
            "b1_medio": n(b["b1"], 6), "se_b1": n(b["se_b1"], 6), "b2_medio": n(b["b2"], 6), "se_b2": n(b["se_b2"], 6),
            "gamma_medio": n(b["gamma"], 6), "ln_y_giro": n(b["ln_y_giro"], 4), "y_giro_usd": usd(b["y_giro_usd"]),
            "giro_dentro": b["giro_dentro"], "rango_ln_y": f"[{n(b['x_min'], 4)}; {n(b['x_max'], 4)}]",
            "t_xmin": n(b["t_s_xmin"], 2), "t_xmax": n(b["t_s_xmax"], 2), "LM_1645_rechaza": b["lm_rechaza_1645"],
            "LM_c_ref": n(b["c_LM_ref"], 2), "LM_lectura": b["lm_lectura"],
            "fieller_1645_tipo": fk, "fieller_1645_lo": flo, "fieller_1645_hi": fhi, "c_F": n(b["c_F"], 2),
            "fieller_corr_tipo": ck, "fieller_corr_lo": clo, "fieller_corr_hi": chi,
            "fieller_lectura": b["fieller_lectura"], "autovalor_min_Vbb": f"{float(b['autovalor_min_Vbb']):.3e}",
            "C5_recalculado": b["recalculado_C5"]})
    for q in rd(D9 / "comp_Q5.csv"):
        brows.append({"dependiente": q["dependiente"], "bloque": "Q5 " + q["comparacion"], "zona": "Z" + q["zona"],
                      "b1_medio": n(q["d_b1"], 6), "se_b1": n(q["se_d_b1"], 6), "b2_medio": n(q["d_b2"], 6),
                      "se_b2": n(q["se_d_b2"], 6),
                      "LM_lectura": f"Wald {n(q['wald'], 2)}; p chi2(2) {n(q['p_chi2_2'], 4)}; c_W ref {n(q['c_W_ref'], 2)}",
                      "fieller_lectura": q["lectura"]})
    for name, k in CB.items():
        brows.append({"dependiente": "discrepancia aditiva (bloque)", "bloque": name, "N": k["N"],
                      "b1_medio": n(k["D_b1"], 6), "b2_medio": n(k["D_b2"], 6), "gamma_medio": n(k["D_gamma"], 6),
                      "se_b2": f"D/se {n(k['D_b2_sobre_se'], 2)}", "t_xmin": n(k["D_s_xmin_sobre_se"], 2),
                      "t_xmax": n(k["D_s_xmax_sobre_se"], 2)})
    write(D9, "T4_bloques.csv", brows)


def t5():
    rows = []
    for q in rd(D9 / "Q3_A.csv"):
        c = q["iso3"]
        rows.append({"espec": "A (1961-2023)", "control": "v2x_pubcorr", "dependiente": q["dependiente"], "pais": c,
                     "grupo": ROLE.get(c, "resto"), "gamma": n(q["gamma"], 6), "se": n(q["se_gamma"], 6),
                     "t": n(q["t_gamma"], 2), "zona": "Z" + q["zona"], "c_gamma_ref": n(q["c_gamma_ref"], 2),
                     "tamano_condicional_cgamma_V1": n(q["tamano_condicional_cgamma_V1"], 3),
                     "nota": q["nota_SNR"], "lectura": q["lectura"]})
    B = rd(D9 / "B_pais.csv")
    for p in B:
        c = p["iso3"]
        for ctl, key in (("v2x_pubcorr", "pubcorr"), ("logit_se_mod", "logit")):
            rows.append({"espec": "B (1992-2023)", "control": ctl, "dependiente": p["dependiente"], "pais": c,
                         "grupo": ROLE.get(c, "resto"), "gamma": n(p[f"gamma_{key}"], 6), "se": n(p[f"se_gamma_{key}"], 6),
                         "t": n(p[f"t_gamma_{key}"], 2), "zona": "sin zona",
                         "nota": "C-4: tamano del t de gamma 22 % con rho = 0 (T = 33)", "lectura": "descriptiva (C-4)"})
    write(D9, "T5.csv", rows)


def t_ac_b():
    P = rd(D9 / "Ac_pais.csv")
    L = {(r["dependiente"], r["iso3"]): r for r in rd(D9 / "Ac_etiquetas.csv")}
    write(D9, "T_Ac.csv", [country_row(p, L[(p["dependiente"], p["iso3"])]) for p in P])
    rows = []
    for p in rd(D9 / "B_pais.csv"):
        fk, flo, fhi = fie_text(p["fieller_tipo"], p["fieller_lo_ln"], p["fieller_hi_ln"])
        rows.append({
            "dependiente": p["dependiente"], "pais": p["iso3"], "T": p["T"], "anios": p["anios"],
            "b1": n(p["b1"], 6), "se_b1": n(p["se_b1"], 6), "b2": n(p["b2"], 6), "se_b2": n(p["se_b2"], 6),
            "gamma_pubcorr": n(p["gamma_pubcorr"], 6), "gamma_logit": n(p["gamma_logit"], 6),
            "ln_y_giro": n(p["ln_y_giro"], 4), "y_giro_usd": usd(p["y_giro_usd"]),
            "rango_ln_y": f"[{n(p['x_min'], 4)}; {n(p['x_max'], 4)}]", "forma": p["forma"],
            "fieller90_t_tipo": fk, "fieller90_lo_ln": flo, "fieller90_hi_ln": fhi,
            "t_xmin": n(p["t_s_xmin"], 2), "t_xmax": n(p["t_s_xmax"], 2),
            "pct_anios_bajo_giro": n(p["pct_anios_bajo_giro"], 1),
            "t_crit": n(p["t_crit"], 4), "LM_rechaza_t": p["lm_rechaza_tcrit"], "LM_rechaza_1645_ref": p["lm_rechaza_1645_ref"],
            "c_iZ_A_ref": n(p["c_iZ_A_ref"], 2), "LM_rechaza_c_iZ_A_ref": p["lm_rechaza_ciZ_A_ref"],
            "C_T": n(p["C_T"]), "C_T_cv95": n(p["C_T_cv95"]), "P_u": n(p["P_u"], 2), "P_u_cv95": n(p["P_u_cv95"], 2),
            "m_tablas": p["m_tablas"], "C3b": p["C3_C3b"], "rho_hat": n(p["rho_hat"], 3),
            "C9_d_hat": n(p["C9_d_hat"], 2), "C9_potencia_cota_superior": n(p["C9_potencia_cota_superior"], 3),
            "C9_lectura": p["C9_lectura"], "M": p["M_ancho_banda"], "lectura": p["lectura"]})
    write(D9, "T_B.csv", rows)


def xlsx():
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name in ("curvature", "curvature_blocks", "curvature_hypotheses", "curvature_own", "S_T2", "curvature_consumption"):
        ws = wb.create_sheet(name)
        with open(DD / f"{name}.csv", encoding="utf-8", newline="") as f:
            for i, row in enumerate(csv.reader(f)):
                out = []
                for v in row:
                    try:
                        out.append(float(v) if i > 0 and v not in ("True", "False") else v)
                    except ValueError:
                        out.append(v)
                ws.append(out)
    wb.properties.creator = "LCF-CAN"
    wb.properties.lastModifiedBy = "LCF-CAN"
    import datetime
    fixed = datetime.datetime(2026, 11, 15)
    wb.properties.created = fixed
    wb.properties.modified = fixed
    tmp = DD / "curvature.tmp.xlsx"
    wb.save(tmp)
    import zipfile
    with zipfile.ZipFile(tmp) as zin, zipfile.ZipFile(DD / "curvature.xlsx", "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            info = zipfile.ZipInfo(item.filename, date_time=(2026, 11, 15, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            data = zin.read(item.filename)
            if item.filename == "docProps/core.xml":
                import re
                data = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*", rb"\g<1>2026-11-15T00:00:00Z", data)
            zout.writestr(info, data)
    tmp.unlink()


if __name__ == "__main__":
    t4()
    t5()
    t_ac_b()
    xlsx()
    print("T4.csv, T4_bloques.csv, T5.csv, T_Ac.csv, T_B.csv y curvature.xlsx escritas")
