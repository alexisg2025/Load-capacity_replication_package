"""Sensitivity tables TA0 to TA7 (CSV and TA.xlsx) from the outputs of s09c and s09d.

Usage:  python s09e_tables_sensitivity.py <package_root>
"""
import csv
import datetime as dt
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
T10 = ROOT / "results/sensitivity"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
SIX = ["BOL", "COL", "ECU", "PER", "CHL", "MEX"]
SPEC_ORDER = ["A", "S-V1", "S-V2", "S-V3", "S-M3", "S-M4", "S-R1", "S-C1", "S-C2", "R-Y1", "R-Y2", "R-Y3",
              "R-Y3b", "S-K1", "S-K2"]


def rd(name, folder=T10):
    with open(folder / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def f6(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return v
    return "" if x != x else f"{x:.6f}"


def f2(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return v
    return "" if x != x else f"{x:.2f}"


def write(name, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(T10 / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return keys


def main():
    P1 = rd("P1_pais.csv")
    A = rd("A_pais.csv", ROOT / "results/estimation")
    cons = rd("P1_conservacion.csv")
    tabs = {}

    t0 = []
    for s in SPEC_ORDER[1:]:
        rr = [c for c in cons if c["espec"] == s and not c["iso3"].startswith("bloque")]
        pp = [r for r in P1 if r["espec"] == s]
        if not rr:
            continue
        c3 = Counter(r["C3_C3b"] for r in pp)
        t0.append(dict(especificacion=s, T=pp[0]["T"], economias=len(rr),
                       conservan_lectura_A=sum(c["conserva"] == "True" for c in rr),
                       misma_forma=sum(c["misma_forma"] == "True" for c in rr),
                       mismo_signo_b2=sum(c["mismo_signo_b2"] == "True" for c in rr),
                       nucleo_contraste_comparador_que_no_conservan=" ".join(
                           c["iso3"] for c in rr if c["iso3"] in SIX and c["conserva"] != "True"),
                       lm_rechaza_c_principal=" ".join(r["iso3"] for r in pp if r["lm_rechaza_c_principal"] == "True"),
                       lm_rechaza_ciZ_A_ref=" ".join(r["iso3"] for r in pp if r["lm_rechaza_ciZ_A_ref"] == "True"),
                       C3b_sustentada=c3.get("sustentada", 0), C3b_no_concluyente=c3.get("no concluyente", 0),
                       C3b_no_sustentada=c3.get("no sustentada", 0)))
    tabs["TA0_conservacion"] = t0

    t1 = []
    for a in A:
        b2 = float(a["b2"])
        fm = "sin minimo" if b2 <= 0 else ("U con giro dentro" if a["giro_dentro"] == "True" else "P-1")
        t1.append(dict(especificacion="A", iso3=a["iso3"], T=a["T"], forma=fm, b1=f6(a["b1"]), b2=f6(a["b2"]),
                       ln_y_giro=f6(a["ln_y_giro"]), t_s_xmin=f2(a["t_s_xmin"]), t_s_xmax=f2(a["t_s_xmax"]),
                       c_principal="c_iZ", lm_rechaza_c_principal=a["lm_rechaza_ciZ"],
                       lm_rechaza_1645=a["lm_rechaza_1645"], fieller=a["fieller_tipo"], C3b=""))
    for s in SPEC_ORDER[1:]:
        for r in P1:
            if r["espec"] == s:
                t1.append(dict(especificacion=s, iso3=r["iso3"], T=r["T"], forma=r["forma"], b1=f6(r["b1"]),
                               b2=f6(r["b2"]), ln_y_giro=f6(r["ln_y_giro"]), t_s_xmin=f2(r["t_s_xmin"]),
                               t_s_xmax=f2(r["t_s_xmax"]), c_principal=r["c_principal_tipo"],
                               lm_rechaza_c_principal=r["lm_rechaza_c_principal"], lm_rechaza_1645=r["lm_rechaza_1645"],
                               lm_rechaza_ciZ_A_ref=r["lm_rechaza_ciZ_A_ref"], fieller=r["fieller_tipo"],
                               C3b=r["C3_C3b"]))
    tabs["TA1_pais"] = t1

    t2 = [dict(especificacion=r["espec"], bloque=r["bloque"], N=r["N"], forma=r["forma"], b1=f6(r["b1"]),
               b2=f6(r["b2"]), ln_y_giro=f6(r["ln_y_giro"]), t_s_xmin=f2(r["t_s_xmin"]), t_s_xmax=f2(r["t_s_xmax"]),
               c_principal=r["c_principal_tipo"], lm_rechaza_c_principal=r["lm_rechaza_c_principal"],
               fieller=r["fieller_tipo"], c_F_A_ref=f2(r["c_F_A_ref"]), fieller_cF_A_ref=r["fieller_cF_A_ref_tipo"])
          for r in rd("P1_bloques.csv")]
    t2 += [dict(especificacion=r["espec"], bloque="Q5 " + r["comparacion"], wald=f2(r["wald"]),
                c_W_A_ref=f2(r["c_W_A_ref"]), lectura=r["lectura"]) for r in rd("P1_Q5.csv")]
    tabs["TA2_bloques"] = t2

    tabs["TA3_SR2"] = [dict(especificacion=r["espec"], iso3=r["iso3"], estadistico=f2(r["estadistico"]),
                            valor_critico=r["cv_muestra_finita_95"], rechaza=r["rechaza"],
                            anio_primera_senal=r["anio_primera_senal"], lectura=r["lectura"], nota=r["nota"])
                       for r in rd("P1_SR2.csv")]

    t4 = []
    for r in rd("P2_SI.csv"):
        if r["version"] != "puntual":
            continue
        t4.append(dict(medida=r["medida"], dependiente=r["dependiente"], iso3=r["iso3"], gamma=f6(r["gamma_1"]),
                       t_gamma=f2(r["t_gamma_1"]), gamma_2=f6(r.get("gamma_2", "")), t_gamma_2=f2(r.get("t_gamma_2", "")),
                       snr=f2(r["snr"]), forma=r["forma"], b2=f6(r["b2"]), M=r["M_ancho_banda"]))
    lect = rd("P2_SI_lectura.csv")
    t4 += [dict(medida="lectura measurement", iso3=r["iso3"], lectura_SNR_1=r["lectura_SNR_1.0"],
                lectura_SNR_0_5=r["lectura_SNR_0.5"], lectura_SNR_2=r["lectura_SNR_2.0"]) for r in lect]
    t4 += [dict(medida="WGI (validez convergente)", iso3=r["iso3"], gamma=f2(r["corr_wgi_orientado_v2x_pubcorr"]),
                lectura=r["lectura"]) for r in rd("P2_SI_WGI.csv")]
    tabs["TA4_SI"] = t4

    tabs["TA6_Az"] = [dict(especificacion=r["espec"], subventana=r["subventana"], iso3=r["iso3"], T=r["T"],
                           forma=r["forma"], forma_A_misma_subventana=r["forma_A_sub"], b2=f6(r["b2"]),
                           b2_A_misma_subventana=f6(r["b2_A_sub"]), gamma_control=f6(r["gamma_2"]),
                           t_gamma_control=f2(r["t_gamma_2"]), t_s_xmin=f2(r["t_s_xmin"]), t_s_xmax=f2(r["t_s_xmax"]),
                           c_principal=r["c_principal_tipo"], lm_rechaza_c_principal=r["lm_rechaza_c_principal"],
                           C3b=r["C3_C3b"], nota=r["nota"]) for r in rd("P2_Az.csv")]

    t7 = []
    for r in rd("P2_forma_funcional.csv"):
        if r["espec"].startswith("FF-a"):
            t7.append(dict(especificacion=r["espec"], iso3=r["iso3"], b3=f6(r["b3_c"]), t_b3=f2(r["t_b3"]),
                           t_s_xmin=f2(r["t_s_xmin"]), t_s_xmax=f2(r["t_s_xmax"]),
                           cambios_signo_derivada=r["cambios_signo_derivada"], patron=r["patron"]))
        elif r["espec"].startswith("FF-b"):
            t7.append(dict(especificacion=r["espec"], iso3=r["iso3"], pendiente_inferior=f6(r["pendiente_inferior"]),
                           t_inferior=f2(r["t_inferior"]), pendiente_superior=f6(r["pendiente_superior"]),
                           t_superior=f2(r["t_superior"]), patron=r["patron"]))
        else:
            t7.append(dict(especificacion=r["espec"], iso3=r["iso3"], retardos=f"({r['p']},{r['q_x']},{r['q_z']})",
                           theta_x=f6(r["theta_x_largo_plazo"]), t_theta_x=f2(r["t_theta_x"]), ajuste=f6(r["ajuste"]),
                           pendiente_media_A=f6(r["pendiente_media_A"]), mismo_signo_A=r["mismo_signo_A"]))
    tabs["TA7_forma_funcional"] = t7

    tabs["TA_RY_regla"] = rd("P1_RY_regla.csv")

    from openpyxl import Workbook
    wb = Workbook()
    wb.remove(wb.active)
    for name, rows in tabs.items():
        keys = write(name + ".csv", rows)
        ws = wb.create_sheet(name[:31])
        ws.append(keys)
        for r in rows:
            ws.append([r.get(k, "") for k in keys])
    fixed = dt.datetime(2026, 11, 16, 0, 0, 0)
    wb.properties.created = wb.properties.modified = fixed
    wb.properties.creator = "LCF-CAN"
    wb.save(T10 / "TA.xlsx")
    print("TA:", ", ".join(f"{k} ({len(v)})" for k, v in tabs.items()))


if __name__ == "__main__":
    main()
