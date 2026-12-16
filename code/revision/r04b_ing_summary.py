"""Revision stage R04b (ficha F-ING): curve in total income against specification (4).
Usage:  python r04b_ing_summary.py <package_root> <alt_root>
"""
import csv, math, sys
from pathlib import Path
import numpy as np
ROOT, ALT = Path(sys.argv[1]), Path(sys.argv[2])
OUT = ROOT / "results/revision/r04"; OUT.mkdir(parents=True, exist_ok=True)
CAN = ["BOL", "COL", "ECU", "PER"]
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
def shape(r):
    b2 = float(r["b2"]); inside = r["giro_dentro"] == "True"
    return ("U, vertex inside" if inside else "convex, vertex outside") if b2 > 0 else ("concave" if inside else "concave, vertex outside")
A = {r["iso3"]: r for r in read(ROOT / "results/estimation/A_pais.csv") if r["espec"] == "A"}
I = [r for r in read(ALT / "results/estimation/A_pais.csv") if r["espec"] == "A"]
CA = {r["iso3"]: r for r in read(ROOT / "results/curvature/curvature.csv")}
CI = {r["iso3"]: r for r in read(ALT / "results/curvature/curvature.csv")}
cv = {(r["iso3"], r["zona"]): r for r in read(ALT / "results/country_cv/country_cv.csv")} if (ALT / "results/country_cv/country_cv.csv").exists() else {}
rows = []
for r in I:
    c = r["iso3"]; a = A[c]
    rows.append(dict(iso3=c, shape_A=shape(a), shape_ING=shape(r), theta1=f"{float(r['b1']):.4f}", theta2=f"{float(r['b2']):.4f}",
                     beta2_A=f"{float(a['b2']):.4f}", turning_point_total_gdp=r["y_giro_usd"], vertex_inside=r["giro_dentro"],
                     t_xmin=f"{float(r['t_s_xmin']):.2f}", t_xmax=f"{float(r['t_s_xmax']):.2f}", zone=r["zona_lm"], c_iZ_ING=f"{float(r['c_iZ']):.2f}",
                     unit_viable=r["unidad_cv_viable"], rejects_ciZ=r["lm_rechaza_ciZ"], rejects_1645=r["lm_rechaza_1645"],
                     fieller=r["fieller_tipo"], C_T_rejects=r["C_T_rechaza"],
                     conserves=str(shape(a) == shape(r) and a["lm_rechaza_1645"] == r["lm_rechaza_1645"]),
                     pop_contribution_ING=f"{float(CI[c]['b2_c_Pob']):.4f}", pop_contribution_A=f"{float(CA[c]['b2_c_Pob']):.4f}",
                     share_pop_ING=f"{float(CI[c]['b2_c_Pob']) / float(CI[c]['b2_LCF']):.3f}"))
with open(OUT / "r04_ing_curves.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("conserve:", sum(r["conserves"] == "True" for r in rows), "of 21 | reject c_iZ:", [r["iso3"] for r in rows if r["rejects_ciZ"] == "True"],
      "| reject 1.645:", [r["iso3"] for r in rows if r["rejects_1645"] == "True"],
      "| pop contribution > 0:", sum(float(r["pop_contribution_ING"]) > 0 for r in rows), "of 21")
for r in rows:
    if r["iso3"] in CAN + ["CHL", "MEX", "CRI"]:
        print(" ", r["iso3"], r["shape_A"], "->", r["shape_ING"], r["theta2"], r["t_xmin"], r["t_xmax"], "Z", r["zone"], "c", r["c_iZ_ING"],
              "rej", r["rejects_ciZ"], "| pop", r["pop_contribution_A"], "->", r["pop_contribution_ING"])
cA = np.mean([float(CI[c]["b2_c_Pob"]) for c in CAN]); bA = np.mean([float(CI[c]["b2_LCF"]) for c in CAN])
print(f"CAN mean theta2 {bA:.4f}, population contribution {cA:.4f}")
