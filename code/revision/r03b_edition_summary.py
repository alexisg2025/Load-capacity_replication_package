"""Revision stage R03b (ficha F-ED): comparison of specification (4), the curvature decomposition and the consumption
LCF between the 2026 and 2025 editions (E3-E5), and the ratio of revision noise to the innovation variance (E6).
Usage:  python r03b_edition_summary.py <package_root> <alt_root_prefix>
"""
import csv, math, sys
from pathlib import Path
import numpy as np
ROOT, ALT = Path(sys.argv[1]), sys.argv[2]
OUT = ROOT / "results/revision/r03"
CAN = ["BOL", "COL", "ECU", "PER"]

def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def write(p, rows):
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)

def shape(r):
    b2 = float(r["b2"]); inside = r["giro_dentro"] == "True"
    return ("U, vertex inside" if inside else "convex, vertex outside") if b2 > 0 else ("concave" if inside else "concave, vertex outside")

KEEP = ["b1", "b2", "giro_dentro", "y_giro_usd", "t_s_xmin", "t_s_xmax", "zona_propia", "zona_lm", "c_iZ", "unidad_cv_viable",
        "lm_rechaza_ciZ", "lm_rechaza_1645", "fieller_tipo", "C_T_rechaza", "sigma_eps", "rho_hat"]
def compare(base_rows, alt_rows, tag):
    b = {r["iso3"]: r for r in base_rows}; out = []
    for r in alt_rows:
        a = b.get(r["iso3"])
        row = dict(comparison=tag, iso3=r["iso3"], shape_e25=shape(r), b2_e25=f"{float(r['b2']):.4f}",
                   t_xmin_e25=f"{float(r['t_s_xmin']):.2f}", t_xmax_e25=f"{float(r['t_s_xmax']):.2f}",
                   zone_e25=r["zona_lm"], c_iZ_e25=r["c_iZ"], rejects_ciZ_e25=r["lm_rechaza_ciZ"],
                   rejects_1645_e25=r["lm_rechaza_1645"], C_T_rejects_e25=r["C_T_rechaza"], turning_point_e25=r["y_giro_usd"])
        if a:
            row.update(shape_e26=shape(a), b2_e26=f"{float(a['b2']):.4f}", t_xmin_e26=f"{float(a['t_s_xmin']):.2f}",
                       t_xmax_e26=f"{float(a['t_s_xmax']):.2f}", rejects_ciZ_e26=a["lm_rechaza_ciZ"], rejects_1645_e26=a["lm_rechaza_1645"],
                       conserves=str(shape(a) == shape(r) and (float(a["b2"]) > 0) == (float(r["b2"]) > 0)
                                     and a["lm_rechaza_1645"] == r["lm_rechaza_1645"]))
        out.append(row)
    return out

A26 = [r for r in read(ROOT / "results/estimation/A_pais.csv") if r["espec"] == "A"]
A25 = [r for r in read(f"{ALT}_prod/results/estimation/A_pais.csv") if r["espec"] == "A"]
C25 = [r for r in read(f"{ALT}_cons/results/estimation/A_pais.csv") if r["espec"] == "A"]
Ac26 = [r for r in read(ROOT / "results/components/Ac_pais.csv") if r["dependiente"] == "ln LCF^c"]
rows = compare(A26, A25, "production: 2025 vs 2026") + compare(Ac26, C25, "consumption: 2025 (21) vs 2026 (12)")
cols = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
for r in rows:
    for k in cols: r.setdefault(k, "")
write(OUT / "r03_E3_E5_curves.csv", rows)
# blocks
bl = []
for tag, p in [("production e26", ROOT / "results/estimation/A_bloques.csv"), ("production e25", f"{ALT}_prod/results/estimation/A_bloques.csv"),
               ("consumption e25", f"{ALT}_cons/results/estimation/A_bloques.csv")]:
    for r in read(p):
        bl.append(dict(series=tag, **{k: r[k] for k in list(r)[:14]}))
write(OUT / "r03_E3_blocks.csv", bl)
# curvature decomposition
cv = []
for tag, p in [("production e26", ROOT / "results/curvature/curvature.csv"), ("production e25", f"{ALT}_prod/results/curvature/curvature.csv"),
               ("consumption e25", f"{ALT}_cons/results/curvature/curvature.csv")]:
    for r in read(p):
        cv.append(dict(series=tag, iso3=r["iso3"], b2_LCF=r["b2_LCF"], b2_c_BC=r["b2_c_BC"], b2_c_Pob=r["b2_c_Pob"], b2_c_EF=r["b2_c_EF"],
                       s_xmax_LCF=r["s_xmax_LCF"], s_xmax_c_Pob=r["s_xmax_c_Pob"]))
write(OUT / "r03_E4_curvature.csv", cv)
# E6
E = read(ROOT / "data/derived/edition2025.csv")
sig = {r["iso3"]: float(r["sigma_eps"]) for r in A26}
e6 = []
for c in sorted(sig):
    rr = np.array([float(r["ln_lcf_p_e26"]) - float(r["ln_lcf_p_e25"]) for r in E if r["iso3"] == c and int(r["anio"]) <= 2023])
    q = np.var(np.diff(rr), ddof=1) / sig[c] ** 2
    e6.append(dict(iso3=c, var_d_revision=f"{np.var(np.diff(rr), ddof=1):.6f}", sigma_eps_sq=f"{sig[c]**2:.6f}", q=f"{q:.3f}"))
write(OUT / "r03_E6_noise_ratio.csv", e6)
# console summary
for tag in ["production: 2025 vs 2026", "consumption: 2025 (21) vs 2026 (12)"]:
    rs = [r for r in rows if r["comparison"] == tag]
    print(tag, "| conserve:", sum(r.get("conserves") == "True" for r in rs), "of", sum(r.get("conserves") in ("True", "False") for r in rs),
          "| reject c_iZ e25:", [r["iso3"] for r in rs if r["rejects_ciZ_e25"] == "True"],
          "| reject 1.645 e25:", [r["iso3"] for r in rs if r["rejects_1645_e25"] == "True"])
    for r in rs:
        if r["iso3"] in CAN + ["CHL", "MEX", "CRI"]:
            print("  ", r["iso3"], r.get("shape_e26", "-"), "->", r["shape_e25"], r["b2_e25"], r["t_xmin_e25"], r["t_xmax_e25"], "ciZ", r["rejects_ciZ_e25"], "CT", r["C_T_rejects_e25"])
qs = [float(r["q"]) for r in e6]
print("E6 q: median %.3f, range %.3f-%.3f" % (np.median(qs), min(qs), max(qs)), {r["iso3"]: r["q"] for r in e6 if r["iso3"] in CAN + ["CHL", "MEX"]})
