"""Revision stage R01: tables assembled from results already produced by the package (no new estimation).

Outputs (results/revision/r01/):
  r01_coefficients.csv      b1 and b2 to four decimals, specification (4), 21 economies (Tables 2-3)
  r01_extra_slopes.csv      slopes at the ends of the sample for JAM, SLV, VEN and VEN-M, from stored b1, b2 and range
  r01_deterministics.csv    specification (4) against intercept only (S-D1) and the 1961-2019 window (S-V4)
  r01_yr_curve.csv          curve of ln BC - ln f (index without the population term)
  r01_consumption.csv       specification (4) on the consumption LCF (12 economies, 2026 edition)
  r01_slope_decomposition.csv  additive decomposition of b1, b2 and of the end slopes into BC, -P and -f
Usage:  python r01_existing_results.py <package_root>
"""
import csv, math, sys
from pathlib import Path
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
RES = ROOT / "results"
OUT = RES / "revision" / "r01"
OUT.mkdir(parents=True, exist_ok=True)

def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def write(name, rows, cols):
    with open(OUT / name, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def shape(r):
    b2 = float(r["b2"]); inside = str(r["giro_dentro"]) == "True"
    if b2 > 0 and inside: return "U, vertex inside"
    if b2 > 0: return "convex, vertex outside"
    return "concave" if inside else "concave, vertex outside"

KEEP = ["iso3", "T", "b1", "b2", "giro_dentro", "y_giro_usd", "t_s_xmin", "t_s_xmax", "c_iZ",
        "lm_rechaza_ciZ", "lm_rechaza_1645", "zona_propia", "C_T_rechaza"]

# 1. coefficients to four decimals
A = [r for r in read(RES / "estimation/A_pais.csv") if r["espec"] == "A"]
rows = [dict(iso3=r["iso3"], b1=f"{float(r['b1']):.4f}", b2=f"{float(r['b2']):.4f}",
             se_b1=f"{float(r['se_b1']):.4f}", se_b2=f"{float(r['se_b2']):.4f}",
             gamma=f"{float(r['gamma']):.4f}", turning_point_usd=r["y_giro_usd"]) for r in A]
write("r01_coefficients.csv", rows, list(rows[0]))

# 2. end slopes of the units outside the balanced panel
rows = []
for u in ["JAM", "SLV", "VEN", "VEN_MPD"]:
    r = read(RES / f"audit/unit_{u}.csv")[0]
    b1, b2 = float(r["b1"]), float(r["b2"])
    xmin, xmax = math.log(float(r["y_min"])), math.log(float(r["y_max"]))
    rows.append(dict(unit=u, window=r["ventana"], T=r["T"], b1=f"{b1:.4f}", b2=f"{b2:.4f}",
                     s_xmin=f"{b1 + 2 * b2 * xmin:.4f}", t_xmin=r["t_xmin"], s_xmax=f"{b1 + 2 * b2 * xmax:.4f}",
                     t_xmax=r["t_xmax"], c_iZ=r["c_iZ"], rejects_ciZ=r["rechaza_ciZ"], rejects_1645=r["rechaza_1645"]))
write("r01_extra_slopes.csv", rows, list(rows[0]))

# 3. deterministic terms
S = read(RES / "estimation/sens_pais.csv")
specs = sorted(set(r["espec"] for r in S))
base = {r["iso3"]: r for r in A}
rows = []
for sp in ["S-D1", "S-V4"]:
    for r in S:
        if r["espec"] != sp: continue
        a = base[r["iso3"]]
        rows.append(dict(spec=sp, iso3=r["iso3"], shape_A=shape(a), shape_spec=shape(r),
                         b2_A=f"{float(a['b2']):.4f}", b2_spec=f"{float(r['b2']):.4f}",
                         sign_change=str((float(a["b2"]) > 0) != (float(r["b2"]) > 0)),
                         t_xmin=r["t_s_xmin"], t_xmax=r["t_s_xmax"], rejects_1645=r["lm_rechaza_1645"],
                         c_iZ_of_A=a["c_iZ"],
                         rejects_ciZ_of_A=str(float(r["t_s_xmin"]) < -float(a["c_iZ"]) and float(r["t_s_xmax"]) > float(a["c_iZ"]))))
write("r01_deterministics.csv", rows, list(rows[0]))

# 4. index without the population term and 5. consumption LCF
for name, path, dep in [("r01_yr_curve.csv", "curvature/curvature_own.csv", None),
                        ("r01_consumption.csv", "components/Ac_pais.csv", None)]:
    R = read(RES / path)
    deps = sorted(set(r["dependiente"] for r in R))
    rows = [dict(dependent=r["dependiente"], **{k: r[k] for k in KEEP}, shape=shape(r)) for r in R]
    write(name, rows, ["dependent"] + KEEP + ["shape"])
    print(name, deps)

# 6. decomposition of coefficients and end slopes
C = read(RES / "curvature/curvature.csv")
cols = ["iso3"] + [f"{q}_{k}" for q in ["b1", "b2", "s_xmin", "s_xmax"] for k in ["LCF", "c_BC", "c_Pob", "c_EF"]]
write("r01_slope_decomposition.csv", C, cols)
print("specs in sens_pais:", specs)
