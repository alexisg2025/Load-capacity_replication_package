"""Revision stage R02 (ficha F-POND): population-weighted means of the decomposition contributions and the
exact decomposition of the regional ratio (block treated as one unit), production accounts, 2026 edition.

P1: weighted mean of the country contributions, weights = population of the accounts' source (mean over the
    window, first year, last year).  P2: already computed by s06a (rows 'bloque_agregado').
Curvature: weighted mean of b2 and of its three contributions (descriptive point estimates).
Usage:  python r02_weighted_aggregates.py <package_root>
"""
import csv, math, sys
from pathlib import Path
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
RES = ROOT / "results"; OUT = RES / "revision" / "r02"; OUT.mkdir(parents=True, exist_ok=True)
CAN = ["BOL", "COL", "ECU", "PER"]
SP = {"P": (1961, 2023), "P1": (1961, 1990), "P2": (1990, 2023)}

def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

pop = {}
for r in read(ROOT / "data/lcf_lac_panel.csv"):
    if r["nefba_pop_miles"]:
        pop[(r["iso3"], int(r["anio"]))] = float(r["nefba_pop_miles"])
D = [r for r in read(RES / "decomposition/decomposition.csv") if r["version"] == "p" and r["extremos"] == "puntual"]
eco = {(r["unidad"], r["subperiodo"]): r for r in D if r["tipo"] == "economia"}
PANEL = sorted({u for u, _ in eco})
blocks = {"CAN": CAN, "ALC-21": PANEL}
K = ["d_lnlcf", "c_bc", "c_pob", "c_ef"]
rows = []; err = 0.0
pub = {(r["unidad"], r["subperiodo"]): r for r in D if r["tipo"] == "bloque_media"}
for b, mem in blocks.items():
    for sp, (t0, t1) in SP.items():
        sch = {"equal": {i: 1.0 for i in mem},
               "pop_mean": {i: sum(pop[(i, t)] for t in range(t0, t1 + 1)) / (t1 - t0 + 1) for i in mem},
               "pop_first": {i: pop[(i, t0)] for i in mem},
               "pop_last": {i: pop[(i, t1)] for i in mem}}
        for name, w in sch.items():
            s = sum(w.values())
            vals = {k: sum(w[i] / s * float(eco[(i, sp)][k]) for i in mem) for k in K}
            if name == "equal":
                err = max(err, max(abs(vals[k] - float(pub[(b, sp)][k])) for k in K))
            rows.append(dict(block=b, period=f"{t0}-{t1}", aggregation=name, **{k: f"{100 * vals[k]:.2f}" for k in K},
                             share_pop=f"{vals['c_pob'] / vals['d_lnlcf']:.3f}",
                             dominant=max(["c_bc", "c_pob", "c_ef"], key=lambda k: abs(vals[k]))))
        a = [r for r in D if r["tipo"] == "bloque_agregado" and r["unidad"] == b and r["subperiodo"] == sp][0]
        rows.append(dict(block=b, period=f"{t0}-{t1}", aggregation="regional_ratio",
                         **{k: f"{100 * float(a[k]):.2f}" for k in K},
                         share_pop=f"{float(a['c_pob']) / float(a['d_lnlcf']):.3f}",
                         dominant=max(["c_bc", "c_pob", "c_ef"], key=lambda k: abs(float(a[k])))))
with open(OUT / "r02_decomposition_weighted.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# curvature
C = read(RES / "curvature/curvature.csv")
cr = []
for b, mem in blocks.items():
    for name in ["equal", "pop_mean"]:
        w = {i: (1.0 if name == "equal" else sum(pop[(i, t)] for t in range(1961, 2024)) / 63) for i in mem}
        s = sum(w.values())
        cc = {r["iso3"]: r for r in C}
        v = {k: sum(w[i] / s * float(cc[i][k]) for i in mem) for k in ["b2_LCF", "b2_c_BC", "b2_c_Pob", "b2_c_EF"]}
        cr.append(dict(block=b, aggregation=name, **{k: f"{x:.4f}" for k, x in v.items()}))
with open(OUT / "r02_curvature_weighted.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(cr[0])); w.writeheader(); w.writerows(cr)
print(f"validation, equal weights vs published block means (all components): {err:.2e}")
