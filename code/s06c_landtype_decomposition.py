"""Exact additive decomposition of total biocapacity and of the per capita production footprint by
land type, with logarithmic-mean weights (Ang, 2004), nested in identity (1) (Table 1, Tables A6-A7,
Figure 1).  Components are rescaled to the published totals (rounding residual of the source).

Usage: python s06c_landtype_decomposition.py <lcf_lac_landtype.csv> <decomposition.csv> <out_dir>
Outputs: landtype_decomposition.csv, landtype_checks.txt
"""
import csv, math, os, sys
import numpy as np

LANDTYPE, T1, OUT = sys.argv[1:4]
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY", "HND", "HTI", "MEX",
         "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
EXTRA = ["JAM", "SLV"]
CAN = ["BOL", "COL", "ECU", "PER"]
BCK = ["crop", "grazing", "forest", "fishing", "built"]
EFK = ["crop", "grazing", "forest", "fishing", "built", "carbon"]
PER = {"P": (1961, 2023), "P1": (1961, 1990), "P2": (1990, 2023)}


def L(a, b):
    return a if abs(a - b) < 1e-12 * max(abs(a), 1) else (a - b) / (math.log(a) - math.log(b))


it = csv.reader(open(LANDTYPE, encoding="utf-8", newline=""))
h = next(it)
ix = {k: i for i, k in enumerate(h)}
D = {}
for r in it:
    c = r[ix["country_ISO3"]]
    if c in PANEL + EXTRA:
        D[(c, int(r[ix["year"]]))] = r
worst3 = 0.0
rows = []
for c in PANEL + EXTRA:
    for lab, (t0, t1) in PER.items():
        a, b = D[(c, t0)], D[(c, t1)]
        g = lambda r, k: float(r[ix[k]])
        pa, pb = g(a, "pop_1000_persons") * 1e3, g(b, "pop_1000_persons") * 1e3
        sc = lambda r, pre, ks: g(r, f"{pre}_total_gha") / sum(g(r, f"{pre}_{k}_gha") for k in ks)
        bca = {k: g(a, f"biocap_{k}_gha") * sc(a, "biocap", BCK) for k in BCK}
        bcb = {k: g(b, f"biocap_{k}_gha") * sc(b, "biocap", BCK) for k in BCK}
        efa = {k: g(a, f"efp_{k}_gha") * sc(a, "efp", EFK) / pa for k in EFK}
        efb = {k: g(b, f"efp_{k}_gha") * sc(b, "efp", EFK) / pb for k in EFK}
        for r_, tot, comp in ((a, "biocap_total_gha", [f"biocap_{k}_gha" for k in BCK]), (b, "biocap_total_gha", [f"biocap_{k}_gha" for k in BCK]),
                              (a, "efp_total_gha", [f"efp_{k}_gha" for k in EFK]), (b, "efp_total_gha", [f"efp_{k}_gha" for k in EFK])):
            worst3 = max(worst3, abs(sum(g(r_, k) for k in comp) - g(r_, tot)) / g(r_, tot))
        BA, BB = sum(bca.values()), sum(bcb.values())
        FA, FB = sum(efa.values()), sum(efb.values())
        row = dict(unidad=c, subperiodo=lab, t0=t0, t1=t1,
                   d_lnlcf=100 * (math.log(BB / (FB * pb)) - math.log(BA / (FA * pa))),
                   c_bc=100 * math.log(BB / BA), c_pob=-100 * math.log(pb / pa), c_ef=-100 * math.log(FB / FA))
        for k in BCK:
            row[f"c_bc_{k}"] = 100 * (bcb[k] - bca[k]) / L(BB, BA)
        for k in EFK:
            row[f"c_ef_{k}"] = -100 * (efb[k] - efa[k]) / L(FB, FA)
        row["chk_bc"] = row["c_bc"] - sum(row[f"c_bc_{k}"] for k in BCK)
        row["chk_ef"] = row["c_ef"] - sum(row[f"c_ef_{k}"] for k in EFK)
        rows.append(row)
for name, mem in (("CAN", CAN), ("ALC-21", PANEL)):
    for lab in PER:
        sub = [r for r in rows if r["unidad"] in mem and r["subperiodo"] == lab]
        row = dict(unidad=name, subperiodo=lab, t0=PER[lab][0], t1=PER[lab][1])
        for k in sub[0]:
            if k.startswith(("d_", "c_", "chk")):
                row[k] = float(np.mean([r[k] for r in sub]))
        rows.append(row)
w1 = max(max(abs(r["chk_bc"]), abs(r["chk_ef"])) for r in rows)
t1 = {(r["unidad"], r["subperiodo"]): r for r in csv.DictReader(open(T1)) if r["tabla"] == "T1" and r["version"] == "p" and r["extremos"] == "puntual"}
w2 = 0.0
for r in rows:
    k = (r["unidad"], r["subperiodo"])
    if k in t1 and r["unidad"] in PANEL:
        for v in ("d_lnlcf", "c_bc", "c_pob", "c_ef"):
            w2 = max(w2, abs(r[v] / 100 - float(t1[k][v])))
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "landtype_decomposition.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
    wr.writeheader()
    for r in rows:
        wr.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
log = [f"V-COMP1 suma de componentes: max|dif| {w1:.2e} -> {'OK' if w1 < 1e-10 else 'FALLA'}",
       f"V-COMP2 frente a T1 (ALC-21): max|dif| {w2:.2e} -> {'OK' if w2 < 1e-9 else 'FALLA'}",
       f"V-COMP3 componentes frente a totales de la fuente: max dif relativa {worst3:.2e} (residuo de redondeo de la fuente; componentes reescalados a los totales)"]
open(os.path.join(OUT, "landtype_checks.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
print("\n".join(log))
