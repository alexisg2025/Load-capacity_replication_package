"""Revision stage R03c (ficha F-ED, remaining items): (i) land-type decomposition of the change in the LCF with the
2025 and 2026 editions, 1961-2022, economies with land-type detail in the 2025 edition (flag '++'); (ii) specification
(4) in 1961-2022 with both editions (descriptive: 1.645 and, as reference, the c_iZ of specification (4)).
Usage:  python r03c_edition_landtype_window.py <package_root> <NEFBA2025_bulk_v1_0.xlsx>
"""
import csv, math, sys
from pathlib import Path
import numpy as np
import openpyxl
from scipy import stats
ROOT, XLSX = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(ROOT / "code"))
import fmols as g
OUT = ROOT / "results/revision/r03"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
BCK = ["crop", "grazing", "forest", "fishing", "built"]; EFK = BCK + ["carbon"]
read = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
L = lambda a, b: a if a == b else (a - b) / (math.log(a) - math.log(b))

wb = openpyxl.load_workbook(XLSX, read_only=True)
it = wb["national_data"].iter_rows(values_only=True); h = next(it); ix = {k: i for i, k in enumerate(h)}
e25 = {}
for r in it:
    if r[1] in PANEL and 1961 <= r[2] <= 2023:
        e25[(r[1], r[2])] = {k: r[ix[k]] for k in h}
e26 = {(r["country_ISO3"], int(r["year"])): r for r in read(ROOT / "data/lcf_lac_landtype.csv")}

def comp(src, c, t, ed):
    d = src[(c, t)]
    get = (lambda k: d[k]) if ed == "e25" else (lambda k: float(d[k]) if d[k] not in ("", None) else None)
    pop = get("pop_1000_persons")
    bc = {k: get(f"biocap_{k}_gha") for k in BCK}
    ef = {k: get(f"efp_{k}_gha") for k in EFK}
    if pop is None or any(v is None for v in list(bc.values()) + list(ef.values())):
        return None
    return pop, bc, {k: v / pop for k, v in ef.items()}

rows = []
t0, t1 = 1961, 2022
for c in PANEL:
    ok = all(comp(e25, c, t, "e25") for t in (t0, t1)) and all(comp(e26, c, t, "e26") for t in (t0, t1))
    if not ok:
        continue
    for ed, src in [("e26", e26), ("e25", e25)]:
        (p0, b0, f0), (p1, b1, f1) = comp(src, c, t0, ed), comp(src, c, t1, ed)
        B0, B1, F0, F1 = sum(b0.values()), sum(b1.values()), sum(f0.values()), sum(f1.values())
        row = dict(edition=ed, iso3=c, period=f"{t0}-{t1}")
        for k in BCK:
            row[f"BC_{k}"] = f"{100 * (b1[k] - b0[k]) / L(B1, B0):.2f}"
        for k in EFK:
            row[f"f_{k}"] = f"{-100 * (f1[k] - f0[k]) / L(F1, F0):.2f}"
        row["BC_total"] = f"{100 * math.log(B1 / B0):.2f}"; row["f_total"] = f"{-100 * math.log(F1 / F0):.2f}"
        rows.append(row)
with open(OUT / "r03_E2_landtype_1961_2022.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
print("land-type comparison: economies", sorted({r["iso3"] for r in rows}))
for c in ["BOL", "COL", "PER", "CHL", "MEX"]:
    for r in rows:
        if r["iso3"] == c: print(" ", c, r["edition"], "BC forest", r["BC_forest"], "BC crop", r["BC_crop"], "f carbon", r["f_carbon"], "f grazing", r["f_grazing"])

# (ii) specification (4) in 1961-2022
est = {(r["iso3"], int(r["anio"])): r for r in read(ROOT / "data/derived/estimation_extract.csv")}
E = {(r["iso3"], int(r["anio"])): r for r in read(ROOT / "data/derived/edition2025.csv")}
A = {r["iso3"]: r for r in read(ROOT / "results/estimation/A_pais.csv") if r["espec"] == "A"}
Z05 = stats.norm.ppf(0.95)
out = []
for c in PANEL:
    for ed in ["e26", "e25"]:
        yrs = list(range(1960, 2023))
        y = np.array([np.nan] + [float(est[(c, t)]["ln_lcf_p"]) if ed == "e26" else float(E[(c, t)]["ln_lcf_p_e25"]) for t in yrs[1:]])
        x = np.array([float(est[(c, t)]["ln_y_ppa2021"]) for t in yrs]); z = np.array([float(est[(c, t)]["v2x_pubcorr"]) for t in yrs])
        r = g.fm_unit(y, x, z[:, None], q=2, det="ct", z_fm=A[c]["z_fm"] == "True")
        b, V = r["theta"], r["V"]; xs = r["x"]; lo, hi = xs.min(), xs.max()
        t = [float((b[0] + 2 * b[1] * v) / math.sqrt(np.array([1, 2 * v]) @ V[:2, :2] @ np.array([1, 2 * v]))) for v in (lo, hi)]
        tp = -b[0] / (2 * b[1]); inside = lo <= tp <= hi
        shp = ("U, vertex inside" if inside else "convex, vertex outside") if b[1] > 0 else ("concave" if inside else "concave, vertex outside")
        cA = float(A[c]["c_iZ"])
        out.append(dict(iso3=c, edition=ed, window="1961-2022", T=r["T"], b2=f"{b[1]:.4f}", shape=shp, t_xmin=f"{t[0]:.2f}", t_xmax=f"{t[1]:.2f}",
                        rejects_1645=bool(t[0] < -Z05 and t[1] > Z05), rejects_ciZ_A=bool(t[0] < -cA and t[1] > cA)))
with open(OUT / "r03_E3_window_1961_2022.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)
for ed in ["e26", "e25"]:
    rs = [r for r in out if r["edition"] == ed]
    print(ed, "1961-2022 reject c_iZ(A):", [r["iso3"] for r in rs if r["rejects_ciZ_A"]], "reject 1.645:", [r["iso3"] for r in rs if r["rejects_1645"]],
          "| CAN:", [(r["iso3"], r["shape"], r["t_xmax"]) for r in rs if r["iso3"] in ("BOL", "COL", "ECU", "PER")])
