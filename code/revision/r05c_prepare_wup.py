"""Revision stage R05c (ficha F-CTRL v1.1): extraction of the Degree of Urbanisation series of the
World Urbanization Prospects 2025 (file WUP2025-DB-DEGURBA-Level1-Population-Surface-Data.csv.gz).

Writes long files (iso3, year, value) to data/derived/:
  wup_cities_share.csv     percentage of the population in cities, mid-year (percPop, category Cities)
  wup_citytown_share.csv   percentage in cities and towns, mid-year (category Cities and Towns)
  wup_city_density.csv     population per km2 of city land area, mid-year (Pop / AREA_km2, Cities), 1975-2023
A zero share is written as missing (the logit is undefined).  Also writes diagnostics of persistence.

Usage:  python r05c_prepare_wup.py <package_root> <WUP2025 DEGURBA level-1 csv.gz>
"""
import csv, gzip, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]); SRC = Path(sys.argv[2])
DER = ROOT / "data/derived"; OUT = ROOT / "results/revision/r05"; OUT.mkdir(parents=True, exist_ok=True)
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]

share, ctown, dens = {}, {}, {}
with gzip.open(SRC, "rt", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        c = r["ISO3_Code"]
        if c not in PANEL or not r["Year"]:
            continue
        t = int(float(r["Year"]))
        if not 1960 <= t <= 2023:
            continue
        cat = r["Category"]
        if cat == "Cities":
            if r["percPop"] and float(r["percPop"]) > 0:
                share[(c, t)] = float(r["percPop"])
            if r["Pop"] and r["AREA_km2"] and float(r["AREA_km2"]) > 0 and float(r["Pop"]) > 0:
                dens[(c, t)] = float(r["Pop"]) / float(r["AREA_km2"])
        elif cat == "Cities and Towns" and r["percPop"] and float(r["percPop"]) > 0:
            ctown[(c, t)] = float(r["percPop"])

def write(name, d):
    with open(DER / name, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["iso3", "year", "value"])
        for (c, t) in sorted(d):
            w.writerow([c, t, repr(float(d[(c, t)]))])

write("wup_cities_share.csv", share); write("wup_citytown_share.csv", ctown); write("wup_city_density.csv", dens)

def acf1_diff(v):
    d = np.diff(np.asarray(v, float)); return float(np.corrcoef(d[1:], d[:-1])[0, 1])

rows = []
for c in PANEL:
    row = {"iso3": c}
    for name, d, tr in (("cities_logit", share, lambda s: math.log(s / (100 - s))),
                        ("citytown_logit", ctown, lambda s: math.log(s / (100 - s))),
                        ("city_density_ln", dens, math.log)):
        yrs = sorted(t for (k, t) in d if k == c)
        v = [tr(d[(c, t)]) for t in yrs]
        row[f"{name}_years"] = f"{yrs[0]}-{yrs[-1]}"; row[f"{name}_n"] = len(yrs)
        row[f"{name}_acf1_diff"] = f"{acf1_diff(v):.3f}"
    rows.append(row)
with open(OUT / "r05c_wup_diagnostics.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
for k in ("cities_logit", "citytown_logit", "city_density_ln"):
    a = np.array([float(r[f"{k}_acf1_diff"]) for r in rows])
    print(k, "acf1 of first difference: median", round(float(np.median(a)), 3), "range", round(a.min(), 3), round(a.max(), 3))
print("coverage:", {r["iso3"]: (r["cities_logit_years"], r["city_density_ln_years"]) for r in rows if r["cities_logit_n"] != 64 or r["city_density_ln_n"] != 49})
