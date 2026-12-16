"""Calibration of the income process of the base Monte Carlo design.

Reads GDP per capita at constant 2015 USD (wdi_kd) from data/lcf_lac_panel.csv and the PPP
conversion factors kappa of data/ppp_kappa.csv; ln y = ln(kappa * wdi_kd).  No footprint,
biocapacity or LCF series are read.

Usage:  python s01a_calibrate_income.py <package_root> [out_dir]
Output: results/sim_base/income_calibration.csv, income_x0.json
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
PANELDATA = ROOT / "data/lcf_lac_panel.csv"
KAPPA = ROOT / "data/ppp_kappa.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/sim_base"

PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
EXTRA = ["JAM", "SLV"]
BLOCK = {"BOL": "CAN", "COL": "CAN", "ECU": "CAN", "PER": "CAN", "CHL": "CHL", "MEX": "MEX"}


def stats(lny, years, y0, y1):
    g = [lny[t] - lny[t - 1] for t in range(y0, y1 + 1) if t in lny and t - 1 in lny]
    lv = [lny[t] for t in range(y0, y1 + 1) if t in lny]
    n = len(g)
    mu = sum(g) / n
    sd = math.sqrt(sum((a - mu) ** 2 for a in g) / (n - 1))
    r1 = sum((g[i] - mu) * (g[i - 1] - mu) for i in range(1, n)) / sum((a - mu) ** 2 for a in g)
    rng = max(lv) - min(lv)
    return dict(n_growth=n, n_level=len(lv), mu=mu, sd=sd, ac1=r1, lny_min=min(lv),
                lny_max=max(lv), range=rng, range_over_sd_sqrtT=rng / (sd * math.sqrt(n)),
                drift_share=abs(mu) * n / rng if rng > 0 else float("nan"))


def main():
    kap = {r["iso3"]: float(r["kappa"]) for r in csv.DictReader(open(KAPPA)) if r["kappa"]}
    series = {}
    for r in csv.DictReader(open(PANELDATA, encoding="utf-8", newline="")):
        c = r["iso3"]
        if c in PANEL + EXTRA and r["wdi_kd"] != "":
            series.setdefault(c, {})[int(r["anio"])] = math.log(kap[c] * float(r["wdi_kd"]))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in PANEL + EXTRA:
        s = series[c]
        first = min(s)
        for lab, (y0, y1) in {"1961-2023": (1961, 2023), "1991-2023": (1991, 2023)}.items():
            if c in EXTRA and lab == "1961-2023":
                y0 = first + 1
            st = stats(s, sorted(s), y0, y1)
            rows.append(dict(iso3=c, bloque=BLOCK.get(c, "resto" if c in PANEL else "S-M4"),
                             ventana=lab, primer_anio_KD=first, **{k: round(v, 6) if isinstance(v, float) else v
                                                                   for k, v in st.items()}))
    with open(OUT / "income_calibration.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    x0 = {"T63": [series[c][1960] for c in PANEL], "T33": [series[c][1990] for c in PANEL],
          "panel": PANEL, "nota": "ln of kappa_i * KD_it in 1960 and 1990 (starting values)"}
    json.dump(x0, open(OUT / "income_x0.json", "w"), indent=1)
    for lab in ("1961-2023", "1991-2023"):
        sub = [r for r in rows if r["ventana"] == lab and r["iso3"] in PANEL]
        for k in ("mu", "sd", "ac1", "range", "range_over_sd_sqrtT"):
            v = sorted(r[k] for r in sub)
            print(lab, k, "min", v[0], "median", v[len(v) // 2], "max", v[-1])


if __name__ == "__main__":
    main()
