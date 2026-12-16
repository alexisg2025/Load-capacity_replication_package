"""Diagnostics that do not use the dependent variable: ADF and KPSS tests of log income per capita
and its observed range (Table A11, first columns).

Usage:  python s07b_income_diagnostics.py <package_root>
Output: results/estimation/income_diagnostics.csv (+ .sha256)
"""
import csv
import hashlib
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from arch.unitroot import ADF, KPSS

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
EXTRACT = ROOT / "data/derived/estimation_extract.csv"
SHA_EXTRACT = "8a161a023677f02e79ce53dc552ef9578526980bcef8aed1efa604adc2eebff6"
OUT = ROOT / "results/estimation/income_diagnostics.csv"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
KEEP = ("iso3", "anio", "ln_y_ppa2021")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return v


def load_income():
    if sha256(EXTRACT) != SHA_EXTRACT:
        raise SystemExit("SHA-256 of estimation_extract.csv differs from the registered value")
    x = {c: {} for c in PANEL}
    with open(EXTRACT, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            row = {k: r[k] for k in KEEP}
            x[row["iso3"]][int(row["anio"])] = float(row["ln_y_ppa2021"])
    return {c: np.array([x[c][t] for t in range(1960, 2024)]) for c in PANEL}


def main():
    X = load_income()
    rows = []
    for c in PANEL:
        x = X[c]
        n = len(x)
        maxlag = int(math.floor(12 * (n / 100) ** 0.25))
        adf = ADF(x, trend="ct", method="aic", max_lags=maxlag)
        kp = KPSS(x, trend="ct")
        xw = x[1:]
        flag = (adf.pvalue < 0.05) and (kp.pvalue >= 0.05)
        rows.append(dict(iso3=c, n_obs=n, adf_stat=adf.stat, adf_p=adf.pvalue, adf_lags=adf.lags,
                         adf_cv5=adf.critical_values["5%"], adf_max_lags=maxlag,
                         kpss_stat=kp.stat, kpss_p=kp.pvalue, kpss_lags=kp.lags,
                         kpss_cv5=kp.critical_values["5%"],
                         adf_rechaza_5=adf.pvalue < 0.05, kpss_rechaza_5=kp.pvalue < 0.05,
                         bandera_tendencia_estacionaria=flag,
                         x_min=float(xw.min()), x_max=float(xw.max()),
                         anio_x_min=1961 + int(np.argmin(xw)), anio_x_max=1961 + int(np.argmax(xw)),
                         R=float(xw.max() - xw.min()),
                         y_min_usd=float(math.exp(xw.min())), y_max_usd=float(math.exp(xw.max()))))
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})
    s = sha256(OUT)
    open(str(OUT) + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{s}  income_diagnostics.csv\n")
    print(f"income_diagnostics.csv SHA-256 {s}")


if __name__ == "__main__":
    main()
