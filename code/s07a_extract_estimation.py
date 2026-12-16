"""Extraction of the estimation file of specification (4): ln LCF, ln y, the control and the window
flags for the 21 economies, 1960-2023 (SHA-256 of data/lcf_lac_panel.csv checked).

Usage:  python s07a_extract_estimation.py <package_root>
Output: data/derived/estimation_extract.csv (+ .sha256)
"""
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
MASTER = ROOT / "data/lcf_lac_panel.csv"
SHA_REF = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
OUT = ROOT / "data/derived/estimation_extract.csv"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
COLS = ["iso3", "anio", "ln_lcf_p", "ln_y_ppa2021", "v2x_pubcorr", "v_principal", "v_sv4"]
Y0, Y1 = 1960, 2023
TTO_REF, TTO_WDI_REF, TOL = 0.0553, 0.0988, 5e-5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sha = sha256(MASTER)
    if sha != SHA_REF:
        raise SystemExit(f"SHA-256 of the panel dataset differs from the reference: {sha}")
    with open(MASTER, encoding="utf-8", newline="") as f:
        rows_all = list(csv.DictReader(f))
    tto = {r["anio"]: r for r in rows_all if r["iso3"] == "TTO"}
    g = float(tto["2005"]["ln_y_ppa2021"]) - float(tto["2004"]["ln_y_ppa2021"])
    gw = float(tto["2005"]["ln_y_ppa2021_wdi"]) - float(tto["2004"]["ln_y_ppa2021_wdi"])
    if abs(g - TTO_REF) > TOL or abs(gw - TTO_WDI_REF) > TOL:
        raise SystemExit(f"TTO 2005 growth check failed: ln_y_ppa2021 {g:.6f}, wdi {gw:.6f}")
    rows = [[r[c] for c in COLS] for r in rows_all
            if r["iso3"] in PANEL and r["u_panel21"] == "1" and Y0 <= int(r["anio"]) <= Y1]
    rows.sort(key=lambda r: (PANEL.index(r[0]), int(r[1])))
    if len(rows) != len(PANEL) * (Y1 - Y0 + 1):
        raise SystemExit("unexpected number of rows")
    for r in rows:
        yr = int(r[1])
        need = [3, 4, 5, 6] + ([2] if yr >= 1961 else [])
        if any(r[k] == "" for k in need):
            raise SystemExit(f"missing value in {r[0]} {yr}")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        w.writerows(rows)
    s = sha256(OUT)
    open(str(OUT) + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{s}  estimation_extract.csv\n")
    print(f"panel dataset SHA OK; TTO 2005: ln_y_ppa2021 {g:+.6f}, ln_y_ppa2021_wdi {gw:+.6f}")
    print(f"{len(rows)} filas; estimation_extract.csv SHA-256 {s}")


if __name__ == "__main__":
    main()
