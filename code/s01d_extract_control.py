"""Extraction of the control series (v2x_pubcorr and its 68 % HPD bounds) for the 21 economies,
1960-2023, from data/lcf_lac_panel.csv (SHA-256 checked).

Usage:  python s01d_extract_control.py <package_root>
Output: data/derived/control_extract.csv (+ .sha256)
"""
import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
MASTER = ROOT / "data/lcf_lac_panel.csv"
SHA_REF = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
OUT = ROOT / "data/derived/control_extract.csv"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
COLS = ["iso3", "anio", "v2x_pubcorr", "v2x_pubcorr_codelow", "v2x_pubcorr_codehigh"]
Y0, Y1 = 1960, 2023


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
    rows = []
    with open(MASTER, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["iso3"] in PANEL and r["u_panel21"] == "1" and Y0 <= int(r["anio"]) <= Y1:
                rows.append([r[c] for c in COLS])
    rows.sort(key=lambda r: (PANEL.index(r[0]), int(r[1])))
    if len(rows) != len(PANEL) * (Y1 - Y0 + 1) or any(v == "" for r in rows for v in r):
        raise SystemExit("incomplete control series")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        w.writerows(rows)
    s = sha256(OUT)
    open(str(OUT) + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{s}  control_extract.csv\n")
    print(f"panel dataset SHA OK; {len(rows)} filas; control_extract.csv SHA-256 {s}")


if __name__ == "__main__":
    main()
