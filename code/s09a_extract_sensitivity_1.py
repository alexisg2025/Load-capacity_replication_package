"""Extraction of the estimation file of the sensitivities to the window (S-V), sample (S-M),
breaks (S-R), control treatment (S-C), income source (R-Y) and kernel (S-K): 24 economies,
1960-2025, with alternative income series (Penn World Table, Maddison).

Usage:  python s09a_extract_sensitivity_1.py <package_root>
Output: data/derived/sensitivity_extract_1.csv (+ .sha256) and its checks
"""
import csv
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
MASTER = ROOT / "data/lcf_lac_panel.csv"
SHA_REF = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
OUT = ROOT / "data/derived/sensitivity_extract_1.csv"
LOG = ROOT / "data/derived/sensitivity_extract_1_checks.txt"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
EXTRA = ["JAM", "SLV", "VEN"]
ORDER = PANEL + EXTRA
COLS = ["iso3", "anio", "bloque", "ln_y_ppa2021", "v2x_pubcorr", "ln_lcf_p", "wdi_kd",
        "u_panel21", "u_sm1", "u_sm2", "u_sm3", "u_sm4",
        "v_principal", "v_sv1", "v_sv2", "v_sv3", "v_sv4", "v_sm3", "v_ry2", "v_ry3b", "v_sr2_calib",
        "nefba_flag", "nefba_e", "r_ecu_escalon",
        "ln_pwt_rgdpna_pc", "ln_mpd_gdppc", "ln_pwt_rgdpo_pc"]
WINDOWS = {"v_principal": (1961, 2023), "v_sv1": (1990, 2023), "v_sv2": (1991, 2023),
           "v_sv3": (1961, 2025), "v_sv4": (1961, 2019), "v_sm3": (1961, 2014),
           "v_ry2": (1961, 2022), "v_ry3b": (1980, 2023), "v_sr2_calib": (1961, 1990)}
Y0, Y1 = 1960, 2025
TTO_REF, TTO_WDI_REF, TOL = 0.0553, 0.0988, 5e-5
U_EXPECTED = {"u_sm1": 11, "u_sm2": 13, "u_sm3": 1, "u_sm4": 2}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def num(v):
    return float(v) if v not in ("", None) else None


def stop(msg):
    raise SystemExit("Extraction stopped: " + msg)


def is1(v):
    return v not in ("", None) and float(v) == 1.0


def complete(rows, c, col, a, b):
    return [y for y in range(a, b + 1) if num(rows[(c, y)][col]) is None]


def main():
    sha = sha256(MASTER)
    if sha != SHA_REF:
        stop(f"SHA-256 of the panel dataset differs from the reference: {sha}")
    with open(MASTER, encoding="utf-8", newline="") as f:
        rows_all = list(csv.DictReader(f))
    missing_cols = [c for c in COLS + ["ln_y_ppa2021_wdi"] if c not in rows_all[0]]
    if missing_cols:
        stop(f"columns not found in the base: {missing_cols}")
    tto = {r["anio"]: r for r in rows_all if r["iso3"] == "TTO"}
    g = float(tto["2005"]["ln_y_ppa2021"]) - float(tto["2004"]["ln_y_ppa2021"])
    gw = float(tto["2005"]["ln_y_ppa2021_wdi"]) - float(tto["2004"]["ln_y_ppa2021_wdi"])
    if abs(g - TTO_REF) > TOL or abs(gw - TTO_WDI_REF) > TOL:
        stop(f"TTO 2005 growth check failed: ln_y_ppa2021 {g:.6f}, wdi {gw:.6f}")
    sel = [r for r in rows_all if r["iso3"] in ORDER and Y0 <= int(r["anio"]) <= Y1]
    sel.sort(key=lambda r: (ORDER.index(r["iso3"]), int(r["anio"])))
    if len(sel) != len(ORDER) * (Y1 - Y0 + 1):
        stop(f"unexpected number of rows: {len(sel)}")
    R = {(r["iso3"], int(r["anio"])): r for r in sel}
    lines = ["Extraction checks (s09a_extract_sensitivity_1.py)",
             f"panel dataset SHA-256 OK ({SHA_REF})",
             f"TTO 2005 growth: ln_y_ppa2021 {g:+.6f}; ln_y_ppa2021_wdi {gw:+.6f}"]

    p21 = sorted({r["iso3"] for r in sel if is1(r["u_panel21"])}, key=ORDER.index)
    if p21 != PANEL:
        stop(f"u_panel21 does not give the 21 economies: {p21}")
    for c in PANEL:
        for col, a, b in (("ln_y_ppa2021", 1960, 2025), ("v2x_pubcorr", 1960, 2025), ("ln_lcf_p", 1961, 2025)):
            gaps = complete(R, c, col, a, b)
            if gaps:
                stop(f"F1: {col} missing in {c} {gaps}")
    first = {}
    for c in ("JAM", "SLV"):
        yrs = [y for y in range(Y0, Y1 + 1) if num(R[(c, y)]["ln_y_ppa2021"]) is not None]
        if not yrs:
            stop(f"F1: no income for {c}")
        first[c] = yrs[0]
        for col, a in (("ln_y_ppa2021", yrs[0]), ("v2x_pubcorr", yrs[0]), ("ln_lcf_p", yrs[0] + 1)):
            gaps = complete(R, c, col, a, 2023)
            if gaps:
                stop(f"F1: {col} missing in {c} {gaps}")
    lines.append("F1 ln_y_ppa2021 and v2x_pubcorr complete in 1960-2025, ln_lcf_p in 1961-2025 (21 economies); "
                 f"first year with income: JAM {first['JAM']}, SLV {first['SLV']} (T = {2023 - first['JAM']} "
                 f"and {2023 - first['SLV']} in 1961-2023), complete to 2023")

    bad = [(r["iso3"], r["anio"]) for r in sel
           if is1(r["r_ecu_escalon"]) != (r["iso3"] == "ECU" and int(r["anio"]) >= 2000)]
    if bad:
        stop(f"F2: r_ecu_escalon inconsistent in {bad[:5]}")
    lines.append("F2 r_ecu_escalon = 1 exactly in ECU 2000-2025")

    bad = [(c, y) for c in PANEL for y in range(1961, 2026)
           if is1(R[(c, y)]["nefba_e"]) != (y >= 2024)]
    if bad:
        stop(f"F3: nefba_e inconsistent in {bad[:5]}")
    lines.append("F3 nefba_e = 1 exactly in 2024-2025 (21 economies)")

    for c in PANEL:
        a = 1970 if c in ("GUY", "SUR") else 1960
        for col in ("ln_pwt_rgdpna_pc", "ln_pwt_rgdpo_pc"):
            gaps = complete(R, c, col, a, 2023)
            if gaps:
                stop(f"F4: {col} missing in {c} {gaps}")
        if c not in ("GUY", "SUR"):
            gaps = complete(R, c, "ln_mpd_gdppc", 1960, 2022)
            if gaps:
                stop(f"F4: ln_mpd_gdppc missing in {c} {gaps}")
    mpd_gs = [c for c in ("GUY", "SUR") if any(num(R[(c, y)]["ln_mpd_gdppc"]) is not None for y in range(1960, 2023))]
    pwt_gs = {c: [y for y in range(1960, 1970) if num(R[(c, y)]["ln_pwt_rgdpna_pc"]) is not None] for c in ("GUY", "SUR")}
    lines.append("F4 PWT rgdpna and rgdpo complete in 1960-2023 (GUY, SUR 1970-2023); Maddison complete in "
                 f"1960-2022 in 19 economies; Maddison values present for: {' '.join(mpd_gs) or 'none'} of GUY/SUR; "
                 f"PWT values of GUY/SUR before 1970: {pwt_gs}")

    for col, a in (("wdi_kd", 1960), ("v2x_pubcorr", 1960), ("ln_lcf_p", 1961)):
        gaps = complete(R, "VEN", col, a, 2014)
        if gaps:
            stop(f"F5: {col} missing in VEN {gaps}")
    if any(num(R[("VEN", y)]["wdi_kd"]) <= 0 for y in range(1960, 2015)):
        stop("F5: non-positive wdi_kd in VEN")
    lines.append("F5 VEN: wdi_kd (> 0) and v2x_pubcorr complete in 1960-2014, ln_lcf_p in 1961-2014")

    for u, n in U_EXPECTED.items():
        econ = sorted({r["iso3"] for r in sel if is1(r[u])}, key=ORDER.index)
        if len(econ) != n:
            stop(f"F6: {u} has {len(econ)} economies: {econ}")
        lines.append(f"F6 {u}: {len(econ)} ({' '.join(econ)})")

    for v, (a, b) in WINDOWS.items():
        econ = ["VEN"] if v == "v_sm3" else PANEL
        bad = [(r["iso3"], r["anio"]) for r in sel if r["iso3"] in econ
               and is1(r[v]) != (a <= int(r["anio"]) <= b)]
        if bad:
            stop(f"F7: {v} inconsistent in {bad[:5]}")
    lines.append("F7 window flags consistent with their definition: "
                 + "; ".join(f"{v} {a}-{b}" for v, (a, b) in WINDOWS.items()))

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        w.writerows([[r[k] for k in COLS] for r in sel])
    s = sha256(OUT)
    open(str(OUT) + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{s}  sensitivity_extract_1.csv\n")
    lines.append(f"{len(sel)} rows, {len(COLS)} columns; sensitivity_extract_1.csv SHA-256 {s}")
    open(LOG, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
