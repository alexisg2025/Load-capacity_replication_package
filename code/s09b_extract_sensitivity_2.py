"""Extraction of the estimation file of the functional-form sensitivities, the alternative V-Dem
measures (S-I) and the additional controls (A-z).

Usage:  python s09b_extract_sensitivity_2.py <package_root>
Output: data/derived/sensitivity_extract_2.csv (+ .sha256) and its checks
"""
import csv
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
MASTER = ROOT / "data/lcf_lac_panel.csv"
SHA_REF = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
OUT = ROOT / "data/derived/sensitivity_extract_2.csv"
LOG = ROOT / "data/derived/sensitivity_extract_2_checks.txt"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
MEASURES = ["v2x_pubcorr", "v2excrptps", "v2exthftps", "v2clrspct", "v2cltrnslw", "v2svstterr",
            "v2x_rule", "v2x_corr", "v2x_execorr"]
SIGN = {m: (1.0 if m in ("v2x_pubcorr", "v2x_corr", "v2x_execorr") else -1.0) for m in MEASURES}
SUBW = {"sv_ta": ("wdi_agri_land_pct", 1961, 2023), "sv_co": ("wdi_trade_pct", 1962, 2023),
        "sv_rn": ("wdi_rents_pct", 1970, 2021), "sv_hi": ("wdi_hydro_pct", 1990, 2023),
        "sv_va": ("wdi_va_agr_pct", 1991, 2023)}
COLS = (["iso3", "anio", "ln_y_ppa2021", "ln_lcf_p", "ln_bc_tot", "ln_efp_tot", "u_panel21", "u_b10",
         "logit_se_mod"]
        + [f"z_{m}" for m in MEASURES] + MEASURES
        + [f"{m}_{s}" for m in MEASURES for s in ("codelow", "codehigh")]
        + [f"finst_snr_{m}" for m in MEASURES] + ["sv_svstterr", "wgi_cc"]
        + ["wdi_agri_land_pct", "wdi_trade_pct", "wdi_rents_pct", "wdi_hydro_pct", "wdi_va_agr_pct",
           "sv_ta", "sv_co", "sv_rn", "sv_hi", "sv_va"])
Y0, Y1 = 1960, 2023
TTO_REF, TOL = 0.0553, 5e-5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def num(v):
    return float(v) if v not in ("", None) else None


def is1(v):
    return v not in ("", None) and float(v) == 1.0


def stop(msg):
    raise SystemExit("Extraction stopped: " + msg)


def main():
    sha = sha256(MASTER)
    if sha != SHA_REF:
        stop(f"SHA-256 of the panel dataset differs from the reference: {sha}")
    with open(MASTER, encoding="utf-8", newline="") as f:
        rows_all = list(csv.DictReader(f))
    need = COLS + ["v2svstterr_sd"]
    missing = [c for c in need if c not in rows_all[0]]
    if missing:
        stop(f"columns not found in the base: {missing}")
    tto = {r["anio"]: r for r in rows_all if r["iso3"] == "TTO"}
    g = float(tto["2005"]["ln_y_ppa2021"]) - float(tto["2004"]["ln_y_ppa2021"])
    if abs(g - TTO_REF) > TOL:
        stop(f"TTO 2005 growth check failed: {g:.6f}")
    sel = [r for r in rows_all if r["iso3"] in PANEL and is1(r["u_panel21"]) and Y0 <= int(r["anio"]) <= Y1]
    sel.sort(key=lambda r: (PANEL.index(r["iso3"]), int(r["anio"])))
    if len(sel) != len(PANEL) * (Y1 - Y0 + 1):
        stop(f"unexpected number of rows: {len(sel)}")
    R = {(r["iso3"], int(r["anio"])): r for r in sel}
    lines = ["Extraction checks (s09b_extract_sensitivity_2.py)",
             f"panel dataset SHA-256 OK ({SHA_REF})", f"TTO 2005 growth: ln_y_ppa2021 {g:+.6f}"]

    e1 = 0.0
    for c in PANEL:
        for y in range(1961, 2024):
            r = R[(c, y)]
            vals = [num(r[k]) for k in ("ln_lcf_p", "ln_bc_tot", "ln_efp_tot")]
            if any(v is None for v in vals):
                stop(f"G1: missing footprint value in {c} {y}")
            e1 = max(e1, abs(vals[0] - (vals[1] - vals[2])))
    if e1 > 1e-12:
        stop(f"G1: identity error {e1:.3e}")
    lines.append(f"G1 ln_lcf_p = ln_bc_tot - ln_efp_tot, 1961-2023, 21 economies: max|err| {e1:.3e}")

    e2, zcount = 0.0, {}
    for m in MEASURES:
        have = []
        for c in PANEL:
            v = [num(R[(c, y)][m]) for y in range(1961, 2024)]
            z = [num(R[(c, y)][f"z_{m}"]) for y in range(1961, 2024)]
            complete = all(x is not None for x in v)
            if complete:
                mu = sum(v) / len(v)
                sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
            if not complete or sd == 0:
                if any(x is not None for x in z):
                    stop(f"G2: z_{m} present in {c} although the measure is incomplete or constant")
                continue
            if any(x is None for x in z):
                stop(f"G2: z_{m} missing in {c} although the measure is complete")
            for x, zz in zip(v, z):
                e2 = max(e2, abs(zz - SIGN[m] * (x - mu) / sd))
            for s in ("codelow", "codehigh"):
                if any(num(R[(c, y)][f"{m}_{s}"]) is None for y in range(1961, 2024)):
                    stop(f"G2: {m}_{s} missing in {c}")
            snr = {R[(c, y)][f"finst_snr_{m}"] for y in range(1961, 2024)}
            if len(snr) != 1 or "" in snr:
                stop(f"G5: finst_snr_{m} missing or not constant in {c}")
            have.append(c)
        zcount[m] = have
    if e2 > 1e-12:
        stop(f"G2: standardisation error {e2:.3e}")
    lines.append(f"G2 z_* reproduced from the measures: max|err| {e2:.3e}")
    for m in MEASURES:
        out = [c for c in PANEL if c not in zcount[m]]
        lines.append(f"   {m}: {len(zcount[m])} economies with z; without z: {' '.join(out) or 'none'}")
    lines.append("G5 finst_snr_* present and constant wherever z_* exists")

    for flag, (col, a, b) in SUBW.items():
        econ = []
        for c in PANEL:
            comp = all(num(R[(c, y)][col]) is not None for y in range(a, b + 1))
            for y in range(Y0, Y1 + 1):
                expect = comp and a <= y <= b
                if is1(R[(c, y)][flag]) != expect:
                    stop(f"G3: {flag} inconsistent in {c} {y}")
            if comp:
                econ.append(c)
        lines.append(f"G3 {flag} ({col}, {a}-{b}): {len(econ)} economies; out: "
                     f"{' '.join(c for c in PANEL if c not in econ) or 'none'}")
    sv = [c for c in PANEL if any(is1(R[(c, y)]["sv_svstterr"]) for y in range(1961, 2024))]
    lines.append(f"G3 sv_svstterr: {len(sv)} economies; out: {' '.join(c for c in PANEL if c not in sv)}")

    b10 = [c for c in PANEL if is1(R[(c, 1991)]["u_b10"])]
    if len(b10) != 10:
        stop(f"G4: u_b10 has {len(b10)} economies")
    for c in b10:
        if any(num(R[(c, y)]["logit_se_mod"]) is None for y in range(1991, 2024)):
            stop(f"G4: logit_se_mod missing in {c}")
    lines.append(f"G4 u_b10: {' '.join(b10)}; logit_se_mod complete in 1991-2023")
    wy = sorted({int(r["anio"]) for r in sel if num(r["wgi_cc"]) is not None})
    lines.append(f"wgi_cc: years with data {wy[0] if wy else '-'}-{wy[-1] if wy else '-'} ({len(wy)} years)")

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        w.writerows([[r[k] for k in COLS] for r in sel])
    s = sha256(OUT)
    open(str(OUT) + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{s}  sensitivity_extract_2.csv\n")
    lines.append(f"{len(sel)} rows, {len(COLS)} columns; sensitivity_extract_2.csv SHA-256 {s}")
    open(LOG, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
