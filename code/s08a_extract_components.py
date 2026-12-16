"""Extraction of the estimation file of the components (ln BC^tot, ln EF^p,tot, ln EF^c,tot,
population of the accounts, consumption LCF, self-employment and window flags).

Usage:  python s08a_extract_components.py <package_root>
Output: data/derived/components_extract.csv (+ .sha256) and components_extract_checks.txt
"""
import csv
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
MASTER = ROOT / "data/lcf_lac_panel.csv"
SHA_REF = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
OUT = ROOT / "data/derived/components_extract.csv"
LOG = ROOT / "data/derived/components_extract_checks.txt"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
COLS = ["iso3", "anio", "ln_y_ppa2021", "v2x_pubcorr", "v_principal", "v_sv2", "u_ac12", "u_b10",
        "ln_bc_tot", "ln_efp_tot", "ln_lcf_p", "nefba_pop_miles", "efp_tot_gha", "efp_pc_gha",
        "ln_lcf_c", "ln_efc_tot", "logit_se_mod"]
Y0, Y1 = 1960, 2023
TTO_REF, TTO_WDI_REF, TOL = 0.0553, 0.0988, 5e-5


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


def main():
    sha = sha256(MASTER)
    if sha != SHA_REF:
        stop(f"SHA-256 of the panel dataset differs from the reference: {sha}")
    with open(MASTER, encoding="utf-8", newline="") as f:
        rows_all = list(csv.DictReader(f))
    missing_cols = [c for c in COLS + ["u_panel21", "ln_y_ppa2021_wdi"] if c not in rows_all[0]]
    if missing_cols:
        stop(f"columns not found in the base: {missing_cols}")
    tto = {r["anio"]: r for r in rows_all if r["iso3"] == "TTO"}
    g = float(tto["2005"]["ln_y_ppa2021"]) - float(tto["2004"]["ln_y_ppa2021"])
    gw = float(tto["2005"]["ln_y_ppa2021_wdi"]) - float(tto["2004"]["ln_y_ppa2021_wdi"])
    if abs(g - TTO_REF) > TOL or abs(gw - TTO_WDI_REF) > TOL:
        stop(f"TTO 2005 growth check failed: ln_y_ppa2021 {g:.6f}, wdi {gw:.6f}")
    sel = [r for r in rows_all
           if r["iso3"] in PANEL and r["u_panel21"] == "1" and Y0 <= int(r["anio"]) <= Y1]
    sel.sort(key=lambda r: (PANEL.index(r["iso3"]), int(r["anio"])))
    if len(sel) != len(PANEL) * (Y1 - Y0 + 1):
        stop("unexpected number of rows")
    ac = sorted({r["iso3"] for r in sel if r["u_ac12"] == "1"}, key=PANEL.index)
    b10 = sorted({r["iso3"] for r in sel if r["u_b10"] == "1"}, key=PANEL.index)
    if len(ac) != 12:
        stop(f"u_ac12 has {len(ac)} economies")
    if len(b10) != 10:
        stop(f"u_b10 has {len(b10)} economies")
    e1 = e3 = e4 = e5 = 0.0
    logit1990 = []
    for r in sel:
        c, yr = r["iso3"], int(r["anio"])
        if num(r["ln_y_ppa2021"]) is None or num(r["v2x_pubcorr"]) is None:
            stop(f"E7: missing income or v2x_pubcorr in {c} {yr}")
        if yr >= 1961:
            need = ["ln_bc_tot", "ln_efp_tot", "ln_lcf_p", "nefba_pop_miles", "efp_tot_gha", "efp_pc_gha"]
            if any(num(r[k]) is None for k in need):
                stop(f"missing component value in {c} {yr}")
            bc, ef, lcf = num(r["ln_bc_tot"]), num(r["ln_efp_tot"]), num(r["ln_lcf_p"])
            pop = num(r["nefba_pop_miles"])
            if pop <= 0:
                stop(f"E2: non-positive population in {c} {yr}")
            e1 = max(e1, abs(lcf - (bc - ef)))
            e3 = max(e3, abs(math.log(num(r["efp_tot_gha"])) - ef))
            e4 = max(e4, abs(num(r["efp_tot_gha"]) / (1000.0 * pop) - num(r["efp_pc_gha"])))
            if c in ac:
                if num(r["ln_lcf_c"]) is None or num(r["ln_efc_tot"]) is None:
                    stop(f"E5: missing consumption value in {c} {yr}")
                e5 = max(e5, abs(num(r["ln_lcf_c"]) - (bc - num(r["ln_efc_tot"]))))
        if c in b10:
            if 1991 <= yr <= 2023 and num(r["logit_se_mod"]) is None:
                stop(f"E6: missing logit_se_mod in {c} {yr}")
            if yr == 1990 and num(r["logit_se_mod"]) is not None:
                logit1990.append(c)
    if e1 > 1e-12:
        stop(f"E1: identity error {e1:.3e}")
    if e3 > 1e-12:
        stop(f"E3: ln(efp_tot_gha) differs from ln_efp_tot by {e3:.3e}")
    if e4 > 0.005 + 1e-12:
        stop(f"E4: per capita footprint differs from the published value by {e4:.4f}")
    if e5 > 1e-12:
        stop(f"E5: consumption identity error {e5:.3e}")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLS)
        w.writerows([[r[k] for k in COLS] for r in sel])
    s = sha256(OUT)
    open(str(OUT) + ".sha256", "w", encoding="utf-8", newline="\n").write(f"{s}  components_extract.csv\n")
    lines = [
        "Extraction checks (s08a_extract_components.py)",
        f"panel dataset SHA-256 OK ({SHA_REF})",
        f"TTO 2005 growth: ln_y_ppa2021 {g:+.6f}; ln_y_ppa2021_wdi {gw:+.6f}",
        f"E1 identity ln_lcf_p = ln_bc_tot - ln_efp_tot, 1961-2023, 21 economies: max|err| {e1:.3e}",
        "E2 ln Pob = ln(1000 * nefba_pop_miles): complete and positive in 1961-2023",
        f"E3 |ln(efp_tot_gha) - ln_efp_tot|: max {e3:.3e}",
        f"E4 |efp_tot_gha / Pob - efp_pc_gha| (published, rounded): max {e4:.5f}",
        f"E5 consumption identity, u_ac12 ({len(ac)}: {' '.join(ac)}): max|err| {e5:.3e}",
        f"E6 logit_se_mod complete in 1991-2023, u_b10 ({len(b10)}: {' '.join(b10)}); "
        f"value in 1990 present in: {' '.join(logit1990) if logit1990 else 'none'}",
        "E7 ln_y_ppa2021 and v2x_pubcorr complete in 1960-2023",
        f"{len(sel)} rows, {len(COLS)} columns; components_extract.csv SHA-256 {s}",
    ]
    open(LOG, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
