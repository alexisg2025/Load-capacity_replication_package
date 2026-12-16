"""Revision stage R03 (ficha F-ED): sensitivity to the edition of the footprint accounts (2025 v1.0 against 2026 v1.0).

E1 revision metrics; E2 aggregate decomposition of the change; preparation of the alternative package roots used
to re-run specification (4) (E3), the curvature decomposition (E4) and the consumption LCF for 21 economies (E5)
with the unchanged estimation scripts; E6 is computed by r03b after those runs.
Usage:  python r03_edition_2025.py <package_root> <NEFBA2025_bulk_v1_0.xlsx> <alt_root_prefix>
"""
import csv, hashlib, math, shutil, sys
from pathlib import Path
import numpy as np
import openpyxl

ROOT, XLSX, ALT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT = ROOT / "results/revision/r03"; OUT.mkdir(parents=True, exist_ok=True)
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
CAN = ["BOL", "COL", "ECU", "PER"]

def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()

def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def write(p, rows, cols=None):
    cols = cols or list(rows[0])
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); w.writeheader(); w.writerows(rows)

# --- 2025 edition, 21 economies -------------------------------------------------------------
wb = openpyxl.load_workbook(XLSX, read_only=True)
it = wb["national_data"].iter_rows(values_only=True); h = next(it); ix = {k: i for i, k in enumerate(h)}
e25 = {}
for r in it:
    c, t = r[ix["country_ISO3"]], r[ix["year"]]
    if c in PANEL and 1960 <= t <= 2024:
        e25[(c, t)] = dict(bc=r[ix["biocap_total_gha"]], efp=r[ix["efp_total_gha"]], efc=r[ix["efc_total_gha"]],
                           pop=r[ix["pop_1000_persons"]], flag=r[ix["quality_flag"]])
p26 = {(r["iso3"], int(r["anio"])): r for r in read(ROOT / "data/lcf_lac_panel.csv")}
rows = []
for c in PANEL:
    for t in range(1961, 2025):
        a, b = e25[(c, t)], p26[(c, t)]
        rows.append(dict(iso3=c, anio=t, flag_e25=a["flag"], bc_e25=a["bc"], efp_e25=a["efp"], efc_e25=a["efc"],
                         pop_e25_miles=a["pop"], ln_bc_e25=math.log(a["bc"]), ln_efp_e25=math.log(a["efp"]),
                         ln_efc_e25=math.log(a["efc"]), ln_lcf_p_e25=math.log(a["bc"] / a["efp"]),
                         ln_lcf_c_e25=math.log(a["bc"] / a["efc"]),
                         ln_bc_e26=b["ln_bc_tot"], ln_efp_e26=b["ln_efp_tot"], ln_efc_e26=b["ln_efc_tot"],
                         ln_lcf_p_e26=b["ln_lcf_p"], pop_e26_miles=b["nefba_pop_miles"]))
(ROOT / "data/derived").mkdir(parents=True, exist_ok=True)
write(ROOT / "data/derived/edition2025.csv", rows)
E = {(r["iso3"], r["anio"]): r for r in rows}

# --- E1 revision metrics, 1961-2023 ---------------------------------------------------------
m = []
for c in PANEL:
    for v in ["bc", "efp", "lcf_p", "efc", "pop"]:
        a = np.array([math.log(float(E[(c, t)]["pop_e25_miles"])) if v == "pop" else float(E[(c, t)][f"ln_{v}_e25"]) for t in range(1961, 2024)])
        if v == "pop":
            b = np.array([math.log(float(E[(c, t)]["pop_e26_miles"])) for t in range(1961, 2024)])
        else:
            col = f"ln_{v}_e26"
            vals = [E[(c, t)][col] for t in range(1961, 2024)]
            if any(x == "" for x in vals):
                continue
            b = np.array([float(x) for x in vals])
        r_ = b - a
        da, db = np.diff(a), np.diff(b)
        m.append(dict(iso3=c, variable=v, mean_rev=f"{r_.mean():.4f}", sd_rev=f"{r_.std(ddof=1):.4f}",
                      max_abs_rev=f"{np.abs(r_).max():.4f}", corr_dln=f"{np.corrcoef(da, db)[0, 1]:.4f}",
                      dln_6123_e26=f"{100 * (b[-1] - b[0]):.2f}", dln_6123_e25=f"{100 * (a[-1] - a[0]):.2f}"))
write(OUT / "r03_E1_revisions.csv", m)

# --- E2 aggregate decomposition, point end years -------------------------------------------
def dec(c, t0, t1, ed):
    g = lambda t, k: float(E[(c, t)][k])
    if ed == "e25":
        lbc = lambda t: g(t, "ln_bc_e25"); lp = lambda t: math.log(g(t, "pop_e25_miles")); lf = lambda t: g(t, "ln_efp_e25") - math.log(1000 * g(t, "pop_e25_miles"))
    else:
        lbc = lambda t: g(t, "ln_bc_e26"); lp = lambda t: math.log(g(t, "pop_e26_miles")); lf = lambda t: g(t, "ln_efp_e26") - math.log(1000 * g(t, "pop_e26_miles"))
    cbc, cp, cf = lbc(t1) - lbc(t0), -(lp(t1) - lp(t0)), -(lf(t1) - lf(t0))
    return cbc + cp + cf, cbc, cp, cf

d26 = {(r["unidad"], r["subperiodo"]): r for r in read(ROOT / "results/decomposition/decomposition.csv")
       if r["version"] == "p" and r["tipo"] == "economia" and r["extremos"] == "puntual" and r["tabla"] == "T1"}
SP = {"P": (1961, 2023), "P1": (1961, 1990), "P2": (1990, 2023)}
out, err = [], 0.0
for sp, (t0, t1) in SP.items():
    for ed in ["e26", "e25"]:
        acc = {c: dec(c, t0, t1, ed) for c in PANEL}
        if ed == "e26":
            err = max(err, max(abs(acc[c][k] - float(d26[(c, sp)][f])) for c in PANEL
                               for k, f in enumerate(["d_lnlcf", "c_bc", "c_pob", "c_ef"])))
        for c in PANEL:
            out.append(dict(edition=ed, period=f"{t0}-{t1}", unit=c, d_lnlcf=f"{100*acc[c][0]:.2f}", c_bc=f"{100*acc[c][1]:.2f}",
                            c_pob=f"{100*acc[c][2]:.2f}", c_ef=f"{100*acc[c][3]:.2f}"))
        for b, mem in [("CAN", CAN), ("ALC-21", PANEL)]:
            mv = [sum(acc[c][k] for c in mem) / len(mem) for k in range(4)]
            out.append(dict(edition=ed, period=f"{t0}-{t1}", unit=b + " mean", d_lnlcf=f"{100*mv[0]:.2f}", c_bc=f"{100*mv[1]:.2f}",
                            c_pob=f"{100*mv[2]:.2f}", c_ef=f"{100*mv[3]:.2f}"))
write(OUT / "r03_E2_decomposition.csv", out)

# --- alternative package roots for E3-E5 ----------------------------------------------------
est = read(ROOT / "data/derived/estimation_extract.csv")
comp = read(ROOT / "data/derived/components_extract.csv")
for name, col in [("prod", "ln_lcf_p_e25"), ("cons", "ln_lcf_c_e25")]:
    alt = Path(f"{ALT}_{name}")
    if alt.exists(): shutil.rmtree(alt)
    shutil.copytree(ROOT / "results", alt / "results")
    (alt / "data/derived").mkdir(parents=True)
    rs = []
    for r in est:
        r = dict(r); t = int(r["anio"])
        if t >= 1961: r["ln_lcf_p"] = repr(float(E[(r["iso3"], t)][col]))
        rs.append(r)
    write(alt / "data/derived/estimation_extract.csv", rs, list(est[0]))
    rc = []
    for r in comp:
        r = dict(r); t = int(r["anio"])
        if t >= 1961:
            e = E[(r["iso3"], t)]
            efx = "efp_e25" if name == "prod" else "efc_e25"
            r.update(ln_bc_tot=repr(float(e["ln_bc_e25"])), ln_efp_tot=repr(math.log(float(e[efx]))),
                     ln_lcf_p=repr(float(e[col])), nefba_pop_miles=repr(float(e["pop_e25_miles"])),
                     efp_tot_gha=repr(float(e[efx])), efp_pc_gha=repr(float(e[efx]) / (1000 * float(e["pop_e25_miles"]))),
                     ln_efc_tot=repr(float(e["ln_efc_e25"])), ln_lcf_c=repr(float(e["ln_lcf_c_e25"])), u_ac12="1")
        rc.append(r)
    write(alt / "data/derived/components_extract.csv", rc, list(comp[0]))

src = [dict(source="National Ecological Footprint and Biocapacity Accounts, 2025 Edition", version="1.0",
            release="2025-04-22", licence="CC BY-SA 4.0", url="https://footprint.info.yorku.ca/data/",
            file=XLSX.name, sha256=sha(XLSX))]
write(OUT / "r03_source.csv", src)
print(f"E2 check: 2026 recomputation against decomposition.csv, max|diff| = {err:.2e}")
print(f"source SHA-256 {src[0]['sha256']}")
