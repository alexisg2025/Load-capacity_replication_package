"""Revision stage R06: full turning-point report for every curve of the revision (supplement and Appendix A).

For each economy and variant: b1, b2 and their covariance, sample range, turning point, Fieller interval (90 %,
c = 1.645, as in specification (4)), slopes at the ends of the sample with standard errors and t statistics, and
the Lind-Mehlum decisions with 1.645 and with the reference c_iZ.  No new specification is estimated.

  extracted      A, S-D1, S-V4, Y^R, A-c (2026 edition), F-ING and JAM/SLV/VEN: read from the stored package
                 results (all fields already there).
  re-estimated   2025 edition (production and consumption, 1961-2023), 1961-2022 window (both editions), energy
                 and the seven urbanisation variants: the same calls to fmols.fm_unit as r03, r03c, r05 and r05d,
                 exporting the fields those stages did not keep.  The script stops unless b2 (4 decimals),
                 t(x_min), t(x_max) (2 decimals), the shape and both decisions reproduce the stored tables.

Usage:  python r06_curve_details.py <package_root> <rev_tables_dir> <OWID_energy_data.csv> <urban_share_WDI.csv>
        (package_root/data/derived must contain estimation_extract.csv, edition2025.csv and the three wup_*.csv)
"""
import csv, math, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT, REV, OWID, URB = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(ROOT / "code"))
import fmols as g
OUT = REV
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
Z05 = stats.norm.ppf(0.95)
log = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)


def stop(msg):
    say("STOP:", msg); (OUT / "r06_validation.txt").write_text("\n".join(log) + "\n", encoding="utf-8"); sys.exit(1)


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def shape(b2, inside):
    return ("U, vertex inside" if inside else "convex, vertex outside") if b2 > 0 else ("concave" if inside else "concave, vertex outside")


def fieller(b, V, c):
    """Same algebra as fieller_c in s07c_estimation.py."""
    b1, b2 = b[0], b[1]
    v11, v12, v22 = V[0, 0], V[0, 1], V[1, 1]
    A2 = 4 * (b2 ** 2 - c ** 2 * v22); B = 4 * (b1 * b2 - c ** 2 * v12); C = b1 ** 2 - c ** 2 * v11
    disc = B ** 2 - 4 * A2 * C
    if abs(A2) < 1e-300:
        return ("two_rays" if B != 0 else "real_line", -C / B if B else -np.inf, -C / B if B else np.inf)
    if A2 > 0:
        if disc < 0:
            return ("empty", np.nan, np.nan)
        s = math.sqrt(disc); r1, r2 = (-B - s) / (2 * A2), (-B + s) / (2 * A2)
        return ("bounded", min(r1, r2), max(r1, r2))
    if disc <= 0:
        return ("real_line", -np.inf, np.inf)
    s = math.sqrt(disc); r1, r2 = (-B - s) / (2 * A2), (-B + s) / (2 * A2)
    return ("two_rays", min(r1, r2), max(r1, r2))


def usd(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if v == -np.inf:
        return "0"
    if v == np.inf or v > 700:
        return "inf"
    e = math.exp(v)
    return f"{e:.0f}" if e < 1e9 else f"{e:.3e}"


COLS = ["family", "variant", "iso3", "window", "T", "source", "b1", "b2", "se_b1", "se_b2", "cov_b1b2",
        "y_min_usd", "y_max_usd", "turning_point_usd", "vertex_inside", "shape", "fieller_type", "fieller_lo_usd",
        "fieller_hi_usd", "s_xmin", "se_s_xmin", "t_xmin", "s_xmax", "se_s_xmax", "t_xmax", "c_ref", "c_ref_source",
        "rejects_c_ref", "rejects_1645"]


def row_from_fit(family, variant, c, window, T, b, V, xlo, xhi, cref, csrc):
    tp = -b[0] / (2 * b[1]); inside = bool(xlo <= tp <= xhi)
    sl = []
    for x in (xlo, xhi):
        r_ = np.array([1.0, 2 * x]); v = float(r_ @ b[:2]); se = math.sqrt(max(float(r_ @ V[:2, :2] @ r_), 0.0))
        sl.append((v, se, v / se))
    fk, flo, fhi = fieller(b, V, Z05)
    return dict(family=family, variant=variant, iso3=c, window=window, T=T, source="re-estimated",
                b1=f"{b[0]:.4f}", b2=f"{b[1]:.4f}", se_b1=f"{math.sqrt(V[0, 0]):.4f}", se_b2=f"{math.sqrt(V[1, 1]):.4f}",
                cov_b1b2=f"{V[0, 1]:.6f}", y_min_usd=f"{math.exp(xlo):.0f}", y_max_usd=f"{math.exp(xhi):.0f}",
                turning_point_usd=usd(tp), vertex_inside=inside, shape=shape(b[1], inside), fieller_type=fk,
                fieller_lo_usd=usd(flo), fieller_hi_usd=usd(fhi),
                s_xmin=f"{sl[0][0]:.4f}", se_s_xmin=f"{sl[0][1]:.4f}", t_xmin=f"{sl[0][2]:.2f}",
                s_xmax=f"{sl[1][0]:.4f}", se_s_xmax=f"{sl[1][1]:.4f}", t_xmax=f"{sl[1][2]:.2f}",
                c_ref=f"{cref:.2f}", c_ref_source=csrc,
                rejects_c_ref=bool(sl[0][2] < -cref and sl[1][2] > cref),
                rejects_1645=bool(sl[0][2] < -Z05 and sl[1][2] > Z05))


def row_from_stored(family, variant, r, cref=None, csrc="own zone", rej=None):
    b2 = float(r["b2"]); inside = str(r["giro_dentro"]) == "True"
    c = float(r["c_iZ"]) if cref is None else cref
    tl, th = float(r["t_s_xmin"]), float(r["t_s_xmax"])
    tp = float(r["ln_y_giro"])
    return dict(family=family, variant=variant, iso3=r["iso3"], window=f"{int(r.get('anio_ini', 0)) or ''}", T=r["T"],
                source="extracted", b1=f"{float(r['b1']):.4f}", b2=f"{b2:.4f}", se_b1=f"{float(r['se_b1']):.4f}",
                se_b2=f"{float(r['se_b2']):.4f}", cov_b1b2=f"{float(r['cov_b1b2']):.6f}",
                y_min_usd=f"{float(r['y_min_usd']):.0f}", y_max_usd=f"{float(r['y_max_usd']):.0f}",
                turning_point_usd=usd(tp), vertex_inside=inside, shape=shape(b2, inside), fieller_type=r["fieller_tipo"],
                fieller_lo_usd=usd(float(r["fieller_lo_ln"])), fieller_hi_usd=usd(float(r["fieller_hi_ln"])),
                s_xmin=f"{float(r['s_xmin']):.4f}", se_s_xmin=f"{float(r['se_s_xmin']):.4f}", t_xmin=f"{tl:.2f}",
                s_xmax=f"{float(r['s_xmax']):.4f}", se_s_xmax=f"{float(r['se_s_xmax']):.4f}", t_xmax=f"{th:.2f}",
                c_ref=f"{c:.2f}", c_ref_source=csrc,
                rejects_c_ref=(r["lm_rechaza_ciZ"] == "True") if rej is None else rej,
                rejects_1645=r["lm_rechaza_1645"] == "True")


def check(tag, mine, ref, fields):
    """mine, ref: dicts keyed by iso3; fields: list of (mine_key, ref_key, kind)."""
    n = 0
    for c, m in mine.items():
        if c not in ref:
            stop(f"{tag}: {c} missing in the stored table")
        for a, b, kind in fields:
            x, y = m[a], ref[c][b]
            if kind == "f4":
                ok = f"{float(x):.4f}" == f"{float(y):.4f}"
            elif kind == "f2":
                ok = f"{float(x):.2f}" == f"{float(y):.2f}"
            else:
                ok = str(x) == str(y)
            if not ok:
                stop(f"{tag}: {c} {a}={x} against stored {b}={y}")
            n += 1
    say(f"{tag}: {len(mine)} economies, {n} comparisons, all identical")


rows = []
est = {(r["iso3"], int(r["anio"])): r for r in read(ROOT / "data/derived/estimation_extract.csv")}
E25 = {(r["iso3"], int(r["anio"])): r for r in read(ROOT / "data/derived/edition2025.csv")}
A = {r["iso3"]: r for r in read(ROOT / "results/estimation/A_pais.csv") if r["espec"] == "A"}
zfm = {c: A[c]["z_fm"] == "True" for c in A}
cA = {c: float(A[c]["c_iZ"]) for c in A}
win = lambda r: f"1961-{1960 + int(r['T'])}"

# ---- extracted families -------------------------------------------------------------------------------
for c in PANEL:
    rr = row_from_stored("A", "A (reference)", A[c]); rr["window"] = win(A[c]); rows.append(rr)
for r in read(ROOT / "results/estimation/sens_pais.csv"):
    c = r["iso3"]; t_ = (float(r["t_s_xmin"]), float(r["t_s_xmax"]))
    rr = row_from_stored("F1", r["espec"], r, cref=cA[c], csrc="c_iZ of A",
                         rej=bool(t_[0] < -cA[c] and t_[1] > cA[c]))
    rr["window"] = "1961-2023" if r["espec"] == "S-D1" else "1961-2019"; rows.append(rr)
for r in read(ROOT / "results/curvature/curvature_own.csv"):
    if r["dependiente"] == "Y^R":
        rr = row_from_stored("F1", "Y^R = ln BC - ln f", r); rr["window"] = win(r); rows.append(rr)
for r in read(ROOT / "results/components/Ac_pais.csv"):
    if r["dependiente"] == "ln LCF^c":
        rr = row_from_stored("F1", "A-c, consumption, 2026 edition", r); rr["window"] = win(r); rows.append(rr)
for r in read(REV / "ing_sim/ING_pais.csv"):
    rr = row_from_stored("ING", "total income, X = ln y + ln P", r); rr["window"] = win(r); rows.append(rr)
for u in ["JAM", "SLV", "VEN", "VEN_MPD"]:
    r = read(ROOT / f"results/audit/unit_{u}.csv")[0]
    b1, b2 = float(r["b1"]), float(r["b2"]); xlo, xhi = math.log(float(r["y_min"])), math.log(float(r["y_max"]))
    rows.append(dict(family="F1", variant="units outside the balanced panel", iso3=r["unidad"], window=r["ventana"],
                     T=r["T"], source="extracted", b1=f"{b1:.4f}", b2=f"{b2:.4f}", se_b1="", se_b2=f"{float(r['se_b2']):.4f}",
                     cov_b1b2="", y_min_usd=f"{float(r['y_min']):.0f}", y_max_usd=f"{float(r['y_max']):.0f}",
                     turning_point_usd=f"{float(r['giro_usd']):.0f}", vertex_inside=r["giro_dentro"] == "True",
                     shape=shape(b2, r["giro_dentro"] == "True"), fieller_type=r["fieller_1645"],
                     fieller_lo_usd=f"{float(r['f1645_lo']):.0f}" if r["f1645_lo"] not in ("", "inf") else r["f1645_lo"],
                     fieller_hi_usd=f"{float(r['f1645_hi']):.0f}" if r["f1645_hi"] not in ("", "inf") else r["f1645_hi"],
                     s_xmin=f"{b1 + 2 * b2 * xlo:.4f}", se_s_xmin="", t_xmin=f"{float(r['t_xmin']):.2f}",
                     s_xmax=f"{b1 + 2 * b2 * xhi:.4f}", se_s_xmax="", t_xmax=f"{float(r['t_xmax']):.2f}",
                     c_ref=f"{float(r['c_iZ']):.2f}", c_ref_source="own zone", rejects_c_ref=r["rechaza_ciZ"] == "True",
                     rejects_1645=r["rechaza_1645"] == "True"))

# validation of the extracted families against the revision tables
ext = [r for r in rows if r["source"] == "extracted"]
ref = {r["iso3"]: r for r in read(REV / "r01_coefficients.csv")}
check("A vs r01_coefficients", {r["iso3"]: r for r in ext if r["family"] == "A"}, ref, [("b1", "b1", "f4"), ("b2", "b2", "f4")])
d = read(REV / "r01_deterministics.csv")
for sp in ["S-D1", "S-V4"]:
    check(f"{sp} vs r01_deterministics", {r["iso3"]: r for r in ext if r["variant"] == sp},
          {r["iso3"]: r for r in d if r["spec"] == sp},
          [("b2", "b2_spec", "f4"), ("t_xmin", "t_xmin", "f2"), ("t_xmax", "t_xmax", "f2"), ("shape", "shape_spec", "s"),
           ("rejects_c_ref", "rejects_ciZ_of_A", "s"), ("rejects_1645", "rejects_1645", "s")])
for var, f, dep in [("Y^R = ln BC - ln f", "r01_yr_curve.csv", "Y^R"), ("A-c, consumption, 2026 edition", "r01_consumption.csv", "ln LCF^c")]:
    check(f"{var} vs {f}", {r["iso3"]: r for r in ext if r["variant"] == var},
          {r["iso3"]: r for r in read(REV / f) if r["dependent"] == dep},
          [("b2", "b2", "f4"), ("t_xmin", "t_s_xmin", "f2"), ("t_xmax", "t_s_xmax", "f2"), ("shape", "shape", "s"),
           ("rejects_c_ref", "lm_rechaza_ciZ", "s"), ("rejects_1645", "lm_rechaza_1645", "s")])
check("F-ING vs r04_ing_curves", {r["iso3"]: r for r in ext if r["family"] == "ING"},
      {r["iso3"]: r for r in read(REV / "r04_ing_curves.csv")},
      [("b2", "theta2", "f4"), ("t_xmin", "t_xmin", "f2"), ("t_xmax", "t_xmax", "f2"), ("shape", "shape_ING", "s"),
       ("rejects_c_ref", "rejects_ciZ", "s"), ("rejects_1645", "rejects_1645", "s")])
ex = {r["unit"].replace("VEN_MPD", "VEN_MPD"): r for r in read(REV / "r01_extra_slopes.csv")}
check("JAM/SLV/VEN vs r01_extra_slopes", {r["iso3"]: r for r in ext if r["variant"] == "units outside the balanced panel"},
      {("VEN_MPD" if k == "VEN_MPD" else k): v for k, v in ex.items()},
      [("b2", "b2", "f4"), ("s_xmin", "s_xmin", "f4"), ("s_xmax", "s_xmax", "f4"), ("t_xmin", "t_xmin", "f2"), ("t_xmax", "t_xmax", "f2")])

# ---- re-estimated: 2025 edition, 1961-2023 (r03 + package s07c) ----------------------------------------
E35 = read(REV / "r03_E3_E5_curves.csv")
for tag, col, cmp in [("production, 2025 edition", "ln_lcf_p_e25", "production: 2025 vs 2026"),
                      ("consumption, 2025 edition", "ln_lcf_c_e25", "consumption: 2025 (21) vs 2026 (12)")]:
    stored = {r["iso3"]: r for r in E35 if r["comparison"] == cmp}
    mine = {}
    for c in PANEL:
        yrs = list(range(1960, 2024))
        y = np.array([np.nan] + [float(E25[(c, t)][col]) for t in yrs[1:]])
        x = np.array([float(est[(c, t)]["ln_y_ppa2021"]) for t in yrs]); z = np.array([float(est[(c, t)]["v2x_pubcorr"]) for t in yrs])
        r = g.fm_unit(y, x, z[:, None], q=2, det="ct", kernel="bartlett", rule="andrews", z_fm=zfm[c], years=np.array(yrs[1:]))
        xs = r["x"]
        rr = row_from_fit("ED", tag, c, "1961-2023", r["T"], r["theta"], r["V"], float(xs.min()), float(xs.max()),
                          float(stored[c]["c_iZ_e25"]), "own zone, 2025 edition")
        mine[c] = rr; rows.append(rr)
    check(f"{tag} vs r03_E3_E5_curves", mine, stored,
          [("b2", "b2_e25", "f4"), ("t_xmin", "t_xmin_e25", "f2"), ("t_xmax", "t_xmax_e25", "f2"), ("shape", "shape_e25", "s"),
           ("rejects_c_ref", "rejects_ciZ_e25", "s"), ("rejects_1645", "rejects_1645_e25", "s")])

# ---- re-estimated: 1961-2022 window, both editions (r03c) ----------------------------------------------
W = read(REV / "r03_E3_window_1961_2022.csv")
for ed in ["e26", "e25"]:
    stored = {r["iso3"]: r for r in W if r["edition"] == ed}
    mine = {}
    for c in PANEL:
        yrs = list(range(1960, 2023))
        y = np.array([np.nan] + [float(est[(c, t)]["ln_lcf_p"]) if ed == "e26" else float(E25[(c, t)]["ln_lcf_p_e25"]) for t in yrs[1:]])
        x = np.array([float(est[(c, t)]["ln_y_ppa2021"]) for t in yrs]); z = np.array([float(est[(c, t)]["v2x_pubcorr"]) for t in yrs])
        r = g.fm_unit(y, x, z[:, None], q=2, det="ct", z_fm=zfm[c])
        xs = r["x"]
        rr = row_from_fit("ED", f"1961-2022 window, {'2026' if ed == 'e26' else '2025'} edition", c, "1961-2022", r["T"],
                          r["theta"], r["V"], float(xs.min()), float(xs.max()), cA[c], "c_iZ of A")
        mine[c] = rr; rows.append(rr)
    check(f"1961-2022 {ed} vs r03_E3_window_1961_2022", mine, stored,
          [("b2", "b2", "f4"), ("t_xmin", "t_xmin", "f2"), ("t_xmax", "t_xmax", "f2"), ("shape", "shape", "s"),
           ("rejects_c_ref", "rejects_ciZ_A", "s"), ("rejects_1645", "rejects_1645", "s")])

# ---- re-estimated: energy and urbanisation (r05, r05d) -------------------------------------------------
def read_urban(path):
    """Long file (iso3, year, value) or the WDI bulk CSV (wide, four header lines, 'Country Code'), as in r05."""
    txt = Path(path).read_text(encoding="utf-8-sig").splitlines()
    if txt and txt[0].lower().startswith("iso3"):
        return {(r["iso3"], int(r["year"])): float(r["value"]) for r in csv.DictReader(txt) if r["value"]}
    start = next(i for i, l in enumerate(txt) if l.startswith('"Country Name"') or l.startswith("Country Name"))
    out = {}
    for r in csv.DictReader(txt[start:]):
        for k, v in r.items():
            if k and k.strip().isdigit() and v not in ("", None):
                out[(r["Country Code"], int(k))] = float(v)
    return out

controls = {}
controls["ln_energy_pc"] = {(r["iso_code"], int(r["year"])): math.log(float(r["energy_per_capita"]))
                            for r in read(OWID) if r["iso_code"] in PANEL and r["energy_per_capita"] not in ("", None)}
uw = {k: v for k, v in read_urban(URB).items() if k[0] in PANEL}
controls["urban_logit"] = {k: math.log(v / (100.0 - v)) for k, v in uw.items()}
controls["urban_level"] = uw
long_ = lambda n: {(r["iso3"], int(r["year"])): float(r["value"]) for r in read(ROOT / "data/derived" / n)}
sh, ct_, de = long_("wup_cities_share.csv"), long_("wup_citytown_share.csv"), long_("wup_city_density.csv")
lg = lambda d: {k: math.log(v / (100.0 - v)) for k, v in d.items()}
controls.update({"cities_logit": lg(sh), "cities_level": sh, "citytown_logit": lg(ct_), "citytown_level": ct_,
                 "city_density_ln": {k: math.log(v) for k, v in de.items()}})
LABEL = {"ln_energy_pc": ("CTRL-E", "energy use per capita (ln)"),
         "urban_logit": ("CTRL-U", "urban share, WDI (logit)"), "urban_level": ("CTRL-U", "urban share, WDI (level)"),
         "cities_logit": ("CTRL-U", "share in cities, DEGURBA (logit)"), "cities_level": ("CTRL-U", "share in cities, DEGURBA (level)"),
         "citytown_logit": ("CTRL-U", "share in cities and towns, DEGURBA (logit)"),
         "citytown_level": ("CTRL-U", "share in cities and towns, DEGURBA (level)"),
         "city_density_ln": ("CTRL-U", "city population density (ln)")}
S05 = read(REV / "r05_controls.csv") + read(REV / "r05d_controls_wup.csv")
for name, ctl in controls.items():
    stored = {r["iso3"]: r for r in S05 if r["control"] == name}
    mine = {}
    for c in PANEL:
        t0 = min(t for t in range(1960, 2024) if (c, t) in ctl)
        if not all((c, t) in ctl for t in range(t0, 2024)):
            stop(f"{name}: gap in the control for {c}")
        yrs = list(range(t0, 2024))
        y = np.array([float(est[(c, t)]["ln_lcf_p"]) if t >= 1961 else np.nan for t in yrs])
        x = np.array([float(est[(c, t)]["ln_y_ppa2021"]) for t in yrs])
        Zm = np.column_stack([np.array([float(est[(c, t)]["v2x_pubcorr"]) for t in yrs]), np.array([ctl[(c, t)] for t in yrs])])
        r = g.fm_unit(y, x, Zm, q=2, det="ct", kernel="bartlett", rule="andrews", z_fm=zfm[c])
        xs = r["x"]
        fam, lab = LABEL[name]
        rr = row_from_fit(fam, lab, c, f"{t0 + 1}-2023", r["T"], r["theta"], r["V"], float(xs.min()), float(xs.max()),
                          cA[c], "c_iZ of A")
        mine[c] = rr; rows.append(rr)
    check(f"{name} vs r05/r05d", mine, stored,
          [("b2", "b2", "f4"), ("t_xmin", "t_xmin", "f2"), ("t_xmax", "t_xmax", "f2"), ("shape", "shape", "s"),
           ("window", "window", "s"), ("rejects_c_ref", "rejects_ciZ_A", "s"), ("rejects_1645", "rejects_1645", "s")])

# ---- deterministic terms reported in the v0.9 appendix: S-R1 (extracted) and quadratic trend (re-estimated) --------
P1 = [r for r in read(ROOT / "results/sensitivity/P1_pais.csv") if r["espec"] == "S-R1"]
mine = {}
for r in P1:
    rr = dict(r, giro_dentro=r["giro_dentro"], c_iZ=r["c_iZ_A"], lm_rechaza_ciZ=r["lm_rechaza_ciZ_A_ref"],
              y_min_usd=math.exp(float(r["x_min"])), y_max_usd=math.exp(float(r["x_max"])))
    o = row_from_stored("F1", "S-R1, step in 2000 (ECU)", rr, cref=float(r["c_iZ_A"]), csrc="c_iZ of A")
    o["window"] = f"{int(r['anio_inicial']) + 1}-{r['anio_final']}"; mine[r["iso3"]] = o; rows.append(o)
check("S-R1 vs TA1_pais", mine, {r["iso3"]: r for r in read(ROOT / "results/sensitivity/TA1_pais.csv") if r["especificacion"] == "S-R1"},
      [("b2", "b2", "f4"), ("t_xmin", "t_s_xmin", "f2"), ("t_xmax", "t_s_xmax", "f2"), ("rejects_1645", "lm_rechaza_1645", "s")])

argv0 = list(sys.argv)
import s10g_sim_alt_estimators as SALT
sys.argv = argv0
T2 = {r["iso3"]: r for r in read(ROOT / "results/robustness/t2_aplicacion.csv")}
mine = {}
for c in PANEL:
    yrs = range(1960, 2024)
    y = np.array([float(est[(c, t)]["ln_lcf_p"]) if est[(c, t)]["ln_lcf_p"] else np.nan for t in yrs])
    x = np.array([float(est[(c, t)]["ln_y_ppa2021"]) for t in yrs]); z = np.array([float(est[(c, t)]["v2x_pubcorr"]) for t in yrs])
    b, V, xs, e = SALT.EST["t2"](y, x, z, zfm[c])
    cc = float(T2[c]["c"])
    rr = row_from_fit("F1", "quadratic trend (t2), re-simulated c", c, "1961-2023", len(xs), b, V, float(xs.min()), float(xs.max()),
                      cc, "own zone, re-simulated for t2")
    mine[c] = rr; rows.append(rr)
ref = T2
check("t2 vs t2_aplicacion", mine, ref,
      [("b2", "b2", "f4"), ("t_xmin", "t_xmin", "f2"), ("t_xmax", "t_xmax", "f2"),
       ("rejects_c_ref", "rechaza_c", "s"), ("rejects_1645", "rechaza_1645", "s")])

with open(OUT / "r06_curve_details.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n"); w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in COLS})
say(f"r06_curve_details.csv: {len(rows)} rows, {len({(r['family'], r['variant']) for r in rows})} variants")
(OUT / "r06_validation.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
