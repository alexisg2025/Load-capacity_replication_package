"""Revision stage R05 (ficha F-CTRL): specification (4) with one additional control at a time, compared with
specification (4) re-estimated in the same window without the control.

Controls: ln of primary energy consumption per capita (kWh per person, Our World in Data energy dataset,
`energy_per_capita`); urban population share (WDI SP.URB.TOTL.IN.ZS) in logit and in level, when the file is
supplied.  The additional control enters as an integrated regressor next to the corruption index, with the
same fully modified treatment (z_fm of the economy).  Lind-Mehlum is descriptive: 1.645 and, as reference,
the c_iZ of specification (4).  Complementary (energy only): elasticity of the production carbon footprint
with respect to energy use in the same specification.

Usage:  python r05_controls.py <package_root> <OWID_energy_data.csv> [<urban_share.csv: iso3,year,value>]
"""
import csv, math, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(sys.argv[1]); OWID = Path(sys.argv[2]); URB = Path(sys.argv[3]) if len(sys.argv) > 3 else None
sys.path.insert(0, str(ROOT / "code"))
import fmols as g
OUT = ROOT / "results/revision/r05"; OUT.mkdir(parents=True, exist_ok=True)
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
Z05 = stats.norm.ppf(0.95)

def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

est = {(r["iso3"], int(r["anio"])): r for r in read(ROOT / "data/derived/estimation_extract.csv")}
A = {r["iso3"]: r for r in read(ROOT / "results/estimation/A_pais.csv") if r["espec"] == "A"}
zfm = {r["iso3"]: r["z_fm"] == "True" for r in A.values()}
carb = {(r["country_ISO3"], int(r["year"])): float(r["efp_carbon_gha"]) for r in read(ROOT / "data/lcf_lac_landtype.csv")
        if r["efp_carbon_gha"] not in ("", None)}

controls = {}
en = {}
for r in read(OWID):
    if r["iso_code"] in PANEL and r["energy_per_capita"] not in ("", None):
        en[(r["iso_code"], int(r["year"]))] = math.log(float(r["energy_per_capita"]))
controls["ln_energy_pc"] = en
def read_urban(path):
    """Long file (iso3, year, value) or the WDI bulk CSV (wide, four header lines, 'Country Code')."""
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

if URB:
    ul, uv = {}, {}
    for (c, t), s in read_urban(URB).items():
        if c in PANEL:
            uv[(c, t)] = s
            ul[(c, t)] = math.log(s / (100.0 - s))
    controls["urban_logit"] = ul
    controls["urban_level"] = uv

def window(c, ctl):
    yrs = [t for t in range(1960, 2024) if (c, t) in ctl]
    t0 = min(yrs)
    # first year t0 is the initial observation (as 1960 in specification (4)); estimation sample t0+1..2023
    assert all((c, t) in ctl for t in range(t0, 2024)), (c, "gap in control")
    return t0

def lm(b, V, xlo, xhi, c):
    def s(x):
        r_ = np.array([1.0, 2 * x]); v = float(r_ @ b[:2]); se = math.sqrt(max(float(r_ @ V[:2, :2] @ r_), 0)); return v, se
    sl, sel = s(xlo); sh, seh = s(xhi)
    return sl / sel, sh / seh, bool(sl / sel < -c and sh / seh > c)

def shape(b2, tp, xlo, xhi):
    inside = xlo <= tp <= xhi
    return ("U, vertex inside" if inside else "convex, vertex outside") if b2 > 0 else ("concave" if inside else "concave, vertex outside")

def fit(c, t0, ctl, dep="lcf"):
    yrs = list(range(t0, 2024))
    if dep == "lcf":
        y = np.array([float(est[(c, t)]["ln_lcf_p"]) if t >= 1961 else np.nan for t in yrs])
    else:
        y = np.array([math.log(carb[(c, t)]) if (c, t) in carb else np.nan for t in yrs])
    x = np.array([float(est[(c, t)]["ln_y_ppa2021"]) for t in yrs])
    zc = [np.array([float(est[(c, t)]["v2x_pubcorr"]) for t in yrs])]
    if ctl is not None:
        zc.append(np.array([ctl[(c, t)] for t in yrs]))
    Zm = np.column_stack(zc)
    r = g.fm_unit(y, x, Zm, q=2, det="ct", kernel="bartlett", rule="andrews", z_fm=zfm[c])
    b, V = r["theta"], r["V"]
    xs = r["x"]; xlo, xhi = float(xs.min()), float(xs.max())
    tp = -b[0] / (2 * b[1])
    tl, th, rej = lm(b, V, xlo, xhi, Z05)
    cA = float(A[c]["c_iZ"])
    _, _, rejA = lm(b, V, xlo, xhi, cA)
    m = (1 + Zm.shape[1]) if zfm[c] else 1
    ct = float(g.ct_stat(r))
    out = dict(iso3=c, window=f"{t0 + 1}-2023", T=r["T"], b1=f"{b[0]:.4f}", b2=f"{b[1]:.4f}",
               shape=shape(b[1], tp, xlo, xhi), turning_point_usd=f"{math.exp(tp):.0f}" if abs(tp) < 700 else "inf",
               t_xmin=f"{tl:.2f}", t_xmax=f"{th:.2f}", rejects_1645=rej, c_iZ_A=f"{cA:.2f}", rejects_ciZ_A=rejA,
               C_T=f"{ct:.3f}", C_T_cv95=g.CT_CV[("ct", min(m, 3))][0.95], C_T_rejects=bool(ct > g.CT_CV[("ct", min(m, 3))][0.95]),
               rho_hat=f"{float(r['up'][1:] @ r['up'][:-1] / (r['up'][:-1] @ r['up'][:-1])):.3f}")
    if ctl is not None:
        k = len(b) - 1
        out.update(delta=f"{b[k]:.4f}", t_delta=f"{b[k] / math.sqrt(V[k, k]):.2f}")
        X = np.column_stack([xs, xs ** 2, Zm[1:, -1], np.arange(len(xs))])
        dw = np.diff(Zm[:, -1])
        out.update(acf1_dw=f"{np.corrcoef(dw[1:], dw[:-1])[0, 1]:.3f}")
        out.update(corr_w_t=f"{np.corrcoef(Zm[1:, -1], np.arange(len(xs)))[0, 1]:.3f}",
                   corr_w_x=f"{np.corrcoef(Zm[1:, -1], xs)[0, 1]:.3f}",
                   cond_number=f"{np.linalg.cond((X - X.mean(0)) / X.std(0)):.1f}")
    return out

rows, val = [], []
# validation: no control, 1961-2023 reproduces specification (4)
for c in PANEL:
    o = fit(c, 1960, None)
    val.append(abs(float(o["b2"]) - round(float(A[c]["b2"]), 4)))
for name, ctl in controls.items():
    for c in PANEL:
        t0 = window(c, ctl)
        base = fit(c, t0, None); w = fit(c, t0, ctl)
        cons = base["shape"] == w["shape"] and (float(base["b2"]) > 0) == (float(w["b2"]) > 0) and base["rejects_1645"] == w["rejects_1645"]
        row = dict(control=name, **{f"{k}": v for k, v in w.items()}, shape_same_window_no_control=base["shape"],
                   b2_same_window_no_control=base["b2"], rejects_1645_no_control=base["rejects_1645"], conserves=cons)
        if name == "ln_energy_pc":
            yrs = list(range(t0, 2024))
            if all((c, t) in carb for t in range(t0 + 1, 2024)):
                ce = fit(c, t0, ctl, dep="carbon")
                row.update(carbon_elasticity_energy=ce["delta"], carbon_t=ce["t_delta"])
        rows.append(row)
cols = []
for r in rows:
    for k in r:
        if k not in cols: cols.append(k)
with open(OUT / "r05_controls.csv", "w", encoding="utf-8", newline="") as f:
    wtr = csv.DictWriter(f, fieldnames=cols, lineterminator="\n"); wtr.writeheader()
    for r in rows: wtr.writerow({k: r.get(k, "") for k in cols})
print(f"validation, no control 1961-2023 vs specification (4): max|b2 diff| (4 decimals) = {max(val):.1e}")
CAN = ["BOL", "COL", "ECU", "PER"]
for name in controls:
    rs = [r for r in rows if r["control"] == name]
    print(name, "| conserve", sum(r["conserves"] for r in rs), "of 21 | reject c_iZ(A):", [r["iso3"] for r in rs if r["rejects_ciZ_A"]],
          "| reject 1.645:", [r["iso3"] for r in rs if r["rejects_1645"]], "| delta>0:", sum(float(r["delta"]) > 0 for r in rs))
    for r in rs:
        if r["iso3"] in CAN + ["CHL", "MEX", "CRI"]:
            print("  ", r["iso3"], r["window"], r["shape_same_window_no_control"], "->", r["shape"], r["b2"], r["t_xmin"], r["t_xmax"],
                  "delta", r["delta"], r["t_delta"], "cond", r["cond_number"], "carbon el.", r.get("carbon_elasticity_energy", ""))
