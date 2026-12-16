"""Common module of the sensitivities: frozen inputs and their SHA-256, the extract of part I,
estimation by specification, country and block, and the comparison with the main specification.
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
import s07c_estimation as E

g = E.g
PANEL, CAN = E.PANEL, E.CAN
Z05 = E.Z05
TAB = ROOT / "results"
OUT = TAB / "sensitivity"
FIG = ROOT / "results/figures/sensitivity"
EXTRACT = "data/derived/sensitivity_extract_1.csv"
EXTRACT_SHA = "15649e037ef1c979d423ebcbe4d24894d04ada719675a994465f2a0a107c0027"
INPUTS = dict(E.INPUTS)
INPUTS.pop("data/derived/estimation_extract.csv")
INPUTS.update({
    "results/estimation/A_pais.csv": "0532261771c035e23cc565fe87317063cc19652f394140305e797f3962213bc3",
    "results/estimation/M_LCF.csv": "20e26d19abfa50990baf5a086fca0e0f7df41c7a3b427b9888b96c0082e98c2c",
    "results/estimation/A_bloques.csv": "00c7838e0be985805bfe442243a44dbbe28068bc443531b56ecb555fce5511f0",
    "results/estimation/sens_pais.csv": "6737dafabb7b2e3ee5c43c85b3c4dffd9f5293eb9846e56ccc2e6fb3e2b6e92f",
    "results/components/comp_pais.csv": "8ff616e1833fefcd2a2b636dae24c24e1158256376ce2d0b502a9ddf11421f3a",
    "results/curvature/curvature.csv": "23dfda7d2835e264c95900e90befcdf666112165217e1947d5fe8668bad71081",
    "code/s07c_estimation.py": "26c12943d5d93f9e5cb13ba096185cd6fdc3037a3a229de51b803123f5fe01b4",
    "code/components_core.py": "444b667a2409c7703a28d1ffe8694cef00c3789fafd0350733205d9402d94245",
})
KNORRE_FS = "results/sim_base/break_detector_fs.csv"
YEARS = np.arange(1960, 2026)
EXTRA = ["JAM", "SLV", "VEN"]
RESTO = [c for c in PANEL if c not in CAN + ["CHL", "MEX"]]


def check_inputs(extract_sha):
    for rel, ref in INPUTS.items():
        s = E.sha256(ROOT / rel)
        if s != ref:
            print(f"warning: SHA-256 of {rel} differs from the value recorded in the package: {s}")
    s = E.sha256(ROOT / EXTRACT)
    if extract_sha is not None and s != extract_sha:
        raise SystemExit(f"SHA-256 mismatch in {EXTRACT}: {s}")
    return s


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(v):
    return float(v) if v not in ("", None) else np.nan


def is1(v):
    return v not in ("", None) and float(v) == 1.0


def load_extract():
    d = {}
    for r in read_csv(ROOT / EXTRACT):
        d.setdefault(r["iso3"], {})[int(r["anio"])] = r
    out = {}
    for c in PANEL + EXTRA:
        rr = [d[c][int(t)] for t in YEARS]
        col = lambda k: np.array([_f(r[k]) for r in rr])
        kd = col("wdi_kd")
        out[c] = dict(
            years=YEARS.copy(), y=col("ln_lcf_p"), z=col("v2x_pubcorr"),
            x=col("ln_y_ppa2021"), x_kd=np.where(kd > 0, np.log(np.where(kd > 0, kd, 1.0)), np.nan),
            x_pwt=col("ln_pwt_rgdpna_pc"), x_mpd=col("ln_mpd_gdppc"), x_rgdpo=col("ln_pwt_rgdpo_pc"),
            step=np.array([is1(r["r_ecu_escalon"]) for r in rr], float),
            nefba_e=np.array([is1(r["nefba_e"]) for r in rr]),
            flag=[r["nefba_flag"] for r in rr],
            u={u: is1(rr[0][u]) for u in ("u_panel21", "u_sm1", "u_sm2", "u_sm3", "u_sm4")})
    return out


BASE = dict(y0=1960, y1=2023, xkey="x", det="ct", zmode="z", kernel="bartlett", rule="andrews",
            steps=(), tablas=True, universe=PANEL)
SPECS = {
    "A": dict(),
    "S-V4": dict(y1=2019),
    "S-D1": dict(det="c"),
    "S-V1": dict(y0=1989),
    "S-V2": dict(y0=1990),
    "S-V3": dict(y1=2025),
    "S-M3": dict(y1=2014, xkey="x_kd", universe=["VEN"]),
    "S-M4": dict(universe=["JAM", "SLV"]),
    "S-R1": dict(universe=["ECU"], steps="ECU2000", tablas=False),
    "S-C1": dict(zmode="w"),
    "S-C2": dict(zmode=None),
    "R-Y1": dict(xkey="x_pwt"),
    "R-Y2": dict(y1=2022, xkey="x_mpd", universe=[c for c in PANEL if c not in ("GUY", "SUR")]),
    "R-Y3": dict(xkey="x_rgdpo"),
    "R-Y3b": dict(y0=1979, xkey="x_rgdpo"),
    "S-K1": dict(kernel="qs", rule="andrews"),
    "S-K2": dict(kernel="bartlett", rule="nw"),
}


def spec(name):
    s = dict(BASE)
    s.update(SPECS[name])
    s["name"] = name
    return s


def sample(d, c, sp):
    y0 = sp["y0"]
    if c in ("JAM", "SLV"):
        y0 = int(d["years"][np.nonzero(np.isfinite(d[sp["xkey"]]))[0][0]])
    if sp["xkey"] in ("x_pwt", "x_rgdpo") and c in ("GUY", "SUR") and y0 < 1970:
        y0 = 1970
    i0 = int(np.nonzero(d["years"] == y0)[0][0])
    i1 = int(np.nonzero(d["years"] == sp["y1"])[0][0])
    return i0, i1


def fit(d, c, sp, zfm):
    i0, i1 = sample(d, c, sp)
    sl = slice(i0, i1 + 1)
    y, x, z = d["y"][sl], d[sp["xkey"]][sl], d["z"][sl]
    if np.isnan(y[1:]).any() or np.isnan(x).any() or np.isnan(z).any():
        raise SystemExit(f"missing values in {c}, {sp['name']}")
    steps = ()
    if sp["steps"] == "ECU2000":
        st = d["step"][sl][1:]
        steps = (int(np.nonzero(st == 1)[0][0]),)
    kw = dict(q=2, det=sp["det"], steps=steps, kernel=sp["kernel"], rule=sp["rule"], years=d["years"][sl][1:])
    if sp["zmode"] == "z":
        r = g.fm_unit(y, x, z[:, None], z_fm=zfm, **kw)
    elif sp["zmode"] == "w":
        r = g.fm_unit(y, x, None, z[:, None], **kw)
    else:
        r = g.fm_unit(y, x, None, **kw)
    r["y0"] = int(d["years"][i0])
    r["y_initial_missing"] = bool(np.isnan(y[0]))
    return r


def forma(b2, inside):
    if b2 <= 0:
        return "sin minimo"
    return "U con giro dentro" if inside else "P-1"


def country_row(c, r, sp, zfm, refA):
    b, V = r["theta"], r["V"]
    xs = r["x"]
    xlo, xhi = float(xs.min()), float(xs.max())
    T = r["T"]
    k = r["D"].shape[1] + r["q"] + r["kz"] + r["kw"]
    tcrit = float(stats.t.ppf(0.95, T - k)) if T <= 40 else np.nan
    cmain = tcrit if T <= 40 else Z05
    tp = -b[0] / (2 * b[1])
    _, tp_se = g.delta_tp(b, V)
    inside = bool(xlo <= tp <= xhi)
    L = E.lm_c(b, V, xlo, xhi, cmain)
    L16 = E.lm_c(b, V, xlo, xhi, Z05)
    fk, flo, fhi = E.fieller_c(b, V, cmain)
    rh = E.rho_hat(r["up"])
    has_g = r["kz"] + r["kw"] > 0
    out = dict(
        espec=sp["name"], iso3=c, anio_inicial=r["y0"], anio_final=sp["y1"], T=T, k=k,
        det=sp["det"] + ("+escalon2000" if r["steps"] else ""), control=sp["zmode"] or "ninguno",
        z_fm=zfm if sp["zmode"] == "z" else "", ingreso=sp["xkey"], nucleo=r["kernel"], regla=r["rule"],
        M_ancho_banda=int(r["M"]),
        b1=b[0], b2=b[1], gamma=b[2] if has_g else np.nan,
        se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]), cov_b1b2=V[0, 1],
        se_gamma=math.sqrt(V[2, 2]) if has_g else np.nan,
        t_gamma=b[2] / math.sqrt(V[2, 2]) if has_g else np.nan, om_uv=r["om_uv"],
        x_min=xlo, x_max=xhi, R=xhi - xlo, ln_y_giro=tp,
        y_giro_nivel=math.exp(tp) if abs(tp) < 700 else np.inf, se_giro_delta=tp_se,
        giro_dentro=inside, forma=forma(b[1], inside),
        pct_anios_bajo_giro=100 * float(np.mean(xs < tp)), pct_anios_sobre_giro=100 * float(np.mean(xs > tp)),
        s_xmin=L["s_lo"], se_s_xmin=L["se_lo"], t_s_xmin=L["t_lo"],
        s_xmax=L["s_hi"], se_s_xmax=L["se_hi"], t_s_xmax=L["t_hi"],
        lm_estadistico=L["stat"], c_principal=cmain,
        c_principal_tipo=f"t_0,95({T - k})" if T <= 40 else "1,645",
        lm_rechaza_c_principal=L["reject"], lm_rechaza_1645=L16["reject"],
        zona_A=refA["zona"] if refA else "", c_iZ_A=refA["c_iZ"] if refA else np.nan,
        lm_rechaza_ciZ_A_ref=bool(L["t_lo"] < -refA["c_iZ"] and L["t_hi"] > refA["c_iZ"]) if refA else "",
        lm_lectura="descriptiva",
        fieller_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi, fieller_lectura="descriptivo",
        rho_hat=rh, sigma_eps=E.sig_eps(r["up"], rh),
    )
    if sp["tablas"]:
        det = sp["det"]
        mcv = 1 + (1 if (sp["zmode"] == "z" and zfm) else 0)
        start = 1 if r["y_initial_missing"] else 0
        ct = float(g.ct_stat(r))
        pu = E.pu_var(r, start=start)
        out.update(C_T=ct, C_T_cv95=g.CT_CV[(det, mcv)][0.95], m_tablas=mcv, P_u=pu,
                   P_u_cv95=g.PU_CV[(det, mcv)][0.95], P_u_var_desde=start + 1)
        out["C_T_rechaza"] = bool(ct > out["C_T_cv95"])
        out["P_u_rechaza"] = bool(pu > out["P_u_cv95"])
        out["C3_C3b"] = ("no sustentada" if out["C_T_rechaza"] else
                         "sustentada" if out["P_u_rechaza"] else "no concluyente")
        if sp["zmode"] == "w":
            out["nota_P_u"] = "cuantil no verificado con regresor estacionario"
    else:
        out.update(C_T=np.nan, P_u=np.nan, C3_C3b="no reportada")
    return out


def block_rows(specname, units, defs, cmps, crit, crit_name, zonesA, rules, refs):
    names = list(units)
    U = [units[c] for c in names]
    rows, qrows = [], []
    W = {}
    for bname, mem in defs.items():
        wv = np.array([1.0 / len(mem) if c in mem else 0.0 for c in names])
        W[bname] = wv
        b, V, _ = g.block_estimate(U, weights=wv, robust=True)
        ev = float(np.linalg.eigvalsh(V[:2, :2]).min())
        recomputed = False
        if ev <= 0:
            idx = [i for i in range(len(names)) if wv[i] != 0]
            b, V, _ = g.block_estimate([U[i] for i in idx], weights=wv[idx], robust=True)
            recomputed = True
        xs = np.concatenate([units[c]["x"] for c in mem])
        xlo, xhi = float(xs.min()), float(xs.max())
        zs = [zonesA[c] for c in mem if c in zonesA]
        Zb = max(zs) if zs else ""
        fu = refs.get(bname)
        cF = rules.cv.get(("FIE", fu, Zb), np.nan) if fu else np.nan
        cLM = rules.cv.get(("LM", fu, Zb), np.nan) if fu else np.nan
        tp = -b[0] / (2 * b[1])
        inside = bool(xlo <= tp <= xhi)
        L = E.lm_c(b, V, xlo, xhi, crit)
        fk, flo, fhi = E.fieller_c(b, V, crit)
        rows.append(dict(
            espec=specname, bloque=bname, N=len(mem), miembros=" ".join(mem), N_unidades_covarianza=len(names),
            zona_A_bloque=Zb, b1=b[0], b2=b[1], se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]),
            cov_b1b2=V[0, 1], autovalor_min_Vbb=ev, recalculado_C5=recomputed,
            x_min=xlo, x_max=xhi, ln_y_giro=tp, giro_dentro=inside, forma=forma(b[1], inside),
            s_xmin=L["s_lo"], se_s_xmin=L["se_lo"], t_s_xmin=L["t_lo"],
            s_xmax=L["s_hi"], se_s_xmax=L["se_hi"], t_s_xmax=L["t_hi"],
            c_principal=crit, c_principal_tipo=crit_name, lm_rechaza_c_principal=L["reject"],
            c_LM_A_ref=cLM, fieller_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi, c_F_A_ref=cF,
            fieller_cF_A_ref_tipo=E.fieller_c(b, V, cF)[0] if np.isfinite(cF) else "",
            lectura="descriptiva",
            sin_HND=("HND" not in mem) and ("HND" in names)))
    for cname, (a, bb) in cmps.items():
        wv = W[a] - W[bb]
        b, V, _ = g.block_estimate(U, weights=wv, robust=True)
        Wd, p = g.wald(b[:2], V[:2, :2])
        mem = defs[a] + defs[bb]
        Zk = max(zonesA[c] for c in mem if c in zonesA)
        qrows.append(dict(espec=specname, comparacion=cname, d_b1=b[0], d_b2=b[1], se_d_b1=math.sqrt(V[0, 0]),
                          se_d_b2=math.sqrt(V[1, 1]), wald=float(Wd), p_chi2_2=float(p), zona_A=Zk,
                          c_W_A_ref=rules.cv.get(("Q5", cname, Zk), np.nan), lectura="descriptiva (C-11)"))
    return rows, qrows


def std_defs(names):
    nm = list(names)
    resto = [c for c in nm if c not in CAN + ["CHL", "MEX"]]
    defs = {}
    if all(c in nm for c in CAN):
        defs["CAN"] = list(CAN)
    for c in ("CHL", "MEX"):
        if c in nm:
            defs[c] = [c]
    if all(c in nm for c in CAN + ["CHL", "MEX"]):
        defs["CAN6"] = CAN + ["CHL", "MEX"]
    defs[f"resto-{len(resto)}"] = resto
    defs[f"ALC-{len(nm)}"] = nm
    if "HND" in nm:
        r2 = [c for c in resto if c != "HND"]
        defs[f"resto-{len(r2)} (sin HND)"] = r2
        defs[f"ALC-{len(nm) - 1} (sin HND)"] = [c for c in nm if c != "HND"]
    cmps = {}
    for c in ("CHL", "MEX"):
        if "CAN" in defs and c in defs:
            cmps[f"CAN-{c}"] = ("CAN", c)
    refs = {"CAN": "CAN", "CAN6": "CAN6"}
    if len(nm) == 21:
        refs.update({"resto-15": "resto", "ALC-21": "ALL21",
                     "resto-14 (sin HND)": "resto", "ALC-20 (sin HND)": "ALL21"})
    return defs, cmps, refs


def fmt(v):
    return E.fmt(v)


def write(name, rows, folder=None):
    folder = folder or OUT
    folder.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    path = folder / name
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in keys})
    return path
