"""Estimation of the load capacity curve, specification (4), 21 economies, 1961-2023 (Tables 2-4).

Country level: FM-OLS (Bartlett kernel, Andrews bandwidth), rho_hat, rho_tilde and persistence zone,
C_T and P_u, turning point, slopes at the ends of the sample, Lind-Mehlum test with c_iZ and with
1.645, Fieller sets and the mechanical labels C-1 to C-11 and P-1 to P-6.  Blocks: group-mean
FM-OLS with the cross-sectionally robust covariance, block Fieller sets with the simulated block
critical value where viable.  Specifications S-V4 (1961-2019) and S-D1 (intercept only).

Usage:  python s07c_estimation.py <package_root>
Outputs (results/estimation/): A_pais.csv, A_bloques.csv, A_etiquetas.csv, A_Q5.csv, M_LCF.csv,
        sens_*.csv, cointegration_summary inputs and estimation_checks.txt
"""
import csv
import hashlib
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
import fmols as g
import simcore_block as S

TAB = ROOT / "results"
OUT = TAB / "estimation"
INPUTS = {
    "data/derived/estimation_extract.csv": "8a161a023677f02e79ce53dc552ef9578526980bcef8aed1efa604adc2eebff6",
    "results/estimation/income_diagnostics.csv": "37f1b1c43f59dd2c2b2a4b730a12be217617e797100370a49b04956423082c7a",
    "code/fmols.py": "cb0894f4923f8260526410c995f566b12392aa0f8e06e72d71e97ae09ae1e553",
    "results/country_cv/country_cv_readings.csv": "44e77cd906d3662175190c252d928d87db02374c1ee27ee25be1d3713c9045f1",
    "results/country_cv/country_cv_viability.csv": "9b1081af50485b5cb60f4bc0128419c443702a509f740040fe68c85d43943442",
    "results/calibration/calibration.json": "792dda2aee26df80686d6cf9d1f95d631784d60e2efbc64086d72c2a1eeed18d",
    "results/zones/zone_map.json": "2d0421c315c1aa7425ada8cbfb2c16a67d2a42de8d7e3691a6beb3432eac7e51",
    "results/zones/zone_report.csv": "8f5b7989c766d3e35d569be45bc362422f4183d8ab017ef399e3a88941e51095",
    "results/block_cv/block_viability.csv": "53bccf24431a464949261b8c201725d40f59c4234b4fca23c6d32fd3896f12b7",
    "results/block_cv/block_cv.csv": "8c4f604b976bb085e13e6218a6224569a338e824b3ed72fff68be1b6e49bff45",
    "results/sim_base/base_power.csv": "096000ec51bfcc46cfc342c912131da51c825c9d0d44d2c311b265eed6cd055d",
}
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
CAN = ["BOL", "COL", "ECU", "PER"]
Z05 = stats.norm.ppf(0.95)
SPECS = {"A": dict(y1=2023, det="ct"), "S-V4": dict(y1=2019, det="ct"), "S-D1": dict(y1=2023, det="c")}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_inputs():
    for rel, ref in INPUTS.items():
        s = sha256(ROOT / rel)
        if s != ref:
            print(f"warning: SHA-256 of {rel} differs from the value recorded in the package: {s}")


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_data():
    d = {c: {} for c in PANEL}
    for r in read_csv(ROOT / "data/derived/estimation_extract.csv"):
        d[r["iso3"]][int(r["anio"])] = r
    out = {}
    for c in PANEL:
        yrs = list(range(1960, 2024))
        out[c] = dict(
            years=np.array(yrs),
            y=np.array([float(d[c][t]["ln_lcf_p"]) if d[c][t]["ln_lcf_p"] != "" else np.nan for t in yrs]),
            x=np.array([float(d[c][t]["ln_y_ppa2021"]) for t in yrs]),
            z=np.array([float(d[c][t]["v2x_pubcorr"]) for t in yrs]),
            vp=np.array([d[c][t]["v_principal"] == "1" for t in yrs]),
            v4=np.array([d[c][t]["v_sv4"] == "1" for t in yrs]))
    return out


def slope(b, V, x):
    r = np.array([1.0, 2.0 * x])
    return float(r @ b[:2]), math.sqrt(max(float(r @ V[:2, :2] @ r), 0.0))


def lm_c(b, V, xlo, xhi, c):
    sl, sel = slope(b, V, xlo)
    sh, seh = slope(b, V, xhi)
    tl, th = sl / sel, sh / seh
    return dict(s_lo=sl, se_lo=sel, s_hi=sh, se_hi=seh, t_lo=tl, t_hi=th,
                stat=min(-tl, th), reject=bool(tl < -c and th > c))


def fieller_c(b, V, c):
    b1, b2 = b[0], b[1]
    v11, v12, v22 = V[0, 0], V[0, 1], V[1, 1]
    A2 = 4 * (b2 ** 2 - c ** 2 * v22)
    B = 4 * (b1 * b2 - c ** 2 * v12)
    C = b1 ** 2 - c ** 2 * v11
    disc = B ** 2 - 4 * A2 * C
    if abs(A2) < 1e-300:
        return ("two_rays" if B != 0 else "real_line", -C / B if B else -np.inf, -C / B if B else np.inf)
    if A2 > 0:
        if disc < 0:
            return ("empty", np.nan, np.nan)
        s = math.sqrt(disc)
        r1, r2 = (-B - s) / (2 * A2), (-B + s) / (2 * A2)
        return ("bounded", min(r1, r2), max(r1, r2))
    if disc <= 0:
        return ("real_line", -np.inf, np.inf)
    s = math.sqrt(disc)
    r1, r2 = (-B - s) / (2 * A2), (-B + s) / (2 * A2)
    return ("two_rays", min(r1, r2), max(r1, r2))


def pu_var(r, start):
    T = r["T"]
    cols = [r["y"], r["xfull"]] + ([r["z"]] if r["kz"] else [])
    m = np.column_stack(cols)
    R = np.column_stack([r["D"][start:], m[start:-1]])
    E = m[start + 1:] - R @ np.linalg.lstsq(R, m[start + 1:], rcond=None)[0]
    Om, _, _ = g.lrv(E, r["kernel"], r["rule"])
    ow = Om[0, 0] - Om[0, 1:] @ np.linalg.solve(Om[1:, 1:], Om[1:, 0])
    return float(ow / (np.sum(r["u"] ** 2) / T ** 2))


def rho_hat(up):
    return float(up[1:] @ up[:-1] / (up[:-1] @ up[:-1]))


def sig_eps(up, rh):
    e = up[1:] - rh * up[:-1]
    return float(math.sqrt(np.mean(e ** 2)))


class Rules:
    def __init__(self):
        mp = json.load(open(TAB / "zones/zone_map.json"))
        assert mp["panel"] == PANEL
        self.rhos = mp["rho"]
        self.med = {1: np.array(mp["mediana_D1"]), 2: np.array(mp["mediana_D2"])}
        self.kmax = {1: mp["kmax_D1"], 2: mp["kmax_D2"]}
        cal = json.load(open(TAB / "calibration/calibration.json"))
        assert cal["panel"] == PANEL
        self.zfm = dict(zip(PANEL, [bool(v) for v in cal["z_fm"]]))
        self.cvr = {(r["iso3"], int(r["zona"])): r for r in read_csv(TAB / "country_cv/country_cv_readings.csv")}
        self.vcv = {(r["iso3"], int(r["zona"])): r for r in read_csv(TAB / "country_cv/country_cv_viability.csv")}
        self.rep = {}
        for r in read_csv(TAB / "zones/zone_report.csv"):
            self.rep.setdefault((r["iso3"], int(r["D"])), []).append(
                (float(r["rho"]), float(r["cobertura_fieller"]), float(r["tamano_lm"]), float(r["potencia_lm_d2"])))
        self.vfsc = {(r["estadistico"], r["unidad"], int(r["zona"])): r
                     for r in read_csv(TAB / "block_cv/block_viability.csv")}
        self.cv = {(r["estadistico"], r["unidad"], int(r["zona"])): float(r["cv"])
                   for r in read_csv(TAB / "block_cv/block_cv.csv")}
        self.a2 = read_csv(TAB / "sim_base/base_power.csv")

    def rho_tilde(self, c, rh):
        i = PANEL.index(c)
        out = []
        for D in (1, 2):
            kk = self.kmax[D][i] + 1
            m = self.med[D][i][:kk]
            v = float(np.interp(rh, m, self.rhos[:kk], left=0.0, right=self.rhos[kk - 1]))
            if kk < len(self.rhos) and rh >= m[kk - 1]:
                v = self.rhos[-1]
            out.append(v)
        return max(out), out

    @staticmethod
    def zone(rt):
        return 1 if rt <= 0.15 + 1e-12 else (2 if rt <= 0.45 + 1e-12 else 3)

    def report_c7(self, c, rt):
        vals = []
        for D in (1, 2):
            t = sorted(self.rep[(c, D)])
            rr = [a[0] for a in t]
            vals.append([float(np.interp(rt, rr, [a[k] for a in t])) for k in (1, 2, 3)])
        return dict(c7_cobertura_fieller=min(v[0] for v in vals), c7_tamano_lm_1645=max(v[1] for v in vals),
                    c7_potencia_lm_d2_1645=min(v[2] for v in vals))

    def power_c9(self, c, rt, dhat):
        col = f"{c}:lm_rej" if f"{c}:lm_rej" in self.a2[0] else "CORE6:lm_rej"
        rows = [r for r in self.a2 if r["T"] == "63" and r["curve"] == "i" and r["kz"] == "0" and r["det"] == "ct"]
        rho_g = sorted({float(r["rho1"]) for r in rows})
        d_g = sorted({float(r["d"]) for r in rows})
        P = np.array([[float(next(r[col] for r in rows if float(r["rho1"]) == a and float(r["d"]) == d))
                       for d in d_g] for a in rho_g])
        dd = min(max(dhat, d_g[0]), d_g[-1])
        by_rho = [float(np.interp(dd, d_g, P[k])) for k in range(len(rho_g))]
        note = "d_hat < 0,5: cota superior (valor en d = 0,5)" if dhat < d_g[0] else (
            "d_hat > 8: valor en d = 8" if dhat > d_g[-1] else "")
        return float(np.interp(min(rt, rho_g[-1]), rho_g, by_rho)), col.split(":")[0], note


def fit(dat, c, spec, zfm):
    s = SPECS[spec]
    k = int(np.nonzero(dat["years"] == s["y1"])[0][0]) + 1
    y, x, z = dat["y"][:k], dat["x"][:k], dat["z"][:k]
    r = g.fm_unit(y, x, z[:, None], q=2, det=s["det"], kernel="bartlett", rule="andrews",
                  z_fm=zfm, years=dat["years"][1:k])
    return r


def country(c, r, rules, spec, zoneA=None):
    b, V = r["theta"], r["V"]
    xs = r["x"]
    xlo, xhi = float(xs.min()), float(xs.max())
    R = xhi - xlo
    rh = rho_hat(r["up"])
    rt, rt_d = rules.rho_tilde(c, rh)
    Zown = rules.zone(rt)
    Z = Zown if spec == "A" else zoneA
    zfm = rules.zfm[c]
    mcv = 2 if zfm else 1
    ct = float(g.ct_stat(r))
    pu = pu_var(r, start=1)
    det = r["det"]
    tp = -b[0] / (2 * b[1])
    tp_d, tp_se = g.delta_tp(b, V)
    inside = bool(xlo <= tp <= xhi)
    cvr = rules.cvr[(c, Z)]
    c_iz = float(cvr["c_iz"])
    viable = cvr["viable"] == "True"
    L = lm_c(b, V, xlo, xhi, c_iz)
    L16 = lm_c(b, V, xlo, xhi, Z05)
    fk, flo, fhi = fieller_c(b, V, Z05)
    se_g = math.sqrt(r["V"][2, 2])
    out = dict(
        espec=spec, iso3=c, T=r["T"], det=det, z_fm=zfm, M_ancho_banda=int(r["M"]),
        b1=b[0], b2=b[1], gamma=b[2], se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]), cov_b1b2=V[0, 1],
        se_gamma=se_g, t_gamma=b[2] / se_g, om_uv=r["om_uv"],
        x_min=xlo, x_max=xhi, R=R, y_min_usd=math.exp(xlo), y_max_usd=math.exp(xhi),
        ln_y_giro=tp, y_giro_usd=math.exp(tp) if abs(tp) < 700 else np.inf, se_giro_delta=tp_se,
        giro_dentro=inside, pct_anios_bajo_giro=100 * float(np.mean(xs < tp)),
        pct_anios_sobre_giro=100 * float(np.mean(xs > tp)),
        s_xmin=L["s_lo"], se_s_xmin=L["se_lo"], t_s_xmin=L["t_lo"],
        s_xmax=L["s_hi"], se_s_xmax=L["se_hi"], t_s_xmax=L["t_hi"],
        lm_estadistico=L["stat"], lm_p_normal=float(1 - stats.norm.cdf(L["stat"])),
        zona_lm=Z, c_iZ=c_iz, unidad_cv_viable=viable, lm_rechaza_ciZ=L["reject"], lm_rechaza_1645=L16["reject"],
        fieller_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi,
        fieller_lo_usd=math.exp(flo) if np.isfinite(flo) else (0.0 if flo == -np.inf else np.nan),
        fieller_hi_usd=math.exp(fhi) if np.isfinite(fhi) and fhi < 700 else (np.inf if fhi == np.inf else np.nan),
        rho_hat=rh, rho_tilde=rt, rho_tilde_D1=rt_d[0], rho_tilde_D2=rt_d[1], zona_propia=Zown,
        sigma_eps=sig_eps(r["up"], rh),
        C_T=ct, C_T_cv95=g.CT_CV[(det, mcv)][0.95], C_T_cv99=g.CT_CV[(det, mcv)][0.99],
        C_T_cv95_m2=g.CT_CV[(det, 2)][0.95], m_tablas=mcv,
        P_u=pu, P_u_cv95=g.PU_CV[(det, mcv)][0.95], P_u_cv95_m2=g.PU_CV[(det, 2)][0.95],
    )
    if spec != "A":
        out["rho_tilde"] = out["rho_tilde_D1"] = out["rho_tilde_D2"] = np.nan
        out["zona_propia"] = ""
    out["C_T_rechaza"] = bool(ct > out["C_T_cv95"])
    out["P_u_rechaza"] = bool(pu > out["P_u_cv95"])
    out["C_T_rechaza_m2"] = bool(ct > out["C_T_cv95_m2"])
    out["P_u_rechaza_m2"] = bool(pu > out["P_u_cv95_m2"])
    return out


def labels(o, rules):
    c, Z = o["iso3"], o["zona_lm"]
    lab = {"espec": o["espec"], "iso3": c, "zona": Z}
    if o["espec"] == "A":
        lab["C1_lind_mehlum"] = ("confirmatoria; rechaza H0 (evidencia de U al 5 %)" if o["lm_rechaza_ciZ"]
                                 else "confirmatoria; no rechaza (no informativo, C-9)") if o["unidad_cv_viable"] else \
            "descriptiva"
        lab["C2_fieller"] = "con advertencia (K2)" if Z in (1, 2) else "descriptivo (Z3)"
    else:
        lab["C1_lind_mehlum"] = "descriptiva (sensibilidad; c_iZ de A como referencia)"
        lab["C2_fieller"] = "descriptivo (sensibilidad)"
    if o["C_T_rechaza"]:
        c3 = "no sustentada"
    elif o["P_u_rechaza"]:
        c3 = "sustentada"
    else:
        c3 = "no concluyente"
    lab["C3_C3b_cointegracion"] = c3
    lab["C4"] = "no aplica"
    lab["C6"] = "Bartlett con Andrews"
    lab["C7_zona"] = f"Z{Z}" if o["espec"] == "A" else f"Z{Z} (de A)"
    rc = rules.report_c7(c, o["rho_tilde"] if o["espec"] == "A" else rules_rt_A[c])
    lab.update(rc)
    v = rules.vcv[(c, Z)]
    lab["cv_tamano_max_E"] = float(v["tamano_max_E"])
    lab["cv_potencia_d2_rho_bar"] = float(v["potencia_d2_rho_bar"])
    lab["C8"] = "no aplica"
    lm_rej = o["lm_rechaza_ciZ"] if (o["espec"] == "A" and o["unidad_cv_viable"]) else o["lm_rechaza_1645"]
    if o["b2"] > 0:
        dhat = o["b2"] * o["R"] ** 2 / (4 * o["sigma_eps"])
        pw, src, note = rules.power_c9(c, o["rho_tilde"] if o["espec"] == "A" else rules_rt_A[c], dhat)
    else:
        dhat, pw, src, note = o["b2"] * o["R"] ** 2 / (4 * o["sigma_eps"]), np.nan, "", "beta2 <= 0: no aplica"
    lab["C9_d_hat"] = dhat
    lab["C9_potencia_tabA2"] = pw
    lab["C9_columna"] = src
    lab["C9_nota"] = note
    if o["b2"] <= 0:
        lab["C9_lectura"] = "no aplica (curvatura no convexa)"
    elif lm_rej:
        lab["C9_lectura"] = "no aplica (rechaza)"
    else:
        low = (not (pw >= 0.5)) or (lab["cv_potencia_d2_rho_bar"] < 0.5)
        lab["C9_lectura"] = "no informativo" if low else "informativo"
    q3 = rules.vfsc.get(("t_gamma", c, Z))
    lab["C10_gamma"] = "descriptivo"
    lab["C10_c_gamma_ref"] = rules.cv.get(("Q3", c, Z), np.nan)
    lab["C10_nota"] = q3["nota"] if q3 else ""
    lab["C11"] = "Q5 descriptiva (bloques)"
    if o["b2"] <= 0:
        lab["forma"] = "sin minimo (curvatura no convexa)"
    elif o["giro_dentro"]:
        lab["forma"] = "U con giro dentro del rango"
    else:
        lab["forma"] = "P-1: U no identificable dentro de la muestra"
    lab["P2"] = "Fieller no acotado" if o["fieller_tipo"] != "bounded" else ""
    lab["P3"] = "relacion de largo plazo no sustentada" if o["C_T_rechaza"] else ""
    lab["P6"] = "Z3: inferencia del giro descriptiva salvo rechazo L-M en unidad viable" if Z == 3 else ""
    lab["nota_HND"] = "ingreso WDI no compatible con PWT y Maddison" if c == "HND" else ""
    return lab


rules_rt_A = {}


def block_defs():
    w = {}
    def vec(members, wt):
        return np.array([wt if c in members else 0.0 for c in PANEL])
    resto = [c for c in PANEL if c not in CAN + ["CHL", "MEX"]]
    w["CAN"] = vec(CAN, 1 / 4)
    w["CHL"] = vec(["CHL"], 1.0)
    w["MEX"] = vec(["MEX"], 1.0)
    w["CAN6"] = vec(CAN + ["CHL", "MEX"], 1 / 6)
    w["resto"] = vec(resto, 1 / 15)
    w["ALL21"] = np.full(21, 1 / 21)
    w["resto-14"] = vec([c for c in resto if c != "HND"], 1 / 14)
    w["ALC-20"] = vec([c for c in PANEL if c != "HND"], 1 / 20)
    cmp = {"CAN-CHL": w["CAN"] - w["CHL"], "CAN-MEX": w["CAN"] - w["MEX"]}
    return w, cmp


BLOCK_UNIT = {"CAN": "CAN", "CAN6": "CAN6", "resto": "resto", "ALL21": "ALL21", "resto-14": "resto", "ALC-20": "ALL21"}


def blocks(spec, units, cres, rules, zonesA):
    w, cmp = block_defs()
    rows = []
    for name, wv in w.items():
        b, V, _ = g.block_estimate(units, weights=wv, robust=True)
        ev = float(np.linalg.eigvalsh(V[:2, :2]).min())
        ev3 = float(np.linalg.eigvalsh(V).min())
        recomputed = False
        if ev <= 0:
            idx = [i for i in range(21) if wv[i] != 0]
            b, V, _ = g.block_estimate([units[i] for i in idx], weights=wv[idx], robust=True)
            recomputed = True
        mem = [PANEL[i] for i in range(21) if wv[i] != 0]
        xs = np.concatenate([units[PANEL.index(c)]["x"] for c in mem])
        xlo, xhi = float(xs.min()), float(xs.max())
        Zb = max(zonesA[c] for c in mem)
        fu = BLOCK_UNIT.get(name)
        cF = rules.cv.get(("FIE", fu, Zb), np.nan) if fu else np.nan
        cLM = rules.cv.get(("LM", fu, Zb), np.nan) if fu else np.nan
        fviable = bool(spec == "A" and name in ("CAN", "CAN6", "resto", "ALL21")
                       and rules.vfsc[("fieller_bloque", fu, Zb)]["viable"] == "True")
        tp = -b[0] / (2 * b[1])
        L16 = lm_c(b, V, xlo, xhi, Z05)
        fk, flo, fhi = fieller_c(b, V, Z05)
        if fviable:
            fkc, floc, fhic = fieller_c(b, V, cF)
        else:
            fkc, floc, fhic = ("", np.nan, np.nan)
        sig = [c for c in mem if cres[c]["b2"] > 0 and cres[c]["giro_dentro"] and cres[c]["unidad_cv_viable"]
               and cres[c]["lm_rechaza_ciZ"]] if spec == "A" else []
        g_sig = [cres[c]["ln_y_giro"] for c in sig]
        rows.append(dict(
            espec=spec, bloque=name, N=len(mem), miembros=" ".join(mem), zona_bloque=Zb,
            b1=b[0], b2=b[1], gamma=b[2], se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]), cov_b1b2=V[0, 1],
            autovalor_min_Vbb=ev, autovalor_min_V=ev3, recalculado_C5=recomputed,
            x_min=xlo, x_max=xhi, ln_y_giro=tp, y_giro_usd=math.exp(tp) if abs(tp) < 700 else np.inf,
            giro_dentro=bool(xlo <= tp <= xhi), pct_obs_bajo_giro=100 * float(np.mean(xs < tp)),
            s_xmin=L16["s_lo"], se_s_xmin=L16["se_lo"], t_s_xmin=L16["t_lo"],
            s_xmax=L16["s_hi"], se_s_xmax=L16["se_hi"], t_s_xmax=L16["t_hi"],
            lm_estadistico=L16["stat"], lm_rechaza_1645=L16["reject"], c_LM_ref=cLM,
            lm_rechaza_cLM_ref=bool(L16["t_lo"] < -cLM and L16["t_hi"] > cLM) if np.isfinite(cLM) else "",
            lm_lectura="descriptiva",
            fieller_1645_tipo=fk, fieller_1645_lo=flo, fieller_1645_hi=fhi,
            fieller_corr_viable=fviable, c_F=cF, fieller_corr_tipo=fkc, fieller_corr_lo=floc, fieller_corr_hi=fhic,
            fieller_lectura=("confirmatorio con c_F" if fviable else
                             "descriptivo (1,645; c_F de referencia)" if np.isfinite(cF) else "descriptivo (1,645)"),
            n_giros_signif=len(sig), media_giros_ln=float(np.mean(g_sig)) if sig else np.nan,
            mediana_giros_ln=float(np.median(g_sig)) if sig else np.nan,
            media_giros_usd=float(np.mean(np.exp(g_sig))) if sig else np.nan,
            mediana_giros_usd=float(np.median(np.exp(g_sig))) if sig else np.nan,
            giros_signif=" ".join(sig) if spec == "A" else "no aplica",
            sensibilidad_HC8_12=name in ("resto-14", "ALC-20")))
    qrows = []
    for name, wv in cmp.items():
        b, V, _ = g.block_estimate(units, weights=wv, robust=True)
        W, p = g.wald(b[:2], V[:2, :2])
        mem = CAN + [name.split("-")[1]]
        Zk = max(zonesA[c] for c in mem)
        qrows.append(dict(espec=spec, comparacion=name, d_b1=b[0], d_b2=b[1], se_d_b1=math.sqrt(V[0, 0]),
                          se_d_b2=math.sqrt(V[1, 1]), wald=float(W), p_chi2_2=float(p), zona=Zk,
                          c_W_ref=rules.cv.get(("Q5", name, Zk), np.nan),
                          autovalor_min=float(np.linalg.eigvalsh(V[:2, :2]).min()), lectura="descriptiva (C-11)"))
    return rows, qrows


def validations(dat, rules, unitsA):
    lines = []
    worst_f = worst_l = 0.0
    for r in unitsA:
        b, V = r["theta"], r["V"]
        k1 = g.fieller(b, V, 0.90)
        k2 = fieller_c(b, V, Z05)
        assert k1[0] == k2[0]
        for a, c in zip(k1[1:], k2[1:]):
            if np.isfinite(a):
                worst_f = max(worst_f, abs(a - c))
        x = r["x"]
        l1 = g.lind_mehlum(b, V, x.min(), x.max())
        l2 = lm_c(b, V, x.min(), x.max(), Z05)
        worst_l = max(worst_l, abs(l1["t_lo"] - l2["t_lo"]), abs(l1["t_hi"] - l2["t_hi"]))
        assert l1["reject"] == l2["reject"]
    lines.append(f"V-a fieller_c y lm_c frente a fmols.fieller y lind_mehlum (c = 1,645), 21 paises: "
                 f"max|dif| {worst_f:.2e} y {worst_l:.2e}")
    w, cmp = block_defs()
    W = [w[k] for k in ("CAN", "CAN6", "resto", "ALL21")] + [cmp["CAN-CHL"], cmp["CAN-MEX"]]
    ref = S.robust_block_cov(unitsA, W)
    db = dm = dr_ = 0.0
    for wv, (bb, VV) in zip(W, ref):
        b, V, _ = g.block_estimate(unitsA, weights=wv, robust=True)
        db = max(db, float(np.max(np.abs(b - bb))))
        dm = max(dm, float(np.max(np.abs(V - VV))))
        dr_ = max(dr_, float(np.max(np.abs(V - VV) / np.abs(VV))))
    lines.append(f"V-b block_estimate frente a simcore_block.robust_block_cov, 6 vectores de pesos: coeficientes "
                 f"max|dif| {db:.2e}; covarianza max|dif| {dm:.2e}, relativa {dr_:.2e} (orden de suma distinto)")
    rng = np.random.default_rng(20261115)
    T = 63
    x = np.cumsum(0.02 + 0.05 * rng.standard_normal(T + 1)) + 9.0
    z = np.cumsum(0.02 * rng.standard_normal(T + 1))
    y = 0.3 * x - 0.2 * (x - 9.5) ** 2 + 0.5 * z + 0.05 * rng.standard_normal(T + 1)
    r = g.fm_unit(y, x, z[:, None], q=2, det="ct")
    dpu = abs(pu_var(r, 0) - g.pu_stat(r))
    lines.append(f"V-c pu_var(start = 0) frente a fmols.pu_stat (serie sintetica, semilla 20261115): |dif| {dpu:.2e}")
    dr = max(abs(rho_hat(u["up"]) - S.rho_hat(u["up"])) for u in unitsA)
    lines.append(f"V-d rho_hat frente a simcore_block.rho_hat, 21 paises: max|dif| {dr:.2e}")
    yy = dat[PANEL[0]]["y"].copy()
    ok = bool(np.isnan(yy[0]))
    rA = fit(dat[PANEL[0]], PANEL[0], "A", rules.zfm[PANEL[0]])
    yy[0] = 123.0
    d2 = dict(dat[PANEL[0]])
    d2["y"] = yy
    rB = fit(d2, PANEL[0], "A", rules.zfm[PANEL[0]])
    dth = float(np.max(np.abs(rA["theta"] - rB["theta"])))
    lines.append(f"V-e y_1960 inexistente; fm_unit no lo usa: theta con y_1960 = NaN frente a y_1960 = 123: "
                 f"max|dif| {dth:.2e} (NaN inicial: {ok})")
    return lines


def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return v


def write(name, rows):
    path = OUT / name
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in keys})
    return path


def main():
    check_inputs()
    rules = Rules()
    dat = load_data()
    res, labs, brows, qrows, units = {}, [], [], [], {}
    zonesA = {}
    for spec in SPECS:
        us, cres = [], {}
        for c in PANEL:
            r = fit(dat[c], c, spec, rules.zfm[c])
            us.append(r)
            if spec == "A":
                o = country(c, r, rules, spec)
                zonesA[c] = o["zona_lm"]
                rules_rt_A[c] = o["rho_tilde"]
            else:
                o = country(c, r, rules, spec, zoneA=zonesA[c])
            cres[c] = o
            labs.append(labels(o, rules))
        units[spec] = us
        res[spec] = cres
        b, q = blocks(spec, us, cres, rules, zonesA)
        brows += b
        qrows += q
    val = validations(dat, rules, units["A"])
    holm = {}
    for spec in SPECS:
        n_rej = sum(res[spec][c]["C_T_rechaza"] for c in PANEL)
        n99 = sum(res[spec][c]["C_T"] > res[spec][c]["C_T_cv99"] for c in PANEL)
        holm[spec] = (n_rej, n99, "ningun rechazo con Holm (ningun C_T supera el cuantil 0,99)" if n99 == 0
                      else f"{n99} C_T por encima del cuantil 0,99: Holm no determinable con las tablas")
    OUT.mkdir(parents=True, exist_ok=True)
    rowsP = [res[s][c] for s in SPECS for c in PANEL]
    write("A_pais.csv", [o for o in rowsP if o["espec"] == "A"])
    write("A_etiquetas.csv", [l for l in labs if l["espec"] == "A"])
    write("M_LCF.csv", [dict(iso3=c, M_LCF=res["A"][c]["M_ancho_banda"], T=63, det="ct",
                             z_fm=rules.zfm[c], nucleo="bartlett", regla="andrews") for c in PANEL])
    write("A_bloques.csv", [r for r in brows if r["espec"] == "A"])
    write("A_Q5.csv", [r for r in qrows if r["espec"] == "A"])
    write("sens_pais.csv", [o for o in rowsP if o["espec"] != "A"])
    write("sens_etiquetas.csv", [l for l in labs if l["espec"] != "A"])
    write("sens_bloques.csv", [r for r in brows if r["espec"] != "A"])
    write("sens_Q5.csv", [r for r in qrows if r["espec"] != "A"])
    summ = []
    for spec in SPECS:
        cnt = {}
        for l in labs:
            if l["espec"] == spec:
                cnt[l["C3_C3b_cointegracion"]] = cnt.get(l["C3_C3b_cointegracion"], 0) + 1
        summ.append(dict(espec=spec, sustentada=cnt.get("sustentada", 0), no_concluyente=cnt.get("no concluyente", 0),
                         no_sustentada=cnt.get("no sustentada", 0), C_T_rechazos_5=holm[spec][0],
                         C_T_sobre_q99=holm[spec][1], holm=holm[spec][2]))
    write("resumen_cointegracion.csv", summ)
    with open(OUT / "estimation_checks.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write("Checks of s07c_estimation.py\n" + "\n".join(val) + "\n")
    print("\n".join(val))


if __name__ == "__main__":
    main()
