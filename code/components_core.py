"""Common module of the component estimations: frozen inputs and their SHA-256, the extract,
FM-OLS with a correction indicator per control and arbitrary deterministic terms (fm_c9), and output
helpers.  fm_c9 is validated against fmols.fm_unit.
"""
import csv
import hashlib
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
import s07c_estimation as E

g = E.g
PANEL, CAN = E.PANEL, E.CAN
Z05 = E.Z05
TAB = ROOT / "results"
OUT9 = TAB / "components"
OUTD = TAB / "curvature"
EXTRACT = "data/derived/components_extract.csv"
INPUTS = dict(E.INPUTS)
INPUTS.pop("data/derived/estimation_extract.csv")
INPUTS.update({
    EXTRACT: "ebb705189665af377213adbcd112b97455dc5f82f6fe43162af5dcf8dbcd8682",
    "results/estimation/M_LCF.csv": "20e26d19abfa50990baf5a086fca0e0f7df41c7a3b427b9888b96c0082e98c2c",
    "results/estimation/A_pais.csv": "0532261771c035e23cc565fe87317063cc19652f394140305e797f3962213bc3",
    "results/estimation/A_bloques.csv": "00c7838e0be985805bfe442243a44dbbe28068bc443531b56ecb555fce5511f0",
    "results/decomposition/decomposition.csv": "effff432c851990c41828347aef26311203848e7228a11284529795951b69e7a",
    "code/s07c_estimation.py": "26c12943d5d93f9e5cb13ba096185cd6fdc3037a3a229de51b803123f5fe01b4",
})
YEARS = np.arange(1960, 2024)


def check_inputs():
    for rel, ref in INPUTS.items():
        s = E.sha256(ROOT / rel)
        if s != ref:
            print(f"warning: SHA-256 of {rel} differs from the value recorded in the package: {s}")


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(v):
    return float(v) if v != "" else np.nan


def load_extract():
    d = {c: {} for c in PANEL}
    for r in read_csv(ROOT / EXTRACT):
        d[r["iso3"]][int(r["anio"])] = r
    out = {}
    for c in PANEL:
        rr = [d[c][int(t)] for t in YEARS]
        col = lambda k: np.array([_f(r[k]) for r in rr])
        pop = col("nefba_pop_miles")
        lnpop = np.log(1000.0 * pop)
        out[c] = dict(
            years=YEARS.copy(), x=col("ln_y_ppa2021"), z=col("v2x_pubcorr"),
            lcf=col("ln_lcf_p"), bc=col("ln_bc_tot"), efp=col("ln_efp_tot"),
            pob=lnpop, efpc=col("ln_efp_tot") - lnpop, yr=col("ln_bc_tot") - (col("ln_efp_tot") - lnpop),
            lcfc=col("ln_lcf_c"), efc=col("ln_efc_tot"), logit=col("logit_se_mod"),
            efp_tot_gha=col("efp_tot_gha"), efp_pc_gha=col("efp_pc_gha"),
            ac=rr[0]["u_ac12"] == "1", b10=rr[0]["u_b10"] == "1",
            vp=np.array([r["v_principal"] == "1" for r in rr]), sv2=np.array([r["v_sv2"] == "1" for r in rr]))
    return out


def dat_for(d, key):
    return dict(years=d["years"], y=d[key], x=d["x"], z=d["z"])


def fit_A(d, c, key, rules, M=None):
    k = 64
    return g.fm_unit(d[key][:k], d["x"][:k], d["z"][:k, None], q=2, det="ct", kernel="bartlett",
                     rule="andrews", M=M, z_fm=rules.zfm[c], years=d["years"][1:k])


def fm_c9(y, x, z, zfm, D, det_label, kernel="bartlett", rule="andrews", M=None, years=None):
    q = 2
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    T = len(y) - 1
    z = np.asarray(z, float).reshape(T + 1, -1)
    kz = z.shape[1]
    zfm = [bool(v) for v in zfm]
    assert len(zfm) == kz
    xs = x[1:]
    X = np.column_stack([xs ** k for k in range(1, q + 1)] + [z[1:]])
    P = g.projector(D)
    Zt = P @ X
    yt = P @ y[1:]
    A = np.linalg.inv(Zt.T @ Zt)
    th_ols = A @ (Zt.T @ yt)
    u = yt - Zt @ th_ols
    dz = np.diff(z, axis=0)
    dI = [np.diff(x)[:, None]] + [dz[:, [j]] for j in range(kz) if zfm[j]]
    v = np.column_stack(dI)
    v = v - v.mean(axis=0)
    Om, De, Mu = g.lrv(np.column_stack([u, v]), kernel, rule, M)
    Ovv, Ovu = Om[1:, 1:], Om[1:, 0]
    a = np.linalg.solve(Ovv, Ovu)
    lam = De[1:, 0] - De[1:, 1:].T @ a
    corr = [lam[0] * k * np.sum(xs ** (k - 1)) for k in range(1, q + 1)]
    pos = 1
    for j in range(kz):
        if zfm[j]:
            corr.append(lam[pos] * T)
            pos += 1
        else:
            corr.append(0.0)
    yplus = y[1:] - v @ a
    ytp = P @ yplus
    th = A @ (Zt.T @ ytp - np.array(corr))
    om_uv = Om[0, 0] - Ovu @ a
    up = ytp - Zt @ th
    p = q + kz
    V = om_uv * A[:p, :p]
    yrs = np.arange(1, T + 1) if years is None else np.asarray(years)
    return dict(theta=th, V=V, A=A, om_uv=om_uv, a=a, u=u, v=v, up=up, Zt=Zt, T=T,
                q=q, kz=kz, kw=0, x=xs, M=Mu, Mw=None, theta_ols=th_ols, det=det_label,
                steps=(), years=yrs, y=y, xfull=x, z=z, w=None, kernel=kernel,
                rule=rule, D=D, Om=Om, De=De, zfm_vec=tuple(zfm))


def det_t2(T):
    t = np.arange(1, T + 1, dtype=float)
    return np.column_stack([np.ones(T), t, t ** 2])


def validate_fm_c9(dat, rules):
    worst = 0.0
    n = 0
    for c in PANEL:
        d = dat[c]
        for zf in (True, False):
            for det in ("ct", "c"):
                r1 = g.fm_unit(d["lcf"], d["x"], d["z"][:, None], q=2, det=det, z_fm=zf)
                r2 = fm_c9(d["lcf"], d["x"], d["z"][:, None], [zf], g.det_matrix(63, det), det)
                for k in ("theta", "V", "up", "u", "v"):
                    worst = max(worst, float(np.max(np.abs(np.asarray(r1[k]) - np.asarray(r2[k])))))
                worst = max(worst, abs(r1["M"] - r2["M"]), abs(r1["om_uv"] - r2["om_uv"]))
                n += 1
    rng = np.random.default_rng(20261115)
    for _ in range(50):
        T = 32
        x = np.cumsum(0.02 + 0.05 * rng.standard_normal(T + 1)) + 9.0
        z = np.cumsum(0.03 * rng.standard_normal((T + 1, 2)), axis=0)
        y = 0.3 * x - 0.2 * (x - 9.3) ** 2 + z @ np.array([0.5, -0.4]) + 0.05 * rng.standard_normal(T + 1)
        for zf in (True, False):
            r1 = g.fm_unit(y, x, z, q=2, det="ct", z_fm=zf)
            r2 = fm_c9(y, x, z, [zf, zf], g.det_matrix(T, "ct"), "ct")
            for k in ("theta", "V", "up"):
                worst = max(worst, float(np.max(np.abs(np.asarray(r1[k]) - np.asarray(r2[k])))))
            n += 1
    return (f"V-b fm_c9 frente a fmols.fm_unit con indicador comun ('ct' y 'c'; 21 paises con la "
            f"ecuacion del LCF y 50 series sinteticas con dos controles, semilla 20261115; {n} casos): "
            f"max|dif| {worst:.2e}")


def cuota(contrib, total, t_total):
    if not (abs(t_total) >= Z05):
        return np.nan
    return 100.0 * contrib / total


def fieller_str(k):
    return {"bounded": "intervalo", "two_rays": "dos semirrectas", "real_line": "recta real",
            "empty": "vacio"}.get(k, k)


def desc_blocks(units, members_all, defs, comps, tag, crit=Z05, crit_name="1,645"):
    rows, qrows = [], []
    p = units[0]["q"] + units[0]["kz"]
    wv_of = {}
    for name, mem in defs.items():
        wv = np.array([1.0 / len(mem) if c in mem else 0.0 for c in members_all])
        wv_of[name] = wv
        b, V, _ = g.block_estimate(units, weights=wv, robust=True)
        ev = float(np.linalg.eigvalsh(V[:2, :2]).min())
        rec = False
        if ev <= 0:
            idx = [i for i in range(len(units)) if wv[i] != 0]
            b, V, _ = g.block_estimate([units[i] for i in idx], weights=wv[idx], robust=True)
            rec = True
        xs = np.concatenate([units[members_all.index(c)]["x"] for c in mem])
        xlo, xhi = float(xs.min()), float(xs.max())
        tp = -b[0] / (2 * b[1])
        L = E.lm_c(b, V, xlo, xhi, crit)
        L16 = E.lm_c(b, V, xlo, xhi, Z05)
        fk, flo, fhi = E.fieller_c(b, V, crit)
        row = dict(espec=tag, bloque=name, N=len(mem), miembros=" ".join(mem),
                   b1=b[0], b2=b[1], se_b1=math.sqrt(V[0, 0]), se_b2=math.sqrt(V[1, 1]), cov_b1b2=V[0, 1])
        for j in range(2, p):
            row[f"gamma{j - 1}"] = b[j]
            row[f"se_gamma{j - 1}"] = math.sqrt(V[j, j])
        row.update(dict(
            autovalor_min_Vbb=ev, recalculado_C5=rec, x_min=xlo, x_max=xhi, ln_y_giro=tp,
            y_giro_usd=math.exp(tp) if abs(tp) < 700 else np.inf, giro_dentro=bool(xlo <= tp <= xhi),
            pct_obs_bajo_giro=100 * float(np.mean(xs < tp)),
            s_xmin=L["s_lo"], se_s_xmin=L["se_lo"], t_s_xmin=L["t_lo"],
            s_xmax=L["s_hi"], se_s_xmax=L["se_hi"], t_s_xmax=L["t_hi"],
            valor_critico=crit, valor_critico_nombre=crit_name, lm_rechaza=L["reject"],
            lm_rechaza_1645=L16["reject"], fieller_tipo=fk, fieller_lo_ln=flo, fieller_hi_ln=fhi,
            lectura="descriptiva"))
        rows.append(row)
    for name, (ba, bb) in comps.items():
        wv = wv_of[ba] - wv_of[bb]
        b, V, _ = g.block_estimate(units, weights=wv, robust=True)
        W, pv = g.wald(b[:2], V[:2, :2])
        qrows.append(dict(espec=tag, comparacion=name, d_b1=b[0], d_b2=b[1], se_d_b1=math.sqrt(V[0, 0]),
                          se_d_b2=math.sqrt(V[1, 1]), wald=float(W), p_chi2_2=float(pv),
                          autovalor_min=float(np.linalg.eigvalsh(V[:2, :2]).min()), lectura="descriptiva"))
    return rows, qrows


fmt = E.fmt


def write(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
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


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan
