"""Core aggregation routines of the block-level Monte Carlo: corrected critical values,
conditional size, coverage of Fieller sets, power and viability.  Used by s04b_aggregate_block_cv.py.

Usage: python aggcore_block.py <grid.json> <chunk_dir> <out_dir>
"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import dgp_income as D
import simcore_block as S

Z95, Z90, Z975, CHI95 = 1.6448536269514722, 1.2815515655446004, 1.959963984540054, 5.991464547107979
PGRID = [0.10, 0.25, 0.50, 0.75, 0.90]
NMIN = 200
SIZE_C, SIZE_R = 0.06, 0.075
COV_C, COV_R = 0.88, 0.85
POW = 0.50
UNITS_K = {4: "CAN-CHL", 5: "CAN-MEX"}
UNITS_B = {0: "CAN", 1: "CAN6", 2: "resto", 3: "ALL21"}


def load(grid, cdir):
    cells = {}
    for ch in grid:
        f = os.path.join(cdir, ch["id"] + ".npz")
        if not os.path.exists(f):
            raise SystemExit(f"missing chunk {ch['id']}")
        d = dict(np.load(f))
        key = (ch["kind"], ch["rho"], ch["rho3"], ch["variant"])
        if key in cells:
            for k in d:
                if k != "seconds":
                    cells[key][k] = np.concatenate([cells[key][k], d[k]])
            cells[key]["seconds"] = cells[key]["seconds"] + d["seconds"]
        else:
            cells[key] = d
    for key, d in cells.items():
        ok = ~d["fail"]
        d["nfail"] = int((~ok).sum())
        for k in ("tg", "se", "rh", "tme", "rhme", "bb", "vv", "xr"):
            d[k] = d[k][ok]
    return cells


def zones(rh, th1, th2):
    return np.where(rh <= th1, 1, np.where(rh <= th2, 2, 3))


def wald(d):
    out = {}
    for b in UNITS_K:
        bb, vv = d["bb"][:, b], d["vv"][:, b]
        det = vv[:, 0] * vv[:, 2] - vv[:, 1] ** 2
        pd = (vv[:, 0] > 0) & (det > 0)
        out[b] = (bb, vv, pd)
    return out


def wstat(bb, vv, pd, shift=(0.0, 0.0)):
    d1, d2 = bb[:, 0] - shift[0], bb[:, 1] - shift[1]
    det = vv[:, 0] * vv[:, 2] - vv[:, 1] ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        w = (vv[:, 2] * d1 ** 2 - 2 * vv[:, 1] * d1 * d2 + vv[:, 0] * d2 ** 2) / det
    return np.where(pd, w, np.nan)


def tslope(bb, vv, xv, s_true=0.0):
    s = bb[:, 0] + 2 * bb[:, 1] * xv
    var = vv[:, 0] + 4 * xv * vv[:, 1] + 4 * xv ** 2 * vv[:, 2]
    with np.errstate(invalid="ignore"):
        return np.where(var > 0, (s + s_true) / np.sqrt(np.where(var > 0, var, 1)), np.nan)


def block_t(d, b, beta=None):
    bb, vv = d["bb"][:, b], d["vv"][:, b]
    det = vv[:, 0] * vv[:, 2] - vv[:, 1] ** 2
    pd = (vv[:, 0] > 0) & (det > 0)
    lo, hi = d["xr"][:, b, 0], d["xr"][:, b, 1]
    st = (lambda xv: 0.0) if beta is None else (lambda xv: beta[0] + 2 * beta[1] * xv)
    tlo = np.where(pd, tslope(bb, vv, lo, st(lo)), np.nan)
    thi = np.where(pd, tslope(bb, vv, hi, st(hi)), np.nan)
    tp = np.array([np.where(pd, tslope(bb, vv, lo + p * (hi - lo)), np.nan) for p in PGRID]).T
    return tlo, thi, tp


def member_zone(zc, members):
    return zc[:, members].max(axis=1)


def boot_q(v, q, rng, B=500):
    v = v[np.isfinite(v)]
    idx = rng.integers(0, len(v), (B, len(v)))
    bs = np.quantile(v[idx], q, axis=1)
    return float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def main(grid_path, cdir, out):
    grid = json.load(open(grid_path))
    cells = load(grid, cdir)
    cal = S.load_cal()
    sb = np.array(json.load(open(os.path.join(S.TAB, "calibration", "sbar_control.json")))["sbar"])
    th1, th2 = S.zone_thresholds()
    W = S.block_weight_matrix(cal["labels"])
    mem = {b: np.nonzero(W[b] != 0)[0] for b in range(6)}
    N = len(cal["panel"])
    snr = np.array(cal["snr"])
    mu, sd, x0 = np.array(cal["mu"]), np.array(cal["sd"]), np.array(cal["x0"])
    mid, Rng = D.design_range(63, mu, sd, x0, np.random.default_rng(70), 4000)
    rng = np.random.default_rng(np.random.SeedSequence(S.SEED, spawn_key=(7,)))
    log = [f"Umbrales de zona (rho_hat, T = 63): Z1 <= {th1}; Z2 <= {th2}; Z3 > {th2}"]

    cv, cvrows = {}, []
    for z, rho in enumerate(S.RHO_UP, start=1):
        cal_cells = [cells[("cal", rho, r3, "central")] for r3 in S.RHO3]
        tg = np.concatenate([np.abs(c["tg"]) for c in cal_cells])
        for i, c3 in enumerate(cal["panel"]):
            v = float(np.quantile(tg[:, i], 0.95))
            lo, hi = boot_q(tg[:, i], 0.95, rng)
            cv[("Q3", c3, z)] = v
            cvrows.append(dict(estadistico="t_gamma", unidad=c3, zona=z, rho_sup=rho, cv=v, cv_ic_lo=lo,
                               cv_ic_hi=hi, n=len(tg), share_nan=0.0, cv_nominal=Z975, regla="q95 |t|, tres rho3 agregados"))
        for b, name in UNITS_K.items():
            vals, ns, nan = [], 0, 0
            for c in cal_cells:
                bb, vv, pd = wald(c)[b]
                w = wstat(bb, vv, pd)
                vals.append((float(np.nanquantile(w, 0.95)), w))
                ns += len(w)
                nan += int(np.isnan(w).sum())
            j = int(np.argmax([v[0] for v in vals]))
            lo, hi = boot_q(vals[j][1], 0.95, rng)
            cv[("Q5", name, z)] = vals[j][0]
            cvrows.append(dict(estadistico="wald", unidad=name, zona=z, rho_sup=rho, cv=vals[j][0], cv_ic_lo=lo,
                               cv_ic_hi=hi, n=ns, share_nan=nan / ns, cv_nominal=CHI95,
                               regla=f"max sobre rho3 de q95 (max en rho3 = {S.RHO3[j]})"))
        for b, name in UNITS_B.items():
            lm, fie, ns, nan = [], [], 0, 0
            for c in cal_cells:
                tlo, thi, tp = block_t(c, b)
                lm.append(max(-np.nanquantile(tlo, 0.05), np.nanquantile(thi, 0.95)))
                fie.append(max(np.nanquantile(np.abs(tp[:, k]), 0.90) for k in range(len(PGRID))))
                ns += len(tlo)
                nan += int(np.isnan(tlo).sum())
            cv[("LM", name, z)] = float(max(lm))
            cv[("FIE", name, z)] = float(max(fie))
            cvrows.append(dict(estadistico="lind_mehlum_bloque", unidad=name, zona=z, rho_sup=rho, cv=float(max(lm)),
                               cv_ic_lo="", cv_ic_hi="", n=ns, share_nan=nan / ns, cv_nominal=Z95,
                               regla="max sobre rho3 de max(-q05 t(xmin), q95 t(xmax))"))
            cvrows.append(dict(estadistico="fieller_bloque", unidad=name, zona=z, rho_sup=rho, cv=float(max(fie)),
                               cv_ic_lo="", cv_ic_hi="", n=ns, share_nan=nan / ns, cv_nominal=Z95,
                               regla="max sobre rho3 y p de q90 |t(x_p)|"))

    trows = []

    def add_rate(key, est, unit, zone_arr, rej_arr, n_tot, kind, metric, nominal_rate):
        for z in (1, 2, 3):
            m = zone_arr == z
            nz = int(m.sum())
            cond = float(rej_arr[m].mean()) if nz else float("nan")
            joint = float(rej_arr[m].sum() / n_tot)
            trows.append(dict(tipo=key[0], rho=key[1], rho3=key[2], variante=key[3], estadistico=est, unidad=unit,
                              zona=z, n_zona=nz, n_celda=n_tot, metrica=metric, tasa_condicional=cond,
                              conjunta=joint, sin_corregir=nominal_rate))

    for key, d in cells.items():
        if key[0] == "cal":
            continue
        n = len(d["tg"])
        zc = zones(d["rh"], th1, th2)
        for i, c3 in enumerate(cal["panel"]):
            t = np.abs(d["tg"][:, i])
            cvz = np.array([cv[("Q3", c3, z)] for z in (1, 2, 3)])[zc[:, i] - 1]
            add_rate(key, "t_gamma", c3, zc[:, i], t > cvz, n, key[0], "tamano", float((t > Z975).mean()))
        for b, name in UNITS_K.items():
            bb, vv, pd = wald(d)[b]
            w = wstat(bb, vv, pd)
            zb = member_zone(zc, mem[b])
            cvz = np.array([cv[("Q5", name, z)] for z in (1, 2, 3)])[zb - 1]
            rej = np.nan_to_num(w, nan=-1) > cvz
            add_rate(key, "wald", name, zb, rej, n, key[0], "tamano", float((np.nan_to_num(w, nan=-1) > CHI95).mean()))
        for b, name in UNITS_B.items():
            tlo, thi, tp = block_t(d, b)
            zb = member_zone(zc, mem[b])
            cvl = np.array([cv[("LM", name, z)] for z in (1, 2, 3)])[zb - 1]
            cvf = np.array([cv[("FIE", name, z)] for z in (1, 2, 3)])[zb - 1]
            rlo = np.nan_to_num(tlo, nan=0) < -cvl
            rhi = np.nan_to_num(thi, nan=0) > cvl
            nom_lm = max(float((np.nan_to_num(tlo, nan=0) < -Z95).mean()), float((np.nan_to_num(thi, nan=0) > Z95).mean()))
            add_rate(key, "lm_bloque_lo", name, zb, rlo, n, key[0], "tamano", nom_lm)
            add_rate(key, "lm_bloque_hi", name, zb, rhi, n, key[0], "tamano", nom_lm)
            for k, p in enumerate(PGRID):
                nonc = ~(np.abs(np.nan_to_num(tp[:, k], nan=np.inf)) <= cvf)
                nom = float((~(np.abs(np.nan_to_num(tp[:, k], nan=np.inf)) <= Z95)).mean())
                add_rate(key, f"fieller_bloque_p{p:.2f}", name, zb, nonc, n, key[0], "no_cobertura", nom)

    prows = []

    def pow_cells(z):
        rho = S.RHO_UP[z - 1]
        return [cells[("eval", rho, 0.3, "central")]], [cells[("eval", rho, r3, "central")] for r3 in S.RHO3]

    def conditional(est, unit, z, alt, fn):
        for pooled, cl in zip((False, True), pow_cells(z)):
            zs, rs = zip(*[fn(c) for c in cl])
            zarr, rarr = np.concatenate(zs), np.concatenate(rs)
            m = zarr == z
            if m.sum() >= NMIN:
                prows.append(dict(estadistico=est, unidad=unit, zona=z, alternativa=alt, n=int(m.sum()),
                                  potencia=float(rarr[m].mean()), agregado_rho3=pooled))
                return float(rarr[m].mean())
        prows.append(dict(estadistico=est, unidad=unit, zona=z, alternativa=alt, n=int(m.sum()),
                          potencia=float(rarr[m].mean()) if m.sum() else float("nan"), agregado_rho3=True,
                          ))
        return float("nan")

    power = {}
    for z in (1, 2, 3):
        for i, c3 in enumerate(cal["panel"]):
            cz = cv[("Q3", c3, z)]
            if snr[i] >= 1:
                power[("Q3", c3, z)] = conditional(
                    "t_gamma", c3, z, "h=0,5 con error de medicion (criterio)",
                    lambda c, i=i, cz=cz: (zones(np.nan_to_num(c["rhme"][:, i], nan=9), th1, th2),
                                           np.abs(np.nan_to_num(c["tme"][:, i], nan=0)) > cz))
            else:
                power[("Q3", c3, z)] = float("nan")
            for h in (0.25, 0.5, 1.0):
                gam = h / sb[i]
                conditional("t_gamma", c3, z, f"h={h} sin error de medicion",
                            lambda c, i=i, cz=cz, gam=gam: (zones(c["rh"][:, i], th1, th2),
                                                            np.abs(c["tg"][:, i] + gam / c["se"][:, i]) > cz))
        for b, name in UNITS_K.items():
            cz = cv[("Q5", name, z)]
            Rk, mk = float(np.median(Rng[mem[b]])), float(np.median(mid[mem[b]]))
            alts = {}
            for dd in (2.0, 1.0):
                db2 = 4 * dd / Rk ** 2
                alts[f"Delta d={dd:g}" + (" (criterio)" if dd == 2 else "")] = (-2 * db2 * mk, db2)
            b2 = 8 / Rk ** 2
            alts["vertice desplazado R/4, d=2"] = (-2 * b2 * Rk / 4, 0.0)
            for alt, sh in alts.items():
                val = conditional("wald", name, z, alt,
                                  lambda c, b=b, sh=sh, cz=cz: (member_zone(zones(c["rh"], th1, th2), mem[b]),
                                                                np.nan_to_num(wstat(*wald(c)[b], shift=sh), nan=-1) > cz))
                if "criterio" in alt:
                    power[("Q5", name, z)] = val
        for b, name in UNITS_B.items():
            cz = cv[("LM", name, z)]
            Rb, mb = float(np.median(Rng[mem[b]])), float(np.median(mid[mem[b]]))
            b2 = 8 / Rb ** 2
            beta = (-2 * b2 * mb, b2)

            def lm_fn(c, b=b, beta=beta, cz=cz):
                tlo, thi, _ = block_t(c, b, beta)
                rej = (np.nan_to_num(tlo, nan=0) < -cz) & (np.nan_to_num(thi, nan=0) > cz)
                return member_zone(zones(c["rh"], th1, th2), mem[b]), rej
            power[("LM", name, z)] = conditional("lm_bloque", name, z, "d=2, vertice en el punto medio (criterio)", lm_fn)

    vrows = []

    def size_ok(est_list, unit, z, kinds, lim_c, lim_j):
        worst, ok = 0.0, True
        sel = [r for r in trows if r["estadistico"] in est_list and r["unidad"] == unit and r["zona"] == z
               and r["tipo"] in kinds]
        for r in sel:
            if r["n_zona"] >= NMIN:
                worst = max(worst, r["tasa_condicional"])
                ok &= r["tasa_condicional"] <= lim_c
            else:
                ok &= r["conjunta"] <= lim_j
        return ok, worst

    for z in (1, 2, 3):
        for i, c3 in enumerate(cal["panel"]):
            v1, w1 = size_ok(["t_gamma"], c3, z, ("eval",), SIZE_C, 0.005)
            v2, w2 = size_ok(["t_gamma"], c3, z, ("rob",), SIZE_R, 0.005)
            p = power[("Q3", c3, z)]
            v3 = bool(np.isfinite(p) and p >= POW)
            note = "SNR < 1: gamma descriptivo" if snr[i] < 1 else ""
            vrows.append(dict(estadistico="t_gamma", unidad=c3, zona=z, V1=v1, tam_max_central=w1, V2=v2,
                              tam_max_robustez=w2, V3=v3, potencia=p, viable=v1 and v2 and v3, nota=note))
        for b, name in UNITS_K.items():
            v1, w1 = size_ok(["wald"], name, z, ("eval",), SIZE_C, 0.005)
            v2, w2 = size_ok(["wald"], name, z, ("rob",), SIZE_R, 0.005)
            p = power[("Q5", name, z)]
            v3 = bool(np.isfinite(p) and p >= POW)
            vrows.append(dict(estadistico="wald", unidad=name, zona=z, V1=v1, tam_max_central=w1, V2=v2,
                              tam_max_robustez=w2, V3=v3, potencia=p, viable=v1 and v2 and v3, nota=""))
        for b, name in UNITS_B.items():
            v1, w1 = size_ok(["lm_bloque_lo", "lm_bloque_hi"], name, z, ("eval",), SIZE_C, 0.005)
            v2, w2 = size_ok(["lm_bloque_lo", "lm_bloque_hi"], name, z, ("rob",), SIZE_R, 0.005)
            p = power[("LM", name, z)]
            v3 = bool(np.isfinite(p) and p >= POW)
            vrows.append(dict(estadistico="lind_mehlum_bloque", unidad=name, zona=z, V1=v1, tam_max_central=w1,
                              V2=v2, tam_max_robustez=w2, V3=v3, potencia=p, viable=v1 and v2 and v3, nota=""))
            fl = [f"fieller_bloque_p{p_:.2f}" for p_ in PGRID]
            v4c, w4c = size_ok(fl, name, z, ("eval",), 1 - COV_C, 0.01)
            v4r, w4r = size_ok(fl, name, z, ("rob",), 1 - COV_R, 0.01)
            vrows.append(dict(estadistico="fieller_bloque", unidad=name, zona=z, V1=v4c, tam_max_central=w4c,
                              V2=v4r, tam_max_robustez=w4r, V3="", potencia="", viable=v4c and v4r,
                              nota="V4: no cobertura maxima (1 - cobertura)"))

    os.makedirs(out, exist_ok=True)
    for name, rows in (("block_cv_base.csv", cvrows), ("block_size_power_base.csv", trows), ("block_power_base.csv", prows),
                       ("block_viability_base.csv", vrows)):
        with open(os.path.join(out, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    tot_s = sum(float(d["seconds"]) for d in cells.values())
    nrep = sum(len(d["tg"]) + d["nfail"] for d in cells.values())
    nfail = sum(d["nfail"] for d in cells.values())
    log.append(f"Replicas: {nrep}; fallidas: {nfail}; CPU: {tot_s / 3600:.2f} h")
    for r in vrows:
        log.append(f"{r['estadistico']:<20} {r['unidad']:<8} Z{r['zona']}  V1 {r['V1']!s:<5} ({float(r['tam_max_central']):.3f})"
                   f"  V2 {r['V2']!s:<5} ({float(r['tam_max_robustez']):.3f})  V3 {r['V3']!s:<5} "
                   f"pot {r['potencia'] if r['potencia'] == '' else round(float(r['potencia']), 3)}  "
                   f"VIABLE {r['viable']}  {r['nota']}")
    open(os.path.join(out, "block_cv_base_summary.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
