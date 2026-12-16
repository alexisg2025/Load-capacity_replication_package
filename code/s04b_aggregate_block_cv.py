"""Aggregation of the block-level Monte Carlo: zones from rho_tilde_i = max(inv_D1, inv_D2) of the
country maps; critical value of each block and zone as the larger of the D1 and D2 values; size,
coverage and power evaluated in D1 and D2; a block is viable only if the criteria hold in both.

Usage: python s04b_aggregate_block_cv.py <dir_D1> <dir_D2> <calibration.json> <zone_map.json> <out_dir>
Outputs: block_cv.csv, block_viability.csv, block_size_power.csv, block_power.csv, block_cv_summary.txt
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import aggcore_block as A
import dgp_income as Dg
import simcore_block as S

PGRID, NMIN, POW = A.PGRID, A.NMIN, A.POW
UNITS_K, UNITS_B = A.UNITS_K, A.UNITS_B


def main(dir1, dir2, cal_path, map_path, out):
    S.CAL = os.path.abspath(cal_path)
    cal = S.load_cal()
    mp = json.load(open(map_path))
    if mp["panel"] != cal["panel"]:
        raise SystemExit("panel of the map differs from the calibration")
    rhos = np.array(mp["rho"])
    m1, m2 = np.array(mp["mediana_D1"]), np.array(mp["mediana_D2"])
    K = len(rhos)
    km = {1: mp.get("kmax_D1", [K - 1] * len(m1)), 2: mp.get("kmax_D2", [K - 1] * len(m1))}

    def inv1(v, m, kk):
        out_ = np.interp(v, m[:kk + 1], rhos[:kk + 1], left=0.0, right=rhos[kk])
        return np.where(v >= m[kk], rhos[-1], out_) if kk < K - 1 else out_

    def zone(rh, i=None):
        def z1(v, j):
            rt = np.maximum(inv1(v, m1[j], km[1][j]), inv1(v, m2[j], km[2][j]))
            return np.where(rt <= 0.15 + 1e-12, 1, np.where(rt <= 0.45 + 1e-12, 2, 3))
        if i is not None:
            return z1(rh, i)
        return np.column_stack([z1(rh[:, j], j) for j in range(rh.shape[1])])

    cells = {}
    for D, dd in ((1, dir1), (2, dir2)):
        gf = [f for f in os.listdir(dd) if f.startswith("grid_block_") and f.endswith(f"_D{D}.json")]
        if len(gf) != 1:
            raise SystemExit(f"{dd}: expected one grid_block_*_D{D}.json")
        g = json.load(open(os.path.join(dd, gf[0])))
        cells[D] = A.load(g, dd)
    W = S.block_weight_matrix(cal["labels"])
    mem = {b: np.nonzero(W[b] != 0)[0] for b in range(6)}
    snr = np.array(cal["snr"])
    mu, sd, x0 = np.array(cal["mu"]), np.array(cal["sd"]), np.array(cal["x0"])
    mid, Rng = Dg.design_range(63, mu, sd, x0, np.random.default_rng(70), 4000)
    log = ["block design: zonas con la regla de zone design (mapas por pais, maximo de D1 y D2); "
           "valor critico = maximo de D1 y D2; viable solo si V1-V4 se cumplen en D1 y en D2"]

    cvD = {1: {}, 2: {}}
    for D in (1, 2):
        cl = cells[D]
        for z, rho in enumerate(S.RHO_UP, start=1):
            cc = [cl[("cal", rho, r3, "central")] for r3 in S.RHO3]
            tg = np.concatenate([np.abs(c["tg"]) for c in cc])
            for i, c3 in enumerate(cal["panel"]):
                cvD[D][("Q3", c3, z)] = float(np.quantile(tg[:, i], 0.95))
            for b, name in UNITS_K.items():
                cvD[D][("Q5", name, z)] = max(float(np.nanquantile(A.wstat(*A.wald(c)[b]), 0.95)) for c in cc)
            for b, name in UNITS_B.items():
                lm, fie = [], []
                for c in cc:
                    tlo, thi, tp = A.block_t(c, b)
                    lm.append(max(-np.nanquantile(tlo, 0.05), np.nanquantile(thi, 0.95)))
                    fie.append(max(np.nanquantile(np.abs(tp[:, k]), 0.90) for k in range(len(PGRID))))
                cvD[D][("LM", name, z)] = float(max(lm))
                cvD[D][("FIE", name, z)] = float(max(fie))
    cv = {k: max(cvD[1][k], cvD[2][k]) for k in cvD[1]}
    cvrows = [dict(estadistico=k[0], unidad=k[1], zona=k[2], cv_D1=cvD[1][k], cv_D2=cvD[2][k], cv=cv[k])
              for k in cvD[1]]

    trows = []

    def add_rate(D, key, est, unit, zarr, rej, n):
        for z in (1, 2, 3):
            m = zarr == z
            nz = int(m.sum())
            trows.append(dict(D=D, tipo=key[0], rho=key[1], rho3=key[2], variante=key[3], estadistico=est,
                              unidad=unit, zona=z, n_zona=nz, n_celda=n,
                              tasa_condicional=float(rej[m].mean()) if nz else float("nan"),
                              conjunta=float(rej[m].sum() / n)))

    for D in (1, 2):
        for key, d in cells[D].items():
            if key[0] == "cal":
                continue
            n = len(d["tg"])
            zc = zone(d["rh"])
            for i, c3 in enumerate(cal["panel"]):
                cvz = np.array([cv[("Q3", c3, z)] for z in (1, 2, 3)])[zc[:, i] - 1]
                add_rate(D, key, "t_gamma", c3, zc[:, i], np.abs(d["tg"][:, i]) > cvz, n)
            for b, name in UNITS_K.items():
                w = A.wstat(*A.wald(d)[b])
                zb = A.member_zone(zc, mem[b])
                cvz = np.array([cv[("Q5", name, z)] for z in (1, 2, 3)])[zb - 1]
                add_rate(D, key, "wald", name, zb, np.nan_to_num(w, nan=-1) > cvz, n)
            for b, name in UNITS_B.items():
                tlo, thi, tp = A.block_t(d, b)
                zb = A.member_zone(zc, mem[b])
                cvl = np.array([cv[("LM", name, z)] for z in (1, 2, 3)])[zb - 1]
                cvf = np.array([cv[("FIE", name, z)] for z in (1, 2, 3)])[zb - 1]
                add_rate(D, key, "lm_bloque_lo", name, zb, np.nan_to_num(tlo, nan=0) < -cvl, n)
                add_rate(D, key, "lm_bloque_hi", name, zb, np.nan_to_num(thi, nan=0) > cvl, n)
                for k, p in enumerate(PGRID):
                    nonc = ~(np.abs(np.nan_to_num(tp[:, k], nan=np.inf)) <= cvf)
                    add_rate(D, key, f"fieller_bloque_p{p:.2f}", name, zb, nonc, n)

    prows, power = [], {}

    def conditional(D, est, unit, z, alt, fn):
        rho = S.RHO_UP[z - 1]
        sets = ([cells[D][("eval", rho, 0.3, "central")]],
                [cells[D][("eval", rho, r3, "central")] for r3 in S.RHO3])
        for pooled, cl in zip((False, True), sets):
            zs, rs = zip(*[fn(c) for c in cl])
            zarr, rarr = np.concatenate(zs), np.concatenate(rs)
            m = zarr == z
            if m.sum() >= NMIN:
                prows.append(dict(D=D, estadistico=est, unidad=unit, zona=z, alternativa=alt, n=int(m.sum()),
                                  potencia=float(rarr[m].mean()), agregado_rho3=pooled))
                return float(rarr[m].mean())
        prows.append(dict(D=D, estadistico=est, unidad=unit, zona=z, alternativa=alt, n=int(m.sum()),
                          potencia=float(rarr[m].mean()) if m.sum() else float("nan"), agregado_rho3=True))
        return float("nan")

    for D in (1, 2):
        for z in (1, 2, 3):
            for i, c3 in enumerate(cal["panel"]):
                cz = cv[("Q3", c3, z)]
                if snr[i] >= 1:
                    power[(D, "Q3", c3, z)] = conditional(
                        D, "t_gamma", c3, z, "h=0,5 con error de medicion (criterio)",
                        lambda c, i=i, cz=cz: (zone(np.nan_to_num(c["rhme"][:, i], nan=9), i),
                                               np.abs(np.nan_to_num(c["tme"][:, i], nan=0)) > cz))
                else:
                    power[(D, "Q3", c3, z)] = float("nan")
            for b, name in UNITS_K.items():
                cz = cv[("Q5", name, z)]
                Rk, mk = float(np.median(Rng[mem[b]])), float(np.median(mid[mem[b]]))
                db2 = 8 / Rk ** 2
                sh = (-2 * db2 * mk, db2)
                power[(D, "Q5", name, z)] = conditional(
                    D, "wald", name, z, "Delta d=2 (criterio)",
                    lambda c, b=b, sh=sh, cz=cz: (A.member_zone(zone(c["rh"]), mem[b]),
                                                  np.nan_to_num(A.wstat(*A.wald(c)[b], shift=sh), nan=-1) > cz))
            for b, name in UNITS_B.items():
                cz = cv[("LM", name, z)]
                Rb, mb = float(np.median(Rng[mem[b]])), float(np.median(mid[mem[b]]))
                b2 = 8 / Rb ** 2
                beta = (-2 * b2 * mb, b2)

                def lm_fn(c, b=b, beta=beta, cz=cz):
                    tlo, thi, _ = A.block_t(c, b, beta)
                    rej = (np.nan_to_num(tlo, nan=0) < -cz) & (np.nan_to_num(thi, nan=0) > cz)
                    return A.member_zone(zone(c["rh"]), mem[b]), rej
                power[(D, "LM", name, z)] = conditional(D, "lm_bloque", name, z,
                                                        "d=2, vertice en el punto medio (criterio)", lm_fn)

    def size_ok(D, ests, unit, z, kinds, lim_c, lim_j):
        worst, ok = 0.0, True
        for r in trows:
            if r["D"] == D and r["estadistico"] in ests and r["unidad"] == unit and r["zona"] == z and r["tipo"] in kinds:
                if r["n_zona"] >= NMIN:
                    worst = max(worst, r["tasa_condicional"])
                    ok &= r["tasa_condicional"] <= lim_c
                else:
                    ok &= r["conjunta"] <= lim_j
        return ok, worst

    vrows = []
    specs = ([("t_gamma", c3, ["t_gamma"], "Q3") for c3 in cal["panel"]]
             + [("wald", n_, ["wald"], "Q5") for n_ in UNITS_K.values()]
             + [("lind_mehlum_bloque", n_, ["lm_bloque_lo", "lm_bloque_hi"], "LM") for n_ in UNITS_B.values()])
    for z in (1, 2, 3):
        for est, unit, ests, pk in specs:
            row, viable = dict(estadistico=est, unidad=unit, zona=z), True
            for D in (1, 2):
                v1, w1 = size_ok(D, ests, unit, z, ("eval",), A.SIZE_C, 0.005)
                v2, w2 = size_ok(D, ests, unit, z, ("rob",), A.SIZE_R, 0.005)
                p = power[(D, pk, unit, z)]
                v3 = bool(np.isfinite(p) and p >= POW)
                row.update({f"V1_D{D}": v1, f"tam_D{D}": w1, f"V2_D{D}": v2, f"tamrob_D{D}": w2,
                            f"V3_D{D}": v3, f"pot_D{D}": p})
                viable &= v1 and v2 and v3
            row["viable"] = viable
            row["nota"] = "SNR < 1: gamma descriptivo" if est == "t_gamma" and snr[cal["panel"].index(unit)] < 1 else ""
            vrows.append(row)
        for name in UNITS_B.values():
            fl = [f"fieller_bloque_p{p_:.2f}" for p_ in PGRID]
            row, viable = dict(estadistico="fieller_bloque", unidad=name, zona=z), True
            for D in (1, 2):
                v4c, w4c = size_ok(D, fl, name, z, ("eval",), 1 - A.COV_C, 0.01)
                v4r, w4r = size_ok(D, fl, name, z, ("rob",), 1 - A.COV_R, 0.01)
                row.update({f"V1_D{D}": v4c, f"tam_D{D}": w4c, f"V2_D{D}": v4r, f"tamrob_D{D}": w4r,
                            f"V3_D{D}": "", f"pot_D{D}": ""})
                viable &= v4c and v4r
            row["viable"] = viable
            row["nota"] = "V4: no cobertura maxima (1 - cobertura)"
            vrows.append(row)

    os.makedirs(out, exist_ok=True)
    for name, rows in (("block_cv.csv", cvrows), ("block_size_power.csv", trows),
                       ("block_power.csv", prows), ("block_viability.csv", vrows)):
        with open(os.path.join(out, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            wr.writeheader()
            for r in rows:
                wr.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    for D in (1, 2):
        nrep = sum(len(d["tg"]) + d["nfail"] for d in cells[D].values())
        nfail = sum(d["nfail"] for d in cells[D].values())
        cpu = sum(float(d["seconds"]) for d in cells[D].values())
        log.append(f"D{D}: replicas {nrep}; fallidas {nfail}; CPU {cpu / 3600:.2f} h")
    for r in vrows:
        log.append(f"{r['estadistico']:<20} {r['unidad']:<8} Z{r['zona']}  "
                   + "  ".join(f"D{D}: V1 {r[f'V1_D{D}']!s:<5} V2 {r[f'V2_D{D}']!s:<5} V3 {r[f'V3_D{D}']!s:<5}"
                               for D in (1, 2))
                   + f"  VIABLE {r['viable']}  {r['nota']}")
    open(os.path.join(out, "block_cv_summary.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main(*sys.argv[1:6])
