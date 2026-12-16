"""Aggregation of the persistence-zone Monte Carlo.

Outputs (out_dir):
  zone_m_rho.csv          median, p10 and p90 of rho_hat by country, dynamic and rho (set M)
  zone_map.json           medians used to invert rho_hat into a persistence zone
  zone_report.csv         Fieller coverage, Lind-Mehlum size and power by country, dynamic and rho
  zone_report_worst.csv   worst case over D1 and D2
  zone_evaluation.csv     set E: performance of the zone rule by country, dynamic, rho and zone
  zone_readings.csv       reading rule by country
With --respaldo, a map that is not strictly increasing is truncated instead of stopping.

Usage: python s03b_aggregate_zones.py <grid.json> <chunk_dir> <calibration.json> <rho_hat.csv> <out_dir> [--respaldo]
"""
import csv
import json
import os
import sys

import numpy as np

Z = 1.6448536269514722
PS = (0.25, 0.50, 0.75)
NMIN = 200
K1_SIZE, K1_JOINT = 0.10, 0.005
K2_COV, K2_JOINT = 0.80, 0.01


def load(grid, cdir):
    cells = {}
    for ch in grid:
        f = os.path.join(cdir, ch["id"] + ".npz")
        if not os.path.exists(f):
            raise SystemExit(f"missing chunk {ch['id']}")
        d = dict(np.load(f))
        key = (ch["set"], ch["D"], ch["k"])
        if key in cells:
            for k in d:
                cells[key][k] = (cells[key][k] + d[k]) if k == "seconds" else np.concatenate([cells[key][k], d[k]])
        else:
            cells[key] = d
    for d in cells.values():
        ok = ~d["fail"]
        d["nfail"] = int((~ok).sum())
        for k in ("b", "v", "xr", "rh", "tg", "se"):
            d[k] = d[k][ok]
    return cells


def tstat(b, v, x, s_true=None):
    s = b[..., 0] + 2 * b[..., 1] * x
    var = v[..., 0] + 4 * x * v[..., 1] + 4 * x ** 2 * v[..., 2]
    se = np.sqrt(np.where(var > 0, var, np.nan))
    return (s if s_true is None else s + s_true) / se, se


def stats(d):
    b, v, lo, hi = d["b"], d["v"], d["xr"][..., 0], d["xr"][..., 1]
    cov = [np.abs(tstat(b, v, lo + p * (hi - lo))[0]) <= Z for p in PS]
    tlo, selo = tstat(b, v, lo)
    thi, sehi = tstat(b, v, hi)
    rlo, rhi = tlo < -Z, thi > Z
    R = hi - lo
    b2 = 8.0 / R ** 2
    m = (lo + hi) / 2
    s_lo, s_hi = 2 * b2 * (lo - m), 2 * b2 * (hi - m)
    pw = (tlo + s_lo / selo < -Z) & (thi + s_hi / sehi > Z)
    return cov, rlo, rhi, pw


def main(grid_path, cdir, cal_path, rho_c7_path, out, fallback=False):
    grid = json.load(open(grid_path))
    cal = json.load(open(cal_path))
    panel = cal["panel"]
    N = len(panel)
    rhos = sorted({ch["rho"] for ch in grid})
    K = len(rhos)
    cells = load(grid, cdir)
    os.makedirs(out, exist_ok=True)
    log = []

    med = {D: np.zeros((K, N)) for D in (1, 2)}
    kmax = {D: [K - 1] * N for D in (1, 2)}
    mrows = []
    for D in (1, 2):
        for k, rho in enumerate(rhos):
            rh = cells[("M", D, k)]["rh"]
            q10, q50, q90 = np.quantile(rh, [0.10, 0.50, 0.90], axis=0)
            med[D][k] = q50
            for i, c in enumerate(panel):
                mrows.append(dict(iso3=c, D=D, rho=rho, mediana=float(q50[i]), p10=float(q10[i]),
                                  p90=float(q90[i]), n=len(rh)))
        dif = np.diff(med[D], axis=0)
        if not np.all(dif > 0):
            bad = [(panel[i], rhos[k + 1]) for k, i in zip(*np.nonzero(dif <= 0))]
            if not fallback:
                raise SystemExit(f"map D{D} not strictly increasing: {bad[:10]}")
            k45 = rhos.index(0.45)
            for i in range(N):
                nz = np.nonzero(dif[:, i] <= 0)[0]
                kmax[D][i] = int(nz[0]) if len(nz) else K - 1
                if rhos[kmax[D][i]] < 0.55 - 1e-12 or not med[D][k45 + 1:, i].min() > med[D][k45, i]:
                    raise SystemExit(f"map D{D} {panel[i]}: fallback condition fails (rho* = {rhos[kmax[D][i]]})")
            log.append(f"Mapas D{D}: no estrictamente crecientes en {sorted(set(b[0] for b in bad))}; "
                       "respaldo de truncado aplicado (rho* por pais en zone_map.json)")
    if not any(kmax[D][i] < K - 1 for D in (1, 2) for i in range(N)):
        log.append("Mapas m_i,D(rho): estrictamente crecientes en las 21 economias y las dos dinamicas")

    def invert(rh, D):
        out_ = np.empty_like(rh)
        for i in range(N):
            kk = kmax[D][i] + 1
            out_[:, i] = np.interp(rh[:, i], med[D][:kk, i], rhos[:kk], left=0.0, right=rhos[kk - 1])
            if kk < K:
                out_[:, i] = np.where(rh[:, i] >= med[D][kk - 1, i], rhos[-1], out_[:, i])
        return out_

    def zone_of(rt):
        return np.where(rt <= 0.15 + 1e-12, 1, np.where(rt <= 0.45 + 1e-12, 2, 3))

    rep = {}
    rrows = []
    for D in (1, 2):
        for k, rho in enumerate(rhos):
            cov, rlo, rhi, pw = stats(cells[("M", D, k)])
            covm = np.min([c.mean(axis=0) for c in cov], axis=0)
            size = np.maximum(rlo.mean(axis=0), rhi.mean(axis=0))
            powm = pw.mean(axis=0)
            rep[(D, k)] = (covm, size, powm)
            for i, c in enumerate(panel):
                rrows.append(dict(iso3=c, D=D, rho=rho, cobertura_fieller=float(covm[i]),
                                  tamano_lm=float(size[i]), potencia_lm_d2=float(powm[i])))
    prow = []
    for k, rho in enumerate(rhos):
        c1, s1, p1 = rep[(1, k)]
        c2, s2, p2 = rep[(2, k)]
        for i, c in enumerate(panel):
            prow.append(dict(iso3=c, rho=rho, cobertura_fieller=float(min(c1[i], c2[i])),
                             tamano_lm=float(max(s1[i], s2[i])), potencia_lm_d2=float(min(p1[i], p2[i]))))

    erows = []
    k1 = {(i, z): True for i in range(N) for z in (1, 2, 3)}
    k2 = {i: True for i in range(N)}
    worst = {(i, z): [0.0, 1.0] for i in range(N) for z in (1, 2, 3)}
    pz_new = {D: np.zeros((K, 3)) for D in (1, 2)}
    pz_old = {D: np.zeros((K, 3)) for D in (1, 2)}
    th = {float(r["rho"]): float(r["q0.5"]) for r in csv.DictReader(open(rho_c7_path)) if r["T"] == "63"}
    for D in (1, 2):
        for k, rho in enumerate(rhos):
            d = cells[("E", D, k)]
            rt = np.maximum(invert(d["rh"], 1), invert(d["rh"], 2))
            zc = zone_of(rt)
            zold = np.where(d["rh"] <= th[0.15], 1, np.where(d["rh"] <= th[0.45], 2, 3))
            for z in (1, 2, 3):
                pz_new[D][k, z - 1] = float((zc == z).mean())
                pz_old[D][k, z - 1] = float((zold == z).mean())
            cov, rlo, rhi, _ = stats(d)
            n = len(d["rh"])
            for i, c in enumerate(panel):
                for z in (1, 2, 3):
                    m = zc[:, i] == z
                    nz = int(m.sum())
                    s_c = max(rlo[m, i].mean(), rhi[m, i].mean()) if nz else float("nan")
                    s_j = max(rlo[m, i].sum(), rhi[m, i].sum()) / n
                    c_c = min(cv[m, i].mean() for cv in cov) if nz else float("nan")
                    nc_j = max((~cv[m, i]).sum() for cv in cov) / n
                    erows.append(dict(iso3=c, D=D, rho=rho, zona=z, n_zona=nz, n_celda=n,
                                      tamano_lm_cond=s_c, tamano_lm_conj=s_j,
                                      cobertura_fieller_cond=c_c, no_cobertura_conj=nc_j))
                    if nz >= NMIN:
                        k1[(i, z)] &= s_c <= K1_SIZE
                        worst[(i, z)][0] = max(worst[(i, z)][0], s_c)
                        if z == 1:
                            k2[i] &= c_c >= K2_COV
                            worst[(i, z)][1] = min(worst[(i, z)][1], c_c)
                    else:
                        k1[(i, z)] &= s_j <= K1_JOINT
                        if z == 1:
                            k2[i] &= nc_j <= K2_JOINT

    lrows = []
    for i, c in enumerate(panel):
        for z in (1, 2, 3):
            if z == 1:
                lm = "confirmatoria" if k1[(i, 1)] else "descriptiva"
                fie = "intervalo del giro" if k2[i] else "con advertencia (lectura de Z2)"
            elif z == 2:
                lm = "confirmatoria" if k1[(i, 2)] else "descriptiva"
                fie = "con advertencia"
            else:
                lm = "un rechazo es evidencia de U; el no rechazo no es informativo" if k1[(i, 3)] else "descriptiva"
                fie = "descriptiva"
            lrows.append(dict(iso3=c, zona=z, K1=k1[(i, z)], tamano_lm_cond_max=worst[(i, z)][0],
                              K2=(k2[i] if z == 1 else ""),
                              cobertura_fieller_cond_min=(worst[(i, 1)][1] if z == 1 else ""),
                              lectura_lind_mehlum=lm, lectura_fieller=fie))

    def write(name, rows):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    write("zone_m_rho.csv", mrows)
    write("zone_report.csv", rrows)
    write("zone_report_worst.csv", prow)
    write("zone_evaluation.csv", erows)
    write("zone_readings.csv", lrows)
    json.dump(dict(panel=panel, rho=rhos, mediana_D1=med[1].T.tolist(), mediana_D2=med[2].T.tolist(),
                   kmax_D1=kmax[1], kmax_D2=kmax[2],
                   regla="rho_tilde_i = max(inv_D1, inv_D2); interpolacion lineal en el tramo creciente [0, rho*] (kmax); 0 por debajo de m(0) y 0,9 desde m(rho*)",
                   zonas="Z1 <= 0,15 < Z2 <= 0,45 < Z3"),
              open(os.path.join(out, "zone_map.json"), "w"), indent=1)

    nrep = sum(len(d["rh"]) + d["nfail"] for d in cells.values())
    nfail = sum(d["nfail"] for d in cells.values())
    cpu = sum(float(d["seconds"]) for d in cells.values())
    log.append(f"Replicas: {nrep}; fallidas: {nfail}; CPU: {cpu / 3600:.2f} h")
    log.append("Mediana de rho_hat (media de las 21 economias) por rho, D1 / D2:")
    for k, rho in enumerate(rhos):
        log.append(f"  rho {rho:.2f}: {med[1][k].mean():.3f} / {med[2][k].mean():.3f}")
    log.append("P(Z1), P(Z2), P(Z3) agregadas en las 21 economias (conjunto E): regla nueva | tabla de C-7 sin control")
    for D in (1, 2):
        for k, rho in enumerate(rhos):
            a, b = pz_new[D][k], pz_old[D][k]
            log.append(f"  D{D} rho {rho:.2f}: {a[0]:.3f} {a[1]:.3f} {a[2]:.3f} | {b[0]:.3f} {b[1]:.3f} {b[2]:.3f}")
    log.append("Lecturas por pais y zona (K1: L-M; K2: Fieller en Z1):")
    for r in lrows:
        log.append(f"  {r['iso3']} Z{r['zona']}: K1 {r['K1']} (tamano cond. max {float(r['tamano_lm_cond_max']):.3f})"
                   + (f"; K2 {r['K2']} (cobertura cond. min {float(r['cobertura_fieller_cond_min']):.3f})" if r["zona"] == 1 else "")
                   + f" -> L-M {r['lectura_lind_mehlum']}; Fieller {r['lectura_fieller']}")
    open(os.path.join(out, "zones_summary.txt"), "w", encoding="utf-8").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main(*sys.argv[1:6], fallback=len(sys.argv) > 6 and sys.argv[6] == "--respaldo")
