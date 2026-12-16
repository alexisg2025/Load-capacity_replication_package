"""Aggregation of the country-level Monte Carlo: c_iZ as the worst case over the grid of rho within
each zone (set C), size with set E, robustness with set R and power at d = 2; frozen reading table.
Before any critical value is computed, the regenerated set E must reproduce zone_evaluation.csv.

Usage: python s05b_aggregate_country_cv.py <grid_country_cv.json> <chunk_dir> <calibration.json> <zone_map.json>
                            <zone_evaluation.csv> <out_dir> [--solo-valida] [files to hash ...]
Outputs: country_cv.csv, country_cv_readings.csv, country_cv_viability.csv, country_cv_size_power.csv,
         country_cv_validation.txt, country_cv_summary.txt
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

Z = 1.6448536269514722
PS = (0.25, 0.50, 0.75)
NMIN = 200
V1_SIZE, V2_SIZE, JOINT = 0.06, 0.075, 0.005
V3_POWER = 0.50
RHO_BAR = {1: 0.15, 2: 0.45, 3: 0.90}
NBOOT = 500
SEED = 20261115


def load(grid, cdir, which):
    cells = {}
    for ch in grid:
        if ch["set"] != which:
            continue
        f = os.path.join(cdir, ch["id"] + ".npz")
        if not os.path.exists(f):
            raise SystemExit(f"missing chunk {ch['id']}")
        d = dict(np.load(f))
        key = (ch.get("variant", ""), ch["D"], ch["k"])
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


def extremes(d):
    lo, hi = d["xr"][..., 0], d["xr"][..., 1]
    tlo, selo = tstat(d["b"], d["v"], lo)
    thi, sehi = tstat(d["b"], d["v"], hi)
    R = hi - lo
    b2 = 8.0 / R ** 2
    m = (lo + hi) / 2
    return tlo, thi, tlo + 2 * b2 * (lo - m) / selo, thi + 2 * b2 * (hi - m) / sehi


class Zoner:

    def __init__(self, mapa):
        self.rhos = mapa["rho"]
        self.med = {1: np.array(mapa["mediana_D1"]).T, 2: np.array(mapa["mediana_D2"]).T}
        self.kmax = {1: mapa["kmax_D1"], 2: mapa["kmax_D2"]}
        self.N = len(mapa["panel"])

    def invert(self, rh, D):
        K = len(self.rhos)
        out = np.empty_like(rh)
        for i in range(self.N):
            kk = self.kmax[D][i] + 1
            out[:, i] = np.interp(rh[:, i], self.med[D][:kk, i], self.rhos[:kk], left=0.0, right=self.rhos[kk - 1])
            if kk < K:
                out[:, i] = np.where(rh[:, i] >= self.med[D][kk - 1, i], self.rhos[-1], out[:, i])
        return out

    def zones(self, rh):
        rt = np.maximum(self.invert(rh, 1), self.invert(rh, 2))
        return np.where(rt <= 0.15 + 1e-12, 1, np.where(rt <= 0.45 + 1e-12, 2, 3))


def validate_E(cells, zoner, panel, rhos, ref_path):
    ref = list(csv.DictReader(open(ref_path)))
    rows = []
    for D in (1, 2):
        for k, rho in enumerate(rhos):
            d = cells[("", D, k)]
            zc = zoner.zones(d["rh"])
            b, v, lo, hi = d["b"], d["v"], d["xr"][..., 0], d["xr"][..., 1]
            cov = [np.abs(tstat(b, v, lo + p * (hi - lo))[0]) <= Z for p in PS]
            tlo, _ = tstat(b, v, lo)
            thi, _ = tstat(b, v, hi)
            rlo, rhi = tlo < -Z, thi > Z
            n = len(d["rh"])
            for i, c in enumerate(panel):
                for z in (1, 2, 3):
                    m = zc[:, i] == z
                    nz = int(m.sum())
                    s_c = max(rlo[m, i].mean(), rhi[m, i].mean()) if nz else float("nan")
                    s_j = max(rlo[m, i].sum(), rhi[m, i].sum()) / n
                    c_c = min(cv[m, i].mean() for cv in cov) if nz else float("nan")
                    nc_j = max((~cv[m, i]).sum() for cv in cov) / n
                    rows.append((c, D, rho, z, nz, n, s_c, s_j, c_c, nc_j))
    if len(rows) != len(ref):
        return False, f"filas: {len(rows)} frente a {len(ref)}"
    nbad = 0
    for new, old in zip(rows, ref):
        vals = (old["iso3"], int(old["D"]), float(old["rho"]), int(old["zona"]), int(old["n_zona"]), int(old["n_celda"]),
                float(old["tamano_lm_cond"]), float(old["tamano_lm_conj"]), float(old["cobertura_fieller_cond"]),
                float(old["no_cobertura_conj"]))
        for a, b in zip(new, vals):
            if isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b):
                continue
            if a != b:
                nbad += 1
                break
    return nbad == 0, f"{len(rows)} filas comparadas; {nbad} distintas"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(argv):
    grid_path, cdir, cal_path, mapa_path, ref_path, out = argv[:6]
    only_val = "--solo-valida" in argv[6:]
    hash_files = [a for a in argv[6:] if not a.startswith("--")]
    grid = json.load(open(grid_path))
    cal = json.load(open(cal_path))
    mapa = json.load(open(mapa_path))
    panel = cal["panel"]
    assert panel == mapa["panel"]
    N = len(panel)
    rhos = mapa["rho"]
    zoner = Zoner(mapa)
    os.makedirs(out, exist_ok=True)
    vlog = []

    E = load(grid, cdir, "E")
    ok, msg = validate_E(E, zoner, panel, rhos, ref_path)
    vlog.append(f"(i)+(ii) Conjunto E regenerado frente a zone_evaluation.csv de zone design: {msg} -> {'OK' if ok else 'FALLA'}")
    vlog.append("(iii) SHA-256 de insumos y scripts:")
    for f in [cal_path, mapa_path, ref_path, grid_path] + hash_files:
        vlog.append(f"  {sha(f)}  {os.path.basename(f)}")
    open(os.path.join(out, "country_cv_validation.txt"), "w", encoding="utf-8").write("\n".join(vlog) + "\n")
    print("\n".join(vlog))
    if not ok:
        raise SystemExit(1)
    if only_val:
        return

    Cc = load(grid, cdir, "C")
    Rc = load(grid, cdir, "R")
    rng = np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(12,)))

    cv = {}
    cvrows = []
    pre = {}
    for D in (1, 2):
        for k in range(len(rhos)):
            d = Cc[("", D, k)]
            tlo, thi, _, _ = extremes(d)
            pre[(D, k)] = (zoner.zones(d["rh"]), tlo, thi)
    for i, c in enumerate(panel):
        for z in (1, 2, 3):
            best, arg, ncells = -np.inf, None, 0
            for D in (1, 2):
                for k in range(len(rhos)):
                    zc, tlo, thi = pre[(D, k)]
                    m = zc[:, i] == z
                    if m.sum() < NMIN:
                        continue
                    ncells += 1
                    a, b = tlo[m, i], thi[m, i]
                    val = max(-np.quantile(a, 0.05), np.quantile(b, 0.95))
                    if val > best:
                        best, arg = val, (D, k, int(m.sum()), "min" if -np.quantile(a, 0.05) >= np.quantile(b, 0.95) else "max")
            if arg is None:
                cv[(i, z)] = np.nan
                cvrows.append(dict(iso3=c, zona=z, c_iz=float("nan"), D_arg="", rho_arg="", extremo_arg="",
                                   n_arg=0, celdas_validas=0, ic_lo=float("nan"), ic_hi=float("nan")))
                continue
            D, k, n, ext = arg
            zc, tlo, thi = pre[(D, k)]
            m = zc[:, i] == z
            s = -tlo[m, i] if ext == "min" else thi[m, i]
            bs = [np.quantile(s[rng.integers(0, len(s), len(s))], 0.95) for _ in range(NBOOT)]
            lo_, hi_ = np.quantile(bs, [0.025, 0.975])
            cv[(i, z)] = float(best)
            cvrows.append(dict(iso3=c, zona=z, c_iz=float(best), D_arg=D, rho_arg=rhos[k], extremo_arg=ext,
                               n_arg=n, celdas_validas=ncells, ic_lo=float(lo_), ic_hi=float(hi_)))

    tprows = []
    v1 = {(i, z): True for i in range(N) for z in (1, 2, 3)}
    v2 = {(i, z): True for i in range(N) for z in (1, 2, 3)}
    w1 = {(i, z): 0.0 for i in range(N) for z in (1, 2, 3)}
    w2 = {(i, z): 0.0 for i in range(N) for z in (1, 2, 3)}
    pw3 = {(i, z): np.nan for i in range(N) for z in (1, 2, 3)}

    def assess(cells, key, label, flag, worst, thr):
        d = cells[key]
        var, D, k = key
        zc = zoner.zones(d["rh"])
        tlo, thi, plo, phi_ = extremes(d)
        n = len(d["rh"])
        for i, c in enumerate(panel):
            for z in (1, 2, 3):
                cc = cv[(i, z)]
                m = zc[:, i] == z
                nz = int(m.sum())
                if np.isnan(cc):
                    tprows.append(dict(conjunto=label, variante=var, iso3=c, D=D, rho=rhos[k], zona=z, n_zona=nz,
                                       n_celda=n, c_iz=cc, tamano_cond=float("nan"), tamano_conj=float("nan"),
                                       tamano_cond_1645=float("nan"), potencia_cond_d2=float("nan")))
                    continue
                rlo, rhi = tlo[m, i] < -cc, thi[m, i] > cc
                s_c = max(rlo.mean(), rhi.mean()) if nz else float("nan")
                s_j = max(rlo.sum(), rhi.sum()) / n
                s_n = max((tlo[m, i] < -Z).mean(), (thi[m, i] > Z).mean()) if nz else float("nan")
                pw = ((plo[m, i] < -cc) & (phi_[m, i] > cc)).mean() if nz else float("nan")
                tprows.append(dict(conjunto=label, variante=var, iso3=c, D=D, rho=rhos[k], zona=z, n_zona=nz, n_celda=n,
                                   c_iz=cc, tamano_cond=s_c, tamano_conj=s_j, tamano_cond_1645=s_n,
                                   potencia_cond_d2=pw))
                if nz >= NMIN:
                    flag[(i, z)] &= s_c <= thr
                    worst[(i, z)] = max(worst[(i, z)], s_c)
                else:
                    flag[(i, z)] &= s_j <= JOINT
                if label == "E" and abs(rhos[k] - RHO_BAR[z]) < 1e-9 and nz >= NMIN:
                    prev = pw3[(i, z)]
                    pw3[(i, z)] = pw if np.isnan(prev) else min(prev, pw)

    for key in sorted(E):
        assess(E, key, "E", v1, w1, V1_SIZE)
    for key in sorted(Rc):
        assess(Rc, key, "R", v2, w2, V2_SIZE)

    vrows, lrows = [], []
    for i, c in enumerate(panel):
        for z in (1, 2, 3):
            cc = cv[(i, z)]
            viable = (not np.isnan(cc)) and v1[(i, z)] and v2[(i, z)]
            p3 = pw3[(i, z)]
            vrows.append(dict(iso3=c, zona=z, c_iz=cc, V1=(v1[(i, z)] if not np.isnan(cc) else ""),
                              tamano_max_E=w1[(i, z)], V2=(v2[(i, z)] if not np.isnan(cc) else ""),
                              tamano_max_R=w2[(i, z)], potencia_d2_rho_bar=p3, viable=viable))
            if viable:
                lect = ("confirmatoria al 5 %; un rechazo es evidencia de U" +
                        ("; el no rechazo no es informativo (C-9)" if (np.isnan(p3) or p3 < V3_POWER) else ""))
            else:
                lect = "descriptiva (t de cada extremo, 1,645 y c_iZ como referencia)"
            lrows.append(dict(iso3=c, zona=z, c_iz=cc, viable=viable, lectura_lind_mehlum=lect))

    def write(name, rows):
        with open(os.path.join(out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    write("country_cv.csv", cvrows)
    write("country_cv_size_power.csv", tprows)
    write("country_cv_viability.csv", vrows)
    write("country_cv_readings.csv", lrows)

    log = []
    allc = {**{("E",) + k: v for k, v in E.items()}, **{("C",) + k: v for k, v in Cc.items()},
            **{("R",) + k: v for k, v in Rc.items()}}
    nrep = sum(len(d["rh"]) + d["nfail"] for d in allc.values())
    nfail = sum(d["nfail"] for d in allc.values())
    cpu = sum(float(d["seconds"]) for d in allc.values())
    log.append(f"Replicas: {nrep}; fallidas: {nfail}; CPU: {cpu / 3600:.2f} h")
    log.append("Valores criticos c_iZ (pais x zona), viabilidad y potencia (d = 2, rho_bar de la zona):")
    for r in vrows:
        cr = next(x for x in cvrows if x["iso3"] == r["iso3"] and x["zona"] == r["zona"])
        cs = "sin calcular" if np.isnan(r["c_iz"]) else (f"{r['c_iz']:.3f} [{cr['ic_lo']:.3f}; {cr['ic_hi']:.3f}] "
                                                          f"(D{cr['D_arg']}, rho {cr['rho_arg']}, {cr['extremo_arg']})")
        log.append(f"  {r['iso3']} Z{r['zona']}: c = {cs}; V1 {r['V1']} (max {r['tamano_max_E']:.3f}); "
                   f"V2 {r['V2']} (max {r['tamano_max_R']:.3f}); potencia {r['potencia_d2_rho_bar']:.3f}; "
                   f"viable {r['viable']}")
    nv = sum(r["viable"] for r in vrows)
    log.append(f"Unidades pais x zona viables: {nv} de {len(vrows)}")
    for z in (1, 2, 3):
        log.append(f"  Z{z}: {sum(r['viable'] for r in vrows if r['zona'] == z)} de {N}")
    open(os.path.join(out, "country_cv_summary.txt"), "w", encoding="utf-8").write("\n".join(vlog + [""] + log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main(sys.argv[1:])
