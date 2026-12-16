"""Independent recomputation of the decomposition with the standard library (logarithms of ratios),
compared with decomposition.csv (check V12).

Usage:  python s06b_verify_decomposition.py
Output: results/decomposition/decomposition_verification.txt
"""

import csv
import hashlib
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
MASTER = RAIZ / "data" / "lcf_lac_panel.csv"
SHA_MASTER = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
T1 = RAIZ / "results" / "decomposition" / "decomposition.csv"
SALIDA = RAIZ / "results" / "decomposition" / "decomposition_verification.txt"
TOL = 1e-12
SUBP = {"P": (1961, 2023), "P1": (1961, 1990), "P2": (1990, 2023), "SV2": (1991, 2023)}


def main():
    h = hashlib.sha256(MASTER.read_bytes()).hexdigest()
    if h != SHA_MASTER:
        print(f"DETENIDO: SHA-256 de la base = {h}", file=sys.stderr)
        sys.exit(1)

    base = {}
    bloque = {}
    panel, ac12 = set(), set()
    with open(MASTER, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["u_panel21"] != "1":
                continue
            iso, t = r["iso3"], int(r["anio"])
            panel.add(iso)
            bloque[iso] = r["bloque"]
            if r["u_ac12"] == "1":
                ac12.add(iso)
            if t >= 1961:
                base[(iso, t)] = r

    def val(iso, t, col):
        return float(base[(iso, t)][col])

    def pob(iso, t):
        return float(base[(iso, t)]["nefba_pop_miles"]) * 1000.0

    def econ(iso, v, t0, t1):
        ef = "efp_tot_gha" if v == "p" else "efc_tot_gha"
        bc0, bc1 = val(iso, t0, "bc_tot_gha"), val(iso, t1, "bc_tot_gha")
        ef0, ef1 = val(iso, t0, ef), val(iso, t1, ef)
        p0, p1 = pob(iso, t0), pob(iso, t1)
        return (math.log((bc1 / ef1) / (bc0 / ef0)), math.log(bc1 / bc0),
                -math.log(p1 / p0), -math.log((ef1 / p1) / (ef0 / p0)))

    def agregado(miembros, v, t0, t1):
        ef = "efp_tot_gha" if v == "p" else "efc_tot_gha"
        s = {}
        for t in (t0, t1):
            s[t] = (sum(val(i, t, "bc_tot_gha") for i in miembros),
                    sum(val(i, t, ef) for i in miembros),
                    sum(pob(i, t) for i in miembros))
        (b0, e0, p0), (b1, e1, p1) = s[t0], s[t1]
        return (math.log((b1 / e1) / (b0 / e0)), math.log(b1 / b0),
                -math.log(p1 / p0), -math.log((e1 / p1) / (e0 / p0)))

    orden = ["CAN", "CHL", "MEX", "resto"]
    bloques = {}
    for v in ("p", "c"):
        univ = sorted(panel) if v == "p" else sorted(ac12)
        grupos = {b: [i for i in univ if bloque[i] == b] for b in orden}
        nombres = {"CAN": "CAN", "CHL": "CHL", "MEX": "MEX", "resto": "resto"} if v == "p" else \
            {"CAN": "CAN-c", "CHL": "CHL", "MEX": "MEX", "resto": "resto-c"}
        bloques[v] = {nombres[b]: grupos[b] for b in orden}
        bloques[v]["ALC-21" if v == "p" else "ALC-12"] = univ

    t1 = {}
    with open(T1, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["extremos"] == "puntual" and r["subperiodo"] in SUBP:
                t1[(r["version"], r["unidad"], r["tipo"], r["subperiodo"])] = r

    claves = ("d_lnlcf", "c_bc", "c_pob", "c_ef")
    emax = {"economia": 0.0, "bloque_media": 0.0, "bloque_agregado": 0.0}
    n = {k: 0 for k in emax}
    for v in ("p", "c"):
        univ = sorted(panel) if v == "p" else sorted(ac12)
        for sp, (a, b) in SUBP.items():
            cont = {i: econ(i, v, a, b) for i in univ}
            for i in univ:
                r = t1[(v, i, "economia", sp)]
                for k, x in zip(claves, cont[i]):
                    emax["economia"] = max(emax["economia"], abs(float(r[k]) - x))
                n["economia"] += 1
            for nb, miembros in bloques[v].items():
                med = [sum(cont[i][j] for i in miembros) / len(miembros) for j in range(4)]
                r = t1[(v, nb, "bloque_media", sp)]
                for k, x in zip(claves, med):
                    emax["bloque_media"] = max(emax["bloque_media"], abs(float(r[k]) - x))
                n["bloque_media"] += 1
                r = t1[(v, nb, "bloque_agregado", sp)]
                for k, x in zip(claves, agregado(miembros, v, a, b)):
                    emax["bloque_agregado"] = max(emax["bloque_agregado"], abs(float(r[k]) - x))
                n["bloque_agregado"] += 1

    ok = all(e <= TOL for e in emax.values())
    lineas = ["V12: recalculo independiente de la descomposicion (biblioteca estandar, logaritmos de cocientes)",
              f"Base: master_v1.1.csv, SHA-256 {h}"]
    for k in emax:
        lineas.append(f"{k}: {n[k]} filas (P, P1, P2, SV2; ambas versiones); "
                      f"diferencia maxima {emax[k]:.3e}")
    lineas.append("V12 superada" if ok else "V12 FALLIDA")
    SALIDA.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
