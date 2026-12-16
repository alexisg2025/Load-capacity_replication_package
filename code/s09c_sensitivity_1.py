"""Sensitivities S-V1 to S-V3 (windows 1990-2023, 1991-2023, 1961-2025), S-M1 to S-M4 (samples),
S-R1 to S-R3 (breaks), S-C1 and S-C2 (control), R-Y1 to R-Y3 (income sources) and S-K1, S-K2
(kernel and bandwidth) (Sections 4.4-4.5).

Usage:  python s09c_sensitivity_1.py <package_root>
"""
import math
import sys

import numpy as np

import sensitivity_core as K

g, E = K.g, K.E
PANEL, CAN = K.PANEL, K.CAN


def same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))


def main():
    sha = K.check_inputs(sys.argv[2] if len(sys.argv) > 2 else K.EXTRACT_SHA)
    dat = K.load_extract()
    rules = E.Rules()
    Arow = {r["iso3"]: r for r in K.read_csv(K.TAB / "estimation/A_pais.csv")}
    zonesA = {c: int(Arow[c]["zona_lm"]) for c in PANEL}
    refA = {c: dict(zona=zonesA[c], c_iZ=float(Arow[c]["c_iZ"])) for c in PANEL}
    val = [f"Checks of s09c_sensitivity_1.py; extracto SHA-256 {sha}"]
    rows_p, rows_b, rows_q, units = [], [], [], {}

    def run(name, econ=None):
        sp = K.spec(name)
        U = {}
        for c in (econ or sp["universe"]):
            zfm = rules.zfm.get(c, True)
            r = K.fit(dat[c], c, sp, zfm)
            U[c] = r
            rows_p.append(K.country_row(c, r, sp, zfm, refA.get(c)))
        units[name] = U
        return U, sp

    UA, spA = run("A")
    dmax, mbad = 0.0, []
    for c in PANEL:
        o = rows_p[[i for i, r in enumerate(rows_p) if r["espec"] == "A" and r["iso3"] == c][0]]
        for k in ("b1", "b2", "gamma", "se_b1", "se_b2", "cov_b1b2", "se_gamma"):
            dmax = max(dmax, abs(o[k] - float(Arow[c][k])))
        if o["M_ancho_banda"] != int(Arow[c]["M_ancho_banda"]):
            mbad.append(c)
    val.append(f"V-a A reestimada frente a A_pais.csv (21 paises; b1, b2, gamma y covarianzas): "
               f"max|dif| {dmax:.2e}; M distinto en: {' '.join(mbad) or 'ninguno'}")
    if dmax != 0.0 or mbad:
        raise SystemExit("V-a failed")
    defs, cmps, refs = K.std_defs(PANEL)
    bA, qA = K.block_rows("A", UA, defs, cmps, K.Z05, "1,645", zonesA, rules, refs)
    Ab = {r["bloque"]: r for r in K.read_csv(K.TAB / "estimation/A_bloques.csv")}
    mapn = {"CAN": "CAN", "CHL": "CHL", "MEX": "MEX", "CAN6": "CAN6", "resto-15": "resto", "ALC-21": "ALL21",
            "resto-14 (sin HND)": "resto-14", "ALC-20 (sin HND)": "ALC-20"}
    db = max(abs(r[k] - float(Ab[mapn[r["bloque"]]][k])) for r in bA for k in ("b1", "b2", "se_b1", "se_b2", "cov_b1b2"))
    val.append(f"V-a bloques de A frente a A_bloques.csv (8 bloques; b1, b2 y covarianza robusta): max|dif| {db:.2e}")
    if db != 0.0:
        raise SystemExit("V-a (blocks) failed")
    sens = {(r["espec"], r["iso3"]): r for r in K.read_csv(K.TAB / "estimation/sens_pais.csv")}
    dmax = 0.0
    for name in ("S-V4", "S-D1"):
        sp = K.spec(name)
        for c in PANEL:
            r = K.fit(dat[c], c, sp, rules.zfm[c])
            o = K.country_row(c, r, sp, rules.zfm[c], refA[c])
            for k in ("b1", "b2", "gamma", "se_b1", "se_b2", "cov_b1b2", "C_T", "P_u"):
                dmax = max(dmax, abs(o[k] - float(sens[(name, c)][k])))
    val.append(f"V-b S-V4 y S-D1 reestimadas frente a sens_pais.csv (42 ecuaciones; coeficientes, "
               f"covarianzas, C_T y P_u): max|dif| {dmax:.2e}")
    if dmax != 0.0:
        raise SystemExit("V-b failed")
    rows_p[:] = [r for r in rows_p if r["espec"] != "A"]
    rows_b.extend([dict(r, espec="A (referencia)") for r in bA])
    rows_q.extend([dict(r, espec="A (referencia)") for r in qA])

    for name in ("S-V1", "S-V2", "S-V3"):
        U, sp = run(name)
        T = next(iter(U.values()))["T"]
        crit, cn = (K.stats.t.ppf(0.95, T - 5), f"t_0,95({T - 5})") if T <= 40 else (K.Z05, "1,645")
        d, cm, rf = K.std_defs(PANEL)
        b, q = K.block_rows(name, U, d, cm, crit, cn, zonesA, rules, rf)
        rows_b.extend(b)
        rows_q.extend(q)

    for name, flag in (("S-M1", "u_sm1"), ("S-M2", "u_sm2")):
        econ = [c for c in PANEL if dat[c]["u"][flag]]
        U = {c: UA[c] for c in econ}
        d, cm, rf = K.std_defs(econ)
        if name == "S-M1":
            d = {"CAN": list(CAN), "CHL": ["CHL"], "resto-SA": [c for c in econ if c not in CAN + ["CHL"]],
                 "SA-11": econ}
            cm = {"CAN-CHL": ("CAN", "CHL")}
        b, q = K.block_rows(name, U, d, cm, K.Z05, "1,645", zonesA, rules, rf)
        rows_b.extend(b)
        rows_q.extend(q)
        val.append(f"V-e {name}: {len(econ)} economias ({' '.join(econ)}); estimaciones por pais = A "
                   "(mismos objetos); solo cambian los bloques y la covarianza robusta")
    run("S-M3")
    U4, _ = run("S-M4")
    U = dict(UA)
    U.update(U4)
    d, cm, rf = K.std_defs(PANEL + ["JAM", "SLV"])
    b, q = K.block_rows("S-M4", U, d, cm, K.Z05, "1,645", zonesA, rules, rf)
    rows_b.extend(b)
    rows_q.extend(q)

    UR1, _ = run("S-R1")
    st = dat["ECU"]["step"][1:64]
    D = UR1["ECU"]["D"]
    ok = np.array_equal(D[:, 2], st) and np.array_equal(D, g.det_matrix(63, "ct", (39,)))
    val.append(f"V-d escalon de ECU: columna r_ecu_escalon (1961-2023) = det_matrix(63, 'ct', (39,)) "
               f"[primer anio con 1: {1961 + int(np.nonzero(st)[0][0])}]: {ok}")
    if not ok:
        raise SystemExit("V-d failed")
    U = dict(UA)
    U["ECU"] = UR1["ECU"]
    d, cm, rf = K.std_defs(PANEL)
    d = {k: v for k, v in d.items() if "ECU" in v or k in ("CHL", "MEX")}
    b, q = K.block_rows("S-R1", U, d, cm, K.Z05, "1,645", zonesA, rules, rf)
    rows_b.extend(b)
    rows_q.extend(q)
    fs = K.read_csv(K.ROOT / K.KNORRE_FS)
    cvrow = {kz: next(r for r in fs if r["kz"] == str(kz) and float(r["rho1"]) == 0.9 and r["brk"] == "none"
                      and float(r["n"]) == 0.1) for kz in (0, 1)}
    sr2, paths, vf, nvf = [], [], 0.0, 0
    for c in PANEL:
        dd = dat[c]
        y, x, z = dd["y"][:64], dd["x"][:64], dd["z"][:64]
        for esp, zz, kz in (("A", z[:, None], 1), ("S-C2", None, 0)):
            dz_cal = np.diff(z[:31])
            nota21 = ""
            if zz is not None and not np.any(dz_cal != 0):
                zz, kz = None, 0
                nota21 = "(b): v2x_pubcorr constante en 1960-1990; detector sin control"
            S, rr = g.knorre_path(y, x, zz, q=2, det="ct", m_obs=30)
            ref = g.fm_unit(y[:31], x[:31], None if zz is None else zz[:31], q=2, det="ct")
            vf = max(vf, float(np.max(np.abs(rr["theta"] - ref["theta"]))))
            nvf += 1
            stat, imax, h = g.knorre_stat(S, 30, 0.1, "ct")
            cv = float(cvrow[kz]["cv_finite_95"])
            yrs = 1960 + np.arange(31, 64)
            above = np.nonzero(h > cv)[0]
            sr2.append(dict(espec=f"S-R2 ({esp})", iso3=c, calibracion="1961-1990 (m = 30)", ventana="10 %",
                            g="s^5", k_I1=kz + 1, z_corregido_en_detector=(kz == 1),
                            estadistico=float(stat), anio_maximo=int(1960 + imax),
                            cv_muestra_finita_95=cv, cv_limite_ref=float(cvrow[kz]["cv_limit"]),
                            rechaza=bool(stat > cv), anio_primera_senal=int(yrs[above[0]]) if len(above) else "",
                            rechaza_cv_limite_ref=bool(stat > float(cvrow[kz]["cv_limit"])),
                            lectura=("ruptura detectada" if stat > cv else
                                     "sin evidencia de ruptura detectable (no certifica estabilidad; C-8)"),
                            nota=nota21 or ("control corregido en el detector, a diferencia de A"
                                            if (kz == 1 and not rules.zfm[c]) else "")))
            paths.extend(dict(espec=f"S-R2 ({esp})", iso3=c, anio=int(a), h=float(v), cv=cv) for a, v in zip(yrs, h))
    val.append(f"V-f S-R2: FM-OLS de calibracion de knorre_path frente a fm_unit en 1961-1990 ({nvf} casos; "
               "BRB sin control: "
               f"max|dif| {vf:.2e}; valores criticos de break_detector_fs.csv (rho = 0,9, ventana 0,1): "
               f"{cvrow[1]['cv_finite_95']} (k = 2) y {cvrow[0]['cv_finite_95']} (k = 1)")

    for name in ("S-C1", "S-C2", "R-Y1", "R-Y2", "R-Y3", "R-Y3b", "S-K1", "S-K2"):
        U, sp = run(name)
        d, cm, rf = K.std_defs(list(U))
        b, q = K.block_rows(name, U, d, cm, K.Z05, "1,645", zonesA, rules, rf)
        rows_b.extend(b)
        rows_q.extend(q)

    A = {c: K.country_row(c, UA[c], spA, rules.zfm[c], refA[c]) for c in PANEL}
    cons = []
    for r in rows_p:
        a = A.get(r["iso3"])
        if a is None:
            continue
        cons.append(dict(espec=r["espec"], iso3=r["iso3"], forma_A=a["forma"], forma=r["forma"],
                         misma_forma=r["forma"] == a["forma"], mismo_signo_b2=bool(np.sign(r["b2"]) == np.sign(a["b2"])),
                         lm_1645_A=a["lm_rechaza_1645"], lm_1645=r["lm_rechaza_1645"],
                         misma_lm_1645=r["lm_rechaza_1645"] == a["lm_rechaza_1645"],
                         conserva=(r["forma"] == a["forma"] and np.sign(r["b2"]) == np.sign(a["b2"])
                                   and r["lm_rechaza_1645"] == a["lm_rechaza_1645"])))
    bAd = {r["bloque"]: r for r in bA}
    for r in rows_b:
        a = bAd.get(r["bloque"])
        if a is None or r["espec"].startswith("A"):
            continue
        cons.append(dict(espec=r["espec"], iso3="bloque " + r["bloque"], forma_A=a["forma"], forma=r["forma"],
                         misma_forma=r["forma"] == a["forma"], mismo_signo_b2=bool(np.sign(r["b2"]) == np.sign(a["b2"])),
                         lm_1645_A=a["lm_rechaza_c_principal"], lm_1645=r["lm_rechaza_c_principal"],
                         misma_lm_1645=r["lm_rechaza_c_principal"] == a["lm_rechaza_c_principal"],
                         conserva=(r["forma"] == a["forma"] and np.sign(r["b2"]) == np.sign(a["b2"])
                                   and r["lm_rechaza_c_principal"] == a["lm_rechaza_c_principal"])))

    ry = []
    P = {(r["espec"], r["iso3"]): r for r in rows_p}
    for c in PANEL:
        cats = {"A": A[c]["forma"]}
        for nm in ("R-Y1", "R-Y2"):
            cats[nm] = P[(nm, c)]["forma"] if (nm, c) in P else "no disponible"
        binv = {k: (v == "U con giro dentro") if v != "no disponible" else None for k, v in cats.items()}
        av = [v for v in binv.values() if v is not None]
        ry.append(dict(iso3=c, regla=("nota, 2.3" if c in ("BOL", "ECU") else
                                      "extension declarada" if c == "HND" else "descriptiva"),
                       forma_A=cats["A"], forma_RY1=cats["R-Y1"], forma_RY2=cats["R-Y2"],
                       minimo_dentro_A=binv["A"], minimo_dentro_RY1=binv["R-Y1"], minimo_dentro_RY2=binv["R-Y2"],
                       robusto_binario=all(v == av[0] for v in av) and len(av) == 3,
                       robusto_tres_categorias=len({v for v in cats.values() if v != "no disponible"}) == 1
                       and "no disponible" not in cats.values(),
                       lectura=(("giro robusto a la fuente del ingreso" if all(v == av[0] for v in av) and len(av) == 3
                                 else "ubicacion dependiente de la fuente del ingreso") if c in ("BOL", "ECU", "HND")
                                else "")))

    K.write("P1_pais.csv", rows_p)
    K.write("P1_bloques.csv", rows_b)
    K.write("P1_Q5.csv", rows_q)
    K.write("P1_SR2.csv", sr2)
    K.write("P1_SR2_trayectorias.csv", paths)
    K.write("P1_conservacion.csv", cons)
    K.write("P1_RY_regla.csv", ry)
    open(K.OUT / "sensitivity_1_checks.txt", "w", encoding="utf-8", newline="\n").write("\n".join(val) + "\n")
    print("\n".join(val))


if __name__ == "__main__":
    main()
