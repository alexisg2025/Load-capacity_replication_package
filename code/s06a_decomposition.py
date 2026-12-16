"""Exact decomposition of the change in the LCF (Table 1, Tables A6-A7 totals, Figure 1 inputs).

ln LCF = ln BC^tot - ln P - ln EF^pc, with EF^pc = EF^tot / P computed from totals in global hectares
and with the population of the footprint accounts (nefba_pop_miles x 1000).  Production version
(21 economies) and consumption version (12 economies).  Contributions in log points by economy,
block (simple mean and aggregate) and subperiod; checks V0-V11.  If the outputs already exist, the
new run is compared with them (V11) and nothing is overwritten when they differ.

Usage:  python s06a_decomposition.py
Outputs: results/decomposition/ and results/figures/decomposition/
"""

import csv
import hashlib
import io
import math
import platform
import sys
from datetime import datetime
from pathlib import Path

import numpy
import openpyxl
from openpyxl.styles import Font

RAIZ = Path(__file__).resolve().parents[1]
MASTER = RAIZ / "data" / "lcf_lac_panel.csv"
SHA_MASTER = "236c0de1f8bec625e01a3775303ea29ef57208753305b33b7c17879dacde11c3"
DIR_TAB = RAIZ / "results" / "decomposition"
DIR_FIG = RAIZ / "results" / "figures" / "decomposition"

TOL = 1e-12
UMBRAL_CUOTA = 0.05
FECHA_FIJA = datetime(2026, 11, 15)

BLOQUES = {
    "CAN": ["BOL", "COL", "ECU", "PER"],
    "CHL": ["CHL"],
    "MEX": ["MEX"],
    "resto": ["ARG", "BRA", "BRB", "CRI", "DOM", "GTM", "GUY", "HND", "HTI",
              "NIC", "PAN", "PRY", "SUR", "TTO", "URY"],
}
ORDEN_BLOQUE = ["CAN", "CHL", "MEX", "resto"]
AC12 = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "HTI", "MEX",
        "PER", "PRY"]
NOMBRES = {"BOL": "Bolivia", "COL": "Colombia", "ECU": "Ecuador",
           "PER": "Perú", "CHL": "Chile", "MEX": "México"}

SUBPERIODOS = [
    ("P", 1961, 2023, "T1"),
    ("P1", 1961, 1990, "T1"),
    ("P2", 1990, 2023, "T1"),
    ("SV2", 1991, 2023, "T1"),
    ("SV4", 1961, 2019, "T1A"),
    ("SV3", 1961, 2025, "T1A"),
    ("SV3b", 2023, 2025, "T1A"),
]
MEDIA3 = ["P", "P1", "P2", "SV2", "SV4"]
L4 = ("L4", 1991, 2022)
ORDEN_SP = [s[0] for s in SUBPERIODOS] + ["L4"]

VERSIONES = ("p", "c")
COL_EF = {"p": "efp", "c": "efc"}

CAMPOS = ["tabla", "version", "unidad", "tipo", "n", "miembros", "subperiodo",
          "t0", "t1", "extremos", "lcf_t0", "lcf_t1", "d_lnlcf", "c_bc",
          "c_pob", "c_ef", "d_lnbcpc", "s_bc", "s_pob", "s_ef",
          "d_lnlcf_anual", "c_bc_anual", "c_pob_anual", "c_ef_anual",
          "min_d_lnlcf", "max_d_lnlcf", "min_c_bc", "max_c_bc",
          "min_c_pob", "max_c_pob", "min_c_ef", "max_c_ef", "marca"]

C_BC, C_POB, C_EF = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, SECUND, TENUE, REJILLA, FONDO = ("#0b0b0b", "#52514e", "#8a8984",
                                        "#e4e3df", "#fcfcfb")
FUENTE_SVG = "Helvetica, Arial, sans-serif"


class FalloValidacion(Exception):
    pass


def falla(msg):
    raise FalloValidacion(msg)


def sha256_archivo(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def num(s):
    return float(s) if s != "" else None


def media(xs):
    return math.fsum(xs) / len(xs)


def leer_base(informe):
    sha = sha256_archivo(MASTER)
    if sha != SHA_MASTER:
        falla(f"V0: SHA-256 de master_v1.1.csv = {sha}; referencia {SHA_MASTER}")
    informe.append(f"V0 superada: SHA-256 de master_v1.1.csv = {sha}")

    with open(MASTER, encoding="utf-8", newline="") as f:
        filas = list(csv.DictReader(f))

    claves = [(r["iso3"], r["anio"]) for r in filas]
    if len(set(claves)) != len(claves):
        falla("V1: claves iso3-anio duplicadas")
    panel = sorted({r["iso3"] for r in filas if r["u_panel21"] == "1"})
    esperado = sorted(sum(BLOQUES.values(), []))
    if panel != esperado:
        falla(f"V1: u_panel21 = {panel}; nota = {esperado}")
    ac12 = sorted({r["iso3"] for r in filas if r["u_ac12"] == "1"})
    if ac12 != sorted(AC12):
        falla(f"V1: u_ac12 = {ac12}; nota = {sorted(AC12)}")
    for r in filas:
        if r["iso3"] in panel:
            b = [k for k, v in BLOQUES.items() if r["iso3"] in v][0]
            if r["bloque"] != b:
                falla(f"V1: bloque de {r['iso3']} = {r['bloque']}; nota = {b}")
    informe.append(f"V1 superada: {len(filas)} filas con clave unica; 21 economias "
                   "en u_panel21 y 12 en u_ac12, iguales a la nota; bloques "
                   "CAN (4), CHL, MEX y resto (15) iguales a la nota (sec. 4.1)")

    datos = {}
    for r in filas:
        iso, t = r["iso3"], int(r["anio"])
        if iso not in panel or t < 1961:
            continue
        pop_miles = num(r["nefba_pop_miles"])
        datos.setdefault(iso, {})[t] = {
            "bc": num(r["bc_tot_gha"]), "efp": num(r["efp_tot_gha"]),
            "efc": num(r["efc_tot_gha"]),
            "pop": None if pop_miles is None else pop_miles * 1000.0,
            "ln_lcf_p": num(r["ln_lcf_p"]), "ln_lcf_c": num(r["ln_lcf_c"]),
            "lcf_p": num(r["lcf_p"]), "lcf_c": num(r["lcf_c"]),
            "bc_pc": num(r["bc_pc_gha"]), "efp_pc": num(r["efp_pc_gha"]),
            "efc_pc": num(r["efc_pc_gha"]), "e": r["nefba_e"],
            "flag": r["nefba_flag"], "wdi_pop": num(r["wdi_pop"]),
            "pop_ingreso": num(r["pop_ingreso"]),
        }

    for iso in panel:
        for t in range(1961, 2026):
            d = datos[iso].get(t)
            if d is None:
                falla(f"V2: falta la fila {iso} {t}")
            for k in ("bc", "efp", "pop", "ln_lcf_p", "lcf_p"):
                if d[k] is None or (k in ("bc", "efp", "pop", "lcf_p") and d[k] <= 0):
                    falla(f"V2: {k} ausente o no positivo en {iso} {t}")
            if iso in AC12:
                for k in ("efc", "ln_lcf_c", "lcf_c"):
                    if d[k] is None or (k != "ln_lcf_c" and d[k] <= 0):
                        falla(f"V2: {k} ausente o no positivo en {iso} {t}")
    informe.append("V2 superada: BC, EFp, poblacion de la fuente, ln_lcf_p y "
                   "lcf_p completos y positivos en 1961-2025 en las 21 economias; "
                   "EFc, ln_lcf_c y lcf_c en las 12 de A-c")
    return datos, panel


def componentes(datos, panel, informe):
    comp = {"p": {}, "c": {}}
    e_def = e_id = 0.0
    n = 0
    for v in VERSIONES:
        for iso in panel:
            if v == "c" and iso not in AC12:
                continue
            serie = {}
            for t, d in datos[iso].items():
                bc, ef, pop = d["bc"], d[COL_EF[v]], d["pop"]
                ln_bc = math.log(bc)
                ln_pob = math.log(pop)
                ln_efpc = math.log(ef / pop)
                ln_lcf = d["ln_lcf_" + v]
                e_def = max(e_def, abs(ln_lcf - (math.log(bc) - math.log(ef))))
                e_id = max(e_id, abs(ln_lcf - (ln_bc - ln_pob - ln_efpc)))
                n += 1
                serie[t] = (ln_bc, ln_pob, ln_efpc, ln_lcf)
            comp[v][iso] = serie
    if e_def > TOL or e_id > TOL:
        falla(f"V3: error de la identidad {e_def:.3e} / {e_id:.3e}")
    informe.append(f"V3 superada: {n} pares economia-anio (1961-2025, ambas "
                   f"versiones); |ln_lcf - (ln BC - ln EF)| max = {e_def:.3e}; "
                   f"|ln_lcf - (ln BC - ln Pob - ln EF^pc)| max = {e_id:.3e}")
    return comp


def componentes_agregados(datos, miembros, v):
    serie = {}
    for t in range(1961, 2026):
        sbc = math.fsum(datos[i][t]["bc"] for i in miembros)
        sef = math.fsum(datos[i][t][COL_EF[v]] for i in miembros)
        spop = math.fsum(datos[i][t]["pop"] for i in miembros)
        serie[t] = (math.log(sbc), math.log(spop), math.log(sef / spop),
                    math.log(sbc / sef))
    return serie


def extremos(t0, t1, modo):
    if modo == "puntual":
        return [t0], [t1]
    return [t0, t0 + 1, t0 + 2], [t1 - 2, t1 - 1, t1]


def descomponer(serie, ini, fin):
    def m(anios, k):
        return media([serie[a][k] for a in anios])
    d = m(fin, 3) - m(ini, 3)
    return d, m(fin, 0) - m(ini, 0), -(m(fin, 1) - m(ini, 1)), -(m(fin, 2) - m(ini, 2))


def armar_fila(tabla, v, unidad, tipo, miembros, sp, t0, t1, modo,
               lcf0, lcf1, d, cbc, cpob, cef, marca, rangos=None):
    f = dict.fromkeys(CAMPOS)
    f.update(tabla=tabla, version=v, unidad=unidad, tipo=tipo,
             n=len(miembros), miembros=" ".join(miembros), subperiodo=sp,
             t0=t0, t1=t1, extremos=modo, lcf_t0=lcf0, lcf_t1=lcf1,
             d_lnlcf=d, c_bc=cbc, c_pob=cpob, c_ef=cef, d_lnbcpc=cbc + cpob,
             marca=marca)
    if abs(d) >= UMBRAL_CUOTA:
        f.update(s_bc=cbc / d, s_pob=cpob / d, s_ef=cef / d)
    largo = t1 - t0
    f.update(d_lnlcf_anual=d / largo, c_bc_anual=cbc / largo,
             c_pob_anual=cpob / largo, c_ef_anual=cef / largo)
    if rangos:
        f.update(rangos)
    return f


def marca_e(datos, miembros, anios):
    return any(datos[i][a]["e"] == "1" for i in miembros for a in anios)


def unir_marcas(*ms):
    return ";".join(m for m in ms if m)


def especificaciones():
    out = []
    for sp, t0, t1, tabla in SUBPERIODOS:
        out.append((sp, t0, t1, tabla, "puntual"))
    for sp, t0, t1, _ in SUBPERIODOS:
        if sp in MEDIA3:
            out.append((sp, t0, t1, "T1A", "media3"))
    return out


def bloques_version(v):
    if v == "p":
        return [("CAN", BLOQUES["CAN"]), ("CHL", ["CHL"]), ("MEX", ["MEX"]),
                ("resto", BLOQUES["resto"]),
                ("ALC-21", sum((BLOQUES[b] for b in ORDEN_BLOQUE), []))]
    filt = lambda xs: [x for x in xs if x in AC12]
    return [("CAN-c", filt(BLOQUES["CAN"])), ("CHL", ["CHL"]), ("MEX", ["MEX"]),
            ("resto-c", filt(BLOQUES["resto"])),
            ("ALC-12", filt(sum((BLOQUES[b] for b in ORDEN_BLOQUE), [])))]


def economias_version(v):
    orden = sum((BLOQUES[b] for b in ORDEN_BLOQUE), [])
    return orden if v == "p" else [i for i in orden if i in AC12]


def calcular(datos, comp):
    filas = []
    specs = especificaciones()
    for v in VERSIONES:
        lcf_col = "lcf_" + v
        for iso in economias_version(v):
            mas = "+" if any(datos[iso][t]["flag"] == "+" for t in range(1961, 2024)) else ""
            lista = list(specs)
            if v == "p" and iso == "ECU":
                lista.append((L4[0], L4[1], L4[2], "T1A", "puntual"))
            for sp, t0, t1, tabla, modo in lista:
                ini, fin = extremos(t0, t1, modo)
                d, cbc, cpob, cef = descomponer(comp[v][iso], ini, fin)
                if modo == "puntual":
                    lcf0, lcf1 = datos[iso][t0][lcf_col], datos[iso][t1][lcf_col]
                else:
                    lcf0 = math.exp(media([comp[v][iso][a][3] for a in ini]))
                    lcf1 = math.exp(media([comp[v][iso][a][3] for a in fin]))
                me = "E" if marca_e(datos, [iso], ini + fin) else ""
                ml4 = "L4" if sp == "L4" else ""
                filas.append(armar_fila(tabla, v, iso, "economia", [iso], sp, t0, t1,
                                        modo, lcf0, lcf1, d, cbc, cpob, cef,
                                        unir_marcas(me, ml4, mas)))
        por_clave = {(f["unidad"], f["subperiodo"], f["extremos"]): f
                     for f in filas if f["version"] == v and f["tipo"] == "economia"}
        for nombre, miembros in bloques_version(v):
            agr = componentes_agregados(datos, miembros, v)
            for sp, t0, t1, tabla, modo in specs:
                ini, fin = extremos(t0, t1, modo)
                me = "E" if marca_e(datos, miembros, ini + fin) else ""
                fe = [por_clave[(i, sp, modo)] for i in miembros]
                vals = {k: [x[k] for x in fe] for k in ("d_lnlcf", "c_bc", "c_pob", "c_ef")}
                rangos = {}
                for k, xs in vals.items():
                    rangos["min_" + k] = min(xs)
                    rangos["max_" + k] = max(xs)
                filas.append(armar_fila(tabla, v, nombre, "bloque_media", miembros, sp,
                                        t0, t1, modo, None, None,
                                        media(vals["d_lnlcf"]), media(vals["c_bc"]),
                                        media(vals["c_pob"]), media(vals["c_ef"]),
                                        me, rangos))
                d, cbc, cpob, cef = descomponer(agr, ini, fin)
                lcf0 = math.exp(media([agr[a][3] for a in ini]))
                lcf1 = math.exp(media([agr[a][3] for a in fin]))
                filas.append(armar_fila("T1A", v, nombre, "bloque_agregado", miembros,
                                        sp, t0, t1, modo, lcf0, lcf1, d, cbc, cpob,
                                        cef, me))
    return filas


def ordenar(filas):
    o_tabla = {"T1": 0, "T1A": 1}
    o_tipo = {"economia": 0, "bloque_media": 1, "bloque_agregado": 2}
    o_ver = {"p": 0, "c": 1}

    def clave(f):
        unidades = economias_version(f["version"]) if f["tipo"] == "economia" else \
            [b for b, _ in bloques_version(f["version"])]
        return (o_tabla[f["tabla"]], o_ver[f["version"]], o_tipo[f["tipo"]],
                unidades.index(f["unidad"]), ORDEN_SP.index(f["subperiodo"]),
                0 if f["extremos"] == "puntual" else 1)
    return sorted(filas, key=clave)


def validar(filas, datos, panel, informe):
    e4 = e6m = e6a = 0.0
    for f in filas:
        err = abs(f["d_lnlcf"] - (f["c_bc"] + f["c_pob"] + f["c_ef"]))
        if f["tipo"] == "economia":
            e4 = max(e4, err)
        elif f["tipo"] == "bloque_media":
            e6m = max(e6m, err)
        else:
            e6a = max(e6a, err)
    if e4 > TOL:
        falla(f"V4: error maximo {e4:.3e}")
    informe.append(f"V4 superada: |D ln LCF (base) - (c_BC + c_Pob + c_EF)| max = "
                   f"{e4:.3e} en {sum(f['tipo'] == 'economia' for f in filas)} filas de economia")
    if e6m > TOL or e6a > TOL:
        falla(f"V6: error maximo {e6m:.3e} (media) / {e6a:.3e} (agregado)")
    informe.append(f"V6 superada: aditividad en los bloques, max = {e6m:.3e} "
                   f"(media simple) y {e6a:.3e} (agregado)")

    idx = {(f["version"], f["unidad"], f["tipo"], f["subperiodo"], f["extremos"]): f
           for f in filas}
    e5 = 0.0
    nv5 = 0
    for (v, u, tp, sp, modo), f in idx.items():
        if sp != "P" or modo != "puntual":
            continue
        f1, f2 = idx[(v, u, tp, "P1", modo)], idx[(v, u, tp, "P2", modo)]
        for k in ("d_lnlcf", "c_bc", "c_pob", "c_ef"):
            e5 = max(e5, abs(f[k] - (f1[k] + f2[k])))
        nv5 += 1
    if e5 > TOL:
        falla(f"V5: error maximo {e5:.3e}")
    informe.append(f"V5 superada: P = P1 + P2 en {nv5} unidades (economias y "
                   f"bloques, ambas versiones), max = {e5:.3e}")

    e7 = 0.0
    n7 = nd7 = 0
    for f in filas:
        if f["s_bc"] is None:
            nd7 += 1
            continue
        e7 = max(e7, abs(f["s_bc"] + f["s_pob"] + f["s_ef"] - 1.0))
        n7 += 1
    if e7 > TOL:
        falla(f"V7: error maximo {e7:.3e}")
    informe.append(f"V7 superada: suma de cuotas = 1 en {n7} filas, max = {e7:.3e}; "
                   f"{nd7} filas con |D ln LCF| < {UMBRAL_CUOTA} sin cuotas (n. d.)")

    for f in filas:
        if f["tabla"] == "T1" and ("E" in f["marca"].split(";") or f["t1"] > 2023):
            falla(f"V9: fila de T1 con bandera E: {f['unidad']} {f['subperiodo']}")
    n_e = sum("E" in f["marca"].split(";") for f in filas)
    sv3 = all("E" in f["marca"].split(";") for f in filas if f["subperiodo"] in ("SV3", "SV3b"))
    if not sv3:
        falla("V9: alguna fila de SV3 sin la marca E")
    informe.append(f"V9 superada: ninguna fila de T1 usa 2024-2025; las {n_e} filas "
                   "de SV3 llevan la marca E")

    lineas = []
    for col, ef in (("bc_pc", "bc"), ("efp_pc", "efp"), ("efc_pc", "efc")):
        econ = AC12 if ef == "efc" else panel
        difs = [abs(datos[i][t][ef] / datos[i][t]["pop"] - datos[i][t][col])
                for i in econ for t in range(1961, 2024)]
        lineas.append(f"{col}: max {max(difs):.5f} gha en {len(difs)} celdas; "
                      f"{sum(x > 0.0051 for x in difs)} por encima de 0,0051")
    informe.append("V8 (documental): per capita construido (total / poblacion de la "
                   "fuente) frente al publicado (dos decimales), 1961-2023: " + "; ".join(lineas))

    def dif_rel(anios):
        tto = max(abs(datos["TTO"][t]["pop"] / datos["TTO"][t]["pop_ingreso"] - 1) for t in anios)
        otras = max(abs(datos[i][t]["pop"] / datos[i][t]["wdi_pop"] - 1)
                    for i in panel if i != "TTO" for t in anios)
        return tto, otras
    a, b = dif_rel(range(1961, 2024))
    c, d = dif_rel(range(2024, 2026))
    informe.append(f"V10 (documental): |Pob fuente / Pob WPP 2024 - 1| en TTO, max "
                   f"{a:.2e} (1961-2023) y {c:.2e} (2024-2025); |Pob fuente / Pob WDI - 1| "
                   f"en las otras 20 economias, max {b:.2e} (1961-2023) y {d:.2e} (2024-2025)")


def texto_celda(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return repr(x)
    return str(x)


def csv_bytes(filas):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(CAMPOS)
    for f in filas:
        w.writerow([texto_celda(f[k]) for k in CAMPOS])
    return buf.getvalue().encode("utf-8")


def xlsx_libro(filas, informe):
    wb = openpyxl.Workbook()
    wb.properties.creator = "LCF-CAN"
    wb.properties.created = FECHA_FIJA
    wb.properties.modified = FECHA_FIJA
    hojas = [
        ("T1_p", lambda f: f["tabla"] == "T1" and f["version"] == "p" and f["tipo"] == "economia"),
        ("T1_c", lambda f: f["tabla"] == "T1" and f["version"] == "c" and f["tipo"] == "economia"),
        ("T1_bloques", lambda f: f["tabla"] == "T1" and f["tipo"] == "bloque_media"),
        ("T1A_apendice", lambda f: f["tabla"] == "T1A"),
    ]
    primera = True
    for nombre, cond in hojas:
        ws = wb.active if primera else wb.create_sheet()
        primera = False
        ws.title = nombre
        ws.append(CAMPOS)
        for c in ws[1]:
            c.font = Font(bold=True)
        for f in filas:
            if cond(f):
                ws.append([f[k] for k in CAMPOS])
        ws.freeze_panes = "A2"
    ws = wb.create_sheet("validaciones")
    for linea in informe:
        ws.append([linea])
    return wb


def xlsx_valores(origen):
    wb = openpyxl.load_workbook(origen, read_only=True)
    out = {ws.title: [tuple(r) for r in ws.iter_rows(values_only=True)]
           for ws in wb.worksheets if ws.title != "validaciones"}
    wb.close()
    return out


def f2(x):
    if x is None:
        return "n. d."
    return f"{x * 100:.2f}".replace(".", ",").replace("-", "−")


def f1p(x):
    if x is None:
        return "n. d."
    return f"{x * 100:.1f}".replace(".", ",").replace("-", "−")


def md_bytes(filas):
    sel = {(f["version"], f["unidad"], f["tipo"], f["subperiodo"], f["extremos"]): f
           for f in filas}
    titulos = {"P": "1961–2023 (ventana principal)", "P1": "1961–1990",
               "P2": "1990–2023 (S-V1)", "SV2": "1991–2023 (S-V2)"}
    lin = [
        "# Tabla T1. Descomposición de escala del LCF (resumen)",
        "",
        "Generada por `code/s06a_decomposition.py` a partir de `data/lcf_lac_panel.csv` "
        f"(SHA-256 `{SHA_MASTER[:8]}…{SHA_MASTER[-4:]}`). La tabla completa, con precisión "
        "completa, el apéndice T1-A y las validaciones está en `decomposition.csv` y `.xlsx`.",
        "",
        "**Identidad.** Δln LCF = c_BC + c_Pob + c_EF, con c_BC = Δln BC^tot, "
        "c_Pob = −Δln Pob y c_EF = −Δln EF^pc, donde EF^pc = EF^tot / Pob se calcula con los "
        "totales en gha y la población de la fuente de la huella. "
        "Δln BC^pc = c_BC + c_Pob. Variaciones entre los años extremos, en 100·Δln. "
        f"Cuotas en % de Δln LCF; «n. d.» si |Δln LCF| < {str(UMBRAL_CUOTA).replace('.', ',')}. "
        "Bloques: media simple de las economías (w = 1/N). Marca «+»: bandera de publicación "
        "+ de la huella. Son contribuciones contables, no efectos.",
        "",
    ]
    cab = ("| Unidad | Δln LCF | c_BC | c_Pob | c_EF | Δln BC^pc | s_BC | s_Pob | s_EF |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    def fila_md(f, etiqueta):
        return (f"| {etiqueta} | {f2(f['d_lnlcf'])} | {f2(f['c_bc'])} | {f2(f['c_pob'])} | "
                f"{f2(f['c_ef'])} | {f2(f['d_lnbcpc'])} | {f1p(f['s_bc'])} | "
                f"{f1p(f['s_pob'])} | {f1p(f['s_ef'])} |")

    for v, titulo_v in (("p", "Producción (A; 21 economías)"),
                        ("c", "Consumo (A-c; 12 economías, sin ECU)")):
        lin += [f"## {titulo_v}", ""]
        for sp in ("P", "P1", "P2", "SV2"):
            lin += [f"### {titulos[sp]}", "", *cab]
            for iso in economias_version(v):
                f = sel[(v, iso, "economia", sp, "puntual")]
                et = iso + (" (+)" if "+" in f["marca"].split(";") else "")
                lin.append(fila_md(f, et))
            for b, miembros in bloques_version(v):
                f = sel[(v, b, "bloque_media", sp, "puntual")]
                lin.append(fila_md(f, f"**{b}** (media, {len(miembros)})"))
            lin.append("")
        lin += ["### Bloque agregado (apéndice T1-A), 1961–2023", "",
                "Sumas de BC, EF y población del bloque; pesan más las economías grandes.", "",
                *cab]
        for b, miembros in bloques_version(v):
            if len(miembros) > 1:
                f = sel[(v, b, "bloque_agregado", "P", "puntual")]
                lin.append(fila_md(f, f"**{b}** (agregado, {len(miembros)})"))
        lin.append("")
    f = sel[("p", "ECU", "economia", "L4", "puntual")]
    lin += ["## Ecuador, 1991-2022", "",
            "ECU, 1991–2022 (período de Toledo et al., 2026), producción:", "", *cab,
            fila_md(f, "ECU 1991–2022 (+)"), ""]
    return "\n".join(lin).encode("utf-8")


def fx(v):
    return f"{v:.2f}"


def eje_num(v, dec=2):
    return f"{v:.{dec}f}".replace(".", ",").replace("-", "−")


def paso_ticks(lo, hi, max_ticks=8):
    for p in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0):
        if (math.ceil(hi / p) - math.floor(lo / p)) <= max_ticks:
            return p
    return 5.0


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def partir(notas, ancho=112):
    out = []
    for nota in notas:
        linea = ""
        for palabra in nota.split():
            if linea and len(linea) + 1 + len(palabra) > ancho:
                out.append(linea)
                linea = palabra
            else:
                linea = f"{linea} {palabra}" if linea else palabra
        if linea:
            out.append(linea)
    return out


def leyenda(x, y, elementos):
    out = []
    for etiqueta, color, forma in elementos:
        if forma == "rect":
            out.append(f'<rect x="{fx(x)}" y="{fx(y - 10)}" width="12" height="12" rx="2" fill="{color}"/>')
        elif forma == "punto":
            out.append(f'<circle cx="{fx(x + 6)}" cy="{fx(y - 4)}" r="4.5" fill="{color}" '
                       f'stroke="{FONDO}" stroke-width="1.5"/>')
        else:
            out.append(f'<line x1="{fx(x)}" y1="{fx(y - 4)}" x2="{fx(x + 16)}" y2="{fx(y - 4)}" '
                       f'stroke="{color}" stroke-width="{forma}"/>')
        out.append(f'<text x="{fx(x + 20)}" y="{fx(y)}" font-size="12" fill="{SECUND}">{esc(etiqueta)}</text>')
        x += 20 + 6.6 * len(etiqueta) + 18
    return out


ELEM_BARRAS = [("Biocapacidad total (c_BC)", C_BC, "rect"),
               ("Población (c_Pob)", C_POB, "rect"),
               ("Huella per cápita (c_EF)", C_EF, "rect"),
               ("Δln LCF", TINTA, "punto")]


def svg_barras(filas, titulo, etiqueta_x, notas):
    W, izq, der, arriba, alto, sep = 760, 150, 30, 92, 22, 10
    notas = partir(notas)
    grupos = []
    for f in filas:
        if not grupos or grupos[-1] != f["grupo"]:
            grupos.append(f["grupo"])
    alto_plot = len(filas) * alto + (len(grupos) - 1) * sep
    H = arriba + alto_plot + 52 + 16 * len(notas)
    negs, poss = [], []
    for f in filas:
        negs.append(math.fsum(c for c in f["c"] if c < 0))
        poss.append(math.fsum(c for c in f["c"] if c > 0))
    lo = min([0.0] + negs + [f["d"] for f in filas])
    hi = max([0.0] + poss + [f["d"] for f in filas])
    p = paso_ticks(lo, hi)
    lo, hi = math.floor(lo / p) * p, math.ceil(hi / p) * p

    def sx(v):
        return izq + (v - lo) / (hi - lo) * (W - izq - der)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{fx(H)}" '
         f'viewBox="0 0 {W} {fx(H)}" font-family="{FUENTE_SVG}">',
         f'<rect width="{W}" height="{fx(H)}" fill="{FONDO}"/>',
         f'<text x="16" y="28" font-size="15" font-weight="600" fill="{TINTA}">{esc(titulo)}</text>']
    s += leyenda(16, 58, ELEM_BARRAS)
    y_fin = arriba + alto_plot
    nt = int(round((hi - lo) / p))
    for k in range(nt + 1):
        v = lo + k * p
        x = sx(v)
        color, ancho = (TINTA, 1) if abs(v) < 1e-12 else (REJILLA, 1)
        s.append(f'<line x1="{fx(x)}" y1="{arriba - 6}" x2="{fx(x)}" y2="{fx(y_fin)}" '
                 f'stroke="{color}" stroke-width="{ancho}"/>')
        s.append(f'<text x="{fx(x)}" y="{fx(y_fin + 16)}" font-size="11" fill="{SECUND}" '
                 f'text-anchor="middle">{eje_num(v)}</text>')
    s.append(f'<text x="{fx((izq + W - der) / 2)}" y="{fx(y_fin + 34)}" font-size="12" '
             f'fill="{SECUND}" text-anchor="middle">{esc(etiqueta_x)}</text>')
    nombres = ("c_BC", "c_Pob", "c_EF")
    colores = (C_BC, C_POB, C_EF)
    g_idx = -1
    previo = None
    for i, f in enumerate(filas):
        if f["grupo"] != previo:
            g_idx += 1
            previo = f["grupo"]
            y_g = arriba + i * alto + g_idx * sep
            s.append(f'<text x="16" y="{fx(y_g + 15)}" font-size="12" font-weight="600" '
                     f'fill="{SECUND}">{esc(f["grupo"])}</text>')
            if g_idx > 0:
                s.append(f'<line x1="16" y1="{fx(y_g - sep / 2)}" x2="{W - der}" '
                         f'y2="{fx(y_g - sep / 2)}" stroke="{REJILLA}" stroke-width="1"/>')
        y = arriba + i * alto + g_idx * sep
        s.append(f'<text x="{izq - 8}" y="{fx(y + 15)}" font-size="12" fill="{TINTA}" '
                 f'text-anchor="end">{esc(f["etiqueta"])}</text>')
        pos = neg = 0.0
        for c, nom, col in zip(f["c"], nombres, colores):
            if c >= 0:
                a, b = pos, pos + c
                pos = b
            else:
                a, b = neg + c, neg
                neg = a
            x0, x1 = sx(a), sx(b)
            s.append(f'<rect x="{fx(min(x0, x1))}" y="{fx(y + 4)}" width="{fx(abs(x1 - x0))}" '
                     f'height="14" rx="1.5" fill="{col}" stroke="{FONDO}" stroke-width="1">'
                     f'<title>{esc(f["etiqueta"])}: {nom} = {eje_num(c, 4)}</title></rect>')
        s.append(f'<circle cx="{fx(sx(f["d"]))}" cy="{fx(y + 11)}" r="4.5" fill="{TINTA}" '
                 f'stroke="{FONDO}" stroke-width="1.5"><title>{esc(f["etiqueta"])}: '
                 f'Δln LCF = {eje_num(f["d"], 4)}</title></circle>')
    for k, nota in enumerate(notas):
        s.append(f'<text x="16" y="{fx(y_fin + 56 + 16 * k)}" font-size="11" '
                 f'fill="{SECUND}">{esc(nota)}</text>')
    s.append("</svg>")
    return ("\n".join(s) + "\n").encode("utf-8")


def svg_trayectorias(comp, notas):
    paises = ["BOL", "COL", "ECU", "PER", "CHL", "MEX"]
    anios = list(range(1961, 2024))
    series = {}
    lo = hi = 0.0
    for iso in paises:
        c = comp["p"][iso]
        b = c[1961]
        sr = {
            "bc": [c[t][0] - b[0] for t in anios],
            "pob": [-(c[t][1] - b[1]) for t in anios],
            "ef": [-(c[t][2] - b[2]) for t in anios],
            "lcf": [c[t][3] - b[3] for t in anios],
        }
        series[iso] = sr
        for xs in sr.values():
            lo, hi = min(lo, min(xs)), max(hi, max(xs))
    p = paso_ticks(lo, hi, 6)
    lo, hi = math.floor(lo / p) * p, math.ceil(hi / p) * p
    W, mx, arriba, pw, ph, gx, gy = 760, 52, 84, 206, 170, 34, 46
    notas = partir(notas)
    y_n = arriba + 2 * ph + gy + 42
    H = y_n + 16 * (len(notas) - 1) + 14
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{fx(H)}" '
         f'viewBox="0 0 {W} {fx(H)}" font-family="{FUENTE_SVG}">',
         f'<rect width="{W}" height="{fx(H)}" fill="{FONDO}"/>',
         f'<text x="16" y="28" font-size="15" font-weight="600" fill="{TINTA}">'
         'Trayectorias acumuladas de la identidad, 1961–2023 (producción; 0 en 1961)</text>']
    s += leyenda(16, 58, [("ln BC^tot", C_BC, "2"), ("−ln Pob", C_POB, "2"),
                          ("−ln EF^pc", C_EF, "2"), ("ln LCF (= suma)", TINTA, "2.5")])
    nt = int(round((hi - lo) / p))
    for k, iso in enumerate(paises):
        col, fil = k % 3, k // 3
        x0 = mx + col * (pw + gx)
        y0 = arriba + fil * (ph + gy)

        def sx(t, x0=x0):
            return x0 + (t - 1961) / (2023 - 1961) * pw

        def sy(v, y0=y0):
            return y0 + ph - (v - lo) / (hi - lo) * ph
        s.append(f'<text x="{fx(x0)}" y="{fx(y0 - 8)}" font-size="12" font-weight="600" '
                 f'fill="{TINTA}">{iso} · {esc(NOMBRES[iso])}</text>')
        for j in range(nt + 1):
            v = lo + j * p
            colr = TINTA if abs(v) < 1e-12 else REJILLA
            s.append(f'<line x1="{fx(x0)}" y1="{fx(sy(v))}" x2="{fx(x0 + pw)}" y2="{fx(sy(v))}" '
                     f'stroke="{colr}" stroke-width="1"/>')
            if col == 0:
                s.append(f'<text x="{fx(x0 - 6)}" y="{fx(sy(v) + 4)}" font-size="10" '
                         f'fill="{SECUND}" text-anchor="end">{eje_num(v, 1)}</text>')
        for t, ancla in ((1961, "start"), (1990, "middle"), (2023, "end")):
            s.append(f'<text x="{fx(sx(t))}" y="{fx(y0 + ph + 14)}" font-size="10" '
                     f'fill="{SECUND}" text-anchor="{ancla}">{t}</text>')
        for clave, color, ancho, nom in (("bc", C_BC, 2, "ln BC^tot"), ("pob", C_POB, 2, "−ln Pob"),
                                         ("ef", C_EF, 2, "−ln EF^pc"),
                                         ("lcf", TINTA, 2.5, "ln LCF")):
            pts = " ".join(f"{fx(sx(t))},{fx(sy(v))}" for t, v in zip(anios, series[iso][clave]))
            fin = series[iso][clave][-1]
            s.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{ancho}" '
                     f'stroke-linejoin="round"><title>{iso}: {nom}, 2023 = {eje_num(fin, 4)}</title>'
                     '</polyline>')
    for k, nota in enumerate(notas):
        s.append(f'<text x="16" y="{fx(y_n + 16 * k)}" font-size="11" fill="{SECUND}">{esc(nota)}</text>')
    s.append("</svg>")
    return ("\n".join(s) + "\n").encode("utf-8")


def figuras(filas, comp):
    sel = {(f["version"], f["unidad"], f["tipo"], f["subperiodo"], f["extremos"]): f
           for f in filas}
    etiq_grupo = {"CAN": "CAN", "CHL": "Contraste", "MEX": "Comparador", "resto": "Resto"}
    nota_fuente = ("Fuente: cuentas de huella ed. 2026 v1.0 (York/FoDaFo) y población de WPP 2024. "
                   "Cálculo propio; identidad exacta.")
    nota_lectura = ("Contribuciones contables a la variación de ln LCF entre los años extremos; "
                    "no son efectos causales.")
    out = {}

    def filas_econ(v, sp):
        res = []
        for b in ORDEN_BLOQUE:
            for iso in BLOQUES[b]:
                if v == "c" and iso not in AC12:
                    continue
                f = sel[(v, iso, "economia", sp, "puntual")]
                res.append({"grupo": etiq_grupo[b], "etiqueta": iso,
                            "c": (f["c_bc"], f["c_pob"], f["c_ef"]), "d": f["d_lnlcf"]})
        return res
    out["decomposition_economies.svg"] = svg_barras(
        filas_econ("p", "P"),
        "Descomposición de la variación de ln LCF de producción, 1961–2023",
        "Contribución a Δln LCF (variación logarítmica)", [nota_lectura, nota_fuente])
    out["decomposition_economies_consumption.svg"] = svg_barras(
        filas_econ("c", "P"),
        "Descomposición de la variación de ln LCF de consumo (A-c), 1961–2023",
        "Contribución a Δln LCF (variación logarítmica)",
        [nota_lectura + " ECU no tiene huella de consumo en la edición 2026.", nota_fuente])
    res = []
    for b, _ in bloques_version("p"):
        for sp, et in (("P1", "1961–1990"), ("P2", "1990–2023")):
            f = sel[("p", b, "bloque_media", sp, "puntual")]
            res.append({"grupo": b, "etiqueta": et,
                        "c": (f["c_bc"], f["c_pob"], f["c_ef"]), "d": f["d_lnlcf"]})
    out["decomposition_blocks_subperiods.svg"] = svg_barras(
        res, "Descomposición por bloque (media simple de las economías), producción",
        "Contribución media a Δln LCF (variación logarítmica)",
        ["Media simple de las contribuciones de cada economía del bloque (w = 1/N). " + nota_lectura,
         nota_fuente])
    out["decomposition_paths_core.svg"] = svg_trayectorias(
        comp, ["Cada curva es la variación acumulada desde 1961; en cada año, "
               "ln LCF = ln BC^tot − ln Pob − ln EF^pc (identidad exacta). Escala común.",
               nota_fuente])
    return out


def escribir(salidas_texto, libro, informe_base):
    DIR_TAB.mkdir(parents=True, exist_ok=True)
    DIR_FIG.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    libro.save(buf)
    xlsx_nuevo = buf.getvalue()
    ruta_xlsx = DIR_TAB / "decomposition.xlsx"

    previas = [r for r in salidas_texto if r.exists()]
    if previas or ruta_xlsx.exists():
        difieren = [str(r.relative_to(RAIZ)) for r, b in salidas_texto.items()
                    if not r.exists() or sha256_archivo(r) != sha256_bytes(b)]
        if not ruta_xlsx.exists() or xlsx_valores(ruta_xlsx) != xlsx_valores(io.BytesIO(xlsx_nuevo)):
            difieren.append(str(ruta_xlsx.relative_to(RAIZ)))
        if difieren:
            falla("V11: la nueva ejecucion difiere de la anterior en: " + ", ".join(difieren)
                  + ". No se sobrescribe nada.")
        v11 = ("V11 superada: segunda ejecucion identica a la anterior (SHA-256 de "
               f"{len(salidas_texto)} archivos csv, md, svg y sha256; xlsx celda a celda)")
    else:
        v11 = ("V11 pendiente: primera ejecucion; volver a ejecutar el script para "
               "comprobar la reproducibilidad")
        for r, b in salidas_texto.items():
            r.write_bytes(b)
        ruta_xlsx.write_bytes(xlsx_nuevo)
    informe = informe_base + [v11]
    (DIR_TAB / "decomposition_checks.txt").write_text("\n".join(informe) + "\n", encoding="utf-8")
    return v11


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    informe = ["Validaciones de la descomposicion (V0-V11; V12 en "
               "s06b_verify_decomposition.py)", ""]
    datos, panel = leer_base(informe)
    comp = componentes(datos, panel, informe)
    filas = ordenar(calcular(datos, comp))
    validar(filas, datos, panel, informe)

    salidas = {DIR_TAB / "decomposition.csv": csv_bytes(filas),
}
    for nombre, b in figuras(filas, comp).items():
        salidas[DIR_FIG / nombre] = b
    entorno = (f"Python {platform.python_version()} ({platform.system()} {platform.release()})\n"
               f"NumPy {numpy.__version__}\nopenpyxl {openpyxl.__version__}\n")
    (DIR_TAB).mkdir(parents=True, exist_ok=True)
    (DIR_TAB / "decomposition_environment.txt").write_text(entorno, encoding="utf-8")
    sha_txt = "".join(f"{sha256_bytes(b)}  {r.relative_to(RAIZ).as_posix()}\n"
                      for r, b in sorted(salidas.items()))
    salidas[DIR_TAB / "decomposition_sha256.txt"] = sha_txt.encode("utf-8")
    libro = xlsx_libro(filas, informe)
    v11 = escribir(salidas, libro, informe)
    print("\n".join(informe))
    print(v11)
    print(f"Filas de T1 y T1-A: {len(filas)}")


if __name__ == "__main__":
    try:
        main()
    except FalloValidacion as e:
        print(f"DETENIDO: {e}", file=sys.stderr)
        sys.exit(1)
