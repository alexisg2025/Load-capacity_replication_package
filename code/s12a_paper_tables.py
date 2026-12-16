"""Tables 1-4 and A1-A11 of the paper, and the figures quoted in the text, from the result tables.

Each table is written as a CSV file with the rows and the formatting of the paper (minus signs as
U+2212, one or two decimals, Fieller sets in constant 2021 PPP dollars).  The figures quoted in the
text are written to paper_numbers.csv.  Table 5 (reporting standard) and Table A8 (register of
analyses) contain no computed values and are not reproduced here.

Usage:  python s12a_paper_tables.py <package_root>
Output: results/paper/
"""
import csv
import math
import numbers
import os
import sys

import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
R = os.path.join(ROOT, "results")
OUT = os.path.join(R, "paper")
os.makedirs(OUT, exist_ok=True)


def rd(*p):
    return pd.read_csv(os.path.join(R, *p))


comp = rd("decomposition", "landtype_decomposition.csv")
tm = rd("audit", "country_summary.csv")
apais = rd("estimation", "A_pais.csv")
apais = apais[apais.espec == "A"].reset_index(drop=True)
fic = rd("audit", "fieller_coverage.csv")
sur = rd("audit", "curvature_contribution_se.csv")
dirr = rd("audit", "direct_regression.csv")
coldg = rd("audit", "drift_diagnostics.csv")
mul = rd("audit", "multiplicity.csv")
ct = rd("audit", "ct_size_power.csv")
dele = rd("audit", "min_detectable_depth.csv")
pot = rd("audit", "power_by_T_summary.csv")
t1645 = rd("audit", "nominal_size.csv")
extra = {u: rd("audit", f"unit_{u}.csv").iloc[0] for u in ("JAM", "SLV", "VEN", "VEN_MPD")}
blk = rd("estimation", "A_bloques.csv")
ta0 = rd("sensitivity", "TA0_conservacion.csv")
ta1 = rd("sensitivity", "TA1_pais.csv")
ta2 = rd("sensitivity", "TA2_bloques.csv")
cd = rd("robustness", "cd_test.csv")
m2 = rd("robustness", "fourier_unit_root.csv")
m4 = rd("robustness", "size_robustness.csv")
imols = rd("robustness", "im_aplicacion.csv")
bonf = rd("robustness", "two_step_application.csv")
t2c = rd("robustness", "t2_aplicacion.csv")
t4 = rd("components", "T4.csv")
t5 = rd("components", "T5.csv")
curv = rd("curvature", "curvature.csv")
curvb = rd("curvature", "curvature_blocks.csv")
curvc = rd("curvature", "curvature_consumption.csv")
t1 = rd("decomposition", "decomposition.csv")

f2 = lambda v: f"{v:.2f}".replace("-", "−")
f1 = lambda v: f"{v:.1f}".replace("-", "−")
yn = lambda b: "yes" if b in (True, "True") else ("no" if b in (False, "False") else "–")
FK = {"real_line": "whole line", "two_rays": "two rays", "bounded": "bounded"}
CAN4 = ["BOL", "COL", "ECU", "PER"]


def g(u, s, k):
    return float(comp[(comp.unidad == u) & (comp.subperiodo == s)][k].iloc[0])


def usd(v):
    if v == float("inf"):
        return "∞"
    if v > 1e7:
        mant, ex = f"{v:.1e}".split("e+")
        return f"{mant}×10" + str(int(ex)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{v:,.0f}"


def fieller(kind, lo, hi):
    if kind == "bounded":
        return f"{usd(lo)}–{usd(hi)}"
    if kind == "two_rays":
        return f"≤ {usd(lo)} or ≥ {usd(hi)}"
    return "whole line"


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# Table 1
rows = []
for u, lab in (("BOL", "Bolivia"), ("COL", "Colombia"), ("ECU", "Ecuador"), ("PER", "Peru"), ("CAN", "Andean mean"),
               ("CHL", "Chile"), ("MEX", "Mexico"), ("ALC-21", "LAC-21 mean")):
    rows.append([lab] + [f1(g(u, "P", k)) for k in ("d_lnlcf", "c_bc", "c_pob", "c_ef", "c_bc_crop", "c_bc_forest",
                                                    "c_ef_crop", "c_ef_grazing", "c_ef_carbon")])
write("table1.csv", ["Unit", "Δln LCF", "BC", "Population", "Per capita footprint", "BC cropland", "BC forest",
                     "f cropland", "f grazing", "f carbon"], rows)

# Table 2
rows = []
for _, r in tm.iterrows():
    rows.append([r.iso3.replace("VEN_MPD", "VEN-M"), int(r["T"]), f2(r.b2), yn(r.inside), f2(r.t_lo), f2(r.t_hi),
                 f"Z{int(r.zone)}", f2(r.c), yn(r.rej_c), yn(r.rej_1645), FK[r.fieller_c],
                 ("–" if pd.isna(r.b2_T2) else f2(r.b2_T2)), yn(r.CT_rej_corr), f1(r.delta50), f2(r.d_hat)])
write("table2.csv", ["Code", "T", "β₂", "Vertex in range", "t(xmin)", "t(xmax)", "Zone", "ciZ", "Reject ciZ",
                     "Reject 1.645", "Fieller at ciZ", "β₂ with t²", "CT rejects", "δ⁵⁰", "d̂"], rows)

# Table 3
order = CAN4 + ["CHL", "MEX"] + sorted(u for u in apais.iso3 if u not in CAN4 + ["CHL", "MEX"])
A, F, M = apais.set_index("iso3"), fic.set_index("iso3"), mul.set_index("iso3")
rows = []
for u in order:
    a, fc = A.loc[u], F.loc[u]
    above = f"{a.pct_anios_sobre_giro:.0f}" if (a.giro_dentro and a.b2 > 0) else "–"
    rows.append([u, usd(a.y_giro_usd), "min" if a.b2 > 0 else "max", f"{usd(a.y_min_usd)}–{usd(a.y_max_usd)}", above,
                 fieller(a.fieller_tipo, a.fieller_lo_usd, a.fieller_hi_usd),
                 fieller(fc.fieller_ciZ_tipo, fc.fciZ_lo_usd, fc.fciZ_hi_usd),
                 f"{f2(a.s_xmin)} ({f2(a.t_s_xmin)})", f"{f2(a.s_xmax)} ({f2(a.t_s_xmax)})", f2(a.c_iZ),
                 f"{M.loc[u].p_corregido:.3f}", yn(a.lm_rechaza_ciZ)])
for u, e in extra.items():
    rows.append([u.replace("VEN_MPD", "VEN-M"), usd(e.giro_usd), "min" if e.b2 > 0 else "max",
                 f"{usd(e.y_min)}–{usd(e.y_max)}", "–", fieller(e.fieller_1645, e.f1645_lo, e.f1645_hi),
                 fieller(e.fieller_ciZ, e.fciZ_lo, e.fciZ_hi), f"– ({f2(e.t_xmin)})", f"– ({f2(e.t_xmax)})",
                 f2(e.c_iZ), "–", yn(e.rechaza_ciZ)])
write("table3.csv", ["Code", "τ (USD)", "Vertex", "Income range (USD)", "Years above τ (%)", "Fieller set, 1.645",
                     "Fieller set, ciZ", "s(xmin) (t)", "s(xmax) (t)", "ciZ", "p corrected",
                     "Lind–Mehlum rejects at ciZ"], rows)

# Table 4
B = blk.set_index("bloque")
sv = ta2[(ta2.bloque == "CAN") & ta2.especificacion.isin(["S-V1", "S-V2"])].set_index("especificacion")
rows = []
for code, lab in (("CAN", "Andean Community"), ("CAN6", "CAN + Chile + Mexico"), ("resto", "Rest of the region"),
                  ("ALL21", "LAC-21")):
    r = B.loc[code]
    rows.append([lab, "1961–2023", int(r.N), f"{r.b2:.4f}".replace("-", "−"), usd(r.y_giro_usd), yn(bool(r.giro_dentro)),
                 f2(r.t_s_xmin), f2(r.t_s_xmax), FK[r.fieller_1645_tipo], f2(r.c_F), FK[r.fieller_corr_tipo]])
for spec, win in (("S-V1", "1990–2023"), ("S-V2", "1991–2023")):
    r = sv.loc[spec]
    rows.append(["Andean Community", win, 4, f"{r.b2:.4f}".replace("-", "−"), usd(math.exp(r.ln_y_giro)), "yes",
                 f2(r.t_s_xmin), f2(r.t_s_xmax), FK[r.fieller], f2(float(r.c_F_A_ref)), FK[r.fieller_cF_A_ref]])
write("table4.csv", ["Block", "Window", "N", "β̄₂", "τ (USD)", "Vertex in range", "t(xmin)", "t(xmax)",
                     "Fieller, nominal", "cF", "Fieller, cF"], rows)

# Tables A1-A5
write("tableA1.csv", ["Code", "Zone", "ciZ", "Type (1.645)", "Set (1.645)", "Min. coverage (1.645)", "Type (ciZ)",
                      "Set (ciZ)", "Min. coverage (ciZ)", "Income range"],
      [[r.iso3, f"Z{int(r.zona)}", f2(r.c_iZ), FK[r.fieller_1645_tipo],
        (f"{usd(r.f1645_lo_usd)}–{usd(r.f1645_hi_usd)}" if r.fieller_1645_tipo == "bounded" else "–"),
        f2(r.cobertura_min_1645), FK[r.fieller_ciZ_tipo],
        (f"{usd(r.fciZ_lo_usd)}–{usd(r.fciZ_hi_usd)}" if r.fieller_ciZ_tipo == "bounded" else "–"),
        f2(r.cobertura_min_ciZ), f"{usd(r.y_min_usd)}–{usd(r.y_max_usd)}"] for r in fic.itertuples()])
write("tableA2.csv", ["Code", "Zone", "Statistic", "ciZ", "p nominal", "p corrected", "p Holm", "p BH", "Reject Holm",
                      "Reject BH"],
      [[r.iso3, f"Z{int(r.zona)}", f2(r.estadistico), f2(r.c_iZ), f"{r.p_nominal:.3f}", f"{r.p_corregido:.3f}",
        f"{r.p_holm:.3f}", f"{r.p_bh:.3f}", yn(r.rechaza_holm), yn(r.rechaza_bh)] for r in mul.itertuples()])
write("tableA3.csv", ["Code", "Zone", "CT", "cv table", "cv corrected", "Max. size (table)", "Max. size (corrected)",
                      "Power ρ = 1 (corrected)", "Reject (table)", "Reject (corrected)"],
      [[r.iso3, f"Z{int(r.zona)}", f"{r.C_T:.3f}", f"{r.cv_tabla:.3f}", f"{r.cv_corregido:.3f}", f2(r.tamano_max_tabla),
        f2(r.tamano_max_corregido), f2(r.potencia_rho1_corregido), yn(r.rechaza_tabla), yn(r.rechaza_corregido)]
       for r in ct.itertuples()])
write("tableA4.csv", ["Code", "Zone", "ρ̄", "ρ̃", "δ⁵⁰(ρ̄)", "δ⁸⁰(ρ̄)", "δ⁵⁰(ρ̃)", "δ⁸⁰(ρ̃)", "d̂", "Depth⁵⁰ (log)",
                      "Estimated depth (log)"],
      [[r.iso3, f"Z{int(r.zona)}", f2(r.rho_bar), f2(r.rho_tilde), f1(r.delta50_rho_bar), f1(r.delta80_rho_bar),
        f1(r.delta50_rho_tilde), f1(r.delta80_rho_tilde), f2(r.d_hat_C9), f2(r.profundidad50_log_rho_tilde),
        f2(r.profundidad_estimada_log)] for r in dele.itertuples()])
write("tableA5.csv", ["T", "ρ", "c (oracle)", "δ⁵⁰", "Power, δ = 2", "Power, δ = 4"],
      [[int(r.T), f2(r.rho), f2(r.c_mediana), f1(r.delta50_mediana), f2(r.potencia_delta2_mediana),
        f2(r.potencia_delta4_mediana)] for r in pot.itertuples()])

# Tables A6-A7
A6 = comp[(comp.unidad.isin(["BOL", "COL", "ECU", "PER", "CHL", "MEX", "ALC-21"]) & (comp.subperiodo == "P"))
          | (comp.unidad.isin(CAN4 + ["CAN"]))]
order6 = {u: k for k, u in enumerate(["BOL", "COL", "ECU", "PER", "CAN", "CHL", "MEX", "ALC-21"])}
A6 = A6.assign(o=A6.unidad.map(order6), s=A6.subperiodo.map({"P1": 0, "P2": 1, "P": 2})).sort_values(["o", "s"])
write("tableA6.csv", ["Unit", "Period", "Δln LCF", "BC", "P", "f", "BC crop", "BC grazing", "BC forest", "BC fishing",
                      "BC built"],
      [[r.unidad, f"{int(r.t0)}–{int(r.t1)}", f1(r.d_lnlcf), f1(r.c_bc), f1(r.c_pob), f1(r.c_ef), f1(r.c_bc_crop),
        f1(r.c_bc_grazing), f1(r.c_bc_forest), f1(r.c_bc_fishing), f1(r.c_bc_built)] for r in A6.itertuples()])
write("tableA7.csv", ["Unit", "Period", "f", "f crop", "f grazing", "f forest", "f fishing", "f built", "f carbon"],
      [[r.unidad, f"{int(r.t0)}–{int(r.t1)}", f1(r.c_ef), f1(r.c_ef_crop), f1(r.c_ef_grazing), f1(r.c_ef_forest),
        f1(r.c_ef_fishing), f1(r.c_ef_built), f1(r.c_ef_carbon)] for r in A6.itertuples()])

# Table A9
m4 = m4.assign(size=m4.apply(lambda r: r.tamano_cond if r.criterio == "cond" else r.tamano_conj, axis=1))
m4c = m4[m4.criterio == "cond"]
lab = {"R-AR2a": "AR(2), first design", "R-AR2b": "AR(2), second design", "R-ARMAa": "ARMA(1,1), first design",
       "R-ARMAb": "ARMA(1,1), second design", "R-B1": "Level break", "R-B2": "Slope break",
       "R-boot": "Bootstrap draws of ρ", "R-r95": "ρ = 0.95", "R-r975": "ρ = 0.975"}
rows = []
for c in lab:
    s_ = m4c[m4c.celda == c]
    rows.append([lab[c], f"{s_.tamano_cond.max():.3f}", f"{s_.tamano_cond.median():.3f}",
                 int((s_.tamano_cond > 0.06).sum()), len(s_)])
write("tableA9.csv", ["Design", "Maximum size", "Median size", "Cells above 0.06", "Cells"], rows)

# Table A10
I, Bf, T2 = imols.set_index("iso3"), bonf.set_index("iso3"), t2c.set_index("iso3")
write("tableA10.csv", ["Code", "c, IM-OLS", "Rejects", "c, two-step", "Rejects", "c, quadratic trend", "Rejects"],
      [[u, f2(I.loc[u].c), yn(I.loc[u].rechaza_c), f2(Bf.loc[u].c_B), yn(Bf.loc[u].rechaza_c_B), f2(T2.loc[u].c),
        yn(T2.loc[u].rechaza_c)] for u in apais.iso3])

# Table A11
y_ur = m2[m2.variable == "ln_y"]
write("tableA11.csv", ["Code", "ADF p", "ADF rejects", "KPSS p", "KPSS rejects", "Fourier ADF rejects",
                       "Fourier KPSS rejects", "Signal of trend stationarity"],
      [[r.iso3, f"{r.adf_p:.3f}", yn(r.adf_rechaza), f"{r.kpss_p:.3f}", yn(r.kpss_rechaza), yn(r.fadf_rechaza),
        yn(r.fkpss_rechaza), yn(r.senal_estacionariedad_tendencia)] for r in y_ur.itertuples()])

# figures quoted in the text
DB, DC = curvb.set_index("bloque"), curv.set_index("iso3")
cd_ = cd.set_index(["espec", "conjunto"])
m4_nonrho = m4c[~m4c.celda.isin(["R-r95", "R-r975"])]
ecu91 = t1[(t1.unidad == "ECU") & (t1.version == "p") & (t1.subperiodo == "L4") & (t1.extremos == "puntual")].iloc[0]
g5 = t5[t5.espec.str.startswith("A")]
gam = lambda c, d: float(g5[(g5.pais == c) & (g5.dependiente == d)].iloc[0].gamma)
cri, cri_mul = tm[tm.iso3 == "CRI"].iloc[0], mul[mul.iso3 == "CRI"].iloc[0]
bal = tm[tm.iso3.isin(apais.iso3)]
srow = lambda u: sur[sur.iso3 == u].iloc[0]
depth = dele.set_index("iso3")
NUM = [
    ("Andean mean: Δln LCF, BC, population, per capita footprint (1961-2023)", [g("CAN", "P", k) for k in ("d_lnlcf", "c_bc", "c_pob", "c_ef")]),
    ("LAC-21 mean: BC (1961-2023)", [g("ALC-21", "P", "c_bc")]),
    ("Ecuador 1991-2022: fall of the LCF (points) and population share (%)", [-100 * ecu91.d_lnlcf, 100 * ecu91.s_pob]),
    ("Andean mean, population: 1961-1990 and 1990-2023", [g("CAN", "P1", "c_pob"), g("CAN", "P2", "c_pob")]),
    ("Andean mean, per capita footprint: 1961-1990 and 1990-2023", [g("CAN", "P1", "c_ef"), g("CAN", "P2", "c_ef")]),
    ("Andean mean, BC: 1961-1990 and 1990-2023", [g("CAN", "P1", "c_bc"), g("CAN", "P2", "c_bc")]),
    ("Economies where population adds convexity; regional median contribution",
     [int((curv.b2_c_Pob > 0).sum()), float(curv.b2_c_Pob.median())]),
    ("Andean mean curvature: beta2, BC, population, per capita footprint",
     [DB.loc["CAN"].b2_LCF, DB.loc["CAN"].b2_c_BC, DB.loc["CAN"].b2_c_Pob, DB.loc["CAN"].b2_c_EF]),
    ("Consumption: economies with positive population contribution; economies",
     [int((curvc.b2_c_Pob > 0).sum()), len(curvc)]),
    ("Chile curvature: beta2, per capita footprint, population", [DC.loc["CHL"].b2_LCF, DC.loc["CHL"].b2_c_EF, DC.loc["CHL"].b2_c_Pob]),
    ("Component equations rejecting at ciZ; component equations; footprint concave (no minimum)",
     [int(t4[t4.dependiente.isin(["ln BC^tot", "ln EF^p,tot"])].LM_rechaza_c_iZ.sum()),
      int(t4.dependiente.isin(["ln BC^tot", "ln EF^p,tot"]).sum()),
      int((t4[t4.dependiente == "ln EF^p,tot"].forma.str.startswith("sin minimo")).sum())]),
    ("Population term t > 1.645; after Holm; more than half of the curvature",
     [int((sur.t_H1 > 1.645).sum()), int((sur.p_H1_holm < 0.05).sum()), int((sur.t_H2 > 1.645).sum())]),
    ("Colombia and Ecuador: population contribution and beta2",
     [srow("COL").c_Pob, srow("ECU").c_Pob, srow("COL").b2_LCF, srow("ECU").b2_LCF]),
    ("Direct regression: rejections of -1 on ln P; of 1 on ln BC",
     [int((dirr.t_dPob_igual_m1.abs() > 1.96).sum()), int((dirr.t_dBC_igual_1.abs() > 1.96).sum())]),
    ("Corrected critical values: minimum and maximum (21 economies)", [bal.c.min(), bal.c.max()]),
    ("Economies with a convex curve and vertex inside the range", [int(((apais.b2 > 0) & apais.giro_dentro).sum())]),
    ("Costa Rica: t(xmin), t(xmax), ciZ", [cri.t_lo, cri.t_hi, cri.c]),
    ("Andean block: beta2, turning point (USD), t(xmax)", [B.loc["CAN", "b2"], B.loc["CAN", "y_giro_usd"], B.loc["CAN", "t_s_xmax"]]),
    ("CD statistic: LAC-21 and its bootstrap p; Andean Community and its bootstrap p",
     [cd_.loc[("A", "ALC-21"), "CD"], cd_.loc[("A", "ALC-21"), "p_boot_L5"], cd_.loc[("A", "CAN"), "CD"], cd_.loc[("A", "CAN"), "p_boot_L5"]]),
    ("Andean block, 1990 and 1991 windows: t(xmax)", [sv.loc["S-V1"].t_s_xmax, sv.loc["S-V2"].t_s_xmax]),
    ("Economies keeping the full-window reading: 1990 and 1991 windows",
     [int(ta0.set_index("especificacion").loc["S-V1", "conservan_lectura_A"]), int(ta0.set_index("especificacion").loc["S-V2", "conservan_lectura_A"])]),
    ("Costa Rica with a quadratic trend: beta2", [cri.b2_T2]),
    ("Sign changes of beta2 with a quadratic trend; R2 of x^2 on {1, t, t^2}: min and max",
     [int(coldg.cambio_signo.sum()), coldg.R2_x2_dado_1tt2.min(), coldg.R2_x2_dado_1tt2.max()]),
    ("Critical values, quadratic trend: min and max", [t2c.c.min(), t2c.c.max()]),
    ("Costa Rica: corrected p, Holm p", [cri_mul.p_corregido, cri_mul.p_holm]),
    ("Critical values IM-OLS: min, max; two-step: min, max", [imols.c.min(), imols.c.max(), bonf.c_B.min(), bonf.c_B.max()]),
    ("Size of ciZ: max without extreme rho; rho = 0.95; rho = 0.975; cells above 0.06; cells; max in CAN, CHL, MEX",
     [m4_nonrho.tamano_cond.max(), m4c[m4c.celda == "R-r95"].tamano_cond.max(), m4c[m4c.celda == "R-r975"].tamano_cond.max(),
      int((m4c.tamano_cond > 0.06).sum()), len(m4c), m4c[m4c.iso3.isin(CAN4 + ["CHL", "MEX"])].tamano_cond.max()]),
    ("Joint size in cells with fewer than 200 replications: max", [m4[m4.criterio == "conj"].tamano_conj.max()]),
    ("ADF rejections of a unit root; smallest ADF p; signal of trend stationarity",
     [int(y_ur.adf_rechaza.sum()), y_ur.adf_p.min(), int(y_ur.senal_estacionariedad_tendencia.sum())]),
    ("Nominal Lind-Mehlum size at 1.645 (%): min and max", [100 * t1645.tamano_1645.min(), 100 * t1645.tamano_1645.max()]),
    ("Nominal Fieller coverage: min and max", [fic.cobertura_min_1645.min(), fic.cobertura_min_1645.max()]),
    ("C_T with tabulated values: max size (%); economies above 10 %", [100 * ct.tamano_max_tabla.max(), int((ct.tamano_max_tabla > 0.10).sum())]),
    ("C_T corrected: power min and max (%)", [100 * ct.potencia_rho1_corregido.min(), 100 * ct.potencia_rho1_corregido.max()]),
    ("Minimum detectable depth delta50: min and max (21 economies)", [bal.delta50.min(), bal.delta50.max()]),
    ("Depth50 in log points: BOL, COL, ECU, PER", [depth.loc[u].profundidad50_log_rho_tilde for u in CAN4]),
    ("Corruption coefficient positive: BC equation; footprint equation",
     [int((g5[g5.dependiente == "ln BC^tot"].gamma > 0).sum()), int((g5[g5.dependiente == "ln EF^p,tot"].gamma > 0).sum())]),
    ("Ecuador corruption coefficient: BC and footprint equations", [gam("ECU", "ln BC^tot"), gam("ECU", "ln EF^p,tot")]),
    ("Minimum coverage of the Fieller set at ciZ: min and max", [fic.cobertura_min_ciZ.min(), fic.cobertura_min_ciZ.max()]),
]
with open(os.path.join(OUT, "paper_numbers.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["quantity", "values"])
    for k, v in NUM:
        w.writerow([k, "; ".join(f"{float(x):.4f}" if not isinstance(x, numbers.Integral) else str(x) for x in v)])
print("paper tables written to", OUT)
