"""Revision stage R07: Supplementary File S1 (Tables S1-S9) and Appendix A (Tables A1-A14) of the revised manuscript,
written from the validated revision tables.  No estimation: every figure is read from the CSV files listed below.

Inputs (<rev_dir>): r06_curve_details.csv, r01_slope_decomposition.csv, r02_*.csv, r03_E1_revisions.csv,
r03_E2_landtype_1961_2022.csv, r03_E3_E5_curves.csv, r03_E4_curvature.csv, r03_E6_noise_ratio.csv, r04_ing_curves.csv,
r05_controls.csv, r05b_density_diagnostic.csv, r05d_controls_wup.csv, ing_sim/ING_curvature.csv
Outputs: supplementary_S1.docx and appendix_A.docx in <out_dir>
Usage:  python r07_supplement_appendix.py <rev_dir> <out_dir>
"""
import csv, math, statistics, sys
from datetime import datetime, timezone
from pathlib import Path
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm

REV, OUTD = Path(sys.argv[1]), Path(sys.argv[2])
OUTD.mkdir(parents=True, exist_ok=True)
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
CAN, FOCUS = ["BOL", "COL", "ECU", "PER"], ["BOL", "COL", "ECU", "PER", "CHL", "MEX"]
NAME = dict(ARG="Argentina", BOL="Bolivia", BRA="Brazil", BRB="Barbados", CHL="Chile", COL="Colombia", CRI="Costa Rica",
            DOM="Dominican Rep.", ECU="Ecuador", GTM="Guatemala", GUY="Guyana", HND="Honduras", HTI="Haiti", MEX="Mexico",
            NIC="Nicaragua", PAN="Panama", PER="Peru", PRY="Paraguay", SUR="Suriname", TTO="Trinidad and Tobago",
            URY="Uruguay", JAM="Jamaica", SLV="El Salvador", VEN="Venezuela", VEN_MPD="Venezuela (Maddison)")
CODE = {"U, vertex inside": "U-in", "convex, vertex outside": "Cvx-out", "concave": "∩-in",
        "concave, vertex outside": "∩-out"}
MINUS = "−"


def read(name):
    with open(REV / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def m(s):
    """Typographic minus sign."""
    return str(s).replace("-", MINUS) if str(s).startswith("-") else str(s)


def f(x, d):
    if x in ("", None):
        return "n.a."
    return m(f"{float(x):.{d}f}")


def usd(x):
    if x in ("", None):
        return "n.a."
    if x == "inf":
        return "∞"
    v = float(x)
    if v >= 1e7:
        return "> 10⁷"
    return f"{v:,.0f}"


def fieller(r):
    k, lo, hi = r["fieller_type"], r["fieller_lo_usd"], r["fieller_hi_usd"]
    if k == "bounded":
        return f"[{usd(lo)}, {usd(hi)}]"
    if k == "two_rays":
        low = "< 1" if lo in ("0", "") or (lo != "inf" and float(lo) < 1) else usd(lo)
        return f"(0, {low}] ∪ [{usd(hi)}, ∞)"
    if k == "real_line":
        return "(0, ∞)"
    if k == "empty":
        return "∅"
    return "n.a."


def slope(r, end):
    s, t = r[f"s_{end}"], r[f"t_{end}"]
    return f"{f(s, 3)} ({f(t, 2)})"


def lm(r):
    yn = lambda v: "R" if str(v) == "True" else "NR"
    return f"{yn(r['rejects_c_ref'])} / {yn(r['rejects_1645'])}"


DET = read("r06_curve_details.csv")


def var(v):
    return {r["iso3"]: r for r in DET if r["variant"] == v}


A = var("A (reference)")


def conserves(r, b):
    return (r["shape"] == b["shape"] and (float(r["b2"]) > 0) == (float(b["b2"]) > 0)
            and r["rejects_1645"] == b["rejects_1645"])


def lst(d, key):
    x = [c for c in PANEL + ["JAM", "SLV", "VEN", "VEN_MPD"] if c in d and str(d[c][key]) == "True"]
    return ", ".join(x) if x else "none"


def reading(d):
    return "; ".join(f"{c} {CODE[d[c]['shape']]}" for c in FOCUS if c in d)


# ---------------------------------------------------------------------------------------------- docx helpers
def new_doc(title, landscape=False):
    doc = Document()
    cp = doc.core_properties
    cp.author = ""; cp.last_modified_by = ""; cp.comments = ""; cp.title = title; cp.keywords = ""; cp.subject = ""
    cp.created = cp.modified = datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None); cp.revision = 1
    st = doc.styles["Normal"]; st.font.name = "Palatino Linotype"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Palatino Linotype")
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE; sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
    sec.left_margin = sec.right_margin = Cm(1.8); sec.top_margin = sec.bottom_margin = Cm(1.8)
    return doc


def para(doc, text, bold=False, size=10, italic=False, align=None, space_after=4):
    p = doc.add_paragraph()
    r = p.add_run(text); r.bold = bold; r.italic = italic; r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    return p


def caption(doc, label, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(4); p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{label}. "); r.bold = True; r.font.size = Pt(9)
    r = p.add_run(text); r.font.size = Pt(9)


def note(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text); r.font.size = Pt(7.5)


def border(cell, top=None, bottom=None):
    tcPr = cell._tc.get_or_add_tcPr()
    b = OxmlElement("w:tcBorders")
    for side, val in (("top", top), ("bottom", bottom)):
        if val:
            e = OxmlElement(f"w:{side}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(val)); e.set(qn("w:color"), "000000")
            b.append(e)
    tcPr.append(b)


def table(doc, header, rows, widths, size=7.5, header2=None, panels=None):
    """Three-line table (MDPI style). header2: optional first header row of spans [(text, ncols)].
    panels: dict row_index -> panel title inserted before that row."""
    panels = panels or {}
    nh = 2 if header2 else 1
    nrow = nh + len(rows) + len(panels)
    t = doc.add_table(rows=nrow, cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    def setc(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
        cell.text = ""
        p = cell.paragraphs[0]; p.alignment = align
        p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold
    i = 0
    if header2:
        j = 0
        for text, span in header2:
            c = t.cell(0, j)
            if span > 1:
                c = c.merge(t.cell(0, j + span - 1))
            setc(c, text, bold=True)
            j += span
        i = 1
    for j, h in enumerate(header):
        setc(t.cell(i, j), h, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
    i += 1
    for k, row in enumerate(rows):
        if k in panels:
            c = t.cell(i, 0).merge(t.cell(i, len(header) - 1))
            setc(c, panels[k], bold=True, align=WD_ALIGN_PARAGRAPH.LEFT)
            i += 1
        for j, v in enumerate(row):
            setc(t.cell(i, j), str(v), align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
        i += 1
    tblPr = t._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) * 567))); tw.set(qn("w:type"), "dxa")
    for e in tblPr.findall(qn("w:tblW")):
        tblPr.remove(e)
    tblPr.append(tw)
    for j, col in enumerate(t.columns):
        col.width = Cm(widths[j])
    for r_i, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trPr.append(cs)
        if r_i < nh:
            th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
            for c in row.cells:
                c.paragraphs[0].paragraph_format.keep_with_next = True
    for j in range(len(header)):
        for r in range(nrow):
            t.cell(r, j).width = Cm(widths[j])
        border(t.cell(0, j), top=12)
        border(t.cell(nh - 1, j), bottom=6)
        border(t.cell(nrow - 1, j), bottom=12)
    return t


# ---------------------------------------------------------------------------------------------- S tables
SH_NOTE = ("Shapes: U-in, convex with the vertex inside the sample range; Cvx-out, convex with the vertex outside the range; "
           "∩-in and ∩-out, concave with the vertex inside or outside the range. ")
CONS_NOTE = ("An economy conserves the reading when the shape, the sign of β̂₂ and the Lind–Mehlum decision "
             "at 1.645 coincide with those of the comparison curve. ")


def family_rows(specs):
    """specs: (label, what, window, variant, base, cref_label, cons_override)."""
    out = []
    for label, what, window, v, base, cref, cons in specs:
        d = var(v)
        if cons is None:
            b = var(base) if isinstance(base, str) else base
            common = [c for c in d if c in b]
            cons = f"{sum(conserves(d[c], b[c]) for c in common)} of {len(common)}"
        out.append([label, what, window, str(len(d)), cons, f"{lst(d, 'rejects_c_ref')} ({cref})", lst(d, "rejects_1645"),
                    reading(d)])
    return out


FAM_HEAD = ["Variant", "What changes", "Window", "N", "Conserve", "LM rejections with c", "LM rejections, 1.645",
            "Reading in the CAN, Chile and Mexico"]
FAM_W = [2.3, 4.3, 1.7, 0.8, 1.6, 3.0, 2.6, 5.6]


def ctl_cons(csvrows, control):
    rs = [r for r in csvrows if r["control"] == control]
    return f"{sum(r['conserves'] == 'True' for r in rs)} of {len(rs)}"


def build_S():
    doc = new_doc("Supplementary Materials", landscape=True)
    para(doc, "Supplementary Materials", bold=True, size=14)
    para(doc, "What can the load capacity factor show? An exact decomposition and a turning-point audit for Latin America and the Caribbean", italic=True, size=10)
    para(doc, "Tables S1–S9 summarise each family of sensitivity analyses added in the revision. Results by economy, "
              "with the turning point, its Fieller interval, the Lind–Mehlum test and the slopes at the ends of the sample "
              "for every curve, are reported in Appendix A of the manuscript (Tables A1–A14). All sensitivity analyses are "
              "descriptive; the confirmatory family remains the 21 tests of specification (4) with the critical values c_iZ "
              "fixed on 15 November 2026.", size=9)

    r05, r05d = read("r05_controls.csv"), read("r05d_controls_wup.csv")
    r04 = read("r04_ing_curves.csv")
    e35 = read("r03_E3_E5_curves.csv")

    # S1 overview
    def fam_summary(variants):
        rej = set(); rej16 = set(); n = 0
        for v in variants:
            d = var(v); n += len(d)
            rej |= {f"{c}" for c in d if d[c]["rejects_c_ref"] == "True"}
            rej16 |= {c for c in d if d[c]["rejects_1645"] == "True"}
        return n, ", ".join(sorted(rej)) or "none", len(rej16)
    fams = [
        ("Deterministic terms (F1)", "Trend omitted (S-D1), 1961–2019 window (S-V4), step in 2000 for ECU (S-R1), quadratic trend (t²)",
         ["S-D1", "S-V4", "S-R1, step in 2000 (ECU)", "quadratic trend (t2), re-simulated c"], "S2"),
        ("Dependent variable (F1)", "Index without the population term (Y^R = ln BC − ln f); consumption LCF, 2026 edition",
         ["Y^R = ln BC - ln f", "A-c, consumption, 2026 edition"], "S2"),
        ("Units outside the balanced panel (F1)", "JAM, SLV, VEN and VEN-M: slopes at the ends of their samples",
         ["units outside the balanced panel"], "S3"),
        ("Weighted aggregation", "Population-weighted means and regional ratio instead of simple means (decomposition and curvature)",
         [], "S4"),
        ("Edition of the accounts", "2025 edition (production and consumption, 21 economies); 1961–2022 window with both editions",
         ["production, 2025 edition", "consumption, 2025 edition", "1961-2022 window, 2026 edition", "1961-2022 window, 2025 edition"], "S5"),
        ("Total income", "Regressor X = ln y + ln P instead of ln y; critical values re-simulated with the process of X",
         ["total income, X = ln y + ln P"], "S6"),
        ("Energy use", "Primary energy use per capita (ln) as an additional integrated control",
         ["energy use per capita (ln)"], "S7"),
        ("Urbanisation", "Seven measures: WDI share (logit, level), DEGURBA share in cities and in cities and towns (logit, level), city density (ln)",
         ["urban share, WDI (logit)", "urban share, WDI (level)", "share in cities, DEGURBA (logit)", "share in cities, DEGURBA (level)",
          "share in cities and towns, DEGURBA (logit)", "share in cities and towns, DEGURBA (level)", "city population density (ln)"], "S8"),
    ]
    rows = []
    for fam, what, vs, tab in fams:
        if vs:
            n, rej, n16 = fam_summary(vs)
            rows.append([fam, what, str(len(vs)), str(n), rej, str(n16), tab])
        else:
            rows.append([fam, what, "3", "—", "—", "—", tab])
    rows.append(["Smoothing diagnostics", "Persistence of the increments of each control, collinearity and |t| of its coefficient",
                 "8", "—", "—", "—", "S9"])
    caption(doc, "Table S1", "Overview of the families of sensitivity analyses.")
    table(doc, ["Family", "What changes", "Variants", "Curves", "Economies rejecting Lind–Mehlum with c (any variant)",
                "Curves rejecting at 1.645", "Table"], rows, [3.6, 8.8, 1.7, 1.4, 4.5, 2.2, 1.1])
    note(doc, "Curves: economy × variant estimates. Reference critical value c: c_iZ of specification (4) for the "
              "deterministic-term, window, energy and urbanisation variants; the economy's own zone c_iZ for the dependent-variable, "
              "2025-edition and total-income variants; a c_iZ re-simulated for the quadratic trend. No economy of the CAN rejects "
              "with c in any variant.")

    # S2
    caption(doc, "Table S2", "Deterministic terms and dependent variable (family F1).")
    rows = family_rows([
        ("S-D1", "Intercept only (no trend); pre-specified", "1961–2023", "S-D1", A, "c_iZ of A", None),
        ("S-V4", "Window ending before COVID-19", "1961–2019", "S-V4", A, "c_iZ of A", None),
        ("S-R1", "Level step in 2000 (dollarisation); ECU only", "1961–2023", "S-R1, step in 2000 (ECU)", A, "c_iZ of A", None),
        ("t²", "Quadratic trend; critical values re-simulated", "1961–2023", "quadratic trend (t2), re-simulated c", A, "own c", None),
        ("Y^R", "ln BC − ln f (LCF without −ln P)", "1961–2023", "Y^R = ln BC - ln f", A, "own c_iZ", None),
        ("A-c", "Consumption LCF, 2026 edition", "1961–2023", "A-c, consumption, 2026 edition", A, "own c_iZ", None),
    ])
    table(doc, FAM_HEAD, rows, FAM_W)
    note(doc, SH_NOTE + CONS_NOTE + "Comparison curve: specification (4) (A), 1961–2023. A-c covers the 12 economies with "
              "consumption accounts in all years of the 2026 edition. LM: Lind–Mehlum test of a U shape at the ends of the sample.")

    # S3
    caption(doc, "Table S3", "Slopes at the ends of the sample for the economies outside the balanced panel (R1.12).")
    d = var("units outside the balanced panel")
    rows = [[NAME[c], d[c]["window"], d[c]["T"], f(d[c]["b1"], 4), f(d[c]["b2"], 4), CODE[d[c]["shape"]],
             f(d[c]["s_xmin"], 4), f(d[c]["t_xmin"], 2), f(d[c]["s_xmax"], 4), f(d[c]["t_xmax"], 2), f(d[c]["c_ref"], 2), lm(d[c])]
            for c in ["JAM", "SLV", "VEN", "VEN_MPD"]]
    table(doc, ["Unit", "Window", "T", "β̂₁", "β̂₂", "Shape", "s(x_min)", "t", "s(x_max)", "t",
                "c_iZ", "LM (c / 1.645)"], rows, [4.0, 2.0, 0.9, 1.7, 1.7, 1.4, 1.8, 1.2, 1.8, 1.2, 1.2, 2.2])
    note(doc, "Computed from the stored β̂₁, β̂₂ and income range, without re-estimation. "
              "s(x) = β̂₁ + 2β̂₂x. R: rejects; NR: does not reject. VEN-M uses Maddison income.")

    # S4
    caption(doc, "Table S4", "Decomposition of the change in ln LCF with simple and population-weighted aggregates (100 × log points).")
    dw = read("r02_decomposition_weighted.csv")
    lab = {"equal": "Simple mean", "pop_mean": "Weighted, mean population", "pop_initial": "Weighted, initial population",
           "pop_final": "Weighted, final population", "ratio": "Regional ratio", "pop_first": "Weighted, initial population",
           "pop_last": "Weighted, final population", "regional_ratio": "Regional ratio"}
    rows = []
    for r in dw:
        rows.append([r["block"], r["period"], lab.get(r["aggregation"], r["aggregation"]), f(r["d_lnlcf"], 1), f(r["c_bc"], 1),
                     f(r["c_pob"], 1), f(r["c_ef"], 1), f(r["share_pop"], 2),
                     {"c_pob": "−ln P", "c_bc": "ln BC", "c_ef": "−ln f"}[r["dominant"]]])
    table(doc, ["Block", "Period", "Aggregation", "Δln LCF", "ln BC", "−ln P", "−ln f", "Share of −ln P",
                "Dominant"], rows, [1.8, 2.0, 5.0, 1.8, 1.6, 1.6, 1.6, 2.2, 1.8])
    cw = read("r02_curvature_weighted.csv")
    note(doc, "Share of −ln P: population term divided by Δln LCF. The population term is the dominant component in every "
              "aggregate, block and period. In the CAN the per capita footprint term changes sign when the aggregate is weighted, "
              "because Colombia and Peru, where the footprint per person fell, weigh more. Mean curvature of the CAN: "
              + "; ".join(f"{r['block']} {lab.get(r['aggregation'], r['aggregation']).lower()}: β̄₂ = {f(r['b2_LCF'], 4)} "
                          f"(contribution of −ln P {f(r['b2_c_Pob'], 4)})" for r in cw) + ".")

    # S5
    caption(doc, "Table S5", "Edition of the footprint accounts (2025 against 2026) and consumption accounts.")
    prod_cons = sum(r["conserves"] == "True" for r in e35 if r["comparison"].startswith("production"))
    rows = family_rows([
        ("Production, 2025", "2025 edition v1.0; same specification and c_iZ rule", "1961–2023", "production, 2025 edition", A,
         "own c_iZ", f"{prod_cons} of 21"),
        ("Consumption, 2025", "Consumption LCF, 2025 edition (21 economies, Ecuador included)", "1961–2023",
         "consumption, 2025 edition", "A-c, consumption, 2026 edition", "own c_iZ", None),
        ("Window, 2026", "Last year of the 2025 edition with reported data", "1961–2022", "1961-2022 window, 2026 edition", A,
         "c_iZ of A", None),
        ("Window, 2025", "Same window, 2025 edition", "1961–2022", "1961-2022 window, 2025 edition",
         "1961-2022 window, 2026 edition", "c_iZ of A", None),
    ])
    table(doc, FAM_HEAD, rows, FAM_W)
    e1, e6 = read("r03_E1_revisions.csv"), read("r03_E6_noise_ratio.csv")
    mx = lambda v: statistics.median(float(r["max_abs_rev"]) for r in e1 if r["variable"] == v)
    cmin = min(float(r["corr_dln"]) for r in e1 if r["variable"] == "lcf_p")
    q = [float(r["q"]) for r in e6]
    note(doc, SH_NOTE + CONS_NOTE + "Comparison curves: A for production and the 1961–2022 window with the 2026 edition; the "
              "consumption curve of the 2026 edition (12 common economies) for consumption; the 1961–2022 window with the 2026 edition "
              "for the same window with the 2025 edition. The 2025 edition flags 2023–2024 as estimated (E). Size of the revisions, "
              f"1961–2023 (median across economies of the largest absolute revision): ln LCF {mx('lcf_p'):.3f}, ln BC {mx('bc'):.3f}, "
              f"ln EF {mx('efp'):.3f}; smallest correlation of Δln LCF between editions {cmin:.3f}. Ratio of the variance of the "
              f"revision increments to the innovation variance of specification (4): median {statistics.median(q):.3f} "
              f"(range {min(q):.3f}–{max(q):.3f}).")

    # S6
    caption(doc, "Table S6", "Total income as regressor (R4.01).")
    rows = family_rows([("Total income", "X = ln y + ln P; c_iZ re-simulated with the process of X", "1961–2023",
                         "total income, X = ln y + ln P", A, "own c_iZ", f"{sum(r['conserves'] == 'True' for r in r04)} of 21")])
    table(doc, FAM_HEAD, rows, FAM_W)
    icv = read("ing_sim/ING_curvature.csv")
    th2 = statistics.mean(float(r["b2_LCF"]) for r in icv if r["iso3"] in CAN)
    pc = statistics.mean(float(r["b2_c_Pob"]) for r in icv if r["iso3"] in CAN)
    npos = sum(float(r["b2_c_Pob"]) > 0 for r in icv)
    note(doc, SH_NOTE + CONS_NOTE + "Comparison curve: A. Mean curvature of the CAN: θ̄₂ = "
              f"{f(th2, 4)} against β̄₂ = 0.2647 in A; contribution of −ln P to θ₂: {f(pc, 4)} "
              f"(0.3886 in A), positive in {npos} of 21 economies. Viable units (economy × zone): 37 of 63.")

    # S7
    caption(doc, "Table S7", "Primary energy use per capita as an additional control (R1.10).")
    rows = family_rows([("Energy use", "ln energy use per capita (OWID; Energy Institute and EIA)", "1966/1981–2023",
                         "energy use per capita (ln)", None, "c_iZ of A", ctl_cons(r05, "ln_energy_pc"))])
    table(doc, FAM_HEAD, rows, FAM_W)
    en = [r for r in r05 if r["control"] == "ln_energy_pc"]
    ce = [float(r["carbon_elasticity_energy"]) for r in en if r.get("carbon_elasticity_energy")]
    note(doc, SH_NOTE + CONS_NOTE + "Comparison curve: specification (4) re-estimated in the same window without the control. "
              "The first year with data is the initial observation: 1966–2023 in ARG, BRA, CHL, COL, ECU, MEX, PER and TTO; "
              f"1981–2023 elsewhere. The energy coefficient is negative in {sum(float(r['delta']) < 0 for r in en)} of 21 economies. "
              f"Median elasticity of the production carbon footprint with respect to energy use: {statistics.median(ce):.2f}, which "
              "indicates that the control shares a construction link with the dependent variable.")

    # S8
    caption(doc, "Table S8", "Urbanisation as an additional control: seven measures (R1.10).")
    allc = r05 + r05d
    U = [("WDI, logit", "Urban share, national definitions (WDI)", "1961–2023", "urban share, WDI (logit)", "urban_logit"),
         ("WDI, level", "Same, in per cent", "1961–2023", "urban share, WDI (level)", "urban_level"),
         ("Cities, logit", "Share in cities, DEGURBA (WUP 2025)", "1961–2023", "share in cities, DEGURBA (logit)", "cities_logit"),
         ("Cities, level", "Same, in per cent", "1961–2023", "share in cities, DEGURBA (level)", "cities_level"),
         ("Cities and towns, logit", "Share in cities and towns, DEGURBA", "1961–2023", "share in cities and towns, DEGURBA (logit)", "citytown_logit"),
         ("Cities and towns, level", "Same, in per cent", "1961–2023", "share in cities and towns, DEGURBA (level)", "citytown_level"),
         ("City density", "ln population per km² of city land", "1976–2023", "city population density (ln)", "city_density_ln")]
    rows = family_rows([(a, b, c, v, None, "c_iZ of A", ctl_cons(allc, k)) for a, b, c, v, k in U])
    table(doc, FAM_HEAD, rows, FAM_W)
    note(doc, SH_NOTE + CONS_NOTE + "Comparison curve: specification (4) re-estimated in the same window without the control. Three "
              "of 147 curves reject with the c_iZ of A (CRI and GUY with the WDI level; CHL with the level of cities and towns); none in "
              "the CAN, and none repeats across measures. The urbanisation series are smoothed by construction (Table S9), so the "
              "standard errors of these variants are not reliable and the isolated rejections are not read as evidence of a U.")

    # S9
    caption(doc, "Table S9", "Smoothing and collinearity diagnostics of the additional controls.")
    rows = []
    for lab_, k in [("Energy use (ln)", "ln_energy_pc")] + [(a, k) for a, _, _, _, k in U]:
        rs = [r for r in allc if r["control"] == k]
        ac = [float(r["acf1_dw"]) for r in rs]; cn = [float(r["cond_number"]) for r in rs]; td = [abs(float(r["t_delta"])) for r in rs]
        rows.append([lab_, f"{statistics.median(ac):.3f}", f"{min(ac):.3f}", f"{statistics.median(cn):.0f}", f"{max(cn):.0f}",
                     f"{statistics.median(td):.2f}", f"{max(td):.2f}", str(sum(float(r['delta']) > 0 for r in rs))])
    table(doc, ["Control", "ACF(1) of Δw, median", "ACF(1), minimum", "Condition number, median", "Condition number, maximum",
                "|t(δ)|, median", "|t(δ)|, maximum", "δ > 0 (of 21)"], rows, [4.6, 2.6, 2.2, 2.8, 2.8, 2.2, 2.2, 2.0])
    dd = read("r05b_density_diagnostic.csv")
    note(doc, "ACF(1) of Δw: first-order autocorrelation of the annual increments of the control. Condition number of the "
              "standardised design (x, x², control, trend). Fully modified corrections assume stationary innovations with a "
              "non-degenerate long-run variance; increments with ACF(1) close to one make the standard errors unreliable. For "
              "reference, the increments of ln P, which enters the total-income regressor, have a median ACF(1) of "
              f"{statistics.median(float(r['acf1_dlnP']) for r in dd):.3f}.")
    path = OUTD / "supplementary_S1.docx"; doc.save(path); return path


# ---------------------------------------------------------------------------------------------- A tables
CURVE_H = ["Shape", "y* [Fieller 90%]", "s(x_min) (t)", "s(x_max) (t)", "LM"]
CURVE_W = [1.35, 3.25, 2.05, 2.05, 1.35]


def curve_cells(r):
    if r is None:
        return ["—"] * 5
    return [CODE[r["shape"]], f"{usd(r['turning_point_usd'])} {fieller(r)}", slope(r, "xmin"), slope(r, "xmax"), lm(r)]


def two_variant_table(doc, label, title, v1, v2, h1, h2, notes, units=PANEL, panels=None, extra=None):
    caption(doc, label, title)
    d1, d2 = var(v1), var(v2) if v2 else None
    rows = []
    for c in units:
        if c not in d1 and (d2 is None or c not in d2):
            continue
        row = [c] + curve_cells(d1.get(c))
        if d2 is not None:
            row += curve_cells(d2.get(c))
        rows.append(row)
    if d2 is not None:
        table(doc, ["ISO"] + CURVE_H + CURVE_H, rows, [1.1] + CURVE_W + CURVE_W, size=7,
              header2=[("", 1), (h1, 5), (h2, 5)])
    else:
        table(doc, ["ISO"] + CURVE_H, rows, [1.1] + CURVE_W, size=7, header2=[("", 1), (h1, 5)])
    note(doc, notes)


A_NOTE = ("y*: turning point in 2021 international dollars with its 90% Fieller interval (two rays: the set excludes the interval "
          "between the two values; (0, ∞): unbounded). s(x): slope of ln LCF with respect to ln y at the smallest and largest "
          "income of the sample, with its t statistic. LM: Lind–Mehlum decision with the reference critical value c / with 1.645 "
          "(R rejects, NR does not reject). ")


def build_A():
    doc = new_doc("Appendix A", landscape=True)
    para(doc, "Appendix A. Results by economy for the specifications of the revision", bold=True, size=12)
    para(doc, "Each curve reports the turning point, its interval, the Lind–Mehlum test and the slopes at the ends of the sample. "
              "Shapes, decisions and coefficients are read from the validated output tables of the revision.", size=9)

    # A1
    caption(doc, "Table A1", "Specification (4): coefficients to four decimals and turning-point report (reference for Tables A2–A8).")
    rows = []
    for c in PANEL:
        r = A[c]
        rows.append([NAME[c], r["T"], f"{f(r['b1'], 4)} ({f(r['se_b1'], 4)})", f"{f(r['b2'], 4)} ({f(r['se_b2'], 4)})", CODE[r["shape"]],
                     f"{usd(r['turning_point_usd'])} {fieller(r)}", slope(r, "xmin"), slope(r, "xmax"), f(r["c_ref"], 2), lm(r)])
    x = var("units outside the balanced panel")
    panels = {21: "Economies outside the balanced panel (own windows)"}
    for c in ["JAM", "SLV", "VEN", "VEN_MPD"]:
        r = x[c]
        rows.append([NAME[c], r["T"], f(r["b1"], 4), f"{f(r['b2'], 4)} ({f(r['se_b2'], 4)})", CODE[r["shape"]],
                     f"{usd(r['turning_point_usd'])} {fieller(r)}", f"{f(r['s_xmin'], 3)} ({f(r['t_xmin'], 2)})",
                     f"{f(r['s_xmax'], 3)} ({f(r['t_xmax'], 2)})", f(r["c_ref"], 2), lm(r)])
    table(doc, ["Economy", "T", "β̂₁ (s.e.)", "β̂₂ (s.e.)", "Shape", "y* [Fieller 90%]", "s(x_min) (t)",
                "s(x_max) (t)", "c_iZ", "LM"], rows, [3.4, 0.8, 3.0, 2.8, 1.5, 5.0, 2.4, 2.4, 1.1, 1.7], panels=panels)
    note(doc, A_NOTE + SH_NOTE + "Windows of the economies outside the panel: JAM 1967–2023, SLV 1966–2023, VEN and VEN-M "
              "1961–2014; for them the standard error of β̂₁ is not stored.")

    two_variant_table(doc, "Table A2", "Deterministic terms: intercept only (S-D1) and window ending in 2019 (S-V4).",
                      "S-D1", "S-V4", "S-D1, 1961–2023", "S-V4, 1961–2019",
                      A_NOTE + SH_NOTE + "Reference c: c_iZ of specification (4).")
    two_variant_table(doc, "Table A3", "Deterministic terms: quadratic trend with re-simulated critical values, and level step in 2000 (ECU).",
                      "quadratic trend (t2), re-simulated c", "S-R1, step in 2000 (ECU)", "Quadratic trend (t²)", "Step in 2000 (S-R1)",
                      A_NOTE + SH_NOTE + "Reference c: for t², the c_iZ re-simulated for that specification; for S-R1, the c_iZ "
                      "of specification (4). S-R1 applies only to Ecuador.")
    two_variant_table(doc, "Table A4", "Dependent variable: index without the population term and consumption LCF (2026 edition).",
                      "Y^R = ln BC - ln f", "A-c, consumption, 2026 edition", "Y^R = ln BC − ln f", "Consumption LCF, 2026 (12)",
                      A_NOTE + SH_NOTE + "Reference c: own-zone c_iZ.")
    two_variant_table(doc, "Table A5", "Edition 2025 of the accounts, 1961–2023: production and consumption LCF.",
                      "production, 2025 edition", "consumption, 2025 edition", "Production LCF, 2025", "Consumption LCF, 2025 (21)",
                      A_NOTE + SH_NOTE + "Reference c: own-zone c_iZ with the 2025 edition. 2023 is an estimated year (E) in the 2025 edition.")
    two_variant_table(doc, "Table A6", "Window 1961–2022 with the 2026 and 2025 editions (descriptive).",
                      "1961-2022 window, 2026 edition", "1961-2022 window, 2025 edition", "2026 edition", "2025 edition",
                      A_NOTE + SH_NOTE + "Reference c: c_iZ of specification (4).")

    # A7 total income + population contribution
    caption(doc, "Table A7", "Total income as regressor (X = ln y + ln P) and contribution of −ln P to the curvature.")
    d = var("total income, X = ln y + ln P"); r04 = {r["iso3"]: r for r in read("r04_ing_curves.csv")}
    rows = [[c] + curve_cells(d[c]) + [f(r04[c]["theta2"], 4), f(r04[c]["pop_contribution_ING"], 4), f(r04[c]["pop_contribution_A"], 4)]
            for c in PANEL]
    table(doc, ["ISO"] + CURVE_H + ["θ̂₂", "−ln P in θ₂", "−ln P in β₂ (A)"], rows,
          [1.1] + CURVE_W + [1.6, 1.9, 1.9], size=7)
    note(doc, A_NOTE.replace("2021 international dollars", "2021 international dollars of total GDP") + SH_NOTE +
         "Reference c: c_iZ re-simulated with the process of X. Turning points of total income are in total GDP and usually lie far "
         "outside the sample range.")

    # A8 energy
    caption(doc, "Table A8", "Primary energy use per capita as an additional control.")
    d = var("energy use per capita (ln)"); en = {r["iso3"]: r for r in read("r05_controls.csv") if r["control"] == "ln_energy_pc"}
    rows = [[c, en[c]["window"]] + curve_cells(d[c]) + [f"{f(en[c]['delta'], 3)} ({f(en[c]['t_delta'], 2)})", f(en[c]["cond_number"], 0),
                                                        CODE[en[c]["shape_same_window_no_control"]]] for c in PANEL]
    table(doc, ["ISO", "Window"] + CURVE_H + ["δ (t)", "Cond.", "Without control"], rows,
          [1.1, 1.9] + CURVE_W + [2.0, 1.1, 1.8], size=7)
    note(doc, A_NOTE + SH_NOTE + "Reference c: c_iZ of specification (4). δ: coefficient of the control. Cond.: condition number "
              "of the standardised design. Without control: shape of specification (4) in the same window.")

    # A9 urbanisation WDI + density ; DEGURBA
    two_variant_table(doc, "Table A9", "Urbanisation, national definitions (WDI): logit and level of the urban share.",
                      "urban share, WDI (logit)", "urban share, WDI (level)", "WDI, logit", "WDI, level",
                      A_NOTE + SH_NOTE + "Reference c: c_iZ of specification (4). Window 1961–2023. Standard errors are not reliable "
                      "for smoothed controls (Table S9).")
    two_variant_table(doc, "Table A10", "Urbanisation by degree of urbanisation (DEGURBA, WUP 2025) and city density.",
                      "share in cities, DEGURBA (logit)", "share in cities and towns, DEGURBA (logit)", "Cities, logit",
                      "Cities and towns, logit",
                      A_NOTE + SH_NOTE + "Reference c: c_iZ of specification (4). Window 1961–2023. The level versions of both shares "
                      "and the city density (1976–2023) are reported in Table A11.")
    caption(doc, "Table A11", "Urbanisation by degree of urbanisation: levels of the shares and city density.")
    d1, d2, d3 = var("share in cities, DEGURBA (level)"), var("share in cities and towns, DEGURBA (level)"), var("city population density (ln)")
    comp = lambda r: f"{CODE[r['shape']]}; {usd(r['turning_point_usd'])}; {f(r['t_xmin'], 2)} / {f(r['t_xmax'], 2)}; {lm(r)}"
    rows = [[c, comp(d1[c]), comp(d2[c]), comp(d3[c])] for c in PANEL]
    table(doc, ["Economy", "Cities, level", "Cities and towns, level", "City density (ln), 1976–2023"], rows, [2.0, 8.0, 8.0, 8.0], size=7)
    note(doc, "Each cell: shape; turning point (2021 international dollars); t(x_min) / t(x_max); LM decision with c / 1.645. The full "
              "report of these curves (Fieller interval and slopes) is in the file r06_curve_details.csv of the replication package. "
              + SH_NOTE)

    # A12 decomposition
    caption(doc, "Table A12", "Decomposition of β̂₂ and of the slope at the largest income into ln BC, −ln P and −ln f.")
    sd = {r["iso3"]: r for r in read("r01_slope_decomposition.csv")}
    e4 = {r["iso3"]: r for r in read("r03_E4_curvature.csv") if r["series"] == "production e25"}
    rows = [[c, f(sd[c]["b2_LCF"], 4), f(sd[c]["b2_c_BC"], 4), f(sd[c]["b2_c_Pob"], 4), f(sd[c]["b2_c_EF"], 4),
             f(sd[c]["s_xmax_LCF"], 4), f(sd[c]["s_xmax_c_BC"], 4), f(sd[c]["s_xmax_c_Pob"], 4), f(sd[c]["s_xmax_c_EF"], 4),
             f(e4[c]["b2_LCF"], 4), f(e4[c]["b2_c_Pob"], 4)] for c in PANEL]
    table(doc, ["Economy", "β̂₂", "ln BC", "−ln P", "−ln f", "s(x_max)", "ln BC", "−ln P", "−ln f",
                "β̂₂", "−ln P"], rows, [1.6] + [2.3] * 10, size=7,
          header2=[("", 1), ("Curvature, specification (4)", 4), ("Slope at x_max, specification (4)", 4), ("Curvature, 2025 edition", 2)])
    note(doc, "The components are the coefficients of the same regression with ln BC, −ln P and −ln f as dependent variables "
              "(same design, deterministic terms and bandwidth); they add up to the coefficient of ln LCF because the estimator is "
              "linear in the dependent variable. The t statistics do not decompose. The contribution of −ln P under total income "
              "is reported in Table A7.")

    # A13 revisions
    caption(doc, "Table A13", "Revisions between the 2025 and 2026 editions by economy, 1961–2023.")
    e1 = read("r03_E1_revisions.csv"); e6 = {r["iso3"]: r for r in read("r03_E6_noise_ratio.csv")}
    g = lambda c, v, k: next((r[k] for r in e1 if r["iso3"] == c and r["variable"] == v), "")
    rows = [[c, f(g(c, "lcf_p", "max_abs_rev"), 3), f(g(c, "bc", "max_abs_rev"), 3), f(g(c, "efp", "max_abs_rev"), 3),
             f(g(c, "pop", "max_abs_rev"), 3), f(g(c, "lcf_p", "corr_dln"), 3), f(g(c, "lcf_p", "dln_6123_e26"), 1),
             f(g(c, "lcf_p", "dln_6123_e25"), 1), f(e6[c]["q"], 3)] for c in PANEL]
    table(doc, ["Economy", "ln LCF", "ln BC", "ln EF", "ln P", "Corr. Δln LCF", "Δln LCF, 2026", "Δln LCF, 2025", "q"], rows,
          [1.8, 2.0, 2.0, 2.0, 2.0, 2.6, 2.6, 2.6, 1.6], size=7,
          header2=[("", 1), ("Largest absolute revision (log)", 4), ("", 4)])
    note(doc, "Revision: 2026 minus 2025 edition. Δln LCF: change 1961–2023, 100 × log points. q: variance of the annual "
              "increments of the revision of ln LCF divided by the innovation variance of specification (4).")

    # A14 land types
    caption(doc, "Table A14", "Land-type decomposition of the change in biocapacity and in the per capita footprint, 1961–2022 "
                              "(economies with land-type detail in the 2025 edition; 100 × log points).")
    lt = read("r03_E2_landtype_1961_2022.csv")
    ks = ["BC_crop", "BC_grazing", "BC_forest", "BC_fishing", "BC_built", "BC_total", "f_crop", "f_grazing", "f_forest", "f_fishing",
          "f_built", "f_carbon", "f_total"]
    rows = [[r["iso3"], "2026" if r["edition"] == "e26" else "2025"] + [f(r[k], 1) for k in ks] for r in lt]
    table(doc, ["Economy", "Edition", "Crop", "Grazing", "Forest", "Fishing", "Built", "Total", "Crop", "Grazing", "Forest", "Fishing",
                "Built", "Carbon", "Total"], rows, [1.5, 1.4] + [1.75] * 13, size=7,
          header2=[("", 2), ("Biocapacity (ln BC)", 6), ("Per capita footprint (−ln f)", 7)])
    note(doc, "Logarithmic-mean (LMDI) shares of each land type in the change of total biocapacity and of the per capita production "
              "footprint (sign of −ln f: a positive value raises the LCF). Ecuador has no land-type detail in the 2025 edition.")
    path = OUTD / "appendix_A.docx"; doc.save(path); return path


if __name__ == "__main__":
    print(build_S()); print(build_A())
