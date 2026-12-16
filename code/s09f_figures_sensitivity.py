"""Sensitivity figures (SVG).

Usage:  python s09f_figures_sensitivity.py <package_root>
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
T10 = ROOT / "results/sensitivity"
FIG = ROOT / "results/figures/sensitivity"
SIX = ["BOL", "COL", "ECU", "PER", "CHL", "MEX"]
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
SPECS = ["A", "S-V1", "S-V2", "S-V3", "S-C1", "S-C2", "R-Y1", "R-Y2", "R-Y3", "R-Y3b", "S-K1", "S-K2"]
MEASURES = ["v2x_pubcorr", "v2excrptps", "v2exthftps", "v2clrspct", "v2cltrnslw", "v2svstterr",
            "v2x_rule", "v2x_corr", "v2x_execorr"]
plt.rcParams.update({"svg.hashsalt": "sensitivity", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def rd(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, format="svg", metadata={"Date": None})
    plt.close(fig)


def fa1():
    P = {(r["espec"], r["iso3"]): r for r in rd(T10 / "P1_pais.csv")}
    for r in rd(ROOT / "results/estimation/A_pais.csv"):
        P[("A", r["iso3"])] = r
    fig, axs = plt.subplots(2, 3, figsize=(9, 5.2), sharey=True)
    for ax, c in zip(axs.flat, SIX):
        xs = range(len(SPECS))
        lo = [float(P[(s, c)]["t_s_xmin"]) for s in SPECS]
        hi = [float(P[(s, c)]["t_s_xmax"]) for s in SPECS]
        for y in (-1.645, 1.645):
            ax.axhline(y, color=GRID, lw=1, zorder=0)
        ax.axhline(0, color=INK2, lw=0.6, zorder=0)
        ax.plot(xs, lo, "v", color=BLUE, ms=6, mec="white", mew=1, label="t en el ingreso mínimo")
        ax.plot(xs, hi, "^", color=ORANGE, ms=6, mec="white", mew=1, label="t en el ingreso máximo")
        ax.set_title(c, color=INK, fontsize=9, loc="left")
        ax.set_xticks(list(xs))
        ax.set_xticklabels(SPECS, rotation=60, ha="right", fontsize=7)
        ax.grid(axis="y", color=GRID, lw=0.5)
    axs[0, 0].set_ylabel("t de la pendiente")
    axs[1, 0].set_ylabel("t de la pendiente")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False)
    fig.text(0.5, 0.005, "Lind-Mehlum (U): t mínimo < −1,645 y t máximo > +1,645 (líneas grises; referencia descriptiva)",
             ha="center", color=INK2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(fig, "FA1_pendientes_extremos.svg")


def fa2():
    rows = [r for r in rd(T10 / "P1_SR2_trayectorias.csv") if r["espec"] == "S-R2 (A)"]
    fig, axs = plt.subplots(2, 3, figsize=(9, 5), sharey=True)
    for ax, c in zip(axs.flat, SIX):
        rr = [r for r in rows if r["iso3"] == c]
        yrs = [int(r["anio"]) for r in rr]
        h = [max(float(r["h"]), 1e-3) for r in rr]
        cv = float(rr[0]["cv"])
        ax.semilogy(yrs, h, color=BLUE, lw=2, label="estadístico del detector")
        ax.axhline(cv, color=ORANGE, lw=1.5, ls="--", label="valor crítico de muestra finita (C-8)")
        ax.set_title(c, color=INK, fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.5)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "FA2_SR2_detector.svg")


def fa3():
    S = [r for r in rd(T10 / "P2_SI.csv") if r["version"] == "puntual" and r["medida"] in MEASURES]
    deps = [("ln LCF^p", BLUE, "o", "ln LCF de producción"), ("ln BC^tot", AQUA, "s", "ln biocapacidad total"),
            ("ln EF^p,tot", ORANGE, "D", "ln huella de producción total")]
    fig, axs = plt.subplots(2, 3, figsize=(9, 6), sharex=True)
    for ax, c in zip(axs.flat, SIX):
        for j, (dep, col, mk, lab) in enumerate(deps):
            pts = [(MEASURES.index(r["medida"]), float(r["t_gamma_1"])) for r in S
                   if r["iso3"] == c and r["dependiente"] == dep]
            ax.plot([p[1] for p in pts], [p[0] + (j - 1) * 0.22 for p in pts], mk, color=col, ms=5,
                    mec="white", mew=0.8, ls="none", label=lab)
        for x in (-1.645, 1.645):
            ax.axvline(x, color=GRID, lw=1, zorder=0)
        ax.axvline(0, color=INK2, lw=0.6, zorder=0)
        ax.set_yticks(range(len(MEASURES)))
        ax.set_yticklabels(MEASURES, fontsize=7)
        ax.invert_yaxis()
        ax.set_title(c, color=INK, fontsize=9, loc="left")
    fig.supxlabel("t de γ (medida estandarizada dentro del país y orientada a peor calidad; líneas grises en ±1,645)",
                  fontsize=8, color=INK)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "FA3_SI_coeficientes.svg")


if __name__ == "__main__":
    fa1()
    fa2()
    fa3()
    print("FA-1 a FA-3 en", FIG)
