"""Figures of the curvature contributions and of the Andean LCF and residual income (SVG).

Usage:  python s08i_figures_curvature.py <package_root>
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
import components_core as K
import s07e_figures_estimation as F8

E = K.E
FIG = ROOT / "results/figures/curvature"
INK, MUTED, MARK, BAND = F8.INK, F8.MUTED, F8.MARK, F8.BAND
COLS = {"c_BC": "#2f7d4f", "c_Pob": "#b5651d", "c_EF": "#1d4e89"}
NAMES = {"c_BC": "ln BC^tot", "c_Pob": "-ln Pob", "c_EF": "-ln EF^pc"}
plt.rcParams.update({"svg.hashsalt": "curvature"})


def rd(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def f1():
    T = {r["iso3"]: r for r in rd(K.OUTD / "curvature.csv")}
    B = {r["bloque"]: r for r in rd(K.OUTD / "curvature_blocks.csv")}
    units = [("BOL", T["BOL"]), ("COL", T["COL"]), ("ECU", T["ECU"]), ("PER", T["PER"]),
             ("CAN (media)", B["CAN"]), ("CHL", T["CHL"]), ("MEX", T["MEX"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    xs = np.arange(len(units))
    pos = np.zeros(len(units))
    neg = np.zeros(len(units))
    for part in ("c_BC", "c_Pob", "c_EF"):
        v = np.array([float(u[f"b2_{part}"]) for _, u in units])
        bottom = np.where(v >= 0, pos, neg)
        ax.bar(xs, v, 0.6, bottom=bottom, color=COLS[part], label=NAMES[part], lw=0)
        pos += np.where(v >= 0, v, 0)
        neg += np.where(v < 0, v, 0)
    tot = np.array([float(u["b2_LCF"]) for _, u in units])
    ax.scatter(xs, tot, color=INK, marker="D", s=14, zorder=4, label="b2 de ln LCF^p (total)")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(xs, [n for n, _ in units])
    ax.set_ylabel("contribucion a b2 (descomposicion con M^LCF)", fontsize=7, color=INK)
    ax.grid(axis="y", color="#e5e7eb", lw=0.4)
    ax.legend(fontsize=6, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(FIG / "curvature_contributions.svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def f2(dat, rules):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6))
    own = {(r["dependiente"], r["iso3"]): r for r in rd(K.OUTD / "curvature_own.csv")}
    A = {r["iso3"]: r for r in rd(K.TAB / "estimation/A_pais.csv")}
    for a, c in zip(axs.ravel(), K.CAN):
        for key, col, mk, lab in (("lcf", MARK, "o", "ln LCF^p (A)"), ("yr", "#b5651d", "^", "Y^R (curva propia)")):
            r = K.fit_A(dat[c], c, key, rules)
            x = r["x"]
            b = r["theta"]
            fx = lambda v: b[0] * v + b[1] * v ** 2
            f0 = fx(x.min())
            yp = F8.partial(r) - f0
            a.scatter(x, yp, s=5, color=col, alpha=0.55, linewidths=0, marker=mk, zorder=2)
            xx = np.linspace(x.min(), x.max(), 200)
            a.plot(xx, fx(xx) - f0, color=col, lw=1.4, zorder=3, label=lab,
                   ls="-" if key == "lcf" else "--")
        zl = A[c]["zona_lm"]
        zr = own[("Y^R", c)]["zona_lm"]
        a.set_title(f"{c}  (LCF Z{zl}; Y^R Z{zr})", fontsize=7, color=INK, loc="left")
        a.grid(axis="y", color="#e5e7eb", lw=0.4)
        a.legend(fontsize=6, frameon=False, loc="best")
    fig.supxlabel("ln PIB per capita (PPA 2021)", fontsize=7, color=INK)
    fig.supylabel("residuo parcial y curva ajustada (0 en el ingreso minimo)", fontsize=7, color=INK)
    fig.tight_layout(rect=(0.02, 0.02, 1, 1))
    fig.savefig(FIG / "curvature_andean.svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def main():
    K.check_inputs()
    FIG.mkdir(parents=True, exist_ok=True)
    rules = E.Rules()
    dat = K.load_extract()
    f1()
    f2(dat, rules)
    print("figuras de la curvatura escritas")


if __name__ == "__main__":
    main()
