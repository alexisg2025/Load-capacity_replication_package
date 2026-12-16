"""Figures of the country and block curves (SVG).

Usage:  python s07e_figures_estimation.py <package_root>
"""
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
import s07c_estimation as E

FIG = ROOT / "results/figures/estimation"
TABC = ROOT / "results/estimation"
ORDER = ["BOL", "COL", "ECU", "PER", "CHL", "MEX", "ARG", "BRA", "BRB", "CRI", "DOM", "GTM", "GUY",
         "HND", "HTI", "NIC", "PAN", "PRY", "SUR", "TTO", "URY"]
KIND = {"bounded": "intervalo", "two_rays": "dos semirrectas", "real_line": "recta real", "empty": "vacio"}
INK, MUTED, MARK, BAND = "#1f2933", "#6b7280", "#1d4e89", "#c9d6e8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "estimation",
                     "svg.fonttype": "path"})


def rd(name):
    with open(TABC / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def partial(r):
    y = r["y"][1:]
    x = r["x"]
    z = r["z"][1:, 0]
    b = r["theta"]
    rest = y - b[0] * x - b[1] * x ** 2 - b[2] * z
    a = np.linalg.lstsq(r["D"], rest, rcond=None)[0]
    return y - r["D"] @ a - b[2] * z


def grid(nrow, ncol, w=7.2, h=1.55):
    fig, axs = plt.subplots(nrow, ncol, figsize=(w, h * nrow), squeeze=False)
    return fig, axs.ravel()


def f1_f2(units, P):
    fig1, ax1 = grid(7, 3)
    fig2, ax2 = grid(7, 3)
    for k, c in enumerate(ORDER):
        r = units[E.PANEL.index(c)]
        p = P[c]
        x = r["x"]
        b, V = r["theta"], r["V"]
        xlo, xhi = x.min(), x.max()
        pad = 0.06 * (xhi - xlo)
        xx = np.linspace(xlo - pad, xhi + pad, 200)
        a = ax1[k]
        yp = partial(r)
        a.scatter(x, yp, s=5, color=MUTED, linewidths=0, zorder=2)
        a.plot(xx, b[0] * xx + b[1] * xx ** 2, color=MARK, lw=1.4, zorder=3)
        tp = float(p["ln_y_giro"])
        kind = p["fieller_tipo"]
        lo, hi = float(p["fieller_lo_ln"]), float(p["fieller_hi_ln"])
        x0, x1 = xx[0], xx[-1]
        if kind == "bounded":
            a.axvspan(max(lo, x0), min(hi, x1), color=BAND, alpha=0.6, lw=0, zorder=1) if hi > x0 and lo < x1 else None
        elif kind == "two_rays":
            if lo > x0:
                a.axvspan(x0, min(lo, x1), color=BAND, alpha=0.6, lw=0, zorder=1)
            if hi < x1:
                a.axvspan(max(hi, x0), x1, color=BAND, alpha=0.6, lw=0, zorder=1)
        elif kind == "real_line":
            a.axvspan(x0, x1, color=BAND, alpha=0.6, lw=0, zorder=1)
        if x0 <= tp <= x1:
            a.axvline(tp, color=INK, lw=0.8, ls="--", zorder=4)
        for xe in (xlo, xhi):
            a.axvline(xe, color=MUTED, lw=0.5, ls=":", zorder=1)
        a.set_xlim(x0, x1)
        a.set_title(f"{c}  Z{p['zona_lm']}", fontsize=7, color=INK, loc="left")
        a.grid(axis="y", color="#e5e7eb", lw=0.4)
        a2 = ax2[k]
        xs = np.linspace(xlo, xhi, 200)
        s = b[0] + 2 * b[1] * xs
        se = np.sqrt(V[0, 0] + 4 * xs * V[0, 1] + 4 * xs ** 2 * V[1, 1])
        a2.fill_between(xs, s - E.Z05 * se, s + E.Z05 * se, color=BAND, alpha=0.8, lw=0)
        a2.plot(xs, s, color=MARK, lw=1.4)
        a2.axhline(0, color=INK, lw=0.6)
        a2.set_title(f"{c}  Z{p['zona_lm']}", fontsize=7, color=INK, loc="left")
        a2.grid(axis="y", color="#e5e7eb", lw=0.4)
    for fig, name, ylab in ((fig1, "F1_curvas_pais.svg", "ln LCF neto de deterministas y control"),
                            (fig2, "F2_pendientes_pais.svg", "pendiente s(x)")):
        fig.supxlabel("ln PIB per capita (PPA 2021)", fontsize=7, color=INK)
        fig.supylabel(ylab, fontsize=7, color=INK)
        fig.tight_layout(rect=(0.02, 0.02, 1, 1))
        fig.savefig(FIG / name, metadata={"Date": None, "Creator": None})
        plt.close(fig)


def f3(B):
    names = ["CAN", "CHL", "MEX", "CAN6", "resto", "ALL21"]
    sens = {"resto": "resto-14", "ALL21": "ALC-20"}
    fig, ax = grid(2, 3, h=2.3)
    bb = {r["bloque"]: r for r in B}
    for k, nme in enumerate(names):
        a = ax[k]
        rm = bb[nme]
        fm = lambda v: float(rm["b1"]) * v + float(rm["b2"]) * v ** 2
        for key, ls, lab in ((nme, "-", nme), (sens.get(nme), "--", sens.get(nme))):
            if key is None:
                continue
            r = bb[key]
            b1, b2 = float(r["b1"]), float(r["b2"])
            xlo, xhi = float(r["x_min"]), float(r["x_max"])
            xs = np.linspace(xlo, xhi, 200)
            f = b1 * xs + b2 * xs ** 2
            off = fm(xlo) - fm(float(rm["x_min"]))
            a.plot(xs, f - f[0] + off, color=MARK if ls == "-" else MUTED, lw=1.4, ls=ls, label=lab)
            if ls == "-":
                kind, lo, hi = r["fieller_1645_tipo"], float(r["fieller_1645_lo"]), float(r["fieller_1645_hi"])
                if kind == "bounded" and hi > xlo and lo < xhi:
                    a.axvspan(max(lo, xlo), min(hi, xhi), color=BAND, alpha=0.6, lw=0)
                elif kind == "two_rays":
                    if lo > xlo:
                        a.axvspan(xlo, min(lo, xhi), color=BAND, alpha=0.6, lw=0)
                    if hi < xhi:
                        a.axvspan(max(hi, xlo), xhi, color=BAND, alpha=0.6, lw=0)
                tp = float(r["ln_y_giro"])
                if xlo <= tp <= xhi:
                    a.axvline(tp, color=INK, lw=0.8, ls="--")
                corr = (f"Fieller corregido (c = {float(r['c_F']):.2f}): {KIND[r['fieller_corr_tipo']]}"
                        if r["fieller_corr_viable"] == "True" else "Fieller corregido: no viable o no aplica")
                a.text(0.02, 0.03, corr, transform=a.transAxes, fontsize=6, color=MUTED)
        a.set_title(f"{nme}  (N = {bb[nme]['N']}, Z{bb[nme]['zona_bloque']})", fontsize=7, color=INK, loc="left")
        if nme in sens:
            a.legend(fontsize=6, frameon=False, loc="upper right")
        a.grid(axis="y", color="#e5e7eb", lw=0.4)
    fig.supxlabel("ln PIB per capita (PPA 2021)", fontsize=7, color=INK)
    fig.supylabel("curva media (0 en el minimo del rango)", fontsize=7, color=INK)
    fig.tight_layout(rect=(0.02, 0.02, 1, 1))
    fig.savefig(FIG / "F3_curvas_bloques.svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    E.check_inputs()
    rules = E.Rules()
    dat = E.load_data()
    units = [E.fit(dat[c], c, "A", rules.zfm[c]) for c in E.PANEL]
    P = {r["iso3"]: r for r in rd("A_pais.csv")}
    for c in E.PANEL:
        assert abs(units[E.PANEL.index(c)]["theta"][1] - float(P[c]["b2"])) < 1e-12
    f1_f2(units, P)
    f3(rd("A_bloques.csv"))
    print("F1, F2 y F3 escritas")


if __name__ == "__main__":
    main()
