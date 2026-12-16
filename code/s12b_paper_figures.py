"""Figures 1 and 2 of the paper from the result tables.

Usage:  python s12b_paper_figures.py <package_root>
Outputs: results/paper/Fig1_decomposition.png, results/paper/Fig2_power_T.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
TAB = os.path.join(ROOT, "results")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.8, "savefig.dpi": 600})
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#5c5b55"]


def fig_decomposition(path):
    comp = pd.read_csv(os.path.join(TAB, "decomposition", "landtype_decomposition.csv"))
    units = [("BOL", "Bolivia"), ("COL", "Colombia"), ("ECU", "Ecuador"), ("PER", "Peru"), ("CAN", "Andean mean")]
    periods = [("P1", "1961–1990"), ("P2", "1990–2023"), ("P", "1961–2023")]
    comps = [("c_bc", "Total biocapacity"), ("c_pob", "Population"), ("c_ef", "Per capita footprint")]
    fig, axes = plt.subplots(1, len(units), figsize=(7.4, 2.9), sharey=True)
    w = 0.26
    for ax, (u, lab) in zip(axes, units):
        for k, (col, name) in enumerate(comps):
            vals = [float(comp[(comp.unidad == u) & (comp.subperiodo == p)][col].iloc[0]) for p, _ in periods]
            xs = [i + (k - 1) * (w + 0.02) for i in range(len(periods))]
            ax.bar(xs, vals, width=w, color=SERIES[k], label=name, zorder=2)
        tot = [float(comp[(comp.unidad == u) & (comp.subperiodo == p)]["d_lnlcf"].iloc[0]) for p, _ in periods]
        ax.scatter(range(len(periods)), tot, marker="D", s=22, color=SERIES[3], edgecolor="white", linewidth=0.8,
                   zorder=3, label="Δln LCF")
        ax.axhline(0, color=INK, linewidth=0.8, zorder=1)
        ax.set_xticks(range(len(periods)))
        ax.set_xticklabels([p for _, p in periods], rotation=45, ha="right", fontsize=7.5)
        ax.set_title(lab, fontsize=9, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    axes[0].set_ylabel("Contribution (100 × Δln)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path)
    plt.close(fig)


def fig_power(path):
    pot = pd.read_csv(os.path.join(TAB, "audit", "power_by_T_summary.csv"))
    rhos = [0.15, 0.45, 0.75, 0.9]
    marks = ["o", "s", "^", "D"]
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#5c5b55"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for r, m, c in zip(rhos, marks, cols):
        s = pot[(pot.rho - r).abs() < 1e-9].sort_values("T")
        a.plot(s["T"], s["delta50_mediana"], marker=m, color=c, linewidth=1.6, markersize=5, label=f"ρ = {r:g}")
        b.plot(s["T"], s["potencia_delta2_mediana"], marker=m, color=c, linewidth=1.6, markersize=5, label=f"ρ = {r:g}")
    for ax in (a, b):
        ax.set_xticks([63, 100, 150, 200])
        ax.set_xlabel("Series length T (years)")
        ax.grid(color=GRID, linewidth=0.6)
        ax.tick_params(colors=MUTED, labelcolor=INK)
    a.set_ylabel("Minimum detectable depth δ⁵⁰")
    a.set_title("(a) Depth detectable with power 0.5", fontsize=9)
    b.set_ylabel("Power against δ = 2")
    b.set_ylim(0, 1)
    b.set_title("(b) Power against a U of depth δ = 2", fontsize=9)
    b.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    OUT = os.path.join(TAB, "paper")
    os.makedirs(OUT, exist_ok=True)
    fig_decomposition(os.path.join(OUT, "Fig1_decomposition.png"))
    fig_power(os.path.join(OUT, "Fig2_power_T.png"))
