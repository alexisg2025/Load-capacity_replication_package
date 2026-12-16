"""Grid of the base Monte Carlo design.

Usage: python s02a_grid_base.py <R1|R2> <out.json>
R1: full grid (code/grid_base.json).  R2: reduced grid.
"""
import json
import sys

SEC = dict(base=0.050, ctrl=0.068, extras=0.128)
RHO = [0.0, 0.3, 0.6, 0.9]


def build(plan):
    big = 5000 if plan == "R1" else 2000
    std = 2000 if plan == "R1" else 1000
    dgrid = [0.5, 1, 2, 4, 8] if plan == "R1" else [1, 2, 4]
    cells = []

    def add(block, **kw):
        kw.setdefault("rho3", 0.3)
        kw.setdefault("reps", std)
        kw["block"] = block
        kw["id"] = len(cells) + 1
        cells.append(kw)

    for T in (33, 63, 100):
        for r in RHO:
            for r3 in (0.0, 0.3, 0.6):
                add("A1", T=T, rho1=r, rho2=r, rho3=r3, curve="ii", d=4.0, reps=big)
    for T in (33, 63, 100):
        for r in RHO:
            for d in dgrid:
                add("A2", T=T, rho1=r, rho2=r, curve="i", d=float(d))
            for r3 in (0.0, 0.6):
                if plan == "R1" or T == 63:
                    add("A2", T=T, rho1=r, rho2=r, rho3=r3, curve="i", d=2.0)
    for T in (33, 63, 100):
        for r in RHO:
            for cv in ("iii", "iv", "v"):
                add("A3", T=T, rho1=r, rho2=r, curve=cv, d=2.0)
    for T in (33, 63):
        for r in RHO:
            add("A4", T=T, rho1=r, rho2=r, curve="i", d=2.0, extras=True)
            add("A4", T=T, rho1=r, rho2=r, curve="ii", d=4.0, extras=True)
            add("A5", T=T, rho1=r, rho2=r, curve="i", d=2.0, det="c")
            add("A5", T=T, rho1=r, rho2=r, curve="ii", d=4.0, det="c")
    for r in RHO:
        add("A6", T=63, rho1=r, rho2=r, curve="i", d=2.0, unbal=True)
    nb = 3000 if plan == "R1" else std
    for T, kz in ((63, 1), (33, 2)):
        for phi in (1.0, 0.9):
            for r in RHO:
                add("B", T=T, rho1=r, rho2=r, curve="ii", d=4.0, kz=kz, phi=phi, reps=nb)
                add("B", T=T, rho1=r, rho2=r, curve="i", d=2.0, kz=kz, phi=phi)
    for T in (33, 63, 100):
        for r2 in (0.0, 0.6):
            for cv in ("spur", "i"):
                add("C", T=T, rho1=1.0, rho2=r2, curve=cv, d=2.0)
                if T != 100:
                    add("C", T=T, rho1=1.0, rho2=r2, curve=cv, d=2.0, kz=1 if T == 63 else 2)
    for r in (0.3, 0.6):
        for cv, d in (("ii", 4.0), ("i", 2.0)):
            for size in (0.0, 1.0):
                add("D", T=63, rho1=r, rho2=r, curve=cv, d=d, step_pos=39, step_size=size, est_step=True)
    return cells


def cost(cells):
    tot = 0.0
    for c in cells:
        s = SEC["extras"] if c.get("extras") else SEC["ctrl"] if c.get("kz") else SEC["base"]
        tot += s * c["reps"] * (1.1 if c["T"] == 100 else 1.0)
    return tot


if __name__ == "__main__":
    cells = build(sys.argv[1])
    json.dump(cells, open(sys.argv[2], "w"), indent=0)
    from collections import Counter
    print(Counter(c["block"] for c in cells))
    print("cells", len(cells), "CPU hours", round(cost(cells) / 3600, 2),
          "wall hours (2 processes)", round(cost(cells) / 7200, 2))
