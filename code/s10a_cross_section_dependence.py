"""Cross-sectional dependence of the FM-OLS residuals (Section 4.4): CD statistic of Pesaran (2015)
for the specification with a linear and with a quadratic trend; moving-block bootstrap, independent
by country (blocks of 5 and 8 years, 9,999 replications).

Usage: python s10a_cross_section_dependence.py <package_root>
"""
import csv, hashlib, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
sys.argv = [sys.argv[0], str(ROOT)]
import s07c_estimation as E
import components_core as K

OUT = ROOT / "results/robustness"
CAN = ["BOL", "COL", "ECU", "PER"]
CAN6 = CAN + ["CHL", "MEX"]
SETS = {"ALC-21": E.PANEL, "CAN": CAN, "CAN6": CAN6, "resto": [c for c in E.PANEL if c not in CAN6]}


def cd(U):
    T, N = U.shape
    R = np.corrcoef(U, rowvar=False)
    iu = np.triu_indices(N, 1)
    r = R[iu]
    return math.sqrt(2 * T / (N * (N - 1))) * r.sum(), float(np.mean(np.abs(r))), R


def mbb(u, L, rng):
    T = len(u)
    nb = int(math.ceil(T / L))
    starts = rng.integers(0, T - L + 1, nb)
    return np.concatenate([u[s:s + L] for s in starts])[:T]


def main():
    E.check_inputs()
    dat = E.load_data()
    rules = E.Rules()
    ref = {r["iso3"]: r for r in E.read_csv(ROOT / "results/estimation/A_pais.csv") if r["espec"] == "A"}
    res = {}
    maxdiff = 0.0
    for c in E.PANEL:
        r = E.fit(dat[c], c, "A", rules.zfm[c])
        maxdiff = max(maxdiff, abs(r["theta"][0] - float(ref[c]["b1"])), abs(r["theta"][1] - float(ref[c]["b2"])))
        d = dat[c]
        r2 = K.fm_c9(d["y"], d["x"], d["z"][:, None], [rules.zfm[c]], K.det_t2(63), "ct2", years=d["years"][1:])
        res[c] = (r["up"], r2["up"])
    rows, pairs = [], []
    rng = np.random.default_rng(20261123)
    for spec, k in (("A", 0), ("S-T2", 1)):
        U = np.column_stack([res[c][k] for c in E.PANEL])
        for name, mem in SETS.items():
            idx = [E.PANEL.index(c) for c in mem]
            Us = U[:, idx]
            stat, mabs, R = cd(Us)
            out = dict(espec=spec, conjunto=name, N=len(mem), T=Us.shape[0], CD=stat, media_abs_rho=mabs,
                       p_normal=float(math.erfc(abs(stat) / math.sqrt(2))))
            for L in (5, 8):
                B = 9999
                bs = np.empty(B)
                for b in range(B):
                    Ub = np.column_stack([mbb(Us[:, j], L, rng) for j in range(Us.shape[1])])
                    bs[b] = cd(Ub)[0]
                out[f"p_boot_L{L}"] = float((1 + np.sum(np.abs(bs) >= abs(stat))) / (B + 1))
                out[f"cv95_boot_L{L}"] = float(np.quantile(np.abs(bs), 0.95))
            rows.append(out)
            if name == "CAN":
                for a in range(len(mem)):
                    for b2 in range(a + 1, len(mem)):
                        pairs.append(dict(espec=spec, par=f"{mem[a]}-{mem[b2]}", rho=float(R[a, b2])))
    for name, data in (("cd_test.csv", rows), ("cd_pairs_andean.csv", pairs)):
        with open(OUT / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    with open(OUT / "cd_checks.txt", "w", encoding="utf-8") as f:
        f.write(f"M1: max |b1, b2 (A) - A_pais.csv| = {maxdiff:.3e}\n")
    print("max diff vs A_pais", maxdiff)


if __name__ == "__main__":
    main()
