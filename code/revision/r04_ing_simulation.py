"""Revision stage R04 (ficha F-ING): size-corrected Lind-Mehlum critical values for the curve in total income
X = ln Y = ln y + ln P.  The data generating process of the package is kept unchanged for income per capita,
the control and the equilibrium error; the observed path of ln P (population of the income denominator) is
added to the simulated ln y, so that the simulated regressor reproduces the process of X.  Zones (s03) and
country critical values (s05) are re-run with the same grids and seeds.

Usage:  python r04_ing_simulation.py <package_root> <alt_root> <work_dir> <step: prep|zones|cv> [n_processes]
"""
import csv, json, math, os, shutil, sys
from pathlib import Path
import numpy as np

ROOT, ALT, WORK, STEP = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), sys.argv[4]
NPROC = int(sys.argv[5]) if len(sys.argv) > 5 else 2
sys.path.insert(0, str(ROOT / "code"))
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
CAL_ING = ALT / "results/calibration/calibration.json"


def prep():
    if ALT.exists():
        shutil.rmtree(ALT)
    shutil.copytree(ROOT / "results", ALT / "results")
    (ALT / "data/derived").mkdir(parents=True)
    os.symlink(ROOT / "code", ALT / "code")
    rows = {(r["iso3"], int(r["anio"])): r for r in csv.DictReader(open(ROOT / "data/lcf_lac_panel.csv", encoding="utf-8"))}
    lnP = {c: np.array([math.log(float(rows[(c, t)]["pop_ingreso"])) for t in range(1960, 2024)]) for c in PANEL}
    cal = json.load(open(ROOT / "results/calibration/calibration.json"))
    assert cal["panel"] == PANEL
    cal["x0"] = [float(cal["x0"][i] + lnP[c][0]) for i, c in enumerate(PANEL)]
    cal["lp_path"] = [[float(v) for v in lnP[c] - lnP[c][0]] for c in PANEL]
    cal["note_ing"] = "x0 and lp_path: total income X = ln y + ln P (population of the income denominator), 1960-2023"
    json.dump(cal, open(CAL_ING, "w"))
    # estimation and components extracts with X in place of ln y
    for name in ["estimation_extract.csv", "components_extract.csv"]:
        src = list(csv.DictReader(open(ROOT / "data/derived" / name, encoding="utf-8")))
        for r in src:
            t = int(r["anio"])
            r["ln_y_ppa2021"] = repr(float(float(r["ln_y_ppa2021"]) + lnP[r["iso3"]][t - 1960]))
        with open(ALT / "data/derived" / name, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(src[0]), lineterminator="\n"); w.writeheader(); w.writerows(src)
    print("prepared", ALT)


def patch():
    cal = json.load(open(CAL_ING))
    LP = np.array(cal["lp_path"]).T            # (T + 1, N)
    import dgp_control_resampled as D
    import s03a_sim_zones as Z
    import s05a_sim_country_cv as V

    class DGPIncomeTotal(D.DGPControlResampled):
        def draw(self, rng):
            x, z, u = super().draw(rng)
            return x + LP, z, u

    Z.DGPControlResampled = DGPIncomeTotal
    V.DGPControlResampled = DGPIncomeTotal
    return Z, V


def run_pool(worker, todo):
    from multiprocessing import Pool
    with Pool(NPROC) as p:
        for cid, sec in p.imap_unordered(worker, todo):
            print(cid, round(sec, 1), flush=True)


if __name__ == "__main__":
    if STEP == "prep":
        prep()
    elif STEP == "zones":
        Z, _ = patch()
        grid = json.load(open(ROOT / "code/grid_zones.json"))
        out = WORK / "zones"; out.mkdir(parents=True, exist_ok=True)
        run_pool(Z.worker, [(c, str(CAL_ING), str(out)) for c in grid])
    elif STEP == "cv":
        _, V = patch()
        grid = json.load(open(ROOT / "code/grid_country_cv.json"))
        out = WORK / "country_cv"; out.mkdir(parents=True, exist_ok=True)
        for ch in grid:                                   # set E is the set E of the zones (same seeds)
            src = WORK / "zones" / (ch["id"] + ".npz")
            if ch["set"] == "E" and src.exists() and not (out / src.name).exists():
                shutil.copy(src, out / src.name)
        run_pool(V.worker, [(c, str(CAL_ING), str(out)) for c in grid if c["set"] in ("E", "C", "R")])
