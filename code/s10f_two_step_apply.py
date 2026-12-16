"""Two-step critical value applied to specification (4) at the observed rho_hat (Table A10).

Usage: python s10f_two_step_apply.py <package_root> <country_cv_chunks> <high_persistence_chunks> <out_dir>
"""
import csv, os, sys
import numpy as np
ROOT, CL, CX, OUT = sys.argv[1:5]
sys.argv = [sys.argv[0], ROOT, CL, CX, os.path.join(OUT, "_tmp_two_step")]
import importlib.util
spec = importlib.util.spec_from_file_location("a2b", os.path.join(ROOT, "code/s10e_two_step_cv.py"))
B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
summ = {r["iso3"]: r for r in csv.DictReader(open(os.path.join(OUT, "two_step_cv.csv")))}
rows = []
for r in csv.DictReader(open(os.path.join(ROOT, "results/estimation/A_pais.csv"))):
    if r["espec"] != "A":
        continue
    c = r["iso3"]; i = B.PANEL.index(c)
    cc, up, empty = B.cB(np.array([float(r["rho_hat"])]), i)
    m = B.cs_mask(np.array([float(r["rho_hat"])]), i)[0]
    cs = [B.RHOS[k] for k in np.nonzero(m)[0]]
    tl, th = float(r["t_s_xmin"]), float(r["t_s_xmax"])
    rows.append(dict(iso3=c, rho_hat=float(r["rho_hat"]), cs_min=min(cs) if cs else "", cs_max=max(cs) if cs else "",
                     c_B=float(cc[0]), c_iZ_A=float(r["c_iZ"]), t_xmin=tl, t_xmax=th,
                     rechaza_c_B=bool(tl < -cc[0] and th > cc[0]), rechaza_c_iZ=r["lm_rechaza_ciZ"],
                     V1_A2=summ[c]["V1"], forma_A=("U" if float(r["b2"]) > 0 else "sin minimo"),
                     giro_dentro=r["giro_dentro"]))
with open(os.path.join(OUT, "two_step_application.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("hecho")
