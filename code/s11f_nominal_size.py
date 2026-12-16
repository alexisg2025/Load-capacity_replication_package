"""Size of the country-level Lind-Mehlum test with the nominal value 1.645 at the persistence of each
economy (Section 4.6); the size reported is the larger of D1 and D2.

Usage: python s11f_nominal_size.py <package_root>
Output: results/audit/nominal_size.csv
"""
import os, sys
import pandas as pd
root = sys.argv[1]
T = os.path.join(root, "results")
d = pd.read_csv(os.path.join(T, "country_cv", "country_cv_size_power.csv"))
d = d[d.conjunto == "E"]
de = pd.read_csv(os.path.join(T, "audit", "min_detectable_depth.csv"))
rows = []
for r in de.itertuples():
    rho = round(round(r.rho_tilde / 0.05) * 0.05, 2)
    x = d[(d.iso3 == r.iso3) & (d.rho.round(2) == rho)]
    by_d = (x.tamano_cond_1645 * x.n_zona).groupby(x.D).sum() / x.groupby("D").n_zona.sum()
    rows.append(dict(iso3=r.iso3, rho_tilde=r.rho_tilde, rho_celda=rho, tamano_1645_D1=by_d.get(1), tamano_1645_D2=by_d.get(2), tamano_1645=by_d.max()))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(T, "audit", "nominal_size.csv"), index=False)
print(f"tamano con 1,645 en rho_tilde: {out.tamano_1645.min():.3f}-{out.tamano_1645.max():.3f}")
