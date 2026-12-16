"""Country summary of Table 2 ("vertex in range" means a convex curve with its minimum inside the
observed income range): confirmatory columns from specification (4) and flexible-layer columns
(Fieller set at c_iZ, curvature with a quadratic trend, size-corrected C_T, minimum detectable depth,
estimated depth and the vertex of the direct regression), for the 21 economies and the units
outside the balanced panel (Jamaica, El Salvador, Venezuela with WDI and with Maddison income).

Usage:  python s11g_country_summary.py <package_root>
Output: results/audit/country_summary.csv
"""
import csv
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
RES = os.path.join(ROOT, "results")
ORDER = ["BOL", "COL", "ECU", "PER", "CHL", "MEX", "ARG", "BRA", "BRB", "CRI", "DOM", "GTM", "GUY", "HND",
         "HTI", "NIC", "PAN", "PRY", "SUR", "TTO", "URY"]
EXTRA = ["JAM", "SLV", "VEN", "VEN_MPD"]
COLS = ["iso3", "T", "b2", "inside", "t_lo", "t_hi", "zone", "c", "rej_c", "rej_1645", "p_corr", "fieller_c",
        "b2_T2", "inside_T2", "CT_rej_corr", "delta50", "d_hat", "dir_inside"]


def read(*p):
    with open(os.path.join(RES, *p), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def by_iso(rows, **filt):
    return {r["iso3"]: r for r in rows if all(r[k] == v for k, v in filt.items())}


def convex_inside(b2, inside):
    return str(float(b2) > 0 and inside == "True")


def main():
    A = by_iso(read("estimation", "A_pais.csv"), espec="A")
    mul = by_iso(read("audit", "multiplicity.csv"))
    fic = by_iso(read("audit", "fieller_coverage.csv"))
    t2 = by_iso(read("robustness", "t2_aplicacion.csv"))
    ct = by_iso(read("audit", "ct_size_power.csv"))
    dep = by_iso(read("audit", "min_detectable_depth.csv"))
    dr = by_iso(read("audit", "direct_regression.csv"))
    rows = []
    for c in ORDER:
        a = A[c]
        rows.append(dict(iso3=c, T=a["T"], b2=a["b2"], inside=convex_inside(a["b2"], a["giro_dentro"]), t_lo=a["t_s_xmin"],
                         t_hi=a["t_s_xmax"], zone=a["zona_lm"], c=a["c_iZ"], rej_c=a["lm_rechaza_ciZ"],
                         rej_1645=a["lm_rechaza_1645"], p_corr=mul[c]["p_corregido"],
                         fieller_c=fic[c]["fieller_ciZ_tipo"], b2_T2=t2[c]["b2"], inside_T2=convex_inside(t2[c]["b2"], t2[c]["giro_dentro"]),
                         CT_rej_corr=ct[c]["rechaza_corregido"], delta50=dep[c]["delta50_rho_tilde"],
                         d_hat=dep[c]["d_hat_C9"], dir_inside=convex_inside(dr[c]["b2"], dr[c]["giro_dentro"])))
    for u in EXTRA:
        a = read("audit", f"unit_{u}.csv")[0]
        b = read("audit", f"t2_unit_{u}.csv")[0]
        rows.append(dict(iso3=u, T=a["T"], b2=a["b2"], inside=convex_inside(a["b2"], a["giro_dentro"]), t_lo=a["t_xmin"], t_hi=a["t_xmax"],
                         zone=a["zona"], c=a["c_iZ"], rej_c=a["rechaza_ciZ"], rej_1645=a["rechaza_1645"], p_corr="",
                         fieller_c=a["fieller_ciZ"], b2_T2=b["b2"], inside_T2=convex_inside(b["b2"], b["giro_dentro"]),
                         CT_rej_corr=a["C_T_rechaza_corregido"], delta50=a["delta50_rho_tilde"], d_hat=a["d_hat"],
                         dir_inside=""))
    out = os.path.join(RES, "audit", "country_summary.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"country_summary.csv: {len(rows)} rows")


if __name__ == "__main__":
    main()
