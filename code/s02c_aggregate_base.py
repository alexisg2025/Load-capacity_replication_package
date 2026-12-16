"""Aggregation of the cells of the base Monte Carlo design into tables (base_power.csv and others).

Usage: python s02c_aggregate_base.py <cells_dir> <out_dir>
"""
import csv
import glob
import json
import math
import os
import sys

CORE = ["BOL", "COL", "ECU", "PER", "CHL", "MEX"]
PARAMS = ["id", "block", "T", "rho1", "rho2", "rho3", "curve", "d", "kz", "phi", "det", "unbal",
          "step_size", "reps"]


def load(cdir):
    cells = []
    for fn in sorted(glob.glob(os.path.join(cdir, "cell_*.json"))):
        r = json.load(open(fn))
        vals = {}
        for m in r["mean"]:
            vals[(m["group"], m["metric"])] = m["value"]
        for m in r["median"]:
            vals[(m["group"], "med_" + m["metric"])] = m["value"]
        keys = {k[1] for k in vals if k[0] in CORE}
        for k in keys:
            v = [vals[(c, k)] for c in CORE if (c, k) in vals]
            if len(v) == len(CORE) and (("CORE6", k) not in vals):
                vals[("CORE6", k)] = sum(v) / len(v)
        for g in {k[0] for k in vals}:
            for b in ("", "sc1_", "sc2_", "qsA_", "baNW_", "ols_", "arch_fm_", "arch_ccr_"):
                for p in ("b1", "b2"):
                    k = (g, f"{b}mse_{p}")
                    if k in vals:
                        vals[(g, f"{b}rmse_{p}")] = math.sqrt(vals[k])
            for k in [kk for kk in list(vals) if kk[0] == g and kk[1].startswith("gamma") and kk[1].endswith("_mse")]:
                vals[(g, k[1].replace("_mse", "_rmse"))] = math.sqrt(vals[k])
        c = r["cell"]
        c.setdefault("kz", 0)
        c.setdefault("det", "ct")
        cells.append((c, vals, r["seconds"]))
    return cells


def table(cells, out, blocks, groups, metrics):
    rows = []
    for c, vals, _ in cells:
        if c.get("block", "A2") not in blocks:
            continue
        row = {p: c.get(p, "") for p in PARAMS}
        for g in groups:
            for m in metrics:
                v = vals.get((g, m))
                if v is not None:
                    row[f"{g}:{m}"] = round(v, 4)
        rows.append(row)
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main(cdir, odir):
    cells = load(cdir)
    os.makedirs(odir, exist_ok=True)
    with open(os.path.join(odir, "resumen_largo.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(PARAMS + ["group", "metric", "value"])
        for c, vals, _ in cells:
            for (g, m), v in sorted(vals.items()):
                w.writerow([c.get(p, "") for p in PARAMS] + [g, m, round(v, 6)])
    unit = ["lm_rej", "lm_rej_tdf", "lm_rej_10", "t_lo_size", "tp_inside", "fie_cover", "delta_cover",
            "fie_bounded", "fie_tworays", "fie_realline", "med_fie_len", "med_delta_len", "bias_b1",
            "bias_b2", "rmse_b1", "rmse_b2", "med_tp_err", "med_tp_abserr", "ct_rej", "pu_rej", "ct_pu_coint"]
    blk = ["std_W_rej", "rob_W_rej", "std_V_pd", "rob_V_pd", "std_lm_rej", "rob_lm_rej", "std_fie_cover",
           "rob_fie_cover", "std_fie_bounded", "rob_fie_bounded"]
    bgroups = ["CAN", "CAN6", "ALL21", "CAN-CHL", "CAN-MEX"]
    T = lambda n: os.path.join(odir, n)
    table(cells, T("tab_A1_tamano_LM.csv"), {"A1"}, ["CORE6", "ALL21"] + CORE, unit)
    table(cells, T("tab_A1_bloques.csv"), {"A1"}, bgroups, blk)
    table(cells, T("base_power.csv"), {"A2"}, ["CORE6", "ALL21"] + CORE, unit)
    table(cells, T("tab_A2_bloques.csv"), {"A2"}, bgroups, blk)
    table(cells, T("tab_A3_curvas.csv"), {"A3"}, ["CORE6", "ALL21"], unit)
    table(cells, T("tab_A3_bloques.csv"), {"A3"}, bgroups,
          blk + ["med_mean_tp_all_err", "med_median_tp_all_err", "med_mean_tp_sig_err", "med_tpbar_err",
                 "share_sig", "med_true_tpbar_minus_mean_true_tp"])
    est = []
    for p in ("", "ols_", "arch_fm_", "arch_ccr_", "qsA_", "baNW_"):
        est += [p + m for m in ("bias_b1", "bias_b2", "rmse_b1", "rmse_b2", "med_tp_abserr", "lm_rej",
                                "fie_cover", "delta_cover", "ct_rej", "fie_bounded")]
    table(cells, T("tab_A4_estimadores.csv"), {"A4"}, ["CORE6"], est)
    table(cells, T("tab_A5_SD1.csv"), {"A5"}, ["CORE6", "ALL21"], unit)
    table(cells, T("tab_A5_bloques.csv"), {"A5"}, bgroups, blk)
    table(cells, T("tab_A6_nobal.csv"), {"A6"}, bgroups, blk)
    ctl = []
    for p in ("", "sc1_", "sc2_"):
        ctl += [p + m for m in ("lm_rej", "lm_rej_10", "fie_cover", "bias_b2", "rmse_b2", "med_tp_abserr")]
    ctl += ["gamma0_bias", "gamma0_rmse", "gamma0_t_rej", "gamma1_bias", "gamma1_t_rej", "sc1_gamma0_bias",
            "sc1_gamma0_t_rej", "sc1_gamma1_bias", "sc1_gamma1_t_rej", "ct_rej", "pu_rej", "sc1_ct_rej"]
    table(cells, T("tab_B_controles.csv"), {"B"}, ["CORE6", "ALL21"], ctl)
    table(cells, T("tab_B_bloques.csv"), {"B"}, bgroups, blk)
    table(cells, T("tab_C_espuria.csv"), {"C"}, ["CORE6", "ALL21"], ["ct_rej", "pu_rej", "ct_pu_coint", "lm_rej",
                                                                    "sc1_ct_rej"])
    table(cells, T("tab_D_escalon.csv"), {"D"}, ["CORE6", "ALL21"], unit)
    secs = sum(s for _, _, s in cells)
    fails = [vals.get(("ALL21", "rep_fail_share"), 0) for _, vals, _ in cells]
    print("cells", len(cells), "CPU hours", round(secs / 3600, 2), "max fail share", max(fails) if fails else None)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
