"""Base Monte Carlo design: size and power of the Lind-Mehlum test, Fieller sets, C_T and P_u under
the calibrated income process.  Each cell has its own seed (SeedSequence(20261110, spawn_key=(k,)))
and is written to <out_dir>/cell_<id>.json, so runs can be resumed.

Usage:  python s02b_sim_base.py <grid.json> <out_dir> [n_processes]
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from scipy import stats

import dgp_income as D
import fmols as g

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
CAL = os.path.join(ROOT, "..", "results", "sim_base", "income_calibration.csv")
X0 = os.path.join(ROOT, "..", "results", "sim_base", "income_x0.json")
Z05, Z10, Z95 = stats.norm.ppf(0.95), stats.norm.ppf(0.90), stats.norm.ppf(0.975)
CORE = [D.PANEL.index(c) for c in D.CORE]
UNBAL = [D.PANEL.index("BRB"), D.PANEL.index("TTO")]
BLOCKS = {"CAN": g.block_weights(D.BLOCK, "CAN"),
          "CAN6": np.where(np.isin(D.BLOCK, ["CAN", "CHL", "MEX"]), 1 / 6, 0.0),
          "ALL21": np.full(21, 1 / 21),
          "CAN-CHL": g.block_weights(D.BLOCK, "CAN", "CHL"),
          "CAN-MEX": g.block_weights(D.BLOCK, "CAN", "MEX")}


class Acc:

    def __init__(self):
        self.s, self.n = {}, {}

    def add(self, grp, key, val):
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return
        k = (grp, key)
        self.s[k] = self.s.get(k, 0.0) + float(val)
        self.n[k] = self.n.get(k, 0) + 1

    def out(self):
        return [dict(group=k[0], metric=k[1], value=self.s[k] / self.n[k], n=self.n[k]) for k in self.s]


class Med:
    def __init__(self):
        self.v = {}

    def add(self, grp, key, val):
        if val is not None and math.isfinite(val):
            self.v.setdefault((grp, key), []).append(float(val))

    def out(self):
        return [dict(group=k[0], metric=k[1], value=float(np.median(v)), n=len(v)) for k, v in self.v.items()]


def fieller_cover(kind, lo, hi, tv):
    if kind == "bounded":
        return lo <= tv <= hi
    if kind == "two_rays":
        return tv <= lo or tv >= hi
    return kind == "real_line"


def unit_metrics(acc, med, grp, r, b1, b2, tv, cell, tag):
    th, V = r["theta"], r["V"]
    xlo, xhi = r["x"].min(), r["x"].max()
    acc.add(grp, f"{tag}bias_b1", th[0] - b1)
    acc.add(grp, f"{tag}bias_b2", th[1] - b2)
    acc.add(grp, f"{tag}mse_b1", (th[0] - b1) ** 2)
    acc.add(grp, f"{tag}mse_b2", (th[1] - b2) ** 2)
    rep = g.turning_point_report(th, V, xlo, xhi, 0.05)
    acc.add(grp, f"{tag}lm_rej", rep["reject"])
    k = r["Zt"].shape[1] + r["D"].shape[1]
    ct_ = stats.t.ppf(0.95, r["T"] - k)
    acc.add(grp, f"{tag}lm_rej_tdf", rep["stat"] > ct_)
    acc.add(grp, f"{tag}lm_rej_10", rep["stat"] > Z10)
    acc.add(grp, f"{tag}tp_inside", rep["inside"])
    acc.add(grp, f"{tag}fie_bounded", rep["fieller_kind"] == "bounded")
    acc.add(grp, f"{tag}fie_tworays", rep["fieller_kind"] == "two_rays")
    acc.add(grp, f"{tag}fie_realline", rep["fieller_kind"] == "real_line")
    if math.isfinite(tv):
        acc.add(grp, f"{tag}fie_cover", fieller_cover(rep["fieller_kind"], rep["fieller_lo"], rep["fieller_hi"], tv))
        se = rep["tp_se_delta"]
        acc.add(grp, f"{tag}delta_cover", abs(rep["tp"] - tv) <= Z05 * se)
        med.add(grp, f"{tag}tp_err", rep["tp"] - tv)
        med.add(grp, f"{tag}tp_abserr", abs(rep["tp"] - tv))
        med.add(grp, f"{tag}delta_len", 2 * Z05 * se)
        if rep["fieller_kind"] == "bounded":
            med.add(grp, f"{tag}fie_len", rep["fieller_hi"] - rep["fieller_lo"])
    s_true_lo = b1 + 2 * b2 * xlo
    acc.add(grp, f"{tag}t_lo_size", abs((rep["s_lo"] - s_true_lo) / rep["se_lo"]) > Z95)
    return rep


def run_cell(cell):
    t0 = time.time()
    ss = np.random.SeedSequence(20261110, spawn_key=(cell["id"],))
    rng = np.random.default_rng(ss)
    T = cell["T"]
    mu, sd = D.calibration_arrays(CAL, T)
    x0 = np.array(json.load(open(X0))["T33" if T <= 40 else "T63"])
    mid, R = D.design_range(T, mu, sd, x0, np.random.default_rng(7 + T), 4000)
    het = None
    if cell["curve"] == "v":
        hr = np.random.default_rng(99)
        het = (mid + R * hr.uniform(-0.25, 0.25, 21), cell["d"] * hr.uniform(0.5, 1.5, 21))
    G = D.DGP(T, mu, sd, x0, mid, R, cell["rho1"], cell["rho2"], cell["rho3"], cell["curve"],
              cell["d"], cell.get("kz", 0), cell.get("phi", 1.0), 1.0,
              cell.get("step_pos"), cell.get("step_size", 0.0), het)
    acc, med = Acc(), Med()
    det = cell.get("det", "ct")
    steps = (cell["step_pos"],) if cell.get("est_step") else ()
    kz = cell.get("kz", 0)
    extras = cell.get("extras", False)
    def one_rep():
        y, x, z, b1, b2 = G.draw(rng)
        tv = np.where(b2 != 0, -b1 / (2 * np.where(b2 != 0, b2, 1)), np.nan)
        units = []
        for i in range(21):
            zi = z[:, i, :] if kz else None
            if cell.get("unbal") and i in UNBAL:
                r = g.fm_unit(y[5:, i], x[5:, i], None if zi is None else zi[5:], None, 2, det,
                              steps, years=np.arange(6, T + 1))
            else:
                r = g.fm_unit(y[:, i], x[:, i], zi, None, 2, det, steps)
            units.append(r)
            grps = ["ALL21"] + ([D.PANEL[i]] if i in CORE else [])
            ct = g.ct_stat(r)
            pu = g.pu_stat(r)
            mreg = 1 + kz
            for grp in grps:
                unit_metrics(acc, med, grp, r, b1[i], b2[i], tv[i], cell, "")
                acc.add(grp, "ct_rej", ct > g.CT_CV[(det, mreg)][0.95])
                acc.add(grp, "pu_rej", pu > g.PU_CV[(det, mreg)][0.95])
                acc.add(grp, "ct_pu_coint", (ct <= g.CT_CV[(det, mreg)][0.95]) and (pu > g.PU_CV[(det, mreg)][0.95]))
                if kz:
                    for k in range(kz):
                        se = math.sqrt(r["V"][2 + k, 2 + k])
                        acc.add(grp, f"gamma{k}_bias", r["theta"][2 + k] - 1.0)
                        acc.add(grp, f"gamma{k}_mse", (r["theta"][2 + k] - 1.0) ** 2)
                        acc.add(grp, f"gamma{k}_t_rej", abs(r["theta"][2 + k] - 1.0) / se > Z95)
            if kz:
                r1 = g.fm_unit(y[:, i], x[:, i], None, zi, 2, det, steps)
                r2 = g.fm_unit(y[:, i], x[:, i], None, None, 2, det, steps)
                for grp in grps:
                    unit_metrics(acc, med, grp, r1, b1[i], b2[i], tv[i], cell, "sc1_")
                    unit_metrics(acc, med, grp, r2, b1[i], b2[i], tv[i], cell, "sc2_")
                    acc.add(grp, "sc1_ct_rej", g.ct_stat(r1) > g.CT_CV[(det, 1)][0.95])
                    for k in range(kz):
                        se = math.sqrt(r1["V"][2 + k, 2 + k])
                        acc.add(grp, f"sc1_gamma{k}_bias", r1["theta"][2 + k] - 1.0)
                        acc.add(grp, f"sc1_gamma{k}_t_rej", abs(r1["theta"][2 + k] - 1.0) / se > Z95)
            if extras and i in CORE:
                grp = D.PANEL[i]
                for kern, rule, tag in (("qs", "andrews", "qsA_"), ("bartlett", "nw", "baNW_")):
                    ra = g.fm_unit(y[:, i], x[:, i], z[:, i, :] if kz else None, None, 2, det, steps, kern, rule)
                    for gg in (grp, "CORE6"):
                        unit_metrics(acc, med, gg, ra, b1[i], b2[i], tv[i], cell, tag)
                        acc.add(gg, f"{tag}ct_rej", g.ct_stat(ra) > g.CT_CV[(det, 1 + kz)][0.95])
                for gg in (grp, "CORE6"):
                    th_o = r["theta_ols"]
                    acc.add(gg, "ols_bias_b1", th_o[0] - b1[i])
                    acc.add(gg, "ols_bias_b2", th_o[1] - b2[i])
                    acc.add(gg, "ols_mse_b1", (th_o[0] - b1[i]) ** 2)
                    acc.add(gg, "ols_mse_b2", (th_o[1] - b2[i]) ** 2)
                    if math.isfinite(tv[i]):
                        med.add(gg, "ols_tp_abserr", abs(-th_o[0] / (2 * th_o[1]) - tv[i]))
                for name, cls in (("arch_fm_", "FullyModifiedOLS"), ("arch_ccr_", "CanonicalCointegratingReg")):
                    try:
                        from arch.unitroot import cointegration as ac
                        xx = np.column_stack([x[1:, i], x[1:, i] ** 2] + ([z[1:, i, :]] if kz else []))
                        mod = getattr(ac, cls)(y[1:, i], xx, trend=det)
                        res = mod.fit(kernel="bartlett")
                        pa = np.asarray(res.params)[:2]
                        cv = np.asarray(res.cov)[:2, :2]
                        fake = dict(theta=pa, V=cv, x=x[1:, i], Zt=np.zeros((1, 2 + kz)), D=np.zeros((1, 2 if det == "ct" else 1)), T=T)
                        for gg in (grp, "CORE6"):
                            unit_metrics(acc, med, gg, fake, b1[i], b2[i], tv[i], cell, name)
                    except Exception:
                        for gg in (grp, "CORE6"):
                            acc.add(gg, f"{name}fail", 1.0)
        for bname, w in BLOCKS.items():
            btrue = np.array([w @ b1, w @ b2])
            for rob in (False, True):
                bb, VV, _ = g.block_estimate(units, w, rob)
                tag = "rob_" if rob else "std_"
                Wst, _ = g.wald(bb[:2], VV[:2, :2], np.eye(2), btrue)
                acc.add(bname, f"{tag}W_rej", Wst > stats.chi2.ppf(0.95, 2))
                ev = np.linalg.eigvalsh(VV[:2, :2])
                acc.add(bname, f"{tag}V_pd", ev.min() > 0)
                if "-" in bname:
                    continue
                act = w != 0
                xlo = min(units[i]["x"].min() for i in np.nonzero(act)[0])
                xhi = max(units[i]["x"].max() for i in np.nonzero(act)[0])
                tvb = -btrue[0] / (2 * btrue[1]) if btrue[1] != 0 else np.nan
                if ev.min() > 0:
                    rep = g.turning_point_report(bb, VV, xlo, xhi, 0.05)
                    acc.add(bname, f"{tag}lm_rej", rep["reject"])
                    if math.isfinite(tvb):
                        acc.add(bname, f"{tag}fie_cover", fieller_cover(rep["fieller_kind"], rep["fieller_lo"], rep["fieller_hi"], tvb))
                        acc.add(bname, f"{tag}fie_bounded", rep["fieller_kind"] == "bounded")
                        if not rob:
                            med.add(bname, "tpbar_err", rep["tp"] - tvb)
                if not rob and math.isfinite(tvb):
                    tps = np.array([-units[i]["theta"][0] / (2 * units[i]["theta"][1]) for i in np.nonzero(act)[0]])
                    sig = np.array([g.lind_mehlum(units[i]["theta"], units[i]["V"], units[i]["x"].min(),
                                                  units[i]["x"].max())["reject"] for i in np.nonzero(act)[0]])
                    med.add(bname, "mean_tp_all_err", float(np.mean(tps)) - tvb)
                    med.add(bname, "median_tp_all_err", float(np.median(tps)) - tvb)
                    if sig.any():
                        med.add(bname, "mean_tp_sig_err", float(np.mean(tps[sig])) - tvb)
                    acc.add(bname, "share_sig", float(sig.mean()))
                    med.add(bname, "true_tpbar_minus_mean_true_tp", tvb - float(np.mean(tv[act])))

    nfail = 0
    for rep_i in range(cell["reps"]):
        try:
            one_rep()
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, FloatingPointError):
            nfail += 1
    acc.add("ALL21", "rep_fail_share", nfail / cell["reps"])
    res = dict(cell=cell, seconds=time.time() - t0, mean=acc.out(), median=med.out())
    return res


def worker(args):
    cell, out_dir = args
    fn = os.path.join(out_dir, f"cell_{cell['id']:04d}.json")
    if os.path.exists(fn):
        return cell["id"], 0.0
    res = run_cell(cell)
    tmp = fn + ".tmp"
    json.dump(res, open(tmp, "w"))
    os.replace(tmp, fn)
    return cell["id"], res["seconds"]


if __name__ == "__main__":
    grid = json.load(open(sys.argv[1]))
    out_dir = sys.argv[2]
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    os.makedirs(out_dir, exist_ok=True)
    todo = [(c, out_dir) for c in grid]
    if nproc == 1:
        for a in todo:
            print(*worker(a), flush=True)
    else:
        from multiprocessing import Pool
        with Pool(nproc) as p:
            for cid, sec in p.imap_unordered(worker, todo):
                print(cid, round(sec, 1), flush=True)
