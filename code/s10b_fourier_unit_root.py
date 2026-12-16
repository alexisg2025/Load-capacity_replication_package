"""Order of integration of ln y and of the control allowing for smooth breaks (Table A11): Fourier
ADF (Enders and Lee, 2012) and Fourier KPSS (Becker et al., 2006) with finite-sample critical values
(n = 64, 20,000 replications); KPSS with a fixed Bartlett lag floor(4(n/100)^(2/9)) = 3.

Usage: python s10b_fourier_unit_root.py <package_root>
"""
import csv, math, sys, warnings
from pathlib import Path
import numpy as np
from arch.unitroot import ADF, KPSS

warnings.filterwarnings("ignore")
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
EXT = ROOT / "data/derived/estimation_extract.csv"
OUT = ROOT / "results/robustness"
PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
N = 64
KS = (1, 2, 3, 4, 5)
MAXLAG = int(math.floor(12 * (N / 100) ** 0.25))
NWLAG = int(math.floor(4 * (N / 100) ** (2 / 9)))


def fourier(n, k):
    t = np.arange(1, n + 1, dtype=float)
    return np.column_stack([np.sin(2 * np.pi * k * t / n), np.cos(2 * np.pi * k * t / n)])


def ols(Y, X):
    b, *_ = np.linalg.lstsq(X, Y, rcond=None)
    e = Y - X @ b
    return b, e


def fadf_reg(y, k, p):
    n = len(y)
    dy = np.diff(y)
    F = fourier(n, k)
    t = np.arange(1, n + 1, dtype=float)
    rows = range(p + 1, n)
    Y = np.array([dy[i - 1] for i in rows])
    X = np.array([[1.0, t[i], F[i, 0], F[i, 1], y[i - 1]] + [dy[i - 1 - j] for j in range(1, p + 1)] for i in rows])
    b, e = ols(Y, X)
    s2 = e @ e / (len(Y) - X.shape[1])
    XtXi = np.linalg.pinv(X.T @ X)
    tstat = b[4] / math.sqrt(s2 * XtXi[4, 4])
    Xr = np.delete(X, [2, 3], axis=1)
    _, er = ols(Y, Xr)
    Fst = ((er @ er - e @ e) / 2) / (e @ e / (len(Y) - X.shape[1]))
    nobs = len(Y)
    aic = nobs * math.log(e @ e / nobs) + 2 * X.shape[1]
    return tstat, Fst, e @ e, aic


def fadf(y, k, p=None):
    if p is None:
        aics = []
        for q in range(MAXLAG + 1):
            n = len(y)
            dy = np.diff(y)
            F = fourier(n, k)
            t = np.arange(1, n + 1, dtype=float)
            rows = range(MAXLAG + 1, n)
            Y = np.array([dy[i - 1] for i in rows])
            X = np.array([[1.0, t[i], F[i, 0], F[i, 1], y[i - 1]] + [dy[i - 1 - j] for j in range(1, q + 1)] for i in rows])
            _, e = ols(Y, X)
            aics.append(len(Y) * math.log(e @ e / len(Y)) + 2 * X.shape[1])
        p = int(np.argmin(aics))
    ts, Fs, ssr, _ = fadf_reg(y, k, p)
    return ts, Fs, ssr, p


def fkpss(y, k):
    n = len(y)
    t = np.arange(1, n + 1, dtype=float)
    X = np.column_stack([np.ones(n), t, fourier(n, k)])
    _, e = ols(y, X)
    L = NWLAG
    g0 = e @ e / n
    lrv = g0 + 2 * sum((1 - j / (L + 1)) * (e[j:] @ e[:-j]) / n for j in range(1, L + 1))
    S = np.cumsum(e)
    return float(S @ S / (n ** 2 * lrv)), float(e @ e), L


def sim_cv(R=20000, seed=20261123):
    rng = np.random.default_rng(seed)
    cv = {}
    for k in KS:
        ta, fa, ka = [], [], []
        for _ in range(R):
            rw = np.cumsum(rng.standard_normal(N))
            ts, Fs, _, _ = fadf(rw, k, p=0)
            ta.append(ts); fa.append(Fs)
            ka.append(fkpss(rng.standard_normal(N), k)[0])
        cv[k] = dict(fadf_cv5=float(np.quantile(ta, 0.05)), F_cv95=float(np.quantile(fa, 0.95)),
                     fkpss_cv95=float(np.quantile(ka, 0.95)))
    return cv


def load():
    d = {c: {} for c in PANEL}
    with open(EXT, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            d[r["iso3"]][int(r["anio"])] = (float(r["ln_y_ppa2021"]), float(r["v2x_pubcorr"]))
    return {c: (np.array([d[c][t][0] for t in range(1960, 2024)]), np.array([d[c][t][1] for t in range(1960, 2024)])) for c in PANEL}


def main():
    S = load()
    cv = sim_cv()
    p1 = {r["iso3"]: r for r in csv.DictReader(open(ROOT / "results/estimation/income_diagnostics.csv", encoding="utf-8"))}
    rows = []
    for c in PANEL:
        for var, y in (("ln_y", S[c][0]), ("v2x_pubcorr", S[c][1])):
            nota = ""
            if var == "ln_y":
                adf_rej = p1[c]["adf_rechaza_5"] == "True"
                kpss_rej = p1[c]["kpss_rechaza_5"] == "True"
                adf_p, kpss_p = float(p1[c]["adf_p"]), float(p1[c]["kpss_p"])
            else:
                ml, adf_p, nota = MAXLAG, np.nan, ""
                while ml >= 0:
                    try:
                        adf_p = float(ADF(y, trend="ct", method="aic", max_lags=ml).pvalue)
                        break
                    except Exception:
                        ml -= 1
                if ml < MAXLAG:
                    nota = f"ADF con max_lags={ml} (serie localmente constante)"
                try:
                    kpss_p = float(KPSS(y, trend="ct").pvalue)
                except Exception:
                    kpss_p = np.nan
                    nota += "; KPSS no calculable con ancho automatico"
                adf_rej, kpss_rej = adf_p < 0.05, kpss_p < 0.05
            fa = {k: fadf(y, k) for k in KS}
            ka = min(KS, key=lambda k: fa[k][2])
            ts, Fs, _, p = fa[ka]
            fk = {k: fkpss(y, k) for k in KS}
            kk = min(KS, key=lambda k: fk[k][1])
            ks_stat = fk[kk][0]
            fadf_rej = ts < cv[ka]["fadf_cv5"]
            fkpss_rej = ks_stat > cv[kk]["fkpss_cv95"]
            flag = adf_rej and fadf_rej and (not kpss_rej) and (not fkpss_rej)
            rows.append(dict(iso3=c, variable=var, adf_p=adf_p, adf_rechaza=adf_rej, kpss_p=kpss_p, kpss_rechaza=kpss_rej,
                             fadf_k=ka, fadf_lags=p, fadf_t=ts, fadf_cv5=cv[ka]["fadf_cv5"], fadf_rechaza=fadf_rej,
                             fourier_F=Fs, fourier_F_cv95=cv[ka]["F_cv95"], fourier_significativo=Fs > cv[ka]["F_cv95"],
                             fkpss_k=kk, fkpss_stat=ks_stat, fkpss_cv95=cv[kk]["fkpss_cv95"], fkpss_rechaza=fkpss_rej,
                             senal_estacionariedad_tendencia=flag, nota=nota))
    with open(OUT / "fourier_unit_root.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(OUT / "fourier_critical_values.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["k", "fadf_cv5", "F_cv95", "fkpss_cv95"])
        for k in KS:
            w.writerow([k, cv[k]["fadf_cv5"], cv[k]["F_cv95"], cv[k]["fkpss_cv95"]])


if __name__ == "__main__":
    main()
