"""Fully modified OLS (FM-OLS) for cointegrating polynomial regressions (CPR).

Country-level estimation with integrated controls (full FM correction), predetermined stationary
regressors, deterministic steps, block means with standard and cross-sectionally robust
covariances, unbalanced panels, the Lind-Mehlum test, Fieller sets, the delta method, slopes at the
ends of the sample, the residual-based C_T and P_u tests with the critical values of Wagner (2023,
Tables 6 and 7) and the moving-window detector of Knorre, Wagner and Grupe (2021).

Formulas: Wagner and Hong (2016); Hong and Wagner (2008); Wagner (2023); Wagner and Reichold (2023);
Lind and Mehlum (2010); Andrews (1991) and Newey and West (1994) bandwidths; Bartlett and QS kernels.
Conventions: each series has T + 1 observations and the first is used only for first differences;
v_t are the first differences of the integrated regressors, centred in the estimation sample;
Omega = sum of all autocovariances and Delta = sum of the one-sided ones.
"""
import math

import numpy as np
from scipy import stats


def _ar1_params(w):
    rho, s2 = [], []
    for k in range(w.shape[1]):
        a, b = w[:-1, k], w[1:, k]
        den = a @ a
        r = (a @ b) / den if den > 0 else 0.0
        r = min(r, 0.97) if r > 0.97 else r
        rho.append(r)
        s2.append(np.mean((b - r * a) ** 2))
    return np.array(rho), np.array(s2)


def bandwidth(w, kernel="bartlett", rule="andrews"):
    T = w.shape[0]
    if rule == "andrews":
        rho, s2 = _ar1_params(w)
        den = max(np.sum(s2 ** 2 / (1 - rho) ** 4), 1e-15)
        if kernel == "bartlett":
            a1 = np.sum(4 * rho ** 2 * s2 ** 2 / ((1 - rho) ** 6 * (1 + rho) ** 2)) / den
            S = 1.1447 * (a1 * T) ** (1 / 3)
        else:
            a2 = np.sum(4 * rho ** 2 * s2 ** 2 / (1 - rho) ** 8) / den
            S = 1.3221 * (a2 * T) ** (1 / 5)
    elif rule == "nw":
        sd = w.std(axis=0)
        h = (w / np.where(sd > 0, sd, 1.0)).sum(axis=1)
        h = h - h.mean()
        if kernel == "bartlett":
            n = int(4 * (T / 100) ** (2 / 9))
        else:
            n = int(4 * (T / 100) ** (2 / 25))
        n = max(n, 1)
        sig = np.array([h[: T - j] @ h[j:] / T for j in range(n + 1)])
        jj = np.arange(1, n + 1)
        s0 = sig[0] + 2 * sig[1:].sum()
        if kernel == "bartlett":
            s1 = 2 * np.sum(jj * sig[1:])
            S = 1.1447 * ((s1 / s0) ** 2) ** (1 / 3) * T ** (1 / 3)
        else:
            s2_ = 2 * np.sum(jj ** 2 * sig[1:])
            S = 1.3221 * ((s2_ / s0) ** 2) ** (1 / 5) * T ** (1 / 5)
    else:
        raise ValueError(rule)
    if not np.isfinite(S):
        S = T - 1
    return max(int(math.ceil(S)), 1)


def kernel_weights(T, M, kernel="bartlett"):
    j = np.arange(1, T)
    if kernel == "bartlett":
        k = np.where(j < M, 1 - j / M, 0.0)
    elif kernel == "qs":
        x = j / M
        a = 6 * np.pi * x / 5
        k = 25 / (12 * np.pi ** 2 * x ** 2) * (np.sin(a) / a - np.cos(a))
    else:
        raise ValueError(kernel)
    return k


def lrv(w, kernel="bartlett", rule="andrews", M=None):
    w = np.asarray(w, float)
    if w.ndim == 1:
        w = w[:, None]
    T = w.shape[0]
    if M is None:
        M = bandwidth(w, kernel, rule)
    k = kernel_weights(T, M, kernel)
    S = w.T @ w / T
    De = S.copy()
    for j in np.nonzero(k)[0] + 1:
        G = w[:-j].T @ w[j:] / T
        De += k[j - 1] * G
    Om = De + De.T - S
    return Om, De, M


def cross_lrv(a, b, kernel, M):
    T = len(a)
    k = kernel_weights(T, M, kernel)
    out = a @ b / T
    for j in np.nonzero(k)[0] + 1:
        out += k[j - 1] * (a[:-j] @ b[j:] + b[:-j] @ a[j:]) / T
    return out


def det_matrix(T, det="ct", steps=()):
    cols = [np.ones(T)]
    if det == "ct":
        cols.append(np.arange(1, T + 1, dtype=float))
    for s in steps:
        cols.append((np.arange(T) >= s).astype(float))
    return np.column_stack(cols)


def projector(D):
    return np.eye(D.shape[0]) - D @ np.linalg.pinv(D)


def fm_unit(y, x, z=None, w=None, q=2, det="ct", steps=(), kernel="bartlett",
            rule="andrews", M=None, z_fm=True, years=None):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    T = len(y) - 1
    z = None if z is None else np.asarray(z, float).reshape(T + 1, -1)
    w = None if w is None else np.asarray(w, float).reshape(T + 1, -1)
    kz = 0 if z is None else z.shape[1]
    kw = 0 if w is None else w.shape[1]
    xs = x[1:]
    X = np.column_stack([xs ** k for k in range(1, q + 1)] + ([z[1:]] if kz else []))
    D = det_matrix(T, det, steps)
    P = projector(D)
    Xt = P @ X
    Zt = np.column_stack([Xt] + ([P @ w[1:]] if kw else []))
    yt = P @ y[1:]
    A = np.linalg.inv(Zt.T @ Zt)
    th_ols = A @ (Zt.T @ yt)
    u = yt - Zt @ th_ols
    dI = [np.diff(x)[:, None]]
    if kz and z_fm:
        dI.append(np.diff(z, axis=0))
    v = np.column_stack(dI)
    v = v - v.mean(axis=0)
    kv = v.shape[1]
    Om, De, Mu = lrv(np.column_stack([u, v]), kernel, rule, M)
    Ovv, Ovu = Om[1:, 1:], Om[1:, 0]
    a = np.linalg.solve(Ovv, Ovu)
    lam = De[1:, 0] - De[1:, 1:].T @ a
    corr = [lam[0] * k * np.sum(xs ** (k - 1)) for k in range(1, q + 1)]
    if kz:
        corr += list(lam[1:] * T) if z_fm else [0.0] * kz
    if kw:
        Wt = Zt[:, q + kz:]
        Swu = Wt.T @ u / T
        Swv = Wt.T @ v / T
        corr += list(T * (Swu - Swv @ a))
    yplus = y[1:] - v @ a
    ytp = P @ yplus
    th = A @ (Zt.T @ ytp - np.array(corr))
    om_uv = Om[0, 0] - Ovu @ a
    up = ytp - Zt @ th
    p = q + kz
    V = np.zeros((p + kw, p + kw))
    V[:p, :p] = om_uv * A[:p, :p]
    Mw = None
    if kw:
        Wt = Zt[:, p:]
        g = Wt * up[:, None]
        Ow, _, Mw = lrv(g, kernel, rule)
        B = np.linalg.inv(Wt.T @ Wt)
        V[p:, p:] = B @ (T * Ow) @ B
    yrs = np.arange(1, T + 1) if years is None else np.asarray(years)
    return dict(theta=th, V=V, A=A, om_uv=om_uv, a=a, u=u, v=v, up=up, Zt=Zt, T=T,
                q=q, kz=kz, kw=kw, x=xs, M=Mu, Mw=Mw, theta_ols=th_ols, det=det,
                steps=tuple(steps), years=yrs, y=y, xfull=x, z=z, w=w, kernel=kernel,
                rule=rule, D=D, Om=Om, De=De)


def ct_stat(r):
    S = np.cumsum(r["up"])
    return np.sum(S ** 2) / (r["T"] ** 2 * r["om_uv"])


def pu_stat(r, kernel=None, rule=None):
    kernel = kernel or r["kernel"]
    rule = rule or r["rule"]
    T = r["T"]
    cols = [r["y"], r["xfull"]]
    if r["kz"]:
        cols.append(r["z"])
    m = np.column_stack(cols)
    R = np.column_stack([r["D"], m[:-1]])
    E = m[1:] - R @ np.linalg.lstsq(R, m[1:], rcond=None)[0]
    Om, _, _ = lrv(E, kernel, rule)
    ow = Om[0, 0] - Om[0, 1:] @ np.linalg.solve(Om[1:, 1:], Om[1:, 0])
    return ow / (np.sum(r["u"] ** 2) / T ** 2)


CT_CV = {("ct", 1): {0.90: 0.0858, 0.95: 0.1063, 0.975: 0.1280, 0.99: 0.1568},
         ("ct", 2): {0.90: 0.0726, 0.95: 0.0900, 0.975: 0.1080, 0.99: 0.1334},
         ("ct", 3): {0.90: 0.0615, 0.95: 0.0754, 0.975: 0.0905, 0.99: 0.1123},
         ("c", 1): {0.90: 0.2133, 0.95: 0.2927, 0.975: 0.3786, 0.99: 0.5044},
         ("c", 2): {0.90: 0.1479, 0.95: 0.2006, 0.975: 0.2631, 0.99: 0.3586},
         ("c", 3): {0.90: 0.1095, 0.95: 0.1457, 0.975: 0.1906, 0.99: 0.2593}}
PU_CV = {("ct", 1): {0.90: 45.2373, 0.95: 52.9518, 0.975: 60.3206, 0.99: 69.4706},
         ("ct", 2): {0.90: 50.4242, 0.95: 58.6673, 0.975: 66.3847, 0.99: 76.3675},
         ("ct", 3): {0.90: 55.6368, 0.95: 64.2565, 0.975: 72.2536, 0.99: 82.4774},
         ("c", 1): {0.90: 30.9825, 0.95: 37.8748, 0.975: 44.4325, 0.99: 52.9478},
         ("c", 2): {0.90: 37.2768, 0.95: 44.7916, 0.975: 51.8411, 0.99: 60.6054},
         ("c", 3): {0.90: 43.0863, 0.95: 50.9164, 0.975: 58.1100, 0.99: 67.8342}}


def slope(b, V, xv):
    r = np.array([1.0, 2.0 * xv])
    return r @ b[:2], math.sqrt(max(r @ V[:2, :2] @ r, 0.0))


def lind_mehlum(b, V, xlo, xhi, alpha=0.05, shape="U"):
    sl, sel = slope(b, V, xlo)
    sh, seh = slope(b, V, xhi)
    tl, th = sl / sel, sh / seh
    if shape == "U":
        stat = min(-tl, th)
    else:
        stat = min(tl, -th)
    z = stats.norm.ppf(1 - alpha)
    return dict(t_lo=tl, t_hi=th, s_lo=sl, s_hi=sh, se_lo=sel, se_hi=seh, stat=stat,
                p=1 - stats.norm.cdf(stat), reject=stat > z)


def fieller(b, V, level=0.90):
    z = stats.norm.ppf(0.5 + level / 2)
    b1, b2 = b[0], b[1]
    v11, v12, v22 = V[0, 0], V[0, 1], V[1, 1]
    A2 = 4 * (b2 ** 2 - z ** 2 * v22)
    B = 4 * (b1 * b2 - z ** 2 * v12)
    C = b1 ** 2 - z ** 2 * v11
    disc = B ** 2 - 4 * A2 * C
    if abs(A2) < 1e-300:
        return ("two_rays" if B != 0 else "real_line", -C / B if B else -np.inf, -C / B if B else np.inf)
    if A2 > 0:
        if disc < 0:
            return ("empty", np.nan, np.nan)
        s = math.sqrt(disc)
        r1, r2 = (-B - s) / (2 * A2), (-B + s) / (2 * A2)
        return ("bounded", min(r1, r2), max(r1, r2))
    if disc <= 0:
        return ("real_line", -np.inf, np.inf)
    s = math.sqrt(disc)
    r1, r2 = (-B - s) / (2 * A2), (-B + s) / (2 * A2)
    return ("two_rays", min(r1, r2), max(r1, r2))


def delta_tp(b, V):
    tp = -b[0] / (2 * b[1])
    g = np.array([-1 / (2 * b[1]), b[0] / (2 * b[1] ** 2)])
    return tp, math.sqrt(max(g @ V[:2, :2] @ g, 0.0))


def turning_point_report(b, V, xlo, xhi, alpha=0.05):
    tp, se = delta_tp(b, V)
    lm = lind_mehlum(b, V, xlo, xhi, alpha)
    fk, flo, fhi = fieller(b, V, 1 - 2 * alpha)
    return dict(tp=tp, tp_se_delta=se, fieller_kind=fk, fieller_lo=flo, fieller_hi=fhi,
                inside=xlo <= tp <= xhi, **lm)


def block_estimate(units, weights=None, robust=True, kernel=None, rule=None, M=None):
    N = len(units)
    wts = np.full(N, 1.0 / N) if weights is None else np.asarray(weights, float)
    p = units[0]["q"] + units[0]["kz"]
    TH = np.array([r["theta"][:p] for r in units])
    b = wts @ TH
    if not robust:
        V = sum(wi ** 2 * r["V"][:p, :p] for wi, r in zip(wts, units))
        return b, V, TH
    kernel = kernel or units[0]["kernel"]
    rule = rule or units[0]["rule"]
    yrs = [r["years"] for r in units]
    common = yrs[0]
    for yv in yrs[1:]:
        common = np.intersect1d(common, yv)
    if M is None:
        if len(common) >= 10:
            cols = []
            for r in units:
                idx = np.searchsorted(r["years"], common)
                cols.append(r["u"][idx][:, None])
            for r in units:
                idx = np.searchsorted(r["years"], common)
                cols.append(r["v"][idx])
            M = bandwidth(np.column_stack(cols), kernel, rule)
        else:
            M = int(np.median([r["M"] for r in units]))
    E = []
    for r in units:
        Om_i = lrv(np.column_stack([r["u"], r["v"]]), kernel, rule, M)[0]
        E.append(r["u"] - r["v"] @ np.linalg.solve(Om_i[1:, 1:], Om_i[1:, 0]))
    V = np.zeros((p, p))
    act = [i for i in range(N) if wts[i] != 0]
    for i in act:
        Ai = units[i]["A"][:p, :]
        for j in act:
            if j < i:
                continue
            Aj = units[j]["A"][:p, :]
            if units[i]["T"] == units[j]["T"] and np.array_equal(yrs[i], yrs[j]):
                ii = jj = slice(None)
            else:
                ov = np.intersect1d(yrs[i], yrs[j])
                if len(ov) < 3:
                    continue
                ii = np.searchsorted(yrs[i], ov)
                jj = np.searchsorted(yrs[j], ov)
            oij = cross_lrv(E[i][ii], E[j][jj], kernel, M) if i != j else \
                lrv(E[i][:, None], kernel, rule, M)[0][0, 0]
            Mij = units[i]["Zt"][ii].T @ units[j]["Zt"][jj]
            C = wts[i] * wts[j] * oij * Ai @ Mij @ Aj.T
            V += C if i == j else C + C.T
    return b, V, TH


def wald(b, V, R=None, r=None):
    R = np.eye(len(b)) if R is None else np.atleast_2d(R)
    r = np.zeros(R.shape[0]) if r is None else np.asarray(r, float)
    d = R @ b - r
    W = float(d @ np.linalg.solve(R @ V @ R.T, d))
    return W, 1 - stats.chi2.cdf(W, R.shape[0])


def block_weights(labels, a, b=None):
    labels = np.asarray(labels)
    w = np.where(labels == a, 1.0 / np.sum(labels == a), 0.0)
    if b is not None:
        w = w - np.where(labels == b, 1.0 / np.sum(labels == b), 0.0)
    return w


def knorre_path(y, x, z=None, q=2, det="ct", m_obs=30, kernel="bartlett", rule="andrews"):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    T = len(y) - 1
    zc = None if z is None else np.asarray(z, float).reshape(T + 1, -1)[: m_obs + 1]
    r = fm_unit(y[: m_obs + 1], x[: m_obs + 1], zc, None, q, det, (), kernel, rule)
    kz = r["kz"]
    X = np.column_stack([x[1:] ** k for k in range(1, q + 1)] +
                        ([np.asarray(z, float).reshape(T + 1, -1)[1:]] if kz else []))
    D = det_matrix(T, det)
    dI = [np.diff(x)[:, None]]
    if kz:
        dI.append(np.diff(np.asarray(z, float).reshape(T + 1, -1), axis=0))
    vfull = np.column_stack(dI)
    vbar = vfull[:m_obs].mean(axis=0)
    yplus = y[1:] - (vfull - vbar) @ r["a"]
    Dm = D[:m_obs]
    thD = np.linalg.lstsq(Dm, yplus[:m_obs] - X[:m_obs] @ r["theta"], rcond=None)[0]
    res = yplus - X @ r["theta"] - D @ thD
    return np.cumsum(res), r


def knorre_stat(S, m_obs, n_frac, det="ct"):
    T = len(S)
    nT = int(math.floor(n_frac * T))
    S2 = S ** 2
    c = np.concatenate([[0.0], np.cumsum(S2)])
    den = c[m_obs]
    i = np.arange(m_obs + 1, T + 1)
    lo = np.maximum(1, i - nT + 1)
    num = c[i] - c[lo - 1]
    g = (i / T) ** (5 if det == "ct" else 3)
    h = num / den / g
    return h.max(), i[np.argmax(h)], h
