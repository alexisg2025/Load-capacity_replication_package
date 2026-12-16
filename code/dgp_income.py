"""Data generating process of the base Monte Carlo design (Wagner and Reichold, 2023, eqs. 78-82),
calibrated to the income process of the 21-economy panel (income_calibration.csv).

  ln X_it = b1_i x_it + b2_i x_it^2 + g' z_it + u_it
  x_it    = x_i,t-1 + mu_i + c_i (eta_it + 0.5 eta_i,t-1),   c_i = sd_i / sqrt(1.25)
  u_it    = rho1_i u_i,t-1 + e_it + rho2_i (eta_it + sum_k zeta_k,it)
  z_k,it  = phi z_k,i,t-1 + c_i (zeta_k,it + 0.5 zeta_k,i,t-1)
"""
import csv
import math

import numpy as np

PANEL = ["ARG", "BOL", "BRA", "BRB", "CHL", "COL", "CRI", "DOM", "ECU", "GTM", "GUY",
         "HND", "HTI", "MEX", "NIC", "PAN", "PER", "PRY", "SUR", "TTO", "URY"]
CORE = ["BOL", "COL", "ECU", "PER", "CHL", "MEX"]
BLOCK = np.array(["CAN" if c in ("BOL", "COL", "ECU", "PER") else c if c in ("CHL", "MEX") else "R"
                  for c in PANEL])


def calibration_arrays(path, T):
    window = "1991-2023" if T <= 40 else "1961-2023"
    mu, sd = {}, {}
    for r in csv.DictReader(open(path)):
        if r["ventana"] == window and r["iso3"] in PANEL:
            mu[r["iso3"]], sd[r["iso3"]] = float(r["mu"]), float(r["sd"])
    return np.array([mu[c] for c in PANEL]), np.array([sd[c] for c in PANEL])


def income_paths(T, mu, sd, x0, reps, rng):
    N = len(mu)
    c = sd / math.sqrt(1.25)
    eta = rng.standard_normal((reps, T + 2, N))
    v = c * (eta[:, 1:] + 0.5 * eta[:, :-1])
    return x0 + np.cumsum(mu + v, axis=1)


def design_range(T, mu, sd, x0, rng, reps=4000):
    X = income_paths(T, mu, sd, x0, reps, rng)[:, 1:, :]
    lo, hi = X.min(axis=1), X.max(axis=1)
    return np.median((lo + hi) / 2, axis=0), np.median(hi - lo, axis=0)


def corr_chol(N, rho3):
    R = np.full((N, N), rho3) + (1 - rho3) * np.eye(N)
    return np.linalg.cholesky(R)


class DGP:
    def __init__(self, T, mu, sd, x0, mid, rng_, rho1, rho2, rho3, curve="i", d=1.0,
                 kz=0, phi=1.0, gamma=1.0, step=None, step_size=0.0, het=None, burn=100):
        self.T, self.mu, self.sd, self.x0 = T, mu, sd, x0
        self.mid, self.rng_ = mid, rng_
        self.rho1, self.rho2, self.rho3 = rho1, rho2, rho3
        self.curve, self.d, self.kz, self.phi, self.gamma = curve, d, kz, phi, gamma
        self.step, self.step_size, self.burn = step, step_size, burn
        self.N = len(mu)
        self.L = corr_chol(self.N, rho3)
        self.het = het

    def coefficients(self, x):
        R, m = self.rng_, self.mid
        if self.curve == "i":
            b2 = 4 * self.d / R ** 2
            xs = m
        elif self.curve == "ii":
            b2 = 4 * self.d / R ** 2
            xs = x[1:].min(axis=0)
        elif self.curve == "spur":
            return np.zeros(self.N), np.zeros(self.N)
        elif self.curve == "iii":
            return 2 * self.d / R, np.zeros(self.N)
        elif self.curve == "iv":
            b2 = 4 * self.d / R ** 2
            xs = m - R
        elif self.curve == "v":
            xs, dd = self.het
            b2 = 4 * dd / R ** 2
        else:
            raise ValueError(self.curve)
        return -2 * b2 * xs, b2

    def draw(self, rng):
        T, N, B = self.T, self.N, self.burn
        n = T + 1 + B + 1
        e = rng.standard_normal((n, N)) @ self.L.T
        eta = rng.standard_normal((n, N)) @ self.L.T
        r1 = self.rho1 + rng.uniform(-0.05, 0.05, N) if self.rho1 < 1 else np.ones(N)
        r2 = self.rho2 + rng.uniform(-0.05, 0.05, N) if self.rho2 > 0 else np.zeros(N)
        c = self.sd / math.sqrt(1.25)
        zeta = []
        for _ in range(self.kz):
            ind = rng.standard_normal((n, N)) @ self.L.T
            zeta.append(0.3 * eta + math.sqrt(1 - 0.09) * ind)
        shock = eta + sum(zeta) if self.kz else eta
        u = np.zeros((n, N))
        for t in range(1, n):
            u[t] = r1 * u[t - 1] + e[t] + r2 * shock[t]
        u = u[B + 1:]
        if self.rho1 >= 1:
            u = u - u[0]
        v = c * (eta[1:] + 0.5 * eta[:-1])[B:]
        x = self.x0 + np.cumsum(self.mu + v, axis=0)
        x = x - x[0] + self.x0
        z = None
        if self.kz:
            z = np.zeros((T + 1, N, self.kz))
            for k in range(self.kz):
                dz = c * (zeta[k][1:] + 0.5 * zeta[k][:-1])
                zz = np.zeros((n - 1, N))
                for t in range(1, n - 1):
                    zz[t] = self.phi * zz[t - 1] + dz[t]
                z[:, :, k] = zz[B:]
        b1, b2 = self.coefficients(x)
        y = b1 * x + b2 * x ** 2 + u
        if self.kz:
            y = y + self.gamma * z.sum(axis=2)
        if self.step is not None and self.step_size:
            y = y + self.step_size * (np.arange(T + 1)[:, None] >= self.step + 1)
        return y, x, z, b1, b2
