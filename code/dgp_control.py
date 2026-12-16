"""Data generating process used for the simulated critical values (no LCF series are used).

  y_it = u_it                                       (beta = gamma = 0 without loss of generality)
  u_it = rho1_i u_i,t-1 + s_u [e_it + rho2_i (eta_it + zeta_it)]
  x_it = x_i,t-1 + mu_i + c_i (eta_it + 0.5 eta_i,t-1),   c_i = sd_i / sqrt(1.25)
  z_it = phi_i z_i,t-1 + sigma_i (zeta_it + ma zeta_i,t-1)
  zeta_it = r_i eta_it + sqrt(1 - r_i^2) xi_it

e, eta and xi are normal across countries with constant correlation rho3 and mutually independent.
Income parameters (mu_i, sd_i, x0_i) and control parameters (phi_i, sigma_i, r_i) come from the
calibration files in results/calibration/.
"""
import math

import numpy as np


def corr_chol(N, rho3):
    R = np.full((N, N), rho3) + (1 - rho3) * np.eye(N)
    return np.linalg.cholesky(R)


class DGPControl:
    def __init__(self, T, mu, sd, x0, phi, sigma, r, rho1, rho2, rho3, s_u=1.0, ma=0.0, burn=100):
        self.T, self.burn = T, burn
        self.mu, self.sd, self.x0 = np.asarray(mu), np.asarray(sd), np.asarray(x0)
        self.phi, self.sigma, self.r = np.asarray(phi), np.asarray(sigma), np.asarray(r)
        self.rho1, self.rho2, self.rho3 = rho1, rho2, rho3
        self.s_u, self.ma = s_u, ma
        self.N = len(self.mu)
        self.L = corr_chol(self.N, rho3)

    def draw(self, rng):
        T, N, B = self.T, self.N, self.burn
        n = T + 1 + B + 1
        e = rng.standard_normal((n, N)) @ self.L.T
        eta = rng.standard_normal((n, N)) @ self.L.T
        xi = rng.standard_normal((n, N)) @ self.L.T
        r1 = self.rho1 + rng.uniform(-0.05, 0.05, N)
        r2 = self.rho2 + rng.uniform(-0.05, 0.05, N) if self.rho2 > 0 else np.zeros(N)
        zeta = self.r * eta + np.sqrt(1 - self.r ** 2) * xi
        shock = e + r2 * (eta + zeta)
        u = np.zeros((n, N))
        zz = np.zeros((n, N))
        dz = self.sigma * (zeta + self.ma * np.vstack([np.zeros((1, N)), zeta[:-1]]))
        for t in range(1, n):
            u[t] = r1 * u[t - 1] + shock[t]
            zz[t] = self.phi * zz[t - 1] + dz[t]
        u = self.s_u * u[B + 1:]
        z = zz[B + 1:]
        z = np.where(self.phi >= 1, z - z[0], z)
        c = self.sd / math.sqrt(1.25)
        v = c * (eta[1:] + 0.5 * eta[:-1])[B:]
        x = self.x0 + np.cumsum(self.mu + v, axis=0)
        x = x - x[0] + self.x0
        return x, z, u
