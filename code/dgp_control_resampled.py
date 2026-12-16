"""Data generating process of dgp_control.py with resampled control innovations.

The innovations of the control are drawn from its empirical increments through a Gaussian copula
with empirical marginals (cal["xi_emp"]); without xi_emp the process is identical, bit by bit, to
dgp_control.DGPControl.  This is the process used for every simulated critical value of the paper.
"""
import math

import numpy as np
from scipy.special import ndtr

import dgp_control as F


class DGPControlResampled(F.DGPControl):
    def __init__(self, *args, xi_emp=None, **kw):
        super().__init__(*args, **kw)
        self.xi_emp = None if xi_emp is None else [np.asarray(v, float) for v in xi_emp]

    def draw(self, rng):
        T, N, B = self.T, self.N, self.burn
        n = T + 1 + B + 1
        e = rng.standard_normal((n, N)) @ self.L.T
        eta = rng.standard_normal((n, N)) @ self.L.T
        xi = rng.standard_normal((n, N)) @ self.L.T
        if self.xi_emp is not None:
            U = ndtr(xi)
            for i, v in enumerate(self.xi_emp):
                xi[:, i] = v[np.minimum((U[:, i] * len(v)).astype(int), len(v) - 1)]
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
