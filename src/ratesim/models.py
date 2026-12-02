"""One-factor short-rate models: Vasicek and Cox-Ingersoll-Ross (CIR).

    Vasicek:  dr = a (b - r) dt + sigma dW
    CIR:      dr = a (b - r) dt + sigma sqrt(r) dW

Each model provides closed-form moments, exact and Euler simulation, closed-form
zero-coupon bond prices, and maximum-likelihood calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class Vasicek:
    a: float  # speed of mean reversion
    b: float  # long-run mean
    sigma: float  # volatility (absolute)

    name = "Vasicek"

    def mean(self, r0, t):
        return self.b + (r0 - self.b) * np.exp(-self.a * t)

    def var(self, r0, t):
        return self.sigma**2 / (2 * self.a) * (1 - np.exp(-2 * self.a * t))

    def step_exact(self, r, dt, z):
        e = np.exp(-self.a * dt)
        return self.b + (r - self.b) * e + self.sigma * np.sqrt((1 - e**2) / (2 * self.a)) * z

    def step_euler(self, r, dt, z):
        return r + self.a * (self.b - r) * dt + self.sigma * np.sqrt(dt) * z

    def zcb_price(self, r, tau):
        """P(t, t + tau) given short rate r (Vasicek 1977 affine formula)."""
        tau = np.asarray(tau, float)
        bf = (1 - np.exp(-self.a * tau)) / self.a
        af = (self.b - self.sigma**2 / (2 * self.a**2)) * (bf - tau) - self.sigma**2 * bf**2 / (4 * self.a)
        return np.exp(af - np.multiply.outer(r, bf)) if np.ndim(r) else np.exp(af - r * bf)

    @classmethod
    def fit(cls, rates, dt):
        """Exact MLE: Vasicek sampled at interval dt is a Gaussian AR(1)."""
        x, y = np.asarray(rates[:-1]), np.asarray(rates[1:])
        beta, alpha = np.polyfit(x, y, 1)
        if not 0 < beta < 1:
            raise ValueError("series is not mean reverting at this sampling interval")
        resid = y - (alpha + beta * x)
        a = -np.log(beta) / dt
        b = alpha / (1 - beta)
        sigma = np.sqrt(resid.var() * 2 * a / (1 - beta**2))
        return cls(a, b, sigma)


@dataclass(frozen=True)
class CIR:
    a: float
    b: float
    sigma: float

    name = "CIR"

    @property
    def feller(self) -> bool:
        """2ab >= sigma^2 keeps the rate strictly positive."""
        return 2 * self.a * self.b >= self.sigma**2

    def mean(self, r0, t):
        return self.b + (r0 - self.b) * np.exp(-self.a * t)

    def var(self, r0, t):
        e = np.exp(-self.a * t)
        return r0 * self.sigma**2 / self.a * (e - e**2) + self.b * self.sigma**2 / (2 * self.a) * (1 - e) ** 2

    def _ncx2_params(self, r, dt):
        e = np.exp(-self.a * dt)
        c = self.sigma**2 * (1 - e) / (4 * self.a)
        df = 4 * self.a * self.b / self.sigma**2
        nc = r * e / c
        return c, df, nc

    def step_exact(self, r, dt, rng):
        """Exact transition: scaled non-central chi-square."""
        c, df, nc = self._ncx2_params(r, dt)
        return c * rng.noncentral_chisquare(df, np.maximum(nc, 1e-300))

    def step_euler(self, r, dt, z):
        """Full-truncation Euler (Lord, Koekkoek & van Dijk, 2010)."""
        rp = np.maximum(r, 0.0)
        return r + self.a * (self.b - rp) * dt + self.sigma * np.sqrt(rp * dt) * z

    def zcb_price(self, r, tau):
        tau = np.asarray(tau, float)
        h = np.sqrt(self.a**2 + 2 * self.sigma**2)
        den = 2 * h + (self.a + h) * (np.exp(h * tau) - 1)
        af = (2 * h * np.exp((self.a + h) * tau / 2) / den) ** (2 * self.a * self.b / self.sigma**2)
        bf = 2 * (np.exp(h * tau) - 1) / den
        return af * np.exp(-np.multiply.outer(r, bf)) if np.ndim(r) else af * np.exp(-r * bf)

    def loglik(self, rates, dt):
        x, y = np.asarray(rates[:-1]), np.asarray(rates[1:])
        c, df, nc = self._ncx2_params(x, dt)
        return np.sum(stats.ncx2.logpdf(y / c, df, nc) - np.log(c))

    @classmethod
    def fit(cls, rates, dt):
        """Exact MLE, started from the discretised least-squares estimate."""
        rates = np.asarray(rates, float)
        if np.any(rates <= 0):
            raise ValueError("CIR needs strictly positive rates")
        x, y = rates[:-1], rates[1:]
        # OLS on (y - x)/sqrt(x) = a b dt / sqrt(x) - a dt sqrt(x) + eps
        lhs = (y - x) / np.sqrt(x)
        X = np.column_stack([dt / np.sqrt(x), -dt * np.sqrt(x)])
        coef, *_ = np.linalg.lstsq(X, lhs, rcond=None)
        ab0, a0 = coef
        a0 = max(a0, 1e-3)
        b0 = max(ab0 / a0, 1e-4)
        s0 = max(np.std(lhs - X @ coef) / np.sqrt(dt), 1e-3)

        def nll(p):
            a, b, s = np.exp(p)
            val = -cls(a, b, s).loglik(rates, dt)
            return val if np.isfinite(val) else 1e12

        res = optimize.minimize(nll, np.log([a0, b0, s0]), method="Nelder-Mead",
                                options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000})
        return cls(*np.exp(res.x))


def simulate(model, r0, t, steps, n_paths, scheme="exact", seed=None):
    """Paths of shape (n_paths, steps + 1)."""
    rng = np.random.default_rng(seed)
    dt = t / steps
    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = r0
    for j in range(steps):
        r = paths[:, j]
        if scheme == "euler":
            paths[:, j + 1] = model.step_euler(r, dt, rng.standard_normal(n_paths))
        elif isinstance(model, CIR):
            paths[:, j + 1] = model.step_exact(r, dt, rng)
        else:
            paths[:, j + 1] = model.step_exact(r, dt, rng.standard_normal(n_paths))
    return paths


def yield_curve(model, r, maturities):
    """Continuously compounded zero yields for maturities (years)."""
    m = np.asarray(maturities, float)
    return -np.log(model.zcb_price(r, m)) / m
