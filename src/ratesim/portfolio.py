"""Fixed-coupon bond portfolio valued off a short-rate model's zero curve."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Bond:
    name: str
    face: float
    coupon: float  # annual coupon rate
    maturity: float  # years from today
    freq: int = 2

    def cashflows(self, horizon: float = 0.0):
        """(times from the horizon date, amounts) of cash flows after the horizon."""
        n = int(round(self.maturity * self.freq))
        times = np.arange(1, n + 1) / self.freq
        amounts = np.full(n, self.face * self.coupon / self.freq)
        amounts[-1] += self.face
        keep = times > horizon + 1e-12
        return times[keep] - horizon, amounts[keep]

    def coupons_until(self, horizon: float) -> float:
        n = int(round(self.maturity * self.freq))
        times = np.arange(1, n + 1) / self.freq
        paid = times[times <= horizon + 1e-12]
        cpn = len(paid) * self.face * self.coupon / self.freq
        principal = self.face if self.maturity <= horizon + 1e-12 else 0.0
        return cpn + principal


def portfolio_value(model, r, bonds, horizon=0.0):
    """Value at the horizon date for short rate(s) ``r`` (scalar or array)."""
    r = np.asarray(r, float)
    total = np.zeros_like(r)
    for b in bonds:
        t, cf = b.cashflows(horizon)
        if len(t):
            total = total + model.zcb_price(r, t) @ cf
    return total


def scenario_risk(model, r0, bonds, horizon, terminal_rates, levels=(0.95, 0.99)):
    """Horizon P&L distribution: revalue at simulated rates, add coupons received.

    Coupons are carried without reinvestment, which is conservative for short horizons.
    """
    v0 = float(portfolio_value(model, r0, bonds))
    carry = sum(b.coupons_until(horizon) for b in bonds)
    v_h = portfolio_value(model, terminal_rates, bonds, horizon) + carry
    pnl = v_h - v0
    out = {"value_today": v0, "mean_pnl": float(pnl.mean()), "std_pnl": float(pnl.std(ddof=1))}
    for lv in levels:
        q = np.quantile(pnl, 1 - lv)
        out[f"VaR_{int(lv * 100)}"] = float(-q)
        out[f"ES_{int(lv * 100)}"] = float(-pnl[pnl <= q].mean())
        out[f"unexpected_loss_{int(lv * 100)}"] = float(pnl.mean() - q)
    return out, pnl


def key_rate_table(model, r0, bonds):
    """Model price, yield-equivalent DV01 (per 1bp move in the short rate) per bond."""
    rows = []
    for b in bonds:
        p0 = float(portfolio_value(model, r0, [b]))
        up = float(portfolio_value(model, r0 + 1e-4, [b]))
        dn = float(portfolio_value(model, r0 - 1e-4, [b]))
        rows.append({"bond": b.name, "maturity": b.maturity, "coupon": b.coupon, "value": p0,
                     "dv01_short_rate": (dn - up) / 2})
    return pd.DataFrame(rows)
