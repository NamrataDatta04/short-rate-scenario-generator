"""Reproduce every number and chart in the README.

    python scripts/run_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ratesim import CIR, Bond, Vasicek, key_rate_table, scenario_risk, simulate, yield_curve  # noqa: E402

IMG = ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREEN, ORANGE, GREY = "#2b6cb0", "#2f855a", "#dd6b20", "#8a8a8a"
out: dict = {}

# ------------------------------------------------------------ 1. scheme validation
cases = {"Vasicek": (Vasicek(10, 0.06, 0.04), 0.05), "CIR": (CIR(10, 0.05, 0.04), 0.06)}
val_rows = []
for name, (m, r0) in cases.items():
    for scheme in ("exact", "euler"):
        x = simulate(m, r0, 1.0, 52, 100_000, scheme, seed=2026)[:, -1]
        val_rows.append({"model": name, "scheme": scheme, "mc_mean": x.mean(), "theory_mean": m.mean(r0, 1),
                         "mc_var": x.var(ddof=1), "theory_var": m.var(r0, 1),
                         "var_ratio": x.var(ddof=1) / m.var(r0, 1), "min_rate": x.min()})
val = pd.DataFrame(val_rows)
out["scheme_validation"] = val.to_dict("records")

steps_per_year = [12, 26, 52, 104, 252, 1000]
bias = []
for spy in steps_per_year:
    for name, (m, r0) in cases.items():
        ve = simulate(m, r0, 1.0, spy, 40_000, "euler", seed=1)[:, -1].var(ddof=1)
        vx = simulate(m, r0, 1.0, spy, 40_000, "exact", seed=1)[:, -1].var(ddof=1)
        bias.append({"steps_per_year": spy, "model": name, "euler": ve / m.var(r0, 1), "exact": vx / m.var(r0, 1)})
bias = pd.DataFrame(bias)
out["euler_bias"] = bias.to_dict("records")

fig, ax = plt.subplots(figsize=(7, 4))
for name, c in (("Vasicek", BLUE), ("CIR", GREEN)):
    b = bias[bias.model == name]
    ax.semilogx(b.steps_per_year, (b.euler - 1) * 100, "o-", color=c, label=f"{name}, Euler")
    ax.semilogx(b.steps_per_year, (b.exact - 1) * 100, "s--", color=c, alpha=0.5, label=f"{name}, exact")
spy = np.array(steps_per_year, float)
ax.semilogx(spy, (2 / (2 - 10 / spy) - 1) * 100, ":", color=GREY, label="Vasicek Euler, analytic 2/(2-aΔt)")
ax.axhline(0, color="black", lw=0.6)
ax.axvline(52, color=GREY, lw=0.6)
ax.set_xlabel("time steps per year")
ax.set_ylabel("variance error at T=1 (%)")
ax.set_title("Weekly Euler overstates rate variance by 11% when a = 10")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "euler_bias.png")
plt.close(fig)

# ------------------------------------------------------------ 2. calibration to history
d = pd.read_csv(ROOT / "data" / "us_3m_tbill_quarterly.csv", parse_dates=["date"])
r = d["rate_pct"].to_numpy() / 100
dt = 0.25
vas = Vasicek.fit(r, dt)
cir = CIR.fit(r, dt)


def vas_loglik(m, x, dt):
    e = np.exp(-m.a * dt)
    mu = m.b + (x[:-1] - m.b) * e
    sd = m.sigma * np.sqrt((1 - e**2) / (2 * m.a))
    from scipy.stats import norm
    return float(norm.logpdf(x[1:], mu, sd).sum())


ll_v, ll_c = vas_loglik(vas, r, dt), float(cir.loglik(r, dt))
out["calibration"] = {
    "data": f"US 3-month T-bill, quarterly {d.date.dt.year.min()}-{d.date.dt.year.max()} ({len(r)} obs)",
    "vasicek": {"a": vas.a, "b": vas.b, "sigma": vas.sigma, "loglik": ll_v, "aic": 6 - 2 * ll_v,
                "half_life_years": np.log(2) / vas.a},
    "cir": {"a": cir.a, "b": cir.b, "sigma": cir.sigma, "loglik": ll_c, "aic": 6 - 2 * ll_c,
            "half_life_years": np.log(2) / cir.a, "feller": bool(cir.feller)},
}
dr = np.diff(r)
lvl = r[:-1]
out["calibration"]["corr_abs_change_vs_level"] = float(np.corrcoef(np.abs(dr), lvl)[0, 1])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(d.date, r * 100, color=BLUE)
axes[0].axhline(vas.b * 100, ls="--", color=GREY, label=f"Vasicek long-run mean {vas.b:.2%}")
axes[0].set_title("US 3-month T-bill rate")
axes[0].set_ylabel("%")
axes[0].legend(frameon=False)
axes[1].scatter(lvl * 100, dr * 100, s=10, color=BLUE, alpha=0.6)
grid = np.linspace(0.001, lvl.max(), 100)
for k in (1.96, -1.96):
    axes[1].plot(grid * 100, k * vas.sigma * np.sqrt(dt) * 100 * np.ones_like(grid), color=ORANGE,
                 label="Vasicek 95% band" if k > 0 else None)
    axes[1].plot(grid * 100, k * cir.sigma * np.sqrt(grid * dt) * 100, color=GREEN,
                 label="CIR 95% band" if k > 0 else None)
axes[1].set_xlabel("rate level (%)")
axes[1].set_ylabel("next-quarter change (pts)")
axes[1].set_title("Rate volatility rises with the level: CIR's √r term")
axes[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(IMG / "calibration.png")
plt.close(fig)

# ------------------------------------------------------------ 3. parameter recovery
true = Vasicek(0.25, 0.04, 0.015)
rec = []
for i in range(300):
    x = simulate(true, 0.04, 50, 200, 1, "exact", seed=i)[0]
    try:
        f = Vasicek.fit(x, 0.25)
        rec.append({"a": f.a, "b": f.b, "sigma": f.sigma})
    except ValueError:
        pass
rec = pd.DataFrame(rec)
out["parameter_recovery"] = {
    "true": {"a": true.a, "b": true.b, "sigma": true.sigma}, "n_fits": len(rec),
    "median": rec.median().to_dict(), "p5": rec.quantile(0.05).to_dict(), "p95": rec.quantile(0.95).to_dict(),
    "a_upward_bias_pct": float((rec["a"].mean() / true.a - 1) * 100),
}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, col in zip(axes, ("a", "b", "sigma"), strict=True):
    ax.hist(rec[col], bins=30, color=BLUE, alpha=0.75)
    ax.axvline(getattr(true, col), color="black", lw=1.5, label="true")
    ax.axvline(rec[col].mean(), color=ORANGE, lw=1.5, ls="--", label="mean estimate")
    ax.set_title(col)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Fitting 300 simulated 50-year quarterly histories: mean-reversion speed is biased up")
fig.tight_layout()
fig.savefig(IMG / "parameter_recovery.png")
plt.close(fig)

# ------------------------------------------------------------ 4. scenarios for the fund
R0, LONG_RUN = 0.030, 0.035  # illustrative starting rate and long-run level
# Same mean-reversion speed and the same instantaneous vol at the long-run level, so the
# two models differ only in how vol scales with the level of rates.
scen = {"Vasicek": Vasicek(vas.a, LONG_RUN, vas.sigma),
        "CIR": CIR(vas.a, LONG_RUN, vas.sigma / np.sqrt(LONG_RUN))}
out["scenario_models"] = {k: {"a": m.a, "b": m.b, "sigma": m.sigma} for k, m in scen.items()}

H, N = 1.0, 50_000
terminal, fans = {}, {}
for name, m in scen.items():
    p = simulate(m, R0, 5.0, 260, N, "exact", seed=7)
    fans[name] = np.percentile(p, [1, 5, 25, 50, 75, 95, 99], axis=0)
    terminal[name] = p[:, 52]
out["rate_scenarios_1y"] = {n: {"p1": float(np.percentile(x, 1)), "p50": float(np.median(x)),
                                "p99": float(np.percentile(x, 99)), "prob_negative": float((x < 0).mean())}
                            for n, x in terminal.items()}

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
tgrid = np.linspace(0, 5, 261)
for ax, (name, f) in zip(axes, fans.items(), strict=True):
    ax.fill_between(tgrid, f[0] * 100, f[6] * 100, color=BLUE, alpha=0.15, label="1-99%")
    ax.fill_between(tgrid, f[1] * 100, f[5] * 100, color=BLUE, alpha=0.25, label="5-95%")
    ax.fill_between(tgrid, f[2] * 100, f[4] * 100, color=BLUE, alpha=0.4, label="25-75%")
    ax.plot(tgrid, f[3] * 100, color="black", lw=1.2, label="median")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(f"{name}: 5-year short-rate scenarios")
    ax.set_xlabel("years")
axes[0].set_ylabel("short rate (%)")
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(IMG / "scenario_fan.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
mats = np.linspace(0.25, 30, 120)
for r_ in (0.01, 0.03, 0.06):
    ax.plot(mats, yield_curve(scen["Vasicek"], r_, mats) * 100, color=BLUE, alpha=0.4 + r_ * 8)
    ax.plot(mats, yield_curve(scen["CIR"], r_, mats) * 100, "--", color=GREEN, alpha=0.4 + r_ * 8)
ax.plot([], [], color=BLUE, label="Vasicek")
ax.plot([], [], "--", color=GREEN, label="CIR")
ax.set_xlabel("maturity (years)")
ax.set_ylabel("zero yield (%)")
ax.set_title("Model zero curves for short rates of 1%, 3% and 6%")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(IMG / "yield_curves.png")
plt.close(fig)

# ------------------------------------------------------------ 5. bond portfolio risk
bonds = [Bond("2y 3.50%", 20e6, 0.035, 2), Bond("3y 4.50%", 25e6, 0.045, 3), Bond("5y 3.00%", 30e6, 0.030, 5),
         Bond("7y 2.00%", 15e6, 0.020, 7), Bond("10y 4.25%", 10e6, 0.0425, 10)]
risk = {}
pnls = {}
for name, m in scen.items():
    risk[name], pnls[name] = scenario_risk(m, R0, bonds, H, terminal[name])
    kr = key_rate_table(m, R0, bonds)
    risk[name]["dv01_total"] = float(kr["dv01_short_rate"].sum())
    out.setdefault("bond_table", {})[name] = kr.round(2).to_dict("records")
# parametric comparison: DV01 x 1-year short-rate move at 99%
for name in scen:
    sd_move = float(np.std(terminal[name] - R0))
    risk[name]["delta_normal_VaR_99"] = 2.326 * sd_move * 1e4 * risk[name]["dv01_total"]
out["portfolio_risk_1y"] = risk

fig, ax = plt.subplots(figsize=(7, 4))
for name, c in (("Vasicek", BLUE), ("CIR", GREEN)):
    ax.hist(pnls[name] / 1e6, bins=120, alpha=0.5, color=c, density=True, label=name)
    ax.axvline(-risk[name]["VaR_99"] / 1e6, color=c, ls="--")
ax.set_xlabel("1-year P&L (NZ$m)")
ax.set_title("NZ$100m bond portfolio: 1-year P&L, dashed = 99% VaR")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(IMG / "portfolio_pnl.png")
plt.close(fig)

(ROOT / "docs" / "results.json").write_text(json.dumps(out, indent=2, default=float))
md = [
    "# Results (generated by scripts/run_analysis.py)\n",
    "## Exact vs Euler at T = 1 (100,000 paths, weekly steps)\n",
    val.round(8).to_markdown(index=False),
    "\n## Calibration\n",
    "```json", json.dumps(out["calibration"], indent=2, default=float), "```\n",
    "## Parameter recovery\n",
    "```json", json.dumps(out["parameter_recovery"], indent=2, default=float), "```\n",
    "## 1-year portfolio risk (NZ$)\n",
    pd.DataFrame(risk).round(0).to_markdown(), "\n",
]
(ROOT / "docs" / "results.md").write_text("\n".join(md))
print(json.dumps({k: out[k] for k in ("calibration", "parameter_recovery", "rate_scenarios_1y", "portfolio_risk_1y",
                                      "scenario_models")}, indent=1, default=float))
print(val.round(8))
