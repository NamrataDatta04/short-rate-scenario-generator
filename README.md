# Short-Rate Scenario Generator: Vasicek and CIR for bond portfolio risk

[![CI](https://github.com/NamrataDatta04/short-rate-scenario-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/NamrataDatta04/short-rate-scenario-generator/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![SAS](https://img.shields.io/badge/SAS-IML-informational)

An interest-rate **economic scenario generator (ESG)** built on the two classic one-factor short-rate models, Vasicek and Cox-Ingersoll-Ross. It simulates rate paths without discretisation bias and calibrates the models to history by maximum likelihood. It then prices bonds off the model zero curve and turns the scenarios into **1-year VaR and Expected Shortfall** for a bond portfolio.

## The business problem

*Kauri Wealth* (a fictional NZ KiwiSaver provider) holds about NZ$100m of government-style fixed-coupon bonds in its conservative fund. The investment risk team needs:

1. **Rate scenarios they can trust.** Does the simulator reproduce the model's own theory, or does the time-stepping add error?
2. **A model choice they can defend.** Which model fits historical short-rate behaviour, and can rates go negative?
3. **A 1-year loss number.** VaR and ES for the bond book, and how they compare with the quick DV01 shortcut.

## Key results

| Question | Finding |
|---|---|
| Does weekly Euler simulation work? | **No, when mean reversion is fast.** With a = 10 it overstates the variance of rates by **10–11%**. This is a deterministic bias, 2/(2 − aΔt), not Monte Carlo noise. The exact schemes (Gaussian for Vasicek, non-central χ² for CIR) are within 2% of theory at any step size. |
| Which model fits history? | On US 3-month T-bills (1959–2009), **CIR wins clearly**: log-likelihood 716 vs 674, AIC −1,426 vs −1,341. Rate moves get larger as rates rise (correlation of \|Δr\| with the level is 0.52), and CIR's √r volatility captures this. |
| Can we trust the fitted parameters? | Only partly. In 300 simulated 50-year histories, the mean-reversion speed is **biased up by 35%** (true 0.25, 90% range 0.16–0.55). Long-run level and vol are recovered well. Speed of reversion is the parameter to stress. |
| Negative rates? | Starting from 3%: Vasicek gives a **2.9% chance of a negative short rate within a year**. CIR gives none (1st percentile 0.50%). |
| 1-year risk on NZ$100m of bonds | 99% VaR **NZ$5.5m** (Vasicek) / **NZ$6.5m** (CIR). 99% ES **NZ$6.7m / NZ$8.1m**. CIR's right-skewed rate distribution makes the loss tail heavier. |
| Is the DV01 shortcut good enough? | For Vasicek it **overstates the 99% unexpected loss by 26%** (NZ$10.8m vs NZ$8.6m), because it ignores that bonds get shorter over the year. For CIR the two errors roughly cancel (NZ$9.8m vs NZ$9.5m). |

![Euler bias](docs/img/euler_bias.png)

![Calibration](docs/img/calibration.png)

![Scenario fan](docs/img/scenario_fan.png)

![Portfolio P&L](docs/img/portfolio_pnl.png)

## What's inside

| Area | Implementation |
|---|---|
| Models | Vasicek and CIR with closed-form conditional mean and variance, Feller condition check |
| Simulation | Exact transition sampling (Gaussian; non-central χ²) and Euler (full-truncation for CIR); vectorised over paths |
| Bond pricing | Affine closed-form zero-coupon bond prices and zero curves; tested against Monte Carlo ∫r dt to 0.1% |
| Calibration | Exact MLE: Vasicek as a Gaussian AR(1); CIR on the non-central χ² density, started from a discretised OLS |
| Model validation | Simulation vs theory, discretisation-bias study, parameter-recovery study (estimator bias and spread), AIC comparison |
| Portfolio risk | Cash-flow engine for coupon bonds, horizon revaluation with carry, VaR, ES, unexpected loss, short-rate DV01 by bond |
| Engineering | Python package (`src/ratesim`), 12 pytest tests, ruff, GitHub Actions CI that re-runs the analysis, SAS/IML port |

## Models

$$\text{Vasicek: } dr_t = a(b - r_t)\,dt + \sigma\,dW_t \qquad \text{CIR: } dr_t = a(b - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t$$

Both are affine, so $P(t,T) = A(\tau)\,e^{-B(\tau)\,r_t}$. Both have the same conditional mean, $b + (r_0 - b)e^{-at}$. In CIR the variance depends on the rate level, and the rate stays positive when $2ab \ge \sigma^2$.

**Scenario set-up.** The fund's scenarios start at an illustrative short rate of 3.0% and revert to 3.5%. Both models use the historically fitted speed (a = 0.17, a 4-year half-life). Their vols are set to match (1.76% a year) at the long-run level, so the only difference between them is how vol scales with the level of rates. To recalibrate to NZ data, export the RBNZ 90-day bank bill series (table B2) as a `date,rate_pct` CSV and pass it to `Vasicek.fit` / `CIR.fit`.

**Portfolio:** five fixed-coupon bonds with 2–10 year maturities and 2–4.5% semi-annual coupons, NZ$100m face, model value NZ$100.9m, short-rate DV01 about NZ$28.5k per basis point.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                        # 12 tests
python scripts/run_analysis.py   # regenerates every number and chart (~20 s)
```

```python
from ratesim import CIR, Bond, simulate, scenario_risk

m = CIR(a=0.17, b=0.035, sigma=0.094)
paths = simulate(m, r0=0.03, t=1.0, steps=52, n_paths=50_000, scheme="exact", seed=1)
risk, pnl = scenario_risk(m, 0.03, [Bond("5y", 1e6, 0.03, 5)], 1.0, paths[:, -1])
risk["VaR_99"], risk["ES_99"]
```

SAS users: [`sas/short_rate_scenarios.sas`](sas/short_rate_scenarios.sas) runs the exact-vs-Euler simulation study in PROC IML.

## Limitations

- One-factor models move the whole curve together. They cannot produce twists or a change in curve shape; a two-factor or Hull-White model fitted to today's curve would.
- Calibration uses real-world (P-measure) history. Pricing would need a market price of risk or a fit to the current curve.
- The history ends in 2009, so it does not include the zero-rate decade. That is one reason the fitted CIR violates the Feller condition and has a very slow fitted reversion speed.

## Data

`data/us_3m_tbill_quarterly.csv`: US 3-month Treasury bill rate, quarterly 1959–2009, from the public-domain macro dataset that ships with `statsmodels` (`statsmodels.datasets.macrodata`).

## Skills shown

Fixed income · interest-rate modelling · stochastic differential equations · Monte Carlo simulation · maximum likelihood estimation · model validation · VaR and Expected Shortfall · scenario analysis · Python (NumPy, SciPy, pandas) · SAS/IML · unit testing · CI/CD
