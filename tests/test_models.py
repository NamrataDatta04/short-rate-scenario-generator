import numpy as np
import pytest

from ratesim import CIR, Bond, Vasicek, portfolio_value, scenario_risk, simulate, yield_curve

VAS = Vasicek(10, 0.06, 0.04)
CIRM = CIR(10, 0.05, 0.04)


@pytest.mark.parametrize("model,r0", [(VAS, 0.05), (CIRM, 0.06), (Vasicek(0.3, 0.04, 0.01), 0.02)])
def test_exact_simulation_matches_moments(model, r0):
    x = simulate(model, r0, 1.0, 12, 200_000, "exact", seed=1)[:, -1]
    assert x.mean() == pytest.approx(model.mean(r0, 1.0), rel=2e-3)
    assert x.var() == pytest.approx(model.var(r0, 1.0), rel=2e-2)


def test_euler_variance_bias_matches_analytic():
    # stationary Euler AR(1) variance is sigma^2 / (a (2 - a dt)): ratio 2 / (2 - a dt)
    x = simulate(VAS, 0.06, 1.0, 52, 200_000, "euler", seed=2)[:, -1]
    assert x.var() / VAS.var(0.06, 1.0) == pytest.approx(2 / (2 - 10 / 52), rel=2e-2)


def test_cir_stays_positive_and_feller():
    assert CIRM.feller
    x = simulate(CIRM, 0.06, 2.0, 104, 20_000, "exact", seed=3)
    assert (x > 0).all()


@pytest.mark.parametrize("model", [Vasicek(0.3, 0.04, 0.01), CIR(0.3, 0.04, 0.05)])
def test_zcb_price_matches_monte_carlo(model):
    r0, t, steps = 0.03, 2.0, 400
    paths = simulate(model, r0, t, steps, 40_000, "exact", seed=4)
    integral = (paths[:, :-1] + paths[:, 1:]).sum(axis=1) * 0.5 * t / steps
    mc = np.exp(-integral).mean()
    assert float(model.zcb_price(r0, t)) == pytest.approx(mc, rel=1e-3)


def test_zcb_at_zero_maturity_is_one_and_yield_tends_to_short_rate():
    assert float(VAS.zcb_price(0.05, 1e-10)) == pytest.approx(1.0)
    assert float(yield_curve(Vasicek(0.3, 0.04, 0.01), 0.05, [1e-4])[0]) == pytest.approx(0.05, abs=1e-5)


def test_vasicek_fit_recovers_parameters():
    true = Vasicek(0.5, 0.04, 0.01)
    x = simulate(true, 0.04, 400, 400 * 52, 1, "exact", seed=5)[0]
    f = Vasicek.fit(x, 1 / 52)
    assert f.a == pytest.approx(0.5, rel=0.15)
    assert f.b == pytest.approx(0.04, abs=0.003)
    assert f.sigma == pytest.approx(0.01, rel=0.03)


def test_cir_fit_recovers_parameters():
    true = CIR(0.8, 0.05, 0.08)
    x = simulate(true, 0.05, 200, 200 * 52, 1, "exact", seed=6)[0]
    f = CIR.fit(x, 1 / 52)
    assert f.a == pytest.approx(0.8, rel=0.2)
    assert f.b == pytest.approx(0.05, abs=0.004)
    assert f.sigma == pytest.approx(0.08, rel=0.05)


def test_bond_pricing_and_risk():
    m = Vasicek(0.3, 0.04, 0.01)
    bond = Bond("5y", 100.0, 0.04, 5)
    assert float(portfolio_value(m, 0.03, [bond])) > float(portfolio_value(m, 0.05, [bond]))
    rates = simulate(m, 0.04, 1.0, 52, 20_000, "exact", seed=7)[:, -1]
    risk, pnl = scenario_risk(m, 0.04, [bond], 1.0, rates)
    assert risk["ES_99"] >= risk["VaR_99"] >= risk["VaR_95"]
    assert len(pnl) == 20_000


def test_bond_cashflows_after_horizon():
    t, cf = Bond("2y", 100, 0.05, 2, 2).cashflows(horizon=1.0)
    assert np.allclose(t, [0.5, 1.0]) and np.allclose(cf, [2.5, 102.5])
