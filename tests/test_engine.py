"""Checks the engine against the project's submitted results and against textbook identities."""
import numpy as np
import pandas as pd
import pytest

from core import banks, credit, data, econ, forecasting, portfolio, risk, strategies
from core import universe as U

FX = ["^NSEI", "INR=X"]


def raw(s):
    return pd.read_csv(data.SNAP / data._fname(s), index_col=0, parse_dates=True)


@pytest.mark.parametrize("s,f", [("INDIANB.NS", 4.7905), ("PNB.NS", .9049), ("BANKINDIA.NS", 4.7509), ("CENTRALBK.NS", 3.4561)])
def test_ardl_matches_project(s, f):
    px, *_ = data.panel(U.CORE_BANKS + FX, "1Y")
    assert econ.ardl(px, s, FX)["F"] == pytest.approx(f, abs=5e-4)


@pytest.mark.parametrize("s,r,n", [("INDIANB.NS", 216.69, 11), ("PNB.NS", 172.21, 11), ("BANKINDIA.NS", 136.62, 7), ("CENTRALBK.NS", 28.16, 8)])
def test_trading_rule_matches_project(s, r, n):
    _, x, _, _ = strategies.backtest(raw(s), "Filtered crossover (project)", pd.Timestamp("2021-12-18"), cost=0)
    assert x["Total return"] * 100 == pytest.approx(r, abs=.01) and x["Trades"] == n


def test_portfolio_matches_project():
    px = pd.concat({s: raw(s).Close for s in U.CORE_BANKS}, axis=1)
    r = px[px.index > "2021-12-18"].pct_change().dropna()
    W, T = portfolio.build_all(r.mean() * 252, r.cov() * 252, .065)
    assert W["Maximum Sharpe"].round(4).tolist() == pytest.approx([.7393, .2607, 0, 0], abs=2e-4)
    assert T.loc["Minimum risk", "Risk"] == pytest.approx(.3066, abs=2e-4)
    assert T.loc["Maximum Sharpe", "Sharpe"] == pytest.approx(1.1865, abs=2e-4)


def test_credit_matches_project():
    m = credit.train()
    t = m["table"].set_index("Model")
    assert t.loc["Logistic regression", "AUC"] == pytest.approx(.754, abs=.001) and len(m["cols"]) == 11
    assert t.loc["Random forest", "AUC"] == pytest.approx(.768, abs=.003)


def test_no_trade_days_removed():
    ix = data.history("PNB.NS")[0].index
    assert pd.Timestamp("2025-03-18") not in ix and pd.Timestamp("2026-01-15") not in ix


def test_performance_identities():
    px, *_ = data.panel(["INDIANB.NS", "^NSEI"], "5Y")
    r = data.simple_returns(px)
    m = risk.measures(r["INDIANB.NS"], r["^NSEI"])
    assert m["Jensen's alpha"] == pytest.approx(m["Annual return"] - m["CAPM required return"])
    assert m["M-squared"] == pytest.approx(.065 + m["Sharpe"] * m["Market volatility"])
    k = risk.measures(r["^NSEI"], r["^NSEI"])
    assert k["Beta"] == pytest.approx(1) and abs(k["Jensen's alpha"]) < 1e-9


def test_attribution_adds_up():
    i = list("abcd")
    w, b, r = pd.Series([.4, .3, .2, .1], i), pd.Series(.25, i), pd.Series([.1, -.05, .2, .02], i)
    t, act = portfolio.attribution(w, b, r, pd.Series(["x", "x", "y", "y"], i))
    assert t.Total.sum() == pytest.approx(act) == pytest.approx(w @ r - b @ r)


def test_no_look_ahead():
    d = raw("PNB.NS")
    for n in strategies.INFO:
        a, b = strategies.position(d, n), strategies.position(d.iloc[:-50], n)
        assert np.allclose(a.iloc[:-50], b), n


def test_forecast_is_not_overconfident():
    p = data.window(data.history("INDIANB.NS")[0], "5Y").Close
    f = forecasting.run(p, 21)
    assert set(f["paths"]) == set(forecasting.MODELS) and f["low"] < f["target"] < f["high"]
    assert f["backtest"].Tests.nunique() == 1
    if f["skill"] == "None":
        assert f["trust"] == 0


def test_bank_quarters_add_to_years():
    q, a = banks.quarterly(), banks.annual()
    x = q[q.Date.between("2025-04-01", "2026-03-31")].groupby("Symbol").Net_Profit.sum()
    y = a[a.Year == "FY26"].set_index("Symbol").Net_Profit
    assert ((x / y - 1).abs() < .01).all()


def test_dupont_adds_up():
    for s in banks.quality().index:
        t, roa, peer, _ = banks.dupont(s)
        assert t["Effect on ROA"].sum() == pytest.approx(roa - peer, abs=1e-6)
