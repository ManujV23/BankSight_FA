"""The storyline. Each function takes the previous stage's output, so changing the asset set,
period or horizon updates everything after it."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from . import banks, credit, data, econ, forecasting, indicators, ml, portfolio, risk, strategies
from . import universe as U
from .config import MIN_ROWS, TRADING_DAYS as D

TTL = 900
cache = st.cache_data(ttl=TTL, show_spinner=False, max_entries=60)
MKT = "^NSEI"


def clear():
    st.cache_data.clear()
    data.reset()


# ---------- Stage 1: data ----------
def prices(symbols, period):
    px, missing, meta = data.panel(symbols, period)
    return px, missing, meta


def usable(symbols, period):
    """Splits a chosen set into assets with enough common history and the rest."""
    good, bad = [], {}
    for s in symbols:
        df, m = data.history(s)
        n = len(data.window(df, period)) if len(df) else 0
        if n >= MIN_ROWS:
            good.append(s)
        else:
            bad[s] = m.message or f"Only {n} days of history; the models need {MIN_ROWS}."
    return good, bad


def _stamp(symbols):
    """Part of every cache key, so new data triggers new calculations."""
    data.warm(symbols)
    return tuple(data.history(s)[1].as_of for s in symbols)


def close(symbol, period):
    df, _ = data.history(symbol)
    return data.window(df, period)["Close"]


# ---------- Stage 2: forecast ----------
@cache
def _forecast(symbol, period, h, stamp):
    return forecasting.run(close(symbol, period), h)


def forecast(symbol, period, h):
    return _forecast(symbol, period, h, _stamp([symbol]))


# ---------- Stage 3: econometrics ----------
@cache
def _system(symbols, period, h, stamp):
    px, *_ = data.panel(symbols, period)
    return econ.system(px, h)


def system(symbols, period, h):
    s = tuple(symbols)
    return _system(s, period, min(h, 63), _stamp(s))


@cache
def _ardl(y, xs, period, stamp):
    px, *_ = data.panel([y, *xs], period)
    return econ.ardl(px, y, list(xs))


def ardl(y, xs, period):
    return _ardl(y, tuple(xs), period, _stamp([y, *xs]))


# ---------- Stage 4: risk ----------
@cache
def _risk(symbol, period, h, rf, stamp):
    c = close(symbol, period)
    r = c.pct_change().dropna()
    m, _ = data.history(MKT)
    mr = m["Close"].pct_change().dropna() if len(m) else None
    return {"measures": risk.measures(r, mr, rf), "garch": risk.garch(r, max(5, min(h, 126))), "returns": r}


def risk_of(symbol, period, h, rf):
    return _risk(symbol, period, h, rf, _stamp([symbol, MKT]))


# ---------- Stage 5: portfolio inputs ----------
VIEWS = ["Blended view", "Historical average", "CAPM", "Forecast only"]


def bank_quality():
    return _quality()


@cache
def _quality():
    return banks.quality()


def expected_returns(symbols, period, h, rf, view="Blended view", ml_tilt=0.02):
    """Builds the expected return of each asset from every earlier stage and shows each part."""
    q = bank_quality()["Score"]
    sysm = None
    if len(symbols) >= 2:
        try:
            sysm = system(symbols, period, h)
        except Exception:
            sysm = None
    mk = close(MKT, period).pct_change().dropna()
    prem = max(float(mk.mean() * D) - rf, 0.03) if len(mk) else 0.05
    rows = []
    for s in symbols:
        k = risk_of(s, period, h, rf)["measures"]
        f = forecast(s, period, h)
        hist, beta = k["Annual return"], k.get("Beta", 1.0)
        cap = rf + beta * prem
        wf = {0.0: 0.0, 0.35: 0.20, 0.7: 0.40}.get(f["trust"], 0.0)
        e_ok = sysm is not None and "oos" in sysm and sysm["oos"].get(s, 1) < 0.99
        we = 0.15 if e_ok else 0.0
        ev = float(sysm["annual"][s]) if sysm is not None else np.nan
        tilt = ml_tilt * (q[s] - 50) / 50 if s in q.index else 0.0
        base = (1 - wf - we) / 2
        blend = base * hist + base * cap + wf * f["annual"] + we * (ev if e_ok else 0) + tilt
        final = {"Blended view": blend, "Historical average": hist, "CAPM": cap, "Forecast only": f["annual"]}[view]
        rows.append((s, hist, cap, f["annual"], wf, ev, we, tilt, final))
    return pd.DataFrame(rows, columns=["Symbol", "Historical", "CAPM", "Forecast", "Forecast weight", "VAR/VECM",
                                       "VAR/VECM weight", "Bank quality tilt", "Expected return"]).set_index("Symbol")


def covariance(symbols, period, h, rf, source="GARCH outlook"):
    px, *_ = data.panel(symbols, period)
    r = data.simple_returns(px)
    if source == "Historical":
        return r.cov() * D
    vol = pd.Series({s: risk_of(s, period, h, rf)["garch"]["annual"] for s in symbols})
    c = r.corr()
    return pd.DataFrame(c.to_numpy() * np.outer(vol, vol), index=c.index, columns=c.columns)


def build_portfolio(symbols, period, h, rf, view, cov_source, short, cap, aversion, ml_tilt=0.02):
    er = expected_returns(symbols, period, h, rf, view, ml_tilt)
    S = covariance(symbols, period, h, rf, cov_source)
    px, *_ = data.panel(symbols, period)
    lo = -cap if short else 0.0
    W, t = portfolio.build_all(er["Expected return"], S, rf, px, lo, cap, aversion)
    return {"er": er, "cov": S, "W": W, "table": t, "px": px, "lo": lo, "cap": max(cap, 1 / len(symbols) + 1e-6)}


@cache
def frontier(mu, S, lo, hi):
    return portfolio.frontier(mu.to_numpy(float), S.to_numpy(float), lo, hi)


# ---------- Stage 6: trading ----------
@cache
def _compare(symbol, period, cost, rf, stamp):
    df, _ = data.history(symbol)
    return strategies.compare(df, _start(df, period), cost, rf)


def _start(df, period):
    w = data.window(df, period)
    return w.index[0] - pd.Timedelta(days=1)


def compare(symbol, period, cost, rf):
    return _compare(symbol, period, cost, rf, _stamp([symbol]))


def best_rule(symbol, period, cost, rf):
    """Rule with the best first-60% Sharpe; its last-40% result is the fair test."""
    t = compare(symbol, period, cost, rf)
    return t[t.Strategy != "Buy and hold"].iloc[0], t[t.Strategy == "Buy and hold"].iloc[0]


# ---------- Stage 7: machine learning ----------
@cache
def _direction(symbol, ahead, stamp):
    df, _ = data.history(symbol)
    m, _ = data.history(MKT)
    out = ml.run(data.window(df, "5Y"), m["Close"] if len(m) and symbol != MKT else None, ahead)
    return out


def direction(symbol, ahead=5):
    return _direction(symbol, ahead, _stamp([symbol, MKT]))


@st.cache_resource(show_spinner=False)
def drivers(level):
    return banks.drivers(level)


@st.cache_resource(show_spinner=False)
def credit_model(fair):
    return credit.train(fair)


# ---------- Stage 8: verdict ----------
WEIGHTS = {"Forecast": 1.0, "Trend": 0.8, "Reward for risk": 1.2, "Risk outlook": 1.0, "Trading rule": 0.7,
           "ML direction": 0.7, "Bank quality": 1.0}


def verdict(symbol, period, h, rf, cost=0.001):
    """Seven evidence checks. Each has a score (-1 to +1) and a trust level earned out of sample."""
    clip = lambda x: float(np.clip(np.nan_to_num(x), -1, 1))
    df, meta = data.history(symbol)
    k = risk_of(symbol, period, h, rf)
    m, g = k["measures"], k["garch"]
    rows = []
    f = forecast(symbol, period, h)
    need = m["Volatility"] * np.sqrt(h / D) * 0.5
    rows.append(("Forecast", clip(f["expected"] / need if need else 0), {"None": .2, "Weak": .6, "Useful": 1}[f["skill"]],
                 f"{f['best']} expects {f['expected']:+.1%} over {h} trading days. Its lead over a random walk is "
                 f"{max(f['lead'], 0):.0%}, so trust is {'low' if f['skill'] == 'None' else f['skill'].lower()}."))
    ts = indicators.technical_summary(df)
    if len(ts):
        up, dn = int((ts.Score > 0).sum()), int((ts.Score < 0).sum())
        rows.append(("Trend", clip(ts.Score.mean() * 1.3), .7, f"{up} indicators point up and {dn} point down."))
    if symbol != MKT and "Market return" in m:
        alpha = m["Jensen's alpha"]
        ms = (m["Market return"] - rf) / m["Market volatility"]
        rows.append(("Reward for risk", clip((m["Sharpe"] - ms) / 0.8), .8,
                     f"Sharpe {m['Sharpe']:.2f} against {ms:.2f} for the Nifty 50. Jensen's alpha {alpha:+.1%} a year."))
    else:
        rows.append(("Reward for risk", clip(m["Sharpe"] / 0.8), .8, f"Sharpe ratio {m['Sharpe']:.2f}."))
    rel = g["annual"] / m["Volatility"] - 1
    dd = m["Max drawdown"]
    rows.append(("Risk outlook", clip(-1.5 * rel * .5 + (0.30 + dd) / 0.30 * .5), .9,
                 f"Expected volatility {g['annual']:.0%} against {m['Volatility']:.0%} on average. Worst fall in the period {dd:.0%}."))
    try:
        b, hold = best_rule(symbol, period, cost, rf)
        pos = strategies.position(df, b.Strategy).iloc[-1]
        beat = b["Sharpe last 40%"] > hold["Sharpe last 40%"]
        rows.append(("Trading rule", .6 if pos > 0 else -.6, .8 if beat else .3,
                     f"{b.Strategy} is {'invested' if pos > 0 else 'in cash'} now. In the test part it "
                     f"{'beat' if beat else 'did not beat'} buy and hold."))
    except Exception:
        pass
    d = direction(symbol)
    if d:
        rows.append(("ML direction", clip((d["prob"] - .5) * 6), {"None": .1, "Weak": .5, "Useful": 1}[d["reliability"]],
                     f"{d['best']} gives a {d['prob']:.0%} chance of a rise over 5 days. Test AUC {d['auc']:.2f} "
                     f"(0.50 is a coin toss)."))
    q = bank_quality()
    if symbol in q.index:
        s = q.loc[symbol, "Score"]
        rank = int(q["Score"].rank(ascending=False)[symbol])
        rows.append(("Bank quality", clip((s - 50) / 35), .9, f"Ranks {rank} of {len(q)} banks on profitability, asset quality and capital."))
    t = pd.DataFrame(rows, columns=["Evidence", "Score", "Trust", "Why"])
    t["Weight"] = [WEIGHTS[e] for e in t.Evidence] * t.Trust
    t["Points"] = t.Score * t.Weight / t.Weight.sum()
    total = float(t.Points.sum())
    label = "Favourable" if total >= .2 else ("Unfavourable" if total <= -.2 else "Neutral")
    agree = float(t.loc[np.sign(t.Score) == np.sign(total), "Weight"].sum() / t.Weight.sum())
    conf = "Medium" if agree > .75 and t.Trust.mean() > .55 and abs(total) > .2 else "Low"
    return {"table": t, "score": total, "label": label, "confidence": conf, "agree": agree, "forecast": f, "risk": k,
            "as_of": meta.as_of, "source": meta.source}
