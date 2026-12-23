"""Simulates the live services, so the online code path is tested without internet access."""
import json
import sys
import time
import types

import numpy as np
import pandas as pd
import pytest

from core import data, quality
from core import universe as U


def chart_json(days=900, last=100.0, ohlc=True):
    ix = pd.bdate_range(end=pd.Timestamp("2026-12-22"), periods=days)
    c = last * np.exp(np.random.default_rng(1).normal(0, .01, days)[::-1].cumsum()[::-1] * -1)
    q = {"open": list(c * .99), "high": list(c * 1.01), "low": list(c * .98), "close": list(c), "volume": [1000] * days}
    q["close"][5] = None
    return {"chart": {"result": [{"meta": {"exchangeTimezoneName": "Asia/Kolkata"}, "timestamp": [int(t.timestamp()) + 13500 for t in ix],
                                  "indicators": {"quote": [q], "adjclose": [{"adjclose": [None if v is None else v * .9 for v in q["close"]]}]}}]}}


@pytest.fixture
def online(monkeypatch):
    data._net.update(until=0.0, fails=0)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=lambda s: (_ for _ in ()).throw(RuntimeError("blocked"))))
    calls = []

    def fake(url, params=None):
        calls.append(url)
        if "mfapi" in url:
            return {"data": [{"date": d.strftime("%d-%m-%Y"), "nav": f"{50 + i * .01:.4f}"} for i, d in enumerate(pd.bdate_range(end="2026-12-22", periods=600)[::-1])]}
        if "spark" in url:
            return {s: {"timestamp": [1798020570], "fulldayPrice": 92.8 if s == "INR=X" else 3616.9, "fulldayChangePercent": .5} for s in params["symbols"].split(",")}
        if "search" in url:
            return {"quotes": [{"symbol": "TATASTEEL.NS", "longname": "Tata Steel Limited", "exchDisp": "NSE"}, {"symbol": "TATLY", "longname": "x"}]}
        return chart_json(last=92.8 if "INR" in url else 3600.0)
    monkeypatch.setattr(data, "_get_json", fake)
    return calls


def test_live_prices_adjusted_and_cached(online):
    d, m = data.history("RELIANCE.NS")
    assert m.source == "Live" and m.as_of == "2026-12-22" and len(d) > 800 and d.notna().all().all()
    n = len(online)
    data.history("RELIANCE.NS")
    assert len(online) == n and (data.CACHE / "RELIANCE.NS.csv").exists()


def test_gold_in_rupees(online):
    d, m = data.history("GC=F")
    usd = data._raw("GC=F")[0].Close.iloc[-1] * data._raw("INR=X")[0].Close.iloc[-1]
    assert d.Close.iloc[-1] == pytest.approx(usd * 10 / 31.1034768) and m.source == "Live"
    q = data.quotes(["GC=F", "RELIANCE.NS"])
    assert q["GC=F"][0] == pytest.approx(3616.9 * 92.8 * 10 / 31.1034768) and q["RELIANCE.NS"][2] == "Live"


def test_funds_search_intraday(online):
    d, m = data.history("MF:122639")
    assert m.source == "Live" and not m.ohlc and d.index.is_monotonic_increasing
    assert "TATASTEEL.NS" in [s for s, _ in data.search("tata steel")] and "TATLY" not in [s for s, _ in data.search("tata steel")]
    assert len(data.intraday("SBIN.NS", 1, "5m")) > 100


def test_falls_back_to_saved_copy(online, monkeypatch):
    monkeypatch.setattr(data, "_get_json", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("429 Too Many Requests")))
    d, m = data.history("PNB.NS")
    assert m.source == "Saved" and len(d) > 1000 and "saved copy" in m.message
    d, m = data.history("SBIN.NS")
    assert m.source == "None" and not len(d) and m.message
    data.history("LT.NS")
    assert not data._net_ok()          # calls pause after three failures


def test_every_asset_has_a_unique_symbol():
    s = [a.symbol for r in U.CLASSES.values() for a in r]
    assert len(s) == len(set(s)) and all(1 <= len(r) <= 10 for r in U.CLASSES.values())


def test_quality_scores():
    c = [pd.Timestamp("2026-03-31"), pd.Timestamp("2025-03-31")]
    f = lambda d: pd.DataFrame(d, index=c).T
    inc = f({"Total Revenue": [1000, 900], "Cost Of Revenue": [600, 560], "EBIT": [200, 160], "Net Income": [140, 110], "Selling General And Administration": [80, 75], "Reconciled Depreciation": [40, 38]})
    bal = f({"Total Assets": [1500, 1400], "Current Assets": [600, 520], "Current Liabilities": [300, 290], "Total Liabilities Net Minority Interest": [600, 620], "Retained Earnings": [500, 400],
             "Long Term Debt": [200, 230], "Accounts Receivable": [120, 110], "Net PPE": [700, 690], "Ordinary Shares Number": [100, 100]})
    t = quality.scores((inc, bal, f({"Operating Cash Flow": [180, 150]})), 3000).set_index("Score")
    assert t.loc["Altman Z", "Value"] == f"{1.2 * 300 / 1500 + 1.4 * 500 / 1500 + 3.3 * 200 / 1500 + .6 * 3000 / 600 + 1000 / 1500:.2f}"
    assert t.loc["Piotroski F", "Value"] == "9 of 9" and "Beneish M" in t.index
