"""Opens every page with several asset sets and settings and fails on any error."""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = {"overview": "show", "market": "show", "market ": "workspace", "flow": "banks_page", "flow ": "forecast_page", "flow  ": "econ_page", "flow   ": "risk_page",
         "decide": "portfolio_page", "decide ": "trading_page", "decide  ": "ml_page", "decide   ": "recommend_page", "decide    ": "report_page", "overview ": "methodology"}
SETS = {"core": (["INDIANB.NS", "PNB.NS", "BANKINDIA.NS", "CENTRALBK.NS"], "5Y", "1 month"), "mixed": (["INDIANB.NS", "MARICO.NS", "INR=X", "^NSEI"], "1Y", "1 year"),
        "one": (["PNB.NS"], "2Y", "1 week"), "partly missing": (["SBIN.NS", "INDIANB.NS", "GC=F", "PNB.NS"], "3Y", "3 months"), "empty": ([], "5Y", "1 month"), "no data": (["TCS.NS", "BTC-INR"], "5Y", "1 month")}


def page(mod, fn, basket, period, hz, extra=""):
    return AppTest.from_string(f"""
import streamlit as st
st.session_state.setdefault('basket', {basket!r}); st.session_state.setdefault('k_period', {period!r}); st.session_state.setdefault('k_horizon', {hz!r})
{extra}
from views import {mod.strip()} as m
m.{fn}()""", default_timeout=240)


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("mod,fn", PAGES.items(), ids=list(PAGES.values()))
def test_page(mod, fn, name):
    a = page(mod, fn, *SETS[name]).run()
    assert not a.exception, a.exception[0].message + "\n" + "\n".join(a.exception[0].stack_trace[-8:])


@pytest.mark.parametrize("tool", ["Chart", "History", "Compare", "Forecast", "Econometrics", "Risk", "Trading", "Portfolio", "ML", "Bank ratios", "Fundamentals", "Verdict"])
@pytest.mark.parametrize("sym", ["PNB.NS", "^NSEI", "INR=X", "MARICO.NS", "SBIN.NS"])
def test_tool(sym, tool):
    a = page("market", "workspace", ["PNB.NS", "INDIANB.NS"], "5Y", "1 month", f"st.session_state['ws_symbol']={sym!r}; st.session_state['k_ws_tool']={tool!r}").run()
    assert not a.exception, a.exception[0].message + "\n" + "\n".join(a.exception[0].stack_trace[-8:])


def test_portfolio_controls():
    for x in ("st.session_state['k_pf_short']=True", "st.session_state['k_pf_view']='CAPM'; st.session_state['k_pf_cap']=20", "st.session_state['k_pf_cov']='Historical'; st.session_state['k_pf_view']='Historical average'; st.session_state['k_pf_cap']=100"):
        a = page("decide", "portfolio_page", *SETS["core"], extra=x).run()
        assert not a.exception, a.exception[0].message


def test_all_strategies_and_options():
    from core import strategies
    for r in strategies.INFO:
        a = page("market", "workspace", ["PNB.NS"], "3Y", "1 month", f"st.session_state['ws_symbol']='PNB.NS'; st.session_state['k_ws_tool']='Trading'; st.session_state['k_tr_rule']={r!r}; st.session_state['k_tr_stop']=8; st.session_state['k_tr_vt']=20; st.session_state['k_tr_sh']=True").run()
        assert not a.exception, r + a.exception[0].message


@pytest.mark.parametrize("name", ["core", "one", "mixed"])
def test_report(name):
    a = page("decide", "report_page", *SETS[name]).run()
    a.button[0].click().run()
    assert not a.exception, a.exception[0].message + "\n" + "\n".join(a.exception[0].stack_trace[-8:])
    assert len(a.session_state["rep"][1]) > 20000 and len(a.session_state["rep"][2]) > 20000
