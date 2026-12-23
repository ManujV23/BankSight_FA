"""BankSight. Start with:  streamlit run app.py"""
import streamlit as st

from core import data, pipeline as P, ui
from core import universe as U
from core.config import APP, ASSETS, HORIZONS, PERIODS
from views import decide, flow, market, overview

st.set_page_config(page_title=APP, page_icon=str(ASSETS / "icon.svg"), layout="wide", initial_sidebar_state="auto")

# Streamlit forgets a widget's value when its page closes. Re-assigning it keeps every selection.
for k in [k for k in st.session_state if str(k).startswith("k_")]:
    st.session_state[k] = st.session_state[k]
st.session_state.setdefault("basket", list(U.CORE_BANKS))

pages = {
    "Overview": st.Page(overview.show, title="Overview", icon=":material/home:", default=True),
    "Markets": st.Page(market.show, title="Markets", icon=":material/candlestick_chart:", url_path="markets"),
    "Asset window": st.Page(market.workspace, title="Asset window", icon=":material/open_in_full:", url_path="asset"),
    "Banks": st.Page(flow.banks_page, title="Banks", icon=":material/account_balance:", url_path="banks"),
    "Forecast": st.Page(flow.forecast_page, title="Forecast", icon=":material/trending_up:", url_path="forecast"),
    "Econometrics": st.Page(flow.econ_page, title="Econometrics", icon=":material/hub:", url_path="econometrics"),
    "Risk": st.Page(flow.risk_page, title="Risk", icon=":material/shield:", url_path="risk"),
    "Portfolio": st.Page(decide.portfolio_page, title="Portfolio", icon=":material/donut_small:", url_path="portfolio"),
    "Trading": st.Page(decide.trading_page, title="Trading", icon=":material/swap_vert:", url_path="trading"),
    "ML drivers": st.Page(decide.ml_page, title="ML drivers", icon=":material/model_training:", url_path="ml-drivers"),
    "Recommendation": st.Page(decide.recommend_page, title="Recommendation", icon=":material/gavel:", url_path="recommendation"),
    "Report": st.Page(decide.report_page, title="Report", icon=":material/description:", url_path="report"),
    "Methodology": st.Page(overview.methodology, title="Methodology", icon=":material/menu_book:", url_path="methodology"),
}
st.session_state["_pages"] = pages
nav = st.navigation({
    "Start": [pages["Overview"], pages["Markets"], pages["Asset window"]],
    "Analyse": [pages[k] for k in ("Banks", "Forecast", "Econometrics", "Risk")],
    "Decide": [pages[k] for k in ("Portfolio", "Trading", "ML drivers", "Recommendation")],
    "Document": [pages["Report"], pages["Methodology"]],
}, expanded=True)

ui.css()
if nav.title != "Markets":
    st.session_state.pop("_open", None)          # a pop-up never follows the user to another page
st.logo(str(ASSETS / ("logo_dark.svg" if ui.is_dark() else "logo_light.svg")), size="large", icon_image=str(ASSETS / "icon.svg"))

if "_go" in st.session_state:
    st.switch_page(pages[st.session_state.pop("_go")])

with st.sidebar:
    st.multiselect("Your analysis set", [s for s in U.BY_SYMBOL if s != U.VIX.symbol] +
                   [s for s in st.session_state["basket"] if s not in U.BY_SYMBOL],
                   key="basket", max_selections=8, format_func=U.short, placeholder="Add an asset",
                   help="These assets flow through every stage, from Forecast to Report.")
    ui.select("History used", list(PERIODS)[1:], "5Y", "period")
    ui.select("Forecast horizon", list(HORIZONS), "1 month", "horizon")
    with st.expander("Assumptions"):
        ui.number("Risk-free rate %", 0.0, 15.0, 6.5, "rf", 0.25)
        ui.number("Trading cost % per side", 0.0, 1.0, 0.10, "cost", 0.05)
    if st.button("Refresh data", icon=":material/refresh:", width="stretch"):
        P.clear()
        st.rerun()

nav.run()

with st.sidebar:
    known = [data._store[s][2] for s in st.session_state["basket"] if s in data._store and data._store[s][2]]
    if known:
        live = all(m.source == "Live" for m in known)
        dates = [m.as_of for m in known if m.as_of]
        st.caption(f":material/{'cloud_done' if live else 'cloud_off'}: {'Live data' if live else 'Saved data'}" +
                   (f", prices to {ui.day(min(dates))}" if dates else ""))
