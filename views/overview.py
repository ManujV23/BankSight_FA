"""Overview and Methodology pages."""
import streamlit as st

from core import data, pipeline as P, ui
from core import universe as U
from core.config import APP, PROJECT, RISK_FREE

FLOW = [("Markets", "Pick any asset and open its chart, history and tools."), ("Banks", "See what drives profit and bad loans at ten banks."),
        ("Forecast", "Smoothing, ARMA and ARIMA estimate future returns."), ("Econometrics", "ARDL, VAR and VECM show how assets move together."),
        ("Risk", "Volatility, VaR, GARCH, CAPM and credit risk."), ("Portfolio", "Return and risk meet on the efficient frontier."),
        ("Trading", "Eight strategies are tested on that portfolio."), ("ML drivers", "Which ratios are culprits and which are opportunities."),
        ("Recommendation", "All the evidence becomes one reasoned view."), ("Report", "Download the full study in Word or Excel.")]


def show():
    logo = "logo_dark.svg" if ui.is_dark() else "logo_light.svg"
    st.html(f"""<div class="bs-hero"><div><img src="data:image/svg+xml;base64,{ui.b64(logo)}" alt="{APP}" style="height:84px;max-width:100%">
<p>A connected financial analytics platform for Indian banks and markets. It follows one line of thought: forecast returns, understand what drives them,
measure the risk, build a portfolio, test it, and explain the result.</p></div>
<div class="bs-plate"><img src="data:image/png;base64,{ui.b64('nmims_logo.png')}" alt="{PROJECT['college']}" style="height:150px;display:block"></div></div>""")
    c = st.columns([1, 1, 3])
    if c[0].button("Explore markets", type="primary", icon=":material/candlestick_chart:", width="stretch"):
        st.switch_page(st.session_state["_pages"]["Markets"])
    if c[1].button("Follow the study", icon=":material/route:", width="stretch"):
        st.switch_page(st.session_state["_pages"]["Banks"])
    snapshot()
    st.header("How it fits together")
    st.html('<div class="bs-flow">' + "".join(f"<div><strong><em>{i}</em>{a}</strong>{b}</div>" for i, (a, b) in enumerate(FLOW, 1)) + "</div>")
    a, b = st.columns(2, gap="large")
    with a:
        st.header("Objectives")
        st.markdown("- Judge four public sector banks against their peers and the wider market.\n- Replace single-model answers with several models tested on unseen data.\n"
                    "- Show which bank ratios hold back or lift performance.\n- Turn the evidence into a portfolio and a clear, honest recommendation.")
    with b:
        st.header("Project team")
        st.markdown(f"**{PROJECT['group']}, {PROJECT['division']}** · {PROJECT['course']} · {PROJECT['programme']}  \n{PROJECT['college']}  \nFaculty guide: **{PROJECT['faculty']}**")
        st.html('<div class="bs-members">' + "".join(f"<span>{n}<i>{r}</i></span>" for n, r in PROJECT["members"]) + "</div>")
    st.caption("For study and research. It is not investment advice and it does not place orders.")


@st.fragment(run_every=60)
def snapshot():
    syms = ["^NSEI", "^NSEBANK", *U.CORE_BANKS]
    q = data.quotes(syms)
    ui.metrics([(U.short(s), ui.price(q[s][0], U.get(s)), f"{q[s][1]:+.2f}%" if q[s][1] is not None else None) for s in syms])
    src = {q[s][2] for s in syms}
    d = [q[s][3] for s in syms if q[s][3]]
    st.caption(("Live prices, refreshed every minute." if src == {"Live"} else "Saved prices, because live data is not reachable right now.") + (f" Last price: {ui.day(min(d))}." if d else ""))


def methodology():
    ui.page("Methodology")
    st.markdown("How each stage works, what it assumes and where it can go wrong.")
    rows = [
        ("Data", "Yahoo Finance daily prices adjusted for dividends and splits; AMFI NAVs for funds; standalone bank results from Screener.in.",
         "No-trade days filled in by the vendor (18 Mar 2025, 15 Jan 2026) are removed everywhere. Prices can be delayed or revised."),
        ("Forecast", "Nine models are refitted on past data at several dates and asked to predict what came next. The smallest path error wins.",
         "The random walk is the benchmark. If nothing beats it by at least 2%, the app says so and the forecast gets no weight in the portfolio."),
        ("Econometrics", "ADF tests, then Johansen. VECM is used only if a long-run link exists, otherwise VAR on returns. ARDL uses the Pesaran bounds test, up to 4 lags, chosen by AIC.",
         "Links describe the past sample and do not prove cause. Lag choice can change the result near the critical values."),
        ("Risk", "Volatility, downside risk, VaR (three methods), five GARCH models chosen by AIC, CAPM with HAC errors, event studies.",
         "VaR says nothing about how bad the worst days are, so expected shortfall is shown beside it."),
        ("Expected return", "Blended view = historical average and CAPM in equal parts, plus the forecast (20-40% weight if it earned trust), the VAR/VECM view (15% if it beat 'no change') and a small bank quality tilt.",
         "The weights are judgement calls, shown openly on the Portfolio page. Switch to 'Historical average' to match the original project."),
        ("Portfolio", "Markowitz optimisation with SLSQP, a cap on each holding, optional short selling, risk parity, goal programming and Brinson-Fachler attribution.",
         "Optimisers amplify errors in expected returns. The default 40% cap limits that."),
        ("Trading", "Signals use the close and trade the next day. Costs apply to each side. Rules are chosen on the first 60% and judged on the last 40%.",
         "Slippage and taxes are not modelled. Trying many rules makes some look good by luck."),
        ("ML direction", "Logistic regression, decision tree and random forest on a 60/20/20 split in time order. Settings use validation data only.",
         "A test AUC near 0.50 means no skill. Daily share direction is close to unpredictable, as Point 1 also found."),
        ("ML bank drivers", "This year's ratios explain next year's return on assets (10 banks, 12 years) and next quarter's profit margin (13 quarters). Ridge gives direction, random forest gives strength, fixed effects confirm.",
         "Ten banks is a small sample. A ratio whose learned direction contradicts banking logic is marked Unclear, not blamed."),
        ("Credit risk", "German Credit: backward-selected logistic regression with a Youden cut-off, compared with a tree, a forest and SMOTE. Insurance lapse: the group's reported results.",
         "German data from decades ago, in Deutsche Marks. Age and marital status can be left out for fairness."),
        ("Verdict", "Seven checks scored -1 to +1. Weight = importance x trust. For models, trust depends on results on unseen data. For direct measurements such as risk and bank quality it is fixed. +0.20 or more is Favourable, -0.20 or less is Unfavourable.",
         "The thresholds are design choices, not statistical limits. Confidence never goes above Medium."),
    ]
    ui.text_table(["Stage", "Method", "Limits and assumptions"], rows)
    st.header("Check against the original project")
    st.markdown(f"With a risk-free rate of {RISK_FREE:.1%}, the app's engine was compared with the submitted Point 2 and Point 4 files.")
    ui.text_table(["Result", "Project files", "BankSight", "Note"], [
        ("Maximum Sharpe weights, 5 years", "73.93% Indian Bank, 26.07% PNB", "73.92% and 26.08%", "Two no-trade days removed"),
        ("Bounds F, Indian Bank, 1 year", "4.7905", "4.7905", "Same"),
        ("Bounds F, Bank of India, 1 year", "4.7509", "4.7509", "Same"),
        ("Bounds F, PNB, 5 years", "1.5464", "1.7223", "Same conclusion after removing the no-trade days"),
        ("Filtered rule, Indian Bank, 5 years, no cost", "216.69%", "216.69%", "Same"),
        ("German Credit final logit, test AUC", "0.754", "0.754", "Same"),
    ])
    st.header("Corrections made to the written reports")
    st.markdown("- **Insurance lapse:** precision is 19.5%, so about 80% of flagged customers would have paid. The report text says around 40%.\n"
                "- **Trading:** the filtered rule beat the baseline crossover in 6 of 8 cases, not all. The exceptions are Bank of India (1 year) and Central Bank (5 years).\n"
                "- **German Credit:** the random forest AUC is 0.768 as in the report. The workbook shows 0.772 from a separate run.")
    st.header("References")
    st.markdown("Brooks, *Introductory Econometrics for Finance* · Gujarati, *Basic Econometrics* · Dinesh Kumar, *Business Analytics* · Bodie, Kane, Marcus and Mohanty, *Investments* · Mohanty, *Financial Analytics*  \n"
                "Price charts use TradingView Lightweight Charts (Apache 2.0).")
