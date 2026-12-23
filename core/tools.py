"""The asset window: every tool that can be opened for one asset, in the pop-up or full screen."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import banks, data, econ, forecasting, indicators, pipeline as P, risk, strategies, tvchart, ui
from . import universe as U
from .config import HORIZONS, PERIODS, TRADING_DAYS as D

TOOLS = ["Chart", "History", "Compare", "Forecast", "Econometrics", "Risk", "Trading", "Portfolio", "ML", "Bank ratios",
         "Fundamentals", "Verdict"]
ICON = {"Chart": "candlestick_chart", "History": "table_rows", "Compare": "compare_arrows", "Forecast": "trending_up",
        "Econometrics": "hub", "Risk": "shield", "Trading": "swap_vert", "Portfolio": "donut_small", "ML": "model_training",
        "Bank ratios": "account_balance", "Fundamentals": "receipt_long", "Verdict": "gavel"}


def tools_for(symbol):
    out = [t for t in TOOLS if t != "Bank ratios" or U.is_bank(symbol)]
    if U.get(symbol).cls not in ("Banks", "Stocks", "Search", "Consumer six (project)"):
        out.remove("Fundamentals")
    return out


def settings():
    s = st.session_state
    return s.get("k_period", "5Y"), HORIZONS[s.get("k_horizon", "1 month")], s.get("k_rf", 6.5) / 100, s.get("k_cost", 0.10) / 100


def add_to_set(symbol):
    b = list(st.session_state.get("basket", []))
    if symbol in b:
        b.remove(symbol)
        st.toast(f"{U.short(symbol)} removed from your analysis set.")
    elif len(b) >= 8:
        st.toast("Your analysis set is full (8 assets). Remove one first.", icon=":material/info:")
        return
    else:
        b.append(symbol)
        st.toast(f"{U.short(symbol)} added to your analysis set.", icon=":material/check:")
    st.session_state["basket"] = b


def _goto_full(symbol, tool):
    st.session_state["ws_symbol"] = symbol
    st.session_state["k_ws_tool"] = tool
    st.session_state["_go"] = "Asset window"
    st.session_state.pop("_open", None)


def header(symbol, ctx):
    a = U.get(symbol)
    df, meta = data.history(symbol)
    q = data.quotes([symbol])[symbol]
    p, ch, src, day = q
    if p is None and len(df):
        p, ch = float(df.Close.iloc[-1]), float(df.Close.iloc[-1] / df.Close.iloc[-2] - 1) * 100
        src, day = meta.source, meta.as_of
    l, r = st.columns([3, 2], vertical_alignment="center")
    if p is None:
        l.html(f'<div class="bs-sub">{a.name}</div><div class="bs-price">No price yet</div>')
    else:
        cls = "bs-up" if (ch or 0) >= 0 else "bs-down"
        l.html(f'<div class="bs-sub">{a.name} · {a.symbol} · {a.cls} · {a.unit}</div><div class="bs-price">{ui.price(p, a)} '
               f'<span class="{cls}" style="font-size:1.05rem">{(ch or 0):+.2f}%</span></div>'
               f'<div class="bs-sub">{"Live" if src == "Live" else "Saved"} price, {ui.day(day)}</div>')
    with r:
        c1, c2 = st.columns(2)
        inset = symbol in st.session_state.get("basket", [])
        c1.button("In your set" if inset else "Add to analysis", key=f"{ctx}_add_{symbol}", on_click=add_to_set, args=(symbol,),
                  icon=":material/check:" if inset else ":material/add:", width="stretch",
                  type="secondary" if inset else "primary")
        if ctx == "dlg":
            if c2.button("Full screen", key="dlg_full", icon=":material/open_in_full:", width="stretch",
                         on_click=_goto_full, args=(symbol, st.session_state.get("dlg_tool", "Chart"))):
                st.rerun()
    return df, meta


def render(symbol, ctx):
    """ctx is 'dlg' (pop-up) or 'ws' (full screen)."""
    df, meta = header(symbol, ctx)
    opts = tools_for(symbol)
    key = "dlg_tool" if ctx == "dlg" else "k_ws_tool"
    if st.session_state.get(key) not in opts:
        st.session_state[key] = "Chart"
    tool = st.segmented_control("Tool", opts, key=key, required=True, label_visibility="collapsed", wrap=True,
                                format_func=lambda t: f":material/{ICON[t]}: {t}")
    if not len(df):
        st.warning(meta.message, icon=":material/cloud_off:")
        return
    if len(df) < 120 and tool not in ("Chart", "History", "Compare", "Fundamentals"):
        st.info(f"{U.short(symbol)} has only {len(df)} days of history. This tool needs at least 120.")
        return
    {"Chart": t_chart, "History": t_history, "Compare": t_compare, "Forecast": t_forecast, "Econometrics": t_econ, "Risk": t_risk,
     "Trading": t_trading, "Portfolio": t_portfolio, "ML": t_ml, "Bank ratios": t_ratios, "Fundamentals": t_fund,
     "Verdict": t_verdict}[tool](symbol, df, meta, ctx)


# ---------------------------------------------------------------- Chart
RANGES = {"1D": None, "5D": None, "1M": 1, "3M": 3, "6M": 6, "1Y": 12, "3Y": 36, "5Y": 60}


def t_chart(symbol, df, meta, ctx):
    a = U.get(symbol)
    c = st.columns([3.9, 1.4, 3, 2.1], vertical_alignment="bottom")
    with c[0]:
        rng = ui.pick("Range", list(RANGES), "1Y", "ch_rng", wrap=True)
    with c[1]:
        kind = ui.select("Style", ["Candles", "Bars", "Line", "Area"], "Candles", "ch_kind")
    with c[2]:
        ov = st.multiselect("Overlays", ["SMA 20", "SMA 50", "SMA 200", "EMA 12", "EMA 26", "Bollinger", "Supertrend"],
                            key=ui._key("ch_ov", None, ["SMA 20", "SMA 50"]))
    with c[3]:
        pn = st.multiselect("Indicators", ["RSI", "MACD", "ADX", "ATR"], key=ui._key("ch_pn", None, ["RSI"]))
    if rng in ("1D", "5D"):
        d = data.intraday(symbol, 1 if rng == "1D" else 5, "5m" if rng == "1D" else "15m")
        if len(d):
            tvchart.chart(d, a.name, kind, [o for o in ov if o != "SMA 200"], pn, intraday=True)
            return
        st.caption("Minute-by-minute prices need a live connection, so this shows daily prices.")
        rng = "1M"
    start = df.index[-1] - pd.DateOffset(months=RANGES[rng])
    d = df
    lg = wk = False
    if rng in ("3Y", "5Y"):
        x, y, _ = st.columns([1.3, 1.3, 5])
        with x:
            wk = ui.switch("Weekly bars", False, "ch_wk")
        with y:
            lg = ui.switch("Log scale", True, "ch_log", help="Equal distances show equal percentage moves")
    if wk:
        d = df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    tvchart.chart(d, a.name, kind, ov, pn, ohlc=meta.ohlc, show_from=start.date(), log=lg)
    if not meta.ohlc and a.cls != "Mutual funds":
        st.caption("Only closing prices are saved for this asset, so it is drawn as a line.")
    ts = indicators.technical_summary(df)
    if len(ts):
        up, dn = (ts.Score > 0).sum(), (ts.Score < 0).sum()
        with st.expander(f"Technical reading: {up} indicators up, {dn} down, {len(ts) - up - dn} neutral"):
            ts["Signal"] = ts.Score.map({1: "▲ Up", -1: "▼ Down", 0: "● Neutral"})
            ui.table(ts[["Indicator", "Value", "Signal", "Reading"]], num={"Value": 2})


# ---------------------------------------------------------------- History
def t_history(symbol, df, meta, ctx):
    c = st.columns([3, 2, 2], vertical_alignment="bottom")
    with c[0]:
        p = ui.pick("Period", ["1M", "3M"] + list(PERIODS), "1Y", "hs_p")
    with c[1]:
        f = ui.pick("Every", ["Day", "Week", "Month"], "Day", "hs_f")
    d = df[df.index > df.index[-1] - pd.DateOffset(months=int(p[0]))] if p in ("1M", "3M") else data.window(df, p)
    if f != "Day":
        d = d.resample({"Week": "W-FRI", "Month": "ME"}[f]).agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    r = d["Close"].pct_change()
    a = U.get(symbol)
    ui.metrics([("Start", ui.price(d.Close.iloc[0], a)), ("End", ui.price(d.Close.iloc[-1], a)),
                ("Change", ui.fmt(d.Close.iloc[-1] / d.Close.iloc[0] - 1)), ("Highest", ui.price(d.High.max(), a)),
                ("Lowest", ui.price(d.Low.min(), a)), ("Best day" if f == "Day" else f"Best {f.lower()}", ui.fmt(r.max()))])
    out = d.assign(**{"Change %": r * 100})[::-1]
    if not meta.ohlc:
        out = out[["Close", "Change %"]]
    out.index = out.index.date
    out.index.name = "Date"
    c[2].download_button("Download CSV", out.to_csv().encode(), f"{U.short(symbol)}_{p}.csv", "text/csv", icon=":material/download:",
                         key=f"{ctx}_csv", width="stretch")
    ui.table(out.reset_index(), num={k: 2 for k in out.columns}, height=430)


# ---------------------------------------------------------------- Compare
def choices(exclude=()):
    return [s for s in U.BY_SYMBOL if s not in exclude and s != U.VIX.symbol]


def t_compare(symbol, df, meta, ctx):
    default = ["PNB.NS" if symbol != "PNB.NS" else "INDIANB.NS", "^NSEI"] if U.is_bank(symbol) else ["^NSEI"]
    opts = choices((symbol,))
    k = f"cmp_{symbol}"
    c = st.columns([4, 2], vertical_alignment="bottom")
    with c[0]:
        others = st.multiselect("Compare with any bank, stock or asset class", opts, key=ui._key(k, None, [d for d in default if d in opts]),
                                format_func=lambda s: f"{U.get(s).name} ({U.get(s).cls})", max_selections=6)
    with c[1]:
        p = ui.pick("Period", list(PERIODS), "1Y", "cmp_p")
    if not others:
        st.info("Pick at least one asset above to compare.")
        return
    px, missing, _ = data.panel([symbol] + others, p)
    ui.skipped(missing)
    if px.shape[1] < 2 or len(px) < 20:
        return
    t = ui.theme()
    pal = [t["gold"]] + [x for x in t["series"][1:]]
    tvchart.chart(data.window(df, p).loc[px.index[0]:px.index[-1]], U.short(symbol), "Line", ohlc=meta.ohlc, volume=False, height=430,
                  compare={U.short(s): (px[s], pal[i + 1]) for i, s in enumerate(px.columns[1:])})
    st.caption("Lines show percentage change from the first date in view.")
    _, _, rf, _ = settings()
    r = data.simple_returns(px)
    mk = data.history(P.MKT)[0]["Close"].pct_change().dropna()
    rows = []
    for s in px:
        m = risk.measures(r[s], mk, rf)
        rows.append((U.short(s), px[s].iloc[-1] / px[s].iloc[0] - 1, m["Annual return"], m["Volatility"], m["Sharpe"], m["Sortino"],
                     m.get("Treynor"), m.get("Jensen's alpha"), m.get("Beta"), m["Max drawdown"], m["VaR 95% (1 day)"]))
    c = ["Asset", "Total change", "Return a year", "Volatility", "Sharpe", "Sortino", "Treynor", "Jensen's alpha", "Beta", "Worst fall", "VaR 95%"]
    T = pd.DataFrame(rows, columns=c)
    ui.table(T, pct=[c[1], c[2], c[3], c[7], c[9], c[10]], num={"Sharpe": 2, "Sortino": 2, "Treynor": 2, "Beta": 2})
    b = T.loc[T.Sharpe.idxmax()]
    cr = r.corr().iloc[0, 1:]
    ui.note(f"<b>{b.Asset}</b> gave the best return for the risk taken (Sharpe {b.Sharpe:.2f}). {U.short(symbol)} moves most closely with "
            f"{U.short(cr.idxmax())} (correlation {cr.max():.2f}) and least with {U.short(cr.idxmin())} ({cr.min():.2f}), which makes "
            f"{U.short(cr.idxmin())} the better diversifier.")


# ---------------------------------------------------------------- Forecast
def forecast_figure(symbol, price, f, model, h=430):
    t = ui.theme()
    d, back = f["paths"][model], price.tail(max(120, min(2 * f["h"], 400)))
    fig = go.Figure()
    x = [back.index[-1], *d.index]
    lo, hi, mid = [[back.iloc[-1], *d[c]] for c in ("Low", "High", "Forecast")]
    fig.add_scatter(x=x, y=hi, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=x, y=lo, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=t["gold"] + "33", name="95% range", hoverinfo="skip")
    fig.add_scatter(x=back.index, y=back, name="Actual", line=dict(color=t["series"][1], width=2))
    fig.add_scatter(x=x, y=mid, name=f"{model} forecast", line=dict(color=t["gold"], width=2, dash="dash"))
    return ui.layout(fig, h, y=ui.unit(U.get(symbol)))


def t_forecast(symbol, df, meta, ctx):
    p, h, _, _ = settings()
    c = st.columns([3, 3], vertical_alignment="bottom")
    with c[0]:
        hz = ui.pick("Forecast for", list(HORIZONS), [k for k, v in HORIZONS.items() if v == h][0], "fc_h")
    h = HORIZONS[hz]
    price = P.close(symbol, p)
    with ui.busy("Testing nine models on past data..."):
        f = P.forecast(symbol, p, h)
    with c[1]:
        ms = list(f["paths"])
        model = st.selectbox("Model", ms, index=ms.index(f["best"]), key=f"{ctx}_fcm_{symbol}_{h}_{p}",
                             format_func=lambda m: f"{m} (best in tests)" if m == f["best"] else m)
    d = f["paths"][model].iloc[-1]
    a = U.get(symbol)
    ui.metrics([("Now", ui.price(f["last"], a)), (f"Forecast in {hz}", ui.price(d.Forecast, a), ui.fmt(d.Forecast / f["last"] - 1)),
                ("95% range, low", ui.price(d.Low, a)), ("95% range, high", ui.price(d.High, a)),
                ("Chance of a gain", ui.fmt(float(_ncdf(d.LogRet / d.SD)), d=0), None, "From the model's own mean and spread")])
    ui.show(forecast_figure(symbol, price, f, model), f"{ctx}_fcfig")
    ui.note(_fc_note(f, hz) + f" {forecasting.WHAT[model]}")
    tabs = st.tabs(["Model test", "Smoothing", "Box-Jenkins checks"], key=f"{ctx}_fct")
    with tabs[0]:
        st.caption(f"Each model was refitted on past data only and asked to forecast the next {f['h_test']} days, "
                   f"{int(f['backtest'].Tests.max())} separate times. Below 1.00 in the last column means it beat the random walk.")
        ui.table(f["backtest"], num={k: 2 for k in f["backtest"].columns} | {"vs random walk": 3})
    with tabs[1]:
        smoothing_lab(price, symbol, ctx)
    with tabs[2]:
        box_jenkins(price, f, ctx)


def _ncdf(z):
    from scipy.stats import norm
    return norm.cdf(z)


def _fc_note(f, hz):
    trust = {"None": "No model clearly beat the simple random walk, so treat the central line as a rough guide and plan around the range.",
             "Weak": "The lead over a random walk is small, so give this forecast limited weight.",
             "Useful": "It clearly beat the random walk in these tests, though a handful of tests cannot prove it will continue."}[f["skill"]]
    return f"<b>{f['best']}</b> had the smallest errors. {trust}"


def smoothing_lab(price, symbol, ctx):
    c = st.columns([3, 2, 2], vertical_alignment="bottom")
    with c[0]:
        m = ui.pick("Method", ["Moving average", "Simple smoothing", "Holt", "Holt-Winters"], "Moving average", "sm_m")
    auto = True
    kw = {}
    with c[1]:
        if m == "Moving average":
            kw["win"] = ui.slide("Window (days)", 5, 200, 20, "sm_w")
        else:
            auto = ui.switch("Best settings automatically", True, "sm_a")
    if not auto:
        with c[2]:
            kw["alpha"] = ui.slide("Alpha (weight on recent days)", .01, .99, .3, "sm_al")
    s, info = forecasting.smooth(price, m, **kw)
    t = ui.theme()
    ui.lines(pd.DataFrame({"Actual": price, m: s}).tail(400), cols={"Actual": t["other"], m: t["gold"]}, key=f"{ctx}_smf")
    ui.metrics([(k, ui.fmt(float(v), "num", 0 if "days" in k else 3 if v < 10 else 2)) for k, v in info.items()], 6)


def box_jenkins(price, f, ctx):
    st.markdown("**1. Identify:** is the series stable, and how far back do patterns reach?")
    ui.table(forecasting.stationarity(price), num={k: 3 for k in ("ADF stat", "ADF p", "KPSS stat", "KPSS p")})
    cg, band = forecasting.correlogram(price)
    t = ui.theme()
    for c, col in zip(st.columns(2), ("ACF", "PACF")):
        with c:
            fig = go.Figure(go.Bar(x=cg.Lag, y=cg[col], marker_color=[t["gold"] if abs(v) > band else t["other"] for v in cg[col]]))
            fig.add_hrect(y0=-band, y1=band, fillcolor=t["series"][1], opacity=.15, line_width=0)
            ui.show(ui.layout(fig, 240, False, f"{col} of daily returns", "Lag (days)"), f"{ctx}_{col}")
    st.caption("Gold bars fall outside the shaded band, so they are statistically visible patterns.")
    st.markdown("**2. Estimate:** the lowest AIC picks the order.")
    o = f["orders"]["ARMA"]
    ui.table(f["grid"].head(6), num={"AIC": 1, "BIC": 1})
    st.markdown(f"**3. Check:** residuals of ARMA({o[0]},{o[1]}) should look like noise.")
    coef, tests, _ = forecasting.diagnostics(price, o)
    a, b = st.columns(2)
    with a:
        ui.table(coef.rename_axis("Term").reset_index())
    with b:
        ui.table(tests)


# ---------------------------------------------------------------- Econometrics
def t_econ(symbol, df, meta, ctx):
    p, *_ = settings()
    opts = [s for s in ["^NSEI", "INR=X", "^NSEBANK", "GC=F", "BZ=F", U.VIX.symbol] if s != symbol]
    xs = st.multiselect("Which factors might drive it?", opts, key=ui._key(f"ec_{symbol}", None, opts[:2]),
                        format_func=lambda s: U.get(s).name, max_selections=3)
    if not xs:
        st.info("Pick at least one factor.")
        return
    good, bad = P.usable([symbol] + xs, p)
    ui.skipped(list(bad))
    xs = [x for x in xs if x in good]
    if xs:
        ardl_block(symbol, xs, p, ctx)


def ardl_block(symbol, xs, p, ctx):
    try:
        with ui.busy("Fitting the ARDL model..."):
            a = P.ardl(symbol, xs, p)
    except Exception:
        st.warning("The ARDL model could not be fitted for this mix. Try a longer period or other factors.")
        return
    n = U.short(symbol)
    ui.metrics([("Model", f"ARDL{a['order']}".replace(",)", ")")), ("Bounds F-statistic", f"{a['F']:.2f}", None,
                f"Above {a['upper']:.2f} means a long-run link; below {a['lower']:.2f} means none"),
                ("Long-run link", {"Long-run link": "Yes", "No long-run link": "No"}.get(a["verdict"], "Unclear")),
                ("Gap closed per day", ui.fmt(-a["ect"]) if a["verdict"] == "Long-run link" else "n/a"),
                ("Half-life", f"{a['half_life']:.0f} days" if a["verdict"] == "Long-run link" and np.isfinite(a["half_life"]) else "n/a")])
    parts = []
    for x in xs:
        sr, lr = a["short_run"][x], a["long_run"][x]
        if np.isfinite(sr):
            s = f"When {U.short(x)} rises 1%, {n} moves about <b>{sr:+.2f}%</b> the same day"
            parts.append(s + (f" and <b>{lr:+.2f}%</b> in the long run." if a["verdict"] == "Long-run link" and np.isfinite(lr) else "."))
        else:
            parts.append(f"{U.short(x)} was not needed in the best model.")
    tail = {"Long-run link": "The two are tied together over time, so large gaps tend to close.",
            "No long-run link": "There is no stable long-run tie in this period, so only the same-day effect should be used.",
            "Inconclusive": "The test for a long-run tie is inconclusive, so the long-run numbers should not be relied on."}[a["verdict"]]
    ui.note(" ".join(parts) + " " + tail)
    t = ui.theme()
    act = P.close(symbol, p)
    ui.lines(pd.DataFrame({"Actual": act, "Fitted": a["fitted"]}).dropna().tail(300), cols={"Actual": t["series"][1], "Fitted": t["gold"]},
             dash={"Fitted": "dash"}, h=320, y=ui.unit(U.get(symbol)), key=f"{ctx}_ardlfit")
    st.caption("The fitted line follows closely because yesterday's price is one of the inputs. That is not proof of forecasting skill.")
    c1, c2 = st.columns([3, 2])
    c = a["coef"].copy()
    for x in xs:
        c["Term"] = c["Term"].str.replace(x, U.short(x), regex=False)
    c["Term"] = c["Term"].str.replace(symbol, n, regex=False)
    with c1:
        ui.table(c)
    with c2:
        ui.table(a["diag"])
        st.caption(f"Observations {a['n']:,}. Durbin-Watson {a['dw']:.2f}. RMSE {a['rmse']:.4f} (log points).")


# ---------------------------------------------------------------- Risk
def t_risk(symbol, df, meta, ctx):
    p, h, rf, _ = settings()
    with ui.busy("Measuring risk..."):
        k = P.risk_of(symbol, p, h, rf)
    m, g = k["measures"], k["garch"]
    ui.metrics([("Volatility a year", ui.fmt(m["Volatility"])), ("Worst fall", ui.fmt(m["Max drawdown"])),
                ("VaR 95%, 1 day", ui.fmt(m["VaR 95% (1 day)"], d=2), None, "On 95 of 100 days the loss should be smaller than this"),
                ("Expected shortfall", ui.fmt(m["Expected shortfall 95%"], d=2), None, "Average loss on the worst 5% of days"),
                ("Beta", ui.fmt(m.get("Beta"), "num", 2), None, "Sensitivity to the Nifty 50"),
                ("Volatility outlook", ui.fmt(g["annual"]), None, f"{g['best']} forecast")])
    tabs = st.tabs(["Performance ratios", "Volatility (GARCH)", "Value at Risk", "Falls", "Event study", "Markov chain"], key=f"{ctx}_rt")
    with tabs[0]:
        ratios_block(symbol, m, rf)
    with tabs[1]:
        garch_block(symbol, g, m, ctx)
    with tabs[2]:
        var_block(k["returns"], ctx)
    with tabs[3]:
        dd = risk.drawdown_series(k["returns"])
        t = ui.theme()
        fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=t["down"], width=1.5), fillcolor=t["down"] + "33"))
        ui.show(ui.layout(fig, 320, False, "Fall from the previous peak", pct=True), f"{ctx}_dd")
    with tabs[4]:
        event_block(symbol, k["returns"], ctx)
    with tabs[5]:
        markov_block(k["returns"], ctx)


def ratios_block(symbol, m, rf):
    rows = [("Sharpe ratio", m["Sharpe"], "num", "Extra return per unit of total risk"),
            ("Treynor ratio", m.get("Treynor"), "num", "Extra return per unit of market risk (beta)"),
            ("Jensen's alpha", m.get("Jensen's alpha"), "pct", "Return above what CAPM says is fair for the beta"),
            ("Sortino ratio", m["Sortino"], "num", "Extra return per unit of downside risk"),
            ("Information ratio", m.get("Information ratio"), "num", "Return over the Nifty per unit of tracking error"),
            ("M-squared", m.get("M-squared"), "pct", "Return if risk were scaled to match the Nifty"),
            ("Calmar ratio", m["Calmar"], "num", "Yearly growth relative to the worst fall"),
            ("CAPM required return", m.get("CAPM required return"), "pct", "Fair return for this beta"),
            ("Return a year (average)", m["Annual return"], "pct", "Average daily return x 252"),
            ("Growth a year (CAGR)", m["CAGR"], "pct", "Compounded growth"),
            ("Variance a year", m["Variance"], "num", "Square of volatility"),
            ("Downside deviation", m["Downside deviation"], "pct", "Volatility of returns below the risk-free rate"),
            ("Upside capture", (m.get("Upside capture") or np.nan) / 100, "pct", "Share of Nifty gains captured on up days"),
            ("Downside capture", (m.get("Downside capture") or np.nan) / 100, "pct", "Share of Nifty losses taken on down days"),
            ("Tracking error", m.get("Tracking error"), "pct", "How far it strays from the Nifty"),
            ("Skewness", m["Skewness"], "num", "Below zero means bad surprises are larger"),
            ("Excess kurtosis", m["Excess kurtosis"], "num", "Above zero means more extreme days than normal")]
    st.dataframe(pd.DataFrame([(a, ui.fmt(v, k, 2 if k == "num" else 1), w) for a, v, k, w in rows], columns=["Measure", "Value", "Meaning"]),
                 hide_index=True, height=430)
    al = m.get("Jensen's alpha")
    if al is not None and symbol != P.MKT:
        ui.note(f"With a risk-free rate of {rf:.1%}, {U.short(symbol)} earned <b>{al:+.1%} a year</b> relative to the fair return for its beta. "
                f"{'It rewarded risk better than the market.' if al > 0 else 'It did not pay enough for the market risk taken.'} This describes the past period only.")


def garch_block(symbol, g, m, ctx):
    t = ui.theme()
    c = g["cond"].tail(750)
    fut = pd.bdate_range(c.index[-1] + pd.Timedelta(days=1), periods=len(g["forecast"]))
    fig = go.Figure()
    fig.add_scatter(x=c.index, y=c, name="Estimated volatility", line=dict(color=t["series"][1], width=2))
    fig.add_scatter(x=fut, y=g["forecast"], name="Forecast", line=dict(color=t["gold"], width=2.5))
    fig.add_hline(y=m["Volatility"], line=dict(color=t["other"], dash="dot"), annotation_text="Average", annotation_font_color=t["muted"])
    ui.show(ui.layout(fig, 340, y="Volatility a year", pct=True), f"{ctx}_garch")
    more = g["annual"] > m["Volatility"]
    eff = "Volatility clusters: calm and stormy periods come in runs, so GARCH is justified." if g["arch_p"] < .05 else \
        "There is little statistical evidence of volatility clustering, so the forecast stays close to the average."
    lev = " Falls raise volatility more than rises do." if g["leverage_p"] < .05 else ""
    ui.note(f"<b>{g['best']}</b> fits best. It expects volatility of <b>{g['annual']:.1%}</b>, {'above' if more else 'below'} the average of {m['Volatility']:.1%}. {eff}{lev}")
    a, b = st.columns(2)
    with a:
        ui.table(g["table"], num={"AIC": 1, "BIC": 1, "Log-likelihood": 1})
    with b:
        if g["params"] is not None:
            ui.table(g["params"].rename_axis("Parameter").reset_index(), num={"Estimate": 4, "p-value": 4})


def var_block(r, ctx, label="investment"):
    c = st.columns(3)
    with c[0]:
        amt = ui.number("Amount invested (₹)", 1000, 1000000000, 100000, "var_a", 10000)
    with c[1]:
        cf = ui.pick("Confidence", ["90%", "95%", "99%"], "95%", "var_c")
    with c[2]:
        dy = ui.pick("Holding period", ["1 day", "10 days", "21 days"], "1 day", "var_d")
    conf, days = int(cf[:-1]) / 100, int(dy.split()[0])
    v = risk.var_table(r, conf, days, amt)
    ui.table(v, num={"VaR %": 2, "Expected shortfall %": 2, "VaR ₹": 0})
    t = ui.theme()
    q = float(np.quantile(r, 1 - conf))
    fig = go.Figure(go.Histogram(x=r, nbinsx=70, marker_color=t["series"][1], marker_line=dict(width=1, color=t["panel"])))
    fig.add_vline(x=q, line=dict(color=t["down"], width=2), annotation_text=f"{cf} VaR {q:.1%}", annotation_font_color=t["text"])
    ui.layout(fig, 280, False, "Days", "Daily return")
    fig.update_xaxes(tickformat=".0%")
    ui.show(fig, f"{ctx}_varh")
    ui.note(f"Based on past returns, a ₹{ui.inr(amt)} {label} should lose less than <b>₹{ui.inr(v.iloc[0]['VaR ₹'])}</b> over {dy} with {cf} confidence. "
            "Losses beyond that do happen. Multi-day figures scale by the square root of time.")


def event_block(symbol, r, ctx):
    if symbol == P.MKT:
        st.info("An event study compares an asset with the Nifty 50, so it does not apply to the index itself.")
        return
    c = st.columns([3, 2], vertical_alignment="bottom")
    with c[0]:
        e = ui.select("Event", [*risk.EVENTS, "Choose a date"], "General election result (4 Jun 2024)", "ev")
    dt = risk.EVENTS.get(e)
    if dt is None:
        with c[1]:
            dt = str(st.date_input("Date", r.index[-60].date(), min_value=r.index[130].date(), max_value=r.index[-12].date(), key=f"{ctx}_evd"))
    m = data.history(P.MKT)[0]["Close"].pct_change().dropna()
    x = risk.event_study(r, m, dt)
    if x is None:
        st.info("There is not enough data around this date in the chosen period. Pick a later event or a longer period in the sidebar.")
        return
    t = ui.theme()
    d = x["table"]
    fig = go.Figure()
    fig.add_bar(x=d.Day, y=d["Abnormal %"], name="Abnormal return", marker_color=t["other"])
    fig.add_scatter(x=d.Day, y=d["CAR %"], name="Cumulative (CAR)", line=dict(color=t["gold"], width=2.5))
    fig.add_vline(x=0, line=dict(color=t["muted"], dash="dot"))
    ui.show(ui.layout(fig, 330, y="%", x="Trading days from the event"), f"{ctx}_ev")
    sig = x["p"] < .05
    ui.note(f"Around {ui.day(x['day'])}, {U.short(symbol)} moved <b>{x['car']:+.1%}</b> beyond what the market move explains (t = {x['t']:.2f}). "
            + ("That is statistically clear, so the event carried news for this asset." if sig else
               "That is within normal noise, which is consistent with an efficient market."))


def markov_block(r, ctx):
    k = risk.markov(r)
    a, b = st.columns([3, 2])
    with a:
        ui.heat(k["P"], 280, False, ".0%", key=f"{ctx}_mk")
        st.caption("Rows: today. Columns: tomorrow. Down and up mean a move of more than 0.5%.")
    with b:
        ui.metrics([("Today", k["now"]), ("Chance of up tomorrow", ui.fmt(k["next"]["Up"], d=0)), ("Long-run share of up days", ui.fmt(k["steady"]["Up"], d=0))], 3)
        ui.note("Tomorrow depends on today to a visible degree." if k["chi2_p"] < .05 else
                "Tomorrow's move is close to independent of today's, so this chain has little trading value.")


# ---------------------------------------------------------------- Trading
def t_trading(symbol, df, meta, ctx):
    p, _, rf, cost = settings()
    c = st.columns([3, 1.4, 1.4, 1.6], vertical_alignment="bottom")
    with c[0]:
        rule = ui.select("Strategy", list(strategies.INFO), "Filtered crossover (project)", "tr_rule")
    with c[1]:
        stop = ui.slide("Stop-loss %", 0, 25, 0, "tr_stop", help="0 means no stop-loss")
    with c[2]:
        vt = ui.slide("Risk target %", 0, 40, 0, "tr_vt", 5, help="Cuts position size when volatility is above this. 0 means full size.")
    with c[3]:
        short = ui.switch("Allow short selling", False, "tr_sh")
    prm = dict(strategies.DEFAULTS[rule])
    if prm:
        with st.expander("Rule settings"):
            lab = {"fast": ("Short average", 3, 60), "slow": ("Long average", 10, 250), "low": ("Buy below RSI", 10, 45),
                   "high": ("Sell above RSI", 50, 90), "n": ("Look-back days", 5, 252), "k": ("Band width", 1.0, 4.0)}
            for col, (n, v) in zip(st.columns(max(len(prm), 2)), prm.items()):
                with col:
                    prm[n] = ui.slide(lab[n][0], lab[n][1], lab[n][2], v, f"tr_{rule[:4]}_{n}")
    if prm.get("fast", 0) >= prm.get("slow", 1):
        st.warning("The short average must be shorter than the long average.")
        return
    st.caption(strategies.INFO[rule])
    start = P._start(df, p)
    d, s, hold, tl = strategies.backtest(df, rule, start, prm, cost, stop / 100, vt / 100, short, rf=rf)
    ui.metrics([("Strategy return", ui.fmt(s["Total return"])), ("Buy and hold", ui.fmt(hold["Total return"])),
                ("Sharpe", f"{ui.fmt(s['Sharpe'], 'num', 2)} vs {ui.fmt(hold['Sharpe'], 'num', 2)}", None, "Strategy against buy and hold"),
                ("Worst fall", f"{ui.fmt(s['Max drawdown'], d=0)} vs {ui.fmt(hold['Max drawdown'], d=0)}"),
                ("Trades", f"{s['Trades']}"), ("Win rate", ui.fmt(s["Win rate"], d=0))])
    ch = np.sign(d["Pos"]).diff().fillna(np.sign(d["Pos"]))
    marks = [(i, "buy" if v > 0 else "sell") for i, v in ch.items() if v != 0]
    over = [f"SMA {prm['fast']}", f"SMA {prm['slow']}"] if "fast" in prm else (["Bollinger"] if rule.startswith("Boll") else ["Supertrend"] if rule == "Supertrend" else [])
    pane = ["MACD", "RSI"] if rule.startswith("Filtered") else ["MACD"] if rule == "MACD" else ["RSI"] if rule.startswith("RSI") else []
    tvchart.chart(df[df.index >= d.index[0]], U.get(symbol).name, "Candles", over, pane, markers=marks if len(marks) <= 150 else None, ohlc=meta.ohlc, height=440,
                  log=bool(d.Close.max() > 3 * d.Close.min()))
    t = ui.theme()
    ui.lines(pd.DataFrame({"Strategy": d.Equity, "Buy and hold": d.Hold}), cols={"Strategy": t["gold"], "Buy and hold": t["other"]}, h=300, y="Growth of ₹1", key=f"{ctx}_eq")
    better = s["Sharpe"] > hold["Sharpe"]
    ui.note(f"After costs of {cost:.2%} per trade side, the rule {'beat' if better else 'did not beat'} buy and hold on return for risk. It was invested "
            f"{s['Time invested']:.0%} of the time{' and had the smaller worst fall' if s['Max drawdown'] > hold['Max drawdown'] else ''}. "
            f"Current position: <b>{'invested' if d.Want.iloc[-1] > 0 else 'short' if d.Want.iloc[-1] < 0 else 'in cash'}</b>.")
    tabs = st.tabs(["All strategies", "Trades", "Robustness"], key=f"{ctx}_trt")
    with tabs[0]:
        cmp_ = P.compare(symbol, p, cost, rf)
        ui.table(cmp_, pct=["Total return", "CAGR", "Volatility", "Max drawdown", "Time invested", "Win rate"],
                 num={k: 2 for k in ("Sharpe", "Sharpe first 60%", "Sharpe last 40%", "Hold Sharpe last 40%")})
        b, hd = P.best_rule(symbol, p, cost, rf)
        ok = b["Sharpe last 40%"] > hd["Sharpe last 40%"]
        ui.note(f"<b>{b.Strategy}</b> looked best in the first 60% of the period. In the last 40%, which it had not seen, its Sharpe was {b['Sharpe last 40%']:.2f} "
                f"against {hd['Sharpe last 40%']:.2f} for holding, so the edge {'held up' if ok else 'did not hold up'}.")
    with tabs[1]:
        if len(tl):
            ui.table(tl[::-1], num={"Return %": 2}, height=300)
        else:
            st.info("This rule made no trades in the period.")
    with tabs[2]:
        ui.heat(strategies.sensitivity(df, start, cost, rf), 320, True, ".2f", key=f"{ctx}_sens")
        st.caption("Sharpe ratio of the crossover rule. Rows: short average. Columns: long average. A rule you can trust stays green across neighbouring settings.")


# ---------------------------------------------------------------- Portfolio
def t_portfolio(symbol, df, meta, ctx):
    p, h, rf, _ = settings()
    base = [s for s in st.session_state.get("basket", []) if s != symbol] or [s for s in U.CORE_BANKS if s != symbol]
    with_ = st.multiselect("Combine with", choices((symbol,)), key=ui._key(f"pf_{symbol}", None, base[:6]), format_func=lambda s: f"{U.get(s).name} ({U.get(s).cls})", max_selections=7)
    if not with_:
        st.info("An efficient frontier needs at least two assets. Add one above.")
        return
    good, bad = P.usable([symbol, *with_], p)
    ui.skipped(list(bad))
    if len(good) < 2:
        return
    px, *_ = data.panel(good, p)
    r = data.simple_returns(px)
    mu, S = r.mean() * D, r.cov() * D
    from . import portfolio as PF
    W, T = PF.build_all(mu, S, rf, px)
    frontier_figure(mu, S, T, W, rf, 0.0, 1.0, f"{ctx}_fr")
    a, b = st.columns([2, 3])
    with a:
        ui.table(T.reset_index(), pct=["Return", "Risk"], num={"Sharpe": 2})
    with b:
        w = W.copy()
        w.index = [U.short(s) for s in w.index]
        ui.table(w.rename_axis("Asset").reset_index(), pct=list(W.columns))
    w = W["Maximum Sharpe"].get(symbol, 0)
    ui.note(f"Using past average returns, the maximum Sharpe portfolio holds <b>{w:.0%}</b> in {U.short(symbol)}. The Portfolio page goes further: it uses the forecast, the "
            "VAR results and the GARCH risk outlook instead of past averages alone.")


def frontier_figure(mu, S, T, W, rf, lo, hi, key, h=470, show_cloud=True):
    from . import portfolio as PF
    t = ui.theme()
    fr, _ = P.frontier(mu, S, lo, hi)
    fig = go.Figure()
    if 0 <= lo and hi < .999:
        full, _ = P.frontier(mu, S, 0.0, 1.0)
        fig.add_scatter(x=full.Risk, y=full.Return, mode="lines", line=dict(color=t["other"], width=2), name="Frontier without the limit", hovertemplate="Risk %{x:.1%}, return %{y:.1%}<extra></extra>")
    if show_cloud and lo >= 0 and len(mu) > 2:
        c = PF.cloud(mu.to_numpy(), S.to_numpy(), rf, 1500, hi=max(hi, 1 / len(mu) + .05))
        fig.add_scattergl(x=c.Risk, y=c.Return, mode="markers", marker=dict(size=4, color=t["other"], opacity=.35), name="Random mixes", hoverinfo="skip")
    if len(fr):
        fig.add_scatter(x=fr.Risk, y=fr.Return, mode="lines", line=dict(color=t["series"][1], width=3), name="Efficient frontier", hovertemplate="Risk %{x:.1%}, return %{y:.1%}<extra></extra>")
    ms = T.loc["Maximum Sharpe"]
    vols = np.sqrt(np.diag(S))
    xm = max(vols.max(), T.Risk.max(), ms.Risk) * 1.12
    if ms.Return > rf:
        fig.add_scatter(x=[0, xm], y=[rf, rf + ms.Sharpe * xm], mode="lines", line=dict(color=t["gold"], width=1.5, dash="dash"), name="Capital market line", hoverinfo="skip")
    fig.add_scatter(x=vols, y=mu, mode="markers+text", text=[U.short(s) for s in mu.index], textposition="top center", textfont=dict(color=t["muted"], size=11),
                    marker=dict(size=9, color=t["panel"], line=dict(width=2, color=t["muted"])), name="Single assets", hovertemplate="%{text}: risk %{x:.1%}, return %{y:.1%}<extra></extra>")
    for n, sy, col in (("Minimum risk", "diamond", t["series"][3]), ("Maximum Sharpe", "star", t["gold"]), ("Equal weight", "square", t["series"][2])):
        if n in T.index:
            fig.add_scatter(x=[T.loc[n, "Risk"]], y=[T.loc[n, "Return"]], mode="markers", name=n, marker=dict(size=15 if sy == "star" else 12, symbol=sy, color=col, line=dict(width=2, color=t["panel"])),
                            hovertemplate=f"{n}: risk %{{x:.1%}}, return %{{y:.1%}}<extra></extra>")
    ui.layout(fig, h, y="Expected return a year", x="Risk (volatility a year)", pct=True)
    fig.update_xaxes(tickformat=".0%", range=[0 if ms.Return > rf else None, xm] if ms.Return > rf else None)
    fig.update_layout(hovermode="closest")
    ui.show(fig, key)


# ---------------------------------------------------------------- ML
def t_ml(symbol, df, meta, ctx):
    ah = ui.pick("Predict the direction over", ["1 day", "5 days", "21 days"], "5 days", "ml_a")
    with ui.busy("Training three models..."):
        m = P.direction(symbol, int(ah.split()[0]))
    if m is None:
        st.info("This needs at least 250 usable trading days.")
        return
    ml_block(symbol, m, ah, ctx)


def ml_block(symbol, m, ah, ctx):
    t = ui.theme()
    r = m["table"].set_index("Model").loc[m["best"]]
    ui.metrics([("Chance of a rise", ui.fmt(m["prob"], d=0), None, f"{m['best']}, next {ah}"), ("Chosen model", m["best"]), ("Test AUC", f"{m['auc']:.3f}", None, "0.50 is a coin toss"),
                ("Test accuracy", ui.fmt(r.Accuracy)), ("Always guessing the usual direction", ui.fmt(m["baseline"])), ("Reliability", {"None": "Not proven"}.get(m["reliability"], m["reliability"]))])
    ui.note({"None": f"These models did not predict {U.short(symbol)}'s direction better than chance on unseen data, so this probability gets almost no weight in the verdict. This is normal for daily share prices and agrees with Point 1 of the project.",
             "Weak": "There is a slight edge on unseen data, but it is within what luck can produce. It gets a small weight in the verdict.",
             "Useful": "The model beat chance on unseen data by a clear margin. Keep checking, because such edges often fade."}[m["reliability"]])
    ui.table(m["table"], pct=["Accuracy", "Baseline", "Sensitivity", "Specificity", "Precision", "F1", "Accuracy at cut-off", "Chance of rise now"], num={"Validation AUC": 3, "Test AUC": 3, "Youden cut-off": 3})
    a, b = st.columns(2)
    with a:
        roc_fig({k: v["roc"] for k, v in m["models"].items()}, f"{ctx}_roc")
    with b:
        i = m["importance"]
        ui.bars(i.Feature, i["AUC drop"], 360, "Drop in test AUC when shuffled", horizontal=True, signed=True, key=f"{ctx}_imp", text=False)
    tabs = st.tabs(["Gain and lift", "Confusion matrix", "Tree rules", "Data split"], key=f"{ctx}_mlt")
    x = m["models"][m["best"]]
    with tabs[0]:
        gain_fig(x["gain"], ctx)
    with tabs[1]:
        c1, c2 = st.columns(2)
        for c, s, ti in ((c1, x["s5"], "Cut-off 0.50"), (c2, x["sy"], f"Youden cut-off {x['cut']:.2f}")):
            with c:
                st.markdown(f"**{ti}**")
                confusion(s, ("Fall", "Rise"), f"{ctx}_{ti[:3]}")
    with tabs[2]:
        st.code(m["rules"], language=None)
    with tabs[3]:
        ui.table(pd.DataFrame(m["split"], columns=["Part", "From", "To", "Days", "Share of rises"]), pct=["Share of rises"])


def roc_fig(rocs, key, h=360):
    t = ui.theme()
    fig = go.Figure()
    for (n, (f, r)), c in zip(rocs.items(), t["series"]):
        fig.add_scatter(x=f, y=r, name=n, line=dict(color=c, width=2))
    fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(color=t["other"], dash="dot", width=1), name="Coin toss")
    ui.layout(fig, h, y="Sensitivity", x="1 - specificity")
    fig.update_layout(hovermode="closest")
    ui.show(fig, key)


def gain_fig(g, ctx):
    t = ui.theme()
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        fig.add_scatter(x=[0, *g["Share contacted"]], y=[0, *g.Gain], name="Model", mode="lines+markers", line=dict(color=t["gold"], width=2), marker=dict(size=8))
        fig.add_scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color=t["other"], dash="dot", width=1))
        ui.layout(fig, 300, y="Gain", x="Share of cases, best first", pct=True)
        fig.update_xaxes(tickformat=".0%")
        ui.show(fig, f"{ctx}_gain")
    with b:
        fig = go.Figure(go.Bar(x=g["Share contacted"], y=g.Lift, marker_color=t["series"][1]))
        fig.add_hline(y=1, line=dict(color=t["other"], dash="dot"))
        ui.layout(fig, 300, False, "Lift", "Share of cases, best first")
        fig.update_xaxes(tickformat=".0%")
        ui.show(fig, f"{ctx}_lift")


def confusion(s, names, key):
    m = pd.DataFrame([[s["TN"], s["FP"]], [s["FN"], s["TP"]]], index=[f"Actual {n.lower()}" for n in names], columns=[f"Predicted {n.lower()}" for n in names])
    ui.heat(m, 240, False, ",.0f", key=key)
    st.caption(f"Accuracy {s['Accuracy']:.1%}, sensitivity {s['Sensitivity']:.1%}, specificity {s['Specificity']:.1%}, precision {s['Precision']:.1%}, F1 {s['F1']:.2f}")


# ---------------------------------------------------------------- Bank ratios
def t_ratios(symbol, df, meta, ctx):
    bank_block(symbol, ctx)


def bank_block(symbol, ctx):
    a, q, ql = banks.annual(), banks.quarterly(), P.bank_quality()
    x, y = a[a.Symbol == symbol], q[q.Symbol == symbol]
    l, pv, z, w = x.iloc[-1], x.iloc[-2], y.iloc[-1], y.iloc[-5]
    rank = int(ql.Score.rank(ascending=False)[symbol])
    ui.metrics([("Return on assets", f"{l.ROA:.2f}%", f"{l.ROA - pv.ROA:+.2f} pts"), ("Return on equity", f"{l.ROE:.1f}%", f"{l.ROE - pv.ROE:+.1f} pts"),
                ("Net interest margin", f"{l['Net interest margin']:.2f}%", f"{l['Net interest margin'] - pv['Net interest margin']:+.2f} pts"),
                ("Gross NPA", f"{z.GNPA:.2f}%", f"{z.GNPA - w.GNPA:+.2f} pts", None), ("Net NPA", f"{z.NNPA:.2f}%", f"{z.NNPA - w.NNPA:+.2f} pts", None),
                ("Quality rank", f"{rank} of {len(ql)}", None, "Average rank on eight profitability, asset quality and capital ratios")])
    st.caption(f"Yearly ratios: {l.Year}, change on {pv.Year}. NPA: {z.Quarter}, change over a year (lower is better). Standalone results from Screener.in, taken 22-23 Dec 2026.")
    c1, c2 = st.columns(2)
    t = ui.theme()
    nm = U.short(symbol)
    med = a[a.Symbol != symbol].groupby("Year").ROA.median()
    with c1:
        ui.lines(pd.DataFrame({nm: x.set_index("Year").ROA, "Peer median": med}), cols={nm: t["gold"], "Peer median": t["other"]}, h=300, y="Return on assets, %", key=f"{ctx}_roa")
    mq = q[q.Symbol != symbol].groupby("Date").GNPA.median()
    with c2:
        ui.lines(pd.DataFrame({nm: y.set_index("Date").GNPA, "Peer median": mq}), cols={nm: t["gold"], "Peer median": t["other"]}, h=300, y="Gross NPA, %", key=f"{ctx}_npa")
    d, roa, peer, yr = banks.dupont(symbol)
    st.markdown(f"**Why is its return on assets {roa:.2f}% when peers average {peer:.2f}%?** ({yr})")
    fig = go.Figure(go.Waterfall(x=["Peer average", *d.Part, nm], y=[peer, *d["Effect on ROA"], 0], measure=["absolute"] + ["relative"] * len(d) + ["total"],
                                 increasing_marker_color=t["up"], decreasing_marker_color=t["down"], totals_marker_color=t["series"][1], connector_line_color=t["line"],
                                 text=[f"{peer:.2f}", *[f"{v:+.2f}" for v in d["Effect on ROA"]], f"{roa:.2f}"], textposition="outside", textfont_color=t["text"], cliponaxis=False))
    ui.show(ui.layout(fig, 320, False, "% of average assets"), f"{ctx}_dup")
    worst, best = d.loc[d["Effect on ROA"].idxmin()], d.loc[d["Effect on ROA"].idxmax()]
    ui.note(f"Against its peers, <b>{worst.Part.lower()}</b> costs {nm} the most ({worst['Effect on ROA']:+.2f} points) and <b>{best.Part.lower()}</b> helps the most ({best['Effect on ROA']:+.2f} points). "
            "The ML drivers page shows which of these matter for next year's profit.")


# ---------------------------------------------------------------- Fundamentals
def t_fund(symbol, df, meta, ctx):
    with ui.busy("Getting company facts..."):
        i = data.fundamentals(symbol)
    if not i:
        st.info("Valuation data comes live from Yahoo Finance and is not reachable right now. Try again when you are online.")
        return
    g = lambda k: i.get(k) if isinstance(i.get(k), (int, float)) else None
    n = lambda v, d=2: ui.fmt(v, "num", d)
    ui.metrics([("Market value", f"₹{ui.inr(g('marketCap') / 1e7)} cr" if g("marketCap") else "n/a"), ("Price to earnings", n(g("trailingPE"))), ("Price to book", n(g("priceToBook"))),
                ("EV / EBITDA", n(g("enterpriseToEbitda")) if not U.is_bank(symbol) else "Not used for banks"), ("Return on equity", ui.fmt(g("returnOnEquity"))),
                ("Earnings per share", n(g("trailingEps")))])
    st.caption("Multiples tell you what the market pays for each rupee of profit or book value. Compare them only with similar companies.")
    if U.is_bank(symbol):
        ui.note("For banks, price to book against return on equity is the most useful pair. Altman Z, Beneish M and Piotroski F are not shown because they were designed for non-financial companies.")
        return
    from .quality import scores
    with ui.busy("Reading financial statements..."):
        fs = data.statements(symbol)
        s = scores(fs, g("marketCap")) if fs else None
    if s is None or not len(s):
        st.info("The financial statements needed for the quality scores are not available for this company.")
    else:
        st.dataframe(s, hide_index=True)


# ---------------------------------------------------------------- Verdict
def t_verdict(symbol, df, meta, ctx):
    p, h, rf, cost = settings()
    with ui.busy("Weighing the evidence from every tool..."):
        v = P.verdict(symbol, p, h, rf, cost)
    verdict_block(symbol, v, h, ctx)


def verdict_block(symbol, v, h, ctx):
    hz = next(k for k, x in HORIZONS.items() if x == h)
    st.html(f'<div style="display:flex;gap:1.2rem;align-items:center;flex-wrap:wrap">{ui.verdict_tag(v["label"])}<span class="bs-sub">Score {v["score"]:+.2f} on a scale of -1 to +1 · '
            f'{v["confidence"]} confidence · next {hz.removeprefix('1 ')} · prices to {ui.day(v["as_of"])}</span></div>')
    t = v["table"].sort_values("Points")
    a, b = st.columns([2, 3])
    with a:
        ui.bars(list(t.Evidence), t.Points, 330, "Contribution to the score", horizontal=True, signed=True, key=f"{ctx}_vd")
    with b:
        ui.text_table(["Evidence", "Score", "Trust", "Why"], [(r.Evidence, f"{r.Score:+.2f}", "High" if r.Trust >= .75 else "Medium" if r.Trust >= .5 else "Low", r.Why) for r in v["table"].itertuples()])
    up, dn = t.iloc[-1], t.iloc[0]
    ui.note(f"The strongest support comes from <b>{up.Evidence.lower()}</b>" + (f" and the main concern is <b>{dn.Evidence.lower()}</b>." if dn.Points < -.015 else ", and no check is clearly negative.") +
            " Models that did not prove themselves on unseen data have low trust and count for little. This is evidence for study, not personal investment advice.")
