"""Analyse: Banks, Forecast, Econometrics and Risk for the whole analysis set."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import banks, credit, data, econ, pipeline as P, risk, tools, ui
from core import universe as U
from core.config import HORIZONS


def chosen(minimum=1):
    """The analysis set, limited to assets with enough data."""
    b = list(st.session_state.get("basket", []))
    p, h, rf, cost = tools.settings()
    if not b:
        st.info("Your analysis set is empty. Add assets in the sidebar or from Markets.")
        st.stop()
    with ui.busy("Loading prices..."):
        good, bad = P.usable(b, p)
    ui.skipped(list(bad))
    if len(good) < minimum:
        st.info(f"This page needs at least {minimum} asset{'s' if minimum > 1 else ''} with enough history. Add more in the sidebar.")
        st.stop()
    return good, p, h, rf, cost


def each(symbols, fn, text):
    """Runs a slow step for every asset with visible progress."""
    out, bar = {}, st.progress(0.0, text=text)
    for i, s in enumerate(symbols):
        bar.progress(i / len(symbols), text=f"{text} {U.short(s)}")
        out[s] = fn(s)
    bar.empty()
    return out


def pick_asset(symbols, key):
    return ui.pick("Look closer at", symbols, symbols[0], key, format_func=U.short)


def hz_name(h):
    return next(k for k, v in HORIZONS.items() if v == h)


# ---------------------------------------------------------------- Banks
def banks_page():
    ui.page("Banks", "Banks", "annual and quarterly results of ten banks.", "a quality score for the Portfolio, ML drivers and Recommendation stages.")
    q = P.bank_quality()
    core = [s for s in U.CORE_BANKS]
    top, low = q.index[0], q.index[-1]
    best = q.loc[core].Score.idxmax()
    ui.note(f"Among the ten banks, <b>{U.short(top)}</b> scores highest and {U.short(low)} lowest. Of the four project banks, <b>{U.short(best)}</b> leads, helped by "
            f"a return on assets of {q.loc[best, 'ROA']:.2f}% and net NPA of {q.loc[best, 'Net NPA']:.2f}%.")
    d = q.reset_index()
    d = d[["Bank", "Score"] + [x for x in d if x not in ("Bank", "Score", "Symbol")]]
    ui.table(d, num={k: 2 for k in d.columns}, height=392, Score=st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f"))
    st.caption("Percentages. Annual figures are FY26 and quarterly figures are September 2026. The score is the average rank on eight measures.")
    tabs = st.tabs(["One bank", "Side by side", "All ratios"])
    with tabs[0]:
        s = ui.pick("Bank", list(q.index), "INDIANB.NS", "bk_s", format_func=U.short, label_visibility="collapsed")
        tools.bank_block(s, "bk")
    with tabs[1]:
        a, k = banks.annual(), banks.quarterly()
        yr = ["ROA", "ROE", *banks.RATIOS]
        qr = ["Gross NPA", "Net NPA", "Provision cover", "Profit margin", "Interest spread"]
        c = st.columns([2, 3], vertical_alignment="bottom")
        with c[0]:
            m = ui.select("Ratio", yr + qr, "ROA", "bk_m")
        with c[1]:
            w = st.multiselect("Banks", list(q.index), key=ui._key("bk_w", None, core + ["SBIN.NS", "HDFCBANK.NS"]), format_func=U.short)
        if w:
            src, ix = (a, "Year") if m in yr else (k, "Date")
            v = src[src.Symbol.isin(w)].pivot(index=ix, columns="Symbol", values=m)[w]
            ui.lines(v, ui.name_map(w), 420, m + ", %", key="bk_l")
        info = {**banks.RATIOS, **banks.Q_RATIOS}
        if m in info:
            st.caption(info[m][0] + ".")
    with tabs[2]:
        a = banks.annual()
        ui.table(a[["Bank", "Year", "ROA", "ROE", *banks.RATIOS]], num={c: 2 for c in ["ROA", "ROE", *banks.RATIOS]}, height=420)
        st.caption("Your team can add CASA and CRAR in data/bank_extra_ratios.csv. They then join the ML drivers automatically.")
        ex = banks.extra()
        if len(ex):
            st.dataframe(ex, hide_index=True)
    ui.next_step("Forecast")


# ---------------------------------------------------------------- Forecast
def forecast_page():
    ui.page("Forecast", "Forecast", "daily prices from Markets.", "an expected return for each asset and how far to trust it.")
    syms, p, h, rf, _ = chosen()
    F = each(syms, lambda s: P.forecast(s, p, h), "Testing nine models on")
    rows = [(U.short(s), f["best"], f["last"], f["target"], f["expected"], f["low"], f["high"], max(f["lead"], 0), {"None": "Not proven"}.get(f["skill"], f["skill"])) for s, f in F.items()]
    T = pd.DataFrame(rows, columns=["Asset", "Best model", "Now", f"In {hz_name(h)}", "Expected change", "Range low", "Range high", "Lead over random walk", "Trust"])
    ok = [r[0] for r in rows if r[-1] != "Not proven"]
    ui.note((f"At least one model beat the random walk by 2% or more for <b>{', '.join(ok)}</b>. " if ok else "<b>No model beat a simple random walk by 2% or more for any asset.</b> ") +
            "Forecasts that did not earn trust are still shown, but they get no weight when the portfolio is built.")
    ui.table(T, pct=["Expected change", "Lead over random walk"], num={c: 2 for c in T.columns})
    st.caption(f"Range: 95% of outcomes under the model, {hz_name(h)} ahead. Change the horizon in the sidebar.")
    t = ui.theme()
    fig = go.Figure()
    for i, (s, f) in enumerate(F.items()):
        lo, hi = f["low"] / f["last"] - 1, f["high"] / f["last"] - 1
        fig.add_scatter(x=[lo, hi], y=[U.short(s)] * 2, mode="lines", line=dict(color=t["other"], width=6), showlegend=i == 0, name="95% range", hovertemplate="%{x:.1%}<extra></extra>")
        fig.add_scatter(x=[f["expected"]], y=[U.short(s)], mode="markers", marker=dict(size=13, color=t["gold"], line=dict(width=2, color=t["panel"])), showlegend=i == 0, name="Expected",
                        hovertemplate="%{x:.1%}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=t["muted"], width=1))
    ui.layout(fig, 130 + 44 * len(F), x="Change from today's price")
    a, z = min(f["low"] / f["last"] for f in F.values()) - 1, max(f["high"] / f["last"] for f in F.values()) - 1
    fig.update_xaxes(tickformat=".0%", showgrid=True, range=[a - (z - a) * .04, z + (z - a) * .04])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(hovermode="closest")
    ui.show(fig, "fc_rng")
    st.header("One asset in detail")
    s = pick_asset(syms, "fc_s")
    df, m = data.history(s)
    tools.t_forecast(s, df, m, "fp")
    ui.next_step("Econometrics")


# ---------------------------------------------------------------- Econometrics
def econ_page():
    ui.page("Econometrics", "Econometrics", "returns and forecasts.", "how assets move together and a system-based return view.")
    syms, p, h, rf, _ = chosen(2)
    use = syms if P.MKT in syms else syms + [P.MKT]
    use = use[:8]
    nm = ui.name_map(use)
    with ui.busy("Testing how the set moves together..."):
        try:
            s = P.system(use, p, h)
        except Exception:
            s = None
    if s is None:
        st.warning("The joint model could not be fitted for this mix. Try a longer period or fewer assets.")
    else:
        ui.metrics([("Model chosen", s["use"]), ("Long-run links found", str(s["rank"]), None, "Johansen trace test, 5% level"), ("Lags", str(s["lag"]), None, "Lowest AIC"),
                    ("System stable", "Yes" if s["stable"] else "No")])
        why = (f"Johansen found <b>{s['rank']} long-run link{'s' if s['rank'] > 1 else ''}</b>, so prices tend to return to a shared path. VECM keeps that information." if s["use"] == "VECM" else
               "Johansen found <b>no long-run link</b> strong enough at the 5% level, so a VECM would be wrong here. A VAR on returns captures the short-run effects.")
        o = s.get("oos")
        tail = ""
        if o is not None:
            g = [nm[x] for x in o.index if o[x] < .99]
            tail = f" On the last 60 days it was at least 1% more accurate than 'no change' for {', '.join(g)}, so it gets a small weight there in the portfolio." if g else " On the last 60 days it did not beat 'no change', so it gets no weight in the portfolio."
        ui.note(why + tail)
        tabs = st.tabs(["Short and long run (ARDL)", "Shocks (impulse response)", "VAR and VECM", "Cointegration", "Who leads whom", "Distributed lag"])
        with tabs[0]:
            c = st.columns([2, 3], vertical_alignment="bottom")
            with c[0]:
                y = ui.select("Asset to explain", syms, syms[0], "ec_y", format_func=U.short)
            fo = [x for x in ["^NSEI", "INR=X", "^NSEBANK", "GC=F", "BZ=F", U.VIX.symbol] if x != y]
            with c[1]:
                xs = st.multiselect("Factors", fo, key=ui._key("ec_xs", None, fo[:2]), format_func=lambda x: U.get(x).name, max_selections=3)
            good, bad = P.usable([x for x in xs if x != y], p)
            ui.skipped(list(bad))
            if good:
                tools.ardl_block(y, good, p, "ep")
            if st.button("Compare all assets in the set", icon=":material/table_chart:"):
                st.session_state["ec_all"] = True
            if st.session_state.get("ec_all") and good:
                rows = []
                for x in syms:
                    f = [g for g in good if g != x]
                    if not f:
                        continue
                    a = P.ardl(x, f, p)
                    rows.append((U.short(x), "ARDL" + str(a["order"]).replace(",)", ")"), a["F"], a["lower"], a["upper"], a["verdict"], a["ect"], *[a["short_run"].get(g, np.nan) for g in good]))
                ui.table(pd.DataFrame(rows, columns=["Asset", "Model", "Bounds F", "Lower 5%", "Upper 5%", "Result", "Error correction", *[f"Same-day effect of {U.short(g)}" for g in good]]))
        with tabs[1]:
            c = st.columns(2)
            with c[0]:
                imp = ui.select("A surprise 1-SD rise in", use, P.MKT, "ir_i", format_func=U.short)
            with c[1]:
                rs = ui.select("Effect on", [x for x in use if x != imp], next(x for x in use if x != imp), "ir_r", format_func=U.short)
            i, j = use.index(imp), use.index(rs)
            y, e = s["irf"][:, j, i], s["irf_se"][:, j, i]
            t = ui.theme()
            x = list(range(len(y)))
            fig = go.Figure()
            fig.add_scatter(x=x, y=y + 1.96 * e, line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=x, y=y - 1.96 * e, line=dict(width=0), fill="tonexty", fillcolor=t["gold"] + "33", name="95% band", hoverinfo="skip")
            fig.add_scatter(x=x, y=y, name="Response", line=dict(color=t["gold"], width=2.5), mode="lines+markers", marker=dict(size=8))
            fig.add_hline(y=0, line=dict(color=t["muted"], width=1))
            ui.show(ui.layout(fig, 340, y="Return, %", x="Days after the surprise"), "irf")
            last = max([k for k in x if abs(y[k]) > 1.96 * e[k]], default=None)
            ui.note(f"A typical surprise in {nm[imp]} moves {nm[rs]} by <b>{y[0]:+.2f}%</b> on the day. " +
                    (f"The effect is no longer distinguishable from zero after day {last}, so information is absorbed quickly." if last is not None else "The effect is not distinguishable from zero.") +
                    " The order of the assets affects same-day effects.")
            fv = s["fevd"].rename(index=nm, columns=nm)
            st.markdown("**What explains each asset's surprises after 10 days?**")
            ui.heat(fv, 120 + 40 * len(fv), False, ".0%", key="fevd")
        with tabs[2]:
            cols = {"VAR forecast": s["var_cum"]}
            if "vecm_cum" in s:
                cols["VECM forecast"] = s["vecm_cum"]
            d = pd.DataFrame(cols).rename(index=nm)
            st.markdown(f"**Expected change over {min(h, 63)} trading days**")
            ui.table(d.rename_axis("Asset").reset_index(), pct=list(cols))
            if "alpha" in s:
                st.markdown("**Error correction:** how strongly each asset closes a long-run gap each day")
                al, ap = s["alpha"].rename(index=nm), s["alpha_p"].rename(index=nm)
                z = al.join(ap, rsuffix=" p-value")
                ui.table(z.rename_axis("Asset").reset_index(), num={k: 4 for k in z.columns})
                st.markdown("**Long-run relationship** (weights on log prices)")
                ui.table(s["beta"].rename(index=nm).rename_axis("Asset").reset_index())
            with st.expander("VAR coefficients and p-values"):
                ren = lambda x: x.rename(columns=nm, index=lambda v: v.split(".", 1)[0].replace("L", "Lag ") + " " + nm.get(v.split(".", 1)[-1], "") if v.startswith("L") and "." in v else "Constant")
                ui.table(ren(s["var_params"]).rename_axis("Term").reset_index())
                ui.table(ren(s["var_pvalues"]).rename_axis("p-values").reset_index())
        with tabs[3]:
            a = s["adf"].copy()
            a["Series"] = a["Series"].map(nm)
            ui.table(a)
            st.caption("I(1) means the price wanders but its daily change is stable, which is what cointegration tests need.")
            ui.table(s["johansen"], num={"Trace": 2, "5% critical": 2, "Max-eigen": 2, "5% critical ": 2})
        with tabs[4]:
            px, *_ = data.panel(use, p)
            with ui.busy("Running causality tests..."):
                g = econ.granger(px, 2).rename(index=nm, columns=nm)
            t = ui.theme()
            z = g.to_numpy(float)
            fig = go.Figure(go.Heatmap(z=np.where(np.isnan(z), np.nan, (z < .05).astype(float)), x=list(g.columns), y=list(g.index), colorscale=[[0, t["raised"]], [1, t["gold"]]], zmin=0, zmax=1,
                                       text=[["" if np.isnan(v) else f"{v:.3f}" for v in r] for r in z], texttemplate="%{text}", xgap=2, ygap=2, showscale=False, hoverinfo="skip"))
            ui.layout(fig, 120 + 42 * len(g), False, "Leads", "Follows")
            fig.update_yaxes(autorange="reversed")
            ui.show(fig, "granger")
            st.caption("p-values of Granger tests with two lags. Gold cells are below 0.05: past moves of the row asset help predict the column asset. With many pairs, about one in twenty is gold by chance.")
        with tabs[5]:
            c = st.columns(2)
            with c[0]:
                y = ui.select("Asset", syms, syms[0], "ky_y", format_func=U.short)
            with c[1]:
                x = ui.select("Driver", [z for z in use if z != y], next(z for z in ([P.MKT] + use) if z != y), "ky_x", format_func=U.short)
            px, *_ = data.panel([y, x], p)
            k = econ.koyck(px, y, x)
            ui.metrics([("Lambda", f"{k['lambda']:.3f}", None, "Speed at which the effect fades. Near 0 means almost immediate."), ("Same-day effect", f"{k['short_run']:.2f}"), ("Long-run effect", ui.fmt(k["long_run"], "num", 2)),
                        ("Mean lag", f"{k['mean_lag']:.2f} days" if k["valid"] else "None"), ("Lambda p-value", f"{k['lambda_p']:.3f}")])
            ui.note((f"The effect fades by a factor of {k['lambda']:.2f} each day, with an average delay of {k['mean_lag']:.2f} days." if k["valid"] and k["lambda_p"] < .05 else
                     "Lambda is not clearly above zero, so there is <b>no delayed effect</b>: the driver's news is priced the same day.") + " This is the Koyck distributed lag model on daily returns.")
    ui.next_step("Risk")


# ---------------------------------------------------------------- Risk
def risk_page():
    ui.page("Risk", "Risk", "returns, and market links from Econometrics.", "a volatility outlook and correlations for the Portfolio stage.")
    top = st.tabs(["Market risk", "Credit risk: borrowers", "Credit risk: insurance lapse"])
    with top[0]:
        market_risk()
    with top[1]:
        credit_page()
    with top[2]:
        lapse_page()
    ui.next_step("Portfolio")


def market_risk():
    syms, p, h, rf, _ = chosen()
    R = each(syms, lambda s: P.risk_of(s, p, h, rf), "Measuring risk of")
    rows = []
    for s, k in R.items():
        m, g = k["measures"], k["garch"]
        rows.append((U.short(s), m["Annual return"], m["Variance"], m["Volatility"], g["annual"], m["Max drawdown"], m["VaR 95% (1 day)"], m["Expected shortfall 95%"], m.get("Beta"), m["Sharpe"], m.get("Treynor"),
                     m.get("Jensen's alpha"), m["Sortino"], m.get("Information ratio"), m.get("M-squared")))
    c = ["Asset", "Return a year", "Variance", "Volatility", "Volatility outlook", "Worst fall", "VaR 95%", "Expected shortfall", "Beta", "Sharpe", "Treynor", "Jensen's alpha", "Sortino", "Information ratio", "M-squared"]
    T = pd.DataFrame(rows, columns=c)
    safe, best = T.loc[T["Volatility outlook"].idxmin()], T.loc[T.Sharpe.idxmax()]
    ui.note(f"<b>{safe.Asset}</b> has the lowest expected volatility ({safe['Volatility outlook']:.0%} a year). <b>{best.Asset}</b> paid the most for each unit of risk (Sharpe {best.Sharpe:.2f}).")
    ui.table(T, pct=["Return a year", "Volatility", "Volatility outlook", "Worst fall", "VaR 95%", "Expected shortfall", "Jensen's alpha", "M-squared"], num={"Variance": 3, "Beta": 2, "Sharpe": 2, "Treynor": 2, "Sortino": 2, "Information ratio": 2})
    tabs = st.tabs(["Fair price of risk (CAPM)", "Correlation", "Factors (APT)", "Stress test", "One asset in detail"])
    mk = data.history(P.MKT)[0]
    t = ui.theme()
    with tabs[0]:
        ms = R[syms[0]]["measures"]
        rm = ms.get("Market return")
        if rm is not None:
            b = T.Beta.astype(float)
            fig = go.Figure()
            hi = max(b.max(), 1) * 1.15
            fig.add_scatter(x=[0, hi], y=[rf, rf + hi * (rm - rf)], mode="lines", line=dict(color=t["gold"], width=2), name="Security market line")
            cl = ui.colors(syms)
            fig.add_scatter(x=b, y=T["Return a year"], mode="markers+text", text=T.Asset, textposition=["top center" if k % 2 == 0 else "bottom center" for k in b.rank(method="first").astype(int)], textfont_color=t["text"], name="Assets", marker=dict(size=12, color=[cl[s] for s in syms], line=dict(width=2, color=t["panel"])))
            ui.layout(fig, 400, y="Return a year", x="Beta", pct=True)
            fig.update_layout(hovermode="closest")
            ui.show(fig, "sml")
            up = T[T["Jensen's alpha"] > 0].Asset.tolist()
            ui.note(f"Assets above the line returned more than their market risk required. Here that is <b>{', '.join(up) or 'none of them'}</b>. The gap to the line is Jensen's alpha.")
        rows = []
        for s in syms:
            if s != P.MKT and len(mk):
                k = risk.capm(R[s]["returns"], mk.Close.pct_change().dropna(), rf)
                rows.append((U.short(s), k["alpha"], k["alpha_p"], k["beta"], k["beta_se"], k["r2"]))
        if rows:
            ui.table(pd.DataFrame(rows, columns=["Asset", "Alpha a year", "Alpha p-value", "Beta", "Std error", "R-squared"]), pct=["Alpha a year"])
            st.caption("CAPM regression with HAC (Newey-West) standard errors. Alpha is only convincing when its p-value is below 0.05.")
    with tabs[1]:
        if len(syms) < 2:
            st.info("Add a second asset to see correlations.")
        else:
            px, *_ = data.panel(syms, p)
            k = data.simple_returns(px).corr().rename(index=ui.name_map(syms), columns=ui.name_map(syms))
            ui.heat(k, 130 + 44 * len(k), False, ".2f", zmin=0, zmax=1, key="corr") if k.min().min() >= 0 else ui.heat(k, 130 + 44 * len(k), True, ".2f", zmin=-1, zmax=1, key="corr2")
            v = k.where(np.triu(np.ones(k.shape), 1).astype(bool)).stack()
            ui.note(f"The closest pair is <b>{' and '.join(v.idxmax())}</b> ({v.max():.2f}). The best diversifying pair is <b>{' and '.join(v.idxmin())}</b> ({v.min():.2f}).")
    with tabs[2]:
        s = ui.pick("Asset", syms, syms[0], "apt_s", format_func=U.short)
        fo = [x for x in ["^NSEI", "INR=X", U.VIX.symbol, "GC=F", "BZ=F", "GILT5YBEES.NS"] if x != s]
        fs = st.multiselect("Market factors", fo, key=ui._key("apt_f", None, ["^NSEI", "INR=X", U.VIX.symbol]), format_func=lambda x: U.get(x).name)
        good, bad = P.usable(fs, p)
        ui.skipped(list(bad))
        if good:
            fx = pd.concat({U.short(x): data.history(x)[0].Close.pct_change() for x in good if x != s}, axis=1, sort=True)
            a, r2, n = risk.factor_model(R[s]["returns"], fx)
            ui.table(a, num={"Sensitivity": 4, "Std error": 4, "p-value": 4})
            sig = [r.Factor for r in a.itertuples() if r[4] < .05 and r.Factor != "Alpha (daily)"]
            ui.note(f"These factors explain <b>{r2:.0%}</b> of {U.short(s)}'s daily moves. " + (f"The ones that clearly matter are {', '.join(sig)}." if sig else "None is statistically clear.") + " The rest is specific to the asset and can be diversified.")
    with tabs[3]:
        w = pd.Series(1 / len(syms), index=syms)
        amt = ui.number("Portfolio value (₹)", 1000, 1000000000, 100000, "st_a", 10000)
        b = pd.Series({s: R[s]["measures"].get("Beta", 1.0) for s in syms})
        z, pb = risk.stress(w, b, None, amt)
        ui.table(z, num={"Nifty 50 move %": 0, "Portfolio effect %": 1, "Effect ₹": 0})
        st.caption(f"Equal weights, combined beta {pb:.2f}. Real losses in a crash are often larger, because correlations rise.")
    with tabs[4]:
        s = pick_asset(syms, "rk_s")
        df, m = data.history(s)
        tools.t_risk(s, df, m, "rp")


def credit_page():
    st.markdown("A bank earns its margin by lending, so its largest risk is a borrower who does not repay. This scores borrowers with the project's German Credit data (800 applicants).")
    fair = ui.switch("Leave out age and marital status (fair lending)", False, "cr_f")
    with ui.busy("Training credit models..."):
        m = P.credit_model(fair)
    tabs = st.tabs(["Score an applicant", "Model comparison", "What drives default"])
    with tabs[0]:
        r = credit.raw()
        op = lambda c: sorted(r[c].unique())
        with st.form("cr_form"):
            c = st.columns(3)
            v = {"CHK_ACCT": c[0].selectbox("Checking account", op("CHK_ACCT")), "Credit History": c[0].selectbox("Credit history", op("Credit History")),
                 "Balance in Savings A/C": c[0].selectbox("Savings balance", op("Balance in Savings A/C")), "Employment": c[1].selectbox("Employment", op("Employment")),
                 "Job": c[1].selectbox("Job", op("Job"), index=op("Job").index("skilled")), "Marital status": c[1].selectbox("Marital status", op("Marital status"), index=op("Marital status").index("Single"), disabled=fair),
                 "Duration": c[2].number_input("Loan duration (months)", 4, 72, 24), "Credit Amount": c[2].number_input("Loan amount (DM)", 250, 20000, 3000, 250),
                 "Install_rate": c[2].slider("Instalment rate (1 low to 4 high)", 1, 4, 3), "Age": c[0].number_input("Age", 18, 80, 35, disabled=fair),
                 "Other installment": c[1].selectbox("Other instalment plans", [0, 1], format_func=lambda x: "Yes" if x else "No"), "Num_Credits": c[2].number_input("Existing credits", 1, 4, 1), "Present Resident": 3}
            go_ = st.form_submit_button("Score this applicant", type="primary")
        if go_:
            st.session_state["cr_v"] = v
        if "cr_v" in st.session_state:
            pr, co = credit.predict_one(m, st.session_state["cr_v"])
            band = ("Approve", "Favourable") if pr >= .84 else (("Approve after review", "Neutral") if pr >= m["cut"] else ("Refer to a specialist", "Unfavourable"))
            ui.metrics([("Chance of being a good borrower", ui.fmt(pr)), ("Decision", band[0]), ("Cut-off (Youden)", f"{m['cut']:.2f}")])
            co = co[co.abs() > 1e-9].sort_values()
            if len(co):
                ui.bars(list(co.index), co, 90 + 34 * len(co), "Effect on the score", horizontal=True, signed=True, key="cr_c")
            st.caption("Half of the applicants in the lowest band repaid in the test sample, so refer them for checks rather than rejecting automatically.")
    with tabs[1]:
        ui.table(m["table"], pct=["Accuracy", "Good accepted", "Bad rejected", "Precision", "F1"], num={"AUC": 3})
        a, b = st.columns(2)
        with a:
            tools.roc_fig(m["roc"], "cr_roc")
        with b:
            cut = ui.slide("Cut-off for approval", .30, .95, round(m["cut"], 2), "cr_cut", .01)
            from core.ml import score
            tools.confusion(score(m["y_test"], m["p_test"], cut), ("Bad", "Good"), "cr_cm")
        tools.gain_fig(m["gain"], "cr")
        ui.note("The forest has a slightly higher AUC, but the <b>logistic regression</b> is about as accurate and can explain each decision. Moving its cut-off from 0.50 to about 0.70 roughly doubles the share of bad borrowers it rejects. SMOTE did not raise the AUC.")
    with tabs[2]:
        a, b = st.columns(2)
        with a:
            st.markdown("**Odds of being a good borrower** (below 1 lowers them)")
            ui.table(m["odds"], num={"Odds ratio": 2, "p-value": 4})
        with b:
            st.markdown("**Random forest importance**")
            ui.bars(list(m["importance"].index[:9]), m["importance"].iloc[:9], 340, pct=True, horizontal=True, key="cr_imp")
        st.code(m["rules"], language=None)


def lapse_page():
    st.markdown("Insurers face a similar risk: customers who stop paying premiums. These are the results of the project's Concentrix case study (24,305 policies, 8.0% lapsed).")
    tabs = st.tabs(["Findings", "Models", "Contact planner", "Use your own data"])
    with tabs[0]:
        d = credit.LAPSE_GROUPS
        ui.bars(list(d.Group), d["Lapse rate %"] / 100, 330, "Lapse rate", pct=True, horizontal=True, key="lp_g")
        ui.note("<b>Payment mode</b> and <b>auto-debit</b> matter most. Customers paying yearly, or without auto-debit, lapse several times more often. Moving them to monthly auto-debit is the clearest opportunity, though the data shows a link, not proof of cause.")
    with tabs[1]:
        d = credit.LAPSE_MODELS
        ui.table(d, pct=["Accuracy", "Sensitivity", "Specificity", "Precision"], num={"CV AUC": 3, "Test AUC": 3, "Cut-off": 3, "F1": 3})
        c = credit.LAPSE_CM
        a, b = st.columns([2, 3])
        with a:
            ui.heat(pd.DataFrame([[c["TN"], c["FP"]], [c["FN"], c["TP"]]], ["Paid", "Lapsed"], ["Predicted paid", "Predicted lapse"]), 260, False, ",.0f", key="lp_cm")
        with b:
            ui.note(f"The random forest finds <b>{c['TP'] / (c['TP'] + c['FN']):.0%}</b> of customers who lapse. Only {c['TP'] / (c['TP'] + c['FP']):.0%} of those it flags do lapse, so about "
                    f"{c['FP'] / (c['TP'] + c['FP']):.0%} would have paid anyway. Contact should therefore be cheap, such as a reminder message.")
    with tabs[2]:
        c = st.columns(3)
        with c[0]:
            n = ui.number("Policies due", 100, 10000000, 10000, "lp_n", 1000)
        with c[1]:
            prem = ui.number("Average premium (₹)", 500, 1000000, 10000, "lp_p", 500)
        with c[2]:
            sv = ui.slide("Lapses prevented by contact %", 0, 100, 20, "lp_s")
        cost = ui.number("Cost per contact (₹)", 0, 5000, 50, "lp_c", 10)
        k = int(n * .2)
        rows = []
        for r in credit.LAPSE_CONTACT.itertuples(index=False):
            saved = n * .08 * prem * r[2] / 100 * sv / 100
            rows.append((r[0], k, r[1], r[2], saved, k * cost, saved - k * cost))
        d = pd.DataFrame(rows, columns=["Approach", "Customers contacted", "Lapsing customers reached %", "Lapsing premium reached %", "Premium saved ₹", "Contact cost ₹", "Net benefit ₹"])
        ui.table(d, num={"Premium saved ₹": 0, "Contact cost ₹": 0, "Net benefit ₹": 0, "Lapsing customers reached %": 1, "Lapsing premium reached %": 1})
        b = d.loc[d["Net benefit ₹"].idxmax()]
        ui.note(f"Contacting the top 20%, the <b>{b.Approach.lower()}</b> gives the larger net benefit (₹{ui.inr(b['Net benefit ₹'])}). It uses the reach rates found in the case. The share prevented is your assumption.")
    with tabs[3]:
        st.markdown("Upload a table with a yes/no outcome column, such as Lapsed 0/1. The same three models are trained on it. The file is used for this session only.")
        f = st.file_uploader("Excel or CSV file", type=["csv", "xlsx"])
        if f:
            try:
                d = pd.read_csv(f) if f.name.lower().endswith("csv") else pd.read_excel(f)
            except Exception:
                st.error("This file could not be read. Save it again as .xlsx or .csv and retry.")
                return
            two = [c for c in d.columns if d[c].nunique() == 2]
            if not two:
                st.error("No column has exactly two values, so there is no yes/no outcome to predict.")
                return
            c = st.columns(3)
            y = c[0].selectbox("Outcome column", two)
            pos = c[1].selectbox("Value that means yes", sorted(d[y].dropna().astype(str).unique(), reverse=True))
            drop = c[2].multiselect("Columns to leave out", [x for x in d.columns if x != y], help="Leave out IDs and anything known only after the outcome.")
            if st.button("Train models", type="primary"):
                try:
                    with ui.busy("Training..."):
                        T, roc, imp, base = credit.train_table(d.drop(columns=drop).dropna(subset=[y]), y, pos)
                    ui.table(T, num={k: 3 for k in T.columns})
                    a, b = st.columns(2)
                    with a:
                        tools.roc_fig(roc, "up_roc")
                    with b:
                        ui.bars(list(imp.index), imp, 360, pct=True, horizontal=True, key="up_imp")
                    st.caption(f"Share of 'yes' in the data: {base:.1%}. An AUC above 0.95 usually means a column gives the answer away.")
                except ValueError as e:
                    st.error(str(e))
