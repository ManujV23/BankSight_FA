"""Decide: Portfolio, Trading, ML drivers, Recommendation and Report."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import banks, data, pipeline as P, portfolio as PF, report, risk, strategies, tools, ui
from core import universe as U
from core.config import TRADING_DAYS as D
from views.flow import chosen, each, hz_name

RULES = ["Maximum Sharpe", "Minimum risk", "Risk parity", "Equal weight", "Your risk level", "Mean reversion", "Maximum return"]


def pf_settings():
    s = st.session_state
    return {"view": s.get("k_pf_view", "Blended view"), "cov": s.get("k_pf_cov", "GARCH outlook"), "short": s.get("k_pf_short", False),
            "cap": s.get("k_pf_cap", 40) / 100, "A": float(s.get("k_pf_A", 4)), "tilt": s.get("k_pf_tilt", 2.0) / 100, "rule": s.get("k_pf_rule", "Maximum Sharpe")}


def current(syms, p, h, rf):
    """The portfolio that every later stage uses."""
    c = pf_settings()
    b = P.build_portfolio(syms, p, h, rf, c["view"], c["cov"], c["short"], c["cap"], c["A"], c["tilt"])
    rule = c["rule"] if c["rule"] in b["W"] else b["W"].columns[0]
    return b, rule, b["W"][rule], c


def prepare(syms, p, h, rf):
    each(syms, lambda s: (P.forecast(s, p, h), P.risk_of(s, p, h, rf)), "Gathering forecast and risk for")


def portfolio_page():
    ui.page("Portfolio", "Portfolio", "expected returns (Forecast, Econometrics), risk (GARCH, correlations) and bank quality.", "weights for Trading and Recommendation.")
    syms, p, h, rf, _ = chosen(2)
    prepare(syms, p, h, rf)
    c = st.columns([2.2, 2, 1.6, 1.6], vertical_alignment="bottom")
    with c[0]:
        ui.select("Expected return from", P.VIEWS, "Blended view", "pf_view")
    with c[1]:
        ui.select("Risk from", ["GARCH outlook", "Historical"], "GARCH outlook", "pf_cov")
    with c[2]:
        ui.slide("Most in one asset %", 20, 100, 40, "pf_cap", 5)
    with c[3]:
        ui.slide("Risk aversion", 1, 10, 4, "pf_A", help="1 is adventurous, 10 is very cautious. Used by 'Your risk level'.")
    c = st.columns([2.2, 2, 3.2], vertical_alignment="bottom")
    with c[0]:
        ui.slide("Bank quality tilt %", 0.0, 5.0, 2.0, "pf_tilt", .5, help="Adds up to this much to the expected return of the best-scoring bank and takes it from the weakest.")
    with c[1]:
        ui.switch("Allow short selling", False, "pf_short")
    with ui.busy("Optimising..."):
        b, rule, w, cfg = current(syms, p, h, rf)
    W, T = b["W"], b["table"]
    rule = ui.pick("Portfolio to carry forward", [r for r in RULES if r in W], "Maximum Sharpe", "pf_rule")
    w, s = W[rule], T.loc[rule]
    ui.metrics([("Expected return", ui.fmt(s.Return)), ("Risk", ui.fmt(s.Risk)), ("Sharpe", f"{s.Sharpe:.2f}"), (f"Most in {U.short(w.idxmax())}", ui.fmt(w.max(), d=0)),
                ("Risk against equal weight", ui.fmt(s.Risk - T.loc["Equal weight", "Risk"], d=1))])
    a, d = st.columns([3, 2])
    with a:
        tools.frontier_figure(b["er"]["Expected return"], b["cov"], T, W, rf, b["lo"], b["cap"], "pf_fr")
    with d:
        o = w.sort_values(ascending=False)
        o = o[o.abs() > .001]
        ui.bars([U.short(x) for x in o.index], o, 470, "Weight", pct=True, horizontal=True, signed=bool((o < 0).any()), key="pf_w", color=[ui.colors(syms)[x] for x in o.index])
    big = b["er"]["Expected return"].idxmax()
    ui.note(f"<b>{rule}</b> puts {', '.join(f'{v:.0%} in {U.short(k)}' for k, v in w.sort_values(ascending=False).items() if v > .005)}. {U.short(big)} has the highest expected return. "
            f"The {b['cap']:.0%} limit per asset stops the optimiser from betting everything on one estimate. These are estimates, not promises.")
    tabs = st.tabs(["How returns were estimated", "All portfolios", "Risk-free mix", "Goals", "Performance", "Attribution", "Factors", "Range of outcomes"])
    with tabs[0]:
        e = b["er"].rename(index=U.short).rename_axis("Asset").reset_index()
        ui.table(e, pct=[x for x in e.columns if x != "Asset"])
        ui.note("Each row shows the ingredients. The forecast and the VAR/VECM view only get weight if they did better than simple alternatives on unseen data. What is left is split equally between the historical average and CAPM.")
        cv = b["cov"].rename(index=U.short, columns=U.short)
        st.markdown("**Covariance matrix used** (per year)")
        ui.heat(cv, 130 + 42 * len(cv), False, ".3f", key="pf_cv")
    with tabs[1]:
        ui.table(T.reset_index(), pct=["Return", "Risk"], num={"Sharpe": 2})
        z = W.rename(index=U.short).rename_axis("Asset").reset_index()
        ui.table(z, pct=list(W.columns))
        tf = PF.tangency_free(b["er"]["Expected return"].to_numpy(), b["cov"].to_numpy(), rf)
        with st.expander("What if short selling had no limits?"):
            ui.table(pd.DataFrame({"Asset": [U.short(x) for x in syms], "Weight": tf}), pct=["Weight"])
            st.caption("The formula's answer without limits is often extreme, which is why it is not recommended.")
    with tabs[2]:
        y, er, ev = PF.capital_allocation(s.Return, s.Risk, rf, cfg["A"])
        ui.metrics([(f"In {rule}", ui.fmt(y, d=0)), (f"In risk-free at {rf:.1%}", ui.fmt(1 - y, d=0)), ("Return of the mix", ui.fmt(er)), ("Risk of the mix", ui.fmt(ev))])
        ui.note(f"With risk aversion {cfg['A']:.0f}, the best mix holds <b>{max(min(y, 1), 0):.0%}</b> in the risky portfolio and the rest in a safe asset such as Treasury bills." +
                (" A figure above 100% would mean borrowing to invest, which magnifies losses." if y > 1 else "") + " Everyone can hold the same risky portfolio and only change this split (the separation property).")
    with tabs[3]:
        goals(b, syms, p, h, rf)
    with tabs[4]:
        performance(b, w, rule, rf)
    with tabs[5]:
        attribution(b, w)
    with tabs[6]:
        ui.table(PF.factor_scores(b["px"]).rename(index=U.short).rename_axis("Asset").reset_index(), pct=["12-1 month momentum", "Volatility", "Distance from 200-day average"], num={"Factor score": 2})
        st.caption("Ranks the set on momentum, low volatility and trend. A positive score is better than the set's average.")
        m, z = PF.mean_reversion(b["px"])
        ui.table(pd.DataFrame({"Asset": [U.short(x) for x in z.index], "Distance from 60-day average (SD)": z.values, "Mean reversion weight": m}), pct=["Mean reversion weight"], num={"Distance from 60-day average (SD)": 2})
    with tabs[7]:
        c = st.columns(2)
        with c[0]:
            amt = ui.number("Amount (₹)", 1000, 1000000000, 100000, "sim_a", 10000)
        with c[1]:
            yr = ui.slide("Years", 1, 10, 3, "sim_y")
        q, loss = PF.simulate(s.Return, s.Risk, yr, amt)
        t = ui.theme()
        fig = go.Figure()
        for lo, hi, al, n in (("5%", "95%", "22", "90% of cases"), ("25%", "75%", "44", "Middle 50%")):
            fig.add_scatter(x=q.index, y=q[hi], line=dict(width=0), showlegend=False, hoverinfo="skip")
            fig.add_scatter(x=q.index, y=q[lo], line=dict(width=0), fill="tonexty", fillcolor=t["gold"] + al, name=n, hoverinfo="skip")
        fig.add_scatter(x=q.index, y=q["50%"], line=dict(color=t["gold"], width=2.5), name="Middle case")
        ui.show(ui.layout(fig, 340, y="Value, ₹", x="Years"), "sim")
        e = q.iloc[-1]
        ui.note(f"In 3,000 simulated futures, ₹{ui.inr(amt)} became between <b>₹{ui.inr(e['5%'])}</b> and <b>₹{ui.inr(e['95%'])}</b> in 90% of cases after {yr} years. {loss:.0%} ended below the starting amount. "
                "It assumes the expected return and risk above stay true, which is optimistic.")
    ui.next_step("Trading")


def goals(b, syms, p, h, rf):
    st.markdown("Set three goals. Goal programming finds the mix that comes closest, in order of priority.")
    c = st.columns(4)
    mu = b["er"]["Expected return"]
    vol = pd.Series(np.sqrt(np.diag(b["cov"])), index=mu.index)
    beta = pd.Series({s: P.risk_of(s, p, h, rf)["measures"].get("Beta", 1.0) for s in syms})
    with c[0]:
        r = ui.slide("Return at least %", 0, 60, int(round(mu.mean() * 100)), "gp_r")
    with c[1]:
        v = ui.slide("Volatility at most %", 5, 80, int(round(vol.mean() * 95)), "gp_v")
    with c[2]:
        bt = ui.slide("Beta at most", .1, 2.5, 1.0, "gp_b", .1)
    with c[3]:
        f = ui.select("Most important", ["Return", "Volatility", "Beta"], "Return", "gp_p")
    pri = {"Return": (100, 10, 1), "Volatility": (10, 100, 1), "Beta": (10, 1, 100)}[f]
    g = PF.goal_program(mu.to_numpy(), vol.to_numpy(), beta.to_numpy(), r / 100, v / 100, bt, pri, b["cap"])
    if g is None:
        st.info("No mix fits these limits. Raise the most allowed in one asset.")
        return
    w, t = g
    a, d = st.columns(2)
    with a:
        ui.table(t, num={"Target": 3, "Achieved": 3, "Missed by": 3})
    with d:
        ui.table(pd.DataFrame({"Asset": [U.short(s) for s in mu.index], "Weight": w}), pct=["Weight"])
    st.caption("Volatility here is the weighted average of the assets, so true portfolio risk is lower. The top priority dominates the others (close to pre-emptive goal programming).")


def performance(b, w, rule, rf):
    r = data.simple_returns(b["px"])
    m = data.history(P.MKT)[0].Close.pct_change().dropna()
    pr, eq = r @ w, r.mean(axis=1)
    g = pd.DataFrame({rule: (1 + pr).cumprod(), "Equal weight ": (1 + eq).cumprod(), "Nifty 50": (1 + m.reindex(r.index).fillna(0)).cumprod()})
    t = ui.theme()
    ui.lines(g, cols={rule: t["gold"], "Equal weight ": t["series"][2], "Nifty 50": t["other"]}, h=340, y="Growth of ₹1", key="pf_g")
    k = {"Return a year": "Annual return", "Volatility": "Volatility", "Sharpe": "Sharpe", "Treynor": "Treynor", "Jensen's alpha": "Jensen's alpha", "Sortino": "Sortino", "Information ratio": "Information ratio",
         "M-squared": "M-squared", "Worst fall": "Max drawdown", "Upside capture": "Upside capture", "Downside capture": "Downside capture"}
    rows = []
    for n, x in ((rule, pr), ("Equal weight", eq), ("Nifty 50", m.reindex(r.index).dropna())):
        z = risk.measures(x, m, rf)
        rows.append([n] + [z.get(v) / 100 if "capture" in q and z.get(v) is not None else z.get(v) for q, v in k.items()])
    ui.table(pd.DataFrame(rows, columns=["Portfolio", *k]), pct=["Return a year", "Volatility", "Jensen's alpha", "M-squared", "Worst fall", "Upside capture", "Downside capture"],
             num={"Sharpe": 2, "Treynor": 2, "Sortino": 2, "Information ratio": 2})
    st.caption("How today's weights would have done over the chosen history. The weights were built with this same history, so it flatters the result.")


def attribution(b, w):
    c = st.columns(2)
    with c[0]:
        by = ui.pick("Group by", ["Bank type or asset class", "Each asset"], "Bank type or asset class", "at_g")
    with c[1]:
        pd_ = ui.pick("Over the last", ["3 months", "6 months", "1 year"], "1 year", "at_p")
    n = {"3 months": 63, "6 months": 126, "1 year": 252}[pd_]
    px = b["px"].tail(n + 1)
    r = px.iloc[-1] / px.iloc[0] - 1
    psu = {"INDIANB.NS", "PNB.NS", "BANKINDIA.NS", "CENTRALBK.NS", "SBIN.NS", "BANKBARODA.NS"}
    grp = [U.short(s) if by == "Each asset" else ("Public sector banks" if s in psu else "Private banks") if U.is_bank(s) else U.get(s).cls for s in w.index]
    t, act = PF.attribution(w, pd.Series(1 / len(w), index=w.index), r, pd.Series(grp, index=w.index))
    ui.table(t, pct=[x for x in t.columns if x != "Group"])
    ui.note(f"Against an equal-weight benchmark, the portfolio would have earned <b>{act:+.1%}</b> over {pd_}: {t.Allocation.sum():+.1%} from choosing groups, {t.Selection.sum():+.1%} from choosing assets inside groups and "
            f"{t.Interaction.sum():+.1%} from both together (Brinson-Fachler).")


# ---------------------------------------------------------------- Trading
def trading_page():
    ui.page("Trading", "Trading", "the weights from Portfolio.", "tested rules and current positions for Recommendation.")
    syms, p, h, rf, cost = chosen()
    if len(syms) > 1:
        prepare(syms, p, h, rf)
        b, rule, w, _ = current(syms, p, h, rf)
    else:
        rule, w = "Single asset", pd.Series([1.0], index=syms)
    C = each(syms, lambda s: P.compare(s, p, cost, rf), "Testing eight strategies on")
    rows, best = [], {}
    for s in syms:
        a, hd = P.best_rule(s, p, cost, rf)
        best[s] = a.Strategy
        pos = strategies.position(data.history(s)[0], a.Strategy).iloc[-1]
        rows.append((U.short(s), a.Strategy, a["Sharpe first 60%"], a["Sharpe last 40%"], hd["Sharpe last 40%"], "Yes" if a["Sharpe last 40%"] > hd["Sharpe last 40%"] else "No", "Invested" if pos > 0 else "In cash"))
    T = pd.DataFrame(rows, columns=["Asset", "Best rule (first 60%)", "Sharpe, first 60%", "Sharpe, last 40%", "Holding, last 40%", "Beat holding?", "Position now"])
    n = (T["Beat holding?"] == "Yes").sum()
    ui.note(f"The rule that looked best early on went on to beat simply holding for <b>{n} of {len(T)}</b> assets. " +
            ("Picking rules by past results did not work reliably here, so use them to control risk, not to chase return." if n <= len(T) / 2 else "That is encouraging, but it is still one period of history."))
    ui.table(T, num={k: 2 for k in T.columns})
    if len(syms) > 1:
        st.header("The portfolio with trading rules")
        c = st.columns([3, 2], vertical_alignment="bottom")
        with c[0]:
            how = ui.select("Apply to every holding", ["Best rule for each asset", *strategies.INFO], "Best rule for each asset", "tp_r")
        fr = {s: data.history(s)[0] for s in syms}
        lw = w.clip(lower=0)
        lw = lw / lw.sum()
        start = P._start(fr[syms[0]], p)
        a, hold = strategies.portfolio_backtest(fr, lw, best if how.startswith("Best") else how, start, cost, rf)
        A, H = strategies.summary(a, rf), strategies.summary(hold, rf)
        t = ui.theme()
        ui.metrics([("With rules", ui.fmt(A["Total return"])), ("Just holding", ui.fmt(H["Total return"])), ("Sharpe", f"{A['Sharpe']:.2f} vs {H['Sharpe']:.2f}"), ("Worst fall", f"{A['Max drawdown']:.0%} vs {H['Max drawdown']:.0%}")])
        ui.lines(pd.DataFrame({"With rules": (1 + a).cumprod(), "Just holding": (1 + hold).cumprod()}), cols={"With rules": t["gold"], "Just holding": t["other"]}, h=340, y="Growth of ₹1", key="tp_l")
        st.caption(f"Weights: {rule} portfolio, positive holdings only, rebalanced daily. Costs {cost:.2%} a side." + (" 'Best rule for each asset' was chosen using part of this same history, so its line is flattering." if how.startswith("Best") else ""))
    st.header("One asset in detail")
    s = ui.pick("Look closer at", syms, syms[0], "tr_s", format_func=U.short)
    df, m = data.history(s)
    tools.t_trading(s, df, m, "tp")
    ui.next_step("ML drivers")


# ---------------------------------------------------------------- ML
def ml_page():
    ui.page("ML drivers", "ML drivers", "bank ratios, prices and the portfolio.", "culprits, opportunities and bank quality, which tilt the portfolio and feed the verdict.")
    tabs = st.tabs(["Bank performance: culprits and opportunities", "Share price direction"])
    with tabs[0]:
        driver_tab()
    with tabs[1]:
        syms, *_ = chosen()
        s = ui.pick("Asset", syms, syms[0], "ml_s", format_func=U.short)
        df, m = data.history(s)
        tools.t_ml(s, df, m, "mp")
        if st.button("Compare all assets in the set", key="ml_allb", icon=":material/table_chart:"):
            st.session_state["ml_all"] = True
        if st.session_state.get("ml_all"):
            M = each(syms, P.direction, "Training models for")
            ui.table(pd.DataFrame([(U.short(k), v["best"], v["auc"], v["table"].set_index("Model").loc[v["best"], "Accuracy"], v["baseline"], v["prob"], {"None": "Not proven"}.get(v["reliability"], v["reliability"]))
                                   for k, v in M.items() if v], columns=["Asset", "Model", "Test AUC", "Accuracy", "Baseline", "Chance of rise, 5 days", "Reliability"]), pct=["Accuracy", "Baseline", "Chance of rise, 5 days"])
    ui.next_step("Recommendation")


def driver_tab():
    c = st.columns([2, 3], vertical_alignment="bottom")
    with c[0]:
        lv = ui.pick("Explain", ["Next year's return on assets", "Next quarter's profit margin"], "Next year's return on assets", "dr_l")
    with ui.busy("Learning from ten banks..."):
        d = P.drivers("annual" if "year" in lv else "quarterly")
    opts = list(P.bank_quality().index)
    with c[1]:
        s = ui.pick("Bank", opts, "INDIANB.NS", "dr_s", format_func=U.short, wrap=True)
    t, unit = banks.diagnose(s, d)
    T = d["table"]
    nm = U.short(s)
    bad, good, op = t[t.Role == "Culprit"], t[t.Role == "Strength"].sort_values("Effect", ascending=False), t[t.Opportunity > .005].sort_values("Opportunity", ascending=False)
    ui.metrics([("Main culprit", bad.iloc[0].Parameter if len(bad) else "None stands out", None, "Holds the bank back most against its peers"), ("Main strength", good.iloc[0].Parameter if len(good) else "None"),
                ("Biggest opportunity", op.iloc[0].Parameter if len(op) else "None", None, "Largest gain from reaching the top quarter of banks"), ("Strongest driver for all banks", T.iloc[0].Parameter)])
    a, b = st.columns(2)
    with a:
        st.markdown(f"**What helps and hurts {nm}** (effect on {unit})")
        z = t[t.Role != "Unclear"].sort_values("Effect")
        ui.bars(list(z.Parameter), z.Effect, 340, horizontal=True, signed=True, key="dr_e")
    with b:
        st.markdown(f"**Gain if {nm} reached the top quarter of banks**")
        z = op if len(op) else t.head(1)
        ui.bars(list(z.Parameter), z.Opportunity, 340, horizontal=True, key="dr_o", color=ui.theme()["gold"])
    say = []
    if len(bad):
        x = bad.iloc[0]
        say.append(f"<b>{x.Parameter}</b> is {nm}'s main culprit: {x.Bank:.2f}% against a peer median of {x['Peer median']:.2f}%.")
    if len(good):
        x = good.iloc[0]
        say.append(f"Its main strength is <b>{x.Parameter.lower()}</b> ({x.Bank:.2f}% against {x['Peer median']:.2f}%).")
    if len(op):
        x = op.iloc[0]
        say.append(f"The biggest opportunity is <b>{x.Parameter.lower()}</b>: moving to {x['Top-quartile level']:.2f}% goes with about {x.Opportunity:+.2f} points of {'ROA' if d['level'] == 'annual' else 'profit margin'}.")
    ui.note(" ".join(say) + " These are patterns across banks, not proof that changing one ratio alone would have this effect.")
    ui.table(t, num={k: 2 for k in ("Bank", "Peer median", "Top-quartile level")} | {"Effect": 3, "Opportunity": 3})
    with st.expander("How the model learned this, and how good it is"):
        a, b = st.columns(2)
        with a:
            st.markdown("**Strength of each driver** (random forest)")
            ui.bars(list(T.Parameter), T.Strength / 100, 320, pct=True, horizontal=True, key="dr_s1")
        with b:
            ui.table(T[["Parameter", "Direction", "Agrees with theory", "Meaning"]], num={"Direction": 3}, height=320)
        ac = d["accuracy"]
        ui.metrics([("Ridge, R² on later periods", f"{ac['Ridge']:.2f}"), ("Random forest, R²", f"{ac['Random forest']:.2f}"), ("Assuming no change, R²", f"{ac['No change']:.2f}"), ("Test points", str(ac["Tests"]))])
        st.caption("Each test period was predicted using only earlier periods. Bank profitability changes slowly, so 'assuming no change' is a tough benchmark.")
        r = banks.panel_regression()
        st.markdown("**Panel regression:** last year's ratios against this year's ROA")
        ui.table(r["table"], num={"Fixed effect": 3, "FE p-value": 4, "Random effect": 3, "RE p-value": 4})
        st.caption(f"{r['n']} bank-years, {r['banks']} banks. Hausman test p = {r['hausman_p']:.4f}, so {r['choice'].lower()} are preferred. Within R-squared {r['within_r2']:.2f}. Conventional standard errors.")


# ---------------------------------------------------------------- Recommendation
def verdicts(syms, p, h, rf, cost):
    return each(syms, lambda s: P.verdict(s, p, h, rf, cost), "Weighing the evidence for")


def recommend_page():
    ui.page("Recommendation", "Recommendation", "every earlier stage.", "the final view for the Report.")
    syms, p, h, rf, cost = chosen()
    V = verdicts(syms, p, h, rf, cost)
    o = sorted(V, key=lambda s: -V[s]["score"])
    fav, un = [s for s in o if V[s]["label"] == "Favourable"], [s for s in o if V[s]["label"] == "Unfavourable"]
    top = o[0]
    lead = f"The evidence is strongest for <b>{U.short(top)}</b> ({V[top]['label'].lower()}, score {V[top]['score']:+.2f})."
    if un:
        lead += f" It is unfavourable for {', '.join(U.short(s) for s in un)}."
    elif len(o) > 1:
        lead += f" {U.short(o[-1])} ranks last ({V[o[-1]]['score']:+.2f})."
    ui.note(lead + f" View for the next {hz_name(h).removeprefix('1 ')}, using {p} of history.")
    T = pd.DataFrame([{"Asset": U.short(s), "Verdict": {"Favourable": "▲ ", "Unfavourable": "▼ "}.get(V[s]["label"], "● ") + V[s]["label"], "Score": V[s]["score"], "Confidence": V[s]["confidence"],
                       **{r.Evidence: r.Score for r in V[s]["table"].itertuples()}} for s in o])
    ui.table(T, num={k: 2 for k in T.columns})
    st.caption("Scores run from -1 to +1. The total weighs each check by its importance and by how far it can be trusted.")
    if len(syms) > 1:
        st.header("What an investor could consider")
        c = st.columns([2, 2, 3], vertical_alignment="bottom")
        with c[0]:
            prof = ui.pick("Investor type", ["Cautious", "Balanced", "Growth"], "Balanced", "rc_p")
        with c[1]:
            amt = ui.number("Amount (₹)", 1000, 1000000000, 100000, "rc_a", 10000)
        plan, safe, s = allocation(syms, V, p, h, rf, prof)
        q = data.quotes(syms)
        rows = [(U.short(k), V[k]["label"], v, "₹" + ui.inr(v * amt)) for k, v in plan.sort_values(ascending=False).items() if v > .004] + [("Safe asset (Treasury bills or a liquid fund)", "", safe, "₹" + ui.inr(safe * amt))]
        a, b = st.columns([3, 2])
        with a:
            ui.table(pd.DataFrame(rows, columns=["Where", "Verdict", "Share", "Amount"]), pct=["Share"])
        with b:
            ui.metrics([("Expected return", ui.fmt(s[0])), ("Risk", ui.fmt(s[1])), ("Sharpe", ui.fmt(s[2], "num", 2))], 3)
            z = -(s[0] / D - 1.645 * s[1] / np.sqrt(D)) * amt
            ui.note(f"On 95 of 100 days, the loss should stay below about ₹{ui.inr(max(z, 0))}.")
        st.caption({"Cautious": "Starts from the minimum risk portfolio, holds 50% in a safe asset and drops assets with an unfavourable verdict.", "Balanced": "Averages the minimum risk and maximum Sharpe portfolios, holds 25% in a safe asset and halves assets with an unfavourable verdict.",
                    "Growth": "Starts from the maximum Sharpe portfolio, holds 10% in a safe asset and halves assets with an unfavourable verdict."}[prof])
        insights(syms, V, p, h, rf)
    st.header("Why: one asset in detail")
    s = ui.pick("Asset", o, o[0], "rc_s", format_func=U.short, label_visibility="collapsed")
    tools.verdict_block(s, V[s], h, "rc")
    st.warning("This is a study tool. It uses past data and simplified assumptions, and it does not know your finances. Speak to a SEBI-registered adviser before you invest.", icon=":material/info:")
    ui.next_step("Report")


def allocation(syms, V, p, h, rf, prof):
    c = pf_settings()
    b = P.build_portfolio(syms, p, h, rf, c["view"], c["cov"], False, c["cap"], c["A"], c["tilt"])
    W = b["W"]
    w = {"Cautious": W["Minimum risk"], "Balanced": (W["Minimum risk"] + W["Maximum Sharpe"]) / 2, "Growth": W["Maximum Sharpe"]}[prof].copy()
    safe = {"Cautious": .5, "Balanced": .25, "Growth": .1}[prof]
    cut = 0.0 if prof == "Cautious" else .5
    k = pd.Series({s: cut if V[s]["label"] == "Unfavourable" else 1.0 for s in syms})
    w = w * k
    # Money taken out of unfavourable assets goes to the safe asset, not to the others.
    plan = w * (1 - safe)
    safe = 1 - float(plan.sum())
    mu, S = b["er"]["Expected return"], b["cov"]
    r = float(plan @ mu + safe * rf)
    v = float(np.sqrt(plan @ S.loc[plan.index, plan.index] @ plan))
    return plan, safe, (r, v, (r - rf) / v if v > 0 else np.nan)


def insight_list(syms, V, p, h, rf):
    out = []
    q = P.bank_quality()
    bk = [s for s in syms if s in q.index]
    if bk:
        d = P.drivers("annual")
        for s in bk[:4]:
            t, _ = banks.diagnose(s, d)
            bad, op = t[t.Role == "Culprit"], t.sort_values("Opportunity", ascending=False)
            g = t[t.Role == "Strength"].sort_values("Effect", ascending=False)
            room = op.iloc[0].Parameter.lower()
            if len(bad):
                x = bad.iloc[0]
                out.append((U.short(s), f"The main culprit is {x.Parameter.lower()} ({x.Bank:.2f}% against {x['Peer median']:.2f}% for peers)" +
                            (", which is also its largest opportunity." if x.Parameter.lower() == room else f". Its largest opportunity is {room}.")))
            elif len(g):
                x = g.iloc[0]
                out.append((U.short(s), f"No ratio stands out as a culprit. {x.Parameter} is its main strength ({x.Bank:.2f}% against {x['Peer median']:.2f}%), and its largest opportunity is {room}."))
    if len(syms) > 1:
        px, *_ = data.panel(syms, p)
        k = data.simple_returns(px).corr()
        av = float(k.where(np.triu(np.ones(k.shape), 1).astype(bool)).stack().mean())
        out.append(("Diversification", f"The set's average correlation is {av:.2f}. " + ("The assets move together, so adding gold, bonds or another sector would reduce risk more than adding a similar share." if av > .45 else "That is low enough for diversification to help.")))
    hot = [U.short(s) for s in syms if V[s]["risk"]["garch"]["annual"] > V[s]["risk"]["measures"]["Volatility"] * 1.1]
    out.append(("Risk", f"Volatility is expected to be above average for {', '.join(hot)}, so smaller positions make sense." if hot else "Expected volatility is close to or below its long-run average across the set."))
    nf = [U.short(s) for s in syms if V[s]["forecast"]["skill"] == "None"]
    if nf:
        out.append(("Forecasts", f"No model proved itself for {', '.join(nf)}. The case for them rests on risk, quality and past reward, not on a price target."))
    return out


def insights(syms, V, p, h, rf):
    st.header("Key points")
    for a, b in insight_list(syms, V, p, h, rf):
        st.markdown(f"- **{a}:** {b}")


# ---------------------------------------------------------------- Report
def report_page():
    ui.page("Report", "Report", "the results of every stage, with your current settings.", "a document you can submit or share.")
    syms, p, h, rf, cost = chosen()
    st.markdown(f"The report covers **{', '.join(U.short(s) for s in syms)}** with {p} of history and a {hz_name(h)} horizon. It explains what was done, why, the method, the results and the conclusions.")
    key = (tuple(syms), p, h, rf, cost, tuple(pf_settings().values()), st.session_state.get("k_rc_p", "Balanced"), tuple(data.history(s)[1].as_of for s in syms))
    if st.button("Prepare the report", type="primary", icon=":material/description:"):
        with st.status("Preparing the report...", expanded=True) as box:
            st.write("Collecting forecasts, risk and verdicts")
            V = verdicts(syms, p, h, rf, cost)
            st.write("Building the portfolio and trading results")
            c = collect(syms, V, p, h, rf, cost)
            st.write("Writing the Word and Excel files")
            st.session_state["rep"] = (key, report.word(c), report.excel(c))
            box.update(label="Your report is ready", state="complete", expanded=False)
    r = st.session_state.get("rep")
    if r:
        if r[0] != key:
            st.warning("Settings or data have changed since this report was made. Prepare it again to update it.")
        a, b, _ = st.columns([1, 1, 2])
        a.download_button("Download Word report", r[1], "BankSight_Report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", icon=":material/download:", width="stretch")
        b.download_button("Download Excel data", r[2], "BankSight_Data.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", icon=":material/download:", width="stretch")
    st.header("What it contains")
    st.markdown("1. Executive summary\n2. Objective, data and assumptions\n3. Bank fundamentals\n4. Return forecasts\n5. Econometric analysis\n6. Risk analysis, including credit risk\n7. Portfolio construction\n8. Trading strategies\n"
                "9. Machine learning: culprits and opportunities\n10. Recommendation\n11. Limitations and references")


def collect(syms, V, p, h, rf, cost):
    """Everything the report needs, taken from the same functions that draw the pages."""
    c = {"symbols": syms, "period": p, "h": h, "hz": hz_name(h), "rf": rf, "cost": cost, "V": V, "forecast": {s: V[s]["forecast"] for s in syms}, "risk": {s: V[s]["risk"] for s in syms},
         "quality": P.bank_quality(), "drivers": P.drivers("annual"), "panel": banks.panel_regression(), "insights": insight_list(syms, V, p, h, rf), "as_of": min(v["as_of"] for v in V.values()),
         "source": "live" if all(v["source"] == "Live" for v in V.values()) else "saved"}
    c["credit"] = P.credit_model(False)
    c["direction"] = {s: P.direction(s) for s in syms}
    c["rules"] = {s: P.best_rule(s, p, cost, rf) for s in syms}
    good, _ = P.usable([x for x in ("^NSEI", "INR=X")], p)
    c["ardl"] = {}
    for s in syms:
        f = [g for g in good if g != s]
        try:
            c["ardl"][s] = P.ardl(s, f, p) if f else None
        except Exception:
            c["ardl"][s] = None
    if len(syms) > 1:
        try:
            c["system"] = P.system((syms if P.MKT in syms else syms + [P.MKT])[:8], p, h)
        except Exception:
            c["system"] = None
        b, rule, w, cfg = current(syms, p, h, rf)
        prof = st.session_state.get("k_rc_p", "Balanced")
        c.update(portfolio=b, rule=rule, weights=w, cfg=cfg, profile=prof, plan=allocation(syms, V, p, h, rf, prof), frontier=P.frontier(b["er"]["Expected return"], b["cov"], b["lo"], b["cap"])[0],
                 frontier_full=P.frontier(b["er"]["Expected return"], b["cov"], 0.0, 1.0)[0])
    return c
