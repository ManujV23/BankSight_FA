"""Stage 9. Builds the Word report and the Excel data file from the same results shown on screen."""
import io
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from . import banks, credit, data
from . import universe as U
from .config import APP, ASSETS, LIGHT as T, PROJECT, TRADING_DAYS as D

NAVY, GOLD = RGBColor(0x14, 0x21, 0x3A), RGBColor(0x8A, 0x67, 0x18)
pc = lambda x, d=1: "n/a" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"
nm = lambda x, d=2: "n/a" if x is None or not np.isfinite(x) else f"{x:.{d}f}"
day = lambda x: f"{pd.Timestamp(x).day} {pd.Timestamp(x):%b %Y}"
tr = lambda s: {"None": "Not proven"}.get(s, s)


def _fig(w=6.3, h=2.9):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#BBB39F", "axes.labelcolor": T["muted"], "text.color": T["text"], "xtick.color": T["muted"], "ytick.color": T["muted"],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E9E3D5", "axes.axisbelow": True})
    return plt.subplots(figsize=(w, h))


def _png(fig):
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, dpi=190)
    plt.close(fig)
    b.seek(0)
    return b


def _shade(cell, hexv):
    p = cell._tc.get_or_add_tcPr()
    e = OxmlElement("w:shd")
    for k, v in (("w:val", "clear"), ("w:color", "auto"), ("w:fill", hexv)):
        e.set(qn(k), v)
    p.append(e)


class Doc:
    def __init__(self):
        d = self.d = Document()
        s = d.sections[0]
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.right_margin = Cm(2.3)
        s.top_margin = s.bottom_margin = Cm(2.2)
        n = d.styles["Normal"]
        n.font.name, n.font.size = "Calibri", Pt(11)
        n.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        n.paragraph_format.space_after, n.paragraph_format.line_spacing = Pt(7), 1.12
        for i, (z, b) in enumerate(((16, 16), (12.5, 10)), 1):
            h = d.styles[f"Heading {i}"]
            h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Calibri", Pt(z), True, NAVY if i == 1 else GOLD
            r = h.element.rPr.rFonts
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if r.get(qn(a)) is not None:
                    del r.attrib[qn(a)]
            h.paragraph_format.space_before, h.paragraph_format.space_after, h.paragraph_format.keep_with_next = Pt(b), Pt(5), True
        self.f = self.t = 0

    def h(self, x, lv=1):
        self.d.add_heading(x, lv)

    def p(self, x, bold_first=None):
        q = self.d.add_paragraph()
        if bold_first:
            q.add_run(bold_first + " ").bold = True
        q.add_run(x)
        return q

    def li(self, x, b=None):
        q = self.d.add_paragraph(style="List Bullet")
        if b:
            q.add_run(b + ": ").bold = True
        q.add_run(x)
        q.paragraph_format.space_after = Pt(3)

    def cap(self, x, keep=False):
        q = self.d.add_paragraph()
        r = q.add_run(x)
        r.font.size, r.italic, r.font.color.rgb = Pt(9), True, RGBColor(0x5D, 0x6A, 0x82)
        q.paragraph_format.keep_with_next = keep
        q.paragraph_format.space_after = Pt(4 if keep else 9)

    def fig(self, png, title):
        self.f += 1
        self.d.add_picture(png, width=Cm(16.2))
        self.d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        self.d.paragraphs[-1].paragraph_format.keep_with_next = True
        self.cap(f"Figure {self.f}. {title}")

    def table(self, head, rows, title, widths=None):
        self.t += 1
        self.cap(f"Table {self.t}. {title}", True)
        t = self.d.add_table(1, len(head))
        t.style, t.alignment = "Table Grid", WD_TABLE_ALIGNMENT.CENTER
        b = t._tbl.tblPr.find(qn("w:tblBorders"))
        e = OxmlElement("w:tblBorders")
        for side in ("top", "bottom", "insideH"):
            x = OxmlElement(f"w:{side}")
            for k, v in (("w:val", "single"), ("w:sz", "4"), ("w:color", "D9D2C0")):
                x.set(qn(k), v)
            e.append(x)
        for side in ("left", "right", "insideV"):
            x = OxmlElement(f"w:{side}")
            x.set(qn("w:val"), "nil")
            e.append(x)
        if b is not None:
            t._tbl.tblPr.remove(b)
        t._tbl.tblPr.append(e)

        def put(c, v, hd=False, left=False):
            c.text = ""
            q = c.paragraphs[0]
            r = q.add_run(str(v))
            r.font.size, r.bold = Pt(9), hd
            q.paragraph_format.space_after = Pt(1)
            q.paragraph_format.space_before = Pt(1)
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT if left else WD_ALIGN_PARAGRAPH.RIGHT
            if hd:
                r.font.color.rgb = RGBColor(255, 255, 255)
                _shade(c, "14213A")

        if widths is None and len(head) > 5:
            first = 3.1
            widths = [first] + [(16.4 - first) / (len(head) - 1)] * (len(head) - 1)
            t.autofit = False
        num = [all(str(r[j])[:1] in "+-0123456789n₹" or str(r[j]) == "" for r in rows) for j in range(len(head))]
        for j, x in enumerate(head):
            put(t.rows[0].cells[j], x, True, not num[j])
        tp = t.rows[0]._tr.get_or_add_trPr()
        x = OxmlElement("w:tblHeader")
        x.set(qn("w:val"), "true")
        tp.append(x)
        for r in rows:
            cells = t.add_row().cells
            for j, v in enumerate(r):
                put(cells[j], v, False, not num[j])
        for row in t.rows:
            e = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(e)
            if widths:
                for c, w in zip(row.cells, widths):
                    c.width = Cm(w)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)


def _footer(sec):
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(f"{APP}  |  {PROJECT['group']}, {PROJECT['division']}  |  Page ")
    r.font.size = Pt(8.5)
    r = p.add_run()
    r.font.size = Pt(8.5)
    for k, v in (("begin", None), (None, "PAGE"), ("end", None)):
        e = OxmlElement("w:fldChar" if k else "w:instrText")
        if k:
            e.set(qn("w:fldCharType"), k)
        else:
            e.text = v
        r._r.append(e)


def word(c):
    S, V, F, R = c["symbols"], c["V"], c["forecast"], c["risk"]
    n = U.short
    w = Doc()
    d = w.d
    q = d.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.space_before = Pt(30)
    q.add_run().add_picture(str(ASSETS / "nmims_logo.png"), height=Cm(4.4))
    for x, z, col, b in ((APP, 34, GOLD, True), ("Forecasting, risk and portfolio study", 17, NAVY, False), (", ".join(n(s) for s in S), 12, NAVY, False)):
        q = d.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = q.add_run(x)
        r.font.size, r.font.color.rgb, r.bold = Pt(z), col, b
    q = d.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.CENTER
    q.paragraph_format.space_before = Pt(40)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    q.add_run(f"{PROJECT['course']}, {PROJECT['programme']}\n{PROJECT['college']}\n{PROJECT['group']}, {PROJECT['division']}\nSubmitted to: {PROJECT['faculty']}\n\n" +
              "\n".join(f"{a} ({b})" for a, b in PROJECT["members"]) + f"\n\n{now.day} {now:%B %Y}. Prices to {day(c['as_of'])} ({c['source']} data).")
    d.add_page_break()

    o = sorted(S, key=lambda s: -V[s]["score"])
    top = o[0]
    w.h("1. Executive summary")
    k = R[top]["measures"]
    w.p(f"This study asks which of {len(S)} assets offers the better balance of return and risk over the next {c['hz'].removeprefix('1 ')}, using {c['period']} of daily prices and bank results. "
        f"The evidence is strongest for {n(top)}, rated {V[top]['label'].lower()} with a score of {V[top]['score']:+.2f} on a scale of -1 to +1. Its Sharpe ratio was {nm(k['Sharpe'])} and its worst fall {pc(k['Max drawdown'], 0)}.")
    w.table(["Asset", "Verdict", "Score", "Confidence", "Sharpe", "Expected volatility"], [(n(s), V[s]["label"], f"{V[s]['score']:+.2f}", V[s]["confidence"], nm(R[s]["measures"]["Sharpe"]), pc(R[s]["garch"]["annual"])) for s in o], "Summary of the verdicts")
    for a, b in c["insights"]:
        w.li(b, a)

    w.h("2. Objective, data and assumptions")
    w.p("The aim is to connect forecasting, econometrics, risk, portfolio choice, trading and machine learning in one chain, so that each result feeds the next and ends in a reasoned recommendation.")
    w.li("Yahoo Finance daily prices, adjusted for dividends and splits. No-trade days filled in by the vendor were removed.", "Prices")
    w.li("Standalone annual (FY15 to FY26) and quarterly results of ten banks, from Screener.in.", "Bank data")
    w.li(f"risk-free rate {pc(c['rf'])}, 252 trading days a year, trading cost {pc(c['cost'], 2)} a side.", "Assumptions")

    bk = [s for s in S if s in c["quality"].index]
    if bk:
        w.h("3. Bank fundamentals")
        q = c["quality"]
        w.p("Method: ten banks are ranked on eight measures of profitability, asset quality and capital. The quality score is the average rank, from 0 to 100.")
        w.table(["Bank", "ROA %", "Margin %", "Gross NPA %", "Net NPA %", "Capital %", "Score"], [(r.Bank, nm(r.ROA), nm(r["Net interest margin"]), nm(r["Gross NPA"]), nm(r["Net NPA"]), nm(r["Capital buffer"]), nm(r.Score, 0)) for _, r in q.iterrows()], "Bank quality, FY26 and September 2026")
        x = max(bk, key=lambda s: q.loc[s, "Score"])
        g = banks.dupont(x)[0]
        a = g.loc[g["Effect on ROA"].idxmax()]
        w.p(f"Among the chosen banks, {n(x)} scores highest ({q.loc[x, 'Score']:.0f}). Compared with peers, its largest advantage in return on assets comes from {a.Part.lower()} ({a['Effect on ROA']:+.2f} points).")
    else:
        w.h("3. Bank fundamentals")
        w.p("No banks are in the chosen set, so this section does not apply.")

    w.h("4. Return forecasts")
    w.p("Method: nine models (random walk, historical mean, simple, Holt and Holt-Winters smoothing, AR, MA, ARMA and ARIMA) were refitted on past data at several dates and tested on what came next. "
        "The random walk is the benchmark, because a forecast is only useful if it beats 'no change'.")
    w.table(["Asset", "Best model", "Expected change", "95% range", "Lead over random walk", "Trust"], [(n(s), f["best"], f"{f['expected'] * 100:+.1f}%", f"{(f['low'] / f['last'] - 1) * 100:+.0f}% to {(f['high'] / f['last'] - 1) * 100:+.0f}%", pc(max(f["lead"], 0)), tr(f["skill"])) for s, f in F.items()], f"Forecasts for {c['hz']}")
    f = F[top]
    y = data.window(data.history(top)[0], c["period"]).Close.tail(200)
    fig, ax = _fig()
    z = f["paths"][f["best"]]
    ax.plot(y.index, y, color=T["series"][1], lw=1.5, label="Actual")
    ax.fill_between(z.index, z.Low, z.High, color=T["gold"], alpha=.2, lw=0, label="95% range")
    ax.plot(z.index, z.Forecast, color=T["gold"], lw=1.8, ls="--", label=f"{f['best']} forecast")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_ylabel(U.get(top).unit.replace("₹", "Rs"))
    ax.legend(frameon=False, loc="upper left", ncol=3)
    w.fig(_png(fig), f"{n(top)}: recent price and forecast range")
    ok = [n(s) for s in S if F[s]["skill"] != "None"]
    w.p((f"Models earned some trust for {', '.join(ok)}. " if ok else "No model clearly beat the random walk. ") + "Forecasts without proven skill get no weight in the portfolio.")

    w.h("5. Econometric analysis")
    w.p("Method: ARDL models in log prices, up to four lags chosen by AIC, with the Pesaran bounds test for a long-run link. Johansen's test then decides between VECM (if a link exists) and VAR (if not).")
    A = {s: a for s, a in c["ardl"].items() if a}
    if A:
        w.table(["Asset", "Order", "Bounds F", "5% bounds", "Result", "Same-day Nifty effect"], [(n(s), str(a["order"]).replace(",)", ")"), nm(a["F"]), f"{a['lower']:.2f} / {a['upper']:.2f}", a["verdict"], nm(a["short_run"].get("^NSEI", np.nan))) for s, a in A.items()], "ARDL results with Nifty 50 and USD/INR")
        l = [n(s) for s, a in A.items() if a["verdict"] == "Long-run link"]
        w.p((f"A long-run link with the market is confirmed for {', '.join(l)}." if l else "No long-run link with the market is confirmed at the 5% level.") + " The same-day effect shows how many percent the asset moves when the Nifty 50 moves 1%.")
    s_ = c.get("system")
    if s_:
        w.p(f"For the set as a whole, Johansen's test finds {s_['rank']} long-run link(s), so a {s_['use']} with {s_['lag']} lag(s) is used. " + ("Prices share a common path in the long run." if s_["rank"] else "The assets influence each other in the short run only."))

    w.h("6. Risk analysis")
    w.p("Method: historical volatility, value at risk and drawdown, CAPM measures against the Nifty 50, and the best of five GARCH models by AIC for the volatility outlook.")
    w.table(["Asset", "Volatility", "Outlook", "Worst fall", "VaR 95%", "Beta", "Sharpe", "Treynor", "Jensen's alpha", "Sortino"],
            [(n(s), pc(m["Volatility"]), pc(R[s]["garch"]["annual"]), pc(m["Max drawdown"]), pc(m["VaR 95% (1 day)"], 2), nm(m.get("Beta")), nm(m["Sharpe"]), nm(m.get("Treynor")), pc(m.get("Jensen's alpha")), nm(m["Sortino"])) for s in S for m in [R[s]["measures"]]], "Risk and risk-adjusted performance")
    lo = min(S, key=lambda s: R[s]["garch"]["annual"])
    w.p(f"{n(lo)} has the lowest expected volatility ({pc(R[lo]['garch']['annual'])}). A positive Jensen's alpha means the asset returned more than its market risk required.")

    w.h("Credit risk", 2)
    g = c["credit"]["table"]
    w.p("Banks also face borrowers who do not repay. The project's German Credit data (800 applicants, 560 to train and 240 to test) compares three classifiers and SMOTE.")
    w.table(["Model", "AUC", "Accuracy", "Good accepted", "Bad rejected"], [(r.Model, nm(r.AUC, 3), pc(r.Accuracy), pc(r[4]), pc(r[5])) for r in g.itertuples()], "Credit scoring at a 0.50 cut-off (test data)")
    w.p(f"Logistic regression is preferred because it explains each decision and ranks applicants about as well as the forest. Raising its cut-off to {c['credit']['cut']:.2f} (Youden index) balances the two error types.")
    cm = credit.LAPSE_CM
    w.p(f"In the insurance case, a random forest (test AUC 0.806) found {cm['TP'] / (cm['TP'] + cm['FN']):.0%} of customers who lapsed. About {cm['FP'] / (cm['TP'] + cm['FP']):.0%} of those it flagged would have paid, "
        "so contact should be low-cost. Payment mode and auto-debit were the strongest indicators.")

    w.h("7. Portfolio construction")
    if "portfolio" in c:
        b, W, G = c["portfolio"], c["portfolio"]["W"], c["portfolio"]["table"]
        w.p(f"Method: Markowitz optimisation with at most {b['cap']:.0%} in one asset{' and short selling allowed' if c['cfg']['short'] else ', no short selling'}. Expected returns use the '{c['cfg']['view'].lower()}' and risk uses the {'GARCH outlook with historical correlations' if c['cfg']['cov'] != 'Historical' else 'historical covariance'}.")
        w.table(["Portfolio", "Return", "Risk", "Sharpe", *[n(s) for s in W.index]], [(k, pc(G.loc[k, "Return"]), pc(G.loc[k, "Risk"]), nm(G.loc[k, "Sharpe"]), *[pc(v, 0) for v in W[k]]) for k in W], "Portfolios and weights")
        fr = c["frontier"]
        fig, ax = _fig(h=3.3)
        if len(c["frontier_full"]) and b["cap"] < .999:
            ax.plot(c["frontier_full"].Risk * 100, c["frontier_full"].Return * 100, color=T["other"], lw=1.4, label="Without the limit")
        if len(fr):
            ax.plot(fr.Risk * 100, fr.Return * 100, color=T["series"][1], lw=2.4, label="Efficient frontier")
        ax.margins(.12)
        mu, v = b["er"]["Expected return"], np.sqrt(np.diag(b["cov"]))
        ax.scatter(v * 100, mu * 100, s=26, facecolor="white", edgecolor=T["muted"], zorder=3)
        for s, a, e in zip(mu.index, v, mu):
            ax.annotate(n(s), (a * 100, e * 100), xytext=(4, 5), textcoords="offset points", fontsize=7.5, color=T["muted"])
        for k, mk, col in (("Minimum risk", "D", T["series"][3]), ("Maximum Sharpe", "*", T["gold"]), ("Equal weight", "s", T["series"][2])):
            ax.scatter(G.loc[k, "Risk"] * 100, G.loc[k, "Return"] * 100, marker=mk, s=130 if mk == "*" else 45, color=col, label=k, zorder=4)
        ax.set_xlabel("Risk, % a year")
        ax.set_ylabel("Expected return, % a year")
        ax.legend(frameon=False, fontsize=7.5, loc="best")
        w.fig(_png(fig), "Efficient frontier")
        w.p(f"The {c['rule']} portfolio is carried forward. It expects {pc(G.loc[c['rule'], 'Return'])} a year at {pc(G.loc[c['rule'], 'Risk'])} risk, against {pc(G.loc['Equal weight', 'Return'])} at {pc(G.loc['Equal weight', 'Risk'])} for equal weights.")
    else:
        w.p("Only one asset was chosen, so no portfolio was built.")

    w.h("8. Trading strategies")
    w.p("Method: eight rules trade the day after each signal and pay costs. The best rule is chosen on the first 60% of the period and judged on the last 40%, which it had not seen.")
    w.table(["Asset", "Chosen rule", "Sharpe, first 60%", "Sharpe, last 40%", "Holding, last 40%"], [(n(s), a.Strategy, nm(a["Sharpe first 60%"]), nm(a["Sharpe last 40%"]), nm(h["Sharpe last 40%"])) for s, (a, h) in c["rules"].items()], "Trading rules on unseen data")
    win = sum(a["Sharpe last 40%"] > h["Sharpe last 40%"] for a, h in c["rules"].values())
    w.p(f"The chosen rule beat simply holding for {win} of {len(S)} assets on unseen data. " + ("Rules are therefore better used to limit risk than to raise returns." if win <= len(S) / 2 else "The result covers one period, so it needs continued checking."))

    w.h("9. Machine learning: culprits and opportunities")
    dr = c["drivers"]
    w.p("Method: this year's ratios are used to explain next year's return on assets across ten banks. Ridge regression gives the direction of each ratio and a random forest its strength. "
        f"On later years the ridge model explains {dr['accuracy']['Ridge']:.0%} of the variation, against {dr['accuracy']['No change']:.0%} for assuming no change.")
    if bk:
        rows = []
        for s in bk:
            t, _ = banks.diagnose(s, dr)
            u = t[t.Role == "Culprit"]
            g = t[t.Role == "Strength"].sort_values("Effect")
            op = t.sort_values("Opportunity").iloc[-1]
            rows.append((n(s), u.iloc[0].Parameter if len(u) else "None", g.iloc[-1].Parameter if len(g) else "None", f"{op.Parameter}: {op.Bank:.2f}% to {op['Top-quartile level']:.2f}%"))
        w.table(["Bank", "Main culprit", "Main strength", "Biggest opportunity"], rows, "What holds each bank back and what could lift it")
    pn = c["panel"]
    sg = pn["table"][pn["table"]["FE p-value" if pn["choice"].startswith("Fixed") else "RE p-value"] < .05].iloc[:, 0].tolist()
    hp = "p < 0.001" if pn["hausman_p"] < .001 else f"p = {pn['hausman_p']:.3f}"
    w.p(f"A panel regression gives a second check. With {pn['choice'].lower()} (Hausman {hp}), last year's ratios that are statistically clear are {', '.join(x.lower() for x in sg) or 'none'}.")
    M = {s: m for s, m in c["direction"].items() if m}
    if M:
        w.table(["Asset", "Model", "Test AUC", "Accuracy", "Baseline", "Reliability"], [(n(s), m["best"], nm(m["auc"], 3), pc(m["table"].set_index("Model").loc[m["best"], "Accuracy"]), pc(m["baseline"]), tr(m["reliability"])) for s, m in M.items()], "Predicting the 5-day share price direction")
        w.p("An AUC of 0.50 is a coin toss. Models that did not beat chance get almost no weight in the verdict.")

    w.h("10. Recommendation")
    v = V[top]["table"].sort_values("Points", ascending=False)
    w.p(f"{n(top)} leads. The main reasons are below.")
    for r in v.head(3).itertuples():
        w.li(r.Why, r.Evidence)
    if v.iloc[-1].Points < -.015:
        w.p(v.iloc[-1].Why, "Main concern:")
    if "plan" in c:
        plan, safe, st_ = c["plan"]
        w.table(["Where", "Share"], [(n(s), pc(x, 0)) for s, x in plan.sort_values(ascending=False).items() if x > .004] + [("Safe asset", pc(safe, 0))], f"Example mix for a {c['profile'].lower()} investor")
        w.p(f"This mix expects {pc(st_[0])} a year with {pc(st_[1])} risk. It is an illustration based on past data, not personal advice.")

    w.h("11. Limitations and references")
    for x in ("Results describe the past. Expected returns are estimates with wide uncertainty.", "Ten banks and twelve years are a small sample for machine learning, and the links found do not prove cause.",
              "Slippage, taxes and market impact are not modelled.", "The blend weights and verdict thresholds are judgement calls, listed on the Methodology page of the app."):
        w.li(x)
    w.p("Brooks, C. (2019). Introductory Econometrics for Finance, 4th ed. Gujarati, D., Porter, D. and Gunasekar, S. (2017). Basic Econometrics, 5th ed. Dinesh Kumar, U. (2022). Business Analytics, 2nd ed. "
        "Bodie, Z., Kane, A., Marcus, A. and Mohanty, P. (2019). Investments, 11th ed. Data: Yahoo Finance; Screener.in.")
    _footer(d.sections[0])
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def excel(c):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    S, n = c["symbols"], U.short
    px, *_ = data.panel(S, c["period"])
    sh = {"Verdicts": pd.concat([v["table"].assign(Asset=n(s), Verdict=v["label"], Total=v["score"]) for s, v in c["V"].items()])[["Asset", "Verdict", "Total", "Evidence", "Score", "Trust", "Weight", "Points", "Why"]],
          "Forecasts": pd.concat([f["backtest"].assign(Asset=n(s)) for s, f in c["forecast"].items()]),
          "Risk": pd.DataFrame({n(s): r["measures"] for s, r in c["risk"].items()}).rename_axis("Measure").reset_index()}
    if "portfolio" in c:
        b = c["portfolio"]
        sh["Expected returns"] = b["er"].rename(index=n).rename_axis("Asset").reset_index()
        sh["Covariance"] = b["cov"].rename(index=n, columns=n).rename_axis("Asset").reset_index()
        sh["Portfolios"] = b["table"].join(b["W"].rename(index=n).T).reset_index()
    sh["ARDL"] = pd.DataFrame([(n(s), str(a["order"]), a["F"], a["lower"], a["upper"], a["verdict"], a["ect"], a["r2"], a["n"]) for s, a in c["ardl"].items() if a], columns=["Asset", "Order", "Bounds F", "Lower 5%", "Upper 5%", "Result", "ECT", "R2", "N"])
    sh["Bank quality"], sh["Bank drivers"] = c["quality"].reset_index(), c["drivers"]["table"]
    sh["Bank ratios"] = banks.annual().drop(columns=["FY"])
    p = px.rename(columns=n)
    p.index = p.index.date
    sh["Prices"] = p.rename_axis("Date").reset_index()
    o = io.BytesIO()
    with pd.ExcelWriter(o, engine="openpyxl") as x:
        for k, v in sh.items():
            v.to_excel(x, sheet_name=k, index=False)
            ws = x.sheets[k]
            ws.freeze_panes = "B2"
            for cell in ws[1]:
                cell.font, cell.fill, cell.alignment = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="14213A"), Alignment(wrap_text=True, vertical="center")
            for j, col in enumerate(v.columns, 1):
                ws.column_dimensions[get_column_letter(j)].width = min(max(len(str(col)) + 3, v.iloc[:, j - 1].astype(str).str.len().head(60).clip(upper=60).max() if v.iloc[:, j - 1].dtype.kind not in "f" else 12, 11), 62)
                if v.iloc[:, j - 1].dtype.kind == "f":
                    for cell in ws[get_column_letter(j)][1:]:
                        cell.number_format = "0.0000" if v.iloc[:, j - 1].abs().max() < 50 else "#,##0.00"
    return o.getvalue()
