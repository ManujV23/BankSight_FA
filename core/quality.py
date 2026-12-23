"""Accounting-based scores for non-financial companies (IAPM: default and manipulation risk)."""
import numpy as np
import pandas as pd


def _row(f, *names):
    for n in names:
        if n in f.index:
            return pd.to_numeric(f.loc[n], errors="coerce")
    return pd.Series(np.nan, index=f.columns)


def scores(fs, mcap):
    """Altman Z, Piotroski F and Beneish M from the two latest annual statements."""
    inc, bal, cf = fs
    cols = [c for c in inc.columns if c in bal.columns][:2]
    if len(cols) < 2:
        return pd.DataFrame()
    g = {
        "rev": _row(inc, "Total Revenue", "Operating Revenue"), "cogs": _row(inc, "Cost Of Revenue", "Reconciled Cost Of Revenue"),
        "ebit": _row(inc, "EBIT", "Operating Income"), "ni": _row(inc, "Net Income", "Net Income Common Stockholders"),
        "sga": _row(inc, "Selling General And Administration"), "dep": _row(inc, "Reconciled Depreciation"),
        "ta": _row(bal, "Total Assets"), "ca": _row(bal, "Current Assets"), "cl": _row(bal, "Current Liabilities"),
        "tl": _row(bal, "Total Liabilities Net Minority Interest"), "re": _row(bal, "Retained Earnings"),
        "ltd": _row(bal, "Long Term Debt"), "rec": _row(bal, "Accounts Receivable", "Receivables"),
        "ppe": _row(bal, "Net PPE"), "sh": _row(bal, "Ordinary Shares Number", "Share Issued"),
        "cfo": _row(cf, "Operating Cash Flow", "Cash Flow From Continuing Operating Activities")}
    a = {k: float(v.get(cols[0], np.nan)) for k, v in g.items()}
    b = {k: float(v.get(cols[1], np.nan)) for k, v in g.items()}
    out = []
    z = 1.2 * (a["ca"] - a["cl"]) / a["ta"] + 1.4 * a["re"] / a["ta"] + 3.3 * a["ebit"] / a["ta"] + .6 * (mcap or np.nan) / a["tl"] + a["rev"] / a["ta"]
    if np.isfinite(z):
        out.append(("Altman Z", f"{z:.2f}", "Low distress risk" if z > 2.99 else ("Grey zone" if z > 1.81 else "High distress risk"),
                    "Risk of financial distress. Above 2.99 is safe."))
    gm = lambda x: (x["rev"] - x["cogs"]) / x["rev"]
    tests = [a["ni"] > 0, a["cfo"] > 0, a["ni"] / a["ta"] > b["ni"] / b["ta"], a["cfo"] > a["ni"],
             np.nan_to_num(a["ltd"]) / a["ta"] <= np.nan_to_num(b["ltd"]) / b["ta"], a["ca"] / a["cl"] > b["ca"] / b["cl"],
             a["sh"] <= b["sh"] * 1.001, gm(a) > gm(b), a["rev"] / a["ta"] > b["rev"] / b["ta"]]
    need = [a["ni"], a["cfo"], a["ta"], b["ta"], a["ca"], b["ca"], a["sh"], b["sh"], gm(a), gm(b)]
    if np.isfinite(need).all():
        f = int(sum(tests))
        out.append(("Piotroski F", f"{f} of 9", "Strong" if f >= 7 else ("Average" if f >= 4 else "Weak"), "Nine yes/no checks on profit, debt and efficiency."))
    try:
        dsri = (a["rec"] / a["rev"]) / (b["rec"] / b["rev"])
        gmi = gm(b) / gm(a)
        aqi = (1 - (a["ca"] + a["ppe"]) / a["ta"]) / (1 - (b["ca"] + b["ppe"]) / b["ta"])
        sgi = a["rev"] / b["rev"]
        depi = (b["dep"] / (b["dep"] + b["ppe"])) / (a["dep"] / (a["dep"] + a["ppe"]))
        sgai = (a["sga"] / a["rev"]) / (b["sga"] / b["rev"])
        lvgi = ((np.nan_to_num(a["ltd"]) + a["cl"]) / a["ta"]) / ((np.nan_to_num(b["ltd"]) + b["cl"]) / b["ta"])
        tata = (a["ni"] - a["cfo"]) / a["ta"]
        m = -4.84 + .92 * dsri + .528 * gmi + .404 * aqi + .892 * sgi + .115 * depi - .172 * (sgai if np.isfinite(sgai) else 1) + 4.679 * tata - .327 * lvgi
        if np.isfinite(m):
            out.append(("Beneish M", f"{m:.2f}", "Possible red flag" if m > -1.78 else "No red flag", "Chance that earnings were managed. Above -1.78 needs a closer look."))
    except ZeroDivisionError:
        pass
    return pd.DataFrame(out, columns=["Score", "Value", "Reading", "What it checks"])
