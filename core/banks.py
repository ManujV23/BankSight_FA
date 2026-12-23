"""Stage 7b. Bank ratios: what helps and what hurts each bank (culprits and opportunities).

Data: standalone results of ten banks (Screener.in, taken 22-23 Dec 2026): 12 financial years and
13 quarters. Extra ratios such as CASA or CRAR can be added in data/bank_extra_ratios.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, t as tdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import universe as U
from .config import DATA

# name: (plain meaning, +1 if higher is usually better)
RATIOS = {
    "Net interest margin": ("Interest earned minus interest paid, % of average assets", 1),
    "Other income": ("Fees, treasury and recoveries, % of average assets", 1),
    "Cost and provisions": ("Operating costs plus provisions, % of average assets", -1),
    "Funding cost": ("Interest paid as % of interest earned", -1),
    "Capital buffer": ("Equity and reserves, % of total assets", 1),
    "Deposit share": ("Deposits, % of total assets", 1),
    "Investment share": ("Investments, % of total assets", 0),
    "Asset growth": ("Growth in total assets over the year", 1),
}
Q_RATIOS = {
    "Gross NPA": ("Bad loans before provisions, % of loans", -1),
    "Net NPA": ("Bad loans after provisions, % of loans", -1),
    "Provision cover": ("Share of bad loans already provided for", 1),
    "Interest spread": ("Interest kept after paying depositors, % of interest earned", 1),
    "Other income share": ("Other income, % of interest earned", 1),
    "Cost share": ("Costs and provisions, % of interest earned", -1),
    "Interest growth": ("Quarter-on-quarter growth in interest earned", 1),
}


def annual():
    d = pd.read_csv(DATA / "bank_annual.csv")
    d["FY"] = d["Year"].str[2:].astype(int) + 2000
    d = d.sort_values(["Symbol", "FY"])
    g = d.groupby("Symbol")["Total_Assets"]
    prev = g.shift()
    avg = ((d["Total_Assets"] + prev) / 2).fillna(d["Total_Assets"])
    d["ROA"] = d["Net_Profit"] / avg * 100
    eq = d["Equity_Capital"] + d["Reserves"]
    d["ROE"] = d["Net_Profit"] / ((eq + eq.groupby(d["Symbol"]).shift()) / 2).fillna(eq) * 100
    d["Net interest margin"] = (d["Interest_Earned"] - d["Interest_Expended"]) / avg * 100
    d["Other income"] = d["Other_Income"] / avg * 100
    d["Cost and provisions"] = d["Expenses"] / avg * 100
    d["Funding cost"] = d["Interest_Expended"] / d["Interest_Earned"] * 100
    d["Capital buffer"] = eq / d["Total_Assets"] * 100
    d["Deposit share"] = d["Deposits"] / d["Total_Assets"] * 100
    d["Investment share"] = d["Investments"] / d["Total_Assets"] * 100
    d["Asset growth"] = (d["Total_Assets"] / prev - 1) * 100
    d["Bank"] = d["Symbol"].map(U.short)
    return d.reset_index(drop=True)


def quarterly():
    d = pd.read_csv(DATA / "bank_quarterly.csv")
    d["Date"] = pd.to_datetime(d["Quarter"], format="%b %Y") + pd.offsets.MonthEnd(0)
    d = d.sort_values(["Symbol", "Date"])
    d["Gross NPA"], d["Net NPA"] = d["GNPA"], d["NNPA"]
    # (1 - net/gross) approximates provision cover, because loan bases differ slightly.
    d["Provision cover"] = (1 - d["NNPA"] / d["GNPA"]) * 100
    d["Interest spread"] = (1 - d["Interest_Expended"] / d["Interest_Earned"]) * 100
    d["Other income share"] = d["Other_Income"] / d["Interest_Earned"] * 100
    d["Cost share"] = d["Expenses"] / d["Interest_Earned"] * 100
    d["Interest growth"] = d.groupby("Symbol")["Interest_Earned"].pct_change() * 100
    d["Profit margin"] = d["Net_Profit"] / d["Interest_Earned"] * 100
    d["Bank"] = d["Symbol"].map(U.short)
    return d.reset_index(drop=True)


def extra():
    """Optional ratios typed in by the team. Blank cells are ignored."""
    p = DATA / "bank_extra_ratios.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p)
    keep = [c for c in d.columns if c not in ("Symbol", "Year", "Source") and pd.to_numeric(d[c], errors="coerce").notna().any()]
    return d[["Symbol", "Year"] + keep].dropna(how="all", subset=keep) if keep else pd.DataFrame()


def dupont(sym, year=None):
    """Splits the ROA gap to the peer median into its parts. The parts add up apart from tax and rounding."""
    d = annual()
    y = year or d["Year"].iloc[-1]
    x = d[d["Year"] == y].set_index("Symbol")
    parts = {"Net interest margin": 1, "Other income": 1, "Cost and provisions": -1}
    x["Tax and other"] = x["ROA"] - (x["Net interest margin"] + x["Other income"] - x["Cost and provisions"])
    parts["Tax and other"] = 1
    peer = x.drop(index=sym)[list(parts) + ["ROA"]].mean()
    t = pd.DataFrame([(k, x.loc[sym, k], peer[k], (x.loc[sym, k] - peer[k]) * s) for k, s in parts.items()],
                     columns=["Part", "Bank", "Peer average", "Effect on ROA"])
    return t, float(x.loc[sym, "ROA"]), float(peer["ROA"]), y


def panel_regression(y="ROA", xs=("Net interest margin", "Other income", "Cost and provisions", "Capital buffer", "Asset growth")):
    """Fixed effects, random effects (Swamy-Arora) and the Hausman test, with ratios lagged one year.

    Lagging avoids the accounting identity ROA = margin + other income - costs in the same year.
    """
    d = annual()
    xs = list(xs)
    L = d.groupby("Symbol")[xs].shift()
    z = pd.concat([d[["Symbol", "Year", y]], L], axis=1).dropna()
    g, Y, X = z["Symbol"], z[y].to_numpy(float), z[xs].to_numpy(float)
    n, k, N = len(z), len(xs), g.nunique()
    T = n / N
    gm = lambda a: pd.DataFrame(a).groupby(g.to_numpy()).transform("mean").to_numpy()
    Yb, Xb = gm(Y)[:, 0], gm(X)
    yw, Xw = Y - Yb, X - Xb
    XtX = np.linalg.inv(Xw.T @ Xw)
    bf = XtX @ Xw.T @ yw
    e = yw - Xw @ bf
    s2e = e @ e / (n - N - k)
    Vf = XtX * s2e
    ub = pd.DataFrame(np.c_[Y, X]).groupby(g.to_numpy()).mean().to_numpy()
    Z = np.c_[np.ones(N), ub[:, 1:]]
    s2u = 0.0
    if N > k + 1:
        bb = np.linalg.lstsq(Z, ub[:, 0], rcond=None)[0]
        eb = ub[:, 0] - Z @ bb
        s2u = max(eb @ eb / (N - k - 1) - s2e / T, 0)
    th = 1 - np.sqrt(s2e / (s2e + T * s2u))
    Xr, yr = np.c_[np.ones(n) * (1 - th), X - th * Xb], Y - th * Yb
    R = np.linalg.inv(Xr.T @ Xr)
    br = R @ Xr.T @ yr
    er = yr - Xr @ br
    Vr = R * (er @ er / (n - k - 1))
    q = bf - br[1:]
    dV = Vf - Vr[1:, 1:]
    H = float(q @ np.linalg.pinv(dV) @ q)
    p = float(chi2.sf(max(H, 0), k))
    sf, sr = np.sqrt(np.diag(Vf)), np.sqrt(np.diag(Vr))[1:]
    t = pd.DataFrame({"Ratio (previous year)": xs, "Fixed effect": bf, "FE p-value": 2 * tdist.sf(np.abs(bf / sf), n - N - k),
                      "Random effect": br[1:], "RE p-value": 2 * tdist.sf(np.abs(br[1:] / sr), n - k - 1)})
    return {"table": t, "hausman": H, "hausman_p": p, "choice": "Fixed effects" if p < 0.05 else "Random effects",
            "within_r2": float(1 - e @ e / (yw @ yw)), "n": n, "banks": N, "theta": float(th)}


def _fit(d, xs, y, tcol, same):
    """Ridge gives direction, random forest gives strength. Accuracy is tested on later periods only."""
    ridge = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 20)))
    rf = RandomForestRegressor(200, min_samples_leaf=4, max_features=.6, random_state=42, n_jobs=1)
    times = sorted(d[tcol].unique())
    pr, pf, ac, nv = [], [], [], []
    for t in times[-max(3, len(times) // 3):]:
        a, b = d[d[tcol] < t], d[d[tcol] == t]
        pr += list(ridge.fit(a[xs], a[y]).predict(b[xs]))
        pf += list(rf.fit(a[xs], a[y]).predict(b[xs]))
        ac += list(b[y])
        nv += [a[y].mean()] * len(b)
    ac, nv = np.array(ac), np.array(nv)
    r2 = lambda p: 1 - ((ac - np.array(p)) ** 2).sum() / ((ac - nv) ** 2).sum()
    now = []
    for t in times[-max(3, len(times) // 3):]:
        now += list(d.loc[d[tcol] == t, same])
    ridge.fit(d[xs], d[y])
    rf.fit(d[xs], d[y])
    imp = permutation_importance(rf, d[xs], d[y], n_repeats=15, random_state=42).importances_mean
    co = ridge[-1].coef_
    t = pd.DataFrame({"Parameter": xs, "Direction": co, "Strength": np.clip(imp, 0, None)})
    t["Strength"] = t["Strength"] / t["Strength"].sum() * 100
    return t.sort_values("Strength", ascending=False).reset_index(drop=True), ridge, {
        "Ridge": float(r2(pr)), "Random forest": float(r2(pf)), "No change": float(r2(now)), "Tests": len(ac)}


def drivers(level="annual"):
    """Which of this period's ratios explain NEXT period's profitability across the ten banks."""
    if level == "annual":
        d, y, tcol, xs, info = annual(), "ROA", "FY", list(RATIOS), RATIOS
        ex = extra()
        if len(ex):
            d = d.merge(ex, on=["Symbol", "Year"], how="left")
            add = [c for c in ex.columns if c not in ("Symbol", "Year")]
            xs += [c for c in add if d[c].notna().mean() > .9]
    else:
        d, y, tcol, xs, info = quarterly(), "Profit margin", "Date", list(Q_RATIOS), Q_RATIOS
    d["Next"] = d.groupby("Symbol")[y].shift(-1)
    t, ridge, acc = _fit(d.dropna(subset=xs + ["Next"]), xs, "Next", tcol, y)
    t["Meaning"] = [info.get(p, ("Added by the team", 0))[0] for p in t["Parameter"]]
    good = {p: info.get(p, ("", 0))[1] for p in t["Parameter"]}
    # A ratio only counts as evidence when the learned direction agrees with banking logic.
    t["Agrees with theory"] = [good[p] == 0 or np.sign(b) == good[p] for p, b in zip(t["Parameter"], t["Direction"])]
    return {"table": t, "ridge": ridge, "xs": xs, "accuracy": acc, "target": y, "frame": d, "time": tcol, "level": level}


def diagnose(sym, dr):
    """Culprits and opportunities: the bank's gap to its peers times the direction the model learned."""
    d = dr["frame"]
    last = d[d[dr["time"]] == d[dr["time"]].max()].set_index("Symbol")
    hist = d.dropna(subset=dr["xs"])
    co = dr["table"].set_index("Parameter")
    rows = []
    for x in dr["xs"]:
        b, v = float(co.loc[x, "Direction"]), last[x]
        sd = float(hist[x].std())
        med = float(v.drop(sym).median())
        best = float(v.quantile(.75) if b > 0 else v.quantile(.25))
        eff = b * (v[sym] - med) / sd
        room = max(b * (best - v[sym]) / sd, 0)
        role = "Strength" if eff > .01 else ("Culprit" if eff < -.01 else "In line with peers")
        if not co.loc[x, "Agrees with theory"]:
            eff, room, role = 0.0, 0.0, "Unclear"
        rows.append((x, float(v[sym]), med, best, eff, room, role))
    unit = "ROA (pct points)" if dr["level"] == "annual" else "profit margin (pct points)"
    t = pd.DataFrame(rows, columns=["Parameter", "Bank", "Peer median", "Top-quartile level", "Effect", "Opportunity", "Role"])
    return t.sort_values("Effect").reset_index(drop=True), unit


def quality():
    """0-100 score from the latest year and quarter, ranked across the ten banks."""
    a, q = annual(), quarterly()
    x = a[a.FY == a.FY.max()].set_index("Symbol")[["ROA", "Net interest margin", "Cost and provisions", "Capital buffer"]]
    y = q[q.Date == q.Date.max()].set_index("Symbol")[["Gross NPA", "Net NPA", "Provision cover", "Profit margin"]]
    z = x.join(y)
    sign = {"Cost and provisions": -1, "Gross NPA": -1, "Net NPA": -1}
    s = pd.DataFrame({c: z[c].rank(pct=True) if sign.get(c, 1) > 0 else (-z[c]).rank(pct=True) for c in z})
    z["Score"] = s.mean(axis=1) * 100
    z.insert(0, "Bank", [U.short(i) for i in z.index])
    return z.sort_values("Score", ascending=False)
