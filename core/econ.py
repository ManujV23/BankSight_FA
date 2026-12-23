"""Stage 3. How assets move together: ARDL, VAR, VECM, causality and distributed lags."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, breaks_cusumolsresid, het_arch
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.api import VAR
from statsmodels.tsa.ardl import UECM, ardl_select_order
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

from .config import TRADING_DAYS


def _q(f):
    def g(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return f(*a, **k)
    return g


@_q
def adf_table(px):
    lp = np.log(px)
    rows = []
    for c in lp:
        a, d = adfuller(lp[c], autolag="AIC"), adfuller(lp[c].diff().dropna(), autolag="AIC")
        o = "I(0)" if a[1] < 0.05 else ("I(1)" if d[1] < 0.05 else "I(2)?")
        rows.append((c, a[0], a[1], d[0], d[1], o))
    return pd.DataFrame(rows, columns=["Series", "ADF level", "p level", "ADF change", "p change", "Order"])


@_q
def ardl(px, y, xs, maxlag=4):
    """ARDL in log levels with the bounds test, matching the Point 2 method."""
    L = np.log(px[[y] + list(xs)]).reset_index(drop=True)
    L.columns = ["y"] + [f"x{i}" for i in range(len(xs))]
    names = dict(zip(L.columns, [y] + list(xs)))
    X = L.iloc[:, 1:]
    model = ardl_select_order(L["y"], maxlag, X, maxlag, ic="aic", trend="c", hold_back=maxlag).model
    res = model.fit()

    def nice(k):
        for a, b in names.items():
            if k.startswith(a + ".L"):
                return f"{b}, lag {k.split('.L')[1]}"
        return "Constant" if k == "const" else k

    coef = pd.DataFrame({"Term": [nice(k) for k in res.params.index], "Coefficient": res.params.values,
                         "Std error": res.bse.values, "p-value": res.pvalues.values})
    dl = model.dl_lags
    order = {c: max(1, max(dl.get(c, [0]) or [0])) for c in X}
    ue = UECM(L["y"], max(1, max(model.ar_lags or [0])), X, order, trend="c", hold_back=maxlag).fit()
    bt = ue.bounds_test(case=3)
    f = float(getattr(bt, "stat", np.nan) if hasattr(bt, "stat") else bt.statistic)
    cv = bt.crit_vals if hasattr(bt, "crit_vals") else bt.critical_values
    lo, hi = float(cv.loc[95.0, "lower"]), float(cv.loc[95.0, "upper"])
    verdict = "Long-run link" if f > hi else ("No long-run link" if f < lo else "Inconclusive")
    ect, ectp = float(ue.params["y.L1"]), float(ue.pvalues["y.L1"])
    ar = sum(v for k, v in res.params.items() if k.startswith("y.L"))
    lr, sr = {}, {}
    for c in X:
        t = [v for k, v in res.params.items() if k.startswith(c + ".L")]
        lr[names[c]] = sum(t) / (1 - ar) if t and abs(1 - ar) > 1e-10 else np.nan
        sr[names[c]] = float(res.params.get(c + ".L0", np.nan))
    e = res.resid.dropna()
    jb = jarque_bera(e)
    try:
        cus = float(breaks_cusumolsresid(e.values, ddof=len(res.params))[1])
    except Exception:
        cus = np.nan
    diag = pd.DataFrame([
        ("Ljung-Box, 10 lags", float(acorr_ljungbox(e, lags=[10])["lb_pvalue"].iloc[0]), "No autocorrelation", "Autocorrelation left"),
        ("ARCH LM, 5 lags", float(het_arch(e, nlags=5)[1]), "Steady variance", "Volatility clustering"),
        ("Jarque-Bera", float(jb[1]), "Normal errors", "Errors not normal"),
        ("CUSUM", cus, "Stable coefficients", "Unstable coefficients"),
    ], columns=["Test", "p-value", "ok", "bad"])
    diag["Reading"] = np.where(diag["p-value"] > 0.05, diag["ok"], diag["bad"])
    fit = pd.Series(np.exp(res.fittedvalues.values), index=px.index[-len(res.fittedvalues):])
    hl = np.log(0.5) / np.log(1 + ect) if -1 < ect < 0 else np.nan
    return {"order": tuple(model.ardl_order), "coef": coef, "F": f, "lower": lo, "upper": hi, "verdict": verdict,
            "ect": ect, "ect_p": ectp, "half_life": hl, "long_run": lr, "short_run": sr, "r2": float(res.rsquared),
            "aic": float(res.aic), "bic": float(res.bic), "diag": diag.drop(columns=["ok", "bad"]),
            "dw": float(durbin_watson(e)), "rmse": float(np.sqrt((e ** 2).mean())), "fitted": fit, "n": int(res.nobs)}


@_q
def johansen(px, lags=2):
    j = coint_johansen(np.log(px).to_numpy(), 0, lags)
    k = px.shape[1]
    t = pd.DataFrame({"Hypothesis": [f"At most {i} long-run links" for i in range(k)], "Trace": j.lr1,
                      "5% critical": j.cvt[:, 1], "Max-eigen": j.lr2, "5% critical ": j.cvm[:, 1]})
    rank = 0
    for i in range(k):
        if j.lr1[i] > j.cvt[i, 1]:
            rank = i + 1
        else:
            break
    return t, min(rank, k - 1), rank == k


@_q
def system(px, h=21):
    """Chooses VECM when a long-run link exists and VAR otherwise, then forecasts returns."""
    names = list(px.columns)
    adf = adf_table(px)
    jt, rank, full = johansen(px)
    r = (100 * np.log(px).diff().dropna()).reset_index(drop=True)
    var = VAR(r)
    sel = var.select_order(maxlags=min(8, max(1, len(r) // (10 * len(names)))), trend="c")
    p = max(1, int(sel.aic))
    vfit = var.fit(p)
    use_vecm = rank >= 1 and (adf["Order"] == "I(1)").mean() >= 0.5
    out = {"adf": adf, "johansen": jt, "rank": rank, "lag": p, "stable": bool(vfit.is_stable()),
           "use": "VECM" if use_vecm else "VAR", "names": names}
    f = vfit.forecast(r.values[-p:], h)
    var_cum = f.sum(axis=0) / 100
    out["whiteness_p"] = float(vfit.test_whiteness(nlags=max(10, p + 2)).pvalue)
    irf = vfit.irf(10)
    out["irf"] = irf.orth_irfs
    out["irf_se"] = irf.stderr(orth=True)
    out["fevd"] = pd.DataFrame(vfit.fevd(10).decomp[:, -1, :], index=names, columns=names)
    out["var_params"] = vfit.params
    out["var_pvalues"] = vfit.pvalues
    cum = var_cum
    if use_vecm:
        ve = VECM(np.log(px).to_numpy(), k_ar_diff=p, coint_rank=rank, deterministic="co").fit()
        pred = ve.predict(steps=h)
        cum = pred[-1] - np.log(px).to_numpy()[-1]
        out["alpha"] = pd.DataFrame(ve.alpha, index=names, columns=[f"Link {i + 1}" for i in range(rank)])
        out["alpha_p"] = pd.DataFrame(ve.pvalues_alpha, index=names, columns=out["alpha"].columns)
        out["beta"] = pd.DataFrame(ve.beta, index=names, columns=out["alpha"].columns)
        out["vecm_cum"] = pd.Series(cum, index=names)
    out["var_cum"] = pd.Series(var_cum, index=names)
    out["cum"] = pd.Series(cum, index=names)
    out["annual"] = (out["cum"] * TRADING_DAYS / h).clip(-0.6, 0.6)
    # Out-of-sample check of the VAR on the last 60 days, one step ahead, against "no change".
    n = len(r) - 60
    if n > 200:
        tr = VAR(r.iloc[:n]).fit(p)
        hat = np.array([tr.forecast(r.values[i - p:i], 1)[0] for i in range(n, len(r))])
        act = r.values[n:]
        out["oos"] = pd.Series(np.sqrt(((act - hat) ** 2).mean(0)) / np.sqrt((act ** 2).mean(0)), index=names)
    return out


@_q
def granger(px, lags=2):
    """p-values: does the row asset help predict the column asset?"""
    r = np.log(px).diff().dropna()
    m = pd.DataFrame(np.nan, index=px.columns, columns=px.columns)
    for a in px:
        for b in px:
            if a != b:
                try:
                    t = grangercausalitytests(r[[b, a]].to_numpy(), [lags])
                    m.loc[a, b] = t[lags][0]["ssr_ftest"][1]
                except Exception:
                    pass
    return m


@_q
def koyck(px, y, x):
    """Koyck distributed lag: estimates lambda, the mean lag and the short/long-run effects."""
    r = np.log(px[[y, x]]).diff().dropna()
    d = pd.DataFrame({"y": r[y], "x": r[x], "ylag": r[y].shift()}).dropna()
    m = sm.OLS(d["y"], sm.add_constant(d[["x", "ylag"]])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    lam, b = float(m.params["ylag"]), float(m.params["x"])
    ok = 0 < lam < 1
    return {"lambda": lam, "lambda_p": float(m.pvalues["ylag"]), "short_run": b, "short_p": float(m.pvalues["x"]),
            "long_run": b / (1 - lam) if abs(lam) < 1 else np.nan, "mean_lag": lam / (1 - lam) if ok else np.nan,
            "median_lag": -np.log(2) / np.log(lam) if ok else np.nan, "r2": float(m.rsquared),
            "weights": [b * lam ** i for i in range(8)], "valid": ok}
