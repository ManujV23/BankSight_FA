"""Stage 2. Smoothing, Box-Jenkins models and an honest out-of-sample comparison.

All models forecast the cumulative log return of the asset, so they can be compared directly.
The random walk (no change) is the benchmark: a model is only trusted if it beats it.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.arima_process import arma2ma
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from .config import TRADING_DAYS

MODELS = ["Random walk", "Historical mean", "Simple smoothing", "Holt", "Holt-Winters",
          "AR", "MA", "ARMA", "ARIMA"]
WHAT = {
    "Random walk": "Tomorrow's best guess is today's price. This is the benchmark.",
    "Historical mean": "Assumes the past average daily return continues.",
    "Simple smoothing": "Weighted average of past prices, with more weight on recent days.",
    "Holt": "Smoothing with a trend that fades over time.",
    "Holt-Winters": "Triple smoothing: level, trend and a five-day weekly pattern.",
    "AR": "Return depends on its own past returns.",
    "MA": "Return depends on past forecast errors.",
    "ARMA": "Combines AR and MA terms on returns.",
    "ARIMA": "ARMA on the differenced log price, without a built-in drift.",
}


def _quiet(f):
    def g(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return f(*a, **k)
    return g


@_quiet
def smooth(price: pd.Series, method="Simple smoothing", alpha=None, beta=None, gamma=None, season=5, win=20):
    """In-sample smoothed series plus the fitted parameters."""
    y = price.reset_index(drop=True).astype(float)
    info = {}
    if method == "Moving average":
        out = y.rolling(win).mean()
        info = {"Window (days)": win}
    elif method == "Simple smoothing":
        m = SimpleExpSmoothing(y, initialization_method="estimated").fit(smoothing_level=alpha, optimized=alpha is None)
        out, info = m.fittedvalues, {"Alpha (level)": m.params["smoothing_level"]}
    elif method == "Holt":
        m = Holt(y, damped_trend=True, initialization_method="estimated").fit(
            smoothing_level=alpha, smoothing_trend=beta, optimized=True)
        out = m.fittedvalues
        info = {"Alpha (level)": m.params["smoothing_level"], "Beta (trend)": m.params["smoothing_trend"],
                "Phi (damping)": m.params["damping_trend"]}
    else:
        m = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=season,
                                 initialization_method="estimated").fit(
            smoothing_level=alpha, smoothing_trend=beta, smoothing_seasonal=gamma, optimized=True)
        out = m.fittedvalues
        info = {"Alpha (level)": m.params["smoothing_level"], "Beta (trend)": m.params["smoothing_trend"],
                "Gamma (season)": m.params["smoothing_seasonal"], "Season (days)": season}
    out = pd.Series(np.asarray(out), index=price.index)
    err = (price - out).dropna()
    info.update({"MAE": err.abs().mean(), "RMSE": np.sqrt((err ** 2).mean()),
                 "MAPE %": (err.abs() / price.reindex(err.index)).mean() * 100})
    return out, info


@_quiet
def stationarity(price):
    lp = np.log(price.astype(float))
    rows = []
    for name, s in (("Log price", lp), ("Daily return", lp.diff().dropna())):
        a = adfuller(s, autolag="AIC")
        k = kpss(s, regression="c", nlags="auto")
        ok = a[1] < 0.05 and k[1] >= 0.05
        rows.append((name, a[0], a[1], k[0], k[1],
                     "Stationary" if ok else ("Not stationary" if a[1] >= 0.05 else "Mixed evidence")))
    return pd.DataFrame(rows, columns=["Series", "ADF stat", "ADF p", "KPSS stat", "KPSS p", "Reading"])


@_quiet
def correlogram(price, lags=25):
    r = np.log(price).diff().dropna()
    lags = min(lags, len(r) // 3)
    return (pd.DataFrame({"Lag": range(1, lags + 1), "ACF": acf(r, nlags=lags)[1:], "PACF": pacf(r, nlags=lags)[1:]}),
            1.96 / np.sqrt(len(r)))


@_quiet
def order_search(r100, max_p=2, max_q=2, trend="c"):
    """Box-Jenkins identification step: lowest AIC over a small grid."""
    rows = []
    for p in range(max_p + 1):
        for q in range(max_q + 1):
            try:
                m = ARIMA(r100, order=(p, 0, q), trend=trend).fit(method="innovations_mle" if p + q else "statespace")
                if np.isfinite(m.aic):
                    rows.append((p, q, m.aic, m.bic))
            except Exception:
                continue
    return pd.DataFrame(rows, columns=["p", "q", "AIC", "BIC"]).sort_values("AIC").reset_index(drop=True)


def _best(grid, cond, default):
    g = grid[cond(grid)]
    return (int(g.iloc[0]["p"]), int(g.iloc[0]["q"])) if len(g) else default


def pick_orders(r100):
    g = order_search(r100)
    return {"AR": _best(g, lambda d: (d.q == 0) & (d.p > 0), (1, 0)),
            "MA": _best(g, lambda d: (d.p == 0) & (d.q > 0), (0, 1)),
            "ARMA": _best(g, lambda d: (d.p > 0) & (d.q > 0), (1, 1)),
            "ARIMA": _best(g, lambda d: (d.p + d.q) > 0, (1, 1))}, g


@_quiet
def predict(price, model, h, orders=None, quick=False):
    """Mean and standard deviation of the cumulative log return for 1..h days ahead.

    quick=True uses the closed-form Hannan-Rissanen estimator, for the repeated refits in the backtest.
    """
    lp = np.log(price.astype(float)).reset_index(drop=True)
    r = lp.diff().dropna().reset_index(drop=True)
    s, steps = r.std(), np.arange(1, h + 1)
    if model == "Random walk":
        return np.zeros(h), s * np.sqrt(steps)
    if model == "Historical mean":
        return r.mean() * steps, s * np.sqrt(steps + steps ** 2 / len(r))
    if model in ("Simple smoothing", "Holt", "Holt-Winters"):
        if model == "Simple smoothing":
            m = SimpleExpSmoothing(lp, initialization_method="estimated").fit()
        elif model == "Holt":
            m = Holt(lp, damped_trend=True, initialization_method="estimated").fit()
        else:
            m = ExponentialSmoothing(lp, trend="add", damped_trend=True, seasonal="add", seasonal_periods=5,
                                     initialization_method="estimated").fit()
        mean = np.asarray(m.forecast(h)) - lp.iloc[-1]
        a = m.params["smoothing_level"]
        b = np.nan_to_num(m.params.get("smoothing_trend", 0.0)) if model != "Simple smoothing" else 0.0
        phi = np.nan_to_num(m.params.get("damping_trend", 1.0), nan=1.0) if model != "Simple smoothing" else 1.0
        j = np.arange(1, h)
        c = a * (1 + b * np.cumsum(phi ** j)) if len(j) else np.array([])
        sd = (m.resid.std()) * np.sqrt(1 + np.r_[0, np.cumsum(c ** 2)])
        return mean, sd
    p, q = (orders or {}).get(model, (1, 1))
    m = ARIMA(r * 100, order=(p, 0, q), trend="n" if model == "ARIMA" else "c").fit(
        method="hannan_rissanen" if quick else "innovations_mle")
    mean = np.cumsum(np.asarray(m.forecast(h))) / 100
    psi = arma2ma(np.r_[1, -m.arparams], np.r_[1, m.maparams], h)
    sd = np.sqrt(m.params["sigma2"]) / 100 * np.sqrt(np.cumsum(np.cumsum(psi) ** 2))
    return mean, sd


def backtest(price, h, orders, folds=6, models=MODELS):
    """Rolling-origin test: refit on the past only, forecast h days, compare with what happened."""
    lp = np.log(price.astype(float)).to_numpy()
    n = len(price)
    step = max(h, 5) if n > 250 + folds * max(h, 5) else max(5, (n - 200 - h) // folds)
    ends = [n - h - i * step for i in range(folds)]
    ends = [e for e in ends if e >= max(100, n // 3)]
    rec = {m: [] for m in models}
    for e in ends:
        tr, act = price.iloc[:e], lp[e + h - 1] - lp[e - 1]
        path = lp[e:e + h] - lp[e - 1]
        for m in models:
            try:
                try:
                    f, sd = predict(tr, m, h, orders, quick=True)
                except Exception:
                    f, sd = predict(tr, m, h, orders)
                rec[m].append((f[-1] - act, np.sqrt(np.mean((f - path) ** 2)), np.sign(f[-1]) == np.sign(act),
                               abs(act - f[-1]) <= 1.96 * sd[-1], abs(np.exp(f[-1] - act) - 1)))
            except Exception:
                continue
    rows = []
    for m, v in rec.items():
        if not v:
            continue
        v = np.array(v, float)
        rows.append((m, np.sqrt(np.mean(v[:, 1] ** 2)) * 100, np.abs(v[:, 0]).mean() * 100, v[:, 4].mean() * 100,
                     v[:, 2].mean() * 100 if m != "Random walk" else np.nan, v[:, 3].mean() * 100, len(v)))
    t = pd.DataFrame(rows, columns=["Model", "Path RMSE %", "End MAE %", "MAPE %", "Direction right %",
                                    "Inside 95% range %", "Tests"])
    if len(t) and "Random walk" in set(t.Model):
        t["vs random walk"] = t["Path RMSE %"] / float(t.loc[t.Model == "Random walk", "Path RMSE %"].iloc[0])
    return t.sort_values("Path RMSE %").reset_index(drop=True)


def run(price: pd.Series, h: int, level=0.95):
    """Full forecasting stage for one asset."""
    r = np.log(price).diff().dropna()
    orders, grid = pick_orders(r.reset_index(drop=True) * 100)
    h_test = min(h, 63, max(5, len(price) // 10))
    bt = backtest(price, h_test, orders)
    z = norm.ppf(0.5 + level / 2)
    last = float(price.iloc[-1])
    dates = pd.bdate_range(price.index[-1] + pd.Timedelta(days=1), periods=h)
    out = {}
    for m in MODELS:
        try:
            mu, sd = predict(price, m, h, orders)
            out[m] = pd.DataFrame({"Forecast": last * np.exp(mu), "Low": last * np.exp(mu - z * sd),
                                   "High": last * np.exp(mu + z * sd), "LogRet": mu, "SD": sd}, index=dates)
        except Exception:
            continue
    best = bt.iloc[0]["Model"] if len(bt) else "Random walk"
    ratio = float(bt.iloc[0].get("vs random walk", 1)) if len(bt) else 1.0
    lead = 1 - ratio
    skill = "None" if best == "Random walk" or lead < 0.02 else ("Weak" if lead < 0.10 else "Useful")
    f = out[best]
    exp = float(np.exp(f["LogRet"].iloc[-1]) - 1)
    annual = float(np.clip(f["LogRet"].iloc[-1] * TRADING_DAYS / h, -0.6, 0.6))
    # Shrink towards zero when the model has not earned trust out of sample.
    trust = {"None": 0.0, "Weak": 0.35, "Useful": 0.7}[skill]
    return {"orders": orders, "grid": grid, "backtest": bt, "paths": out, "best": best, "skill": skill,
            "lead": lead, "expected": exp, "annual": annual, "trust": trust, "h": h, "h_test": h_test,
            "last": last, "low": float(f["Low"].iloc[-1]), "high": float(f["High"].iloc[-1]),
            "target": float(f["Forecast"].iloc[-1])}


@_quiet
def diagnostics(price, order):
    """Box-Jenkins checking step on ARMA residuals."""
    r = np.log(price).diff().dropna().reset_index(drop=True) * 100
    m = ARIMA(r, order=(order[0], 0, order[1]), trend="c").fit()
    lb = acorr_ljungbox(m.resid, lags=[10])
    ar = het_arch(m.resid, nlags=5)
    coef = pd.DataFrame({"Coefficient": m.params, "Std error": m.bse, "p-value": m.pvalues})
    tests = pd.DataFrame([
        ("Ljung-Box (10 lags)", float(lb["lb_pvalue"].iloc[0]),
         "No pattern left in errors" if lb["lb_pvalue"].iloc[0] > 0.05 else "Some pattern remains"),
        ("ARCH LM (5 lags)", float(ar[1]),
         "Steady volatility" if ar[1] > 0.05 else "Volatility clusters, so GARCH is needed (Risk stage)"),
    ], columns=["Test", "p-value", "Reading"])
    return coef, tests, m.resid
