"""Stage 4. Risk and risk-adjusted performance (market risk)."""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy.stats import kurtosis, norm, skew
from statsmodels.stats.diagnostic import het_arch

from .config import TRADING_DAYS as D


def max_drawdown(r):
    eq = np.r_[1.0, np.cumprod(1 + np.asarray(r))]
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def drawdown_series(r):
    eq = (1 + r).cumprod()
    return eq / np.maximum(eq.cummax(), 1) - 1


def var_table(r, conf=0.95, days=1, amount=100000):
    """Value at Risk and expected shortfall by three methods, for a given holding period."""
    x = np.asarray(r, float)
    a, k = 1 - conf, np.sqrt(days)
    mu, sd, z = x.mean(), x.std(ddof=1), norm.ppf(1 - conf)
    s, ku = skew(x), kurtosis(x)
    q = np.quantile(x, a)
    zc = z + (z * z - 1) * s / 6 + (z ** 3 - 3 * z) * ku / 24 - (2 * z ** 3 - 5 * z) * s * s / 36
    rows = [("Historical", -q * k, -x[x <= q].mean() * k),
            ("Normal", -(mu * days + z * sd * k), -(mu * days) + sd * k * norm.pdf(z) / a),
            ("Cornish-Fisher", -(mu * days + zc * sd * k), np.nan)]
    t = pd.DataFrame(rows, columns=["Method", "VaR %", "Expected shortfall %"])
    t["VaR ₹"] = t["VaR %"] * amount
    t["VaR %"] *= 100
    t["Expected shortfall %"] *= 100
    return t


def measures(r: pd.Series, m: pd.Series | None = None, rf=0.065) -> dict:
    """Return, risk and every IAPM performance measure. r and m are daily simple returns."""
    r = r.dropna()
    d = rf / D
    ann, vol = r.mean() * D, r.std() * np.sqrt(D)
    down = np.sqrt(np.mean(np.minimum(r - d, 0) ** 2)) * np.sqrt(D)
    mdd = max_drawdown(r)
    cagr = float((1 + r).prod() ** (D / len(r)) - 1)
    q = np.quantile(r, 0.05)
    out = {"Annual return": ann, "CAGR": cagr, "Volatility": vol, "Variance": vol ** 2, "Downside deviation": down,
           "Skewness": float(skew(r)), "Excess kurtosis": float(kurtosis(r)), "Max drawdown": mdd,
           "VaR 95% (1 day)": -q, "Expected shortfall 95%": -r[r <= q].mean(),
           "Sharpe": (ann - rf) / vol if vol > 0 else np.nan, "Sortino": (ann - rf) / down if down > 0 else np.nan,
           "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan}
    if m is not None:
        z = pd.concat([r, m], axis=1, keys=["r", "m"], sort=True).dropna()
        if len(z) > 30 and z["m"].std() > 0:
            b = z.cov().loc["r", "m"] / z["m"].var()
            am, vm, ar = z["m"].mean() * D, z["m"].std() * np.sqrt(D), z["r"].mean() * D
            ex = z["r"] - z["m"]
            te = ex.std() * np.sqrt(D)
            up, dn = z[z.m > 0], z[z.m < 0]
            same = te < 1e-6
            out.update({
                "Beta": b, "Treynor": (ar - rf) / b if abs(b) > 0.05 else np.nan,
                "Jensen's alpha": ar - (rf + b * (am - rf)), "CAPM required return": rf + b * (am - rf),
                "M-squared": rf + (ar - rf) / (z["r"].std() * np.sqrt(D)) * vm,
                "Tracking error": te, "Information ratio": np.nan if same else (ar - am) / te,
                "Upside capture": up.r.mean() / up.m.mean() * 100, "Downside capture": dn.r.mean() / dn.m.mean() * 100,
                "Correlation with market": z.corr().loc["r", "m"], "R-squared": z.corr().loc["r", "m"] ** 2,
                "Market return": am, "Market volatility": vm})
    return out


def capm(r, m, rf=0.065):
    z = pd.concat([r, m], axis=1, keys=["r", "m"], sort=True).dropna() - rf / D
    f = sm.OLS(z["r"], sm.add_constant(z["m"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return {"alpha": float(f.params["const"]) * D, "alpha_p": float(f.pvalues["const"]), "beta": float(f.params["m"]),
            "beta_se": float(f.bse["m"]), "beta_p": float(f.pvalues["m"]), "r2": float(f.rsquared), "n": int(f.nobs)}


def factor_model(r, factors: pd.DataFrame):
    """APT-style regression on several market factors (all in daily changes)."""
    z = pd.concat([r.rename("r"), factors], axis=1, sort=True).dropna()
    f = sm.OLS(z["r"], sm.add_constant(z.drop(columns="r"))).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    t = pd.DataFrame({"Factor": f.params.index, "Sensitivity": f.params.values, "Std error": f.bse.values,
                      "p-value": f.pvalues.values}).replace({"const": "Alpha (daily)"})
    return t, float(f.rsquared), int(f.nobs)


def garch(r, h=21):
    """Fits five volatility models, keeps the lowest AIC and forecasts volatility."""
    x = (r.dropna() * 100).reset_index(drop=True)
    specs = {"ARCH(1)": dict(vol="ARCH", p=1), "GARCH(1,1)": dict(vol="GARCH", p=1, q=1),
             "GJR-GARCH": dict(vol="GARCH", p=1, o=1, q=1), "EGARCH": dict(vol="EGARCH", p=1, o=1, q=1),
             "GARCH-t": dict(vol="GARCH", p=1, q=1, dist="t")}
    rows, fits = [], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n, kw in specs.items():
            try:
                f = arch_model(x, mean="Constant", **kw).fit(disp="off", show_warning=False)
                if f.convergence_flag == 0 and np.isfinite(f.aic):
                    fits[n] = f
                    rows.append((n, f.aic, f.bic, f.loglikelihood))
            except Exception:
                continue
        arch_p = float(het_arch(x - x.mean(), nlags=5)[1])
    if not fits:
        sd = float(x.std())
        return {"table": pd.DataFrame(columns=["Model", "AIC", "BIC", "Log-likelihood"]), "best": "Constant",
                "cond": pd.Series(sd * np.sqrt(D) / 100, index=r.dropna().index), "arch_p": arch_p,
                "forecast": np.full(h, sd * np.sqrt(D) / 100), "annual": sd * np.sqrt(D) / 100, "params": None,
                "persistence": np.nan, "leverage_p": np.nan}
    t = pd.DataFrame(rows, columns=["Model", "AIC", "BIC", "Log-likelihood"]).sort_values("AIC").reset_index(drop=True)
    best = t.iloc[0]["Model"]
    f = fits[best]
    if best == "EGARCH":
        fc = f.forecast(horizon=h, method="simulation", simulations=2000, reindex=False,
                        random_state=np.random.RandomState(42)).variance.values[-1]
    else:
        fc = f.forecast(horizon=h, reindex=False).variance.values[-1]
    p = f.params
    pers = {"EGARCH": p.get("beta[1]", np.nan)}.get(
        best, p.get("alpha[1]", 0) + p.get("beta[1]", 0) + p.get("gamma[1]", 0) / 2)
    lev = next((fits[k].pvalues.get("gamma[1]", np.nan) for k in ("GJR-GARCH", "EGARCH") if k in fits), np.nan)
    path = np.sqrt(np.clip(fc, 1e-8, None)) * np.sqrt(D) / 100
    return {"table": t, "best": best, "cond": pd.Series(np.asarray(f.conditional_volatility) * np.sqrt(D) / 100,
                                                          index=r.dropna().index),
            "forecast": path, "annual": float(np.sqrt(np.mean(path ** 2))), "arch_p": arch_p,
            "params": pd.DataFrame({"Estimate": f.params, "p-value": f.pvalues}), "persistence": float(pers),
            "leverage_p": float(lev)}


EVENTS = {
    "General election result (4 Jun 2024)": "2024-06-04",
    "Union Budget (23 Jul 2024)": "2024-07-23",
    "Union Budget (1 Feb 2025)": "2025-02-01",
    "RBI cuts repo rate to 6.25% (7 Feb 2025)": "2025-02-07",
    "Global tariff sell-off (7 Apr 2025)": "2025-04-07",
    "RBI cuts repo rate to 5.50% (6 Jun 2025)": "2025-06-06",
    "RBI off-cycle rate rise (4 May 2022)": "2022-05-04",
    "Russia-Ukraine war begins (24 Feb 2022)": "2022-02-24",
}


def event_study(r, m, date, before=5, after=10, est=120):
    """Market-model abnormal returns around an event, with a t-test on the cumulative effect."""
    z = pd.concat([r, m], axis=1, keys=["r", "m"], sort=True).dropna()
    pos = z.index.searchsorted(pd.Timestamp(date))
    lo = pos - before - est
    if lo < 0 or pos + after >= len(z):
        return None
    e = z.iloc[lo:pos - before]
    f = sm.OLS(e["r"], sm.add_constant(e["m"])).fit()
    w = z.iloc[pos - before:pos + after + 1]
    ar = w["r"] - (f.params["const"] + f.params["m"] * w["m"])
    car = ar.cumsum()
    se = np.sqrt(f.mse_resid)
    t = float(car.iloc[-1] / (se * np.sqrt(len(ar))))
    return {"table": pd.DataFrame({"Day": range(-before, after + 1), "Date": w.index, "Abnormal %": ar.values * 100,
                                   "CAR %": car.values * 100}),
            "car": float(car.iloc[-1]), "t": t, "p": float(2 * norm.sf(abs(t))), "day": str(z.index[pos].date()),
            "band": 1.96 * se * np.sqrt(np.arange(1, len(ar) + 1)) * 100}


def stress(weights: pd.Series, betas: pd.Series, vols: pd.Series, amount):
    """What a market shock could mean for the portfolio through beta."""
    b = float((weights * betas.reindex(weights.index).fillna(1)).sum())
    rows = [(n, s * 100, b * s * 100, b * s * amount) for n, s in
            (("Mild fall", -.05), ("Correction", -.10), ("Bear market", -.20), ("Crash", -.35), ("Rally", .10))]
    return pd.DataFrame(rows, columns=["Scenario", "Nifty 50 move %", "Portfolio effect %", "Effect ₹"]), b


def markov(r, thr=0.005):
    """Three-state Markov chain of daily moves: down, flat, up."""
    s = np.where(r < -thr, 0, np.where(r > thr, 2, 1))
    m = np.zeros((3, 3))
    for a, b in zip(s[:-1], s[1:]):
        m[a, b] += 1
    n = m.sum(1, keepdims=True)
    p = np.divide(m, n, out=np.full_like(m, 1 / 3), where=n > 0)
    w, v = np.linalg.eig(p.T)
    st = np.real(v[:, np.argmin(np.abs(w - 1))])
    st = st / st.sum()
    names = ["Down", "Flat", "Up"]
    exp = m.sum(1, keepdims=True) * m.sum(0) / m.sum()
    chi = float(((m - exp) ** 2 / np.where(exp > 0, exp, 1)).sum())
    from scipy.stats import chi2
    return {"P": pd.DataFrame(p, index=names, columns=names), "steady": pd.Series(st, index=names),
            "now": names[s[-1]], "next": pd.Series(p[s[-1]], index=names), "chi2_p": float(chi2.sf(chi, 4))}
