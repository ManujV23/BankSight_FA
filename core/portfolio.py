"""Stage 5. Combines expected return (stages 2-3) and risk (stage 4) into weights."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

from .config import TRADING_DAYS as D


def _solve(fun, n, cons=(), lo=0.0, hi=1.0, jac=None, w0=None):
    w0 = np.full(n, 1 / n) if w0 is None else w0
    c = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}, *cons]
    r = minimize(fun, w0, jac=jac, method="SLSQP", bounds=[(lo, hi)] * n, constraints=c,
                 options={"ftol": 1e-13, "maxiter": 1000})
    w = r.x
    ok = abs(w.sum() - 1) < 1e-5 and w.min() > lo - 1e-5 and w.max() < hi + 1e-5
    return (np.clip(w, lo, hi) if ok else None)


def stats(w, mu, S, rf):
    r, v = float(w @ mu), float(np.sqrt(max(w @ S @ w, 0)))
    return r, v, (r - rf) / v if v > 1e-12 else np.nan


def min_variance(mu, S, lo=0.0, hi=1.0, target=None):
    n = len(mu)
    k = 1 / np.trace(S) * n
    cons = [] if target is None else [{"type": "eq", "fun": lambda w: (w @ mu - target) * 10, "jac": lambda w: mu * 10}]
    return _solve(lambda w: k * (w @ S @ w), n, cons, lo, hi, jac=lambda w: 2 * k * (S @ w))


def max_sharpe(mu, S, rf, lo=0.0, hi=1.0):
    n = len(mu)
    best = None
    starts = [np.full(n, 1 / n), np.eye(n)[int(np.argmax((mu - rf) / np.sqrt(np.diag(S))))] * 0.7 + 0.3 / n]
    for w0 in starts:
        w = _solve(lambda w: -(w @ mu - rf) / np.sqrt(w @ S @ w), n, lo=lo, hi=hi, w0=np.clip(w0, lo, hi))
        if w is not None and (best is None or stats(w, mu, S, rf)[2] > stats(best, mu, S, rf)[2] + 1e-9):
            best = w
    return best


def risk_parity(S):
    n = len(S)
    sd = np.sqrt(np.diag(S))
    w = (1 / sd) / (1 / sd).sum()
    for _ in range(500):
        rc = w * (S @ w)
        w_new = w * (rc.mean() / rc) ** 0.5
        w_new /= w_new.sum()
        if np.abs(w_new - w).max() < 1e-10:
            break
        w = w_new
    return w


def max_return(mu, hi=1.0):
    w, left = np.zeros(len(mu)), 1.0
    for i in np.argsort(-mu):
        w[i] = min(hi, left)
        left -= w[i]
    return w


def mean_reversion(px, hi=1.0, look=60):
    """More weight to assets trading below their own recent average (class: mean reversion portfolio)."""
    lp = np.log(px)
    z = ((lp - lp.rolling(look).mean()) / lp.rolling(look).std()).iloc[-1]
    s = np.exp(-z.clip(-2.5, 2.5))
    w = (s / s.sum()).to_numpy(copy=True)
    for _ in range(50):
        over = w > hi
        if not over.any() or hi * len(w) <= 1:
            break
        extra = (w[over] - hi).sum()
        w[over] = hi
        w[~over] += extra * w[~over] / w[~over].sum()
    return w, z


def utility_weights(mu, S, A, lo=0.0, hi=1.0):
    """Investor with risk aversion A maximises U = E(r) - A/2 x variance."""
    return _solve(lambda w: -(w @ mu - 0.5 * A * (w @ S @ w)), len(mu), lo=lo, hi=hi)


def goal_program(mu, vol, beta, t_ret, t_vol, t_beta, pri=(3, 2, 1), hi=0.4):
    """Weighted goal programming: come as close as possible to three goals.

    Decision variables: weights plus under/over-achievement of each goal. Risk uses the weighted
    average volatility, which is linear and slightly overstates true portfolio risk.
    """
    n = len(mu)
    c = np.r_[np.zeros(n), pri[0] / max(abs(t_ret), .01), 0, 0, pri[1] / t_vol, 0, pri[2] / max(t_beta, .1)]
    A, b = np.zeros((4, n + 6)), np.array([1, t_ret, t_vol, t_beta])
    A[0, :n] = 1
    for i, v in enumerate((mu, vol, beta)):
        A[i + 1, :n] = v
        A[i + 1, n + 2 * i], A[i + 1, n + 2 * i + 1] = 1, -1
    r = linprog(c, A_eq=A, b_eq=b, bounds=[(0, hi)] * n + [(0, None)] * 6, method="highs")
    if not r.success:
        return None
    w, d = r.x[:n], r.x[n:]
    got = [mu @ w, vol @ w, beta @ w]
    t = pd.DataFrame({"Goal": ["Return at least", "Volatility at most", "Beta at most"], "Target": [t_ret, t_vol, t_beta],
                      "Achieved": got, "Missed by": [d[0], d[3], d[5]]})
    t["Met"] = np.where(t["Missed by"] < 1e-6, "Yes", "No")
    return w, t


def frontier(mu, S, lo=0.0, hi=1.0, n=40):
    g = min_variance(mu, S, lo, hi)
    if g is None:
        return pd.DataFrame(), np.empty((0, len(mu)))
    if lo >= 0:
        top = float(max_return(mu, hi) @ mu)
    else:
        r = linprog(-mu, A_eq=np.ones((1, len(mu))), b_eq=[1], bounds=[(lo, hi)] * len(mu))
        top = float(-r.fun) if r.success else float(mu.max())
    rows, W, w0 = [], [], g
    for t in np.linspace(float(g @ mu), top, n):
        w = _solve(lambda w: (w @ S @ w) / np.trace(S) * len(mu), len(mu),
                   [{"type": "eq", "fun": lambda w, t=t: (w @ mu - t) * 10, "jac": lambda w: mu * 10}], lo, hi,
                   jac=lambda w: 2 * (S @ w) / np.trace(S) * len(mu), w0=w0)
        if w is not None and abs(w @ mu - t) < 1e-4:
            rows.append((np.sqrt(w @ S @ w), t))
            W.append(w)
            w0 = w
    return pd.DataFrame(rows, columns=["Risk", "Return"]), np.array(W)


def cloud(mu, S, rf, n=2500, seed=42, hi=1.0):
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.full(len(mu), 0.7), n)
    W = W[W.max(1) <= hi + 1e-9]
    r, v = W @ mu, np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
    return pd.DataFrame({"Risk": v, "Return": r, "Sharpe": (r - rf) / v})


def build_all(mu, S, rf, px=None, lo=0.0, hi=1.0, A=4.0):
    """Every portfolio rule on the same inputs."""
    names = list(mu.index)
    m, C, n = mu.to_numpy(float), S.loc[names, names].to_numpy(float), len(names)
    hi = max(hi, 1 / n + 1e-6)
    P = {"Equal weight": np.full(n, 1 / n), "Minimum risk": min_variance(m, C, lo, hi),
         "Maximum Sharpe": max_sharpe(m, C, rf, lo, hi), "Risk parity": risk_parity(C),
         "Maximum return": max_return(m, hi), "Your risk level": utility_weights(m, C, A, lo, hi)}
    if px is not None and len(px) > 80:
        P["Mean reversion"] = mean_reversion(px[names], hi)[0]
    P = {k: v for k, v in P.items() if v is not None}
    W = pd.DataFrame(P, index=names)
    t = pd.DataFrame([(k, *stats(W[k].to_numpy(), m, C, rf)) for k in W], columns=["Portfolio", "Return", "Risk", "Sharpe"])
    return W, t.set_index("Portfolio")


def tangency_free(mu, S, rf):
    """Closed-form tangency portfolio with unrestricted short selling."""
    x = np.linalg.solve(S, mu - rf)
    return x / x.sum()


def capital_allocation(ret, vol, rf, A):
    """Share of money in the risky portfolio when a risk-free asset is available."""
    y = (ret - rf) / (A * vol ** 2)
    return float(y), float(rf + y * (ret - rf)), float(abs(y) * vol)


def attribution(w_p, w_b, r, groups):
    """Brinson-Fachler: allocation, selection and interaction by group."""
    d = pd.DataFrame({"wp": w_p, "wb": w_b, "r": r, "g": groups}).fillna(0)
    Rb = float((d.wb * d.r).sum())
    rows = []
    for g, x in d.groupby("g"):
        a, b = x.wp.sum(), x.wb.sum()
        rb = (x.wb * x.r).sum() / b if b > 1e-12 else x.r.mean()
        rp = (x.wp * x.r).sum() / a if a > 1e-12 else rb
        rows.append((g, a, b, rp, rb, (a - b) * (rb - Rb), b * (rp - rb), (a - b) * (rp - rb)))
    t = pd.DataFrame(rows, columns=["Group", "Portfolio weight", "Benchmark weight", "Portfolio return",
                                    "Benchmark return", "Allocation", "Selection", "Interaction"])
    t["Total"] = t[["Allocation", "Selection", "Interaction"]].sum(axis=1)
    return t, float((d.wp * d.r).sum() - Rb)


def simulate(mu, vol, years, amount, n=3000, seed=7):
    """Range of outcomes for one portfolio, assuming normal log returns."""
    rng = np.random.default_rng(seed)
    steps = max(12, int(years * 12))
    dt = years / steps
    z = rng.standard_normal((n, steps))
    path = amount * np.exp(np.cumsum((mu - vol ** 2 / 2) * dt + vol * np.sqrt(dt) * z, axis=1))
    path = np.c_[np.full(n, amount), path]
    q = np.percentile(path, [5, 25, 50, 75, 95], axis=0)
    return pd.DataFrame(q.T, columns=["5%", "25%", "50%", "75%", "95%"], index=np.linspace(0, years, steps + 1)), \
        float((path[:, -1] < amount).mean())


def factor_scores(px):
    """Momentum, low-volatility and trend factors ranked inside the chosen set."""
    r = px.pct_change().dropna()
    n = len(px)
    mom = px.iloc[-22] / px.iloc[-min(n, 253)] - 1 if n > 60 else px.iloc[-1] / px.iloc[0] - 1
    t = pd.DataFrame({"12-1 month momentum": mom, "Volatility": r.tail(D).std() * np.sqrt(D),
                      "Distance from 200-day average": px.iloc[-1] / px.tail(200).mean() - 1})
    z = lambda s: (s - s.mean()) / s.std() if s.std() > 0 else s * 0
    t["Factor score"] = (z(t.iloc[:, 0]) - z(t["Volatility"]) + z(t.iloc[:, 2])) / 3
    return t.sort_values("Factor score", ascending=False)
