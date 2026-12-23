"""Stage 6. Rule-based trading strategies and backtests.

Rules see information up to today's close; the trade happens the next day, so there is no look-ahead.
"""
import numpy as np
import pandas as pd

from . import indicators as I
from .config import TRADING_DAYS as D

INFO = {
    "Filtered crossover (project)": "Buy when the 12-day average crosses above the 26-day, with MACD, RSI < 70 and volume > 0.7x average agreeing. Exit on the mirror signal. This is the Point 2 rule.",
    "SMA crossover": "Hold while the short average is above the long average.",
    "MACD": "Hold while MACD is above its signal line.",
    "RSI reversal": "Buy when RSI drops below the lower level, sell when it rises above the upper level.",
    "Bollinger reversal": "Buy below the lower band, exit at the middle band.",
    "Breakout": "Buy a new high over the look-back window, exit at a new low over half that window.",
    "Momentum": "Hold while the price is above its level from N days ago.",
    "Supertrend": "Follow a volatility-based trailing line.",
}
DEFAULTS = {
    "Filtered crossover (project)": {"fast": 12, "slow": 26}, "SMA crossover": {"fast": 20, "slow": 50},
    "MACD": {}, "RSI reversal": {"low": 30, "high": 60}, "Bollinger reversal": {"n": 20, "k": 2.0},
    "Breakout": {"n": 40}, "Momentum": {"n": 126}, "Supertrend": {"n": 10, "k": 3.0},
}


def _hold(entry, exit_, index):
    s = pd.Series(np.nan, index=index)
    s[entry.fillna(False).astype(bool)] = 1.0
    s[exit_.fillna(False).astype(bool)] = 0.0
    return s.ffill().fillna(0)


def position(df, name, p=None, short=False):
    """Target position decided at each close (1 invested, 0 cash, -1 short if allowed)."""
    p = {**DEFAULTS.get(name, {}), **(p or {})}
    c = df["Close"]
    if name in ("Filtered crossover (project)", "SMA crossover"):
        f, s = I.sma(c, int(p["fast"])), I.sma(c, int(p["slow"]))
        if name == "SMA crossover":
            pos = (f > s).astype(float).where(s.notna(), 0)
        else:
            line, sig, _ = I.macd(c)
            r = I.rsi(c)
            has_vol = (df["Volume"] > 0).mean() > 0.5
            vol = df["Volume"] > 0.7 * df["Volume"].rolling(20).mean() if has_vol else pd.Series(True, index=df.index)
            up = (f.shift() <= s.shift()) & (f > s) & (line > sig) & (r < 70) & vol
            dn = (f.shift() >= s.shift()) & (f < s) & (line < sig) & (r > 30) & vol
            pos = _hold(up, dn, df.index)
    elif name == "MACD":
        line, sig, _ = I.macd(c)
        pos = (line > sig).astype(float)
    elif name == "RSI reversal":
        r = I.rsi(c)
        pos = _hold(r < p["low"], r > p["high"], df.index)
    elif name == "Bollinger reversal":
        mid, _, lb = I.bollinger(c, int(p["n"]), p["k"])
        pos = _hold(c < lb, c > mid, df.index)
    elif name == "Breakout":
        n = int(p["n"])
        pos = _hold(c > df["High"].rolling(n).max().shift(), c < df["Low"].rolling(max(5, n // 2)).min().shift(), df.index)
    elif name == "Momentum":
        pos = (c > c.shift(int(p["n"]))).astype(float)
    elif name == "Supertrend":
        side, _ = I.supertrend(df, int(p["n"]), float(p["k"]))
        pos = (side > 0).astype(float)
    else:
        raise KeyError(name)
    if short:
        warm = I.sma(c, 30).notna()
        pos = (pos * 2 - 1).where(warm, 0)
    return pos


def backtest(df, name, start=None, p=None, cost=0.001, stop=0.0, vol_target=0.0, short=False, signal=None, rf=0.065):
    """Runs one rule. cost is per side; stop is a loss limit from entry; vol_target scales the position."""
    if name == "Filtered crossover (project)" and start is not None and signal is None:
        df = df[df.index >= start - pd.Timedelta(days=100)]      # same indicator warm-up as the project files
    pos = position(df, name, p, short) if signal is None else signal
    d = pd.DataFrame({"Close": df["Close"], "Want": pos})
    d["Ret"] = d["Close"].pct_change()
    if vol_target > 0:
        v = d["Ret"].rolling(20).std() * np.sqrt(D)
        d["Want"] = d["Want"] * (vol_target / v).clip(upper=1.0).fillna(0)
    if start is not None:
        d = d[d.index > start].copy()
        if name == "Filtered crossover (project)" and signal is None and not short:
            # Start flat, as in the project: ignore a position opened before the window.
            w = d["Want"] > 0
            if w.iloc[0]:
                first = (~w).idxmax() if (~w).any() else None
                d.loc[:first, "Want"] = 0.0
    d["Ret"] = d["Ret"].fillna(0)
    d.iloc[0, d.columns.get_loc("Ret")] = 0.0
    if stop > 0:
        want, c = d["Want"].to_numpy().copy(), d["Close"].to_numpy()
        entry, blocked = np.nan, False
        for i in range(len(want)):
            if want[i] <= 0:
                entry, blocked = np.nan, False
            elif blocked:
                want[i] = 0
            elif np.isnan(entry):
                entry = c[i]
            elif c[i] < entry * (1 - stop):
                want[i], blocked = 0, True
        d["Want"] = want
    d["Pos"] = d["Want"].shift().fillna(0)
    turn = d["Pos"].diff().abs().fillna(d["Pos"].abs())
    d["Strat"] = d["Pos"] * d["Ret"] - turn * cost
    d["Equity"], d["Hold"] = (1 + d["Strat"]).cumprod(), (1 + d["Ret"]).cumprod()
    tl = trades(d)
    return d, summary(d["Strat"], rf, d["Pos"], tl), summary(d["Ret"], rf), tl


def summary(r, rf=0.065, pos=None, tl=None):
    eq = (1 + r).cumprod()
    x = r - ((1 + rf) ** (1 / D) - 1)
    out = {"Total return": float(eq.iloc[-1] - 1), "CAGR": float(eq.iloc[-1] ** (D / len(r)) - 1) if eq.iloc[-1] > 0 else -1.0,
           "Volatility": float(r.std() * np.sqrt(D)), "Sharpe": float(x.mean() / x.std() * np.sqrt(D)) if x.std() > 0 else np.nan,
           "Max drawdown": float((eq / np.maximum(eq.cummax(), 1) - 1).min())}
    if pos is not None:
        out["Time invested"] = float((pos.abs() > 0).mean())
    if tl is not None:
        out["Trades"] = len(tl)
        out["Win rate"] = float((tl["Return %"] > 0).mean()) if len(tl) else np.nan
        g, l = tl.loc[tl["Return %"] > 0, "Return %"].sum(), -tl.loc[tl["Return %"] < 0, "Return %"].sum()
        out["Profit factor"] = float(g / l) if l > 0 else np.nan
    return out


def trades(d):
    side = np.sign(d["Pos"])
    grp = (side != side.shift()).cumsum()
    rows = []
    for _, x in d[side != 0].groupby(grp[side != 0]):
        rows.append(("Long" if x["Pos"].iloc[0] > 0 else "Short", x.index[0].date(), x.index[-1].date(), len(x),
                     ((1 + x["Strat"]).prod() - 1) * 100, "Open" if x.index[-1] == d.index[-1] else "Closed"))
    return pd.DataFrame(rows, columns=["Side", "From", "To", "Days", "Return %", "Status"])


def compare(df, start=None, cost=0.001, rf=0.065):
    """All strategies on one asset, judged separately on the first 60% and the last 40% of the window."""
    rows = []
    for n in INFO:
        d, s, h, _ = backtest(df, n, start, cost=cost, rf=rf)
        k = int(len(d) * 0.6)
        rows.append((n, s["Total return"], s["CAGR"], s["Volatility"], s["Sharpe"], s["Max drawdown"], s["Time invested"],
                     s["Trades"], s["Win rate"], summary(d["Strat"].iloc[:k], rf)["Sharpe"],
                     summary(d["Strat"].iloc[k:], rf)["Sharpe"], summary(d["Ret"].iloc[k:], rf)["Sharpe"]))
    t = pd.DataFrame(rows, columns=["Strategy", "Total return", "CAGR", "Volatility", "Sharpe", "Max drawdown",
                                    "Time invested", "Trades", "Win rate", "Sharpe first 60%", "Sharpe last 40%",
                                    "Hold Sharpe last 40%"])
    hold = ("Buy and hold", h["Total return"], h["CAGR"], h["Volatility"], h["Sharpe"], h["Max drawdown"], 1.0, 1, np.nan,
            summary(d["Ret"].iloc[:k], rf)["Sharpe"], summary(d["Ret"].iloc[k:], rf)["Sharpe"],
            summary(d["Ret"].iloc[k:], rf)["Sharpe"])
    return pd.concat([t.sort_values("Sharpe first 60%", ascending=False), pd.DataFrame([hold], columns=t.columns)],
                     ignore_index=True)


def sensitivity(df, start=None, cost=0.001, rf=0.065):
    """Sharpe ratio of the SMA rule for many fast/slow pairs: a robust rule works across neighbours."""
    F, S = [5, 10, 15, 20, 30], [30, 50, 75, 100, 150, 200]
    m = pd.DataFrame(index=F, columns=S, dtype=float)
    for f in F:
        for s in S:
            if f < s:
                m.loc[f, s] = backtest(df, "SMA crossover", start, {"fast": f, "slow": s}, cost, rf=rf)[1]["Sharpe"]
    return m


def portfolio_backtest(frames, weights, names, start=None, cost=0.001, rf=0.065, params=None):
    """Applies one chosen rule to every holding, using the weights from the portfolio stage."""
    S, H = {}, {}
    for s, w in weights.items():
        if w > 1e-4:
            d, *_ = backtest(frames[s], names[s] if isinstance(names, dict) else names, start, params, cost, rf=rf)
            S[s], H[s] = d["Strat"] * w, d["Ret"] * w
    a, b = pd.concat(S, axis=1, sort=True).dropna().sum(axis=1), pd.concat(H, axis=1, sort=True).dropna().sum(axis=1)
    return a, b
