"""Technical indicators used on charts, in trading rules and as ML features."""
import numpy as np
import pandas as pd


def sma(s, n):
    return s.rolling(n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(com=n - 1, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(com=n - 1, min_periods=n).mean()
    return (100 - 100 / (1 + up / dn.replace(0, np.nan))).where(dn > 0, 100).where(up.notna())


def macd(s, fast=12, slow=26, signal=9):
    line = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def bollinger(s, n=20, k=2):
    mid, sd = s.rolling(n).mean(), s.rolling(n).std()
    return mid, mid + k * sd, mid - k * sd


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(com=n - 1, min_periods=n).mean()


def adx(df, n=14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n).replace(0, np.nan)
    pdi = 100 * plus.ewm(com=n - 1, min_periods=n).mean() / a
    mdi = 100 * minus.ewm(com=n - 1, min_periods=n).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(com=n - 1, min_periods=n).mean(), pdi, mdi


def supertrend(df, n=10, k=3.0):
    """Returns +1 (up-trend) or -1 (down-trend) and the trailing line."""
    a = atr(df, n).to_numpy()
    mid = ((df["High"] + df["Low"]) / 2).to_numpy()
    c = df["Close"].to_numpy()
    ub, lb = mid + k * a, mid - k * a
    side, line = np.zeros(len(c)), np.full(len(c), np.nan)
    fu = fl = np.nan
    d = 1
    for i in range(len(c)):
        if np.isnan(a[i]):
            continue
        fu = ub[i] if np.isnan(fu) or ub[i] < fu or c[i - 1] > fu else fu
        fl = lb[i] if np.isnan(fl) or lb[i] > fl or c[i - 1] < fl else fl
        d = -1 if (d == 1 and c[i] < fl) else (1 if (d == -1 and c[i] > fu) else d)
        side[i], line[i] = d, fl if d == 1 else fu
    return pd.Series(side, index=df.index), pd.Series(line, index=df.index)


def technical_summary(df):
    """Simple reading of ten common indicators: +1 bullish, -1 bearish, 0 neutral."""
    c = df["Close"]
    p = float(c.iloc[-1])
    rows = []

    def add(name, val, score, why):
        rows.append((name, val, score, why))

    for n in (20, 50, 200):
        if len(c) >= n:
            m = float(sma(c, n).iloc[-1])
            add(f"SMA {n}", m, 1 if p > m else -1, "Price above average" if p > m else "Price below average")
    if len(c) >= 40:
        f, s = float(ema(c, 12).iloc[-1]), float(ema(c, 26).iloc[-1])
        add("EMA 12 vs 26", f - s, 1 if f > s else -1, "Short trend above long" if f > s else "Short trend below long")
        line, sig, h = macd(c)
        add("MACD", float(h.iloc[-1]), 1 if h.iloc[-1] > 0 else -1, "Above signal line" if h.iloc[-1] > 0 else "Below signal line")
        r = float(rsi(c).iloc[-1])
        add("RSI 14", r, 1 if r < 30 else (-1 if r > 70 else 0),
            "Oversold" if r < 30 else ("Overbought" if r > 70 else "Neutral zone"))
        mid, ub, lb = bollinger(c)
        add("Bollinger", p, 1 if p < lb.iloc[-1] else (-1 if p > ub.iloc[-1] else 0),
            "Below lower band" if p < lb.iloc[-1] else ("Above upper band" if p > ub.iloc[-1] else "Inside bands"))
        roc = float(c.iloc[-1] / c.iloc[-21] - 1)
        add("1-month momentum", roc * 100, 1 if roc > 0.02 else (-1 if roc < -0.02 else 0), "20-day price change")
        a, pdi, mdi = adx(df)
        if np.isfinite(a.iloc[-1]):
            strong = a.iloc[-1] > 25
            add("ADX 14", float(a.iloc[-1]), (1 if pdi.iloc[-1] > mdi.iloc[-1] else -1) if strong else 0,
                "Strong trend" if strong else "No strong trend")
    return pd.DataFrame(rows, columns=["Indicator", "Value", "Score", "Reading"])
