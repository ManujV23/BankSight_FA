"""Market data: live first, saved copy second, never silently invented.

Order of sources for a price series
  1. Yahoo Finance through yfinance (mutual funds: AMFI NAVs through mfapi.in)
  2. Yahoo's chart service called directly
  3. The last copy this app saved (data/cache)
  4. The snapshot shipped with the app (data/snapshot)
Every result says which source was used and the date of its last price.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np
import pandas as pd

from . import universe as U
from .config import DATA, PERIODS

logging.getLogger("yfinance").setLevel(logging.CRITICAL)
SNAP, CACHE = DATA / "snapshot", DATA / "cache"
TTL_LIVE, TTL_SAVED, TTL_QUOTES = 900, 180, 60
COLS = ["Open", "High", "Low", "Close", "Volume"]
_store: dict = {}
_quotes: dict = {"t": 0.0, "v": {}}
_lock = threading.Lock()
_net = {"fails": 0, "until": 0.0}


@dataclass(frozen=True)
class Meta:
    source: str            # "Live", "Saved" or "None"
    as_of: str
    ohlc: bool = True      # False when only closing prices exist
    message: str = ""


def _fname(symbol):
    return re.sub(r"[^A-Za-z0-9.\-]", "_", symbol) + ".csv"


def _net_ok():
    return time.time() >= _net["until"]


def _net_result(ok):
    """Pause live calls for three minutes after repeated failures so pages stay fast."""
    with _lock:
        _net["fails"] = 0 if ok else _net["fails"] + 1
        if _net["fails"] >= 3:
            _net.update(until=time.time() + 180, fails=0)


def reset():
    """Used by the Refresh button."""
    with _lock:
        _store.clear()
        _quotes.update(t=0.0)
        _net.update(fails=0, until=0.0)


def _get_json(url, params=None):
    try:
        from curl_cffi import requests as rq
        r = rq.get(url, params=params, impersonate="chrome", timeout=12)
    except ImportError:
        import requests as rq
        r = rq.get(url, params=params, timeout=12, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.json()


def parse_chart(js) -> pd.DataFrame:
    """Turn Yahoo's chart JSON into adjusted OHLCV."""
    r = js["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    tz = r["meta"].get("exchangeTimezoneName", "Asia/Kolkata")
    df = pd.DataFrame({k.title(): q[k] for k in ("open", "high", "low", "close", "volume")},
                      index=pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(tz))
    adj = r["indicators"].get("adjclose")
    if adj:
        ratio = pd.Series(adj[0]["adjclose"], index=df.index, dtype=float) / df["Close"].astype(float)
        for c in COLS[:4]:
            df[c] = df[c].astype(float) * ratio
    return df


def tidy(df: pd.DataFrame, daily=True) -> pd.DataFrame:
    """Sort, de-duplicate and drop unusable rows, including no-trade days.

    A day with zero volume and an unchanged close is a holiday row that the vendor filled in
    (18 Mar 2025 and 15 Jan 2026 in the project data). It is removed everywhere in the app.
    """
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    for c in COLS:
        if c not in df:
            df[c] = 0.0 if c == "Volume" else df["Close"]
    df = df[COLS].apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    if daily:
        df.index = df.index.normalize()
    df.index.name = "Date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df["Close"] > 0]
    df["Volume"] = df["Volume"].fillna(0)
    for c in COLS[:3]:
        df[c] = df[c].where(df[c] > 0).fillna(df["Close"])
    if daily and (df["Volume"] > 0).mean() > 0.5:
        ghost = (df["Volume"] == 0) & (df["Close"].pct_change().abs() < 1e-9)
        df = df[~ghost]
    return df


def _live(symbol):
    if symbol.startswith("MF:"):
        js = _get_json(f"https://api.mfapi.in/mf/{symbol[3:]}")
        s = pd.DataFrame(js["data"])
        s.index = pd.to_datetime(s["date"], format="%d-%m-%Y")
        df = pd.DataFrame({"Close": pd.to_numeric(s["nav"], errors="coerce")})
        df = df[df.index >= pd.Timestamp.today() - pd.DateOffset(years=6)]
    else:
        df = None
        try:
            import yfinance as yf
            df = yf.Ticker(symbol).history(
                start=(pd.Timestamp.today() - pd.DateOffset(years=6)).strftime("%Y-%m-%d"),
                interval="1d", auto_adjust=True)
        except Exception:
            df = None
        if df is None or len(df) == 0:
            df = parse_chart(_get_json(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}",
                {"period1": int(time.time() - 6 * 365.25 * 86400), "period2": int(time.time()) + 86400,
                 "interval": "1d", "includeAdjustedClose": "true"}))
    df = tidy(df)
    if len(df) < 2:
        raise ValueError("no prices returned")
    return df[df.index >= df.index[-1] - pd.DateOffset(years=6)]


def _saved(symbol):
    best = None
    for folder in (CACHE, SNAP):
        p = folder / _fname(symbol)
        if p.exists():
            try:
                d = tidy(pd.read_csv(p, index_col=0, parse_dates=True))
            except Exception:
                continue
            if len(d) and (best is None or d.index[-1] > best.index[-1]):
                best = d
    return best


def _raw(symbol):
    now = time.time()
    hit = _store.get(symbol)
    if hit and now - hit[0] < (TTL_LIVE if hit[2].source == "Live" else TTL_SAVED):
        return hit[1], hit[2]
    df = meta = None
    if _net_ok():
        try:
            df = _live(symbol)
            _net_result(True)
            meta = Meta("Live", str(df.index[-1].date()), _has_ohlc(df))
            try:
                CACHE.mkdir(parents=True, exist_ok=True)
                df.round(6).to_csv(CACHE / _fname(symbol))
            except OSError:
                pass
        except Exception:
            _net_result(False)
            df = None
    if df is None:
        df = _saved(symbol)
        if df is not None:
            meta = Meta("Saved", str(df.index[-1].date()), _has_ohlc(df),
                        "Live prices are not reachable right now, so this uses the saved copy.")
        else:
            df = pd.DataFrame(columns=COLS, index=pd.DatetimeIndex([], name="Date"), dtype=float)
            meta = Meta("None", "", False, "No live price and no saved copy yet. Check the internet "
                                          "connection, then press Refresh.")
    _store[symbol] = (now, df, meta)
    return df, meta


def _has_ohlc(df):
    return bool(((df["High"] - df["Low"]).abs() > 1e-9).tail(250).mean() > 0.5)


def history(symbol: str) -> tuple[pd.DataFrame, Meta]:
    """Up to six years of daily adjusted prices in the asset's display unit."""
    a = U.get(symbol)
    df, meta = _raw(symbol)
    if a.usd and len(df):
        fx, fxm = _raw("INR=X")
        if not len(fx):
            return df.iloc[0:0], Meta("None", "", False, "The USD/INR rate needed for conversion is unavailable.")
        rate = fx["Close"].reindex(df.index.union(fx.index)).ffill().reindex(df.index)
        df = df.copy()
        for c in COLS[:4]:
            df[c] = df[c] * rate * a.factor
        df = df.dropna(subset=["Close"])
        if fxm.source != "Live" and meta.source == "Live":
            meta = Meta("Saved", meta.as_of, meta.ohlc, "Converted with a saved USD/INR rate.")
    return df, meta


def window(df, period="5Y"):
    if not len(df):
        return df
    yrs = PERIODS[period]
    off = pd.DateOffset(months=6) if yrs < 1 else pd.DateOffset(years=int(yrs))
    return df[df.index > df.index[-1] - off]


def warm(symbols):
    """Download several symbols in parallel."""
    need = [s for s in dict.fromkeys(symbols) if s not in _store or time.time() - _store[s][0] > TTL_SAVED]
    if len(need) > 1:
        with ThreadPoolExecutor(max_workers=5) as ex:
            list(ex.map(_raw, need))


def panel(symbols, period="5Y"):
    """Aligned closing prices for several assets on their common dates."""
    syms = list(dict.fromkeys(symbols))
    warm(syms + (["INR=X"] if any(U.get(s).usd for s in syms) else []))
    got = {s: history(s) for s in syms}
    cols = {s: d["Close"] for s, (d, _) in got.items() if len(d)}
    missing = [s for s in syms if s not in cols]
    if not cols:
        return pd.DataFrame(), missing, {s: m for s, (_, m) in got.items()}
    px = pd.concat(cols, axis=1, sort=True)
    last = min(d.index[-1] for d in cols.values())
    px = px[px.index <= last].dropna()
    return window(px, period), missing, {s: m for s, (_, m) in got.items()}


def intraday(symbol, days=5, interval="15m"):
    """Short-term bars for the 1D and 5D chart buttons. Live only."""
    a = U.get(symbol)
    if symbol.startswith("MF:") or not _net_ok():
        return pd.DataFrame(columns=COLS)
    key = f"{symbol}|{days}|{interval}"
    hit = _store.get(key)
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    try:
        df = tidy(parse_chart(_get_json(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol, safe='')}",
            {"range": f"{days}d", "interval": interval})), daily=False)
        if a.usd:
            fx = float(_raw("INR=X")[0]["Close"].iloc[-1])
            df[COLS[:4]] = df[COLS[:4]] * fx * a.factor
        _net_result(True)
    except Exception:
        _net_result(False)
        df = pd.DataFrame(columns=COLS)
    _store[key] = (time.time(), df, None)
    return df


def quotes(symbols) -> dict:
    """Latest price and day change: {symbol: (price, change %, source, date)}."""
    syms = list(symbols)
    now = time.time()
    if now - _quotes["t"] > TTL_QUOTES:
        _quotes.update(t=now, v={})
    out = _quotes["v"]
    need = [s for s in syms if s not in out]
    yahoo = [s for s in need if not s.startswith("MF:")]
    if yahoo and _net_ok():
        ask = list(dict.fromkeys(yahoo + ["INR=X"]))
        live = {}
        for i in range(0, len(ask), 20):
            if not _net_ok():
                break
            try:
                js = _get_json("https://query1.finance.yahoo.com/v8/finance/spark",
                               {"symbols": ",".join(ask[i:i + 20]), "range": "1d", "interval": "1d"})
                live.update(js)
                _net_result(True)
            except Exception:
                _net_result(False)
        fx = (live.get("INR=X") or {}).get("fulldayPrice")
        for s in yahoo:
            q = live.get(s) or {}
            p, ch = q.get("fulldayPrice"), q.get("fulldayChangePercent")
            a = U.get(s)
            if p and (not a.usd or fx):
                ts = (q.get("timestamp") or [None])[-1]
                day = str(pd.Timestamp(ts, unit="s", tz="UTC").tz_convert("Asia/Kolkata").date()) if ts else ""
                out[s] = (p * (fx * a.factor if a.usd else 1), ch, "Live", day)
    mf = [s for s in need if s.startswith("MF:")]
    if mf and _net_ok():
        warm(mf)
    for s in need:
        if s in out:
            continue
        df, m = _store[s][1:] if s in _store else ((_saved(s), None))
        if s.startswith("MF:") or U.get(s).usd is False:
            if df is not None and len(df) > 1:
                c = df["Close"]
                out[s] = (float(c.iloc[-1]), float(c.iloc[-1] / c.iloc[-2] - 1) * 100,
                          m.source if m else "Saved", str(df.index[-1].date()))
                continue
        out[s] = (None, None, "None", "")
    return {s: out[s] for s in syms}


def search(text: str) -> list[tuple[str, str]]:
    """Find any listed symbol. Falls back to the built-in list when offline."""
    t = text.strip().lower()
    if not t:
        return []
    local = [(a.symbol, f"{a.name} ({a.cls})") for a in U.BY_SYMBOL.values()
             if t in a.name.lower() or t in a.symbol.lower() or t in a.short.lower()]
    if _net_ok():
        try:
            js = _get_json("https://query1.finance.yahoo.com/v1/finance/search",
                           {"q": text, "quotesCount": 12, "newsCount": 0, "region": "IN", "lang": "en-IN"})
            for q in js.get("quotes", []):
                s = q.get("symbol", "")
                if s and s not in [x[0] for x in local] and (s.endswith((".NS", ".BO")) or s.startswith("^")):
                    local.append((s, f"{q.get('longname') or q.get('shortname') or s} ({q.get('exchDisp', '')})"))
        except Exception:
            pass
    return local[:15]


def fundamentals(symbol) -> dict:
    """Company facts for valuation multiples. Live only; empty when unavailable."""
    key = f"{symbol}|info"
    hit = _store.get(key)
    if hit and time.time() - hit[0] < 21600:
        return hit[1]
    info = {}
    if _net_ok() and symbol.endswith((".NS", ".BO")):
        try:
            import yfinance as yf
            info = dict(yf.Ticker(symbol).info or {})
        except Exception:
            info = {}
    if info:
        _store[key] = (time.time(), info, None)
    return info


def statements(symbol):
    """Annual income statement, balance sheet and cash flow (live only)."""
    key = f"{symbol}|fs"
    hit = _store.get(key)
    if hit:
        return hit[1]
    out = None
    if _net_ok():
        try:
            import yfinance as yf
            t = yf.Ticker(symbol)
            inc, bal, cf = t.income_stmt, t.balance_sheet, t.cashflow
            if len(inc) and len(bal):
                out = (inc, bal, cf)
        except Exception:
            out = None
    if out:
        _store[key] = (time.time(), out, None)
    return out


def simple_returns(px):
    return px.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
