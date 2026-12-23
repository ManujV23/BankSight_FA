"""Stage 7a. Direction models for one asset: logistic regression, decision tree, random forest."""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from . import indicators as I

FEATURES = {
    "Own return": "Yesterday's return of the asset", "Market return": "Nifty 50 return on the same day",
    "SMA gap": "12-day average relative to 26-day average", "EMA gap": "12-day EMA relative to 26-day EMA",
    "RSI 14": "Momentum oscillator, 0 to 100", "MACD histogram": "MACD minus signal, scaled by price",
    "Bollinger position": "Where the price sits inside its bands", "10-day change": "Price change over 10 days",
    "Volatility 20": "20-day annualised volatility", "Volume ratio": "Volume relative to its 20-day average",
    "Day range": "High minus low, relative to price", "Open to close": "Move during the day",
}


def features(df, mkt=None):
    c = df["Close"]
    f = pd.DataFrame(index=df.index)
    f["Own return"] = c.pct_change()
    if mkt is not None:
        f["Market return"] = mkt.pct_change().reindex(df.index)
    f["SMA gap"] = I.sma(c, 12) / I.sma(c, 26) - 1
    f["EMA gap"] = I.ema(c, 12) / I.ema(c, 26) - 1
    f["RSI 14"] = I.rsi(c)
    f["MACD histogram"] = I.macd(c)[2] / c
    mid, ub, lb = I.bollinger(c)
    f["Bollinger position"] = (c - lb) / (ub - lb).replace(0, np.nan)
    f["10-day change"] = c.pct_change(10)
    f["Volatility 20"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    if (df["Volume"] > 0).mean() > 0.8:
        f["Volume ratio"] = df["Volume"] / df["Volume"].rolling(20).mean().replace(0, np.nan)
    if ((df["High"] - df["Low"]) > 0).mean() > 0.8:
        f["Day range"] = (df["High"] - df["Low"]) / c
        f["Open to close"] = c / df["Open"] - 1
    return f.replace([np.inf, -np.inf], np.nan)


def gain_lift(y, p):
    o = np.argsort(-p, kind="stable")
    s, n = np.asarray(y)[o], len(y)
    k = np.ceil(n * np.arange(.1, 1.01, .1) - 1e-9).astype(int)
    g = np.array([s[:i].sum() for i in k]) / max(s.sum(), 1)
    return pd.DataFrame({"Share contacted": k / n, "Gain": g, "Lift": g / (k / n)})


def score(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"Accuracy": (tp + tn) / len(y), "Sensitivity": rc, "Specificity": tn / max(tn + fp, 1), "Precision": pr,
            "F1": 2 * pr * rc / max(pr + rc, 1e-12), "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def youden(y, p):
    f, t, th = roc_curve(y, p)
    ok = np.isfinite(th)
    return float(th[ok][np.argmax((t - f)[ok])])


def run(df, mkt=None, ahead=1):
    """Chronological 60/20/20 split. Settings and cut-offs come from validation; the test part is used once."""
    X = features(df, mkt)
    fut = df["Close"].shift(-ahead) / df["Close"] - 1
    live = X.dropna().tail(1)
    d = X.assign(y=(fut > 0).astype(int).where(fut.notna())).dropna()
    names = [c for c in d if c != "y"]
    n = len(d)
    if n < 250:
        return None
    a, b = int(n * .6), int(n * .8)
    gap = ahead - 1
    tr, va, te = d.iloc[:a - gap], d.iloc[a:b - gap], d.iloc[b:]
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    grid = {"Logistic regression": [make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)) for c in (.05, 1)],
            "Decision tree": [DecisionTreeClassifier(max_depth=k, min_samples_leaf=l, random_state=42)
                              for k in (2, 3, 4) for l in (30, 50)],
            "Random forest": [RandomForestClassifier(150, max_depth=k, min_samples_leaf=l, random_state=42, n_jobs=1)
                              for k, l in ((3, 30), (5, 20))]}
    out, rows = {}, []
    base = int(tr.y.mean() >= .5)
    base_acc = float((te.y == base).mean())
    for name, cands in grid.items():
        fits = [m.fit(tr[names], tr.y) for m in cands]
        auc = [roc_auc_score(va.y, m.predict_proba(va[names])[:, 1]) for m in fits]
        m = fits[int(np.argmax(auc))]
        pv, pt = m.predict_proba(va[names])[:, 1], m.predict_proba(te[names])[:, 1]
        cut = youden(va.y, pv)
        s5, sy = score(te.y, pt, .5), score(te.y, pt, cut)
        f, t, _ = roc_curve(te.y, pt)
        out[name] = {"model": m, "roc": (f, t), "p_test": pt, "cut": cut, "s5": s5, "sy": sy, "gain": gain_lift(te.y, pt),
                     "p_live": float(m.predict_proba(live[names])[0, 1]) if len(live) else np.nan}
        rows.append((name, max(auc), roc_auc_score(te.y, pt), s5["Accuracy"], base_acc, s5["Sensitivity"], s5["Specificity"],
                     s5["Precision"], s5["F1"], cut, sy["Accuracy"], out[name]["p_live"]))
    t = pd.DataFrame(rows, columns=["Model", "Validation AUC", "Test AUC", "Accuracy", "Baseline", "Sensitivity", "Specificity",
                                    "Precision", "F1", "Youden cut-off", "Accuracy at cut-off", "Chance of rise now"])
    best = t.loc[t["Validation AUC"].idxmax(), "Model"]
    pi = permutation_importance(out[best]["model"], te[names], te.y, scoring="roc_auc", n_repeats=10, random_state=42)
    imp = pd.DataFrame({"Feature": names, "AUC drop": pi.importances_mean, "SD": pi.importances_std}).sort_values(
        "AUC drop", ascending=False)
    lr = out["Logistic regression"]["model"][-1]
    odds = pd.DataFrame({"Feature": names, "Odds ratio (per 1 SD)": np.exp(lr.coef_[0])})
    row = t.set_index("Model").loc[best]
    edge = row["Test AUC"] - .5
    n1 = len(te)
    # Outcomes over several days overlap, so there is less independent evidence than rows.
    se = np.sqrt(1 / (12 * max(min(te.y.sum(), n1 - te.y.sum()), 1)) * 2 * ahead)
    rel = "Useful" if edge > 2 * se and row["Accuracy"] > base_acc else ("Weak" if edge > .02 else "None")
    return {"table": t, "best": best, "models": out, "importance": imp, "odds": odds, "baseline": base_acc,
            "prob": float(row["Chance of rise now"]), "auc": float(row["Test AUC"]), "reliability": rel,
            "rules": export_text(out["Decision tree"]["model"], feature_names=names),
            "split": [(k, str(x.index[0].date()), str(x.index[-1].date()), len(x), float(x.y.mean()))
                      for k, x in (("Training", tr), ("Validation", va), ("Test", te))], "ahead": ahead}
