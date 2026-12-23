"""Credit risk inside the risk stage: German Credit scoring (Point 4) and policy lapse (Point 5)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier, export_text

from .config import DATA
from .ml import gain_lift, score, youden

NUM = ["Duration", "Credit Amount", "Install_rate", "Present Resident", "Age", "Other installment", "Num_Credits"]
BASE = {"CHK_ACCT": "no-account", "Credit History": "all-paid-duly", "Balance in Savings A/C": "unknown",
        "Employment": "unemployed", "Marital status": "single", "Job": "skilled"}
LABEL = {"CHK_ACCT": "Checking account", "Install_rate": "Instalment rate", "Num_Credits": "Existing credits",
         "Balance in Savings A/C": "Savings balance", "Other installment": "Other instalment plans"}
PERSONAL = ("Marital status", "Age")


def raw():
    d = pd.read_csv(DATA / "german_credit.csv")
    for c in BASE:
        d[c] = d[c].astype(str).str.strip()
    return d


def design(d):
    X = d[NUM].astype(float).copy()
    for c, b in BASE.items():
        for v in sorted(raw()[c].unique()) if len(d) < 50 else sorted(d[c].unique()):
            if v.lower() != b:
                X[f"{c}={v}"] = (d[c] == v).astype(float)
    return X


def smote(X, y, seed=42, k=5):
    """Creates synthetic minority rows between near neighbours, on training data only."""
    rng = np.random.default_rng(seed)
    A = X.to_numpy(float)
    mn = int(y.mean() < .5)
    P = A[y.to_numpy() == mn]
    Z = (P - A.mean(0)) / np.where(A.std(0) > 0, A.std(0), 1)
    nn = np.argsort(((Z[:, None] - Z[None]) ** 2).sum(-1), axis=1)[:, 1:k + 1]
    m = int((y != mn).sum() - (y == mn).sum())
    i = rng.integers(0, len(P), m)
    j = nn[i, rng.integers(0, k, m)]
    N = P[i] + rng.random((m, 1)) * (P[j] - P[i])
    return pd.DataFrame(np.r_[A, N], columns=X.columns), pd.Series(np.r_[y.to_numpy(), np.full(m, mn)])


def _logit(X, y):
    return sm.Logit(y, sm.add_constant(X, has_constant="add")).fit(disp=0, maxiter=200)


def train(fair=False):
    """Fits the project's models on its own 560/240 split. fair=True leaves out age and marital status."""
    d = raw()
    X, y, tr = design(d), d["Credit class"].astype(int), d["Partition"] == "Train"
    if fair:
        X = X[[c for c in X if not c.startswith(PERSONAL)]]
    cols = list(X)
    while True:
        m = _logit(X[tr][cols], y[tr])
        p = m.pvalues.drop("const")
        if p.max() < .05:
            break
        cols.remove(p.idxmax())
    dt = DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=42).fit(X[tr], y[tr])
    rf = RandomForestClassifier(200, max_features="sqrt", min_samples_leaf=5, random_state=42, n_jobs=1).fit(X[tr], y[tr])
    Xs, ys = smote(X[tr], y[tr])
    rs = RandomForestClassifier(200, max_features="sqrt", min_samples_leaf=5, random_state=42, n_jobs=1).fit(Xs, ys)
    pr = {"Logistic regression": lambda Z: np.asarray(m.predict(sm.add_constant(Z[cols], has_constant="add"))),
          "Decision tree": lambda Z: dt.predict_proba(Z)[:, 1], "Random forest": lambda Z: rf.predict_proba(Z)[:, 1],
          "Random forest + SMOTE": lambda Z: rs.predict_proba(Z)[:, 1]}
    cut = youden(y[tr], pr["Logistic regression"](X[tr]))
    rows, roc = [], {}
    for n, f in pr.items():
        q = f(X[~tr])
        s = score(y[~tr], q, .5)
        a, b, _ = roc_curve(y[~tr], q)
        roc[n] = (a, b)
        rows.append((n, roc_auc_score(y[~tr], q), s["Accuracy"], s["Sensitivity"], s["Specificity"], s["Precision"], s["F1"],
                     5 * s["FP"] + s["FN"]))
    q = pr["Logistic regression"](X[~tr])
    odds = pd.DataFrame({"Driver": [nice(c) for c in cols], "Odds ratio": np.exp(m.params[cols].values),
                         "p-value": m.pvalues[cols].values}).sort_values("Odds ratio")
    imp = pd.Series(rf.feature_importances_, index=X.columns)
    imp = imp.groupby([LABEL.get(c.split("=")[0], c.split("=")[0]) for c in X.columns]).sum().sort_values(ascending=False)
    return {"table": pd.DataFrame(rows, columns=["Model", "AUC", "Accuracy", "Good accepted", "Bad rejected", "Precision", "F1",
                                                 "Cost (5:1)"]),
            "roc": roc, "cut": cut, "logit": m, "cols": cols, "odds": odds, "importance": imp, "y_test": y[~tr].to_numpy(),
            "p_test": q, "gain": gain_lift(y[~tr].to_numpy(), q), "rules": export_text(dt, feature_names=list(X)),
            "good_rate": float(y.mean())}


def nice(c):
    a, *b = c.split("=")
    return LABEL.get(a, a) + (f": {b[0]}" if b else "")


def predict_one(model, values: dict):
    Z = design(pd.DataFrame([values]))
    x = sm.add_constant(Z[model["cols"]], has_constant="add")
    p = float(np.asarray(model["logit"].predict(x))[0])
    c = model["logit"].params[model["cols"]]
    contrib = pd.Series({nice(k): float(c[k] * Z[k].iloc[0]) for k in model["cols"]})
    return p, contrib


# ---- Point 5: insurance lapse. The raw policy file was not supplied, so these are the reported results. ----
LAPSE_MODELS = pd.DataFrame([
    ("Logistic regression", .793, .793, .523, .725, .772, .721, .203, .321),
    ("Decision tree", .787, .796, .452, .695, .805, .685, .191, .308),
    ("Random forest", .798, .806, .400, .700, .814, .690, .195, .314),
    ("Logistic + SMOTE", .791, .791, .539, .742, .760, .740, .212, .332),
    ("Tree + SMOTE", .762, .751, .226, .743, .749, .742, .211, .329),
    ("Forest + SMOTE", .796, .799, .196, .727, .780, .722, .206, .325)],
    columns=["Model", "CV AUC", "Test AUC", "Cut-off", "Accuracy", "Sensitivity", "Specificity", "Precision", "F1"])
LAPSE_GROUPS = pd.DataFrame([
    ("Annual payment", 19.6), ("Half-yearly payment", 13.6), ("Monthly payment", 2.5), ("Not on auto-debit (ECS)", 14.2),
    ("On auto-debit (ECS)", 3.3), ("Tied agent", 13.1), ("Third-party agent", 2.6)], columns=["Group", "Lapse rate %"])
LAPSE_CONTACT = pd.DataFrame([("Highest risk only", 58.3, 72.7), ("Risk x premium matrix", 57.8, 81.4)],
                             columns=["Approach", "Lapsing customers reached %", "Lapsing premium reached %"])
LAPSE_CM = {"TN": 4562, "FP": 2050, "FN": 113, "TP": 496}


def train_table(d, target, positive):
    """Same three course models on any table the user uploads (70/30 stratified split)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = (d[target].astype(str) == str(positive)).astype(int)
    X = d.drop(columns=[target])
    keep = []
    for c in X:
        if pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].fillna(X[c].median())
            keep.append(c)
        elif 1 < X[c].nunique() <= 25:
            X[c] = X[c].astype(str).fillna("missing")
            keep.append(c)
    X = pd.get_dummies(X[keep], drop_first=True).astype(float)
    if y.nunique() < 2 or y.sum() < 30 or (1 - y).sum() < 30 or not X.shape[1]:
        raise ValueError("The outcome needs at least 30 rows of each class and one usable input column.")
    a, b, ya, yb = train_test_split(X, y, test_size=.3, stratify=y, random_state=42)
    leaf = max(5, len(a) // 200)
    ms = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
          "Decision tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=leaf, class_weight="balanced", random_state=42),
          "Random forest": RandomForestClassifier(200, min_samples_leaf=leaf, class_weight="balanced", random_state=42, n_jobs=1)}
    rows, roc = [], {}
    for n, m in ms.items():
        m.fit(a, ya)
        cut, p = youden(ya, m.predict_proba(a)[:, 1]), m.predict_proba(b)[:, 1]
        s = score(yb, p, cut)
        f, t, _ = roc_curve(yb, p)
        roc[n] = (f, t)
        rows.append((n, roc_auc_score(yb, p), cut, s["Accuracy"], s["Sensitivity"], s["Specificity"], s["Precision"], s["F1"]))
    imp = pd.Series(ms["Random forest"].feature_importances_, X.columns).sort_values(ascending=False).head(12)
    return pd.DataFrame(rows, columns=["Model", "Test AUC", "Cut-off", "Accuracy", "Sensitivity", "Specificity", "Precision",
                                       "F1"]), roc, imp, float(y.mean())
