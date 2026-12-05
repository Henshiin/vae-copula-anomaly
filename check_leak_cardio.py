"""
Checks the label leakage in OpenML 1466 (Cardiotocography).

1. Shows which columns are binary and whether V26..V35 are one-hot.
2. Cross-tabulates the active one-hot column against the target Class.
3. Fits detectors on normal data only (same rule as runner.py) with and
   without V26..V35, and compares AUC/AP on the same test set.

Usage:  uv run python vae-copula-anomaly/check_leak_cardio.py
"""
import sys
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score

LEAK = [f"V{i}" for i in range(26, 36)]


def load(frame=None):
    if frame is None:
        frame = fetch_openml(data_id=1466, as_frame=True, parser="auto").frame
    y_raw = frame["Class"].astype(str).str.strip()
    X = frame.drop(columns=["Class"]).apply(pd.to_numeric, errors="coerce")
    return X, y_raw


def describe(X, y_raw):
    print(f"shape={X.shape}")
    print("\nclasses:", dict(y_raw.value_counts().sort_index()))
    nun = X.nunique()
    print("\nunique values per column:")
    print(nun.to_string())

    oh = X[LEAK]
    is_onehot = set(np.unique(oh.values)) <= {0, 1} and (oh.sum(axis=1) == 1).all()
    print(f"\nV26..V35 one-hot (each row sums to 1): {is_onehot}")
    if is_onehot:
        active = oh.idxmax(axis=1)
        ct = pd.crosstab(active, y_raw)
        print("\nactive column x Class:")
        print(ct.to_string())
        perfect = (ct.gt(0).sum(axis=1) == 1).all()
        print(f"\neach column maps to exactly one class: {perfect}")
    return is_onehot


def anomaly_labels(y_raw):
    # same rule runner.py ends up using: least frequent class = anomaly
    anom = y_raw.value_counts().index[-1]
    return (y_raw == anom).astype(int).values, anom


def scores(Xtr, Xte, seed):
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    out = {}
    nn = NearestNeighbors(n_neighbors=5).fit(a)
    out["kNN"] = nn.kneighbors(b)[0].mean(axis=1)
    out["IForest"] = -IsolationForest(n_estimators=200, random_state=seed).fit(a).decision_function(b)
    try:
        from pyod.models.deep_svdd import DeepSVDD
        m = DeepSVDD(n_features=a.shape[1], random_state=seed, verbose=0)
        m.fit(a)
        out["DeepSVDD"] = m.decision_function(b)
    except Exception as e:
        print(f"  (DeepSVDD skipped: {type(e).__name__})")
    return out


def compare(X, y, seeds=(42, 43, 44)):
    rows = []
    for s in seeds:
        Xtr, Xte, ytr, yte = train_test_split(X.values, y, test_size=0.30,
                                              stratify=y, random_state=s)
        Xtr = Xtr[ytr == 0]
        keep = [i for i, c in enumerate(X.columns) if c not in LEAK]
        for tag, cols in (("with V26-V35", slice(None)), ("without", keep)):
            for name, sc in scores(Xtr[:, cols], Xte[:, cols], s).items():
                rows.append(dict(seed=s, features=tag, model=name,
                                 auc=roc_auc_score(yte, sc),
                                 ap=average_precision_score(yte, sc)))
    df = pd.DataFrame(rows)
    print("\nmean over seeds (train = normals only):")
    print(df.groupby(["model", "features"])[["auc", "ap"]].mean()
            .round(3).to_string())
    return df


def main(frame=None):
    X, y_raw = load(frame)
    ok = describe(X, y_raw)
    y, anom = anomaly_labels(y_raw)
    print(f"\nanomaly class = {anom} | rate = {y.mean():.4f}")
    if ok:
        col = X.loc[y == 1, LEAK].mean().idxmax()
        print(f"column equal to 1 for all anomalies: {col} "
              f"(mean in anomalies={X.loc[y == 1, col].mean():.2f}, "
              f"in normals={X.loc[y == 0, col].mean():.2f})")
    compare(X, y)


if __name__ == "__main__":
    main()
