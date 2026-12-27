"""Rolling-origin backtest that makes look-ahead an error instead of a habit.

A row at `time` t holds features known at the end of t. Its outcome covers (t, t+h] and is
only known at t+h. So at origin T, training may use rows with t + h <= T, never t <= T.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class LeakError(RuntimeError):
    pass


class Model(Protocol):
    def fit(self, X: pd.DataFrame, y: np.ndarray, meta: pd.DataFrame) -> Model: ...
    def predict(self, X: pd.DataFrame, meta: pd.DataFrame) -> np.ndarray: ...


def rolling(df, features, target, horizon, origins, make_model, unit="unit", time="time"):
    """Out-of-sample predictions at each origin. make_model() must return a fresh model."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    if {target, time} & set(features):
        raise LeakError("target or time used as a feature")
    if df.duplicated([unit, time]).any():
        raise LeakError("duplicate unit-time rows")
    out = []
    for T in origins:
        train = df[(df[time] + horizon <= T) & df[target].notna()]
        test = df[(df[time] == T) & df[target].notna()]
        if train.empty or test.empty:
            raise ValueError(f"no data at origin {T}")
        meta = [unit, time]
        m = make_model().fit(train[features], train[target].to_numpy(), train[meta])
        p = np.asarray(m.predict(test[features], test[meta]), float)
        if len(p) != len(test) or p.ndim > 2 or not np.isfinite(p).all():
            raise ValueError(f"bad predictions at origin {T}")
        # Distribution forecasts have one row of draws per test row.
        out.append(test[meta].assign(p=p if p.ndim == 1 else list(p), y=test[target].to_numpy()))
    return pd.concat(out, ignore_index=True)


def audit(df, features, target, unit="unit", time="time", auc_limit=0.97):
    """Flag features that separate the outcome implausibly well, or that never vary by row."""
    from sklearn.metrics import roc_auc_score

    flags = {}
    y = df[target]
    for f in features:
        ok = df[f].notna() & y.notna()
        if df.loc[ok, f].nunique() < 2:
            flags[f] = "constant"
            continue
        if y[ok].nunique() == 2:
            auc = roc_auc_score(y[ok], df.loc[ok, f])
            if max(auc, 1 - auc) > auc_limit:
                flags[f] = f"suspicious AUC {max(auc, 1 - auc):.3f}"
    return flags
