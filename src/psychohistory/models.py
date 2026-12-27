"""Models of experiment 001. All accept a recency half-life in years (None = equal weights)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DRAWS = 200


def weights(meta, half_life):
    t = meta["time"].to_numpy(float)
    return np.ones(len(t)) if half_life is None else 0.5 ** ((t.max() - t) / half_life)


class UnitRate:
    """Weighted base rate, optionally per country with shrinkage of `strength` pseudo-years."""

    def __init__(self, half_life=None, strength=10.0, per_unit=True):
        self.hl, self.k, self.per_unit = half_life, strength, per_unit

    def fit(self, X, y, meta):
        w = weights(meta, self.hl)
        self.p = (w @ y + 0.5) / (w.sum() + 1)
        g = pd.DataFrame({"u": meta["unit"].to_numpy(), "wy": w * y, "w": w}).groupby("u").sum()
        self.rate = (g.wy + self.k * self.p) / (g.w + self.k)
        return self

    def predict(self, X, meta):
        if not self.per_unit:
            return np.full(len(X), self.p)
        return meta["unit"].map(self.rate).fillna(self.p).to_numpy()


class Logit:
    def __init__(self, cols, half_life=None, alpha=10.0):
        self.cols, self.hl = cols, half_life
        self.m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(alpha=alpha, max_iter=2000))

    def fit(self, X, y, meta):
        self.m.fit(X[self.cols], y, logisticregression__sample_weight=weights(meta, self.hl))
        return self

    def predict(self, X, meta):
        return self.m.predict_proba(X[self.cols])[:, 1]


class Boost:
    def __init__(self, cols, half_life=None):
        import lightgbm as lgb

        self.cols, self.hl = cols, half_life
        self.m = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=40, reg_lambda=10,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.5, n_jobs=1, random_state=0, verbose=-1,
        )

    def fit(self, X, y, meta):
        self.m.fit(X[self.cols], y, sample_weight=weights(meta, self.hl))
        return self

    def predict(self, X, meta):
        return self.m.predict_proba(X[self.cols])[:, 1]


def pool(*ps):
    """Mean of logits."""
    return expit(np.mean([logit(np.clip(p, 1e-5, 1 - 1e-5)) for p in ps], axis=0))


def _quantiles(y, w, m):
    o = np.argsort(y)
    c = np.cumsum(w[o]) / w.sum()
    return y[o][np.minimum(np.searchsorted(c, (np.arange(m) + 0.5) / m), len(y) - 1)]


class PastDraws:
    """Deaths baselines: pooled past outcomes, the country's last five windows, or half of each."""

    def __init__(self, kind, half_life=None):
        self.kind, self.hl = kind, half_life

    def fit(self, X, y, meta):
        self.pooled = _quantiles(y, weights(meta, self.hl), DRAWS)
        d = meta.assign(y=y).sort_values("time")
        self.own = {u: g.to_numpy()[-5:] for u, g in d.groupby("unit")["y"]}
        return self

    def predict(self, X, meta):
        out = np.tile(self.pooled, (len(X), 1))
        share = {"pooled": 0, "own": DRAWS, "mixed": DRAWS // 2}[self.kind]
        for i, u in enumerate(meta["unit"]):
            if share and u in self.own:
                own = np.resize(self.own[u], share)
                out[i] = np.r_[own, _quantiles(self.pooled, np.ones(DRAWS), DRAWS - share)] if share < DRAWS else own
        return out


class ForestDraws:
    """Random forest that returns one training outcome from the matching leaf of each tree."""

    def __init__(self, cols, half_life=None):
        self.cols, self.hl = cols, half_life
        self.imp = SimpleImputer(strategy="median")
        self.m = RandomForestRegressor(DRAWS, min_samples_leaf=10, max_features=0.33, n_jobs=1, random_state=0)

    def fit(self, X, y, meta):
        self.w, self.y = weights(meta, self.hl), y
        Z = self.imp.fit_transform(X[self.cols])
        self.m.fit(Z, y, sample_weight=self.w)
        self.leaves = self.m.apply(Z)
        return self

    def predict(self, X, meta):
        r = np.random.default_rng(0)
        test = self.m.apply(self.imp.transform(X[self.cols]))
        out = np.empty(test.shape)
        for j in range(test.shape[1]):
            for leaf in np.unique(test[:, j]):
                rows, member = test[:, j] == leaf, self.leaves[:, j] == leaf
                w = self.w[member]
                out[rows, j] = r.choice(self.y[member], rows.sum(), p=w / w.sum())
        return out


class LastPlusChange:
    """Deaths: last year's value plus past changes, taken from countries with or without deaths last year."""

    def __init__(self, half_life=None):
        self.hl = half_life

    def fit(self, X, y, meta):
        last = X["deaths_last"].fillna(0).to_numpy()
        w = weights(meta, self.hl)
        self.change = {s: _quantiles((y - last)[m], w[m], DRAWS) for s in (False, True) if (m := (last > 0) == s).any()}
        return self

    def predict(self, X, meta):
        last = X["deaths_last"].fillna(0).to_numpy()
        return np.maximum(last[:, None] + np.stack([self.change[v > 0] for v in last]), 0)


class Neighbours:
    """Deaths: outcomes that followed the 60 past cases with the most similar recent deaths."""

    cols = ("deaths_last", "deaths_mean3")

    def __init__(self, half_life=None, k=60):
        self.hl, self.k = half_life, k

    def fit(self, X, y, meta):
        self.Z, self.y, self.w = X[list(self.cols)].fillna(0).to_numpy(), y, weights(meta, self.hl)
        return self

    def predict(self, X, meta):
        out = np.empty((len(X), DRAWS))
        for i, z in enumerate(X[list(self.cols)].fillna(0).to_numpy()):
            d = np.abs(self.Z - z).sum(1)
            near = d <= np.partition(d, min(self.k, len(d)) - 1)[min(self.k, len(d)) - 1] + 1e-12
            out[i] = _quantiles(self.y[near], self.w[near], DRAWS)
        return out
