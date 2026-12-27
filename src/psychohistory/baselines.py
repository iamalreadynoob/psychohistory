"""The opponents. A model that cannot beat all of these has found nothing."""
from __future__ import annotations

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Climatology:
    """The overall base rate."""

    def fit(self, X, y, meta):
        self.p = (y.sum() + 0.5) / (len(y) + 1)
        return self

    def predict(self, X, meta):
        return np.full(len(X), self.p)


class UnitClimatology:
    """Each country's own past rate, shrunk toward the overall rate."""

    def __init__(self, strength=10.0, unit="unit"):
        self.k, self.unit = strength, unit

    def fit(self, X, y, meta):
        self.p = (y.sum() + 0.5) / (len(y) + 1)
        g = meta.assign(y=y).groupby(self.unit)["y"].agg(["sum", "count"])
        self.rate = (g["sum"] + self.k * self.p) / (g["count"] + self.k)
        return self

    def predict(self, X, meta):
        return meta[self.unit].map(self.rate).fillna(self.p).to_numpy()


class Logistic:
    """Regularised logistic regression: the benchmark complex conflict models failed to beat."""

    def __init__(self, alpha=10.0):
        self.m = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(alpha=alpha, max_iter=1000),
        )

    def fit(self, X, y, meta):
        self.m.fit(X, y)
        return self

    def predict(self, X, meta):
        return self.m.predict_proba(X)[:, 1]
