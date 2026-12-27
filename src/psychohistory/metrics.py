"""Proper scoring rules, calibration, and uncertainty on skill."""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def brier(p, y):
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def log_loss(p, y):
    p, y = np.clip(np.asarray(p, float), EPS, 1 - EPS), np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def crps_ensemble(samples, y):
    """CRPS per row. samples: (n, m) forecast draws; y: (n,)."""
    x, y = np.sort(np.asarray(samples, float), axis=1), np.asarray(y, float)
    m = x.shape[1]
    spread = (x * (2 * np.arange(1, m + 1) - m - 1)).sum(1) / m**2
    return np.abs(x - y[:, None]).mean(1) - spread


def reliability(p, y, bins=10):
    """Equal-count bins: (mean forecast, observed rate, n)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    groups = np.array_split(np.argsort(p, kind="stable"), min(bins, len(p)))
    return [(p[g].mean(), y[g].mean(), len(g)) for g in groups]


def ece(p, y, bins=10):
    return sum(n * abs(a - b) for a, b, n in reliability(p, y, bins)) / len(np.asarray(p))


def skill(loss_model, loss_ref, clusters, n_boot=2000, seed=0):
    """Skill = 1 - model/reference, with a 95% interval from a cluster bootstrap.

    Country-years are not independent, so whole clusters (countries or years) are resampled.
    """
    a, b = np.asarray(loss_model, float), np.asarray(loss_ref, float)
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    k = idx.max() + 1
    if k < 2:
        raise ValueError("need at least two clusters")
    sa, sb = np.bincount(idx, a, k), np.bincount(idx, b, k)
    w = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), n_boot)
    num, den = w @ sa, w @ sb
    ok = den > 0
    lo, hi = np.percentile(1 - num[ok] / den[ok], [2.5, 97.5])
    return {"skill": 1 - a.sum() / b.sum(), "lo": lo, "hi": hi}


def skill_p(loss_model, loss_ref, clusters, n_boot=20000, seed=0):
    """One-sided bootstrap p-value for skill <= 0, never exactly zero."""
    d = np.asarray(loss_ref, float) - np.asarray(loss_model, float)
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    k = idx.max() + 1
    s = np.bincount(idx, d, k)
    w = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), n_boot)
    return ((w @ s <= 0).sum() + 1) / (n_boot + 1)


def holm(ps):
    """Holm-adjusted p-values, in the original order."""
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.maximum.accumulate(ps[o] * (len(ps) - np.arange(len(ps))))
    out = np.empty(len(ps))
    out[o] = np.minimum(adj, 1)
    return out


def calibration_slope(p, y, clusters, n_boot=300, seed=0):
    """Logistic slope of outcome on forecast logit (1 = calibrated) with a cluster-bootstrap interval."""
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    x, y = np.log(p / (1 - p)), np.asarray(y, float)
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    k = idx.max() + 1
    X = np.c_[np.ones_like(x), x]

    def fit(w):
        b = np.array([0.0, 1.0])
        for _ in range(50):
            q = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
            step = np.linalg.solve((X * (w * q * (1 - q))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (w * (y - q)))
            b = b + np.clip(step, -2, 2)
            if np.abs(step).max() < 1e-8:
                break
        return b

    b = fit(np.ones_like(x))
    r = np.random.default_rng(seed)
    boots = [fit(r.multinomial(k, np.full(k, 1 / k))[idx].astype(float))[1] for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"intercept": b[0], "slope": b[1], "lo": lo, "hi": hi}
