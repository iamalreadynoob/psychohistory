"""The Mule: a shock shared by many countries in the same period.

Each hazard is multiplied by exp(w - sw^2/2) * exp(v_region - sr^2/2) with normal w and v. The spreads sw and sr are fitted to
past forecasts and outcomes by integrating the shocks out, so they measure how far whole years depart from the forecast.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

X, W = np.polynomial.hermite_e.hermegauss(15)
LW = np.log(W / W.sum())
GRID = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0])


def hazard(p):
    return -np.log1p(-np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7))


def loglik(p, y, time, region, sw, sr, by_year=False):
    o = np.lexsort((region, time))
    L, y, time, region = hazard(p)[o], np.asarray(y, float)[o], np.asarray(time)[o], np.asarray(region)[o]
    wv = np.exp((sw * X - sw**2 / 2)[:, None] + (sr * X - sr**2 / 2)[None, :]).ravel()  # world by region nodes
    H = L[:, None] * wv
    ll = np.where(y[:, None] > 0, np.log(-np.expm1(-H)), -H)
    start = np.flatnonzero(np.r_[True, (np.diff(time) != 0) | (np.diff(region) != 0)])
    inner = logsumexp(np.add.reduceat(ll, start).reshape(len(start), len(X), len(X)) + LW, axis=2)  # region shocks integrated out
    first = np.flatnonzero(np.r_[True, np.diff(time[start]) != 0])
    each = logsumexp(np.add.reduceat(inner, first) + LW, axis=1)
    return each if by_year else each.sum()


def fit(p, y, time, region):
    """Maximum-likelihood (world, region) spreads, by alternating searches over a grid."""
    at, seen = [0, 0], {}

    def value(i, j):
        if (i, j) not in seen:
            seen[i, j] = loglik(p, y, time, region, GRID[i], GRID[j])
        return seen[i, j]

    while True:
        old = tuple(at)
        at[0] = max(range(len(GRID)), key=lambda i: value(i, at[1]))
        at[1] = max(range(len(GRID)), key=lambda j: value(at[0], j))
        if tuple(at) == old:
            return float(GRID[at[0]]), float(GRID[at[1]])


def simulate(p, region, sw, sr, n=4000, seed=0):
    """Joint yes/no draws (n, countries), with shared shocks."""
    r = np.random.default_rng(seed)
    region = np.unique(np.asarray(region), return_inverse=True)[1]
    u = r.normal(size=(n, 1)) * sw - sw**2 / 2 + (r.normal(size=(n, region.max() + 1)) * sr - sr**2 / 2)[:, region]
    return r.random((n, len(region))) < -np.expm1(-hazard(p) * np.exp(u))
