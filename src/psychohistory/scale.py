"""The scale law: how forecast error behaves when countries are added together.

For a random group of k countries in the same year with errors e_i = outcome - forecast,

    E[(sum e)^2] = k * m2 + k(k-1) * m11

exactly, where m2 is the mean squared error and m11 the mean product of errors for pairs of
countries. m2 is private luck and averages out. m11 is shared shock (Asimov's Mule) and does not.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def moments(e, time) -> pd.DataFrame:
    """Per-year sums needed for m2 and m11."""
    g = pd.DataFrame({"t": np.asarray(time), "e": np.asarray(e, float)}).assign(e2=lambda d: d.e**2).groupby("t")
    s, s2, n = g.e.sum(), g.e2.sum(), g.size()
    return pd.DataFrame({"s2": s2, "n": n, "cross": s**2 - s2, "pairs": n * (n - 1)})


def pooled(m: pd.DataFrame, w=None):
    w = np.ones(len(m)) if w is None else w
    return (w @ m.s2) / (w @ m.n), (w @ m.cross) / (w @ m.pairs)


def mse(k, m2, m11):
    return k * m2 + k * (k - 1) * m11


def law(y, p, ref, time, ks, n_boot=2000, block=1, seed=0) -> dict:
    """Skill by group size against `ref`, with a bootstrap over blocks of consecutive years."""
    y, p, ref = (np.asarray(v, float) for v in (y, p, ref))
    a, b, ks = moments(y - p, time), moments(y - ref, time), np.asarray(ks)
    if ks.max() > a.n.min():
        raise ValueError(f"group size {ks.max()} exceeds the {a.n.min()} countries at risk in some year")
    T, r = len(a), np.random.default_rng(seed)

    def stats(w):
        ma, mb = pooled(a, w), pooled(b, w)
        rate = (w @ pd.Series(y).groupby(np.asarray(time)).sum().to_numpy()) / (w @ a.n)
        return np.r_[1 - mse(ks, *ma) / mse(ks, *mb), ma[1], np.sqrt(max(ma[1], 0)) / rate, ma[0]]

    point = stats(np.ones(T))
    boots = []
    for _ in range(n_boot):
        starts = r.integers(0, T, int(np.ceil(T / block)))
        idx = ((starts[:, None] + np.arange(block)) % T).ravel()[:T]
        boots.append(stats(np.bincount(idx, minlength=T).astype(float)))
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    K = len(ks)
    return {"k": ks, "skill": point[:K], "lo": lo[:K], "hi": hi[:K], "m2": point[K + 2], "m11": point[K], "m11_lo": lo[K], "m11_hi": hi[K],
            "floor": point[K + 1], "floor_hi": hi[K + 1]}
