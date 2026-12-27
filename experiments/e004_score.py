"""Scoring for experiment 004: relative skill averaged over cells, with cluster intervals."""
import numpy as np
import pandas as pd

from psychohistory.sources import ROOT

OUT = ROOT / "data" / "e004"
KEY = ["event", "h", "n", "unit", "time"]


def wide(*files, countries=5):
    """One row per forecast, one column per model. Cells need 5 events, in at least `countries` countries."""
    d = pd.concat([pd.read_parquet(OUT / f"{f}.parquet") for f in files]).astype({"event": str, "model": str})
    d = d.drop_duplicates(["model", *KEY])
    w = d.pivot(index=[*KEY, "y"], columns="model", values="p").dropna().reset_index()
    cell = ["event", "h", "n"]
    n = w[w.y == 1].groupby(cell).unit.agg(["size", "nunique"]).reindex(pd.MultiIndex.from_frame(w[cell]))
    return w[((n["size"] >= 5) & (n["nunique"] >= countries)).to_numpy()].reset_index(drop=True)


def models(w):
    return [c for c in w.columns if c not in [*KEY, "y"]]


def cell_losses(w, by, ref="climatology"):
    """Brier sums per cluster and cell, for every model: array (models, clusters, cells)."""
    cell = w.groupby(["event", "h", "n"], sort=True).ngroup().to_numpy()
    cl = pd.factorize(w[by])[0]
    C, G = cell.max() + 1, cl.max() + 1
    y = w.y.to_numpy()
    out = {m: np.bincount(cl * C + cell, (w[m].to_numpy() - y) ** 2, G * C).reshape(G, C) for m in models(w)}
    return out, w.groupby(["event", "h", "n"], sort=True).size().index


def rel(L, m, weight, ref="climatology"):
    a, b = weight @ L[m], weight @ L[ref]
    return 100 * (1 - a / np.where(b > 0, b, np.nan))


def summary(w, pairs=(), n_boot=1000):
    res = {}
    for by in ("unit", "time"):
        L, cells = cell_losses(w, by)
        G = next(iter(L.values())).shape[0]
        r = np.random.default_rng(0).multinomial(G, np.full(G, 1 / G), n_boot).astype(float)
        for m in L:
            if m != "climatology":
                res.setdefault((m, "climatology"), {"skill": np.nanmean(rel(L, m, np.ones(G)))})
                b = np.nanmean(rel(L, m, r), axis=1)
                res[m, "climatology"][by] = tuple(np.percentile(b, [2.5, 97.5]).round(1))
        for a, b in pairs:
            d = np.nanmean(rel(L, a, r) - rel(L, b, r), axis=1)
            res.setdefault((a, b), {"skill": np.nanmean(rel(L, a, np.ones(G)) - rel(L, b, np.ones(G)))})
            res[a, b][by] = tuple(np.percentile(d, [2.5, 97.5]).round(1))
    return pd.DataFrame(res).T, cells


def by_event(w, col="event"):
    L, cells = cell_losses(w, "unit")
    one = np.ones(next(iter(L.values())).shape[0])
    t = pd.DataFrame({m: rel(L, m, one) for m in L if m != "climatology"}, index=cells)
    return t.groupby(level=col).mean().round(1)
