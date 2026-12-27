"""Scale law and ViEWS comparison for experiment 002. Usage: e002_extra.py scale dev|vault  |  views vault"""
import sys

import numpy as np
import pandas as pd
from e002_report import load
from sklearn.metrics import roc_auc_score

from psychohistory import panel, scale, views


def scale_law(phase):
    for n in ("coup", "onset", "breakdown"):
        for h in (1, 2, 5):
            d = load(phase, n, h)
            ks = [1, 5, 15, int(d.groupby("time").size().min())]  # the last is every country at risk
            p = "ensemble2_r" if h <= 2 else "ensemble2"
            s = scale.law(d.y, d[p], d.unit_rate, d.time, ks, block=h)
            cells = " ".join(f"{k}:{100 * a:6.1f}[{100 * lo:5.0f},{100 * hi:4.0f}]" for k, a, lo, hi in zip(ks, s["skill"], s["lo"], s["hi"], strict=True))
            print(f"{n:9} h={h} skill% {cells} | m11 {s['m11']:.5f} [{s['m11_lo']:.5f},{s['m11_hi']:.5f}] floor {100 * s['floor']:.0f}% (hi {100 * s['floor_hi']:.0f}%)")


def views_table():
    """Forecasts issued in December 2021-2024 for the following calendar year."""
    p = panel.read(1)
    ids = panel.load.vdem(["country_id", "COWcode", "year"]).to_pandas()
    ids = ids[ids.year >= 2015].dropna().groupby("COWcode").country_id.first()
    code = {int(k): int(v) for k, v in ids.items()} | {340: int(ids[345]), 678: int(ids[679]), 260: int(ids[255])}
    d = load("vault", "deaths", 1)
    out = []
    for year in (2021, 2022, 2023, 2024):
        run = next(r for r in views.runs() if f"_{year}_12_t01" in r)
        v = views.expected_deaths(run)
        v = v[v.year == year + 1]
        if v.groupby("gwcode").size().min() < 11:
            raise RuntimeError(f"{run} does not cover {year + 1}")
        s = v.groupby("gwcode").deaths.agg(["mean", "size"])
        out.append(pd.DataFrame({"unit": [code.get(int(g)) for g in s.index], "time": year, "views": 12 * s["mean"].to_numpy(), "months": s["size"].to_numpy()}))
    v = pd.concat(out).dropna()
    m = d.merge(v, on=["unit", "time"]).merge(p[["unit", "time", "name"]], on=["unit", "time"])
    mine = np.median(np.stack(m.blend), 1)
    big = m.y >= np.log1p(25)
    prob = (np.stack(m.blend) >= np.log1p(25)).mean(1) + 1e-6 * np.stack(m.blend).mean(1)
    e1, e2 = np.abs(mine - m.y), np.abs(np.log1p(m.views) - m.y)
    print(f"n={len(m)} years={sorted(m.time.unique() + 1)} countries={m.unit.nunique()} events25={big.sum()}")
    print(f"AUC for 25+ deaths: ours {roc_auc_score(big, prob):.3f}  ViEWS {roc_auc_score(big, m.views):.3f}")
    print(f"mean abs error of log deaths: ours {e1.mean():.3f}  ViEWS {e2.mean():.3f}")
    u = m.unit.unique()
    r, pos = np.random.default_rng(0), m.unit.map({x: i for i, x in enumerate(u)}).to_numpy()
    dA, dE = [], []
    for _ in range(1000):
        w = np.bincount(r.integers(0, len(u), len(u)), minlength=len(u))[pos].astype(float)
        dA.append(roc_auc_score(big, prob, sample_weight=w) - roc_auc_score(big, m.views, sample_weight=w))
        dE.append((w @ (e2 - e1)) / w.sum())
    print("ours minus ViEWS: AUC", np.percentile(dA, [2.5, 97.5]).round(3), "| error reduction", np.percentile(dE, [2.5, 97.5]).round(3))


if __name__ == "__main__":
    scale_law(sys.argv[2]) if sys.argv[1] == "scale" else views_table()
