"""Claims 3-5 of experiment 004. Usage: e004_claims.py calibration|mule|people|exponents dev|vault"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from e004_score import wide

from psychohistory import events as E
from psychohistory import metrics, mule, vault
from psychohistory.models import pool

EQ = "eq_k5_r0.01"
BANDS = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9, 1.0001]


def data(phase):
    w = wide("dev_main") if phase == "dev" else wide("dev_main", "vault_main")
    if phase == "vault":
        w = w[w.time + w.h > vault.DEV_END]
        ev = w[w.y == 1].groupby(["event", "h", "n"]).unit.agg(["size", "nunique"]).reindex(pd.MultiIndex.from_frame(w[["event", "h", "n"]]))
        w = w[((ev["size"] >= 5) & (ev["nunique"] >= 5)).to_numpy()].reset_index(drop=True)
    w["seldon"] = pool(w[EQ], w.trees)
    rows, _ = E.read()
    return w.merge(rows[["unit", "time", "region", "log_pop"]], on=["unit", "time"])


def calibration(phase):
    w = data(phase)
    b = pd.cut(w.seldon, BANDS, right=False)
    t = w.groupby(b, observed=True).agg(n=("y", "size"), countries=("unit", "nunique"), forecast=("seldon", "mean"), happened=("y", "mean"))
    print((t.assign(forecast=100 * t.forecast, happened=100 * t.happened)).round(1).to_string())
    for e, g in w.groupby("event"):
        c = metrics.calibration_slope(g.seldon, g.y, g.unit, 100)
        print(f"{e:13} slope {c['slope']:.2f} [{c['lo']:.2f}, {c['hi']:.2f}]  mean forecast {g.seldon.mean():.3f}  happened {g.y.mean():.3f}")


def mule_event(job):
    phase, e = job
    d = data("dev")
    d = d[(d.event == e) & (d.h == 1)]
    first = d.n.min()
    d = d[d.n == first].sort_values(["time", "region"])
    arg = (d.seldon.to_numpy(), d.y.to_numpy(), d.time.to_numpy(), d.region.to_numpy())
    L = np.array([[mule.loglik(*arg, a, b, by_year=True) for b in mule.GRID] for a in mule.GRID])
    pick = lambda M: tuple(float(mule.GRID[i]) for i in np.unravel_index(M.argmax(), M.shape))
    sw, sr = pick(L.sum(2))
    if phase == "vault":
        d = data("vault")
        d = d[(d.event == e) & (d.h == 1) & (d.n == first)]
    out = []
    for i, (T, g) in enumerate(d.groupby("time")):
        s = pick(L.sum(2) - L[:, :, i]) if phase == "dev" else (sw, sr)
        c = mule.simulate(g.seldon, g.region, *s).sum(1)
        c0 = mule.simulate(g.seldon, g.region, 0, 0).sum(1)
        q = lambda x: np.percentile(x, [5, 95])
        k = g.y.sum()
        out.append((T + 1, int(k), g.seldon.sum(), *q(c), *q(c0), q(c)[0] <= k <= q(c)[1], q(c0)[0] <= k <= q(c0)[1]))
    return e, sw, sr, pd.DataFrame(out, columns=["year", "actual", "expected", "lo", "hi", "lo0", "hi0", "with", "without"])


def mules(phase):
    with ProcessPoolExecutor(7) as ex:
        res = list(ex.map(mule_event, [(phase, e) for e in E.EVENTS]))
    A = pd.concat([d.assign(event=e) for e, _, _, d in res])
    for e, sw, sr, d in res:
        print(f"{e:13} world {sw:.2f} region {sr:.2f} | 90% range covers {100 * d['with'].mean():.0f}% of years (without Mule {100 * d.without.mean():.0f}%) | misses "
              + ", ".join(f"{r.year}: {r.actual} vs {r.expected:.0f} [{r.lo:.0f},{r.hi:.0f}]" for r in d[~d["with"]].itertuples()))
    print(f"all: with {100 * A['with'].mean():.1f}%  without {100 * A.without.mean():.1f}%  n={len(A)}")


def people(phase, n_boot=300):
    """RMS error of 'share of the group's people affected', against the number of people in the group."""
    w = data(phase)
    r = np.random.default_rng(0)
    for h in (1, 5):
        d = w[(w.h == h) & w.event.isin(["coup", "onset", "economy", "breakdown", "displacement"])]
        d = d[d.n == d.groupby("event").n.transform("min")].dropna(subset=["log_pop"])
        rec = []
        for (e, T), g in d.groupby(["event", "time"]):
            P, err, pq = np.exp(g.log_pop.to_numpy()), (g.y - g.seldon).to_numpy(), (g.seldon * (1 - g.seldon)).to_numpy()
            for _ in range(150):
                k = int(np.exp(r.uniform(0, np.log(len(g)))))
                i = r.choice(len(g), max(k, 1), replace=False)
                s = P[i].sum()
                # scale: the error a lone average country would have
                rec.append((e, T, k, np.log(s), (P[i] @ err[i] / s) ** 2 / pq.mean()))
        q = pd.DataFrame(rec, columns=["event", "time", "k", "lp", "e2"])
        for lab, sub in (("one country", q[q.k == 1]), ("groups", q)):
            bins = pd.qcut(sub.lp, 8, labels=False)

            def slope(x, b):
                m = x.groupby(b).agg(lp=("lp", "mean"), e2=("e2", "mean"))
                return -np.polyfit(m.lp, 0.5 * np.log(m.e2), 1)[0]

            years = sub.time.unique()
            groups = {t: np.flatnonzero(sub.time.to_numpy() == t) for t in years}
            bs = []
            for _ in range(n_boot):
                i = np.concatenate([groups[t] for t in r.choice(years, len(years))])
                bs.append(slope(sub.iloc[i].reset_index(drop=True), bins.iloc[i].reset_index(drop=True)))
            print(f"h={h} {lab:12} b = {slope(sub, bins):.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]")


def exponents_fit(seed):
    os.sched_setaffinity(0, [2 * (seed % 8), 2 * (seed % 8) + 1])
    from psychohistory.seldon import Equation

    rows, mags = E.read()
    t = rows.time.to_numpy()
    keep = (t <= vault.DEV_END - 1) & (t >= 1960)
    past = {k: np.where(t + k[1] <= vault.DEV_END, m, np.nan)[keep] for k, m in mags.items()}
    rows = rows[keep].reset_index(drop=True)
    w = None
    if seed:
        u, i = np.unique(rows.unit, return_inverse=True)
        w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)))[i].astype(float)
    q = Equation(factors=5, ridge=0.01, maxiter=200).fit(rows, past, w).q
    sp = lambda x: np.logaddexp(0, x)
    return np.stack([q["pi"], sp(q["g"]), sp(q["al"]), sp(q["al"]) + sp(q["be"])], 1)


def exponents(_):
    with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as ex:
        res = np.stack(list(ex.map(exponents_fit, range(41))))
    lo, hi = np.percentile(res[1:], [5, 95], axis=0)
    for i, e in enumerate(E.EVENTS):
        names = ["population", "time", *(["size (small n)", "size (large n)"] if E.SIZES[e][0] else [])]
        print(f"{e:13}", "  ".join(f"{n} {res[0, i, j]:+.2f} [{lo[i, j]:+.2f},{hi[i, j]:+.2f}]" for j, n in enumerate(names)))


if __name__ == "__main__":
    {"calibration": calibration, "mule": mules, "people": people, "exponents": exponents}[sys.argv[1]](sys.argv[2])
