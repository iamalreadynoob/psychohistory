"""Experiment 004 backtest. Usage: e004.py dev|vault OUTNAME model[,model...] [--origins a:b]"""
import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import numpy as np
import pandas as pd

from psychohistory import events as E
from psychohistory import vault
from psychohistory.models import Logit, UnitRate
from psychohistory.sources import ROOT

OUT = ROOT / "data" / "e004"
CORE = ["polyarchy", "polyarchy_sq", "log_imr", "log_pop"]
MIN_EVENTS = 10


def simple(kind):
    def run(rows, mags, now):
        out = {}
        for e in E.EVENTS:
            for h in E.HORIZONS:
                for n in E.SIZES[e]:
                    y = E.hit(mags[e, h], n)
                    ok = ~np.isnan(y)
                    if y[ok].sum() < MIN_EVENTS:
                        continue
                    cols = [*CORE, *[c for c in E.OWN[e] if c not in CORE]]
                    m = {"climatology": lambda: UnitRate(15, per_unit=False), "unit_rate": lambda: UnitRate(15), "specialist": lambda c=cols: Logit(c, 15)}[kind]()
                    tr = rows[ok]
                    out[e, h, n] = m.fit(tr, y[ok], tr[["unit", "time"]]).predict(now, now[["unit", "time"]])
        return out

    return run


def equation(**kw):
    def run(rows, mags, now):
        from psychohistory.seldon import Equation

        seeds = kw.get("seeds", 1)
        arg = {k: v for k, v in kw.items() if k != "seeds"}
        ps = [{e: m.predict(now, e) for e in E.EVENTS} for m in (Equation(seed=s, **arg).fit(rows, mags) for s in range(seeds))]
        return {(e, h, n): np.mean([p[e][:, i, j] for p in ps], 0) for e in E.EVENTS for i, h in enumerate(E.HORIZONS) for j, n in enumerate(E.SIZES[e])}

    return run


def stack(rows, now, mags=None):
    """One long table: features + event identity + ln h + ln size + aligned momentum."""
    from psychohistory.seldon import cell_weights, logsize

    X = rows[[*E.FEATURES, "log_pop"]].to_numpy(np.float32)
    t = rows["time"].to_numpy(float)
    w = 0.5 ** ((t.max() - t) / 15)
    parts, ys, ws, keys = [], [], [], []
    for i, e in enumerate(E.EVENTS):
        own = rows[E.OWN[e]].to_numpy(np.float32)
        for h in E.HORIZONS:
            for n in E.SIZES[e]:
                if mags is not None:
                    y = E.hit(mags[e, h], n)
                    ok = ~np.isnan(y)
                    ys.append(y[ok])
                    ws.append(cell_weights(y, w)[ok])
                else:
                    ok = np.ones(len(rows), bool)
                k = ok.sum()
                parts.append(np.column_stack([X[ok], own[ok], np.full((k, 3), [i, np.log(h), logsize(e, n)], np.float32)]))
                keys.append((e, h, n))
    return np.concatenate(parts), (np.concatenate(ys), np.concatenate(ws)) if mags is not None else None, keys


def trees(rows, mags, now):
    import lightgbm as lgb

    X, (y, w), _ = stack(rows, now, mags)
    F = X.shape[1]
    m = lgb.train(
        {"objective": "binary", "learning_rate": 0.06, "num_leaves": 24, "min_data_in_leaf": 400, "lambda_l2": 5, "feature_fraction": 0.5, "bagging_fraction": 0.4, "bagging_freq": 1,
         "monotone_constraints": [0] * (F - 2) + [1, -1], "categorical_feature": [F - 3], "num_threads": 1, "verbose": -1, "max_bin": 63, "seed": 0},
        lgb.Dataset(X, y, weight=w * len(y) / w.sum(), free_raw_data=True), 250)
    Xn, _, keys = stack(now, None)
    p = m.predict(Xn, num_threads=1).reshape(len(keys), len(now))
    # Weighting cells by entropy leaves within-cell odds intact, so the raw probability is used as is.
    return dict(zip(keys, p, strict=True))


MODELS = {
    "climatology": simple("climatology"), "unit_rate": simple("unit_rate"), "specialist": simple("specialist"), "trees": trees,
    **{f"eq_k{k}_r{r}": equation(factors=k, ridge=r) for k in (1, 3, 5, 7) for r in (0.0003, 0.001, 0.003, 0.01, 0.03)},
    **{f"nn_k{k}_r{r}": equation(factors=k, ridge=r, hidden=16, seeds=2) for k in (3, 5) for r in (0.001, 0.003, 0.01)},
}


def pin(counter, procs):
    """Give each worker its own cores; otherwise JAX threads from every worker compete for all of them."""
    with counter.get_lock():
        i, counter.value = counter.value, counter.value + 1
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cores[i % procs :: procs])


def origin(job):
    warnings.filterwarnings("ignore")
    T, names, dev = job
    rows, mags = E.read()
    t = rows.time.to_numpy()
    train = (t <= T - 1) & (t >= 1960)
    past = {k: np.where(t + k[1] <= T, m, np.nan)[train] for k, m in mags.items()}
    now = rows[t == T]
    out, took = [], {}
    limit = vault.DEV_END if dev else 9999
    for name in names:
        t0 = time.time()
        p = MODELS[name](rows[train].reset_index(drop=True), past, now)
        took[name] = round(time.time() - t0, 1)
        for (e, h, n), v in p.items():
            y = E.hit(mags[e, h][t == T], n)
            ok = ~np.isnan(y)
            if T + h <= limit and ok.any():
                out.append(pd.DataFrame({"model": name, "event": e, "h": h, "n": 0.0 if n is None else float(n), "unit": now.unit.to_numpy()[ok], "time": T, "p": v[ok], "y": y[ok]}))
    return T, took, pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["dev", "vault"])
    ap.add_argument("out")
    ap.add_argument("models")
    ap.add_argument("--origins", default="")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    lo, hi = map(int, a.origins.split(":")) if a.origins else ((2000, 2017) if a.phase == "dev" else (2009, 2024))
    if a.phase == "vault" and not (vault.LOG.exists() and '"004"' in vault.LOG.read_text()):
        raise SystemExit("open the vault for experiment 004 first")
    OUT.mkdir(parents=True, exist_ok=True)
    E.read()
    t0 = time.time()
    ctx = get_context("spawn")
    with ProcessPoolExecutor(a.procs, mp_context=ctx, initializer=pin, initargs=(ctx.Value("i", 0), a.procs)) as ex:
        res = []
        for T, took, d in ex.map(origin, [(T, a.models.split(","), a.phase == "dev") for T in range(hi, lo - 1, -a.step)]):
            print(f"{time.time() - t0:4.0f}s", T, took, flush=True)
            res.append(d)
    d = pd.concat(res, ignore_index=True)
    for c in ("model", "event"):
        d[c] = d[c].astype("category")
    d.to_parquet(OUT / f"{a.phase}_{a.out}.parquet")
