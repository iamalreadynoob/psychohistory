"""Ask the unified model a question. `train()` fits it on everything known today; `country()` and `group()` answer."""
from __future__ import annotations

import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import events as E
from . import mule, panel
from .models import pool
from .sources import ROOT

PATH = ROOT / "data" / "seldon.pkl"
REGIONS = {1: "Eastern Europe and Central Asia", 2: "Latin America and Caribbean", 3: "Middle East and North Africa",
           4: "Sub-Saharan Africa", 5: "Western Europe and North America", 6: "Asia and Pacific"}
TEXT = {"coup": "a coup attempt", "onset": "a new civil conflict", "breakdown": "democratic breakdown", "war": "{n} or more state-based war deaths",
        "violence": "{n} or more deaths from communal or one-sided violence", "displacement": "{n} or more additional people displaced",
        "economy": "a fall of {n}% or more in GDP per person"}
REPLICATES = 16


def _fit(seed):
    warnings.filterwarnings("ignore")
    cores = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cores[(2 * seed) % len(cores) :][:2])
    from .seldon import Equation, Trees

    rows, mags = pd.read_pickle(PATH.with_suffix(".tmp"))
    w = None
    if seed:  # resample whole countries, to see how much the answer depends on which histories we happened to observe
        u, i = np.unique(rows.unit, return_inverse=True)
        w = np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)))[i].astype(float)
    return Equation(factors=5, ridge=0.01).fit(rows, mags, w), Trees(seed=seed).fit(rows, mags, w)


def train():
    """Fit on all outcomes resolved by the last complete year, with provisional features for the current year."""
    rows, mags = E.tensor(*E.build(live=True))
    now = rows[rows.time == panel.LAST + 1].reset_index(drop=True)
    keep = ((rows.time >= 1960) & (rows.time < panel.LAST)).to_numpy()
    pd.to_pickle((rows[keep].reset_index(drop=True), {k: m[keep] for k, m in mags.items()}), PATH.with_suffix(".tmp"))
    with ProcessPoolExecutor(8, mp_context=get_context("spawn")) as ex:
        fits = []
        for f in ex.map(_fit, range(REPLICATES + 1)):
            fits.append(f)
            print(f"fitted {len(fits)} of {REPLICATES + 1}", flush=True)
    PATH.with_suffix(".tmp").unlink()
    past = pd.concat([pd.read_parquet(ROOT / "data" / "e004" / f"{f}_main.parquet") for f in ("dev", "vault")]).astype({"event": str, "model": str})
    past = past.drop_duplicates(["model", "event", "h", "n", "unit", "time"]).pivot(index=["event", "h", "n", "unit", "time", "y"], columns="model", values="p").reset_index()
    past["p"] = pool(past["eq_k5_r0.01"], past.trees)
    past = past.merge(rows[["unit", "time", "region"]], on=["unit", "time"])
    spread = {}
    for e in E.EVENTS:
        d = past[(past.event == e) & (past.h == 1)]
        d = d[d.n == d.n.min()]
        spread[e] = mule.fit(d.p, d.y, d.time, d.region)
    with PATH.open("wb") as f:
        pickle.dump({"fits": fits, "now": now, "past": past[["event", "h", "n", "unit", "time", "p", "y"]], "mule": spread}, f)


def model():
    if not PATH.exists():
        raise SystemExit("run `psy train` first")
    with PATH.open("rb") as f:
        return pickle.load(f)


def _check(event, h, n):
    if event not in E.SIZES:
        raise ValueError(f"event must be one of {', '.join(E.EVENTS)}")
    if not 1 <= h <= 10:
        raise ValueError("the window must be 1 to 10 years; the model was not tested beyond that")
    grid = E.SIZES[event]
    if grid[0] is None:
        if n is not None:
            raise ValueError(f"{event} has no size: it concerns the whole country")
        return None
    n = grid[0] if n is None else n
    if not grid[0] <= n <= grid[-1]:
        raise ValueError(f"size for {event} must be between {grid[0]:,.0f} and {grid[-1]:,.0f}, the range the model was tested on")
    return n


def probabilities(m, rows, event, h, n):
    """Point forecast and bootstrap replicates, one column per country."""
    p = np.stack([pool(q.predict(rows, event, [h], [n])[:, 0, 0], t.predict(rows, event, h, n)) for q, t in m["fits"]])
    return p[0], p[1:]


def at_risk(m, event):
    now = m["now"]
    col = {"onset": "at_onset", "breakdown": "at_breakdown"}.get(event)
    return now[now[col].astype(bool)].reset_index(drop=True) if col else now


def record(m, event, p):
    """What happened after past out-of-sample forecasts of similar strength for this event."""
    d = m["past"][m["past"].event == event]
    lo, hi = max(p / 1.6, p - 0.12), min(p * 1.6, p + 0.12)
    d = d[(d.p >= lo) & (d.p <= hi)]
    return {"n": len(d), "countries": d.unit.nunique(), "said": d.p.mean(), "happened": d.y.mean()}


def grade(rec, parts):
    """How far to trust one answer: evidence from comparable past forecasts, and agreement between the two halves of the model."""
    odds = np.abs(np.diff(np.log(np.clip(parts, 1e-4, 1 - 1e-4) / (1 - np.clip(parts, 1e-4, 1 - 1e-4)))))[0]
    why = []
    if rec["n"] < 100 or rec["countries"] < 15:
        why.append(f"only {rec['countries']} countries ever had a forecast like this")
    elif abs(rec["said"] - rec["happened"]) > max(0.1, 0.5 * rec["said"]):
        why.append(f"similar forecasts were off: said {_pct(rec['said'])}, happened {_pct(rec['happened'])}")
    if odds > np.log(3):
        why.append(f"its two halves disagree ({_pct(min(parts))} and {_pct(max(parts))})")
    return ("solid", "fair", "weak")[min(len(why), 2)] if rec["countries"] >= 8 else "weak", why


def drivers(m, row, event, h, top=5):
    """Contribution of each input to ln(risk), relative to an average country-year."""
    q = m["fits"][0][0]
    Z, O, pop = q._inputs(row)
    i = E.EVENTS.index(event)
    c = {f: v for f, v in zip(E.FEATURES, Z[0] * (q.q["V"] @ q.q["w"][i]), strict=True)}
    for f, v in zip(E.OWN[event], O[i][0] * q.q["k"][i], strict=True):
        c[f] = c.get(f, 0) + v
    c["population"] = float(q.q["pi"][i] * pop[0])
    return sorted(c.items(), key=lambda x: -abs(x[1]))[:top]


def country(name, event, h=1, n=None, m=None):
    m = m or model()
    n = _check(event, h, n)
    now = m["now"]
    if name not in set(now.name):
        close = sorted(x for x in now.name if name.lower() in x.lower())
        raise ValueError(f"unknown country {name!r}" + (f"; did you mean {', '.join(close)}?" if close else ""))
    rows = at_risk(m, event)
    row = rows[rows.name == name]
    if row.empty:
        why = {"onset": "it already has a civil conflict, or had one last year", "breakdown": "it was not rated a democracy in the latest data"}[event]
        raise ValueError(f"the question does not apply to {name}: {why}")
    p, reps = probabilities(m, row, event, h, n)
    everyone, _ = probabilities({**m, "fits": m["fits"][:1]}, rows, event, h, n)
    q, t = m["fits"][0]
    parts = [float(q.predict(row, event, [h], [n])[0, 0, 0]), float(t.predict(row, event, h, n)[0])]
    rec = record(m, event, float(p[0]))
    return {"grade": grade(rec, parts), "parts": parts, "p": float(p[0]), "lo": float(np.percentile(reps, 10)), "hi": float(np.percentile(reps, 90)), "typical": float(np.median(everyone)), "average": float(everyone.mean()),
            "rank": int((everyone > p[0]).sum() + 1), "of": len(rows), "population": float(1000 * np.exp(row.log_pop.iloc[0])), "record": rec,
            "drivers": drivers(m, row, event, h), "n": n}


def group(name, event, h=1, n=None, m=None):
    """World or region totals, with shared shocks."""
    m = m or model()
    n = _check(event, h, n)
    rows = at_risk(m, event)
    if name.lower() != "world":
        code = [k for k, v in REGIONS.items() if name.lower() in v.lower()]
        if len(code) != 1:
            raise ValueError(f"region must match one of: world, {', '.join(REGIONS.values())}")
        rows = rows[rows.region == code[0]].reset_index(drop=True)
    p, reps = probabilities(m, rows, event, h, n)
    draws = np.concatenate([mule.simulate(q, rows.region, *m["mule"][event], n=400, seed=i) for i, q in enumerate(reps)])
    count = draws.sum(1)
    people = draws @ np.nan_to_num(1000 * np.exp(rows.log_pop.to_numpy()))
    top = rows.assign(p=p).nlargest(8, "p")
    return {"countries": len(rows), "expected": float(p.sum()), "lo": float(np.percentile(count, 5)), "hi": float(np.percentile(count, 95)), "any": float((count > 0).mean()),
            "at_least": lambda k: float((count >= k).mean()), "people": np.percentile(people, [5, 50, 95]), "top": list(zip(top.name, top.p, strict=True)), "n": n}


def _pct(p):
    return "<0.1%" if p < 0.001 else f"{100 * p:.1f}%" if p < 0.1 else f"{100 * p:.0f}%"


def report(place, event, h=1, n=None, k=None):
    m = model()
    start = panel.LAST + 2
    window = f"in {start}" if h == 1 else f"between {start} and {start + h - 1}"
    if place in set(m["now"].name):
        r = country(place, event, h, n, m)
        what = TEXT[event].format(n=f"{r['n']:,.0f}" if r["n"] else "")
        t = r["record"]
        print(f"{place}: {what} {window}\n\n  Probability        {_pct(r['p'])}   (80% range from model uncertainty: {_pct(r['lo'])} to {_pct(r['hi'])})")
        print(f"  Compared with      average country {_pct(r['average'])}, median {_pct(r['typical'])}; ranks {r['rank']} of {r['of']}")
        g, why = r["grade"]
        print(f"  Reliability        {g.upper()}" + (f": {'; '.join(why)}" if why else ""))
        if t["n"] >= 30:
            print(f"  Track record       when it said about {_pct(t['said'])} for this event, it happened {_pct(t['happened'])} of the time ({t['n']} tests, {t['countries']} countries)")
        else:
            print("  Track record       too few similar past forecasts to judge")
        if E.SIZES[event][0] is None:
            print(f"  People in scope    {r['population'] / 1e6:.1f} million")
        if g == "weak":
            print("  Use                do not base a decision on this number")
        else:
            print(f"  Worth acting on    if acting costs less than about {_pct(r['p'])} of the loss it would prevent")
        print("  Main reasons       " + ", ".join(f"{f} {'raises' if v > 0 else 'lowers'} risk x{np.exp(abs(v)):.1f}" for f, v in r["drivers"]))
        return
    r = group(place, event, h, n, m)
    what = TEXT[event].format(n=f"{r['n']:,.0f}" if r["n"] else "")
    print(f"{place}: countries with {what} {window}\n\n  Expected           {r['expected']:.1f} of {r['countries']}   (90% range with shared shocks: {r['lo']:.0f} to {r['hi']:.0f})\n  At least one       {_pct(r['any'])}")
    if k:
        print(f"  At least {k:<10} {_pct(r['at_least'](k))}")
    a, b, c = r["people"] / 1e6
    print(f"  Living there       {b:,.0f} million people (90% range {a:,.0f} to {c:,.0f} million)\n  Highest risk       " + ", ".join(f"{x} {_pct(p)}" for x, p in r["top"]))
