"""Score experiment 002. Usage: e002_report.py dev|vault"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from psychohistory import metrics as M
from psychohistory import recalibrate, vault
from psychohistory.sources import ROOT

OUT = ROOT / "data" / "e002"
HS = [1, 2, 5, 10]
YESNO = ["coup", "onset", "breakdown", "breakdown_dec"]
BASE = ["climatology", "unit_rate", "logit_h", "logit_h100", "classic", "poly", "hist_poly"]
DBASE = ["pooled", "own", "mixed", "last_change", "neighbours"]
# Claim A: better than history alone. Claim B: better than the best simple model.
CLAIMS = {"A": (BASE[:4], DBASE[:3]), "B": (BASE, DBASE)}


def load(phase, name, h):
    d = pd.read_parquet(OUT / f"dev_{name}_{h}.parquet")
    if phase == "vault":  # keep development forecasts so recalibration can learn from resolved ones
        d = pd.concat([d, pd.read_parquet(OUT / f"vault_{name}_{h}.parquet")], ignore_index=True)
    if name != "deaths" and h <= 2:
        for c in ("ensemble", "ensemble2"):
            d[c + "_r"] = recalibrate.rolling(d[c], d.y, d.time, h)
    return d[d.time + h > vault.DEV_END] if phase == "vault" else d


def losses(d, name):
    cols = [c for c in d if c not in ("unit", "time", "y")]
    return {c: M.crps_ensemble(np.stack(d[c]), d.y) if name == "deaths" else M.brier(d[c], d.y) for c in cols}


def row(job):
    phase, name, h, prim, best, claim = job
    d = load(phase, name, h)
    L = losses(d, name)
    if name != "deaths" and h <= 2:
        prim += "_r"
    base = [b for b in CLAIMS[claim][name == "deaths"] if b in L]
    best = best or min(base, key=lambda b: L[b].mean())
    a, b = M.skill(L[prim], L[best], d.unit), M.skill(L[prim], L[best], d.time)
    r = {"target": name, "h": h, "n": len(d), "events": int((d.y > 0).sum()), "primary": prim, "opponent": best, "skill%": 100 * a["skill"],
         "ctry_lo": 100 * a["lo"], "ctry_hi": 100 * a["hi"], "yr_lo": 100 * b["lo"], "yr_hi": 100 * b["hi"],
         "p": max(M.skill_p(L[prim], L[best], d.unit), M.skill_p(L[prim], L[best], d.time)),
         "vs_clim%": 100 * (1 - L[prim].mean() / L["pooled" if name == "deaths" else "climatology"].mean())}
    if name == "deaths":
        x = np.stack(d[prim])
        lo, hi = np.percentile(x, [5, 95], axis=1)
        u = ((x < d.y.to_numpy()[:, None]).mean(1) + np.random.default_rng(0).random(len(d)) * (x == d.y.to_numpy()[:, None]).mean(1))
        r |= {"cover90": ((d.y >= lo) & (d.y <= hi)).mean(), "pit90": ((u > 0.05) & (u < 0.95)).mean()}
    else:
        c = M.calibration_slope(d[prim], d.y, d.unit)
        r |= {"slope": c["slope"], "s_lo": c["lo"], "s_hi": c["hi"], "mean_p": d[prim].mean(), "rate": d.y.mean()}
    return r, {"target": name, "h": h, **{k: 100 * (1 - v.mean() / L["pooled" if name == "deaths" else "climatology"].mean()) for k, v in L.items()}}


def table(phase, yes="ensemble2", deaths="blend", opponents=None, claim="B"):
    jobs = [(phase, n, h, deaths if n == "deaths" else yes, (opponents or {}).get((n, h)), claim) for n in [*YESNO, "deaths"] for h in HS]
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(row, jobs))
    t = pd.DataFrame([r for r, _ in res])
    main = t.target != "breakdown_dec"
    t.loc[main, "holm"] = M.holm(t.p[main])
    return t, pd.DataFrame([x for _, x in res])


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    for claim in "AB":
        t, x = table("dev", claim=claim)
        if sys.argv[1] == "vault":
            t, x = table("vault", opponents={(r.target, r.h): r.opponent for r in t.itertuples()}, claim=claim)
        print(f"== claim {claim}, {sys.argv[1]}; opponent fixed on development data")
        print(t.round(3).to_string(index=False))
    print("== % improvement over climatology, every model")
    for sel in (x.target != "deaths", x.target == "deaths"):
        print(x[sel].dropna(axis=1, how="all").round(1).to_string(index=False))
