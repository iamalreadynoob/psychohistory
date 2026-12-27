"""Experiment 002 (amended 001). Usage: e002.py dev|vault [--horizons ...] [--targets ...]"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np

from psychohistory import panel, vault
from psychohistory.backtest import rolling
from psychohistory.models import (
    Boost,
    ForestDraws,
    LastPlusChange,
    Logit,
    Neighbours,
    PastDraws,
    UnitRate,
    pool,
)
from psychohistory.sources import ROOT

OUT = ROOT / "data" / "e002"
HL = 15
H, F, D = panel.HISTORY, panel.FEATURES, panel.DEATHS
DEATHS_COLS = D
CLASSIC = {
    "coup": ["polyarchy", "polyarchy_sq", "log_imr", "coup_hl10", "coup_since", "coup_region"],
    "onset": ["polyarchy", "polyarchy_sq", "log_imr", "log_pop", "conflict_region", "conflict_since"],
    "breakdown": ["polyarchy", "log_gdppc", "coup_hl10", "log_dem_years", "breakdown_region"],
}
# "dec" = the registered 31 December forecast; "mar" = after V-Dem for t is published.
TARGETS = {"coup": 1, "onset": 1, "breakdown": 0, "breakdown_dec": 1, "deaths": 1}


def makers(name):
    if name == "deaths":
        return {
            **{k: lambda k=k: PastDraws(k, HL) for k in ("pooled", "own", "mixed")},
            "last_change": lambda: LastPlusChange(HL),
            "neighbours": lambda: Neighbours(HL),
            "forest": lambda: ForestDraws(F, HL),
            "forest_d": lambda: ForestDraws(F + D, HL),
        }
    extra = {}
    if name == "breakdown":
        extra = {"poly": lambda: Logit(["polyarchy"], HL), "hist_poly": lambda: Logit([*H, "polyarchy"], HL, 100.0)}
    return {
        "climatology": lambda: UnitRate(HL, per_unit=False),
        "unit_rate": lambda: UnitRate(HL),
        "logit_h": lambda: Logit(H, HL),
        "logit_h100": lambda: Logit(H, HL, 100.0),
        "classic": lambda: Logit(CLASSIC[name], HL),
        **extra,
        "logit_hs": lambda: Logit(F, HL),
        "logit_hs100": lambda: Logit(F, HL, 100.0),
        "boost": lambda: Boost(F, HL),
    }


def cell(job):
    phase, label, h = job
    name = label.removesuffix("_dec")
    d = panel.target(panel.read(TARGETS[label]), name, h)
    first = 2000 if name == "deaths" else 1970
    if phase == "dev":
        d = vault.dev_view(d, h)
        origins = range(first, vault.DEV_END - h + 1)
    else:
        origins = range(vault.DEV_END + 1 - h, panel.LAST - h + 1)
    if name == "deaths":
        d = d[d.time >= 1989]
        origins = [t for t in origins if t >= 1990 + h]
    out = None
    for model, make in makers(name).items():
        r = rolling(d, F + D, "y", h, origins, make)
        out = r.rename(columns={"p": model}) if out is None else out.assign(**{model: r.p})
    if name == "deaths":
        out["blend"] = [np.r_[a[::2], b[::2]] for a, b in zip(out.forest_d, out.neighbours, strict=True)]
    else:
        out["ensemble"] = pool(out.logit_h, out.logit_hs, out.boost)
        out["ensemble2"] = pool(out.classic, out.logit_hs100, out.boost)
    out.to_parquet(OUT / f"{phase}_{label}_{h}.parquet")
    return job


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["dev", "vault"])
    ap.add_argument("--horizons", default="1,2,5,10")
    ap.add_argument("--targets", default=",".join(TARGETS))
    a = ap.parse_args()
    if a.phase == "vault" and not (vault.LOG.exists() and '"002"' in vault.LOG.read_text()):
        raise SystemExit("open the vault for experiment 002 first")
    OUT.mkdir(parents=True, exist_ok=True)
    panel.read(1), panel.read(0)
    jobs = [(a.phase, n, int(h)) for n in a.targets.split(",") for h in a.horizons.split(",")]
    jobs.sort(key=lambda j: j[1] != "deaths")
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        for j in ex.map(cell, jobs):
            print(f"{time.time() - t0:5.0f}s", *j, flush=True)
