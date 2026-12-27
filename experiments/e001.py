"""Experiment 001: produce out-of-sample predictions. Usage: e001.py dev|vault [--only name:h,...]"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")


from psychohistory import panel, vault
from psychohistory.backtest import rolling
from psychohistory.models import Boost, ForestDraws, Logit, PastDraws, UnitRate, pool
from psychohistory.sources import ROOT

OUT = ROOT / "data" / "e001"
HALF_LIVES = {"flat": None, "hl15": 15}


def makers(name, hl):
    if name == "deaths":
        return {**{k: lambda k=k: PastDraws(k, hl) for k in ("pooled", "own", "mixed")}, "forest": lambda: ForestDraws(panel.FEATURES, hl)}
    return {
        "climatology": lambda: UnitRate(hl, per_unit=False),
        "unit_rate": lambda: UnitRate(hl),
        "logit_h": lambda: Logit(panel.HISTORY, hl),
        "logit_hs": lambda: Logit(panel.FEATURES, hl),
        "boost": lambda: Boost(panel.FEATURES, hl),
    }


def cell(job):
    phase, name, h, tag = job
    d = panel.target(panel.read(), name, h)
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
    for model, make in makers(name, HALF_LIVES[tag]).items():
        if model in ("unit", "time", "y"):
            raise ValueError(f"model name {model} would overwrite a key column")
        r = rolling(d, panel.FEATURES, "y", h, origins, make)
        out = r.rename(columns={"p": model}) if out is None else out.assign(**{model: r.p})
    if name != "deaths":
        out["ensemble"] = pool(out.logit_h, out.logit_hs, out.boost)
    out.to_parquet(OUT / f"{phase}_{tag}_{name}_{h}.parquet")
    return job


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["dev", "vault"])
    ap.add_argument("--horizons", default="1,2,5,10")
    ap.add_argument("--targets", default="coup,onset,breakdown,deaths")
    ap.add_argument("--tags", default="flat,hl15")
    a = ap.parse_args()
    if a.phase == "vault" and not any('"001' in x for x in (vault.LOG.read_text().splitlines() if vault.LOG.exists() else [])):
        raise SystemExit("open the vault for experiment 001 first")
    OUT.mkdir(parents=True, exist_ok=True)
    panel.read()
    jobs = [(a.phase, n, int(h), t) for t in a.tags.split(",") for n in a.targets.split(",") for h in a.horizons.split(",")]
    jobs.sort(key=lambda j: j[1] != "deaths")  # slowest first
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex:
        for j in ex.map(cell, jobs):
            print(f"{time.time() - t0:5.0f}s", *j, flush=True)
