"""Forecasts from the present with the frozen 002 models. Usage: e003_forecast.py [--issue]"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from e002 import DEATHS_COLS, TARGETS, makers

from psychohistory import ledger, live, panel, recalibrate
from psychohistory.models import pool
from psychohistory.sources import ROOT

OUT = ROOT / "data" / "e003"
# label: (target, horizon, origin, text, source, resolution date, meets the full charter on the holdout)
UCDP, VD = "UCDP country-year organized violence", "V-Dem Regimes of the World (v2x_regime)"
PT = "Powell-Thyne coup list, downloaded on or after the resolution date"
SPEC = {
    "breakdown_2026": ("breakdown", 1, 2025, "{c} is rated below electoral democracy (v2x_regime < 2) for 2026", f"{VD}, version 17", "2027-04-30", True),
    "breakdown_2026_27": ("breakdown", 2, 2025, "{c} is rated below electoral democracy (v2x_regime < 2) for 2026 or 2027", f"{VD}, version 18", "2028-04-30", False),
    "coup_2027": ("coup", 1, 2026, "At least one coup attempt, successful or failed, in {c} from 2027-01-01 to 2027-12-31", PT, "2028-01-31", False),
    "coup_2027_31": ("coup", 5, 2026, "At least one coup attempt, successful or failed, in {c} from 2027-01-01 to 2031-12-31", PT, "2032-01-31", False),
    "deaths25_2027": ("deaths", 1, 2026, "At least 25 state-based conflict deaths (best estimate) in {c} in 2027", f"{UCDP}, version 28.1", "2028-07-31", False),
    "deaths25_2027_31": ("deaths", 5, 2026, "At least 25 state-based conflict deaths (best estimate) in {c} in total over 2027-2031", f"{UCDP}, version 32.1", "2032-07-31", False),
    "onset_2027": ("onset", 1, 2026, "{c}, without intrastate conflict in 2025 and 2026, has an intrastate conflict with 25+ battle deaths in 2027", "UCDP/PRIO Armed Conflict Dataset, version 28.1 (types 3 and 4)", "2028-07-31", False),
}


def run(label):
    name, h, T = SPEC[label][:3]
    d = panel.target(live.build(TARGETS[name]), name, h)
    train = d[(d.time + h <= panel.LAST) & d.y.notna() & (d.time >= (1989 if name == "deaths" else 0))]
    now = d[d.time == T]
    meta, cols = ["unit", "time"], panel.FEATURES + DEATHS_COLS
    m = {k: np.asarray(mk().fit(train[cols], train.y.to_numpy(), train[meta]).predict(now[cols], now[meta])) for k, mk in makers(name).items()}
    out = now[["unit", "time", "name", "region"]].reset_index(drop=True)
    if name == "deaths":
        def at_least_25(x):
            return np.clip((x >= np.log1p(25) - 1e-9).mean(1), 0.0025, 0.9975)

        blend = np.concatenate([m["forest_d"][:, ::2], m["neighbours"][:, ::2]], axis=1)
        out["p"], out["baseline"] = at_least_25(blend), at_least_25(m["neighbours"])
        out["median_deaths"], out["hi_deaths"] = np.expm1(np.median(blend, 1)), np.expm1(np.percentile(blend, 95, axis=1))
    else:
        p = pool(m["classic"], m["logit_hs100"], m["boost"])
        if h <= 2:
            past = pd.concat([pd.read_parquet(ROOT / "data" / "e002" / f"{ph}_{name}_{h}.parquet") for ph in ("dev", "vault")])
            allp = np.r_[past.ensemble2, p]
            p = recalibrate.rolling(allp, np.r_[past.y, np.full(len(p), np.nan)], np.r_[past.time, now.time], h)[-len(p):]
        out["p"], out["baseline"] = p, m["classic"]
    out.insert(0, "label", label)
    out["recent"] = d[(d.time <= panel.LAST - h) & (d.time > panel.LAST - h - 10)].pipe(lambda x: (x.y >= np.log1p(25)) if name == "deaths" else x.y).mean()
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as ex:
        f = pd.concat(list(ex.map(run, SPEC)), ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f.to_parquet(OUT / "forecasts.parquet")
    for label, g in f.groupby("label", sort=False):
        top = ", ".join(f"{r.name_} {100 * r.p:.0f}({100 * r.baseline:.0f})" for r in g.rename(columns={"name": "name_"}).nlargest(12, "p").itertuples())
        print(f"{label}: n={len(g)} expected countries {g.p.sum():.1f} (baseline {g.baseline.sum():.1f}, 10-year average rate x n {g.recent.iloc[0] * len(g):.1f}) range {g.p.min():.4f}-{g.p.max():.3f}\n   {top}")
    if "--issue" in sys.argv:
        for r in f.itertuples(index=False):
            _, _, T, text, source, when, passed = SPEC[r.label]
            ledger.issue(f"{r.label}:{r.unit}", text.format(c=r.name), round(float(r.p), 5), round(float(np.clip(r.baseline, 1e-4, 1 - 1e-4)), 5), when, source, ("" if passed else "experimental:") + f"002-{r.label.split('_')[0]}")
        print(ledger.score())
