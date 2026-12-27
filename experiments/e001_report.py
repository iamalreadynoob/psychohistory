"""Score experiment 001 predictions. Usage: e001_report.py dev|vault TAG"""
import sys

import numpy as np
import pandas as pd

from psychohistory import metrics as M
from psychohistory.sources import ROOT

OUT = ROOT / "data" / "e001"
BASE = {"deaths": ["pooled", "own", "mixed"]}
YESNO, HS = ["coup", "onset", "breakdown"], [1, 2, 5, 10]


def losses(d, name):
    cols = [c for c in d if c not in ("unit", "time", "y")]
    if name == "deaths":
        return {c: M.crps_ensemble(np.stack(d[c]), d.y) for c in cols}
    return {c: M.brier(d[c], d.y) for c in cols}


def load(phase, tag, name, h):
    return pd.read_parquet(OUT / f"{phase}_{tag}_{name}_{h}.parquet")


def main(phase, tag):
    rows, extra = [], []
    for name in [*YESNO, "deaths"]:
        for h in HS:
            d = load(phase, tag, name, h)
            L = losses(d, name)
            base = BASE.get(name, ["climatology", "unit_rate", "logit_h"])
            prim = "forest" if name == "deaths" else "ensemble"
            best = min(base, key=lambda b: L[b].mean())
            a, b = M.skill(L[prim], L[best], d.unit), M.skill(L[prim], L[best], d.time)
            p = max(M.skill_p(L[prim], L[best], d.unit), M.skill_p(L[prim], L[best], d.time))
            row = {"target": name, "h": h, "n": len(d), "events": int((d.y > 0).sum()), "best_base": best, "skill%": 100 * a["skill"],
                   "unit_lo": 100 * a["lo"], "unit_hi": 100 * a["hi"], "yr_lo": 100 * b["lo"], "yr_hi": 100 * b["hi"], "p": p}
            ref = "pooled" if name == "deaths" else "climatology"
            row["vs_clim%"] = 100 * (1 - L[prim].mean() / L[ref].mean())
            if name == "deaths":
                x = np.stack(d[prim])
                lo, hi = np.percentile(x, [5, 95], axis=1)
                row["cover90"] = ((d.y >= lo) & (d.y <= hi)).mean()
            else:
                c = M.calibration_slope(d[prim], d.y, d.unit)
                row |= {"slope": c["slope"], "s_lo": c["lo"], "s_hi": c["hi"], "mean_p": d[prim].mean(), "rate": d.y.mean()}
                s = M.skill(L["logit_hs"], L["logit_h"], d.unit)
                s2 = M.skill(L["logit_hs"], L["logit_h"], d.time)
                extra.append({"target": name, "h": h, **{m + "%": 100 * (1 - L[m].mean() / L["climatology"].mean()) for m in ("unit_rate", "logit_h", "logit_hs", "boost", "ensemble")},
                              "struct%": 100 * s["skill"], "u_lo": 100 * s["lo"], "y_lo": 100 * s2["lo"]})
            rows.append(row)
    t = pd.DataFrame(rows)
    t["holm"] = M.holm(t.p)
    pd.set_option("display.width", 250)
    print(t.round({"skill%": 1, "unit_lo": 1, "unit_hi": 1, "yr_lo": 1, "yr_hi": 1, "vs_clim%": 1, "p": 4, "holm": 4}).round(3).to_string(index=False))
    print(pd.DataFrame(extra).round(1).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
