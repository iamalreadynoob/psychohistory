"""Live forecasts for 2027 from the unified model. Usage: e004_issue.py [--issue]"""
import sys

import numpy as np
from e004 import simple

from psychohistory import ask, ledger, mule, panel
from psychohistory import events as E

UCDP = "UCDP country-year organized violence, version 28.1"
SPEC = {
    "coup": ("At least one coup attempt, successful or failed, in {c} in 2027", "Powell-Thyne coup list, downloaded on or after the resolution date", "2028-01-31"),
    "onset": ("{c}, without intrastate conflict in 2025 and 2026, has an intrastate conflict with 25+ battle deaths in 2027", "UCDP/PRIO Armed Conflict Dataset, version 28.1 (types 3 and 4)", "2028-07-31"),
    "breakdown": ("{c}, rated a democracy for 2025, is rated below electoral democracy (v2x_regime < 2) for 2027", "V-Dem Regimes of the World, version 18", "2028-04-30"),
    "war": ("At least 25 state-based conflict deaths (best estimate) in {c} in 2027", UCDP, "2028-07-31"),
    "violence": ("At least 25 non-state plus one-sided violence deaths (best estimate) in {c} in 2027", UCDP, "2028-07-31"),
    "displacement": ("Refugees, asylum seekers and IDPs from {c} at end-2027 exceed end-2026 by at least 10,000", "UNHCR population API, downloaded on or after the resolution date", "2028-07-31"),
    "economy": ("GDP per person (constant 2015 US$) of {c} in 2027 is at least 5% below 2026", "World Bank NY.GDP.PCAP.KD, downloaded on or after the resolution date", "2028-07-31"),
}

if __name__ == "__main__":
    m = ask.model()
    rows, mags = E.tensor(*E.build(live=True))
    keep = ((rows.time >= 1960) & (rows.time < panel.LAST)).to_numpy()
    base = simple("specialist")(rows[keep].reset_index(drop=True), {k: v[keep] for k, v in mags.items()}, m["now"])
    n_issued = 0
    for e, (text, source, when) in SPEC.items():
        n = E.SIZES[e][0]
        r = ask.at_risk(m, e)
        p = ask.probabilities({**m, "fits": m["fits"][:1]}, r, e, 1, n)[0]
        b = dict(zip(m["now"].unit, base[e, 1, n], strict=True))
        b = np.array([b[u] for u in r.unit])
        with_, without = (mule.simulate(p, r.region, *s, n=20000).sum(1) for s in (m["mule"][e], (0, 0)))
        lo, hi = (int(x) for x in np.percentile(with_, [5, 95]))
        inside = [float(((c >= lo) & (c <= hi)).mean()) for c in (with_, without)]
        print(f"{e:13} n={len(r):3} expected {p.sum():5.1f} (specialist {b.sum():5.1f}) range {lo}-{hi} | " + ", ".join(f"{x} {100 * q:.0f}({100 * z:.0f})" for x, q, z in sorted(zip(r.name, p, b, strict=True), key=lambda x: -x[1])[:6]))
        if "--issue" in sys.argv:
            clip = lambda x: round(float(np.clip(x, 1e-4, 1 - 1e-4)), 5)
            for u, c, q, z in zip(r.unit, r.name, p, b, strict=True):
                ledger.issue(f"004:{e}_2027:{u}", text.format(c=c), clip(q), clip(z), when, source, "experimental:004-seldon")
            ledger.issue(f"004:{e}_2027:world", f"The number of the {len(r)} countries in set 004:{e}_2027 for which the event happens is between {lo} and {hi} inclusive", clip(inside[0]), clip(inside[1]), when, source, "experimental:004-mule")
            n_issued += len(r) + 1
    if n_issued:
        print("issued", n_issued, ledger.score())
