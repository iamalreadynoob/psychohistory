"""Scale law and horizon curve. Usage: e001_scale.py dev|vault"""
import sys

import numpy as np
from e001_report import HS, YESNO, load

from psychohistory import metrics as M
from psychohistory import scale


def scale_table(phase, prim="ensemble", ref="unit_rate"):
    ks = [1, 3, 10, 30, 100, 150]
    print(f"skill% of {prim} vs {ref} by group size; m11>0 means shared shocks; floor = error on the total that never averages out")
    for n in YESNO:
        for h in HS:
            d = load(phase, "hl15", n, h)
            s = scale.law(d.y, d[prim], d[ref], d.time, ks, block=h)
            cells = " ".join(f"{k}:{100 * a:5.1f}[{100 * lo:4.0f},{100 * hi:3.0f}]" for k, a, lo, hi in zip(ks, s["skill"], s["lo"], s["hi"], strict=True))
            print(f"{n:9} h={h:<2} {cells} | m11 {s['m11']:.5f} [{s['m11_lo']:.5f},{s['m11_hi']:.5f}] m2/m11 {s['m2'] / s['m11']:.0f} floor {100 * s['floor']:.0f}%")


def horizon_table(phase):
    print("skill% vs climatology by horizon [by country]")
    for n in YESNO:
        out = []
        for h in range(1, 16):
            if n == "breakdown" and h > 13:
                continue  # the first training sets hold no breakdowns
            d = load(phase, "hl15", n, h)
            s = M.skill(M.brier(d.ensemble, d.y), M.brier(d.climatology, d.y), d.unit, 500)
            u = M.skill(M.brier(d.ensemble, d.y), M.brier(d.unit_rate, d.y), d.unit, 500)
            out.append(f"{h}:{100 * s['skill']:.0f}/{100 * u['skill']:.0f}[{100 * u['lo']:.0f}]")
        print(f"{n:9}", " ".join(out))


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    scale_table(sys.argv[1])
    if sys.argv[1] == "dev":
        horizon_table("dev")
