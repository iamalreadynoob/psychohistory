"""The code that answers questions must be the model that was tested on the holdout."""
import os

import numpy as np
import pandas as pd
import pytest

from psychohistory import events as E
from psychohistory.sources import ROOT

STORED = ROOT / "data" / "e004" / "dev_main.parquet"
if not STORED.exists():
    pytest.skip("experiment 004 forecasts not present", allow_module_level=True)


@pytest.mark.parametrize("name", ["trees", "equation"])
def test_current_code_reproduces_the_tested_forecasts(name):
    from psychohistory.seldon import Equation, Trees

    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    T = 2010
    rows, mags = E.read()
    t = rows.time.to_numpy()
    keep = (t < T) & (t >= 1960)
    past = {k: np.where(t + k[1] <= T, m, np.nan)[keep] for k, m in mags.items()}
    now = rows[t == T]
    train = rows[keep].reset_index(drop=True)
    old = pd.read_parquet(STORED).astype({"event": str, "model": str})
    old = old[(old.time == T) & (old.h == 5) & (old.model == ("trees" if name == "trees" else "eq_k5_r0.01"))]
    m = Trees().fit(train, past) if name == "trees" else Equation(factors=5, ridge=0.01).fit(train, past)
    for e, n in (("coup", None), ("war", 100)):
        p = m.predict(now, e, 5, n) if name == "trees" else m.predict(now, e, [5], [n])[:, 0, 0]
        o = old[(old.event == e) & (old.n == (n or 0))].set_index("unit").p
        assert len(o) > 150
        np.testing.assert_allclose(pd.Series(p, now.unit).reindex(o.index), o, atol=1e-6 if name == "trees" else 0.02)
