import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from psychohistory import ledger, metrics, vault
from psychohistory.backtest import LeakError, audit, rolling
from psychohistory.baselines import Climatology, Logistic, UnitClimatology


def panel(signal, seed=0, units=120, years=40, h=2):
    r = np.random.default_rng(seed)
    df = pd.DataFrame([(u, t) for u in range(units) for t in range(years)], columns=["unit", "time"])
    df["x"], df["noise"] = r.normal(size=(2, len(df)))
    df["true_p"] = 1 / (1 + np.exp(-(-2 + signal * df.x)))
    df["y"] = (r.random(len(df)) < df.true_p).astype(int)
    return df


def run(df, feats, model):
    return rolling(df, feats, "y", 2, range(20, 38), model)


def test_no_skill_on_noise():
    df = panel(0.0)
    m, c = run(df, ["x", "noise"], Logistic), run(df, ["x", "noise"], Climatology)
    s = metrics.skill(metrics.brier(m.p, m.y), metrics.brier(c.p, c.y), m.unit)
    assert s["lo"] <= 0 and abs(s["skill"]) < 0.02


def test_recovers_known_signal_near_oracle():
    df = panel(1.5)
    m, c = run(df, ["x", "noise"], Logistic), run(df, ["x", "noise"], Climatology)
    oracle = m.merge(df[["unit", "time", "true_p"]], on=["unit", "time"]).true_p
    s = metrics.skill(metrics.brier(m.p, m.y), metrics.brier(c.p, c.y), m.unit)
    best = 1 - metrics.brier(oracle, m.y).sum() / metrics.brier(c.p, c.y).sum()
    assert s["lo"] > 0 and abs(s["skill"] - best) < 0.02
    assert metrics.ece(m.p, m.y) < 0.03


def test_training_never_sees_unresolved_outcomes():
    seen = []

    class Spy(Climatology):
        def fit(self, X, y, meta):
            seen.append(meta.time.max())
            return super().fit(X, y, meta)

    rolling(panel(0.0), ["x"], "y", 5, [20, 30], Spy)
    assert seen == [15, 25]


def test_leaks_are_rejected_or_flagged():
    df = panel(1.0)
    with pytest.raises(LeakError):
        rolling(df, ["x", "y"], "y", 2, [20], Logistic)
    with pytest.raises(LeakError):
        rolling(pd.concat([df, df]), ["x"], "y", 2, [20], Logistic)
    df["leak"] = df.y + 0.01 * df.noise
    assert set(audit(df, ["x", "leak"], "y")) == {"leak"}


def test_unit_climatology_shrinks_and_handles_new_units():
    meta = pd.DataFrame({"unit": ["a"] * 10 + ["b"] * 10, "time": list(range(10)) * 2})
    m = UnitClimatology().fit(meta, np.r_[np.ones(10), np.zeros(10)], meta)
    a, b, new = m.predict(meta.iloc[:3], pd.DataFrame({"unit": ["a", "b", "z"]}))
    assert b < new < a < 1


def test_crps_matches_definition():
    r = np.random.default_rng(1)
    x, y = r.gamma(2, size=(20, 30)), r.gamma(2, size=20)
    want = np.abs(x - y[:, None]).mean(1) - 0.5 * np.abs(x[:, :, None] - x[:, None, :]).mean((1, 2))
    np.testing.assert_allclose(metrics.crps_ensemble(x, y), want)


@settings(max_examples=50, deadline=None)
@given(st.floats(0.02, 0.98), st.floats(0.02, 0.98))
def test_scores_are_proper(q, p):
    def expected(loss, f):
        return q * loss(f, 1) + (1 - q) * loss(f, 0)

    for loss in (metrics.brier, metrics.log_loss):
        assert expected(loss, q) <= expected(loss, p) + 1e-12


def test_skill_interval_coverage():
    """The 95% interval should contain the true skill (0) about 95% of the time."""
    r, hits = np.random.default_rng(2), 0
    for i in range(300):
        c = np.repeat(np.arange(60), 10)
        a = np.exp(0.3 * r.normal(size=60))[c] * r.exponential(size=600)
        b = np.exp(0.3 * r.normal(size=60))[c] * r.exponential(size=600)
        s = metrics.skill(a, b, c, n_boot=500, seed=i)
        hits += s["lo"] <= 0 <= s["hi"]
    assert 0.90 <= hits / 300 <= 0.985


def test_vault(tmp_path):
    df = pd.DataFrame({"time": range(2010, 2026)})
    assert vault.dev_view(df, 3).time.max() == 2015
    log = tmp_path / "v.jsonl"
    assert len(vault.open_vault(df, "e1", "abc", log)) == len(df)
    with pytest.raises(vault.VaultError):
        vault.open_vault(df, "e1", "def", log)


def test_ledger(tmp_path):
    p, now = tmp_path / "l.jsonl", date(2027, 1, 1)
    args = {"source": "UCDP", "model": "m1", "path": p, "today": now}
    ledger.issue("q1", "?", 0.8, 0.5, "2027-12-31", **args)
    with pytest.raises(ledger.LedgerError):
        ledger.issue("q1", "?", 0.2, 0.5, "2027-12-31", **args)
    with pytest.raises(ledger.LedgerError):
        ledger.issue("q2", "?", 0.2, 0.5, "2026-12-31", **args)
    with pytest.raises(ledger.LedgerError):
        ledger.resolve("q1", True, "url", path=p, today=now)
    ledger.resolve("q1", True, "url", path=p, today=date(2028, 1, 1))
    assert ledger.score(p)["brier"] == pytest.approx(0.04)
    lines = p.read_text().splitlines()
    e = json.loads(lines[0]) | {"p": 0.99}
    p.write_text("\n".join([json.dumps(e), *lines[1:]]) + "\n")
    with pytest.raises(ledger.LedgerError):
        ledger.read(p)


def test_calibration_slope_detects_overconfidence():
    r = np.random.default_rng(3)
    x, c = r.normal(-1, 1, 6000), np.repeat(np.arange(100), 60)
    y = (r.random(6000) < 1 / (1 + np.exp(-x))).astype(int)
    good = metrics.calibration_slope(1 / (1 + np.exp(-x)), y, c)
    bad = metrics.calibration_slope(1 / (1 + np.exp(-2 * x)), y, c)
    assert good["lo"] < 1 < good["hi"]
    assert bad["hi"] < 1 and abs(bad["slope"] - 0.5) < 0.08


def test_holm():
    np.testing.assert_allclose(metrics.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_forest_draws_give_calibrated_intervals():
    from psychohistory.models import ForestDraws

    r = np.random.default_rng(4)
    X = pd.DataFrame({"a": r.uniform(0, 3, 4000), "b": r.normal(size=4000)})
    y = X.a.to_numpy() * (1 + r.normal(size=4000))
    meta = pd.DataFrame({"unit": 0, "time": np.zeros(4000)})
    d = ForestDraws(["a", "b"]).fit(X[:3000], y[:3000], meta[:3000]).predict(X[3000:], meta[3000:])
    lo, hi = np.percentile(d, [5, 95], axis=1)
    assert 0.85 < ((y[3000:] >= lo) & (y[3000:] <= hi)).mean() < 0.95


def test_scale_law_matches_brute_force_and_detects_shared_shocks():
    from psychohistory import scale

    r = np.random.default_rng(5)
    T, n = 60, 40
    time = np.repeat(np.arange(T), n)
    e = r.normal(size=T * n) + 0.5 * np.repeat(r.normal(size=T), n)
    m2, m11 = scale.pooled(scale.moments(e, time))
    grid = e.reshape(T, n)
    sums = [(grid[t, r.choice(n, 7, replace=False)].sum()) ** 2 for t in range(T) for _ in range(2000)]
    assert np.mean(sums) == pytest.approx(scale.mse(7, m2, m11), rel=0.02)
    assert m11 == pytest.approx(0.25, abs=0.12)
    assert abs(scale.pooled(scale.moments(r.normal(size=T * n), time))[1]) < 0.02
    with pytest.raises(ValueError, match="exceeds"):
        scale.law(np.zeros(T * n), e, 2 * e, time, [n + 1])
