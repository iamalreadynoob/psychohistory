import numpy as np

from psychohistory import mule


def test_mule_recovers_spread_and_widens_totals():
    r = np.random.default_rng(0)
    T, n = 80, 120
    region = np.tile(np.arange(n) % 6, T)
    time = np.repeat(np.arange(T), n)
    p = np.tile(r.uniform(0.02, 0.2, n), T)
    for sw, sr in ((0.0, 0.0), (0.8, 0.0), (0.0, 0.8)):
        u = (r.normal(size=T) * sw - sw**2 / 2)[time] + (r.normal(size=(T, 6)) * sr - sr**2 / 2)[time, region]
        y = r.random(T * n) < -np.expm1(-mule.hazard(p) * np.exp(u))
        a, b = mule.fit(p, y, time, region)
        assert abs(a - sw) <= 0.31 and abs(b - sr) <= 0.31, (sw, sr, a, b)
    q, reg = p[:n], region[:n]
    calm, wild = (mule.simulate(q, reg, s, 0.0, 20000).sum(1) for s in (0.0, 0.8))
    assert wild.std() > 2 * calm.std()
    assert abs(calm.mean() - q.sum()) < 0.1


def test_equation_is_monotone_and_reads_any_size_or_horizon():
    from psychohistory import events as E
    from psychohistory.seldon import Equation

    r = np.random.default_rng(1)
    import pandas as pd

    n = 600
    rows = pd.DataFrame(r.normal(size=(n, len(E.FEATURES))), columns=E.FEATURES)
    rows["log_pop"], rows["time"] = r.normal(9, 1.5, n), np.repeat(np.arange(30), 20)
    risk = np.exp(-2 + rows["log_imr"].to_numpy() + 0.5 * (rows["log_pop"] - 9))
    mags = {}
    for e in E.EVENTS:
        size = 1.0 if E.SIZES[e][0] is None else E.SIZES[e][0]
        t = r.exponential(1 / risk)
        big = size * r.pareto(1.0, n) + size
        mags |= {(e, h): np.where(t < h, big, 0.0) for h in E.HORIZONS}
    m = Equation(factors=2, maxiter=150).fit(rows, mags)
    p = m.predict(rows, "war", [1, 2, 4, 8], [25, 60, 500, 9000])
    assert (np.diff(p, axis=1) >= -1e-12).all() and (np.diff(p, axis=2) <= 1e-12).all()
    q = -np.expm1(-risk)
    assert np.corrcoef(m.predict(rows, "coup")[:, 0, 0], q)[0, 1] > 0.9
    assert abs(m.q["pi"][E.EVENTS.index("coup")] - 0.5) < 0.2
