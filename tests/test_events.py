import numpy as np
import pytest

from psychohistory import events
from psychohistory.sources import RAW, SOURCES

if not all((RAW / SOURCES[n].file).exists() for n in ("vdem", "unhcr", "wb_gdp")):
    pytest.skip("data not downloaded", allow_module_level=True)


@pytest.fixture(scope="module")
def built():
    return events.build()


@pytest.fixture(scope="module")
def cells(built):
    return events.tensor(*built)


def value(cells, e, h, name, t):
    rows, m = cells
    i = np.flatnonzero((rows.name == name) & (rows.time == t))
    assert len(i) == 1
    return m[e, h][i[0]]


def test_known_magnitudes(cells):
    assert value(cells, "displacement", 3, "Syria", 2011) > 5e6
    assert value(cells, "displacement", 1, "Sweden", 2010) < 1e4
    assert 15 < value(cells, "economy", 1, "Greece", 2010) + value(cells, "economy", 2, "Greece", 2010) < 40
    assert value(cells, "violence", 1, "Rwanda", 1993) > 4e5
    assert value(cells, "coup", 1, "Chile", 1972) == 1
    assert value(cells, "war", 1, "Sweden", 2000) == 0


def test_longer_windows_never_shrink(cells):
    _, m = cells
    for e in events.EVENTS:
        a, b = m[e, 1], m[e, 5]
        ok = ~np.isnan(a) & ~np.isnan(b)
        assert (b[ok] >= a[ok] - 1e-9).all(), e


def test_new_features_respect_publication_dates(built, monkeypatch):
    real = events.load.load

    def corrupt(name):
        d = real(name)
        if name in ("unhcr", "wb_gdp"):
            col, last = ("refugees", 2009) if name == "unhcr" else ("gdppc", 2009)
            d.loc[d.year > last, col] = d.loc[d.year > last, col] * 7 + 1e6
        return d

    monkeypatch.setattr(events.load, "load", corrupt)
    other = events.build()[0]
    m = built[0].time <= 2010
    a, b = (d.loc[m, events.EXTRA].to_numpy(float) for d in (built[0], other))
    np.testing.assert_allclose(a, b)
