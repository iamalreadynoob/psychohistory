import numpy as np
import pytest

from psychohistory import panel
from psychohistory.sources import RAW, SOURCES

if not (RAW / SOURCES["vdem"].file).exists():
    pytest.skip("data not downloaded", allow_module_level=True)


@pytest.fixture(scope="module", params=[1, 0], ids=["december", "march"])
def lag(request):
    return request.param


@pytest.fixture(scope="module")
def built(lag):
    return panel.build(lag)


@pytest.fixture(scope="module")
def df(built):
    return built[0]


def row(d, name, t):
    r = d[(d.name == name) & (d.time == t)]
    assert len(r) == 1, (name, t, len(r))
    return r.iloc[0]


def test_only_known_codes_are_dropped(built):
    un = built[1]
    assert un["coups"] == [54, 55]
    assert set(un["conflict"]) <= {55, 751, 835}


def test_renamed_states_are_continuous(df):
    e = df[df.exists]
    for name in ("Germany", "Yemen", "Serbia", "Russia"):
        t = e[e.name == name].time
        assert t.is_unique and {1985, 1995, 2015} <= set(t), name


def test_known_outcomes(df):
    assert row(panel.target(df, "coup", 1), "Chile", 1972).y == 1
    assert row(panel.target(df, "coup", 1), "Sweden", 1972).y == 0
    assert row(panel.target(df, "onset", 2), "Sri Lanka", 1980).y == 0
    assert row(panel.target(df, "onset", 5), "Sri Lanka", 1980).y == 1
    assert row(panel.target(df, "breakdown", 1), "Chile", 1972).y == 1
    assert row(panel.target(df, "deaths", 1), "Sweden", 2000).y == 0


def test_march_risk_set_has_no_breakdown_under_way(df, lag):
    if lag == 0:
        d = panel.target(df, "breakdown", 1)
        assert d.polyarchy.min() > 0.4
        assert not ((d.name == "Chile") & (d.time == 1973)).any()


def test_windows_past_the_data_are_unresolved(df):
    d = panel.target(df, "coup", 5)
    assert d[d.time + 5 > panel.LAST].y.isna().all()
    assert d[d.time + 5 == panel.LAST].y.notna().all()


def test_features_do_not_depend_on_the_future(df, lag, monkeypatch):
    """Corrupt every raw value after 1990; features dated 1990 or earlier must not move."""
    real = panel.raw_tables

    def corrupted():
        t, years, *rest = real()
        r = np.random.default_rng(0)
        late = years > 1990
        for k, x in t.items():
            if k != "v2svindep":
                x = x.copy()
                x.loc[late] = r.permuted(x.loc[late].to_numpy(), axis=1)
                t[k] = x
        return t, years, *rest

    monkeypatch.setattr(panel, "raw_tables", corrupted)
    other = panel.build(lag)[0]
    cols = ["unit", "time", *panel.FEATURES, *panel.DEATHS]
    a, b = (d.loc[d.time <= 1990, cols].reset_index(drop=True) for d in (df, other))
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float))
    late = lambda d: d.loc[d.time > 1992, "coup_hl2"].to_numpy()
    assert not np.allclose(late(df), late(other))
