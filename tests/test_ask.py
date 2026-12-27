import pytest

from psychohistory import ask

if not ask.PATH.exists():
    pytest.skip("run `psy train` first", allow_module_level=True)


@pytest.fixture(scope="module")
def m():
    return ask.model()


def test_answers_are_coherent(m):
    p = [ask.country("Niger", "coup", h, m=m)["p"] for h in (1, 2, 5, 10)]
    assert p == sorted(p) and 0 < p[0] < p[-1] < 1
    q = [ask.country("Sudan", "displacement", 2, n, m)["p"] for n in (1e4, 5e4, 3e5, 1e6)]
    assert q == sorted(q, reverse=True)
    r = ask.country("Niger", "coup", 5, m=m)
    assert r["lo"] <= r["hi"] and r["rank"] <= 5
    assert r["population"] == pytest.approx(27e6, rel=0.15)


def test_shared_shocks_widen_world_totals(m):
    r = ask.group("world", "economy", 1, 5, m)
    calm = ask.group("world", "economy", 1, 5, {**m, "mule": {**m["mule"], "economy": (0.0, 0.0)}})
    assert r["hi"] - r["lo"] > 1.5 * (calm["hi"] - calm["lo"])
    assert r["at_least"](1) >= r["at_least"](30) > 0


@pytest.mark.parametrize(("place", "event", "h", "n", "why"), [
    ("Sudan", "breakdown", 1, None, "not rated a democracy"), ("Sweden", "coup", 12, None, "1 to 10 years"),
    ("Sweden", "coup", 1, 100, "no size"), ("Sweden", "war", 1, 5, "between"), ("Kore", "coup", 1, None, "did you mean")])
def test_refuses_questions_it_cannot_answer(m, place, event, h, n, why):
    with pytest.raises(ValueError, match=why):
        ask.country(place, event, h, n, m)


def test_reliability_grade_flags_thin_evidence():
    good = {"n": 900, "countries": 60, "said": 0.2, "happened": 0.22}
    assert ask.grade(good, [0.19, 0.21])[0] == "solid"
    assert ask.grade({**good, "countries": 5}, [0.19, 0.21])[0] == "weak"
    assert ask.grade(good, [0.05, 0.4])[0] == "fair"
    assert ask.grade({**good, "happened": 0.45}, [0.05, 0.4])[0] == "weak"
