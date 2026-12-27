"""Known facts each dataset must reproduce. Skipped until `psy fetch` has run."""
import polars as pl
import pytest

from psychohistory import load
from psychohistory.sources import RAW, SOURCES, sha256


def need(name):
    if not (RAW / SOURCES[name].file).exists():
        pytest.skip(f"{name} not downloaded")
    return load.load(name)


@pytest.fixture(scope="module")
def ged():
    return need("ucdp_ged").select("id", "country", "year", "best")


def test_ged_contains_rwandan_genocide(ged):
    d = ged.filter((pl.col("country") == "Rwanda") & (pl.col("year") == 1994))
    assert 400_000 < d["best"].sum() < 1_100_000


def test_ged_event_ids_are_unique(ged):
    assert ged["id"].n_unique() == len(ged)


def test_acd_has_ukraine_2022_as_interstate():
    d = need("ucdp_acd").filter((pl.col("year") == 2022) & pl.col("location").str.contains("Ukraine"))
    assert (d["type_of_conflict"].cast(pl.Int64) == 2).any()


def test_coups_niger_2023_succeeded_and_sweden_has_none():
    d = need("coups")
    assert "successful" in d.filter((pl.col("country") == "Niger") & (pl.col("year") == 2023))["outcome"].to_list()
    assert d.filter(pl.col("country") == "Sweden").is_empty()


def test_cow_has_world_war_one():
    d = need("cow_inter").filter(pl.col("WarName") == "World War I")
    assert d["BatDeath"].filter(d["BatDeath"] > 0).sum() > 7_000_000
    assert len(need("cow_intra")) > 400


def test_vdem_knows_nazi_germany_was_not_a_democracy():
    need("vdem")
    d = load.vdem(["country_name", "year", "v2x_polyarchy"]).filter(pl.col("country_name") == "Germany")
    score = dict(zip(d["year"].to_list(), d["v2x_polyarchy"].to_list(), strict=True))
    assert score[1940] < 0.2
    assert score[2000] > 0.7


def test_wpp_world_population_2020():
    d = need("wpp").filter((pl.col("Location") == "World") & (pl.col("Time") == 2020))
    assert 7.7e6 < d["TPopulation1July"][0] < 8.0e6  # thousands


def test_maddison_uk_richer_than_india_in_1900():
    d = need("maddison").query("year == 1900").set_index("countrycode").gdppc
    assert d["GBR"] > 4 * d["IND"]


def test_files_match_pinned_hashes():
    import json

    from psychohistory.sources import MANIFEST

    pinned = json.loads(MANIFEST.read_text())
    present = [n for n in pinned if (RAW / SOURCES[n].file).exists()]
    if not present:
        pytest.skip("no data")
    assert all(sha256(RAW / SOURCES[n].file) == pinned[n]["sha256"] for n in present)
