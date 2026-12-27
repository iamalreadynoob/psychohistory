import polars as pl
import pytest

from psychohistory import live, load
from psychohistory.sources import RAW, SOURCES

if not (RAW / SOURCES["ucdp_ged"].file).exists():
    pytest.skip("data not downloaded", allow_module_level=True)


def test_event_conversion_reproduces_the_published_2025_status():
    ged = load.load("ucdp_ged").filter(pl.col("year") == 2025).select(live.COLS).to_pandas()
    deaths, active = live.yearly_status(ged)
    acd = load.load("ucdp_acd").filter((pl.col("year") == 2025) & pl.col("type_of_conflict").cast(pl.Int64).is_in([3, 4]))
    truth = {int(x) for s in acd["gwno_loc"].cast(str) for x in s.split(",")}
    print("extra", active - truth, "missing", truth - active)
    assert len(active ^ truth) <= 2
    cy = load.load("ucdp_cy").filter(pl.col("year") == 2025).to_pandas().set_index("country_id").sb_total_deaths_best
    gap = (deaths.reindex(cy.index).fillna(0) - cy).abs()
    assert gap.sum() / cy.sum() < 0.01
