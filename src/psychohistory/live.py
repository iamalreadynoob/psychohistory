"""Provisional 2026 values from UCDP candidate events, so forecasts can start from the present."""
from __future__ import annotations

import pandas as pd
import polars as pl

from . import load, panel

YEAR = 2026
CANDIDATES = ["ucdp_candidate_q3", "ucdp_candidate_oct", "ucdp_candidate_nov"]  # oldest release first
COLS = ["id", "type_of_violence", "code_status", "conflict_new_id", "country_id", "gwnoa", "gwnob", "best"]


def candidate_events() -> pd.DataFrame:
    """2026 events, newest release per event, checked events only."""
    d = pl.concat([load.load(n).select(COLS).with_columns(pl.lit(i).alias("rel")) for i, n in enumerate(CANDIDATES)], how="vertical_relaxed")
    d = d.sort("rel").unique("id", keep="last", maintain_order=True).to_pandas()
    return d[d.code_status == "Clear"]


def yearly_status(events: pd.DataFrame) -> tuple[pd.Series, set[int]]:
    """State-based deaths by country code, and codes with an intrastate conflict of 25+ deaths."""
    sb = events[events.type_of_violence == 1]
    deaths = sb.groupby("country_id")["best"].sum()
    acd = load.load("ucdp_acd").select("conflict_id", "year", pl.col("gwno_loc").cast(str)).sort("year").to_pandas()
    place = acd.drop_duplicates("conflict_id", keep="last").set_index("conflict_id").gwno_loc
    intra = sb[sb.gwnob.isna() | (sb.gwnob.astype(str) == "")]
    total = intra.groupby("conflict_new_id")["best"].sum()
    active = set()
    for cid in total[total >= 25].index:
        code = place.get(cid)
        if code is None:
            own = intra.loc[intra.conflict_new_id == cid, "gwnoa"].dropna()
            if own.empty:
                continue  # an unverified event with no government side assigned
            code = str(own.iloc[0])
        active |= {int(float(x)) for x in code.split(",")}
    return deaths, active


def build(vdem_lag: int = 1) -> pd.DataFrame:
    """The panel with a provisional row of deaths and conflict for 2026. Outcomes for 2026 stay unresolved."""
    deaths, active = yearly_status(candidate_events())
    real = panel.raw_tables

    def patched():
        t, years, units, names, region, un = real()
        code = panel.code_map()
        t["conflict"].loc[YEAR] = [float(u in {code.get(c) for c in active}) for u in units]
        t["deaths"].loc[YEAR] = deaths.groupby(deaths.index.map(code)).sum().reindex(units).fillna(0.0)
        return t, years, units, names, region, un

    panel.raw_tables = patched
    try:
        return panel.build(vdem_lag)[0]
    finally:
        panel.raw_tables = real
