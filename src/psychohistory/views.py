"""Archived ViEWS country-month forecasts: the strongest public opponent for conflict."""
from __future__ import annotations

import httpx
import pandas as pd

from .sources import RAW

API = "https://api.viewsforecasting.org"


def runs() -> list[str]:
    """Live monthly runs, oldest first."""
    r = httpx.get(API, follow_redirects=True, timeout=60)
    r.raise_for_status()
    return sorted(x for x in r.json()["runs"] if x.startswith("fatalities") and x.endswith("_t01"))


def forecast(run: str, variable: str = "main_dich") -> pd.DataFrame:
    """All country-months of one run, cached. main_dich is a probability of conflict deaths."""
    cache = RAW / f"views_{run}_{variable}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    url, rows = f"{API}/{run}/cm/sb/{variable}?pagesize=1000", []
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        while url:
            r = c.get(url)
            r.raise_for_status()
            page = r.json()
            rows += page["data"]
            url = page["next_page"]
    if len(rows) != page["row_count"]:
        raise RuntimeError(f"{run}: got {len(rows)} of {page['row_count']} rows")
    df = pd.DataFrame(rows)
    df.to_parquet(cache)
    return df
