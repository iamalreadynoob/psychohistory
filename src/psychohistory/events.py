"""Seven event types on one footing. Definitions: experiments/004-one-equation.md."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import load, panel
from .sources import ROOT

SIZES = {
    "coup": [None], "onset": [None], "breakdown": [None],
    "war": [25, 100, 1000, 10000], "violence": [25, 100, 1000],
    "displacement": [1e4, 1e5, 1e6], "economy": [5, 10, 20],
}
EVENTS = list(SIZES)
HORIZONS = [1, 2, 3, 5, 10]
EXTRA = ["violence_last", "violence_mean3", "displaced", "displaced_rise", "growth", "volatility", "worst_fall"]
FEATURES = [f for f in panel.FEATURES if f != "log_pop"] + panel.DEATHS + EXTRA
# Each event's own momentum, in the same order for all.
OWN = {
    "coup": ["coup_hl2", "coup_hl10", "coup_since"], "onset": ["conflict_hl10", "conflict_since", "conflict_region"],
    "breakdown": ["polyarchy", "polyarchy_sq", "breakdown_hl10"], "war": ["deaths_last", "deaths_mean3", "deaths_mean10"],
    "violence": ["violence_last", "violence_mean3", "deaths_last"], "displacement": ["displaced", "displaced_rise", "deaths_last"],
    "economy": ["growth", "volatility", "worst_fall"],
}


def build(live: bool = False) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Features by country-year, and yearly outcome tables (year by unit)."""
    if live:
        from . import live as lv

        df = lv.build(1)
    else:
        df = panel.build(1)[0]
    df = df.reset_index(drop=True)
    years, units = np.sort(df.time.unique()), np.sort(df.unit.unique())
    wide = lambda c: df.pivot(index="time", columns="unit", values=c).reindex(index=years, columns=units)
    code = panel.code_map()
    v = load.vdem(["country_id", "country_text_id", "year"]).to_pandas()
    iso = v[v.year >= 1946].drop_duplicates("country_id", keep="last").set_index("country_text_id").country_id

    cy = load.load("ucdp_cy")
    names = {k: next(c for c in cy.columns if c.startswith(k) and c.endswith("deaths_best") and "total" in c) for k in ("ns", "os")}
    cy = cy.select("country_id", "year", *names.values()).to_pandas()
    cy["n"] = cy[list(names.values())].sum(axis=1)
    violence = cy.assign(unit=cy.country_id.map(code)).dropna(subset=["unit"]).groupby(["year", "unit"]).n.sum().unstack().reindex(index=years, columns=units)
    if live:
        e = lv.candidate_events()
        e = e[e.type_of_violence != 1].groupby("country_id")["best"].sum()
        violence.loc[lv.YEAR] = e.groupby(e.index.map(code)).sum().reindex(units).fillna(0.0)

    u = load.load("unhcr")
    u = u.assign(unit=u.coo_iso.map(iso), n=u.refugees + u.asylum_seekers + u.idps).dropna(subset=["unit"])
    stock = u.pivot(index="year", columns="unit", values="n").reindex(index=years, columns=units)
    covered = stock.columns[stock.notna().any()]
    seen = (years >= 1993) & (years <= 2025)
    stock.loc[~seen] = np.nan
    stock.loc[seen, covered] = stock.loc[seen, covered].fillna(0.0)

    g = load.load("wb_gdp")
    g = g.assign(unit=g.iso.map(iso)).dropna(subset=["unit"])
    gdp = g.pivot(index="year", columns="unit", values="gdppc").reindex(index=years, columns=units)

    lg = np.log(gdp).shift(1)  # public through t-1, like displacement
    growth = lg.diff()
    fresh = {
        "violence_last": np.log1p(violence), "violence_mean3": np.log1p(violence.rolling(3, min_periods=1).mean()),
        "displaced": np.log1p(stock.shift(1)), "displaced_rise": np.log1p(stock.shift(1).diff().clip(lower=0)),
        "growth": growth, "volatility": growth.rolling(10, min_periods=5).std(), "worst_fall": growth.rolling(10, min_periods=5).min(),
    }
    for k, x in fresh.items():
        df[k] = x.to_numpy().reshape(-1)[np.searchsorted(years, df.time) * len(units) + np.searchsorted(units, df.unit)]
    y = {e: wide(f"y_{e}") for e in ("coup", "onset", "breakdown")} | {"war": wide("y_deaths"), "violence": violence, "stock": stock, "gdp": gdp}
    return df, y


def magnitude(y: dict, event: str, h: int) -> pd.DataFrame:
    """Outcome over t+1..t+h, NaN unless the whole window is observed by the last complete year."""
    base = {"displacement": "stock", "economy": "gdp"}.get(event, event)
    w = y[base]
    ahead = np.stack([w.shift(-k).to_numpy(float) for k in range(1, h + 1)])
    known = ~np.isnan(ahead).any(0)
    ahead = np.where(np.isnan(ahead), 0, ahead)
    if event in ("coup", "onset", "breakdown"):
        m = ahead.max(0)
    elif event in ("war", "violence"):
        m = ahead.sum(0)
    else:
        now = w.to_numpy(float)
        known &= ~np.isnan(now)
        m = ahead.max(0) - now if event == "displacement" else 100 * (1 - ahead.min(0) / now)
        m = np.maximum(m, 0)
    m = np.where(known, m, np.nan)
    m[w.index.to_numpy() + h > panel.LAST] = np.nan
    return pd.DataFrame(m, index=w.index, columns=w.columns)


def tensor(df: pd.DataFrame, y: dict) -> tuple[pd.DataFrame, dict]:
    """Existing country-years, plus {(event, h): magnitude per row, NaN if not at risk or unresolved}."""
    risk = {"onset": "at_onset", "breakdown": "at_breakdown"}
    keep = df.exists.to_numpy()
    rows = df[keep].reset_index(drop=True)
    out = {}
    for e in EVENTS:
        ok = rows[risk[e]].astype(bool).to_numpy() if e in risk else np.ones(len(rows), bool)
        for h in HORIZONS:
            m = magnitude(y, e, h)
            v = m.to_numpy()[m.index.get_indexer(rows.time), m.columns.get_indexer(rows.unit)]
            out[e, h] = np.where(ok, v, np.nan)
    return rows, out


def hit(m: np.ndarray, size) -> np.ndarray:
    return np.where(np.isnan(m), np.nan, (m > 0) if size is None else (m >= size)).astype(float)


def read() -> tuple[pd.DataFrame, dict]:
    path = ROOT / "data" / "events.pkl"
    if not path.exists():
        pd.to_pickle(tensor(*build()), path)
    return pd.read_pickle(path)


__all__ = ["EVENTS", "FEATURES", "HORIZONS", "OWN", "SIZES", "build", "hit", "magnitude", "read", "tensor"]
