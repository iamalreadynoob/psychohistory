"""Country-year panel with as-of features. Definitions: experiments/001-hazards-and-scale.md."""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from . import load
from .sources import ROOT

FIRST, LAST = 1946, 2025  # last complete outcome year
VDEM = {
    "v2x_polyarchy": "polyarchy", "v2x_corr": "corruption", "v2x_jucon": "judicial", "v2xcl_rol": "rule_of_law",
    "v2pepwrsoc": "social_power", "v2svstterr": "territory", "v2x_ex_military": "military", "v2cagenmob": "mobilisation",
    "v2cacamps": "polarisation", "v2x_neopat": "neopatrimonial", "v2csreprss": "repression",
}
WPP = {"IMR": "log_imr", "TPopulation1July": "log_pop", "PopDensity": "log_density", "MedianAgePop": "median_age", "PopGrowthRate": "pop_growth"}
STRUCTURE = [*VDEM.values(), "polyarchy_sq", "polyarchy_d5", "polarisation_d5", "log_gdppc", "gdp_growth5", *WPP.values()]
KINDS = ("coup", "conflict", "breakdown")
HISTORY = [f"{k}_{s}" for k in KINDS for s in ("hl2", "hl10", "since", "region", "world")] + ["conflict_now", "log_age", "log_dem_years"]
FEATURES = HISTORY + STRUCTURE
DEATHS = ["deaths_last", "deaths_mean3", "deaths_mean10"]


def _wide(long: pd.DataFrame, value: str, years, units) -> pd.DataFrame:
    return long.pivot(index="year", columns="unit", values=value).reindex(index=years, columns=units)


def _decay(x: np.ndarray, half_life: float) -> np.ndarray:
    out, state, k = np.zeros_like(x), np.zeros(x.shape[1]), 0.5 ** (1 / half_life)
    for i, row in enumerate(x):
        state = state * k + row
        out[i] = state
    return out


def _since(x: np.ndarray, cap=50) -> np.ndarray:
    out, n = np.zeros_like(x), np.full(x.shape[1], float(cap))
    for i, row in enumerate(x):
        n = np.where(row > 0, 0, np.minimum(n + 1, cap))
        out[i] = np.log1p(n)
    return out


def code_map() -> dict[int, int]:
    """COW or Gleditsch-Ward code to V-Dem country_id."""
    v = load.vdem(["country_id", "COWcode", "year"]).filter(pl.col("year") >= FIRST - 10).to_pandas()
    ids = v.dropna(subset=["COWcode"]).groupby("COWcode")["country_id"].agg(lambda s: sorted({int(x) for x in s}))
    ids = ids[ids.index > 0]
    if (bad := ids[ids.map(len) > 1]).size:
        raise ValueError(f"one code, several countries: {bad.to_dict()}")
    code = {int(k): x[0] for k, x in ids.items()}
    code[340] = code[345]  # UCDP uses 340 for Serbia after 2006
    return code


def raw_tables():
    """Wide year-by-unit tables from the raw sources, plus a report of codes that did not match."""
    v = load.vdem(["country_id", "country_name", "country_text_id", "COWcode", "year", "v2svindep", "v2x_regime", "e_regionpol_6C", *VDEM])
    v = v.filter(pl.col("year") >= FIRST - 10).to_pandas().astype({"year": int, "country_id": int}).rename(columns={"country_id": "unit"})
    code = code_map()
    v = v[v.v2svindep == 1]
    units = np.sort(v.unit.unique())
    years = np.arange(FIRST - 10, LAST + 2)
    t = {c: _wide(v, c, years, units) for c in ["v2svindep", "v2x_regime", *VDEM]}

    def events(df, codecol):
        df = df.assign(unit=df[codecol].map(code))
        return df[df.unit.isin(units)], sorted(df.loc[~df.unit.isin(units), codecol].unique().tolist())

    unmatched = {}
    c, unmatched["coups"] = events(load.load("coups").to_pandas(), "cow_code")
    a = load.load("ucdp_acd").filter(pl.col("type_of_conflict").cast(pl.Int64).is_in([3, 4])).select("year", pl.col("gwno_loc").cast(str).str.split(",")).explode("gwno_loc")
    a = a.with_columns(pl.col("gwno_loc").str.strip_chars().cast(pl.Int64)).to_pandas()
    a, unmatched["conflict"] = events(a, "gwno_loc")
    d, unmatched["deaths"] = events(load.load("ucdp_cy").select("country_id", "year", "sb_total_deaths_best").to_pandas(), "country_id")
    count = lambda e: e.groupby(["year", "unit"]).size().unstack().reindex(index=years, columns=units).fillna(0.0)
    t["coup"], t["conflict"] = count(c), (count(a) > 0).astype(float)
    t["deaths"] = d.groupby(["year", "unit"])["sb_total_deaths_best"].sum().unstack().reindex(index=years, columns=units)

    iso = v.drop_duplicates("unit", keep="last").set_index("country_text_id")["unit"]
    w = load.load("wpp").filter(pl.col("LocTypeName") == "Country/Area").select("ISO3_code", "Time", *WPP).to_pandas()
    w = w.assign(unit=w.ISO3_code.map(iso), year=w.Time).dropna(subset=["unit"])
    for col in WPP:
        t[col] = _wide(w, col, years, units).astype(float)
    m = load.load("maddison")
    m = m.assign(unit=m.countrycode.map(iso)).dropna(subset=["unit"])
    t["gdppc"] = _wide(m, "gdppc", years, units).astype(float)
    names = v.drop_duplicates("unit", keep="last").set_index("unit")["country_name"]
    region = v.drop_duplicates("unit", keep="last").set_index("unit")["e_regionpol_6C"].reindex(units)
    return t, years, units, names, region, unmatched


def build(vdem_lag: int = 1) -> tuple[pd.DataFrame, dict]:
    """vdem_lag=1: forecast on 31 December of t. vdem_lag=0: forecast in March of t+1, when V-Dem for t is out."""
    L = vdem_lag
    t, years, units, names, region, unmatched = raw_tables()
    indep = t["v2svindep"].eq(1)
    indep.loc[LAST + 1] = indep.loc[LAST]  # V-Dem has no row for the current year yet
    regime = t["v2x_regime"]
    dem = regime.ge(2) & regime.notna()
    fall = (dem.shift(1, fill_value=False) & regime.lt(2)).astype(float)
    f = {}
    # Events known through t; breakdowns come from V-Dem and are known through t-L.
    for kind, x in (("coup", t["coup"]), ("conflict", t["conflict"]), ("breakdown", fall.shift(L).fillna(0))):
        a = x.to_numpy(float)
        live = indep.to_numpy() | (a > 0)
        f[f"{kind}_hl2"], f[f"{kind}_hl10"], f[f"{kind}_since"] = _decay(a, 2), _decay(a, 10), _since(a)
        any_, n = (a > 0).astype(float), live.astype(float)
        f[f"{kind}_world"] = np.repeat((_decay(any_.sum(1, keepdims=True), 2) / _decay(n.sum(1, keepdims=True), 2).clip(1)), len(units), 1)
        reg = np.zeros_like(a)
        for r in region.unique():
            idx = (region == r).to_numpy()
            others = any_[:, idx].sum(1, keepdims=True) - any_[:, idx]
            size = n[:, idx].sum(1, keepdims=True) - n[:, idx]
            reg[:, idx] = _decay(others, 2) / _decay(size, 2).clip(1)
        f[f"{kind}_region"] = reg
    f["conflict_now"] = t["conflict"].to_numpy()
    f["log_age"] = np.log1p(indep.cumsum().to_numpy())
    run = np.zeros(len(units))
    dem_years = np.zeros(indep.shape)
    for i, row in enumerate(dem.shift(L, fill_value=False).to_numpy()):
        run = np.where(row, run + 1, 0)
        dem_years[i] = np.log1p(run)
    f["log_dem_years"] = dem_years
    # V-Dem is public through t-L.
    s = {new: t[old].shift(L) for old, new in VDEM.items()}
    f |= s
    f["polyarchy_sq"] = (s["polyarchy"] - 0.5) ** 2
    f["polyarchy_d5"], f["polarisation_d5"] = s["polyarchy"] - s["polyarchy"].shift(5), s["polarisation"] - s["polarisation"].shift(5)
    # Demography and GDP through t-2; GDP carried forward up to three more years.
    gdp = np.log(t["gdppc"]).shift(2)
    f["log_gdppc"] = gdp.ffill(limit=3)
    f["gdp_growth5"] = (gdp - gdp.shift(5)).ffill(limit=3)
    for col, new in WPP.items():
        x = t[col].shift(2)
        f[new] = np.log(x.clip(lower=1e-3)) if new.startswith("log_") else x
    # Conflict deaths, from 1989 only; earlier values stay missing.
    dead = t["deaths"]
    f["deaths_last"] = np.log1p(dead)
    f["deaths_mean3"], f["deaths_mean10"] = (np.log1p(dead.rolling(k, min_periods=1).mean()) for k in (3, 10))
    # Risk sets and yearly outcomes.
    active = t["conflict"].gt(0)
    f["at_onset"] = ~active & ~active.shift(1, fill_value=False)
    f["at_breakdown"] = dem.shift(L, fill_value=False)
    f["at_coup"] = f["at_deaths"] = indep
    f["y_coup"] = t["coup"].gt(0).astype(float).where(np.repeat((years <= LAST)[:, None], len(units), 1))
    f["y_onset"] = active.astype(float).where(np.repeat((years <= LAST)[:, None], len(units), 1))
    f["y_breakdown"] = regime.lt(2).astype(float).where(regime.notna())
    f["y_deaths"] = t["deaths"]
    out = pd.DataFrame({k: np.asarray(x).reshape(-1) for k, x in f.items()})
    out.insert(0, "time", np.repeat(years, len(units)))
    out.insert(0, "unit", np.tile(units, len(years)))
    out.insert(2, "name", out.unit.map(names))
    out.insert(3, "region", out.unit.map(region))
    out["exists"] = indep.to_numpy().reshape(-1)
    return out[out.time >= FIRST - 1].reset_index(drop=True), unmatched


def target(df: pd.DataFrame, name: str, h: int) -> pd.DataFrame:
    """Rows at risk with the outcome over t+1..t+h in column `y` (NaN if not fully observed)."""
    w = df.pivot(index="time", columns="unit", values=f"y_{name}")
    ahead = np.stack([w.shift(-k).to_numpy() for k in range(1, h + 1)])
    complete = ~np.isnan(ahead).any(0)
    if name == "deaths":
        y = np.where(complete, np.log1p(np.nansum(ahead, 0)), np.nan)
    else:
        hit = np.nansum(ahead, 0) > 0
        y = np.where(hit | complete, hit.astype(float), np.nan)
        # An event that has already happened does not make an unfinished window resolvable.
        y[w.index.to_numpy() + h > LAST] = np.nan
    long = pd.DataFrame(y, index=w.index, columns=w.columns).stack(future_stack=True).rename("y").reset_index()
    out = df.merge(long, on=["time", "unit"], how="left")
    return out[out.exists & out[f"at_{name}"].astype(bool)].drop(columns=[c for c in out if c.startswith(("y_", "at_"))]).reset_index(drop=True)


def read(vdem_lag: int = 1) -> pd.DataFrame:
    path = ROOT / "data" / f"panel_lag{vdem_lag}.parquet"
    if not path.exists():
        build(vdem_lag)[0].to_parquet(path)
    return pd.read_parquet(path)
