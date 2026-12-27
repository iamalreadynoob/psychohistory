"""Raw readers: one tidy frame per source, no feature engineering."""
from __future__ import annotations

import json
import zipfile
from io import BytesIO

import pandas as pd
import polars as pl

from .sources import RAW, SOURCES


def _path(name):
    return RAW / SOURCES[name].file


def _zip_csv(name) -> pl.DataFrame:
    with zipfile.ZipFile(_path(name)) as z:
        member = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        # Scan every row for types: multi-country codes such as "2;200;900" appear late in GED.
        return pl.read_csv(BytesIO(z.read(member)), infer_schema_length=None)


def _csv(name) -> pl.DataFrame:
    return pl.read_csv(_path(name), infer_schema_length=None)


def _cow(name) -> pl.DataFrame:
    """COW files use bare CR line endings and Latin-1; without this they parse as zero rows."""
    text = _path(name).read_bytes().decode("latin-1").replace("\r\n", "\n").replace("\r", "\n")
    return pl.read_csv(BytesIO(text.encode()), infer_schema_length=None)


def _rdata(name) -> pd.DataFrame:
    import pyreadr

    return next(iter(pyreadr.read_r(str(_path(name))).values()))


def vdem(columns: list[str] | None = None) -> pl.DataFrame:
    """V-Dem through a parquet cache, so later reads load only the columns asked for."""
    cache = _path("vdem").with_suffix(".parquet")
    if not cache.exists():
        part = cache.with_suffix(".part")
        _rdata("vdem").to_parquet(part)
        part.rename(cache)
    return pl.read_parquet(cache, columns=columns)


def unhcr() -> pd.DataFrame:
    d = json.loads(_path("unhcr").read_text())
    if d["maxPages"] != 1:
        raise ValueError("UNHCR file is only the first page")
    d = pd.DataFrame(d["items"])[["year", "coo_iso", "coo_name", "refugees", "asylum_seekers", "idps"]]
    num = ["refugees", "asylum_seekers", "idps"]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce").fillna(0)
    return d


def wb_gdp() -> pd.DataFrame:
    head, items = json.loads(_path("wb_gdp").read_text())
    if head["pages"] != 1:
        raise ValueError("World Bank file is only the first page")
    d = pd.DataFrame({"iso": x["countryiso3code"], "year": int(x["date"]), "gdppc": x["value"]} for x in items)
    return d.dropna()


READERS = {
    "unhcr": unhcr,
    "wb_gdp": wb_gdp,
    "ucdp_ged": lambda: _zip_csv("ucdp_ged"),
    "ucdp_acd": lambda: _zip_csv("ucdp_acd"),
    "ucdp_cy": lambda: _zip_csv("ucdp_cy"),
    "ucdp_candidate_q3": lambda: _csv("ucdp_candidate_q3"),
    "ucdp_candidate_oct": lambda: _csv("ucdp_candidate_oct"),
    "ucdp_candidate_nov": lambda: _csv("ucdp_candidate_nov"),
    "vdem": vdem,
    "ert": lambda: _rdata("ert"),
    "coups": lambda: _csv("coups"),
    "maddison": lambda: pd.read_excel(_path("maddison"), sheet_name="Full data"),
    "wpp": lambda: _csv("wpp"),
    "cow_inter": lambda: _cow("cow_inter"),
    "cow_intra": lambda: _cow("cow_intra"),
}


def load(name):
    return READERS[name]()
