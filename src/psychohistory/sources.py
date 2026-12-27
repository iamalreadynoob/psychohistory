"""Dataset registry. Every raw file is pinned by sha256 in manifest.json."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "manifest.json"
UCDP = "https://ucdp.uu.se/downloads"
VDEM = "https://raw.githubusercontent.com/vdeminstitute"
COW = "https://correlatesofwar.org/wp-content/uploads"


@dataclass(frozen=True)
class Source:
    url: str
    file: str
    what: str
    # Months after the end of a period before its data is public. Used for as-of features.
    lag_months: int


SOURCES: dict[str, Source] = {
    "ucdp_ged": Source(f"{UCDP}/ged/ged261-csv.zip", "ged261.zip", "conflict events 1989-2025", 6),
    "ucdp_acd": Source(f"{UCDP}/ucdpprio/ucdp-prio-acd-261-csv.zip", "acd261.zip", "armed conflicts 1946-2025", 6),
    "ucdp_cy": Source(f"{UCDP}/organizedviolencecy/organizedviolencecy-261-csv.zip", "cy261.zip", "violence, country-year", 6),
    "ucdp_candidate_q3": Source(f"{UCDP}/candidateged/GEDEvent_v26_01_26_09.csv", "cand_26_01_09.csv", "provisional events Jan-Sep 2026", 1),
    "ucdp_candidate_oct": Source(f"{UCDP}/candidateged/GEDEvent_v26_0_10.csv", "cand_26_10.csv", "provisional events, release 26.0.10", 1),
    "ucdp_candidate_nov": Source(f"{UCDP}/candidateged/GEDEvent_v26_0_11.csv", "cand_26_11.csv", "provisional events, release 26.0.11", 1),
    "vdem": Source(f"{VDEM}/vdemdata/master/data/vdem.RData", "vdem.RData", "V-Dem v16 political institutions", 3),
    "ert": Source(f"{VDEM}/ERT/master/data/episodes.rda", "ert.rda", "regime transformation episodes", 3),
    "coups": Source("https://datahub.io/core/coups/_r/-/data/coups.csv", "coups.csv", "Powell-Thyne coups 1950-2026 (mirror)", 1),
    "maddison": Source("https://dataverse.nl/api/access/datafile/421302", "maddison2023.xlsx", "GDP per capita and population, long run", 24),
    "wpp": Source("https://population.un.org/wpp/assets/Excel%20Files/1_Indicator%20(Standard)/CSV_FILES/WPP2024_Demographic_Indicators_Medium.csv.gz", "wpp2024.csv.gz", "UN demography 1950-2100", 24),
    "unhcr": Source("https://api.unhcr.org/population/v1/population/?limit=10000&yearFrom=1951&yearTo=2025&coo_all=true", "unhcr.json", "displaced people by origin 1951-2025", 6),
    "wb_gdp": Source("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.KD?format=json&per_page=20000", "wb_gdp.json", "GDP per person, constant US$ 1960-2025", 6),
    "cow_inter": Source(f"{COW}/Inter-StateWarData_v4.0.csv", "cow_inter.csv", "interstate wars 1816-2007", 24),
    "cow_intra": Source(f"{COW}/Intra-StateWarData_v4.1.csv", "cow_intra.csv", "civil wars 1816-2007", 24),
}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _get(name: str) -> tuple[str, dict]:
    src, dest = SOURCES[name], RAW / SOURCES[name].file
    if not dest.exists():
        part = dest.with_name(dest.name + ".part")
        with httpx.stream("GET", src.url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with part.open("wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        part.rename(dest)
    return name, {"url": src.url, "file": src.file, "sha256": sha256(dest), "bytes": dest.stat().st_size}


def fetch(names: list[str] | None = None) -> dict:
    """Download missing files in parallel; fail if a pinned file has changed."""
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(_get, names or list(SOURCES)))
    for name, info in results:
        old = manifest.get(name)
        if old and old["sha256"] != info["sha256"]:
            raise RuntimeError(f"{name}: content differs from the pinned version; review before re-pinning")
        manifest[name] = old or {**info, "retrieved": date.today().isoformat()}
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
