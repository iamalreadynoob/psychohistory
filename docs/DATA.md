# Data

Raw files live in `data/raw` (not in git) and are pinned by hash in `manifest.json`.
Licences marked "confirm" must be checked at the source before redistributing anything.

| Source | Coverage | Licence | Watch out for |
|---|---|---|---|
| UCDP GED, ACD, country-year 26.1 | 1989-2025 (ACD from 1946) | CC BY 4.0 | `gwnoa` can list several countries |
| UCDP Candidate 2026 | Jan-Nov 2026 | CC BY 4.0 | Provisional. Monthly releases also carry earlier months: deduplicate by `id`, newest release wins |
| V-Dem v16 | 1789-2025 | confirm | Past years were coded later (hindsight risk) |
| ERT episodes | 1900-2025 | confirm | An episode's end is only known afterwards |
| Powell-Thyne coups | 1950 to Aug 2026 | none stated by the source | Fetched from a mirror; original is jonathanmpowell.com |
| Maddison 2023 | year 1-2022 | confirm | Sparse and interpolated before about 1820 |
| UN WPP 2024 | 1950-2100 | confirm | Values from 2024 on are projections; past values are revised estimates |
| Correlates of War 4.x | 1816-2007 | confirm | Stops in 2007; bare CR line endings; -8 and -9 are missing codes |
| UNHCR population API | 1951-2025, usable by origin from 1993 | confirm | IDPs appear when UNHCR starts operating, which can look like a sudden rise |
| World Bank GDP per person | 1960-2025 | confirm | No recent figures for Syria, Yemen, South Sudan and others in collapse |
| ViEWS live forecasts | runs from Dec 2021 | confirm | Opponent, not a feature. Confirm the event threshold behind `main_dich` |

Not used: Seshat (API works; too coarse for yearly targets, a candidate for long-run tests),
GDELT (reporting volume drifts over time), Harvard Dataverse (blocks automated download).
