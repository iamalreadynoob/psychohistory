# 003: Live forecasts

Issued 2026-12-27 from data available that day, with the frozen models of 002 refitted on all outcomes resolved by 2025.
Code: `e003_forecast.py`. Record: `ledger/forecasts.jsonl`. Every eligible country is included, not a selection.

- `breakdown_2026` is the only set that uses a model meeting the full charter. V-Dem had not published 2026, so the
  outcome was unknown to the model, though most of 2026 had already happened. **First to resolve: spring 2027.**
- All others are marked `experimental:`. `deaths25_*` turns the deaths distribution into yes/no at 25 deaths; the distribution
  beat its baselines on the holdout but its intervals were slightly too wide at 1 and 5 years.
- 2026 conflict inputs are UCDP candidate events for January-November, `Clear` events only. On 2025 data that rule gave
  no false positives, missed 4 countries with 25+ deaths, and undercounted total deaths by 24%.
- The recorded baseline is the strongest simple model (`classic`, or `neighbours` for deaths), not a naive rate.
- Coup data ends on 29 August 2026 and comes from a mirror.
- No probability was adjusted by hand.
