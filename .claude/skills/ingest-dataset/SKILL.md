---
name: ingest-dataset
description: Add or update a dataset in the psychohistory project with pinning, licence, lag and coverage checks. Use whenever a new data source is needed or an existing one has a new release.
argument-hint: "[source name or URL]"
---
1. Find the publisher's own download and codebook. Use a mirror only if there is no usable original, and say so.
2. Record the licence and required citation in `docs/DATA.md`.
3. Add a `Source` in `src/psychohistory/sources.py`. Set `lag_months` from the real release schedule, not a guess.
4. Add a reader in `load.py`. Readers parse; they do not engineer features.
5. Run `uv run psy fetch NAME` and `uv run psy check NAME`.
6. Compare three known facts with the codebook or literature (row count, a famous event, a known zero).
7. If a pinned hash changed, diff old and new before re-pinning, and list the past results affected.
