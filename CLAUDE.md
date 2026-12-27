# Psychohistory

Goal: calibrated probability forecasts of large-scale social events that beat simple baselines on
data the model never saw. Read `docs/CHARTER.md` before any modelling work.

## Rules
- Develop only on `vault.dev_view(...)`. Raw loaders return all years, so apply it before looking at any outcome.
- `vault.open_vault` is one use per experiment. Never open it to tune, debug or explore.
- All out-of-sample numbers come from `backtest.rolling`. Never use random train/test splits.
- Always report skill against the best baseline, with its interval. AUC or accuracy alone is not evidence.
- Lag features by `Source.lag_months`: use what was public at the forecast date.
- Log every experiment in `experiments/`, including failures. State how many variants were tried.
- `ledger/*.jsonl` is append-only and only written through the Python API.
- No forecasts about named private individuals. Country-level or larger only.

## State
- The 2019-2025 holdout was opened for experiments 002 and 004 and is now **spent** for all seven event types. No later model can claim it as unseen; only new outcomes count.
- Next resolution: `breakdown_2026`, once V-Dem v17 is out (spring 2027). Use the `issue-forecast` skill.
- `panel.read(1)` is the December forecast date, `panel.read(0)` the March one. `live.build` adds provisional 2026 values.

- The unified model is `seldon.py` + `mule.py`, asked through `ask.py`. `tests/test_frozen.py` ties it to the tested forecasts: if it fails, the live model is untested.
- Do not trust a library warning that a parameter has no effect. Check that outputs are identical.

## Commands
- `uv run psy fetch | check | train | ask | ledger`
- `uv run pytest -q` and `uv run ruff check src tests`

The machine has 13 GB RAM and no GPU. Select columns early; V-Dem and GED are the large files.
