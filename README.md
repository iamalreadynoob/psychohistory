# Psychohistory

An attempt to build Asimov's psychohistory for real, and to measure honestly how far it goes.

**Short answer:** the risk of some large-scale political events can be forecast with real, modest skill. Prophecy cannot.

## What held up
Rules were fixed in advance ([charter](docs/CHARTER.md)). Models were developed on outcomes up to 2018, then tested once on
2019-2025 ([full results](experiments/002-amended.md)).

| Question | Skill over the best history-only forecast | Verdict |
|---|---|---|
| Conflict deaths, 1 / 2 / 5 / 10 years | 26% / 25% / 38% / 30% | Beats history; strictly calibrated at 10 years, intervals slightly too wide at 1-5 |
| Democratic breakdown, 1 year | 14% | Passes every criterion |
| Coup, 5 years | 5% | Beats history, but probabilities are too timid |
| Conflict onset, and all other coup and breakdown horizons | -1% to 15% | Not proven |

## Asimov's axioms, tested
| Axiom | Result |
|---|---|
| Large populations are predictable | **Not confirmed.** Skill rose with scale for coups at some horizons and fell for conflict onset. Shared shocks do not average out. |
| The Plan reaches far ahead | **Partly.** Skill is often higher over 5-10 years than over 1: fragility is visible, timing is not. |
| Structure drives history | **Yes, but simply.** Five or six variables do as well as dozens, except for conflict deaths. |
| People must not know the forecast | Not testable here. |

## Live test
1,012 forecasts for 2026-2031 are in a tamper-evident [ledger](ledger/forecasts.jsonl), issued before their outcomes were published
([details](experiments/003-live-forecasts.md)). The first resolve in spring 2027.

These are probabilities from public data for research. They are not advice, and a high number is not a prediction that something will happen.

## Use
```
uv sync
uv run psy fetch     # download and pin the data
uv run psy check     # parse and report coverage
uv run psy ledger    # verify the forecast chain and score it
uv run pytest -q
```

Data sources and licences: [docs/DATA.md](docs/DATA.md).
