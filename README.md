# Psychohistory

An attempt to build Asimov's psychohistory for real, and to measure honestly how far it goes.

**Short answer:** the risk of some large-scale political events can be forecast with real, modest skill. Prophecy cannot.

## Ask it something
```
psy ask coup Niger --within 5
psy ask displacement Sudan --within 2 --at-least 500000
psy ask economy world --at-least 5 --countries 30
```
Events: `coup`, `onset` (new civil conflict), `breakdown` (of democracy), `war` and `violence` (deaths), `displacement` (people), `economy` (% fall in
GDP per person). Places: a country, a region or `world`. Windows: 1 to 10 years. Each country answer gives a probability, how it compares with other countries,
what happened after similar past forecasts, and a reliability grade. Do not use answers graded WEAK.

## The equation
```
P(event e affects at least n within h years) = 1 - exp(-L)

L = C_e * h^g * Pop^p * M^k * n^-a * exp(w_e . s(x)) * Mule
```
| Term | Meaning |
|---|---|
| `s(x)` | five fragility scores, shared by every event, from about 50 facts on politics, economy, demography and past events |
| `M` | momentum: the event's own recent history |
| `Pop^p` | population. p is about 0.5 for communal violence, 0.35 for war, 0.3 for new conflicts, 0.25 for displacement, and 0 for coups and economic collapse |
| `n^-a` | size: larger events are rarer |
| `Mule` | a random shock shared by many countries, which widens world totals |

The parts are known mathematics. Forecasts average this equation with one tree model over the same inputs, because the pair predicts better than either.

**On unseen years (2019-2025):** it clearly beats base rates and each country's own history, and is about level with 80 separate specialist
models. It knows *which* countries are at risk far better than *when*. It has almost no skill for economic collapse. In 2020, 76 economies
fell by 5% or more; it had said 0 to 14. Full results and red-team corrections: [experiment 004](experiments/004-one-equation.md).

## The first test: separate models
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
| Large populations are predictable | **Not confirmed.** Skill rose with scale for coups at some horizons and fell for conflict onset. Shared shocks do not average out. A version counting people was withdrawn: the test could not tell. |
| The Mule | **Real and partly measurable.** Ranges with a shared shock covered 96% of event-years against 73% without, but 2020 still broke them. |
| The Plan reaches far ahead | **Partly.** Skill is often higher over 5-10 years than over 1: fragility is visible, timing is not. |
| Structure drives history | **Yes, but simply.** Five or six variables do as well as dozens, except for conflict deaths. |
| People must not know the forecast | Not testable here. |

## Live test
LEDGERCOUNT forecasts for 2026-2031 are in a tamper-evident [ledger](ledger/forecasts.jsonl), issued before their outcomes were published
(sets [003](experiments/003-live-forecasts.md) and [004](experiments/004-one-equation.md)). The first resolve in spring 2027.

These are probabilities from public data for research. They are not advice, and a high number is not a prediction that something will happen.

## Use
```
uv sync
uv run psy fetch     # download and pin the data
uv run psy check     # parse and report coverage
uv run psy train     # fit the unified model (minutes; needs the experiment 004 forecasts, see below)
uv run psy ledger    # verify the forecast chain and score it
uv run pytest -q
```

`psy train` reads past forecasts made by `experiments/e004.py dev main climatology,unit_rate,specialist,eq_k5_r0.01,trees` and the same with `vault`.

Data sources and licences: [docs/DATA.md](docs/DATA.md).
