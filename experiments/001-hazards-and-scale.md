# 001: Hazards, horizon and scale

Status: PLAN. Written before any model was fitted. Results go below the line at the end; the plan
is not edited afterwards, and deviations are listed there.

## Unit and forecast date
Country-year, V-Dem countries that are independent. A forecast at `t` is made on 31 December of `t`
with what was public then: coups and conflict status through `t` (both are tracked within weeks),
V-Dem through `t-1`, demography and GDP through `t-2`.

Known gaps: Dominica, Grenada, Brunei, Hyderabad and microstates outside V-Dem are excluded.

## Targets, for h = 1, 2, 5, 10
| Name | At risk at t | Outcome in t+1..t+h |
|---|---|---|
| `coup` | all | at least one coup attempt, successful or failed (Powell-Thyne) |
| `onset` | no intrastate conflict in t or t-1 | at least one year with intrastate conflict, 25+ battle deaths (UCDP/PRIO types 3, 4) |
| `breakdown` | V-Dem Regimes of the World said democracy (2 or 3) in t-1 | below 2 in at least one year |
| `deaths` | all, from 1989 | log(1 + total state-based deaths over the window), full distribution (UCDP) |

`breakdown` can include a breakdown during `t` that V-Dem has not published yet. That is the real
position of a forecaster, but it makes the target slightly easier than "future only".

## Features
- **History (H):** decayed counts of the country's own coups, conflict years and breakdowns, time since the
  last one, current conflict, regional and global recent rates, years of independence, years as a democracy.
- **Structure (S):** electoral democracy (level, square, 5-year change), corruption, judicial constraints, rule of
  law, exclusion by social group, territorial control, military basis of power, mobilisation, polarisation (level and
  5-year change), neopatrimonialism, repression, GDP per head (level and 5-year growth), infant mortality,
  population, density, median age, population growth.

Mechanism: opportunity (weak territorial control, military basis of power), motive (exclusion, stagnation,
polarisation), and contagion and habit (own and regional history). Partial democracies are expected to be riskiest.

## Models
- Baselines: Climatology, UnitClimatology, Logistic on H.
- Candidates: Logistic on H+S; LightGBM on H+S; the mean of the logits of those two and Logistic-H (**ensemble, primary**).
- Deaths: baselines are pooled past values, the country's own last 5 windows, and a mixture of both. Candidate is a
  random forest that returns the outcomes in its leaves as draws.
- The only choice made on development data is recency weighting (none, or a 15-year half-life), one choice
  shared by all targets, for candidates and baselines alike.

## Tests
Origins: from 1970 (deaths: from 2000) until t+h = 2018 for development; t+h = 2019..2025 for the vault.
1. **Skill**: Brier (deaths: CRPS) skill of the primary against the best baseline. The best baseline is picked on
   development data and also reported against the best one in the vault. Bootstrap by country and by year; both must exclude zero.
2. **Calibration**: slope of the outcome on the forecast logit, bootstrap by country, interval contains 1.
3. **Structure**: Logistic-H+S against Logistic-H.
4. **Horizon**: skill against UnitClimatology for h = 1..15.
5. **Scale**: sum forecasts and outcomes over random groups of k countries, k = 1..all. Skill(k) = 1 - MSE(model) / MSE(UnitClimatology).
   If errors were independent across countries, the error variance of a sum grows like k. A shared shock adds a term in k².
   Fit var(k) = a·k + b·k². The Mule term b says how much of the error never averages out.
6. Holm correction over the 12 yes/no tests plus 4 for deaths.

## What would refute the idea
Skill intervals include zero for most targets, or structure adds nothing over history, or skill falls with scale.

With 7 vault years, the by-year interval rests on 7 clusters and is probably too narrow. For h = 5 and 10 the
vault windows overlap, so those results are exploratory whatever the interval says.

---

