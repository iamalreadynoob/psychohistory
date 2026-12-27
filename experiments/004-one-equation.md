# 004: One equation for all events

Status: PLAN, written before fitting. Results go below the line at the end.

## Question
Can a single model take (event type, country or region, horizon h, size n) and return a usable probability, without
losing accuracy against models built for each question separately?

## The equation
    P(event e affects at least n within h years) = 1 - exp(-L)
    ln L = a_e + w_e.s(x) + k_e.m_e + g_e(x) ln h + p_e ln Pop - alpha_e ln n - beta_e softplus(ln n - c_e) + u

- `s(x)`: K shared fragility scores, the same for every event type. This is what makes it one model.
- `m_e`: momentum, the event's own recent history. `g_e(x) > 0`: how risk accumulates with time.
- `Pop`: population as an explicit parameter with its own exponent per event.
- `alpha_e, beta_e >= 0`: bigger outcomes are never more likely than smaller ones. Longer windows are never less likely.
- `u`: the Mule. A shock shared by all countries (and one by region) in a period, with spread estimated from past years. It has
  mean-one effect, so it does not move single-country probabilities much, but widens the range of world and regional totals.

None of the parts is new mathematics (proportional hazards, power-law sizes, shared factors, frailty). What is tested is the combination.

## Events, forecast on 31 December of t
| Event | At risk | Outcome over t+1..t+h | Sizes n |
|---|---|---|---|
| coup | all | any attempt | whole population |
| onset | no intrastate conflict in t, t-1 | intrastate conflict, 25+ deaths a year | whole population |
| breakdown | democracy in t-1 | below democracy in any year (can include one under way in t) | whole population |
| war | all | total state-based deaths | 25, 100, 1,000, 10,000 |
| violence | all | total non-state and one-sided deaths | 25, 100, 1,000 |
| displacement | all, from 1994 | highest rise in refugees + asylum seekers + IDPs from the country, over the level in t | 10k, 100k, 1M |
| economy | all | deepest fall in GDP per person below its level in t | 5%, 10%, 20% |

Horizons 1, 2, 3, 5, 10. That is 16 event-sizes by 5 horizons = 80 cells.
Known flaw: UNHCR's IDP counts begin when it starts operating in a country, which can look like a sudden rise.
Features add lagged displacement (t-1), GDP growth and volatility (t-1), and other violence (t) to those of 002.

## Models
Equation (linear s), neural equation (s is a small network), one stacked LightGBM with monotone constraints, and averages of these.
Opponents: climatology per cell, shrunk country rate per cell, and **specialists**: a separate small logit for every cell using
the classic variables plus that event's own momentum.

## Measure
Relative skill = 1 - Brier / climatology Brier, averaged over cells so rare large events count as much as common ones.
Intervals by bootstrap over countries and over years. Cells need 10 past events in training and 5 in the test.

## Claims
1. The unified model beats climatology and country rates.
2. It is not worse than the specialists by more than 2 points of relative skill (lower bound).
3. Its probabilities are usable: in each forecast band, observed frequency is close to the forecast; slope interval contains 1.
4. With the Mule term, 90% ranges for yearly world counts cover 80-97% of years; without it they cover less.
5. Population: exponents p_e with intervals. Asimov's rule, now with people: the relative error for groups of countries falls as
   Pop^-b; b = 0.5 means people act independently, b = 0 means size does not help.

## Data split
Development: outcomes to 2018, origins from 2000. All choices are made there.
2019-2025 is **spent** for coup, onset, breakdown and war (experiment 002), so results there are supporting evidence only.
It is **unseen** in this project for violence, displacement and economy, which are reported separately. I know that a pandemic
hit the economy in 2020, and the design of the Mule term may reflect that. One opening, logged.
## FROZEN CHOICES (made on development data, before opening the holdout)
- **Primary ("seldon")**: mean logit of the equation (5 shared factors, ridge 0.01) and the stacked trees. The equation alone is reported too.
- Dropped: the neural equation, which did not beat the plain one (33.4 against 33.8 on tuning years).
- Tried: 13 factor/ridge settings, 2 neural settings, 1 tree setting, 3 further averages.
- Deviation: a cell also needs events in at least 5 countries. One of 80 cells (war, 10,000+ deaths, 1 year) had 4, and made the
  country bootstrap meaningless. Without the rule the by-country interval against specialists is [-6.5, 5.1].
- Deviation: the population exponent was first coded as positive only; it is now free.
- Mule spreads are fitted on development forecasts at h = 1.

Development results: relative skill 34.7 (equation 33.1, specialists 31.0, country rates 16.4); seldon minus specialists 3.7,
[2.5, 5.2] by country and [2.8, 4.7] by year. Slopes miss 1 for economy (0.73), displacement (0.87), onset (1.35) and war (1.13), so
claim 3 is expected to hold for the pooled bands but not for every event.

---

# RESULTS (holdout opened once, 2026-12-27, frozen commit 0ef8fd5)

Tables: `docs/results/004-*.txt`. Red-team scripts: `redteam-004/`. The verdicts below include the red team's corrections.

| Claim | Verdict | Evidence, outcomes 2019-2025 |
|---|---|---|
| 1. Beats climatology and country rates | **Holds** | relative skill 36.9 [32.1, 40.5]; +15.9 over country rates |
| 2. Not worse than 80 specialists by 2+ points | **Holds as registered, but weak** | +1.0 [-0.2, 2.0] by country, [-0.4, 1.7] by year. With origins from 2018 only: +0.1 [-1.3, 1.3] and [-2.9, 1.3], which breaks the margin by year |
| 3. Probabilities are usable | **Partly** | Bands are close but too low in the middle (said 14%, happened 19%; said 42%, happened 51%). Slope contains 1 for 4 of 7 events; fails for economy, onset, war |
| 4. Mule | **Holds, with a caveat** | 90% ranges cover 96% of event-years, 73% without. Nearly all the gain is displacement and economy, and for displacement it covers a forecast that was too low every year |
| 5a. Population exponents | **Hold, as conditional effects** | see below |
| 5b. Asimov's rule in people | **Withdrawn** | see below |

## What the equation is worth
The equation alone was slightly *worse* than the specialists (-1.4 [-2.9, -0.3]); the trees carry the forecast. A neural version did
not help. The equation's value is that it can be read, and that it answers any window and size on one scale.

## Where the skill comes from
Shuffling outcomes within each country on 2019-2025 leaves almost all the skill. So the model mostly knows **which** countries are at risk,
and hardly **when**. Economic collapse has almost no skill (2.0).

## Population
Development fit, risk multiplied by Pop^p, given everything else in the model (90% interval over resampled countries):
violence 0.49 [0.40, 0.64], war 0.35 [0.27, 0.52], onset 0.30 [0.21, 0.50], displacement 0.25 [0.19, 0.43], breakdown 0.15 [-0.05, 0.39],
coup -0.06 [-0.14, 0.03], economy -0.06 [-0.15, 0.04]. Dropping China and India changes little. Without the past-event variables, which already
carry population, the exponents are larger: violence 0.81, war 0.63, displacement 0.52. All are below 1. Sizes are absolute counts, so part of
this is arithmetic: a bigger country reaches 25 deaths more easily.

**Withdrawn:** I measured relative error falling as Pop^-0.1 and compared it with 0.5. The red team simulated fully independent countries and
got about 0.1 too, because a few giants dominate any group. The test cannot tell the two apart. Counting countries equally does show
dependence: independence gives 0.50, observed is about 0.35 on development data and 0.17-0.22 on 2019-2025, although forecast bias explains part of it.

## Other flaws found
- 40% of holdout forecasts have windows that start before 2018 and so overlap development outcomes.
- Half of the one-year breakdowns were already under way in t. Without them that skill falls from 23.8 to 14.7.
- 6-25% of displacement events exist only because UNHCR began reporting IDPs there.
- I briefly removed a model setting after the holdout, believing a library warning that it had no effect. It did. The red team caught it, the
  tested version is restored, and `tests/test_frozen.py` now guards it.

## Live
`e004_issue.py` puts every eligible country for 2027 in the ledger, with the specialists as baseline and one world range per event to test the Mule.
