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

