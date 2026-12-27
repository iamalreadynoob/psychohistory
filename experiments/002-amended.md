# 002: Amended hazards test

Status: PLAN, frozen before the holdout is opened. It replaces 001 as the confirmatory test because the
red team showed that 001's baselines were too weak (scripts and logs: `redteam-001/`). All choices
below were made on outcomes up to 2018.

## What development data showed about 001
- The primary beat the registered baselines in all 16 cells, and placebos behaved. No look-ahead was found.
- A 5-6 variable logit from the literature matched it for conflict onset and long-horizon breakdown.
- Simple rules using recent death counts beat it for deaths at 1-2 years.
- 51 of the 103 breakdowns at h=1 were already under way at the forecast date.

## Changes
1. **Breakdown** is now forecast in March of t+1, when V-Dem for t is public, for countries that are democracies in t.
   Nothing is under way by construction. The old version is still reported as `breakdown_dec`, outside the tests.
2. **More opponents**: `classic`, `poly`, `hist_poly`, `logit_h100`; for deaths `last_change` and `neighbours`.
3. **Primary, yes/no**: mean logit of classic, logit_hs (alpha 100) and boost, recalibrated on resolved forecasts for h <= 2 only.
4. **Primary, deaths**: half the draws from a forest that sees recent death counts, half from `neighbours`.
5. Recency half-life 15 years.

Variants tried on development data: 2 half-lives; 2 yes/no ensembles; recalibration on or off; alpha 10 or 100;
3 deaths models; about 12 further baselines per yes/no target and 4 or more for deaths by the red team.

## Claims
- **A, predictability**: the primary beats the best *history-only* baseline (climatology, unit rate, history logits;
  for deaths: pooled, own, mixed).
- **B, complexity**: the primary beats the best of *all* simple models. Expected to fail for onset and
  breakdown, and to hold for deaths; borderline for coup.

Opponents are the best on development data. Pass: intervals by country and by year both above zero, and Holm-adjusted
p < 0.05 over 16 tests per claim. Calibration as in the charter. For deaths the plain 90% coverage exceeds 95% on
development data because most outcomes are exactly zero; it is reported against the charter band, where it is expected to
fail, together with randomised-PIT coverage, which handles ties.

- **C, scale**: against the unit rate, skill at k=150 exceeds skill at k=1 for coup, and is below it for onset (h = 1, 2, 5).
  Breakdown had no clear direction on development data, so none is predicted. Seven years give weak power, so this is a check of direction.
- **D, ViEWS**: compare December forecasts of 2021-2024 for the next year's state-based deaths: AUC for 25+ deaths, and
  absolute error of log deaths. Our model uses final UCDP data for the origin year, while ViEWS had provisional data, so this favours us slightly.
  No pass mark; the result is reported either way.

## What is decided by failure
Claim A failing for a target means "not predictable by this method". No second opening.

---

