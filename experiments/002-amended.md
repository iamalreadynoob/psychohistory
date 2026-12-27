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

# RESULTS (holdout opened once, 2026-12-27, frozen commit 7273cf3)

Outcomes 2019-2025. Full tables: `docs/results/002-*.txt`. Headline numbers were recomputed from the raw files with
separate code (`e002_verify.py`): same skill, no outcome mismatches.

## Claim A: better than history alone
Pass needs both intervals above zero and Holm p < 0.05.

| Target | 1 year | 2 years | 5 years | 10 years |
|---|---|---|---|---|
| coup | 0.5% no | 1.3% no | **5.4% pass** (p 0.041) | 6.6% no |
| onset | -0.1% no | -1.5% no | 3.2% no | 10.6% no (p 0.064) |
| breakdown | **13.8% pass** (p 0.007) | 14.7% no (p 0.054) | 8.5% no | 13.0% no |
| deaths | **25.8% pass** | **24.6% pass** | **38.1% pass** | **30.0% pass** |

6 of 16 pass. Against a constant world base rate the improvement is positive in all 16 cells (3-27% for yes/no, 54-77% for deaths).

## Calibration
- breakdown: slope interval contains 1 at every horizon. **breakdown h=1 meets the full charter.**
- coup and onset: slopes above 1 except coup h=10, so forecasts were too timid. **coup h=5 passes on skill but fails calibration**
  (1.69 [1.19, 2.34]).
- deaths: plain coverage of 90% intervals was 0.967, 0.957, 0.953, 0.939. Only **h=10 meets the full charter**; the others
  are above the 95% limit, as predicted. Tie-corrected coverage was 0.898-0.914 at every horizon.
- Breakdowns were more common than forecast at long range (18.5% against 11.1% at 10 years): the recent wave of autocratisation.

## Claim B: better than the best simple model
Passes for deaths at 2, 5 and 10 years (3.8%, 6.2%, 9.3%). Fails everywhere else, and for coup the 6-variable model was
*better* at every horizon. Complexity does not help for yes/no political events.

## Claim C: scale
Predicted direction seen in 4 of 6 cells: coup at h=2, 5 rose with scale and h=1 did not; onset at h=1, 2 fell and h=5 did not.
Most intervals are very wide. **Not confirmed.** "Larger populations are more predictable" is not a general law here.

## Claim D: ViEWS, 2022-2025
AUC for 25+ deaths: ours 0.983, ViEWS 0.975, difference [0.000, 0.019]. Ranking by last year's deaths alone gives 0.974.
Call it a tie: our inputs were final data and theirs provisional. Error of log deaths was 0.349 against 0.764, but that metric
favours our medians over their means, so it is not evidence of superiority.

## Deviation after opening
The scale table first used groups of 150, more than the number of democracies, which extrapolates the formula and gave
impossible values above 100%. `scale.law` now rejects this and the largest group is every country at risk. No conclusion changed.
