# Charter: what would count as inventing psychohistory

## The claim
Not "predict history". The claim is: for some class of large-scale events there is a measurable
horizon within which probabilities are calibrated and beat simple baselines, and we can say where
that horizon ends. Asimov's axioms become hypotheses that can fail.

| Asimov | Testable version | Fails if |
|---|---|---|
| Large populations are predictable | Skill rises as units are aggregated (country, region, world) | Skill is flat or falls with aggregation |
| The Plan reaches far ahead | Skill decays with horizon at a rate we can estimate | Skill is gone after one year |
| The Mule | Shocks are heavy-tailed; intervals still cover them at the stated rate | Coverage breaks in shock years |
| Seldon crises | Structural stress raises hazard before events, beyond recent history | Stress adds nothing to a history-only model |
| People must not know | Forecasts can change outcomes | Not testable here; stated as a limit |

## Targets
Yes/no per country at horizons of 1, 2, 5 and 10 years: coup attempt, civil conflict onset,
democratic breakdown. Plus the distribution of conflict deaths. Exact definitions are frozen in the
first experiment file, before any model is fitted.

## Pass criteria, fixed in advance
1. Skill: Brier skill against the *best* baseline has a 95% interval above zero, clustered by
   country and, separately, by year.
2. Calibration: the 95% interval of the calibration slope contains 1, and 90% intervals for deaths
   cover 85-95% of outcomes.
3. Both hold on the vault, in a single opening.
4. Where the targets match, compare with ViEWS' archived live forecasts and report the result either way.
5. A target that fails is reported as unpredictable by this method. It is not dropped.

Correct for the number of targets and horizons tested (Holm).

## Data split
- Development: outcomes resolved by the end of 2018.
- Vault: outcomes resolving 2019-2025. One opening per experiment.
- Live: forecasts in the ledger, issued before the outcome exists.

Long horizons have few independent periods: at 10 years the vault holds overlapping windows, not
separate tests. Those results are exploratory unless the intervals say otherwise.

## Known threats
- The AI choosing the models already knows history up to 2026. The vault is clean for the
  algorithm but not for its designer. Only the live ledger is fully clean.
- V-Dem scores for past years were coded later, by experts who may have known what happened next.
- Country-years are correlated, so effective sample size is far below the row count.
- Events are rare. A model that always says "no" looks accurate, which is why accuracy is banned.
- UCDP candidate data for 2026 is provisional and will be revised.
