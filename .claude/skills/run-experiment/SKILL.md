---
name: run-experiment
description: Run a psychohistory modelling experiment from written plan to verdict. Use for any claim that something predicts something, including quick ideas.
argument-hint: "[hypothesis]"
---
1. **Plan first.** Create `experiments/NNN-name.md` with the hypothesis, mechanism, target definition, features with lags, horizons, models, metric, and what result would refute it. Commit it before fitting, if commits are authorised.
2. **Restrict.** Apply `vault.dev_view(df, horizon)`. Run `backtest.audit` on the features.
3. **Baselines.** Score Climatology, UnitClimatology and Logistic. The best one is the opponent.
4. **Model.** Use `backtest.rolling` with the same origins as the baselines.
5. **Measure.** `metrics.skill` clustered by country and by year, plus the reliability table.
6. **Attack.** Hand positive results to the `red-team` agent if delegation is authorised; otherwise run its checklist yourself.
7. **Record.** Append results, number of variants tried, and verdict to the same file. Do not rewrite the plan; note deviations.

Open the vault only for a model that survived step 6, after freezing it in a commit. Whatever comes out is the result.
