---
name: run-experiment
description: Run a psychohistory modelling experiment from written plan to verdict. Use for any claim that something predicts something, including quick ideas.
argument-hint: "[hypothesis]"
---
1. **Plan first.** Create `experiments/NNN-name.md` with the hypothesis, mechanism, target definition, features with lags, horizons, models, metric, and what result would refute it. Commit it before fitting, if commits are authorised.
2. **Restrict.** Apply `vault.dev_view(df, horizon)`. Run `backtest.audit` on the features.
3. **Baselines.** Score Climatology, UnitClimatology and Logistic. Then add the strongest simple models you can: a 5-6 variable logit from the literature, the single most obvious variable, and for counts the last value plus past changes. The best of all of them is the opponent. In experiment 001 the first three alone were too weak and made a tie look like a win.
4. **Model.** Use `backtest.rolling` with the same origins as the baselines.
5. **Measure.** `metrics.skill` clustered by country and by year, plus the reliability table.
6. **Attack.** Hand positive results to the `red-team` agent if delegation is authorised; otherwise run its checklist yourself.
7. **Record.** Recompute the headline number from raw files with separate code. Append results, number of variants tried, and verdict to the same file. Do not rewrite the plan; note deviations.

Open the vault only for a model that survived step 6, after freezing it in a commit. Whatever comes out is the result.
