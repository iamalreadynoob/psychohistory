---
name: issue-forecast
description: Issue, resolve or score real forecasts in the psychohistory ledger. Use when making a prediction about the future or when a past one comes due.
argument-hint: "[issue | resolve | score]"
---
**Issue**
1. Use only a model that passed the vault. Otherwise put `experimental:` at the start of the model name.
2. Write a question a stranger could resolve: the event, place, dates, data source and version rule.
3. Give the baseline probability next to the model's. Do not adjust the model's number by hand.
4. Call `ledger.issue(...)`. For a batch, issue all countries, not only the interesting ones.

**Resolve**: apply the criterion literally, using the named source, and give the evidence URL to `ledger.resolve(...)`.

**Score**: run `uv run psy ledger`. With fewer than about 50 resolved forecasts, say the score is mostly noise.

The ledger cannot be edited. A commit pushed to a public host gives outside proof of the date, but push only if the user asks.
