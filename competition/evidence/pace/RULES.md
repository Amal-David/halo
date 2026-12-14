# Do small changes to a requirement change the answer correctly?

We froze these tasks after training. They appear separately from the 512-token headline. Each setting has 32 prompts and three inference seeds. The two variants share a signature and differ on a rule such as whether a new edit erases the redo stack. Count a pair only if both implementations pass. All 16 pairs of tasks reuse the same seeds, so only 16 different task families contribute to each paired comparison.

| Cap | Model | Tests passed out of 96 attempts | Both variants out of 48 pair attempts | Cutoffs | Completion tokens per pass |
|---|---|---:|---:|---:|---:|
| 512 | Stock | 53 | 20 | 43 | 793.6 |
| 512 | After Hours v2b | 63 | 28 | 32 | 609.2 |
| 512 | Kestrel Pace | 73 | 31 | 23 | 478.5 |
| 1536 | Stock | 93 | 45 | 2 | 609.5 |
| 1536 | After Hours v2b | 89 | 41 | 3 | 551.9 |
| 1536 | Kestrel Pace | 93 | 45 | 0 | 406.9 |

At 512 tokens Pace passed both variants more often than either reference. At 1,536 tokens Pace matched stock, with lower total generation cost per solve. The small sample and closely related tasks limit extrapolation.

[Task-level outcomes](rule-results.json) · [Frozen plan](../../../scripts/competition/pace/rule_pairs/plan.md) · [Tests and generator](../../../scripts/competition/pace/rule_pairs/make_cases.py)
