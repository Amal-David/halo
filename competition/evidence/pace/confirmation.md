# Matched replication

The main profile compares settings at greedy pass@1 and retains its original decision rule. Different reasoning settings and different budgets do not count as independent repeats.

For a secondary fixed-budget result, measure all 1,455 requests together. Run three paired, non-greedy generations per task, each scored separately. Use seeds 37, 43 and 71, temperature 0.2, top-p 0.95, minimum reasoning effort, at most 512 completion tokens including reasoning. This tests transfer between the short and longer limits at a previously unused cap. Stock Inkling 2 Mini, the public v2b parent and the single new checkpoint run in the same Modal application on separate single B200 workers with identical input hashes. The parent is the attribution baseline. No more training or checkpoint selection.

Report the five-family mean pass percentage, each family, all seeds, cutoff counts, pooled tokens per solve and paired uncertainty clustered over tasks. Separately break out program generation, output prediction, exact revisions and paired edit checks. Evaluate empty submissions and cutoffs as failures even if a prefix is executable. This is repeated inference, with only one training seed. It cannot demonstrate training stability or a rank on an official leaderboard.
