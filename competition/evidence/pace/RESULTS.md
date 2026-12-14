# Kestrel Pace results

We trained one new checkpoint from [After Hours v2b](https://huggingface.co/ayushchinmay/inkling2-v2b-merged/tree/60602732b5d15853abe7fcfda589a5fcb03a3183). The relevant question is how much the new update adds over that starting point. The original stock model provides a second reference. The five-family average gives the same weight to each family. All attempts, including empty answers and cutoffs, enter the denominators.

## One 512-token budget

The three paired sampling seeds gave the following results. The profile is the mean of the five pass percentages. A pass means an extracted function passed its applicable tests, a literal had the right type and value, or a revision matched its target. The 95% intervals resample tasks within families 5,000 times, keep the seeds of each task together, and preserve both sides of an edit pair. There was one training run.

| Family | Stock | v2b | Pace | Pace minus v2b | 95% interval, points |
|---|---:|---:|---:|---:|---:|
| HumanEval+ | 57.32% | 66.46% | 74.80% | +8.33 | +4.07 to +12.60 |
| MBPP test subset | 32.77% | 39.40% | 43.04% | +3.64 | +1.68 to +5.70 |
| CRUXEval output | 79.62% | 85.12% | 87.12% | +2.00 | +1.00 to +3.04 |
| Revision | 79.86% | 89.58% | 93.75% | +4.17 | −1.39 to +10.42 |
| Fresh | 45.35% | 55.81% | 60.08% | +4.26 | −0.39 to +9.30 |
| **Equal-family mean** | **58.99%** | **67.28%** | **71.76%** | **+4.48** | **+2.70 to +6.32** |

The individual seed means for Pace were 71.63%, 70.83% and 72.81%. Its parent scored 67.18%, 68.26% and 66.39%. Pace improved 14 of the 15 family-by-seed comparisons and tied one. The two smallest families have intervals spanning zero. Percentages and changes are displayed to two decimals and computed independently from the unrounded counts. These are internal study scores.

| Work performed across all three seeds | Stock | v2b | Pace |
|---|---:|---:|---:|
| Passes in 4,365 attempts | 2,776 | 3,065 | 3,210 |
| Limit reached | 1,314 | 929 | 713 |
| All completion tokens | 1,476,561 | 1,276,425 | 1,138,380 |
| Completion tokens per pass | 531.9 | 416.5 | 354.6 |
| Both changes passed out of 36 paired edits | 18 | 25 | 27 |

**Why the score moved.** Pace solved 257 attempts missed by v2b and lost 112 of its passes. A previous cutoff accounts for 216 wins. In the reverse direction 75 losses were new cutoffs. On the 3,329 attempts where both finished, Pace gained 41 passes and lost 37. The clearest evidence is a model that completes more correct work under a fixed generation budget. The data do not establish a general improvement when both models can finish. The two-turn tasks supply a previous answer, so this study cannot establish repository-scale autonomy.

## Across token limits

The greedy study includes 4,644 attempts per model at native efforts 0.0 and 0.9. We average settings within family. The means were 58.90% for stock, 63.01% for v2b, 65.02% for the earlier Kestrel and 67.17% for Pace. Pace beat v2b in 17 of 22 comparisons, tied four and lost one. The loss was HumanEval+ with a 2,048-token cap at effort 0.0, where it passed 145 problems to v2b's 146. Stock passed 147.

Pace met nine of ten predeclared checks. Earlier Kestrel was stronger on the separate 86-task set across the four settings, 50.87% versus 47.67%. The difference was concentrated at 256 tokens. At 1,024 tokens Pace scored 65.70% against earlier Kestrel's 60.47%. The earlier checkpoint also spent 385.8 tokens per solve across the full study compared with 486.6 for Pace. In exchange, Pace recovered program-reading performance to 92.88% from 83.31%, and improved the two-effort 2,048-token HumanEval+ mean to 87.50% from 75.61%.

## What could change the conclusion

- The supplied reference for HumanEval/32 failed an extended check. All 164 items remain in the headline. Dropping the item leaves 368/489 for Pace and 327/489 for v2b across the three seeds.
- Two edit pairs, tide and meter, allow alternative readings. Removing both pairs in a sensitivity check gives 145/246 for Pace and 137/246 for v2b at 512 tokens. Neither the prompts nor the primary scores were revised.
- The training source includes 64 MBPP+ task IDs. We excluded MBPP+ entirely and used disjoint subsets of the original MBPP test and validation splits. The 86-task set was frozen before training. The older test suites informed the intervention and are development comparisons.
- The 13-word overlap checks do not rule out shared algorithms, paraphrases or pretraining contamination. The published v2b parent and repeated sampling influence attribution. These trials cannot separate effects of learning rate, replay, masking and selection.
- Greedy runs can vary between accelerator allocations. In the four reused suites, the pass/fail verdict changed on 177 of 4,300 attempts for stock, 185 for v2b and 169 for the earlier Kestrel compared with the previous study. The headline uses a common rerun of the new study and gives each model the same prompts.
