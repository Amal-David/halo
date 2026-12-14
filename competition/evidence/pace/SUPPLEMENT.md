# Supplementary comparison with the earlier Kestrel

We added the prior private Kestrel checkpoint after scoring the frozen comparison. The separate run used the same pinned B200 inference runtime, task order, prompts, checker, token budget and three sampling seeds. The main plan, decision checks and original three model measurements are unchanged. This comparison is exploratory.

| 512-token test | Prior Kestrel | Pace | Change in points |
|---|---:|---:|---:|
| HumanEval+ | 69.11% | 74.80% | +5.69 |
| MBPP | 45.75% | 43.04% | -2.71 |
| CRUXEval-O | 76.04% | 87.12% | +11.08 |
| Revision | 89.58% | 93.75% | +4.17 |
| Fresh | 64.34% | 60.08% | -4.26 |
| Equal-family mean | 68.96% | 71.76% | +2.79 |

The 95% task-bootstrap interval for Pace minus prior Kestrel is +0.70 to +4.94 points. Earlier Kestrel spent 293.9 completion tokens per solved attempt. Pace spent 354.6, or 20.6% more. Each total includes unsuccessful generations.

The independent grader agreed on all 13,095 primary verdicts. The earlier Kestrel passed MBPP/123 on each seed originally and failed that task on each seed in the full replay. Its mean was 68.96% originally and 68.91% on replay. With identical tests and limits, all three passed again when checked alone in both images. The slower isolated checks took up to 3.96 seconds of wall time. This suggests sensitivity to the four-second CPU limit, but the original failure signal was not retained. The strict supplementary replay check therefore remains unresolved. We keep the original, higher comparator score. Neither score changes the ordering.

The extended evidence files contain the original comparison and the supplementary control. Count repeated rows once.
