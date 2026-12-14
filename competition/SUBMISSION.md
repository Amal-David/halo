# Kestrel Pace

Track `ft-inkling` · Model `thinkingmachines/Inkling-2-Mini` · Branch `ft-inkling-pace`

Team lead: @Amal-David

## Approach

We continued Team After Hours' public v2b with attention-only LoRA. For each selected training prompt we kept the shortest complete answer that passed execution or exact-answer checks. We included code reading and follow-up edits, retained the native reasoning format and verified both target spans. The [recipe and credits](../scripts/competition/pace/README.md) identify every stage.

## Result

At a 512-token limit, mean pass rate across five families rose from 58.99% for stock to 67.28% for v2b and 71.76% for Pace. Our contribution is the last 4.48 percentage points. Most additional passes came from avoiding cutoffs. The [full comparison](evidence/pace/RESULTS.md) reports longer budgets, losses, a reference failure and uncertainty. We trained once and measured three sampling seeds. A [fresh repeat](evidence/pace/REHEARSAL.md) preserved the ordering. Short Python tasks do not establish repository-scale performance.

## Reproduction

Run the same command for each snapshot, with the paths described in the README.

```bash
bash scripts/competition/pace/score_model.sh "$MODEL_DIR" "$EVALPLUS_DIR" "$OUTPUT_DIR"
```

[Writeup](https://huggingface.co/spaces/amal-david/kestrel-pace-halo) · [Model](https://huggingface.co/amal-david/kestrel-pace) · [Dataset](https://huggingface.co/datasets/amal-david/kestrel-pace-data) · [X post](https://x.com/Cyrka_ai/status/2132337393999253542)

## Platforms used

Modal supplied one H200 for Halo training, one B200 per evaluation arm, isolated CPU grading and checkpoint storage.

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
