# Kestrel Pace

The checkpoint starts from Team After Hours’ v2b, a public derivative of thinkingmachines/Inkling-2-Mini. The added work uses one epoch of attention-only supervised training on 320 checked native answers. Each selected answer was the shortest verified attempt for that request. The mix contains 192 implementations, 80 predictions of a function's return value and 48 follow-up revisions. Each half uses a different native effort label. A teacher-only instruction encourages concise solutions. The model receives ordinary user prompts at evaluation time.

## Measure one model

On an isolated GPU host with Docker, set MODEL_DIR to a local directory containing an unmodified model snapshot. Set EVALPLUS_DIR to a clean [EvalPlus checkout](https://github.com/evalplus/evalplus/tree/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e) at that revision, and OUTPUT_DIR to a new scratch path outside the repository. Run from the Halo checkout.

```bash
bash scripts/competition/pace/score_model.sh "$MODEL_DIR" "$EVALPLUS_DIR" "$OUTPUT_DIR"
```

The command uses a pinned public vLLM image, mounted inputs and no network inside either container. The grading process receives no model mount. Run it separately on stock, v2b, and the candidate, using a different output directory each time. Generation uses one B200 per model. The original runs used Modal, an equivalent vLLM Python worker and a separate network-disabled grading image with Python 3.12, NumPy 1.26.4, psutil 6.1.1 and the pinned EvalPlus checker. A second CPU run used the exact public vLLM image, Python 3.14.10, NumPy 2.4.6 and psutil 7.2.2. It reproduced all 4,365 Pace verdicts. The combined Docker wrapper still needs a clean GPU-host test.

The 512-token evaluation scores each of three sampling seeds independently. Each seed uses all 1,455 tasks, effort 0.0, temperature 0.2 and top-p 0.95. The score is the average pass percentage over the five task families, then over seeds. The broad evaluation separately uses greedy pass@1 at 256, 1,024 and 2,048 tokens as specified in the experiment plan. No budget or effort counts as a replicate.

- HumanEval+ uses 164 complete-function prompts with the original and additional EvalPlus inputs. The reference for HumanEval/32 failed the additional check. A second calculation excludes that item.
- MBPP uses 357 filtered test problems with supplied and challenge assertions. A training ID check excludes MBPP+ from our scoring entirely.
- CRUXEval-O uses 800 Python calls, requiring the literal value and top-level type. This uses a custom prompt.
- Revisions cover 48 exact text and JSON follow-ups. Fresh tasks include 62 separate MBPP validation requests and 24 edits in 12 pairs. Both alternate edits must pass for a pair to count in the paired analysis.
- Malformed answers, empty replies and cutoffs fail. Count all generated tokens, including unsuccessful attempts and reasoning, when computing tokens per solve.

## Reproduce training

Use the public Halo 1.3.1 Hopper image at Halo competition revision f46dfdbb0bd1217101ed308fd449485d0602d01e. Mount the exact v2b snapshot and training JSONL separately. The training script checks the recorded data digest and writes the adapter and merged model to a new scratch directory. The measured training was one H200. Do not mount credentials.

```bash
bash scripts/competition/pace/train.sh "$V2B_DIR" "$TRAIN_JSONL" "$OUTPUT_DIR"
```

The measured Modal entry point is in the training/pace directory. The static selection, replay, teacher prompts, generation and verification scripts preserve the one-checkpoint experiment. The generation workflow requires an independent private Modal workspace and compute. The teacher uses three samples per request. Hardware-dependent sampling can give a different accepted pool, so exact training reproduction requires the frozen JSONL. Check the exact training file against the manifest before training.

## Credit and source versions

- [Thinking Machines Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9), Apache-2.0.
- Team After Hours, [v2b checkpoint](https://huggingface.co/ayushchinmay/inkling2-v2b-merged/tree/60602732b5d15853abe7fcfda589a5fcb03a3183) and [public training rows](https://huggingface.co/datasets/ayushchinmay/inkling2-v2b-sft-data/tree/9b58b1f0ec700521b43db4fe7d007ae3bd49ee00), Apache-2.0. All gains before v2b belong to the parent work. We changed attention weights through an additional supervised update.
- Austin et al., [Mostly Basic Python Problems](https://huggingface.co/datasets/google-research-datasets/mbpp/tree/4bb6404fdc6cacfda99d4ac4205087b89d32030c), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adapted requests, Python signatures, verification examples, calls and filtered evaluation subsets.
- [CRUXEval](https://huggingface.co/datasets/cruxeval-org/cruxeval/tree/b96af0450242eb4da433032b90998f25588a5d0f) and [HumanEval+ v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) for independent evaluation. The inference worker reads only the prompt file.


## Independent tests of changed rules

The supplementary suite in `rule_pairs` contains 16 paired requirements. We wrote each pair so that one rule changes while the function name and the rest of the request stay fixed. The 35 inputs per task include empty lists, repeated operations and ordering cases. Both programs must pass all checks for a pair to pass. The primary score was frozen first. The [supplement](../../../competition/evidence/pace/RULES.md) describes the additional results.

The exercise takes inspiration from the public trace-invariant, executable-configuration and short-output studies linked in the manifest. The tasks and tests are original. No source from the competing studies is included. For claimant-level context, the published v2b update belongs to Team After Hours. We report our incremental gain over its merged weights separately from the stock comparison.

## Data generation

The scripts under `training` are the study pipeline, including preparation of the original prompt panels. The primary recipe uses `training/pace/prepare.py`, `teacher.py`, `choose.py`, `check_targets.py` and `train.py` in that order. Use a new Modal volume for generation. The teacher receives only prompts. The verifier compares completed answers with the isolated tests and the final training file is joined by candidate ID. The included original manifests preserve the selection. Exact reproduction uses the published frozen file because resampling may differ.

Use `python3 competition/evidence/pace/verify_counts.py` from the checkout to check checksums and recompute reported counts without evaluating a model. The trained weights were merged in Halo. The extra stored attention matrices check compares the stored tensors against the independent round-to-nearest-even reconstruction. Reused data and weights remain subject to their respective notices.


## Timing and repeat

Read the [generation and grading receipt](../../../competition/evidence/pace/REHEARSAL.md) for both stage times, transport retries, and the scope of the fresh evaluation.
