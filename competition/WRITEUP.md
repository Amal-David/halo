# Faster packed training data for Inkling 2

Thinking Machines optimization track (`opt-inkling`), category `data-processing`. Model: `thinkingmachines/Inkling-2-Small`. Inkling 2 Mini shares this tokenizer. Proposed public branch: `opt-inkling-grouped`.

The offline raw-text bake reads compatible Parquet columns into Arrow and encodes ordered chunks on multiple CPU threads. Each worker encodes and packs an independent group of up to 1,000 documents. Empty and null text are removed before grouping. For short pieces the encoder stores each merge rank with its resulting token ID. The C packer uses binary search to find the tightest fit, inserts equal capacities in arrival order, and writes the packed tokens and boundaries directly into Arrow buffers. On long documents the encoder finishes the piece containing the last retained token, then discards the suffix. It reads EOS from each supported checkpoint’s configuration.

**27.838× full bake throughput** on 100,000 FineWeb-Edu documents in a clean checkout of `be4eb9ef`, from 3,535.7 to 98,425.2 input rows/s. Median process time fell from 47.2 to 20.3 seconds. All three cold repeats per side passed the input and output checks.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPUs and the public Halo 1.3.1 image. Separate fresh-tree measurements downloaded the public inputs and reproduced the same batch digest. [Reference report](evidence/inkling-pipeline/grouped/report.txt) · [Clean reproduction](evidence/inkling-pipeline/grouped/reproduction.json)

## Attribution and scope

The Parquet reader adapts published work by Himanshu748 and Raunak2007. The accompanying notices and manifest identify their revisions. The C encoder uses Thinking Machines' public vocabulary and merge ranks. The measured gain covers preprocessing. The one-point SFT screen showed no step-time gain.

Team lead: @Amal-David

## Where the time went

The previous clean version spent about 2.5 seconds packing in one launch. Keeping the Arrow table in memory removed an intermediate disk write. For each document, a binary search finds the smallest available space that fits it. A queue chooses the first bin at that capacity, preserving TRL's ordering for ties. The scratch dataset fingerprint includes the source identity, tokenizer, EOS, packing version, sequence length and group size. The independent reference digests still cover every packed token and boundary.

| Change | Stock rows/s | Candidate rows/s | Gain | Launch to exit |
|---|---:|---:|---:|---:|
| Shared Arrow table | 3,599.8 | 36,995.9 | 10.277× | 47.4 → 22.1 s |
| Sorted capacities and FIFO queues | 3,617.6 | 56,306.3 | 15.565× | 47.4 → 20.6 s |
| Input-derived fingerprint | 3,611.9 | 74,460.2 | 20.615× | 48.3 → 21.1 s |
| Per-group encoding and packing | 3,597.4 | 85,178.9 | 23.678× | 47.3 → 20.6 s |
| Filter empty text before grouping | 3,449.7 | 81,234.8 | 23.548× | 52.5 → 22.2 s |

Each row had its own stock comparison. The previous pipeline measured [7.554× from a clean checkout](evidence/inkling-pipeline/final-reproduction/report.txt) and [8.178× during development](evidence/inkling-pipeline/combined/report.txt). The ordered version was selected for its handling of missing and empty text. Those rows previously sent the entire split through the slower route.

## Earlier independent workloads

On a second set of SciPy and SymPy files the ordered version ran 1.62× faster than the previous pipeline, with all 7,271,800 tokens and sequence boundaries preserved. The separate panel with null, empty, whitespace, Unicode and special-token controls ran 9.44× faster and matched all 6,941,568 tokens. Each comparison used two cold runs per side on four CPU workers. These are engineering checks on sample files from the Halo image. [Source versions and timings](evidence/inkling-pipeline/packing-trials/ordered/clean-code.json) · [Mixed panel](evidence/inkling-pipeline/packing-trials/ordered/paired-transfer.json)

The reference workload uses FineWeb-Edu sample-10BT at 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 and Inkling-2-Small at 885d78bfca61a7e9a498e33cfa7ad35850533b8c. The fast path requires a compatible local tokenizer, a bounded memory budget, and single-process scratch preparation. An earlier Mini LoRA preview at 1,024 tokens was within noise. End-to-end rollout and weight sync remain unmeasured. [SFT preview](evidence/inkling-pipeline/sft.json) · [CPU adapter preparation](evidence/inkling-pipeline/components.json)

## Direct comparisons and limits

In a separate paired comparison, the input-derived fingerprint version ran 2.778× faster than the previous verified pipeline. The comparison of fused and separate packing measured 51,177 versus 66,711 rows/s and fell within the kit's noise margin. The independent stock comparisons above used different hosts. Their ratios cannot be multiplied. [Direct comparison](evidence/inkling-pipeline/packing-trials/fused/versus-fingerprint.json)

The mixed-input panel includes deliberately empty and null documents. Early filtering avoids a slower fallback on these rows, which explains the larger improvement on this panel. Fully empty splits still use the original rejection path. The measurements cover preprocessing and saving the artifact. They exclude downstream training.

Compiler trials using link-time optimization alone and with loop unrolling took longer on the same encoded workload. This implementation keeps the earlier compiler settings. [Trial timings](evidence/inkling-pipeline/packing-trials/ordered/compiler.json)

## Document limits and Mini Base

The previous clean version measured 23.548×. [Previous result](evidence/inkling-pipeline/shared-packing/report.txt)

The prefix experiment measured 23.999× against stock. A separate CPU-only comparison with the previous pipeline scored 1.000× after the kit’s noise adjustment. [Stock comparison](evidence/inkling-pipeline/mini-base/prefix/report.txt) · [Paired comparison](evidence/inkling-pipeline/mini-base/prefix/paired.json)

With Mini Base, the four-CPU custom bake took 9.361 and 9.021 seconds for stock and 0.283 and 0.269 seconds for this variant. Both sides produced identical token and sequence-length digests. [Transfer](evidence/inkling-pipeline/mini-base/prefix/base-transfer.json)

The ranks experiment measured 23.951× against stock. A separate CPU-only comparison with the previous pipeline scored 1.000× after the kit’s noise adjustment. [Stock comparison](evidence/inkling-pipeline/grouped/report.txt) · [Paired comparison](evidence/inkling-pipeline/mini-base/ranks/paired.json)

With Mini Base, the four-CPU custom bake took 11.364 and 11.357 seconds for stock and 0.267 and 0.282 seconds for this variant. Both sides produced identical token and sequence-length digests. [Transfer](evidence/inkling-pipeline/mini-base/ranks/base-transfer.json)

The separate workload uses the tokenizer files from thinkingmachines/Inkling-2-Mini-Base at b733a3f3232b24bf3f8015d80ca16705d972d40a, 973 SciPy and SymPy files, and seven controls. These runs measure raw-text preparation only.

### Transfer at a shorter sequence length

We took the first 1,024 records from the first training shard of each of the German, Hindi and Spanish editions of Wikimedia Wikipedia (20231101, revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa) and added seven controls. On four CPUs with a 1,024-token limit, Halo took 26.16 seconds in one stock run. The prior pipeline took 1.373 and 1.338 seconds. The cutoff alone took 0.422 and 0.412 seconds, and the combined version took 0.403 and 0.383 seconds. Each run produced the same 2,520,105 tokens and sequence lengths. This workload rewards early truncation more than the official 4,096-token row. [Source revisions, controls and results](evidence/inkling-pipeline/mini-base/transfer.json)

### Selection

The two clean 16-CPU comparisons produced similar ratios against their own stock baselines. Both initial three-repeat comparisons with the previous pipeline fell within the reference noise margin. The combined version includes Mini Base support and had the lowest paired time on the shorter multilingual workload. The official row measures Inkling 2 Small's tokenizer, shared by Mini. The Base transfer runs use the Base checkpoint's own end-of-text token and measure preprocessing alone.

### Previous pipeline confirmation

On a single H200 host the earlier build (`ae831449`) reached 78,369.9 rows/s and the previous build (`a5fe7265`) reached 91,575.1 rows/s. Halo scored the difference at 1.168× after noise adjustment. Median process time went from 21.8 to 21.7 seconds. The ten timed launches and two warm-ups produced identical outputs. [Paired results](evidence/inkling-pipeline/mini-base/ranks/five-pairs.json)

## Direct buffer packing

The previous build measured [23.951× against stock](evidence/inkling-pipeline/mini-base/ranks/report.txt). The new packer matched TRL on 90 randomized groups across five maximum lengths. This checks token order, tied capacities, overflow, and document lengths.

On a separate 16-CPU allocation, the preceding pipeline reached 93,985 rows/s and the C packer reached 105,485 rows/s. The 12.2% gain cleared the kit's noise threshold. [Paired result](evidence/inkling-pipeline/grouped/paired.json)

On the four-CPU Mini Base code panel, stock took 9.610 and 9.995 seconds. The new version took 0.250 and 0.260 seconds. Across all four runs, the digest covered the same 7,271,811 tokens and sequence lengths. [Mini Base](evidence/inkling-pipeline/grouped/base-final.json)

On a fresh multilingual sample from the Italian, Korean and Portuguese Wikipedia splits at the same revision, both optimized versions averaged 0.426 seconds at a 1,024-token limit. On the mixed-input code panel, the previous version averaged 0.302 seconds and the new version averaged 0.297. These two-run screens show limited gains for smaller jobs. [Wikipedia](evidence/inkling-pipeline/grouped/transfer.json) · [Code](evidence/inkling-pipeline/grouped/paired-final.json)
