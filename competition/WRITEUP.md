# Faster packed training data for Inkling 2

Thinking Machines optimization track (`opt-inkling`), category `data-processing`. Model: `thinkingmachines/Inkling-2-Small`. Inkling 2 Mini shares this tokenizer. Proposed public branch: `opt-inkling-ordered-bake`.

The offline raw-text bake reads compatible Parquet columns into Arrow and encodes ordered chunks on multiple CPU threads. Each worker encodes and packs an independent group of up to 1,000 documents. Empty and null text are removed before grouping. Sorted remaining capacities locate the tightest fit and queues preserve TRL’s tie order. Other dataset paths retain their original worker selection.

**23.548× full bake throughput** on 100,000 FineWeb-Edu documents in a clean checkout of `c2a90623`, from 3,449.7 to 81,234.8 input rows/s. Median process time fell from 52.5 to 22.2 seconds. All three cold repeats per side passed the input and output checks.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPUs and the public Halo 1.3.1 image. Separate fresh-tree measurements downloaded the public inputs and reproduced the same batch digest. [Reference report](evidence/inkling-pipeline/shared-packing/report.txt) · [Clean reproduction](evidence/inkling-pipeline/shared-packing/reproduction.json)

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

## Independent workloads

On a second set of SciPy and SymPy files the ordered version ran 1.62× faster than the previous pipeline, with all 7,271,800 tokens and sequence boundaries preserved. The separate panel with null, empty, whitespace, Unicode and special-token controls ran 9.44× faster and matched all 6,941,568 tokens. Each comparison used two cold runs per side on four CPU workers. These are engineering checks on sample files from the Halo image. [Source versions and timings](evidence/inkling-pipeline/packing-trials/ordered/clean-code.json) · [Mixed panel](evidence/inkling-pipeline/packing-trials/ordered/paired-transfer.json)

The reference workload uses FineWeb-Edu sample-10BT at 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9 and Inkling-2-Small at 885d78bfca61a7e9a498e33cfa7ad35850533b8c. The fast path requires a compatible local tokenizer, a bounded memory budget, and single-process scratch preparation. An earlier Mini LoRA preview at 1,024 tokens was within noise. End-to-end rollout and weight sync remain unmeasured. [SFT preview](evidence/inkling-pipeline/sft.json) · [CPU adapter preparation](evidence/inkling-pipeline/components.json)

## Direct comparisons and limits

In a separate paired comparison, the input-derived fingerprint version ran 2.778× faster than the previous verified pipeline. The comparison of fused and separate packing measured 51,177 versus 66,711 rows/s and fell within the kit's noise margin. The independent stock comparisons above used different hosts. Their ratios cannot be multiplied. [Direct comparison](evidence/inkling-pipeline/packing-trials/fused/versus-fingerprint.json)

The mixed-input panel includes deliberately empty and null documents. Early filtering avoids a slower fallback on these rows, which explains the larger improvement on this panel. Fully empty splits still use the original rejection path. The measurements cover preprocessing and saving the artifact. They exclude downstream training.

Compiler trials using link-time optimization alone and with loop unrolling took longer on the same encoded workload. The submitted implementation keeps the earlier compiler settings. [Trial timings](evidence/inkling-pipeline/packing-trials/ordered/compiler.json)
