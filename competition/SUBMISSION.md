# Faster packed training data for Inkling 2

Thinking Machines optimization track (`opt-inkling`), category `data-processing`. Model: `thinkingmachines/Inkling-2-Small`. Inkling 2 Mini shares this tokenizer. Proposed public branch: `opt-inkling-packed-ranks`.

The offline raw-text bake reads compatible Parquet columns into Arrow and encodes ordered chunks on multiple CPU threads. Each worker encodes and packs an independent group of up to 1,000 documents. Empty and null text are removed before grouping. For short pieces the encoder stores each merge rank with its resulting token ID. Sorted remaining capacities locate the tightest fit and queues preserve TRL’s tie order. On long documents the encoder finishes the piece containing the last retained token, then discards the suffix. It reads EOS from each supported checkpoint’s configuration.

**23.951× full bake throughput** on 100,000 FineWeb-Edu documents in a clean checkout of `a5fe7265`, from 3,909.3 to 93,633.0 input rows/s. Median process time fell from 44.6 to 19.8 seconds. All three cold repeats per side passed the input and output checks.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPUs and the public Halo 1.3.1 image. Separate fresh-tree measurements downloaded the public inputs and reproduced the same batch digest. [Reference report](evidence/inkling-pipeline/mini-base/ranks/report.txt) · [Clean reproduction](evidence/inkling-pipeline/mini-base/ranks/reproduction.json)

## Attribution and scope

The Parquet reader adapts published work by Himanshu748 and Raunak2007. The accompanying notices and manifest identify their revisions. The C encoder uses Thinking Machines' public vocabulary and merge ranks. The measured gain covers preprocessing. The one-point SFT screen showed no step-time gain.

Team lead: @Amal-David

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
