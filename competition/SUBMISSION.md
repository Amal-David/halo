# Exact columnar tokenization for Inkling 2

Track **opt-inkling**, category **tokenization**. Model: thinkingmachines/Inkling-2-Small. Proposed public branch: opt-inkling-byte-pairs.

The offline bake reads compatible plain text columns into Arrow and encodes chunks in row order. The C encoder uses Inkling's original vocabulary, Unicode rules and merge ranks. This variant indexes the initial byte-pair merge candidates in a dense table. The lookup file contains only public model data. The route checks the tokenizer, input format and memory budget before using it.

**27.420× measured tokenization throughput**, from 4.669M to 128.021M text tokens/s on the official FineWeb-Edu sample. Median time from process start to exit went from 42.1 to 19.3 seconds. The kit verified the input and every batch digest on three interleaved cold repeats per side. This result measures data preparation.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16

## Platforms used

Modal supplied the H200 host with 16 pinned CPUs for Halo 1.3.1. The public benchmark runs on the CPUs. [Reference report](evidence/inkling-columnar/byte-pairs/report.txt) · [Fresh-checkout reproduction](evidence/inkling-columnar/clean.json)

## Reused work

The Parquet reader adapts code published by Himanshu748 and Raunak2007. The source, license notices and exact revisions accompany the reader. Both shipped Linux libraries were rebuilt from the included sources.

Team lead: @Amal-David

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
