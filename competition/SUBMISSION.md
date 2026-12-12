# Faster packed training data for Inkling 2

Thinking Machines optimization track (`opt-inkling`), category `data-processing`. Model: `thinkingmachines/Inkling-2-Small`. Inkling 2 Mini shares this tokenizer. Proposed public branch: `opt-inkling-river`.

The Parquet reader sends groups of up to 1,000 documents to encoder threads while it decodes the next pages. Workers preserve the original token IDs, document order and packing boundaries. Once the loader validates the input, completed groups stream to a staged Arrow file in order. The tool checks the row count before publication. If filtering changes group boundaries or the loader switches readers, it discards partial work and packs the accepted rows.

**32.160× full bake throughput** on 100,000 FineWeb-Edu documents in a clean checkout of `0302f0a9`, from 3,557.7 to 114,416.5 input rows/s. Median process time fell from 47.7 to 21.6 seconds. All three cold repeats per side passed the input and output checks.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPUs and the public Halo 1.3.1 image. Separate fresh-tree measurements downloaded the public inputs and reproduced the same batch digest. [Reference report](evidence/inkling-pipeline/streaming/report.txt) · [Clean reproduction](evidence/inkling-pipeline/streaming/reproduction.json)

## Attribution and scope

The Parquet reader adapts published work by Himanshu748 and Raunak2007. The accompanying notices and manifest identify their revisions. The C encoder uses Thinking Machines' public vocabulary and merge ranks. The measured gain covers preprocessing. The one-point SFT screen showed no step-time gain.

Team lead: @Amal-David

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
