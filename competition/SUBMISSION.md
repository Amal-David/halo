# Faster packed training data for Inkling 2

Thinking Machines optimization track (`opt-inkling`), category `data-processing`. Model: `thinkingmachines/Inkling-2-Small`. Inkling 2 Mini shares this tokenizer. Proposed public branch: `opt-inkling-pipeline`.

The offline raw-text bake reads compatible Parquet columns into Arrow and encodes ordered chunks on multiple CPU threads. When the tokenized table lives in memory, one process packs the rows. This avoids sending a copy of the entire table to each packing worker. TRL still packs the same 1,000-document groups. Other dataset paths retain their original worker selection.

**8.178× full bake throughput** on 100,000 FineWeb-Edu documents, from 3,548.5 to 29,019.2 input rows/s. Median process time fell from 48.0 to 22.9 seconds. The kit matched inputs and every batch digest across three timed cold launches per side.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPUs and the public Halo 1.3.1 image. Separate fresh-tree measurements downloaded the public inputs and reproduced the same batch digest. [Reference report](evidence/inkling-pipeline/combined/report.txt) · [Clean reproduction](evidence/inkling-pipeline/clean.json)

## Attribution and scope

The Parquet reader adapts published work by Himanshu748 and Raunak2007. The accompanying notices and manifest identify their revisions. The C encoder uses Thinking Machines' public vocabulary and merge ranks. The measured gain covers preprocessing. The one-point SFT screen showed no step-time gain.

Team lead: @Amal-David

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
