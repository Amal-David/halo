# Faster packed training data for Inkling 2

Thinking Machines optimization track (`opt-inkling`), category `data-processing`. Model: `thinkingmachines/Inkling-2-Small`. Inkling 2 Mini shares this tokenizer. Proposed public branch: `opt-inkling-pipeline`.

The offline raw-text bake reads compatible Parquet columns into Arrow and encodes ordered chunks on multiple CPU threads. When the tokenized table lives in memory, one process packs the rows. This avoids sending a copy of the entire table to each packing worker. TRL still packs the same 1,000-document groups. Other dataset paths retain their original worker selection.

**7.554× full bake throughput** on 100,000 FineWeb-Edu documents in a clean checkout of `fdf53fcc`, from 3,647.9 to 27,555.8 input rows/s. Median process time fell from 47.4 to 22.9 seconds. All three cold repeats per side passed the input and output checks.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPUs and the public Halo 1.3.1 image. Separate fresh-tree measurements downloaded the public inputs and reproduced the same batch digest. [Reference report](evidence/inkling-pipeline/final-reproduction/report.txt) · [Clean reproduction](evidence/inkling-pipeline/final-reproduction/reproduction.json)

## Attribution and scope

The Parquet reader adapts published work by Himanshu748 and Raunak2007. The accompanying notices and manifest identify their revisions. The C encoder uses Thinking Machines' public vocabulary and merge ranks. The measured gain covers preprocessing. The one-point SFT screen showed no step-time gain.

Team lead: @Amal-David

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
