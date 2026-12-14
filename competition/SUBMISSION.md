# River Plus

Track `opt-inkling` · Model `thinkingmachines/Inkling-2-Small` · Category `data-processing` · Branch `opt-inkling-river-plus`

Team lead: @Amal-David

## Result

The reference kit measured **41.545×** on `inkling2-small-data-processing-cpu16`, from **3,597.9 to 149,476.8 rows/s**. Launch-to-exit time fell from 48.4 to 20.5 seconds. All three cold repeats per side passed the reference checks. This measures CPU preparation only.

## Method

Each Parquet worker decompresses a group and converts it into Arrow strings. The encoder consumes those groups in file order and shares exact short byte-pair merges within one tokenizer instance. Short entries use a dedicated vocabulary index, avoiding a second insertion in the general table. The packer preserves the original best-fit grouping and tie order and verifies row counts before publishing the dataset.

## Reproduction

```bash
HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

[Writeup](https://huggingface.co/spaces/amal-david/river-plus-halo) · [Reference report](evidence/river-shared/official/report.txt) · [Clean replays](evidence/river-shared/clean/order.json)

## Platforms used

Modal hosted Halo 1.3.1 on an H200 node. We used 16 pinned CPUs for the benchmark and separate workers to test whether the change held up against the prior build.

## Credit and scope

The Parquet reader adapts work by Himanshu748 and Raunak2007. We implemented the shared merge lookup after studying DevMortimer’s Hastega. We also compared CETRIS. The manifest lists versions, sources and limitations.

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
