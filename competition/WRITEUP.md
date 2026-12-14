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

## Why it works

Readers pass complete Arrow groups in input order. Tokenization starts while later groups are still decoding. An exact byte and length check prevents collisions from changing token IDs. A worker claims an empty entry before writing its contents. Only a completed entry can be read by other workers. The 9 MiB shared table lives for one loaded vocabulary and is discarded on reconfiguration or teardown. It stores no document or packed output. The build also prefetches adjacent merge edges and uses link-time optimization. The combined measurement cannot isolate any single change.

## Direct comparisons

In the first screen this build beat the previous version in all six timed preparation pairs. Median throughput rose 8.96%, above the 5.35% noise margin. Median process time also rose 2.15%, which prompted a separate confirmation. We then ran three fresh H200 workers. Each discarded one launch per version and ran every ordering of the prior build and the two challengers. This version won 18 of 18 fresh pairs against the prior release. Its median paired gain was 9.21%. The 95% descriptive interval from resampling workers and then pairs was 5.12% to 13.07%. Median process time fell 0.74%. Including the original six pairs yields 24 wins out of 24. These are comparisons against the previous build, separate from the kit result against stock. [All builds and slowdowns](evidence/river-shared/comparison.json)

The other challenger had the highest standalone kit ratio, 42.06×. It overlapped tokenizer verification with reading the input. Across the original and fresh comparisons, its median improvement after normalizing to the prior version on each worker was 5.50%, below the 11.90% noise band. The selected build cleared the same check by a small margin, 7.61% versus 7.49%. This comparison is sensitive to host variation.

The [raw result](evidence/river-shared/official/result.json) uses the same base hash for both sides because the change was applied to the working tree. The recorded diff hash and the Halo tree in the clean-replay file identify the measured code. The stock input is FineWeb-Edu sample-10BT at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. The Inkling-2-Small tokenizer is pinned at `885d78bfca61a7e9a498e33cfa7ad35850533b8c`.

The [source-code checks](evidence/river-shared/transfer.json) cover short lines, whole files and long files from Transformers 5.26.0. Timings include slowdowns. These diagnostic panels only test transfer. [Focused tests](evidence/river-shared/linux-tests.json) and [convention checks](evidence/river-shared/conventions.json) include failures and skips. All convention failure IDs also reproduced on the unchanged base.

## Earlier version

The [previous report](evidence/river-plus/reference/report.txt) used batch-local merges. The previous implementation remains in the parent commit.
