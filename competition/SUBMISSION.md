# River Plus

Track `opt-inkling` · Model `thinkingmachines/Inkling-2-Small` · Category `data-processing` · Branch `opt-inkling-river-plus`

Team lead: @Amal-David

## Result

On the official `inkling2-small-data-processing-cpu16` row the median rate rose from **3,267.5 to 121,654.5 rows/s**. The kit measured **37.231×** across three cold repeats per side. Median launch-to-exit time fell from 51.2 to 22.8 seconds. All reference checks passed. The speedup applies to preparing packed text. It does not measure model training.

## Method

The loader overlaps Parquet reading with text encoding, packs documents in order and writes completed groups to a staged Arrow stream. A worker can reuse short byte-pair merge results during one batch. Every hit requires equal length and identical bytes. No cache crosses launches or model boundaries.

## Reproduction

```bash
HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

[Writeup](https://huggingface.co/spaces/amal-david/river-plus-halo)

## Platforms used

Modal hosted the public Halo 1.3.1 image on H200 workers. The benchmark uses 16 pinned CPUs. The [kit report](evidence/river-plus/reference/report.txt) and [raw result](evidence/river-plus/reference/result.json) include the cold-start checks.

## Credit and scope

The reader adapts work by Himanshu748 and Raunak2007 with notices in the source. Inkling supplies the vocabulary and merge ranks. We implemented the batch-local cache independently after reviewing DevMortimer's public approach. We also compared CETRIS and used lxe's method of testing one component at a time. The manifest identifies the sources. No claim of an official leaderboard position is made.

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
