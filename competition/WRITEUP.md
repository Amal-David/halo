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

## Platforms used

Modal hosted the public Halo 1.3.1 image on H200 workers. The benchmark uses 16 pinned CPUs. The [kit report](evidence/river-plus/reference/report.txt) and [raw result](evidence/river-plus/reference/result.json) include the cold-start checks.

## Credit and scope

The reader adapts work by Himanshu748 and Raunak2007 with notices in the source. Inkling supplies the vocabulary and merge ranks. We implemented the batch-local cache independently after reviewing DevMortimer's public approach. We also compared CETRIS and used lxe's method of testing one component at a time. The manifest identifies the sources. No claim of an official leaderboard position is made.

## What the cache changed

The full speedup includes every stage of the preparation pipeline. To isolate this last change, we exported exact code trees for the previous River encoder and the current one, then alternated the same command on a new host. Each measurement used the same tokenizer, sample and 16 workers.

| Trial | River rows/s | Plus rows/s | Plus wins | Median launch time, seconds | Throughput change | Noise screen |
|---|---:|---:|---:|---:|---:|---:|
| First | 122,776 | 129,677 | 3/4 | 20.05 → 20.55 | +5.62% | 7.06% |
| Second | 116,902 | 122,551 | 5/6 | 21.15 → 21.55 | +4.83% | 6.42% |

The first four pairs include a slower opening run for Plus. The second host discarded one startup per version before six alternating pairs. Plus won eight of the ten timed pairs. Neither host's difference cleared the reference noise margin applied to these measurements. Median launch-to-exit time rose 0.5 and 0.4 seconds respectively. The cache alone has no established advantage outside the preparation interval. These [direct comparisons](evidence/river-plus/direct.json) are supplementary and do not replace the stock benchmark.

## Why the output stays identical

When ordinary vocabulary lookup misses, a worker can remember the completed merge of a 4–16 byte piece into at most four token IDs. The first and last four bytes and the length choose a slot. A full comparison rejects collisions. The 8,192-slot table takes 288 KiB and is freed before the batch returns. Inputs smaller than the table bypass it. On allocation failure the encoder refuses the batch. The release keeps validation of the tokenizer, raw pages and filtered rows.

The [cache screen](evidence/river-plus/bake.json) compared three designs with River. All 16 staged outputs matched. On a separate local text test, [8,012 row comparisons](evidence/river-plus/parity.json) matched Hugging Face, including colliding keys and non-ASCII text. The [18 focused CPU tests](evidence/river-plus/linux-tests.json) passed. The wider [convention suite](evidence/river-plus/test-coverage.json) includes existing failures, environment errors and skips. The only unmatched failure was a missing documentation file in the test bundle. It passed after including the full catalogue.

## Measurement identity

The reference kit measured a working-tree patch against the stock checkout. The two commit fields in the report therefore both identify the base. The result records the patch digest. The [clean export order](evidence/river-plus/ablation/order.json) records the exact measured Halo subtree. The manifest and its evidence are separate from that code tree. The 37.231× figure compares this full change against stock. The following measurements refer to earlier versions and use separate baseline runs.

## Previous pipeline measurements

A long document only needs the tokens the packer can retain. The encoder resolves the last complete piece that crosses the length limit, then stops. Short vocabulary lookups read eight bytes only where the entire word-sized load lies inside the document. A native best-fit-decreasing packer places documents in stable order and uses binary search on remaining capacities. Each group owns its output buffers.

The reader retains incomplete groups across page boundaries. Before using speculative results the loader checks input identity, the decoded arrays and the available memory budget. If it encounters missing or empty text, the ordinary filtering step runs before any groups are accepted. Each ordered group is written through Hugging Face’s ArrowWriter while later groups are still running. The staged artifact includes the dataset state, feature schema and Halo metadata. The timing includes reloading the published artifact.

The reference input is FineWeb-Edu sample-10BT at `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. The tokenizer is Inkling-2-Small at `885d78bfca61a7e9a498e33cfa7ad35850533b8c`. The shipped table contains vocabulary and merge rules derived from that tokenizer. It holds no documents. The benchmark used the unmodified Halo 1.3.1 reference kit at `f46dfdbb0bd1217101ed308fd449485d0602d01e`.

## How much came from overlapping the work?

| Version | Stock rows/s | Candidate rows/s | Paired gain |
|---|---:|---:|---:|
| [Native C packing](evidence/inkling-pipeline/grouped/result.json) | 3,536 | 98,425 | 27.838× |
| [Concurrent reads, first iteration](evidence/inkling-pipeline/streaming/initial-overlap.json) | 3,725 | 103,093 | 27.675× |
| [Concurrent reads, revised fallback](evidence/inkling-pipeline/streaming/read-only-result.json) | 3,647 | 108,814 | 29.840× |
| [Streamed output](evidence/inkling-pipeline/streaming/writer-first.json) | 3,753 | 126,422 | 33.688× |
| [Reviewed streaming build](evidence/inkling-pipeline/streaming/result.json) | 3,558 | 114,416 | 32.160× |

Each version had its own stock measurement. In a separate five-repeat run against our previous C packer on a single H200 host, throughput changed from 94,967 to 116,009 rows/s. Halo awarded 1.222× after noise adjustment. The median launch-to-exit time went from 20.6 to 20.2 seconds. [Direct comparison](evidence/inkling-pipeline/streaming/five-pairs.json)

The short-key optimization by itself and the revised reader by itself both scored within noise against the earlier packer. The first reader experiment showed a gain, but held work in memory if the input exceeded the later memory check. The revised version cancels outstanding jobs and drains active work before falling back. [Short keys](evidence/inkling-pipeline/streaming/word-only.json) · [First reader](evidence/inkling-pipeline/streaming/initial-pairs.json) · [Revised reader](evidence/inkling-pipeline/streaming/read-only-five-pairs.json)

## Earlier transfer checks

These checks used four CPUs. Each pair was run twice, except the additional stock control on Wikipedia, which ran once. Output token and sequence-length digests matched across versions on every panel. Multi-row-group files use the regular Parquet reader.

- **Inkling 2 Mini Base with code and controls** averaged 0.2380 seconds versus 9.3980 for stock Halo (39.487×). [Measurements](evidence/inkling-pipeline/streaming/base-final.json)
- **Mixed code and controls** averaged 0.2660 seconds versus 0.2900 for the previous C packer (1.090×). [Measurements](evidence/inkling-pipeline/streaming/paired-final.json)
- **Italian, Korean and Portuguese Wikipedia** averaged 0.2990 seconds versus 0.3155 for the previous C packer (1.055×). [Measurements](evidence/inkling-pipeline/streaming/transfer.json)

The panels use SciPy 1.17.1, SymPy 1.14.0, Wikimedia Wikipedia 20231101 at `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` and the [Mini Base tokenizer](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a). The smaller workloads include setup costs, and the gains on long documents depend on the packing limit. The earlier SFT preview was within noise, and the adapter preparation check covered only CPU buffers. [SFT](evidence/inkling-pipeline/sft.json) · [Adapter preparation](evidence/inkling-pipeline/components.json)
