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

## Reproduction details

The reference used Halo commit f46dfdbb0bd1217101ed308fd449485d0602d01e, FineWeb-Edu sample-10BT revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9, and tokenizer revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c. Each variant received its own paired baseline. The guard-fallback run measured the original route when a memory bound was unavailable. The overlap experiment combined page decoding and encoding.

| Variant | Paired throughput gain |
| --- | ---: |
| cacheless | 4.580× |
| guard-fallback | 4.173× |
| arrow | 11.401× |
| pages | 19.721× |
| short-tables | 26.337× |
| overlap | 26.162× |
| final-fast | 27.326× |
| simd | 27.671× |
| byte-pairs | 27.420× |

A separate three-repeat comparison directly against the previous encoder measured 117.889M versus 118.734M tokens/s. The kit scored the difference as within noise (1.000×). The dense table has no demonstrated incremental benefit. [Direct comparison](evidence/inkling-columnar/byte-pairs/versus-previous.json)

An independent full packed bake of 6,151 multilingual and control rows took 42.054 seconds on the base and 16.583 seconds on the candidate. All 16,132,194 tokens and sequence lengths matched. This was one paired cold run with a different workload. The code tested by the timing kit matches the production code here. Two unit test modules subsequently updated their import paths. The runs establish preprocessing performance on these inputs. Coding accuracy, GPU training speed, and performance on other memory sizes or host types require separate measurements. [Wiki revisions and digests](evidence/inkling-columnar/transfer.json)
