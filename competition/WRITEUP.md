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

## How the pipeline works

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

## Transfer and limits

These checks used four CPUs. Each pair was run twice, except the additional stock control on Wikipedia, which ran once. Output token and sequence-length digests matched across versions on every panel. Multi-row-group files use the regular Parquet reader.

- **Inkling 2 Mini Base with code and controls** averaged 0.2380 seconds versus 9.3980 for stock Halo (39.487×). [Measurements](evidence/inkling-pipeline/streaming/base-final.json)
- **Mixed code and controls** averaged 0.2660 seconds versus 0.2900 for the previous C packer (1.090×). [Measurements](evidence/inkling-pipeline/streaming/paired-final.json)
- **Italian, Korean and Portuguese Wikipedia** averaged 0.2990 seconds versus 0.3155 for the previous C packer (1.055×). [Measurements](evidence/inkling-pipeline/streaming/transfer.json)

The panels use SciPy 1.17.1, SymPy 1.14.0, Wikimedia Wikipedia 20231101 at `b04c8d1ceb2f5cd4588862100d08de323dccfbaa` and the [Mini Base tokenizer](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a). The smaller workloads include setup costs, and the gains on long documents depend on the packing limit. The earlier SFT preview was within noise, and the adapter preparation check covered only CPU buffers. [SFT](evidence/inkling-pipeline/sft.json) · [Adapter preparation](evidence/inkling-pipeline/components.json)

The focused suite passed 54 tests. The broad convention suite had existing failures and environment errors. No new failing test IDs appeared relative to the stock test record. [Checks](evidence/inkling-pipeline/streaming/tests.json)


The first writer implementation measured 33.688× stock and 1.333× against the previous C packer in a separate five-pair job. The reviewed version removes a repeated scan of string lengths and cancels queued work on exceptional exit. Its regression test splits input at row 997 and checks that the two resulting groups are each processed once. These two builds ran on different hosts. We use the reviewed version for the headline and retain both results. [Earlier paired comparison](evidence/inkling-pipeline/streaming/writer-first-pairs.json)
