# River · Mistral-Small-4-119B-2603

Team lead: @Amal-David

**opt-mistral** · `mistralai/Mistral-Small-4-119B-2603` · public branch `opt-mistral-river`

Encode filtered document groups in parallel and pass the flat token buffers to TRL through Arrow. Keep the same best-fit order and EOS boundaries. Overlap loading local Parquet with tokenizer setup and avoid Python string conversion. The optimization applies to standalone packed raw text. Chat data, indexed selections and large splits keep the standard path.

## Measurement

The [reference report](evidence/river/report.txt) measures **3893.3 → 17458.1 rows/s** over the FineWeb-Edu sample. Median process time including startup went from 45.9 to 26.5 seconds. Every compared batch digest matched. This result covers CPU preprocessing only.

```bash
HALO_FUSED_TEXT_PACK=1 HALO_TEXT_PACK_MIB=16384 python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

The same command runs on the baseline and candidate in the public Halo image. The [paired results](evidence/river/result.json) and [clean runs](evidence/river/clean/order.json) record the checks.

## Platforms used

Modal hosted one H200 node. The kit used 16 pinned CPUs for three interleaved measurements per side after warm-up.

## Reuse and limits

Our implementation shares the grouping approach across models. It uses gigatoken for encoding, Hugging Face Datasets for input and output, PyArrow for token lists and TRL for packing. Each branch has its own independently measured tokenizer and row. The memory estimate is per split. Check token parity when moving to a new tokenizer.

[Writeup and comparison](https://huggingface.co/spaces/amal-david/halo-packed-text)

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
