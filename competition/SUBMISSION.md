# Faster offline tokenization for Inkling 2

Track **opt-inkling**, category **tokenization**. Team lead: @Amal-David. The official row **inkling2-small-tokenization-cpu16** uses thinkingmachines/Inkling-2-Small and also covers Mini, which shares its tokenizer. The proposed public branch is opt-inkling-token-filter.

## Change

Halo tokenizes batches of raw documents and preserves the original document order, truncation and EOS handling. For a plain Hugging Face fast tokenizer with compatible settings, the bake reads IDs from its existing Rust backend without computing offsets. It checks Arrow list lengths and the first mask element before building a filtered dataset. Ambiguous masks, including left padding, go through the existing filter.

## Result

Throughput rose from 4.232M to 6.422M text tokens per second, or 1.518× the baseline rate. The comparison used the organizer's 100,000 FineWeb-Edu documents on 16 pinned CPU workers on a Modal H200 host. All three scored runs on each side passed the kit's input, output-digest, cold-launch and whole-launch checks. The result applies to offline tokenization.

    python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16

## Platforms used

Modal hosted baseline and candidate in the Halo 1.3.1 image. Two discarded warm-ups and six measured launches produced the primary result. The same command ran separately from fresh baseline and candidate trees. [Official result](evidence/inkling-tokenization/native/result.json) · [Cold reproductions](evidence/inkling-tokenization/reproduction.json)

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
