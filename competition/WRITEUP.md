# Faster offline tokenization for Inkling 2

Track **opt-inkling**, category **tokenization**. Team lead: @Amal-David. The official row **inkling2-small-tokenization-cpu16** uses thinkingmachines/Inkling-2-Small and also covers Mini, which shares its tokenizer. The proposed public branch is opt-inkling-token-filter.

## Change

Halo tokenizes batches of raw documents and preserves the original document order, truncation and EOS handling. For a plain Hugging Face fast tokenizer with compatible settings, the bake reads IDs from its existing Rust backend without computing offsets. It checks Arrow list lengths and the first mask element before building a filtered dataset. Ambiguous masks, including left padding, go through the existing filter.

## Result

Throughput rose from 4.232M to 6.422M text tokens per second, or 1.518× the baseline rate. The comparison used the organizer's 100,000 FineWeb-Edu documents on 16 pinned CPU workers on a Modal H200 host. All three scored runs on each side passed the kit's input, output-digest, cold-launch and whole-launch checks. The result applies to offline tokenization.

    python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16

## Platforms used

Modal hosted baseline and candidate in the Halo 1.3.1 image. Two discarded warm-ups and six measured launches produced the primary result. The same command ran separately from fresh baseline and candidate trees. [Official result](evidence/inkling-tokenization/native/result.json) · [Cold reproductions](evidence/inkling-tokenization/reproduction.json)

## Materials and attribution

The baseline is White Circle Halo at f46dfdbb0bd1217101ed308fd449485d0602d01e. The comparison uses the public Inkling Small tokenizer at 885d78bfca61a7e9a498e33cfa7ad35850533b8c and FineWeb-Edu subset sample-10BT at 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9. Apache Arrow, Hugging Face Datasets, Transformers and Tokenizers supply the storage, mapping and tokenization algorithms. The contribution is the Halo integration and equivalence tests. Dependencies retain their upstream licenses.

Each implementation variant was compared with its own baseline. The first and combined evidence directories hold the narrower controls. A separate component screen measured token IDs and time by document length and batch size on a different FineWeb shard. [Shape-based comparison methodology](https://github.com/lxe/inference-optimization/blob/eae24f705385ac425f33048988bb196db53dc083/techniques/methodology/adopt-compose-public-kernels-per-shape.md)

The Rust tokenizer route uses the public encode_batch_fast API already shipped with Hugging Face Tokenizers 0.23.3 under Apache-2.0. It discards character offsets that this training path never consumes. Wrapper-specific tokenizers and nonstandard backend settings retain the normal Transformers call. Gigatoken 0.9.0 (MIT) was tested as a separate opt-in comparator. It contributes no speedup to the official HF-backend result. All component tests used standard library APIs; no third-party kernel source was vendored.

The kit recorded the candidate as a patch over its public base. The fresh candidate source tree was a1d7fedcd1a73fd448e9804c2337923717e92495. This matches the Git tree built locally from the base plus the three measured production and test files. Submission documents and saved measurements were added afterward. The changed preprocessing, vision-preprocessing and rejection tests passed. Some broader convention tests fail in this Modal environment on the untouched base and on the candidate; the comparison is recorded in the test artifact.
