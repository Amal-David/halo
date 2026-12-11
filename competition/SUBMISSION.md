# An exact native C tokenizer for Inkling 2

Track **opt-inkling**, category **tokenization**. Team lead: @Amal-David. The reference row is inkling2-small-tokenization-cpu16. It uses thinkingmachines/Inkling-2-Small and also covers Mini, which shares its tokenizer. Proposed public branch: opt-inkling-native-c.

## Method

The offline text bake recognizes the exact Inkling tokenizer state and supported Tokenizers build. Before starting the map workers it constructs read-only vocabulary and merge tables. Workers split UTF-8 into pieces, apply the published vocabulary shortcut and merge priorities, append EOS and return Arrow token IDs and attention masks. Added-token candidates retain the Hugging Face encoder. Other model configurations use Halo's previous path. Arrow row checks preserve rejection and left-padding semantics.

## Results

The official measurement rose from 4.241M to 16.430M text tokens per second (3.874×). Every run matched the original token digest over 110,427,680 tokens and 100,000 FineWeb-Edu documents. The kit checked the pinned inputs, cold launches, batch digests and whole-process timing. This measures raw-text preparation. It makes no claim about language-model accuracy.

    python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPU workers in the public Halo 1.3.1 image. There were two discarded warm-ups and three timed launches per side for the selected variant. A separate base/candidate run used fresh trees and empty scratch directories. [Official results](evidence/inkling-c/v4/result.json) · [Cold reproduction](evidence/inkling-c/clean.json)

## Acknowledgment

- Rules read and accepted by: @Amal-David, 2026-12-08
