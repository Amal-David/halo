# Faster packed training data for Inkling 2

Thinking Machines optimization track (`opt-inkling`), category `data-processing`. Model: `thinkingmachines/Inkling-2-Small`. Inkling 2 Mini shares this tokenizer. Proposed public branch: `opt-inkling-pipeline`.

The offline raw-text bake reads compatible Parquet columns into Arrow and encodes ordered chunks on multiple CPU threads. When the tokenized table lives in memory, one process packs the rows. This avoids sending a copy of the entire table to each packing worker. TRL still packs the same 1,000-document groups. Other dataset paths retain their original worker selection.

**7.554× full bake throughput** on 100,000 FineWeb-Edu documents in a clean checkout of `fdf53fcc`, from 3,647.9 to 27,555.8 input rows/s. Median process time fell from 47.4 to 22.9 seconds. All three cold repeats per side passed the input and output checks.

    HALO_INKLING_COLUMNAR=1 HALO_COLUMNAR_MEMORY_MIB=16384 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16

## Platforms used

Modal supplied an H200 host with 16 pinned CPUs and the public Halo 1.3.1 image. Separate fresh-tree measurements downloaded the public inputs and reproduced the same batch digest. [Reference report](evidence/inkling-pipeline/final-reproduction/report.txt) · [Clean reproduction](evidence/inkling-pipeline/final-reproduction/reproduction.json)

## Attribution and scope

The Parquet reader adapts published work by Himanshu748 and Raunak2007. The accompanying notices and manifest identify their revisions. The C encoder uses Thinking Machines' public vocabulary and merge ranks. The measured gain covers preprocessing. The one-point SFT screen showed no step-time gain.

Team lead: @Amal-David

## Independent checks

The packing-only change was tested against the prior columnar encoder on a separate CPU-only allocation. The reference row reported 11.560× for that comparison. The standard full-build comparison used its own paired stock baseline. These ratios cannot be multiplied.

On 1,024 SciPy and SymPy source files split into 11,437 input rows including controls, two cold runs per side took 9.682 and 8.368 seconds for stock and 2.902 and 2.803 seconds for the integrated build. All 6,941,568 output tokens and their sequence boundaries matched. [Corpus versions and digests](evidence/inkling-pipeline/transfer.json)

On Mini's official LoRA row at 1,024 tokens and batch size one, stock achieved 1,067.4 tokens/s and the experimental attention and collator changes achieved 1,057.2. The two-repeat preview judged this within noise. Both peaked at 53.6 GiB and passed the loss and input checks. [SFT preview](evidence/inkling-pipeline/sft.json)

The adapter wire-format preparation change directly constructs a contiguous CPU buffer. We tested 240 checkpoint tensors and their transposed views on four CPU threads. The result was 0.987× on the checkpoint's original layout and 1.292× on transposed views. All tensor bits matched stock. This measures CPU preparation only. Online rollout, network transfer, engine reload, and served log probabilities remain unmeasured. [Component timings](evidence/inkling-pipeline/components.json)

The earlier run of the same production code measured 8.178×, with 48.0 and 22.9 seconds per whole launch. [Earlier comparison](evidence/inkling-pipeline/combined/report.txt)
