"""Run with a local model tokenizer directory as the only argument, inside the Halo 1.3.1 image."""

import hashlib
import json
import os
import sys
import tempfile

from datasets import Dataset
from transformers import AutoTokenizer

from halo.data.pipeline.coordinated_map import pack_text_in_memory, scratch_dataset_maps
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import _tokenize_splits

model = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
seeds = [
    "안녕하세요. 今日は晴れです。 Café nai\u0308ve\r\n",
    "  العربية \tहिन्दी  മലയാളം  ১২৩৪৫৬ 🪶",
    "def scale(x):\n    return x * 1.03\n",
    "🧑🏽‍💻  😄   — 10,000.88",
    "can't   I'd we’ll\n",
    "あ\u3099   ",
    "𝄞\0\r",
    tokenizer.eos_token,
    *tokenizer.all_special_tokens[:12],
]
texts = [f"{i} {seeds[i % len(seeds)]}" for i in range(2023)]
texts[5:5] = [None, "", " ", "long " * 5000]
texts[997:997] = ["", None, "💭" * 90]
rows = Dataset.from_dict({"source_text": texts, "index": list(range(len(texts)))})
results = []
with tempfile.TemporaryDirectory() as tmp:
    for length, workers in [(79, 1), (257, 3), (4096, 4)]:
        cfg = PreprocessingConfig(
            model_name_or_path=model,
            mode="text",
            pack_sequences=True,
            max_length=length,
            num_proc=1,
            text_field="source_text",
        )
        os.environ["HALO_FUSED_TEXT_PACK"] = "0"
        with scratch_dataset_maps(os.path.join(tmp, str(length))):
            gold = _tokenize_splits({"train": rows}, tokenizer, cfg, None)["train"][:]
            cfg.num_proc = workers
            os.environ["HALO_FUSED_TEXT_PACK"] = "1"
            fast = pack_text_in_memory(rows, tokenizer, cfg)
            assert fast is not None
            packed = fast[:]
            assert gold == packed, (
                length,
                len(gold["input_ids"]),
                len(packed["input_ids"]),
            )
            assert pack_text_in_memory(rows.select([9, 1]), tokenizer, cfg) is None
            results.append(
                {
                    "length": length,
                    "workers": workers,
                    "docs": len(texts),
                    "packed": len(packed["input_ids"]),
                    "sha256": hashlib.sha256(json.dumps(packed, sort_keys=True).encode()).hexdigest(),
                }
            )
sys.stdout.write(json.dumps(results) + "\n")
