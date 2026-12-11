"""The native map retains the text tokenizer's rows and rejection behavior."""

import pytest
from datasets import Dataset

from halo.data.preprocessed import tokenization
from halo.data.preprocessed.inkling_native.batch import prepare_native_tokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_tokenizer

def test_native_map_matches_hf_in_workers(monkeypatch):
    model = "thinkingmachines/Inkling-2-Small"
    tokenizer = load_cached_tokenizer(model, revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c")
    config = PreprocessingConfig(model_name_or_path=model, mode="text", pack_sequences=True, num_proc=2)
    texts = ["", "simple text", "café 中文 🙂", "<|message_user|> hello", "a" * 1000] * 16
    dataset = Dataset.from_dict({"text": texts})
    if not prepare_native_tokenizer(tokenizer, dataset, config):
        pytest.skip("native path requires the verified Linux tokenizer build")
    original = tokenization.prepare_native_tokenizer
    monkeypatch.setattr(tokenization, "prepare_native_tokenizer", lambda *args: False)
    expected = tokenization.tokenize_dataset(dataset, tokenizer, config, "hf")
    monkeypatch.setattr(tokenization, "prepare_native_tokenizer", original)
    actual = tokenization.tokenize_dataset(dataset, tokenizer, config, "native")
    assert actual["input_ids"] == expected["input_ids"]
    assert actual["attention_mask"] == expected["attention_mask"]


def test_native_rejects_unrecognized_tokenizer():
    tokenizer = word_level_tokenizer()
    config = PreprocessingConfig(model_name_or_path="unused", mode="text", pack_sequences=True)
    assert not prepare_native_tokenizer(tokenizer, Dataset.from_dict({"text": ["hello"]}), config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
