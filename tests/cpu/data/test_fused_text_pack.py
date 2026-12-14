"""A fused bake must keep the vanilla token IDs, order and document boundaries after filtering."""

import pytest
from datasets import Dataset
from trl.data_utils import pack_dataset

from halo.data.pipeline.coordinated_map import pack_text_in_memory, scratch_dataset_maps
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer


def test_filtered_groups_match_hf_and_trl(tmp_path, monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    config = PreprocessingConfig(
        model_name_or_path=QWEN3_0_6B, mode="text", pack_sequences=True, max_length=32, num_proc=2
    )
    texts = ["", " ", None, "مرحبا🙂", tokenizer.eos_token, "long " * 50] + [f"line {n}\n" for n in range(1004)]
    dataset = Dataset.from_dict({"text": texts})
    process = build_text_row_processor(tokenizer, config.max_length, truncate=False)
    ids = [process({"text": text})["input_ids"] for text in texts if text]
    expected = pack_dataset(Dataset.from_dict({"input_ids": ids}), config.max_length, strategy="bfd")
    monkeypatch.setenv("HALO_FUSED_TEXT_PACK", "1")
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        actual = pack_text_in_memory(dataset, tokenizer, config)
        assert actual is not None
        assert actual[:] == expected[:]
        # Accessing the backing Arrow column would ignore a selection's logical order.
        assert pack_text_in_memory(dataset.select([4, 3]), tokenizer, config) is None
        monkeypatch.setenv("HALO_TEXT_PACK_MIB", "0")
        assert pack_text_in_memory(dataset, tokenizer, config) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
