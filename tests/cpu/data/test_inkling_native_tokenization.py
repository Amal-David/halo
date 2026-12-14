"""The native map retains the text tokenizer's rows and rejection behavior."""

from pathlib import Path
from threading import Event
from unittest.mock import patch

import pytest
from datasets import Dataset, concatenate_datasets, load_from_disk
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import LocalEntryNotFoundError

from halo.data.pipeline.coordinated_map import coordinated_pack, scratch_dataset_maps
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.inkling_native.batch import prepare_native_tokenizer
from halo.data.preprocessed.inkling_native.columnar import try_tokenizer
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_tokenizer


def test_native_map_matches_hf_in_workers(monkeypatch):
    model = "thinkingmachines/Inkling-2-Small"
    tokenizer = load_cached_tokenizer(model, revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c")
    config = PreprocessingConfig(model_name_or_path=model, mode="text", pack_sequences=True, num_proc=2)
    texts = ["", "simple text", "café 中文 🙂", "<|message_user|> hello", "a" * 1000] * 16
    # Exercise cache hits and collisions. Equal-length pieces with the same ends share a slot.
    texts += [" nodeaahead nodeaahead nodebbhead nodeaahead" * 24] * 800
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


def test_empty_rows_are_removed_before_bfd_groups(monkeypatch, tmp_path):
    try:
        file = hf_hub_download(
            "thinkingmachines/Inkling-2-Small",
            "tokenizer.json",
            revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c",
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        pytest.skip("Needs the Inkling tokenizer snapshot")
    monkeypatch.setenv("HALO_INKLING_COLUMNAR", "1")
    monkeypatch.setenv("HALO_COLUMNAR_MEMORY_MIB", "512")
    config = PreprocessingConfig(
        model_name_or_path=str(Path(file).parent),
        append_eos=True,
        tokenizer_backend="hf",
        mode="text",
        pack_sequences=True,
        max_length=64,
        num_proc=1,
    )
    tokenizer = try_tokenizer(config)
    if tokenizer is None:
        pytest.skip("Requires the pinned Linux tokenizer backend")
    texts = ["line " + str(i) for i in range(1007)]
    texts[:6] = [" a" * n for n in (62, 63, 64, 65)] + ["中文🙂" * 128, "hello <|endoftext|>" * 80]
    texts[998:1001] = ["", None, " "]
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        source = Dataset.from_dict({"text": texts})
        actual = tokenizer.encode_dataset(source, 2, pack=True)
        cleaned = Dataset.from_dict({"text": [text for text in texts if text]})
        reference = coordinated_pack(tokenizer.encode_dataset(cleaned, 1), 64, num_proc=1)
        assert actual[:] == reference[:]
        chunks = concatenate_datasets([cleaned.select(range(997)), cleaned.select(range(997, len(cleaned)))])
        started = Event()
        encode = tokenizer._encode

        def track(array, pack):
            started.set()
            return encode(array, pack)

        with patch.object(tokenizer, "_encode", side_effect=track) as calls, tokenizer.pack_while_reading(2) as feed:
            first, last = chunks.data.column("text").chunks
            feed(first)
            assert not started.is_set()
            feed(last)
            assert started.wait(5)
            dest = tmp_path / "staged"
            materialized = tokenizer.encode_dataset(chunks, 2, pack=True, train_output=str(dest))
            assert calls.call_count == 2
            loaded = load_from_disk(str(dest))["train"]
            assert loaded[:] == materialized[:] == reference[:]
            assert loaded.features == reference.features
            assert loaded.format == reference.format
        # A declined read can leave jobs in flight for a different source with the same row count.
        with tokenizer.pack_while_reading(2) as feed:
            feed(Dataset.from_dict({"text": ["other"] * len(cleaned)}).data.column("text").chunk(0))
            assert tokenizer.encode_dataset(cleaned, 2, pack=True)[:] == reference[:]
        with tokenizer.pack_while_reading(2) as feed:
            for chunk in source.data.column("text").chunks:
                feed(chunk)
            assert tokenizer.encode_dataset(source, 2, pack=True)[:] == reference[:]
        # A late memory rejection must drain previously submitted groups before retry.
        with tokenizer.pack_while_reading(2) as feed:
            larger = Dataset.from_dict({"text": ["x" * 50] * 1001})
            feed(larger.data.column("text").chunk(0))
            monkeypatch.setenv("HALO_COLUMNAR_MEMORY_MIB", "1")
            assert tokenizer.encode_dataset(larger, 2, pack=True) is None
            assert tokenizer.pending is None
        assert tokenizer.encode_dataset(Dataset.from_dict({"text": ["", None]}), 1, pack=True) is None


def test_workers_keep_colliding_merges_distinct(tmp_path, monkeypatch):
    model = "thinkingmachines/Inkling-2-Small"
    revision = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
    hf = load_cached_tokenizer(model, revision=revision)
    snapshot = Path(hf_hub_download(model, "tokenizer.json", revision=revision, local_files_only=True)).parent
    monkeypatch.setenv("HALO_INKLING_COLUMNAR", "1")
    monkeypatch.setenv("HALO_COLUMNAR_MEMORY_MIB", "512")
    config = PreprocessingConfig(model_name_or_path=str(snapshot), mode="text", pack_sequences=True, max_length=128)
    tokenizer = try_tokenizer(config)
    if tokenizer is None:
        pytest.skip("Requires the pinned Linux tokenizer backend")

    # First and last four bytes agree. Each group exceeds the local memo threshold.
    texts = [" nodeaahead" * 36, " nodebbhead" * 36]
    ids = [hf(text, add_special_tokens=False)["input_ids"] + [hf.eos_token_id] for text in texts]
    assert ids[0] != ids[1]
    selection = [(i + i // 1000) % 2 for i in range(4000)]
    with scratch_dataset_maps(str(tmp_path / "scratch")):
        expected = coordinated_pack(Dataset.from_dict({"input_ids": [ids[i] for i in selection]}), 128, num_proc=1)
        actual = tokenizer.encode_dataset(Dataset.from_dict({"text": [texts[i] for i in selection]}), 4, pack=True)
        assert actual[:] == expected[:]


def test_native_rejects_unrecognized_tokenizer():
    tokenizer = word_level_tokenizer()
    config = PreprocessingConfig(model_name_or_path="unused", mode="text", pack_sequences=True)
    assert not prepare_native_tokenizer(tokenizer, Dataset.from_dict({"text": ["hello"]}), config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
