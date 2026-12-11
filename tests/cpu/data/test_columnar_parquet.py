import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import load_dataset

from halo.data.preprocessed import arrow_input


def test_matches_hf_with_nulls_and_multiple_row_groups(tmp_path, monkeypatch):
    monkeypatch.setattr(arrow_input, "_available_memory", lambda: 4 * 1024**3)
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    path = tmp_path / "sample.parquet"
    table = pa.table(
        {"text": ["alpha", None, "", "café", "🙂"], "count": pa.array([1, 2, None, 4, 5], type=pa.int32())}
    )
    pq.write_table(table, path, row_group_size=2)
    expected = load_dataset("parquet", data_files=str(path), split="train", cache_dir=str(tmp_path / "hf"))
    actual = arrow_input.try_local_parquet(path)
    assert actual is not None
    assert actual.features == expected.features
    assert actual[:] == expected[:]
    assert arrow_input.try_local_parquet(path)._fingerprint == actual._fingerprint


def test_fingerprint_changes_with_content(tmp_path, monkeypatch):
    monkeypatch.setattr(arrow_input, "_available_memory", lambda: 4 * 1024**3)
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["first"]}), path)
    first = arrow_input.try_local_parquet(path)._fingerprint
    pq.write_table(pa.table({"text": ["other"]}), path)
    assert arrow_input.try_local_parquet(path)._fingerprint != first


def test_declines_metadata_remote_and_low_memory(tmp_path, monkeypatch):
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["a"]}).replace_schema_metadata({b"huggingface": b"{}"}), path)
    monkeypatch.setattr(arrow_input, "_available_memory", lambda: 4 * 1024**3)
    assert arrow_input.try_local_parquet(path) is None
    assert arrow_input.try_local_parquet("s3://bucket/sample.parquet") is None
    pq.write_table(pa.table({"text": ["a"]}), path)
    monkeypatch.setattr(arrow_input, "_available_memory", lambda: 1)
    assert arrow_input.try_local_parquet(path) is None
    monkeypatch.setattr(arrow_input, "_available_memory", lambda: None)
    assert arrow_input.try_local_parquet(path) is None


def test_declines_file_changed_during_read(tmp_path, monkeypatch):
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["one"]}), path)
    monkeypatch.setattr(arrow_input, "_available_memory", lambda: 4 * 1024**3)
    real_digest = arrow_input._digest
    calls = 0

    def digest(source, size):
        nonlocal calls
        result = real_digest(source, size)
        calls += 1
        if calls == 1:
            os.utime(path, None)
        return result

    monkeypatch.setattr(arrow_input, "_digest", digest)
    assert arrow_input.try_local_parquet(path) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
