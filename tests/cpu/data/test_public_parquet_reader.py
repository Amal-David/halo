import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from halo.data.preprocessed.parquet_native.parquet_pages import prepare_decoder, read_simple_string_parquet


@pytest.mark.parametrize("compression", ["snappy", "zstd", "NONE"])
@pytest.mark.parametrize("dictionary", [False, True])
def test_native_pages_match_pyarrow_with_nulls(tmp_path, compression, dictionary):
    path = tmp_path / "data.parquet"
    rows = [None if i % 13 == 0 else f"row {i}: café " + "ab cdefgh " * 350 for i in range(1200)]
    original = pa.table({"id": pa.array(range(len(rows)), type=pa.int32()), "text": pa.array(rows, type=pa.string())})
    pq.write_table(
        original,
        path,
        row_group_size=len(rows),
        compression=compression,
        use_dictionary=dictionary,
        dictionary_pagesize_limit=1024,
        data_page_size=64 * 1024,
        write_batch_size=100,
    )
    assert prepare_decoder()
    actual = read_simple_string_parquet(str(path), workers=2)
    assert actual is not None, "fixture must exercise the native page path"
    assert actual.equals(pq.read_table(path))
    assert actual.column("text").to_pylist() == rows


def test_multiple_row_groups_decline(tmp_path):
    path = tmp_path / "groups.parquet"
    pq.write_table(pa.table({"text": ["large " * 3000] * 20}), path, row_group_size=10)
    assert read_simple_string_parquet(str(path), workers=2) is None


def test_dictionary_only_declines(tmp_path):
    path = tmp_path / "dictionary.parquet"
    pq.write_table(pa.table({"text": ["same value"] * 10000}), path, use_dictionary=True)
    assert read_simple_string_parquet(str(path), workers=2) is None


def test_nested_columns_decline(tmp_path):
    path = tmp_path / "nested.parquet"
    pq.write_table(pa.table({"nested": [{"a": "a", "b": "b"}] * 20}), path)
    assert read_simple_string_parquet(str(path), workers=2) is None


def test_dictionary_prefix_does_not_leak_file_descriptors(tmp_path):
    fd_directory = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
    path = tmp_path / "dictionary-mixed.parquet"
    values = [None if i % 13 == 0 else f"item {i} " + "abcde " * 500 for i in range(1000)]
    pq.write_table(
        pa.table({"text": values}),
        path,
        use_dictionary=True,
        dictionary_pagesize_limit=1024,
        data_page_size=65536,
        write_batch_size=100,
    )
    assert prepare_decoder()
    before = len(os.listdir(fd_directory))
    for _ in range(5):
        assert read_simple_string_parquet(str(path), workers=2).column("text").to_pylist() == values
    assert len(os.listdir(fd_directory)) <= before


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
