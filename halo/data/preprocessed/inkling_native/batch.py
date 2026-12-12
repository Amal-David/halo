"""Pinned Inkling tokenizer's fork-inherited Arrow batch encoder."""

import ctypes
import hashlib
import logging
import subprocess
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import multiprocess
import numpy as np
import pyarrow as pa
import tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline.map_column_types import has_json_columns
from halo.data.preprocessed.inkling_native.tokenizer import NativeTokenizer

logger = logging.getLogger(__name__)
_PIN = "75ee1c960924a2b63bd7999344c715ebb58fbb596ccea66e7bb7a21844e5bd00"
_TOKENIZERS_BINARY_SHA256 = "4b1458a379296762a034d3bc89299c0c35b4eefb0577acca922f481b262c65a1"
_context = None
_context_lock = threading.Lock()


def prepare_native_tokenizer(tokenizer, dataset, config):
    """Prepare the shared context before datasets forks, or return False for an unsupported input."""
    global _context
    if not (
        sys.platform == "linux" and multiprocess.get_start_method() == "fork" and tokenizers.__version__ == "0.23.3"
    ):
        return False
    if not (
        config.mode == "text" and config.pack_sequences and config.append_eos and config.tokenizer_backend == "hf"
    ):
        return False
    if (
        type(tokenizer) is not PreTrainedTokenizerFast
        or tokenizer.split_special_tokens
        or tokenizer.eos_token_id is None
        or not 0 <= tokenizer.eos_token_id <= np.iinfo(np.int32).max
    ):
        return False
    if (
        config.text_field not in dataset.column_names
        or dataset.format["type"] is not None
        or dataset.format["columns"] != dataset.column_names
        or dataset.format["output_all_columns"]
        or has_json_columns(dataset)
    ):
        return False
    column = dataset.data.column(config.text_field)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)) or column.null_count:
        return False
    backend = tokenizer.backend_tokenizer
    if backend.padding is not None or backend.truncation is not None or backend.encode_special_tokens:
        return False
    serialized = backend.to_str()
    if hashlib.sha256(serialized.encode()).hexdigest() != _PIN:
        return False
    if hashlib.sha256(Path(tokenizers.tokenizers.__file__).read_bytes()).hexdigest() != _TOKENIZERS_BINARY_SHA256:
        return False
    sources = Path(__file__).parent
    with _context_lock:
        if _context is None:
            try:
                with tempfile.TemporaryDirectory(prefix="halo-inkling-tokenizer-") as folder:
                    library = Path(folder) / "tokenizer.so"
                    subprocess.run(
                        [
                            "cc",
                            "-O3",
                            "-std=c11",
                            "-fPIC",
                            "-shared",
                            *(str(sources / s) for s in ("bpe.c", "unicode.c", "parallel.c")),
                            "-o",
                            str(library),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    native = NativeTokenizer(serialized, library)
            except (OSError, subprocess.CalledProcessError) as exc:
                logger.warning("Native Inkling tokenizer unavailable: %s", exc)
                return False
            fn = native._lib.encode_rows
            ptr = ctypes.c_void_p
            fn.argtypes = [
                ptr,
                ptr,
                ptr,
                ctypes.c_size_t,
                ptr,
                ctypes.c_size_t,
                ctypes.c_uint32,
                ptr,
                ctypes.c_size_t,
                ptr,
                ptr,
                ctypes.c_size_t,
            ]
            fn.restype = ctypes.c_int
            _context = native
    logger.info("Using native Inkling tokenization for packed text")
    return True


def native_source_hash():
    sources = Path(__file__).parent
    return hashlib.sha256(
        b"".join(
            (sources / name).read_bytes()
            for name in ("bpe.c", "unicode.c", "unicode_table.h", "parallel.c", "tokenizer.py", "batch.py")
        )
    ).hexdigest()


@lru_cache(maxsize=1)
def _all_ones():
    """Immutable Arrow mask storage can be shared across separately encoded record batches."""
    return np.frombuffer(bytes([1]) * (1024 * 1024), dtype=np.int8)


def pack_native_rows(lib, ids: np.ndarray, out: np.ndarray, limit: int) -> pa.Table:
    """Pack a group of raw token lists into the Arrow columns used by Halo's BFD collator."""
    if ids.dtype != np.uint32 or ids.ndim != 1 or not ids.flags.c_contiguous or out.ndim != 1:
        raise ValueError("Native packing requires flat contiguous uint32 tokens and one-dimensional offsets")
    n = len(out) - 1
    if not 0 < limit <= np.iinfo(np.int32).max or max(n, len(ids)) > np.iinfo(np.int32).max:
        raise ValueError("Native packing requires int32 lengths")
    out = np.ascontiguousarray(out, dtype=np.int32)
    packed = np.empty(len(ids), dtype=np.int32)
    ends = np.empty(n + 1, dtype=np.int32)
    lengths = np.empty(n, dtype=np.int32)
    groups = np.empty(n + 1, dtype=np.int32)
    bins = lib.pack_rows(
        ctypes.c_void_p(ids.ctypes.data),
        len(ids),
        ctypes.c_void_p(out.ctypes.data),
        n,
        limit,
        ctypes.c_void_p(packed.ctypes.data),
        ctypes.c_void_p(ends.ctypes.data),
        ctypes.c_void_p(lengths.ctypes.data),
        ctypes.c_void_p(groups.ctypes.data),
    )
    if bins < 1 or bins > n or groups[bins] != n:
        raise RuntimeError("Native document packing failed")
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(ends[: bins + 1], packed[: ends[bins]]),
            "seq_lengths": pa.ListArray.from_arrays(groups[: bins + 1], lengths),
        }
    )


def tokenize_native_batch(batch, *, text_field, eos, context=None, limit=0):
    """Encode Arrow strings; rows with added-token markers retain the HF implementation."""
    context = _context if context is None else context
    column = batch[text_field]
    array = column.chunk(0) if column.num_chunks == 1 else column.combine_chunks()
    n = len(array)
    width = 8 if pa.types.is_large_string(array.type) else 4
    raw_offsets = np.frombuffer(
        array.buffers()[1], dtype=np.int64 if width == 8 else np.int32, count=n + 1, offset=array.offset * width
    )
    start, end = int(raw_offsets[0]), int(raw_offsets[-1])
    offsets = np.ascontiguousarray(raw_offsets.astype(np.int64) - start)
    data = array.buffers()[2]
    dummy = ctypes.create_string_buffer(1)
    address = data.address + start if data is not None else ctypes.addressof(dummy)
    ids = np.empty(end - start + n, dtype=np.uint32)
    out = np.empty(n + 1, dtype=np.int32)
    fallback = np.empty(n, dtype=np.uint8)
    status = context._lib.encode_rows(
        context._split,
        context._bpe,
        address,
        end - start,
        offsets.ctypes.data,
        n,
        eos,
        ids.ctypes.data,
        len(ids),
        out.ctypes.data,
        fallback.ctypes.data,
        limit,
    )
    if status:
        raise RuntimeError(f"Native Inkling tokenization failed: {status}")
    misses = np.flatnonzero(fallback)
    ids = ids[: out[-1]]
    if len(misses):
        strings = [array[int(i)].as_py() for i in misses]
        rows = context.encode_fallback(strings)
        lengths = np.diff(out).astype(np.int64)
        parts, last = [], 0
        for i, row in zip(misses, rows, strict=True):
            replacement = np.asarray(row.ids + [eos], dtype=np.uint32)
            parts.extend((ids[out[last] : out[i]], replacement))
            lengths[i], last = len(replacement), i + 1
        parts.append(ids[out[last] :])
        ids = np.concatenate(parts)
        out = np.insert(np.cumsum(lengths), 0, 0)
    empty_rows = np.flatnonzero(np.diff(offsets) == 0)
    if len(empty_rows):
        parts, last = [], 0
        lengths = np.diff(out).astype(np.int64)
        for i in empty_rows:
            parts.extend((ids[out[last] : out[i]], np.zeros(1, dtype=np.uint32)))
            lengths[i], last = 1, i + 1
        parts.append(ids[out[last] :])
        ids = np.concatenate(parts)
        out = np.insert(np.cumsum(lengths), 0, 0)
    if len(ids) > np.iinfo(np.int32).max:
        raise OverflowError("Native tokenizer output exceeds Arrow's int32 list offset")
    if limit:
        # Only the fused BFD bake supplies a limit. Rejected rows have already
        # been removed and the packed artifact stores no attention masks.
        if len(empty_rows):
            raise ValueError("Empty text must be filtered before packing")
        return pack_native_rows(context._lib, ids, out, limit)
    offsets = pa.array(out, type=pa.int32())
    values = pa.ListArray.from_arrays(offsets, pa.array(ids.view(np.int32)))
    if not len(empty_rows) and len(ids) <= 1024 * 1024:
        mask_values = _all_ones()[: len(ids)]
    else:
        mask_values = np.ones(len(ids), dtype=np.int8)
        mask_values[out[empty_rows]] = 0
    masks = pa.ListArray.from_arrays(offsets, pa.array(mask_values))
    return pa.table({"input_ids": values, "attention_mask": masks})
