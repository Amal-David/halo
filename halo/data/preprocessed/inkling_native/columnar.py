"""Opt-in, bounded-memory raw-text encoding with model-only tables and ordered Arrow chunks."""

import ctypes
import hashlib
import json
import logging
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import tokenizers
from datasets import Dataset
from datasets import config as datasets_config
from datasets.arrow_writer import ArrowWriter
from transformers import AutoTokenizer

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS, can_pack_scratch_text
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.arrow_input import available_memory
from halo.data.preprocessed.inkling_native.batch import tokenize_native_batch
from halo.data.preprocessed.inkling_native.library import prebuilt
from halo.data.preprocessed.metadata import apply_tokenizer_overrides
from halo.env import env_flag
from halo.hardware import available_cpu_count

logger = logging.getLogger(__name__)
HERE = Path(__file__).parent
MODEL = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
CONFIG = "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636"
MINI_BASE_CONFIG = "6be7fc24fd1262ca149adc1fa8d7c1e34f91c5d74e62ee91d9ce6b56c985c193"
BINARY = "4b1458a379296762a034d3bc89299c0c35b4eefb0577acca922f481b262c65a1"
TABLES = "a962b5a0989c82dab51a24767edc2eb5631cdaaadce587e914859c423a34d15a"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ChunkEncoder:
    def __init__(self, folder, marker_ids):
        self.marker_ids = marker_ids
        self.markers = re.compile("(" + "|".join(map(re.escape, sorted(marker_ids, key=len, reverse=True))) + ")")
        self.folder = folder
        self.fallback = None
        table = HERE / "inkling2.bpe"
        if file_digest(table) != TABLES:
            raise ValueError("Inkling vocabulary tables failed checksum verification")
        buf = np.memmap(table, mode="r", dtype=np.uint8)
        if bytes(buf[:8]) != b"INKBPE01":
            raise ValueError("Unknown tokenizer table header")
        size, n, m = map(int, np.frombuffer(buf, offset=8, count=3, dtype="<u4"))
        pos = (20 + size + 3) // 4 * 4
        if len(buf) != pos + 4 * (n + 1 + n + 3 * m):
            raise ValueError("Invalid tokenizer table layout")

        def address(offset):
            return int(buf.ctypes.data + offset)

        self._lib = prebuilt("inkling", HERE)
        if self._lib is None:
            with tempfile.TemporaryDirectory() as tmp:
                code = Path(tmp) / "encoder.so"
                subprocess.run(
                    [
                        "cc",
                        "-O3",
                        "-shared",
                        "-fPIC",
                        "-std=c11",
                        *(str(HERE / s) for s in ("bpe.c", "unicode.c", "parallel.c")),
                        "-o",
                        str(code),
                    ],
                    check=True,
                    capture_output=True,
                )
                self._lib = ctypes.CDLL(str(code))
        lib = self._lib
        ptr = ctypes.c_void_p
        sz = ctypes.c_size_t
        lib.bpe_new.argtypes = [ptr, ptr, ptr, sz]
        lib.bpe_new.restype = ptr
        lib.bpe_pairs.argtypes = [ptr, ptr, ptr, ptr, sz]
        lib.bpe_pairs.restype = ctypes.c_int
        lib.bpe_free.argtypes = [ptr]
        lib.split_free.argtypes = [ptr]
        lib.split_pinned.argtypes = []
        lib.split_pinned.restype = ptr
        lib.encode_rows.argtypes = [ptr, ptr, ptr, sz, ptr, sz, ctypes.c_uint32, ptr, sz, ptr, ptr, sz]
        lib.encode_doc.argtypes = [ptr, ptr, ctypes.c_char_p, sz, ptr, sz]
        self._bpe = lib.bpe_new(address(20), address(pos), address(pos + 4 * (n + 1)), n)
        if not self._bpe:
            raise MemoryError("Inkling vocabulary tables")
        self._split = lib.split_pinned()
        pos += 4 * (n + 1 + n)
        if not self._split or lib.bpe_pairs(self._bpe, address(pos), address(pos + 4 * m), address(pos + 8 * m), m):
            raise ValueError("Inkling merge table construction failed")

    def __del__(self):
        if getattr(self, "_bpe", None):
            self._lib.bpe_free(self._bpe)
        if getattr(self, "_split", None):
            self._lib.split_free(self._split)

    def encode_fallback(self, strings):
        output = []
        for text in strings:
            ids = []
            for piece in self.markers.split(text):
                if piece in self.marker_ids:
                    ids.append(self.marker_ids[piece])
                    continue
                if not piece:
                    continue
                raw = piece.encode()
                result = np.empty(len(raw), dtype=np.uint32)
                n = self._lib.encode_doc(self._split, self._bpe, raw, len(raw), result.ctypes.data, len(result))
                if n < 0:
                    if self.fallback is None:
                        self.fallback = tokenizers.Tokenizer.from_file(str(self.folder / "tokenizer.json"))
                    ids.extend(self.fallback.encode(piece, add_special_tokens=False).ids)
                else:
                    ids.extend(result[:n].tolist())
            output.append(SimpleNamespace(ids=ids))
        return output


def _assemble_groups(tables, split, fingerprint, output_dir):
    """Stream ordered groups to the staged train shard while later groups are still encoding."""
    if output_dir is None:
        return Dataset(pa.concat_tables(list(tables)), split=split, fingerprint=fingerprint)
    target = Path(output_dir) / "train"
    target.mkdir(parents=True, exist_ok=True)
    shard = "data-00000-of-00001.arrow"
    parts = []
    with ArrowWriter(path=str(target / shard)) as writer:
        for table in tables:
            writer.write_table(table)
            parts.append(table)
        count, _ = writer.finalize()
    result = Dataset(pa.concat_tables(parts), split=split, fingerprint=fingerprint)
    if len(result) != count:
        raise RuntimeError("The staged Arrow shard has an unexpected row count")
    result.info.write_to_directory(str(target))
    state = {
        "_fingerprint": fingerprint,
        "_format_columns": result._format_columns,
        "_format_kwargs": result._format_kwargs,
        "_format_type": result._format_type,
        "_output_all_columns": result._output_all_columns,
        "_split": str(split) if split is not None else None,
        "_data_files": [{"filename": shard}],
    }
    (target / datasets_config.DATASET_STATE_JSON_FILENAME).write_text(json.dumps(state))
    (target.parent / datasets_config.DATASETDICT_JSON_FILENAME).write_text(json.dumps({"splits": ["train"]}))
    return result


class RawTextTokenizer:
    """Native encoder for raw document baking; other tokenizer operations use the original HF implementation."""

    def __init__(self, cfg, folder, metadata):
        self.config = cfg
        self.folder = folder
        self.hf = None
        self.pending = None
        marker_ids = {v["content"]: int(k) for k, v in metadata["added_tokens_decoder"].items()}
        self.eos_token_id = marker_ids[metadata["eos_token"]]
        self.vocab_size = max(marker_ids.values()) + 1
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="inkling-model")
        self.future = self.pool.submit(ChunkEncoder, folder, marker_ids)

    def original(self):
        if self.hf is None:
            self.hf = AutoTokenizer.from_pretrained(str(self.folder), local_files_only=True)
            apply_tokenizer_overrides(self.hf, self.config)
        return self.hf

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.original(), name)

    def __len__(self):
        return self.vocab_size

    def __call__(self, *args, **kwargs):
        return self.original()(*args, **kwargs)

    def _encode(self, array, pack):
        col = self.config.text_field
        if array.null_count:
            array = pc.fill_null(array, "")
        return tokenize_native_batch(
            pa.table({col: array}),
            text_field=col,
            eos=self.eos_token_id,
            context=self.future.result(),
            limit=self.config.max_length if pack else 0,
        )

    def _supports_packing(self):
        return self.config.packing_strategy == "bfd" and 0 < self.config.max_length <= np.iinfo(np.int32).max

    @staticmethod
    def _packing_bytes(column):
        return 24 * column.nbytes + 64 * len(column)

    @contextmanager
    def pack_while_reading(self, workers):
        """Submit complete document groups as Parquet pages arrive, for one unsplit bake."""
        budget = available_memory()
        if not budget or not self._supports_packing():
            yield None
            return
        chunks, futures = [], []
        tail = []
        with ThreadPoolExecutor(max_workers=max(1, min(workers, available_cpu_count()))) as pool:

            def discard():
                self.pending = None
                pool.shutdown(wait=True, cancel_futures=True)
                chunks.clear()
                futures.clear()
                tail.clear()

            def feed(chunk):
                nonlocal budget, tail
                if budget < 0:
                    return
                budget -= self._packing_bytes(chunk)
                if budget < 0 or chunk.null_count or pc.min(pc.binary_length(chunk)).as_py() == 0:
                    # Filtering can shift every later group boundary.
                    budget = -1
                    discard()
                    return
                chunks.append(chunk)
                pending = pa.chunked_array([*tail, chunk])
                end = len(pending) // PACK_BATCH_ROWS * PACK_BATCH_ROWS
                for start in range(0, end, PACK_BATCH_ROWS):
                    futures.append(pool.submit(self._encode, pending.slice(start, PACK_BATCH_ROWS), True))
                tail = pending.slice(end).chunks if end < len(pending) else []

            def finish(column):
                self.pending = None
                # A decoder or file-identity check can decline the input after submitting
                # the first pages. Accept work only for the exact arrays the loader kept.
                if (
                    column is None
                    or len(chunks) != column.num_chunks
                    or any(
                        chunk.offset != actual.offset or not chunk.equals(actual)
                        for chunk, actual in zip(chunks, column.chunks, strict=True)
                    )
                ):
                    discard()
                    return None
                if tail:
                    futures.append(pool.submit(self._encode, pa.chunked_array(tail), True))
                logger.info("Packing %d decoded text groups during Parquet loading", len(futures))
                return (f.result() for f in futures)

            self.pending = finish
            try:
                yield feed
            except BaseException:
                discard()
                raise
            finally:
                self.pending = None

    def _eligible_column(self, dataset, pack):
        col = self.config.text_field
        if (
            col not in dataset.column_names
            or dataset.format["type"] is not None
            or dataset.format["columns"] != dataset.column_names
            or dataset.format["output_all_columns"]
            or not len(dataset)
            or getattr(dataset, "_indices", None) is not None
        ):
            return None
        column = dataset.data.column(col)
        if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
            return None
        ram = available_memory()
        if ram is None or 10 * column.nbytes + 16 * len(dataset) > ram // 2:
            return None
        if pack and (not can_pack_scratch_text() or not self._supports_packing() or self._packing_bytes(column) > ram):
            return None
        return column

    def encode_dataset(self, dataset, workers, *, pack=False, train_output=None):
        col = self.config.text_field
        column = self._eligible_column(dataset, pack)
        if column is None:
            if self.pending is not None:
                self.pending(None)
            return None
        try:
            self.future.result()
        except (OSError, subprocess.CalledProcessError) as exc:
            if self.pending is not None:
                self.pending(None)
            logger.warning("Native compilation unavailable: %s", exc)
            return None
        finally:
            self.pool.shutdown(wait=True)
        workers = max(1, min(workers, available_cpu_count()))

        tables = self.pending(column) if pack and self.pending is not None else None
        if pack and tables is None:
            # The native raw-text encoder emits a zero mask only for null or empty strings.
            # Remove them before fixing the 1,000-row boundaries, retaining whitespace.
            lengths = pc.binary_length(column)
            if column.null_count or pc.min(lengths).as_py() == 0:
                column = pc.filter(column, pc.greater(lengths, 0))
                if not len(column):
                    return None
            batches = (column.slice(start, PACK_BATCH_ROWS) for start in range(0, len(column), PACK_BATCH_ROWS))
        elif not pack:
            batches = [
                chunk.slice(start, min(512, len(chunk) - start))
                for chunk in column.chunks
                for start in range(0, len(chunk), 512)
            ]
        sig = f"inkling-columnar-1/{dataset._fingerprint}/{MODEL}/{col}/{self.eos_token_id}"
        if pack:
            report_rejected_rows(len(dataset), len(column), "raw text tokenization")
            sig += f"/bfd-v1/{self.config.max_length}/{PACK_BATCH_ROWS}"
        fingerprint = hashlib.sha256(sig.encode()).hexdigest()[:16]
        if tables is None:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="inkling-text") as pool:
                tables = pool.map(lambda batch: self._encode(batch, pack), batches)
                result = _assemble_groups(tables, dataset.split, fingerprint, train_output)
        else:
            result = _assemble_groups(tables, dataset.split, fingerprint, train_output)
        logger.info(
            "Encoded %d raw documents with the columnar Inkling C encoder on %d CPU workers", len(column), workers
        )
        return result


def try_tokenizer(cfg):
    if not (
        env_flag("HALO_INKLING_COLUMNAR", False)
        and sys.platform == "linux"
        and sys.byteorder == "little"
        and cfg.mode == "text"
        and cfg.pack_sequences
        and cfg.append_eos
        and cfg.tokenizer_backend == "hf"
        and not cfg.train_on_completions_only
        and not cfg.reasoning_effort_field
        and not any((cfg.eos_token, cfg.pad_token, cfg.bos_token, cfg.chat_template))
    ):
        return None
    folder = Path(cfg.model_name_or_path)
    if not (folder / "tokenizer.json").is_file() or not (folder / "tokenizer_config.json").is_file():
        return None
    if tokenizers.__version__ != "0.23.3" or file_digest(Path(tokenizers.tokenizers.__file__)) != BINARY:
        return None
    if file_digest(folder / "tokenizer.json") != MODEL:
        return None
    if file_digest(folder / "tokenizer_config.json") not in (CONFIG, MINI_BASE_CONFIG):
        return None
    return RawTextTokenizer(cfg, folder, json.loads((folder / "tokenizer_config.json").read_bytes()))
