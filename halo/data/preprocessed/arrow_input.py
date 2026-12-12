"""Conservative local Parquet reader for an explicitly selected fast path."""

import hashlib
import os
import stat
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import xxhash
from datasets import Dataset

from halo.data.pipeline.coordinated_map import resolve_map_num_proc
from halo.data.preprocessed.parquet_native.parquet_pages import read_simple_string_parquet
from halo.env import env_int
from halo.hardware import available_cpu_count


def _detected_memory():
    """Available host memory bounded by the current cgroup's remaining allowance."""
    if sys.platform != "linux":
        return None
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        available = next(int(line.split()[1]) * 1024 for line in lines if line.startswith("MemAvailable:"))
        cgroups = Path("/proc/self/cgroup").read_text().splitlines()
        for line in cgroups:
            _, controllers, path = line.split(":", 2)
            if not controllers:
                group = Path("/sys/fs/cgroup") / path.lstrip("/")
                ceiling = (group / "memory.max").read_text().strip()
                if ceiling != "max":
                    available = min(available, max(0, int(ceiling) - int((group / "memory.current").read_text())))
                return available
            if "memory" in controllers.split(","):
                group = Path("/sys/fs/cgroup/memory") / path.lstrip("/")
                ceiling = int((group / "memory.limit_in_bytes").read_text())
                used = int((group / "memory.usage_in_bytes").read_text())
                return min(available, max(0, ceiling - used))
    except (OSError, ValueError, StopIteration):
        return None
    return None


def available_memory():
    """An explicit operator budget is useful on containers that hide cgroup memory counters."""
    explicit_mib = env_int("HALO_COLUMNAR_MEMORY_MIB", 0)
    detected = _detected_memory()
    if explicit_mib <= 0:
        return detected
    limit = explicit_mib * 1024**2
    return limit if detected is None else min(detected, limit)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _digest(source, size):
    source.seek(0)
    return xxhash.xxh3_128_hexdigest(memoryview(source.read_buffer(size)))


def try_local_parquet(path, *, text_field=None, on_chunk=None):
    """Return a Dataset for a supported local Parquet file, else None.

    Callers opt in by invoking this function. I/O failures after a file is opened
    propagate; unsupported metadata, unstable files and uncertain memory decline.
    """
    if not isinstance(path, (str, os.PathLike)):
        return None
    name = os.fspath(path)
    if not isinstance(name, str) or "://" in name or any(c in name for c in "*?[]"):
        return None
    source_path = Path(name)
    try:
        before = source_path.stat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(before.st_mode) or source_path.suffix.lower() != ".parquet":
        return None
    available = available_memory()
    if available is None or available <= 0:
        return None

    with pa.memory_map(str(source_path), "r") as source:
        try:
            parquet = pq.ParquetFile(source)
        except pa.ArrowInvalid:
            return None
        schema = parquet.schema_arrow
        # HF metadata can declare semantic types which a direct Dataset cannot reconstruct safely.
        if schema.metadata or len(set(schema.names)) != len(schema.names):
            return None
        if any(
            field.metadata
            or not (
                pa.types.is_string(field.type)
                or pa.types.is_large_string(field.type)
                or pa.types.is_boolean(field.type)
                or pa.types.is_integer(field.type)
                or pa.types.is_floating(field.type)
            )
            for field in schema
        ):
            return None
        total = sum(parquet.metadata.row_group(i).total_byte_size for i in range(parquet.num_row_groups))
        # Include decompression, Arrow and HF overhead, and leave most of the allowance untouched.
        if total < 0 or 4 * total + before.st_size > min(available // 3, 4 * 1024**3):
            return None
        if _identity(source_path.stat()) != _identity(before):
            return None
        digest = _digest(source, before.st_size)
        workers = min(available_cpu_count(), resolve_map_num_proc(None))
        table = read_simple_string_parquet(str(source_path), workers, text_field=text_field, on_chunk=on_chunk)
        if table is None:
            table = parquet.read(use_threads=True)
        if _identity(source_path.stat()) != _identity(before):
            return None
        if digest != _digest(source, before.st_size) or _identity(source_path.stat()) != _identity(before):
            return None
        # Content and schema determine the fingerprint; no path or workload-specific key is used.
        fingerprint = hashlib.sha256(("halo-local-parquet-v1:" + digest).encode()).hexdigest()[:16]
        return Dataset(table, fingerprint=fingerprint)
