"""Load repository-built, checksummed Linux libraries; callers compile source on unsupported hosts."""

import ctypes
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def prebuilt(name, folder):
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return None
    try:
        info = json.loads((ROOT / "build-manifest.json").read_text())[name]
        for filename, digest in info["source_sha256"].items():
            if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != digest:
                return None
        path = folder / (name + ".so")
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["library_sha256"]:
            return None
        return ctypes.CDLL(str(path))
    except (OSError, KeyError, ValueError):
        return None
