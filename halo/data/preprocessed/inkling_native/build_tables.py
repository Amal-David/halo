"""Compile only the public Inkling vocabulary and ordered merge rules into fixed-width columns."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PIN = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


def build(source, target):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Unsupported tokenizer")
    cfg = json.loads(raw)
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    hidden = [i for i in range(256) if i not in visible]
    inverse = dict(zip(visible + list(range(256, 256 + len(hidden))), visible + hidden, strict=True))
    vocab = cfg["model"]["vocab"]
    rules = cfg["model"]["merges"]
    blob = "".join(vocab).translate(inverse).encode("latin1")
    offsets = np.empty(len(vocab) + 1, dtype="<u4")
    offsets[0] = 0
    np.cumsum(np.fromiter(map(len, vocab), dtype="<u4", count=len(vocab)), out=offsets[1:])
    with target.open("wb") as f:
        np.frombuffer(b"INKBPE01", dtype="u1").tofile(f)
        np.array([len(blob), len(vocab), len(rules)], dtype="<u4").tofile(f)
        f.write(blob)
        f.write(bytes((-f.tell()) % 4))
        offsets.tofile(f)
        np.fromiter(vocab.values(), dtype="<u4", count=len(vocab)).tofile(f)
        for i in (0, 1, 2):
            np.fromiter(
                (vocab[x[i]] if i < 2 else vocab[x[0] + x[1]] for x in rules), dtype="<u4", count=len(rules)
            ).tofile(f)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
