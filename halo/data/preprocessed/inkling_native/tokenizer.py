"""Native vocabulary and merge tables for the pinned Inkling tokenizer."""

import ctypes
import json

import numpy as np
from tokenizers import Tokenizer

_U32_PTR = ctypes.POINTER(ctypes.c_uint32)


def _byte_decoder():
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    remaining = [value for value in range(256) if value not in visible]
    return dict(zip(map(chr, visible + list(range(256, 256 + len(remaining)))), visible + remaining, strict=True))


class NativeTokenizer:
    """One worker owns an encoder; unsupported tokenizer files always use Hugging Face."""

    def __init__(self, serialized, library):
        self._lib = None
        self._bpe = None
        self._split = None
        self._serialized = serialized
        self._fallback = None
        config = json.loads(serialized)
        lib = ctypes.CDLL(str(library))
        lib.bpe_new.argtypes = [ctypes.c_void_p, _U32_PTR, _U32_PTR, ctypes.c_size_t]
        lib.bpe_new.restype = ctypes.c_void_p
        lib.bpe_pairs.argtypes = [ctypes.c_void_p, _U32_PTR, _U32_PTR, _U32_PTR, ctypes.c_size_t]
        lib.bpe_pairs.restype = ctypes.c_int
        lib.bpe_free.argtypes = [ctypes.c_void_p]
        lib.bpe_free.restype = None
        lib.split_new.argtypes = [ctypes.c_char_p]
        lib.split_new.restype = ctypes.c_void_p
        lib.split_free.argtypes = [ctypes.c_void_p]
        lib.split_free.restype = None
        lib.encode_doc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            _U32_PTR,
            ctypes.c_size_t,
        ]
        lib.encode_doc.restype = ctypes.c_int
        self._lib = lib

        vocab = config["model"]["vocab"]
        decode = _byte_decoder()
        translations = {ord(ch): value for ch, value in decode.items()}
        blob = "".join(vocab).translate(translations).encode("latin1")
        offsets = np.empty(len(vocab) + 1, dtype=np.uint32)
        offsets[0] = 0
        np.cumsum(np.fromiter(map(len, vocab), dtype=np.uint32, count=len(vocab)), out=offsets[1:])
        ids = np.fromiter(vocab.values(), dtype=np.uint32, count=len(vocab))
        packed = ctypes.c_char_p(blob)
        self._bpe = lib.bpe_new(packed, offsets.ctypes.data_as(_U32_PTR), ids.ctypes.data_as(_U32_PTR), len(ids))
        if not self._bpe:
            raise RuntimeError("native tokenizer vocabulary initialization failed")
        try:
            merges = config["model"]["merges"]
            left = np.fromiter((vocab[a] for a, _ in merges), dtype=np.uint32, count=len(merges))
            right = np.fromiter((vocab[b] for _, b in merges), dtype=np.uint32, count=len(merges))
            result = np.fromiter((vocab[a + b] for a, b in merges), dtype=np.uint32, count=len(merges))
            if lib.bpe_pairs(
                self._bpe,
                left.ctypes.data_as(_U32_PTR),
                right.ctypes.data_as(_U32_PTR),
                result.ctypes.data_as(_U32_PTR),
                len(merges),
            ):
                raise RuntimeError("native tokenizer merge initialization failed")
            regex = config["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
            self._split = lib.split_new(regex.encode("utf-8"))
            if not self._split:
                raise RuntimeError("native tokenizer regex initialization failed")
        except BaseException:
            self.close()
            raise

    def encode_fallback(self, strings):
        if self._fallback is None:
            self._fallback = Tokenizer.from_str(self._serialized)
        return self._fallback.encode_batch_fast(strings, add_special_tokens=False)

    def close(self):
        if self._split:
            self._lib.split_free(self._split)
            self._split = None
        if self._bpe:
            self._lib.bpe_free(self._bpe)
            self._bpe = None

    def __del__(self):
        self.close()
