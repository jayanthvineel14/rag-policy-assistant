"""Optional C acceleration for vector scoring, with a NumPy fallback.

`make native` builds build/libfastscore.so. When it is present, scoring uses
it; otherwise NumPy gives identical results.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_LIB_PATH = Path(os.getenv("FASTSCORE_LIB", Path(__file__).resolve().parents[2] / "build" / "libfastscore.so"))
_lib: ctypes.CDLL | None = None

if _LIB_PATH.exists():
    _lib = ctypes.CDLL(str(_LIB_PATH))
    _f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    _i64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    _lib.score_all.argtypes = [_f32, _f32, ctypes.c_size_t, ctypes.c_size_t, _f32]
    _lib.score_all.restype = None
    _lib.top_k.argtypes = [_f32, ctypes.c_size_t, ctypes.c_size_t, _i64]
    _lib.top_k.restype = ctypes.c_size_t


def native_available() -> bool:
    return _lib is not None


def scores(matrix: np.ndarray, query: np.ndarray, use_native: bool = True) -> np.ndarray:
    if use_native and _lib is not None:
        m = np.ascontiguousarray(matrix, dtype=np.float32)
        q = np.ascontiguousarray(query, dtype=np.float32)
        out = np.empty(m.shape[0], dtype=np.float32)
        _lib.score_all(m, q, m.shape[0], m.shape[1], out)
        return out
    return (matrix @ query).astype(np.float32)


def top_k(values: np.ndarray, k: int, use_native: bool = True) -> list[int]:
    k = min(k, len(values))
    if use_native and _lib is not None and k > 0:
        v = np.ascontiguousarray(values, dtype=np.float32)
        idx = np.zeros(k, dtype=np.int64)
        n = _lib.top_k(v, len(v), k, idx)
        return idx[:n].tolist()
    return np.argsort(-values, kind="stable")[:k].tolist()
