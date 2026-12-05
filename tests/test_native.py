"""The C scorer must agree exactly with NumPy. Builds the library if a compiler is available."""

import importlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
LIB = ROOT / "build" / "libfastscore.so"


@pytest.fixture(scope="module")
def native():
    if not LIB.exists():
        cc = shutil.which("cc") or shutil.which("gcc")
        if not cc:
            pytest.skip("no C compiler available")
        LIB.parent.mkdir(exist_ok=True)
        subprocess.run(
            [cc, "-O3", "-shared", "-fPIC", "-o", str(LIB), str(ROOT / "native" / "fastscore.c")], check=True
        )
    import app.retrieval.native as mod

    return importlib.reload(mod)


def test_native_matches_numpy(native):
    assert native.native_available()
    rng = np.random.default_rng(7)
    m = rng.standard_normal((300, 64)).astype(np.float32)
    q = rng.standard_normal(64).astype(np.float32)
    fast, ref = native.scores(m, q), native.scores(m, q, use_native=False)
    assert np.allclose(fast, ref, atol=1e-4)


def test_native_top_k_matches_argsort(native):
    rng = np.random.default_rng(11)
    v = rng.standard_normal(500).astype(np.float32)
    assert native.top_k(v, 10) == native.top_k(v, 10, use_native=False)
    assert native.top_k(v[:3], 10) == native.top_k(v[:3], 10, use_native=False)
