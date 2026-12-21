"""Layer 3 runtime: native batched execution, paged KV state, recurrence, and replay."""
from __future__ import annotations

import importlib
import sys

__all__: list[str] = []


def _bind_rust_extension():
    if 'infergen.runtime._native_rt' in sys.modules:
        return sys.modules['infergen.runtime._native_rt']
    try:
        ext = importlib.import_module('_native_rt')
    except ImportError:
        return None
    sys.modules['infergen.runtime._native_rt'] = ext
    return ext


_ext = _bind_rust_extension()
if _ext is not None:
    _native_rt = _ext
del _ext
