"""Continuous-batching eligibility checker."""
from __future__ import annotations

from infergen.runtime.batch.helpers import _unwrap_program


def can_batch_program(program) -> bool:
    """Return True if program can execute with NativeBatchEngine continuous batching."""
    from infergen.runtime.batch.step_codegen import _compile_batch_step
    return _compile_batch_step(_unwrap_program(program), 1, head=None, parallel_linears=({}, set())) is not None
