"""Continuous-batching native runtime engine."""
from infergen.runtime.batch.eligibility import (
    can_batch_program,
)
from infergen.runtime.batch.engine import (
    NativeBatchEngine,
)

__all__ = [
    'NativeBatchEngine',
    'can_batch_program',
]
