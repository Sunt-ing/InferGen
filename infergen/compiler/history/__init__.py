"""Causal history contraction, frontier folding, and history kernel synthesis."""
from infergen.compiler.capture.algebra_core import (
    Unsupported,
)
from infergen.compiler.region.capture import (
    FiniteDomainError,
)
from infergen.compiler.history.analysis import (
    EXCLUSION_TRANSCRIPTION,
    EXCLUSION_RESHAPE,
    COORDINATE_TRANSCRIPTION,
    DTYPE_SOURCE_ATTRIBUTE,
    DISCRETE_BOUND,
    uniform,
    block_overlay,
    block_size,
    block_ids,
    negative_infinity_literal,
    exclusion_threshold,
    transcription_operand,
    symbolic_shape,
    coordinate_value,
    exclusion_of,
    softmax_mask,
    logsumexp_source,
)
from infergen.compiler.history.frontier import (
    layout_axes,
    folded_history_root,
)
from infergen.compiler.history.synthesize import (
    synthesize_history,
    RowEvaluation,
    probe_operands,
    _subposition_factor,
    mask_band,
    frontier_demand,
)
from infergen.compiler.history.program import (
    HistoryProgram,
)

__all__ = [
    'COORDINATE_TRANSCRIPTION',
    'DISCRETE_BOUND',
    'DTYPE_SOURCE_ATTRIBUTE',
    'EXCLUSION_RESHAPE',
    'EXCLUSION_TRANSCRIPTION',
    'FiniteDomainError',
    'HistoryProgram',
    'RowEvaluation',
    'Unsupported',
    'block_ids',
    'block_overlay',
    'block_size',
    'coordinate_value',
    'exclusion_of',
    'exclusion_threshold',
    'folded_history_root',
    'frontier_demand',
    'layout_axes',
    'logsumexp_source',
    'mask_band',
    'negative_infinity_literal',
    'probe_operands',
    'softmax_mask',
    'symbolic_shape',
    'synthesize_history',
    'transcription_operand',
    'uniform',
]
