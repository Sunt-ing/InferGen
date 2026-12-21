"""Captured scan transitions, short-conv/ring kernels, and recurrence lowering."""
from infergen.kernels.affine_scan import (
    _affine_reduction,
    affine_elementwise,
    affine_reduction,
)
from infergen.acceleration.recurrence.short_conv_kernels import (
    check_scan_state,
    _check_finite_output,
    build_history_meta,
    _unpack_history_meta,
    _can_use_triton_sdpa,
    fused_gated_short_conv_prefill,
    fused_gated_short_conv_decode,
)
from infergen.acceleration.recurrence.ring_sdpa_kernels import (
    _triton_ring_sdpa_decode,
)
from infergen.acceleration.recurrence.window_sdpa import (
    _sdpa_batched_decode,
    _run_history_segment,
)
from infergen.acceleration.recurrence.scan_lowering import (
    ScanReference,
    _install_scan_node,
    lower_scans,
    lower_delays,
    lower_convolutions,
    lower_cumulative,
    _supports_convolution,
    _supports_compiled_recurrence,
)
from infergen.acceleration.recurrence.engine_scan import (
    engine_scan,
)
from infergen.acceleration.recurrence.summary_lowering import (
    lower_summaries,
    install_symbolic_state,
    lower_solves,
)

__all__ = [
    'ScanReference',
    'affine_elementwise',
    'affine_reduction',
    'build_history_meta',
    'check_scan_state',
    'engine_scan',
    'fused_gated_short_conv_decode',
    'fused_gated_short_conv_prefill',
    'install_symbolic_state',
    'lower_convolutions',
    'lower_cumulative',
    'lower_delays',
    'lower_scans',
    'lower_solves',
    'lower_summaries',
]
