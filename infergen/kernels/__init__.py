"""Layer 0 pure compute kernels and custom ops (zero imports from upper infergen layers)."""
from infergen.kernels.device import (
    _DEV_PROPS_CACHE,
    _HAS_TRITON,
    _HAS_TRITON_PDL,
    device_props,
    device_sm_count,
    device_smem_optin,
    num_stages_for_smem,
)
from infergen.kernels.kv_decode import (
    _native_causal_chunk_sdpa_op,
    native_causal_chunk_sdpa,
)
from infergen.kernels.recurrence import (
    _gated_delta_recurrence_triton_impl,
    _native_lightning_recurrence_op,
    gated_delta_recurrence_triton,
    lightning_recurrence_triton,
    native_varlen_gated_delta_recurrence,
)
from infergen.kernels.moe_gemm import (
    _native_grouped_moe_swiglu_op,
    native_grouped_moe_mlp,
    native_grouped_moe_swiglu,
)
from infergen.kernels.affine_scan import (
    _affine_reduction,
    affine_elementwise,
    affine_reduction,
)
from infergen.kernels.fused_ops import (
    native_add_rms_norm,
    native_gpu_decode_advance,
    native_relu_sq,
    native_rope_half,
    native_slot_conv1d_step,
    native_swiglu,
)
from infergen.kernels.fused_norms import (
    native_add_rms_norm_ext,
    native_gated_rms_norm,
    native_geglu,
    native_rms_norm_ext,
)
from infergen.kernels.chunk_gated_delta import (
    native_chunk_gated_delta_varlen,
    native_gated_delta_slot_step_fused,
)
from infergen.kernels.chunk_ssm import (
    native_block_scan_slot_step_fused,
    native_chunk_ssm_varlen,
)
from infergen.kernels.varlen_prefill import (
    native_varlen_causal_conv1d,
    native_varlen_causal_sdpa,
    native_varlen_causal_shift,
    native_varlen_kv_deposit,
    native_varlen_ring_deposit,
)
import infergen.kernels.custom_ops as _custom_ops  # noqa: F401 - register infergen::native_* ops

__all__ = [
    '_DEV_PROPS_CACHE',
    '_HAS_TRITON',
    '_HAS_TRITON_PDL',
    '_affine_reduction',
    'affine_elementwise',
    'affine_reduction',
    'device_props',
    'gated_delta_recurrence_triton',
    'lightning_recurrence_triton',
    'native_add_rms_norm',
    'native_add_rms_norm_ext',
    'native_block_scan_slot_step_fused',
    'native_causal_chunk_sdpa',
    'native_chunk_gated_delta_varlen',
    'native_chunk_ssm_varlen',
    'native_gated_delta_slot_step_fused',
    'native_gated_rms_norm',
    'native_geglu',
    'native_gpu_decode_advance',
    'native_grouped_moe_mlp',
    'native_grouped_moe_swiglu',
    'native_relu_sq',
    'native_rms_norm_ext',
    'native_rope_half',
    'native_slot_conv1d_step',
    'native_swiglu',
    'native_varlen_causal_conv1d',
    'native_varlen_causal_sdpa',
    'native_varlen_causal_shift',
    'native_varlen_gated_delta_recurrence',
    'native_varlen_kv_deposit',
    'native_varlen_ring_deposit',
    'num_stages_for_smem',
]
