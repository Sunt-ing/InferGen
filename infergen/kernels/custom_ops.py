"""Registration shim for all Layer 0 infergen::native_* custom ops."""
import infergen.kernels.kv_decode as _kv_decode  # noqa: F401
import infergen.kernels.kv_write as _kv_write  # noqa: F401
import infergen.kernels.recurrence as _recurrence  # noqa: F401
import infergen.kernels.fused_norms as _fused_norms  # noqa: F401
import infergen.kernels.fused_ops as _fused_ops  # noqa: F401
import infergen.kernels.chunk_gated_delta as _chunk_gated_delta  # noqa: F401
import infergen.kernels.chunk_ssm as _chunk_ssm  # noqa: F401
import infergen.kernels.moe_gemm as _moe_gemm  # noqa: F401
import infergen.kernels.varlen_prefill as _varlen_prefill  # noqa: F401
