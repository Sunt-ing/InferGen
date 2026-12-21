"""Pure-Triton zero-gather, zero-scatter grouped MoE kernels and SwiGLU custom op."""
from __future__ import annotations
import torch

from infergen.kernels.device import (
    _HAS_TRITON, _PDL_OFF, _PDL_ON, device_props, num_stages_for_smem, tl, triton,
)

if _HAS_TRITON:
    @triton.jit
    def _native_moe_tile_table_kernel(
        counts_ptr, starts_ptr,
        tile_expert_ptr, tile_start_ptr, tile_end_ptr,
        num_experts, max_tiles,
        BLOCK_M: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        t_idx = 0
        for e in range(0, num_experts):
            c = tl.load(counts_ptr + e).to(tl.int32)
            if c > 0:
                s = tl.load(starts_ptr + e).to(tl.int32)
                off = 0
                while off < c:
                    end = tl.minimum(s + off + BLOCK_M, s + c)
                    tl.store(tile_expert_ptr + t_idx, e)
                    tl.store(tile_start_ptr + t_idx, s + off)
                    tl.store(tile_end_ptr + t_idx, end)
                    t_idx += 1
                    off += BLOCK_M
        while t_idx < max_tiles:
            tl.store(tile_expert_ptr + t_idx, -1)
            t_idx += 1
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _native_moe_gemm_kernel(
        x_ptr, w_ptr, scale_ptr, tok_idx_ptr, out_ptr,
        tile_expert_ptr, tile_start_ptr, tile_end_ptr,
        K, N_out,
        sx_m, sx_k, sw_e, sw_k, sw_n, so_m, so_n,
        bias_ptr, sb_e, sb_n,
        HAS_SCALE: tl.constexpr, GATHER_IN: tl.constexpr, ATOMIC_OUT: tl.constexpr,
        USE_FP32_DOT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr, LAUNCH_PDL: tl.constexpr, HAS_BIAS: tl.constexpr = False,
    ):
        pid_t, pid_n = tl.program_id(0), tl.program_id(1)
        offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = offs_n < N_out
        offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        expert = tl.load(tile_expert_ptr + pid_t).to(tl.int64)
        if expert < 0:
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        t_start = tl.load(tile_start_ptr + pid_t).to(tl.int64)
        t_end = tl.load(tile_end_ptr + pid_t).to(tl.int64)

        offs_m = t_start + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = offs_m < t_end
        if GATHER_IN or ATOMIC_OUT:
            tok_rows = tl.load(tok_idx_ptr + offs_m, mask=m_mask, other=0).to(tl.int64)
        x_row_ptrs = x_ptr + (tok_rows if GATHER_IN else offs_m) * sx_m

        w_base = w_ptr + expert * sw_e
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            k_mask = k_idx < K
            x_tile = tl.load(x_row_ptrs[:, None] + k_idx[None, :] * sx_k, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(w_base + k_idx[:, None] * sw_k + offs_n[None, :] * sw_n, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
            if USE_FP32_DOT:
                acc += tl.dot(x_tile.to(tl.float32), w_tile.to(tl.float32), input_precision='ieee', out_dtype=tl.float32)
            else:
                acc += tl.dot(x_tile, w_tile, out_dtype=tl.float32)

        if HAS_BIAS:
            b_vec = tl.load(bias_ptr + expert * sb_e + offs_n * sb_n, mask=n_mask, other=0.0).to(tl.float32)
            acc += b_vec[None, :]
        if HAS_SCALE:
            s_vec = tl.load(scale_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
            acc *= s_vec[:, None]

        if ATOMIC_OUT:
            tl.atomic_add(out_ptr + tok_rows[:, None] * so_m + offs_n[None, :] * so_n, acc, mask=m_mask[:, None] & n_mask[None, :])
        else:
            tl.store(out_ptr + offs_m[:, None] * so_m + offs_n[None, :] * so_n, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _native_moe_decode_gemv_kernel(
        x_ptr, w_ptr, scale_ptr, ids_ptr, out_ptr,
        K_DIM, N_OUT, sx_t, sx_k, sw_e, sw_n, sw_k, so_t, so_n,
        TOPK: tl.constexpr, HAS_SCALE: tl.constexpr, GATHER_IN: tl.constexpr,
        ATOMIC_OUT: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        row, pid_n = tl.program_id(0), tl.program_id(1)
        row64, tok64 = row.to(tl.int64), (row // TOPK).to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        eid = tl.load(ids_ptr + row64).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask, offs_n64 = offs_n < N_OUT, offs_n.to(tl.int64)
        x_base = x_ptr + (tok64 if GATHER_IN else row64) * sx_t
        w_base = w_ptr + eid * sw_e + offs_n64[:, None] * sw_n
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K_DIM, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask, offs_k64 = offs_k < K_DIM, offs_k.to(tl.int64)
            x_vec = tl.load(x_base + offs_k64 * sx_k, mask=k_mask, other=0.0).to(tl.float32)
            w_tile = tl.load(w_base + offs_k64[None, :] * sw_k, mask=n_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(w_tile * x_vec[None, :], axis=1)
        if HAS_SCALE:
            acc = acc * tl.load(scale_ptr + row64).to(tl.float32)
        if ATOMIC_OUT:
            tl.atomic_add(out_ptr + tok64 * so_t + offs_n64 * so_n, acc, mask=n_mask)
        else:
            tl.store(out_ptr + row64 * so_t + offs_n64 * so_n, acc.to(out_ptr.dtype.element_ty), mask=n_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _alloc_gemm2_out(n_tokens: int, m_total: int, d_out: int, device: torch.device, use_atomic_out: bool):
    if use_atomic_out:
        out = torch.zeros((n_tokens, d_out), dtype=torch.float32, device=device)
        return out, out
    return None, torch.empty((m_total, d_out), dtype=torch.float32, device=device)


def _moe_decode_gemv(flat, ids, weights, w1, w2, activation, n_tokens, k, d_in, h1, h2, d_out, use_fp32_dot, use_pdl, pdl_kw):
    m_total = n_tokens * k
    x_in = flat if flat.stride(1) == 1 else flat.contiguous()
    ids_c = ids.reshape(-1).contiguous()
    w_flat = weights.reshape(-1).contiguous()
    block_n, block_k = (16, 64) if not use_fp32_dot else (16, 32)
    hidden = torch.empty((m_total, h1), dtype=flat.dtype, device=flat.device)
    _native_moe_decode_gemv_kernel[(m_total, triton.cdiv(h1, block_n))](
        x_in, w1, w_flat, ids_c, hidden, d_in, h1,
        x_in.stride(0), x_in.stride(1), w1.stride(0), w1.stride(1), w1.stride(2),
        hidden.stride(0), hidden.stride(1),
        TOPK=k, HAS_SCALE=False, GATHER_IN=True, ATOMIC_OUT=False,
        BLOCK_N=block_n, BLOCK_K=block_k, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    hidden = activation(hidden)
    if not hidden.is_contiguous():
        hidden = hidden.contiguous()
    use_atomic_out = (not use_fp32_dot) and (not torch.are_deterministic_algorithms_enabled())
    out, gemm2_out = _alloc_gemm2_out(n_tokens, m_total, d_out, flat.device, use_atomic_out)
    _native_moe_decode_gemv_kernel[(m_total, triton.cdiv(d_out, block_n))](
        hidden, w2, w_flat, ids_c, gemm2_out, h2, d_out,
        hidden.stride(0), hidden.stride(1), w2.stride(0), w2.stride(1), w2.stride(2),
        gemm2_out.stride(0), gemm2_out.stride(1),
        TOPK=k, HAS_SCALE=True, GATHER_IN=False, ATOMIC_OUT=use_atomic_out,
        BLOCK_N=block_n, BLOCK_K=block_k, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    if not use_atomic_out:
        out = gemm2_out.view(n_tokens, k, d_out).sum(dim=1)
    return out.to(flat.dtype)


def native_grouped_moe_mlp(
    flat, ids, weights, w1, w2, activation, *,
    bias1=None, bias2=None, w1_transposed=False, w2_transposed=False, allow_gemv=True,
):
    """Zero-gather, zero-scatter fused Triton grouped MoE (supports optional bias & transposed weights)."""
    n_tokens, k = ids.shape
    num_experts = w1.shape[0]
    d_in = flat.shape[-1]
    h1 = w1.shape[2] if w1_transposed else w1.shape[1]
    h2 = w2.shape[1] if w2_transposed else w2.shape[2]
    d_out = w2.shape[2] if w2_transposed else w2.shape[1]
    if n_tokens == 0:
        return flat.new_zeros((0, d_out))
    if (_HAS_TRITON and flat.is_cuda
            and flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and w1.dtype == flat.dtype and w2.dtype == flat.dtype):
        m_total = n_tokens * k
        use_fp32_dot = (flat.dtype == torch.float32)
        _, smem_optin, use_pdl = device_props(flat.device)
        pdl_kw = _PDL_ON if use_pdl else _PDL_OFF
        if allow_gemv and n_tokens <= 4 and bias1 is None and bias2 is None and not w1_transposed and not w2_transposed:
            return _moe_decode_gemv(flat, ids, weights, w1, w2, activation, n_tokens, k, d_in, h1, h2, d_out, use_fp32_dot, use_pdl, pdl_kw)

        flat_ids = ids.reshape(-1)
        order = flat_ids.argsort()
        token_idx = (order // k).contiguous()
        active_upper = min(num_experts, m_total)
        avg_m = m_total / max(1, active_upper)
        if use_fp32_dot:
            block_m, block_n, block_k = 16, 64, 32
        elif avg_m <= 16:
            block_m, block_n, block_k = 16, 128, 64
        elif avg_m <= 32:
            block_m, block_n, block_k = 32, 128, 64
        else:
            block_m, block_n, block_k = 64, 128, 64
        max_tiles = min(m_total, (m_total + active_upper * (block_m - 1)) // block_m)
        n_stages = num_stages_for_smem(smem_optin, (block_m * block_k + block_k * block_n) * flat.element_size(), 4, use_fp32_dot)
        n_warps = 8 if block_m >= 64 else 4

        counts = torch.bincount(flat_ids, minlength=num_experts)
        starts = counts.cumsum(0) - counts
        tile_expert = torch.empty(max_tiles, dtype=torch.int32, device=flat.device)
        tile_start = torch.empty(max_tiles, dtype=torch.int32, device=flat.device)
        tile_end = torch.empty(max_tiles, dtype=torch.int32, device=flat.device)
        _native_moe_tile_table_kernel[(1,)](
            counts, starts, tile_expert, tile_start, tile_end,
            num_experts, max_tiles, BLOCK_M=block_m, LAUNCH_PDL=use_pdl, num_warps=1, **pdl_kw,
        )

        x_in = flat if flat.stride(1) == 1 else flat.contiguous()
        w1_g = w1 if w1_transposed else w1.transpose(1, 2)
        b1_arg, b1_se, b1_sn = (bias1, bias1.stride(0), bias1.stride(1)) if bias1 is not None else (w1_g, 0, 0)
        hidden = torch.empty((m_total, h1), dtype=flat.dtype, device=flat.device)
        _native_moe_gemm_kernel[(max_tiles, triton.cdiv(h1, block_n))](
            x_in, w1_g, x_in, token_idx, hidden, tile_expert, tile_start, tile_end,
            d_in, h1, x_in.stride(0), x_in.stride(1),
            w1_g.stride(0), w1_g.stride(1), w1_g.stride(2), hidden.stride(0), hidden.stride(1),
            b1_arg, b1_se, b1_sn,
            HAS_SCALE=False, GATHER_IN=True, ATOMIC_OUT=False, USE_FP32_DOT=use_fp32_dot,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, LAUNCH_PDL=use_pdl,
            HAS_BIAS=(bias1 is not None), num_warps=n_warps, num_stages=n_stages, **pdl_kw,
        )
        hidden = activation(hidden)
        if not hidden.is_contiguous():
            hidden = hidden.contiguous()

        w2_g = w2 if w2_transposed else w2.transpose(1, 2)
        b2_arg, b2_se, b2_sn = (bias2, bias2.stride(0), bias2.stride(1)) if bias2 is not None else (w2_g, 0, 0)
        w_sorted = weights.reshape(-1).index_select(0, order).contiguous()
        use_atomic_out = (not use_fp32_dot) and (not torch.are_deterministic_algorithms_enabled())
        out, gemm2_out = _alloc_gemm2_out(n_tokens, m_total, d_out, flat.device, use_atomic_out)
        _native_moe_gemm_kernel[(max_tiles, triton.cdiv(d_out, block_n))](
            hidden, w2_g, w_sorted, token_idx, gemm2_out, tile_expert, tile_start, tile_end,
            h2, d_out, hidden.stride(0), hidden.stride(1),
            w2_g.stride(0), w2_g.stride(1), w2_g.stride(2), gemm2_out.stride(0), gemm2_out.stride(1),
            b2_arg, b2_se, b2_sn,
            HAS_SCALE=True, GATHER_IN=False, ATOMIC_OUT=use_atomic_out, USE_FP32_DOT=use_fp32_dot,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, LAUNCH_PDL=use_pdl,
            HAS_BIAS=(bias2 is not None), num_warps=n_warps, num_stages=n_stages, **pdl_kw,
        )
        if not use_atomic_out:
            out = torch.zeros((n_tokens, d_out), dtype=torch.float32, device=flat.device)
            out.index_add_(0, token_idx, gemm2_out)
        return out.to(flat.dtype)

    flat_ids = ids.reshape(-1)
    order = flat_ids.argsort()
    sorted_ids = flat_ids.index_select(0, order)
    output = flat.new_empty((n_tokens, k, d_out))
    unique_experts, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    offset = 0
    for expert, count in zip(unique_experts.tolist(), counts.tolist()):
        idx = order[offset:offset + count]
        offset += count
        rows, slots = idx // k, idx % k
        w1_e = w1[expert].T if w1_transposed else w1[expert]
        b1_e = None if bias1 is None else bias1[expert]
        hidden = activation(torch.nn.functional.linear(flat[rows], w1_e, b1_e))
        w2_e = w2[expert].T if w2_transposed else w2[expert]
        b2_e = None if bias2 is None else bias2[expert]
        output[rows, slots] = torch.nn.functional.linear(hidden, w2_e, b2_e)
    return (output * weights.unsqueeze(-1)).sum(1).to(flat.dtype)


@torch.library.custom_op('infergen::native_grouped_moe_swiglu', mutates_args=())
def _native_grouped_moe_swiglu_op(
    flat: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
    w1: torch.Tensor, w2: torch.Tensor,
) -> torch.Tensor:
    def _swiglu(h):
        gate, up = h.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up
    return native_grouped_moe_mlp(flat, ids, weights, w1, w2, _swiglu)


@_native_grouped_moe_swiglu_op.register_fake
def _native_grouped_moe_swiglu_fake(
    flat: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor,
    w1: torch.Tensor, w2: torch.Tensor,
) -> torch.Tensor:
    return flat.new_empty((flat.shape[0], w2.shape[1]))


def native_grouped_moe_swiglu(flat, ids, weights, w1, w2):
    """torch.compile-opaque fused Triton grouped SwiGLU MoE."""
    return torch.ops.infergen.native_grouped_moe_swiglu(flat, ids, weights, w1, w2)
