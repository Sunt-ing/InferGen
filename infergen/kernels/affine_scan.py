"""Associative affine-scan Triton kernels and structural pattern recognizer."""
from __future__ import annotations
import math
from functools import lru_cache

import torch

from infergen.kernels.device import _HAS_TRITON, _PDL_OFF, _PDL_ON, device_props as _device_props, tl, triton

if _HAS_TRITON:
    @triton.jit
    def _affine_combine(a_left, b_left, a_right, b_right):
        return a_right * a_left, a_right * b_left + b_right

    @triton.jit
    def _affine_chunk_summary_kernel(
        factors_ptr, additions_ptr, chunk_a_ptr, chunk_b_ptr,
        length, num_features,
        BLOCK_T: tl.constexpr, TILE_F: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        pid_c, pid_f = tl.program_id(0), tl.program_id(1)
        f_idx = pid_f * TILE_F + tl.arange(0, TILE_F)
        f_mask = f_idx < num_features
        t_local = tl.arange(0, BLOCK_T)
        t_global = pid_c * BLOCK_T + t_local
        mask = (t_global < length)[:, None] & f_mask[None, :]
        f64, tg64, nf64 = f_idx.to(tl.int64), t_global.to(tl.int64), num_features.to(tl.int64)
        off = tg64[:, None] * nf64 + f64[None, :]

        a = tl.load(factors_ptr + off, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(additions_ptr + off, mask=mask, other=0.0).to(tl.float32)
        a_scan, b_scan = tl.associative_scan((a, b), axis=0, combine_fn=_affine_combine)

        last_local = tl.minimum(BLOCK_T, length - pid_c * BLOCK_T) - 1
        a_last = tl.sum(tl.where(t_local[:, None] == last_local, a_scan, 0.0), axis=0)
        b_last = tl.sum(tl.where(t_local[:, None] == last_local, b_scan, 0.0), axis=0)
        c_off = pid_c.to(tl.int64) * nf64 + f64
        tl.store(chunk_a_ptr + c_off, a_last, mask=f_mask)
        tl.store(chunk_b_ptr + c_off, b_last, mask=f_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _affine_ew_apply_kernel(
        initial_ptr, chunk_ends_ptr, factors_ptr, additions_ptr, terminal_ptr, output_ptr,
        length, num_features,
        WRITE_TERMINAL: tl.constexpr,
        BLOCK_T: tl.constexpr, TILE_F: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        pid_c, pid_f = tl.program_id(0), tl.program_id(1)
        f_idx = pid_f * TILE_F + tl.arange(0, TILE_F)
        f_mask = f_idx < num_features
        t_local = tl.arange(0, BLOCK_T)
        t_global = pid_c * BLOCK_T + t_local
        mask = (t_global < length)[:, None] & f_mask[None, :]
        f64, tg64, nf64 = f_idx.to(tl.int64), t_global.to(tl.int64), num_features.to(tl.int64)
        off = tg64[:, None] * nf64 + f64[None, :]

        if pid_c == 0:
            carry = tl.load(initial_ptr + f64, mask=f_mask, other=0.0).to(tl.float32)
        else:
            carry = tl.load(chunk_ends_ptr + (pid_c - 1).to(tl.int64) * nf64 + f64, mask=f_mask, other=0.0).to(tl.float32)

        a = tl.load(factors_ptr + off, mask=mask, other=1.0).to(tl.float32)
        b = tl.load(additions_ptr + off, mask=mask, other=0.0).to(tl.float32)
        b = tl.where(t_local[:, None] == 0, b + a * carry[None, :], b)
        _, s = tl.associative_scan((a, b), axis=0, combine_fn=_affine_combine)
        tl.store(output_ptr + off, s.to(output_ptr.dtype.element_ty), mask=mask)
        if WRITE_TERMINAL:
            term = tl.sum(tl.where(t_local[:, None] == (length - 1), s, 0.0), axis=0)
            tl.store(terminal_ptr + f64, term.to(terminal_ptr.dtype.element_ty), mask=f_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _affine_proj_chunk_kernel(
        initial_ptr, chunk_ends_ptr, factors_ptr, additions_ptr, coefficients_ptr,
        terminal_ptr, output_ptr,
        length, channels, width,
        WRITE_TERMINAL: tl.constexpr,
        BLOCK_T: tl.constexpr, TILE_W: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        pid_chunk, pid_c = tl.program_id(0), tl.program_id(1)
        t_local = tl.arange(0, BLOCK_T)
        t_global = pid_chunk * BLOCK_T + t_local
        t_mask = t_global < length
        tg64, c64 = t_global.to(tl.int64), pid_c.to(tl.int64)
        ch64, w64 = channels.to(tl.int64), width.to(tl.int64)
        nf64 = ch64 * w64

        out_acc = tl.zeros((BLOCK_T,), dtype=tl.float32)
        last_t = length - 1
        term_dtype = terminal_ptr.dtype.element_ty

        for w0 in range(0, width, TILE_W):
            w_idx = w0 + tl.arange(0, TILE_W)
            w_mask = w_idx < width
            mask = t_mask[:, None] & w_mask[None, :]
            w_off = w_idx.to(tl.int64)
            cw_off = c64 * w64 + w_off

            if pid_chunk == 0:
                carry = tl.load(initial_ptr + cw_off, mask=w_mask, other=0.0).to(tl.float32)
            else:
                carry = tl.load(chunk_ends_ptr + (pid_chunk - 1).to(tl.int64) * nf64 + cw_off, mask=w_mask, other=0.0).to(tl.float32)

            fa_off = tg64[:, None] * nf64 + cw_off[None, :]
            a = tl.load(factors_ptr + fa_off, mask=mask, other=1.0).to(tl.float32)
            b = tl.load(additions_ptr + fa_off, mask=mask, other=0.0).to(tl.float32)
            b = tl.where(t_local[:, None] == 0, b + a * carry[None, :], b)
            _, s = tl.associative_scan((a, b), axis=0, combine_fn=_affine_combine)

            coeff = tl.load(coefficients_ptr + tg64[:, None] * w64 + w_off[None, :], mask=mask, other=0.0).to(tl.float32)
            out_acc += tl.sum(s * coeff, axis=1)

            if WRITE_TERMINAL:
                term_tile = tl.sum(tl.where(t_local[:, None] == last_t, s, 0.0), axis=0)
                tl.store(terminal_ptr + cw_off, term_tile.to(term_dtype), mask=w_mask)

        tl.store(output_ptr + tg64 * ch64 + c64, out_acc.to(output_ptr.dtype.element_ty), mask=t_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _affine_tile_f(num_features: int, num_chunks: int, sm_count: int) -> int:
    if num_features >= 16 and num_chunks * triton.cdiv(num_features, 32) < sm_count:
        return 16
    return 32 if num_features >= 32 else max(1, triton.next_power_of_2(num_features))


def _affine_chunk_carries(state_flat, factors_c, additions_c, length, num_features, block_t, sm_count, use_pdl, pdl_kw):
    num_chunks = triton.cdiv(length, block_t)
    tile_f = _affine_tile_f(num_features, num_chunks, sm_count)
    chunk_a = torch.empty((num_chunks, num_features), dtype=torch.float32, device=state_flat.device)
    chunk_b = torch.empty((num_chunks, num_features), dtype=torch.float32, device=state_flat.device)
    _affine_chunk_summary_kernel[(num_chunks, triton.cdiv(num_features, tile_f))](
        factors_c, additions_c, chunk_a, chunk_b, length, num_features,
        BLOCK_T=block_t, TILE_F=tile_f, LAUNCH_PDL=use_pdl,
        num_warps=4, enable_fp_fusion=False, **pdl_kw,
    )
    term_f32, chunk_ends = affine_elementwise(state_flat.float(), chunk_a, chunk_b)
    return num_chunks, tile_f, term_f32, chunk_ends


def affine_elementwise(state, factors, additions):
    length, state_shape, num_features = int(factors.shape[0]), state.shape, int(state.numel())
    if length <= 0 or num_features <= 0:
        return state.clone(), factors.new_empty((length, *state_shape), dtype=state.dtype)
    state_c = state.contiguous().reshape(num_features)
    factors_c = factors.contiguous().reshape(length, num_features)
    additions_c = additions.contiguous().reshape(length, num_features)
    terminal = torch.empty_like(state_c)
    output = torch.empty((length, num_features), dtype=state.dtype, device=state.device)

    sm_count, _, use_pdl = _device_props(state.device)
    pdl_kw = _PDL_ON if use_pdl else _PDL_OFF
    block_t = 128
    if length <= block_t:
        tile_f = _affine_tile_f(num_features, 1, sm_count)
        _affine_ew_apply_kernel[(1, triton.cdiv(num_features, tile_f))](
            state_c, state_c, factors_c, additions_c, terminal, output,
            length, num_features, WRITE_TERMINAL=True, BLOCK_T=block_t, TILE_F=tile_f,
            LAUNCH_PDL=use_pdl, num_warps=4, enable_fp_fusion=False, **pdl_kw,
        )
        return terminal.reshape(state_shape), output.reshape(length, *state_shape)

    num_chunks, tile_f, term_f32, chunk_ends = _affine_chunk_carries(
        state_c, factors_c, additions_c, length, num_features, block_t, sm_count, use_pdl, pdl_kw,
    )
    terminal.copy_(term_f32.to(state.dtype))
    _affine_ew_apply_kernel[(num_chunks, triton.cdiv(num_features, tile_f))](
        state_c, chunk_ends, factors_c, additions_c, terminal, output,
        length, num_features, WRITE_TERMINAL=False, BLOCK_T=block_t, TILE_F=tile_f,
        LAUNCH_PDL=use_pdl, num_warps=4, enable_fp_fusion=False, **pdl_kw,
    )
    return terminal.reshape(state_shape), output.reshape(length, *state_shape)


def affine_reduction(state, factors, additions, coefficients):
    channels, width, length = int(state.shape[-2]), int(state.shape[-1]), int(factors.shape[0])
    state_c, factors_c, additions_c, coefficients_c = (
        state.contiguous(), factors.contiguous(), additions.contiguous(), coefficients.contiguous(),
    )
    terminal = torch.empty_like(state_c)
    output = torch.empty((length, 1, channels), dtype=state.dtype, device=state.device)
    if length <= 0 or channels <= 0 or width <= 0:
        terminal.copy_(state_c)
        return terminal, output

    sm_count, _, use_pdl = _device_props(state.device)
    pdl_kw = _PDL_ON if use_pdl else _PDL_OFF
    block_t = 128
    tile_w = min(64, max(16, triton.next_power_of_2(width)))
    if length <= block_t:
        _affine_proj_chunk_kernel[(1, channels)](
            state_c, state_c, factors_c, additions_c, coefficients_c, terminal, output,
            length, channels, width, WRITE_TERMINAL=True, BLOCK_T=block_t, TILE_W=tile_w,
            LAUNCH_PDL=use_pdl, num_warps=4, enable_fp_fusion=False, **pdl_kw,
        )
        return terminal, output

    num_features = channels * width
    num_chunks, _, term_f32, chunk_ends = _affine_chunk_carries(
        state_c.reshape(num_features), factors_c, additions_c, length, num_features, block_t, sm_count, use_pdl, pdl_kw,
    )
    terminal.copy_(term_f32.to(state.dtype).reshape_as(terminal))
    _affine_proj_chunk_kernel[(num_chunks, channels)](
        state_c, chunk_ends, factors_c, additions_c, coefficients_c, terminal, output,
        length, channels, width, WRITE_TERMINAL=False, BLOCK_T=block_t, TILE_W=tile_w,
        LAUNCH_PDL=use_pdl, num_warps=4, enable_fp_fusion=False, **pdl_kw,
    )
    return terminal, output


def try_affine_scan(affine_mode, state, streams, extra):
    """Run Triton affine_reduction / affine_elementwise if shapes & dtypes match; else None."""
    if not (_HAS_TRITON and affine_mode and len(state) == 1 and not extra and streams):
        return None
    carry = state[0]
    length = int(streams[0].shape[0])
    if (not carry.is_cuda or carry.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or not all(v.dtype == carry.dtype and v.is_cuda for v in streams)):
        return None
    if (affine_mode == 'projected' and len(streams) == 3
            and carry.ndim == 3 and carry.shape[0] == 1 and carry.shape[-1] > 0
            and streams[0].shape == streams[1].shape == (length, *carry.shape)
            and streams[2].shape == (length, 1, carry.shape[-1])):
        final_carry, out = affine_reduction(carry, *streams)
        return out, (final_carry,)
    if (affine_mode == 'elementwise' and len(streams) == 2
            and streams[0].shape == streams[1].shape == (length, *carry.shape)):
        final_carry, out = affine_elementwise(carry, *streams)
        return out, (final_carry,)
    return None


@lru_cache(maxsize=128)
def _affine_reduction(body):
    namespace = dict(torch=torch, device=torch.device, inf=math.inf, nan=math.nan)
    exec(body, namespace)
    try:
        graph = torch.fx.symbolic_trace(namespace['forward']).graph
    except (RuntimeError, TypeError, ValueError):
        return None
    parameters = [n for n in graph.nodes if n.op == 'placeholder']
    if len(parameters) not in (4, 5) or parameters[0].users:
        return None

    def expression(value):
        if not isinstance(value, torch.fx.Node):
            return value
        if value in parameters:
            return ('input', parameters.index(value) - 1)
        if value.op != 'call_function':
            return None
        target = str(value.target)
        if target in ('aten.alias.default', 'aten.clone.default'):
            return expression(value.args[0])
        if target == 'aten.to.dtype' and value.args[1:] == (torch.float32,) and not value.kwargs:
            return expression(value.args[0])
        return (target, tuple(expression(v) for v in value.args), tuple(value.kwargs.items()))

    result = next(n for n in graph.nodes if n.op == 'output').args[0]
    if not isinstance(result, (list, tuple)) or len(result) != 2:
        return None
    state, factor, addition = [('input', i) for i in range(3)]
    mults = (
        ('aten.mul.Tensor', (factor, state), ()),
        ('aten.mul.Tensor', (state, factor), ()),
    )
    updated_forms = {('aten.add.Tensor', (m, addition), ()) for m in mults} | {
        ('aten.add.Tensor', (addition, m), ()) for m in mults
    }
    res0 = expression(result[0])
    if res0 not in updated_forms:
        return None
    res1 = expression(result[1])
    if len(parameters) == 4:
        return 'elementwise' if res1 == res0 else None
    coefficient = ('input', 3)
    expanded = ('aten.unsqueeze.default', (coefficient, -1), ())
    projected = ('aten.matmul.default', (res0, expanded), ())
    output_forms = {
        ('aten.select.int', (projected, 2, 0), ()),
        ('aten.squeeze.dim', (projected, -1), ()),
    }
    return 'projected' if res1 in output_forms else None
