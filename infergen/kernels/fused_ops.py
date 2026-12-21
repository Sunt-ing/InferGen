"""Layer 0 fused elementwise, rotary, slot-conv1d, and GPU decode stepper kernels."""
from __future__ import annotations
from typing import Optional
import torch
import torch.nn.functional as F

from infergen.kernels.device import _HAS_TRITON, contig_1d, device_pdl, eager_fast_ok, tl, triton
from infergen.kernels.fused_norms import _launch_gated_act, _launch_rms_norm

if _HAS_TRITON:
    # ------------------------------------------------------------------
    # 1. Single-pass ReLU^2: relu(x)^2 (IEEE-754 NaN-propagating)
    # ------------------------------------------------------------------
    @triton.jit
    def _relu_sq_kernel(
        x_ptr, out_ptr, n_elements,
        BLOCK: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = tl.where(x != x, x, tl.where(x > 0.0, x * x, 0.0))
        tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    # ------------------------------------------------------------------
    # 2. Single-pass half-split rotary embedding
    # ------------------------------------------------------------------
    @triton.jit
    def _rope_half_4d_kernel(
        x_ptr, cos_ptr, sin_ptr, out_ptr,
        D1, D2, HALF,
        sx0, sx1, sx2, sxd, sc0, sc1, sc2, scd, ss0, ss1, ss2, ssd, so0, so1, so2, sod,
        BLOCK_H: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid = tl.program_id(0)
        i2, rem = pid % D2, pid // D2
        i1, i0 = rem % D1, rem // D1
        i0_64, i1_64, i2_64 = i0.to(tl.int64), i1.to(tl.int64), i2.to(tl.int64)
        offs = tl.arange(0, BLOCK_H)
        mask = offs < HALF
        o1, o2 = offs.to(tl.int64), (offs + HALF).to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        x_base = x_ptr + i0_64 * sx0 + i1_64 * sx1 + i2_64 * sx2
        c_base = cos_ptr + i0_64 * sc0 + i1_64 * sc1 + i2_64 * sc2
        s_base = sin_ptr + i0_64 * ss0 + i1_64 * ss1 + i2_64 * ss2
        o_base = out_ptr + i0_64 * so0 + i1_64 * so1 + i2_64 * so2
        x1 = tl.load(x_base + o1 * sxd, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_base + o2 * sxd, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(c_base + o1 * scd, mask=mask, other=0.0).to(tl.float32)
        c2 = tl.load(c_base + o2 * scd, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_base + o1 * ssd, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_base + o2 * ssd, mask=mask, other=0.0).to(tl.float32)
        out_dt = out_ptr.dtype.element_ty
        tl.store(o_base + o1 * sod, (x1 * c1 - x2 * s1).to(out_dt), mask=mask)
        tl.store(o_base + o2 * sod, (x2 * c2 + x1 * s2).to(out_dt), mask=mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    # ------------------------------------------------------------------
    # 3. Single-pass slot-indexed causal depthwise conv1d + ring shift
    # ------------------------------------------------------------------
    @triton.jit
    def _slot_conv1d_step_kernel(
        x_ptr, state_ptr, w_ptr, b_ptr, slot_ids_ptr, out_ptr,
        sx_b, sx_c, ss_s, ss_c, ss_k, sw_c, sw_k, so_b, so_c,
        C, MAX_SLOTS,
        K_STATE: tl.constexpr, K_TAPS: tl.constexpr, BLOCK_C: tl.constexpr,
        HAS_BIAS: tl.constexpr, APPLY_SILU: tl.constexpr, UPDATE_STATE: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        b64, pid_c = tl.program_id(0).to(tl.int64), tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask, c64 = offs_c < C, offs_c.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
        if slot < 0:
            tl.store(out_ptr + b64 * so_b + c64 * so_c, tl.zeros((BLOCK_C,), dtype=out_ptr.dtype.element_ty), mask=c_mask)
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        ok = slot < MAX_SLOTS
        tl.device_assert(ok, 'slot conv1d step slot out of range')
        safe_slot = tl.where(ok, slot, 0)
        cur = tl.load(x_ptr + b64 * sx_b + c64 * sx_c, mask=c_mask, other=0.0)
        acc = cur.to(tl.float32) * tl.load(w_ptr + c64 * sw_c + (K_TAPS - 1) * sw_k, mask=c_mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            acc = acc + tl.load(b_ptr + c64, mask=c_mask, other=0.0).to(tl.float32)
        st_base = state_ptr + safe_slot * ss_s + c64 * ss_c
        start_k: tl.constexpr = K_STATE - (K_TAPS - 1)
        if UPDATE_STATE and K_STATE > 0:
            for k in tl.static_range(0, K_STATE - 1):
                nxt_val = tl.load(st_base + (k + 1) * ss_k, mask=c_mask, other=0.0)
                if k >= start_k:
                    old_val = tl.load(st_base + k * ss_k, mask=c_mask, other=0.0).to(tl.float32)
                    wk = tl.load(w_ptr + c64 * sw_c + (k - start_k) * sw_k, mask=c_mask, other=0.0).to(tl.float32)
                    acc = acc + old_val * wk
                tl.store(st_base + k * ss_k, nxt_val, mask=c_mask & ok)
            if K_TAPS >= 2:
                last_old = tl.load(st_base + (K_STATE - 1) * ss_k, mask=c_mask, other=0.0).to(tl.float32)
                w_last = tl.load(w_ptr + c64 * sw_c + (K_TAPS - 2) * sw_k, mask=c_mask, other=0.0).to(tl.float32)
                acc = acc + last_old * w_last
            tl.store(st_base + (K_STATE - 1) * ss_k, cur.to(state_ptr.dtype.element_ty), mask=c_mask & ok)
        else:
            for j in tl.static_range(0, K_TAPS - 1):
                tap_val = tl.load(st_base + (start_k + j) * ss_k, mask=c_mask, other=0.0).to(tl.float32)
                wj = tl.load(w_ptr + c64 * sw_c + j * sw_k, mask=c_mask, other=0.0).to(tl.float32)
                acc = acc + tap_val * wj
        if APPLY_SILU:
            acc = acc * tl.sigmoid(acc)
        tl.store(out_ptr + b64 * so_b + c64 * so_c, acc.to(out_ptr.dtype.element_ty), mask=c_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    # ------------------------------------------------------------------
    # 4. Zero-sync GPU decode stepper (advances x/pos/slots/kvlens on GPU)
    # ------------------------------------------------------------------
    @triton.jit
    def _gpu_decode_advance_kernel(
        next_tok_ptr, static_x_ptr, static_pos_ptr, static_slots_ptr, static_kvlens_ptr,
        step_rem_ptr, out_row_ptr, eos_ptr,
        out_col_stride, B, N_EOS,
        BLOCK_B: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK_B)
        mask, o64 = offs < B, offs.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        slot = tl.load(static_slots_ptr + o64, mask=mask, other=-1)
        active = mask & (slot >= 0)
        tok = tl.load(next_tok_ptr + o64, mask=active, other=-1)
        tl.store(out_row_ptr + o64 * out_col_stride, tl.where(active, tok, -1).to(out_row_ptr.dtype.element_ty), mask=mask)
        rem = tl.load(step_rem_ptr + o64, mask=active, other=0) - 1
        tl.store(step_rem_ptr + o64, tl.where(active, rem, 0).to(step_rem_ptr.dtype.element_ty), mask=active)
        is_eos = tl.zeros((BLOCK_B,), dtype=tl.int1)
        for i in range(0, N_EOS):
            is_eos = is_eos | (tok == tl.load(eos_ptr + i))
        keep = active & (~((rem <= 0) | is_eos))
        tl.store(static_slots_ptr + o64, tl.where(keep, slot, -1).to(static_slots_ptr.dtype.element_ty), mask=active)
        tl.store(static_x_ptr + o64, tl.where(keep, tok, 0).to(static_x_ptr.dtype.element_ty), mask=active)
        pos = tl.load(static_pos_ptr + o64, mask=keep, other=0)
        kvlen = tl.load(static_kvlens_ptr + o64, mask=keep, other=1)
        tl.store(static_pos_ptr + o64, (pos + 1).to(static_pos_ptr.dtype.element_ty), mask=keep)
        tl.store(static_kvlens_ptr + o64, (kvlen + 1).to(static_kvlens_ptr.dtype.element_ty), mask=keep)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


# ----------------------------------------------------------------------
# Custom op registrations (CUDAGraph + torch.compile safe)
# ----------------------------------------------------------------------
@torch.library.custom_op('infergen::native_swiglu', mutates_args=())
def _native_swiglu_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _launch_gated_act(gate, up, 0)


@_native_swiglu_op.register_fake
def _native_swiglu_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.empty(torch.broadcast_shapes(gate.shape, up.shape), dtype=gate.dtype, device=gate.device)


@torch.library.custom_op('infergen::native_relu_sq', mutates_args=())
def _native_relu_sq_op(x: torch.Tensor) -> torch.Tensor:
    if (not _HAS_TRITON or not x.is_cuda
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or x.numel() == 0):
        y = torch.relu(x)
        return y * y
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty_like(x_c)
    n = x_c.numel()
    block = 1024 if n >= 1024 else max(64, triton.next_power_of_2(n))
    use_pdl, pdl_kw = device_pdl(x_c.device)
    _relu_sq_kernel[(triton.cdiv(n, block),)](
        x_c, out, n, BLOCK=block, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out


@_native_relu_sq_op.register_fake
def _native_relu_sq_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op('infergen::native_add_rms_norm', mutates_args=())
def _native_add_rms_norm_op(
    x: torch.Tensor, residual: torch.Tensor, weight: Optional[torch.Tensor], eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_rms_norm(x, residual, weight, eps, 0.0, True)


@_native_add_rms_norm_op.register_fake
def _native_add_rms_norm_fake(
    x: torch.Tensor, residual: torch.Tensor, weight: Optional[torch.Tensor], eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op('infergen::native_rope_half', mutates_args=())
def _native_rope_half_op(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = int(x.shape[-1]) if x.ndim >= 1 else 0
    half = d // 2
    out_shape = None
    if (_HAS_TRITON and x.is_cuda and cos.is_cuda and sin.is_cuda
            and d > 0 and (d & 1) == 0 and half <= 512 and 1 <= x.ndim <= 4
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and cos.dtype == x.dtype and sin.dtype == x.dtype and x.numel() > 0):
        try:
            out_shape = torch.broadcast_shapes(x.shape, cos.shape, sin.shape)
        except RuntimeError:
            out_shape = None
    if out_shape != tuple(x.shape):
        return (x * cos) + (torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin)
    cos_b, sin_b = cos.expand(out_shape), sin.expand(out_shape)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    pad = 4 - x.ndim
    if pad > 0:
        shape4 = (1,) * pad + out_shape
        x4, c4, s4, o4 = x.view(shape4), cos_b.view(shape4), sin_b.view(shape4), out.view(shape4)
    else:
        x4, c4, s4, o4 = x, cos_b, sin_b, out
    d0, d1, d2, _ = x4.shape
    block_h = max(16, triton.next_power_of_2(half))
    use_pdl, pdl_kw = device_pdl(x.device)
    _rope_half_4d_kernel[(int(d0 * d1 * d2),)](
        x4, c4, s4, o4, int(d1), int(d2), int(half),
        x4.stride(0), x4.stride(1), x4.stride(2), x4.stride(3),
        c4.stride(0), c4.stride(1), c4.stride(2), c4.stride(3),
        s4.stride(0), s4.stride(1), s4.stride(2), s4.stride(3),
        o4.stride(0), o4.stride(1), o4.stride(2), o4.stride(3),
        BLOCK_H=block_h, LAUNCH_PDL=use_pdl, num_warps=(2 if block_h <= 128 else 4), **pdl_kw,
    )
    return out


@_native_rope_half_op.register_fake
def _native_rope_half_fake(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return torch.empty(torch.broadcast_shapes(x.shape, cos.shape, sin.shape), dtype=x.dtype, device=x.device)


@torch.library.custom_op('infergen::native_slot_conv1d_step', mutates_args=('state_pool',))
def _native_slot_conv1d_step_op(
    x: torch.Tensor, state_pool: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
    slot_ids: torch.Tensor, state_time_dim: int, apply_silu: bool, update_state: bool,
) -> torch.Tensor:
    """Single-step slot-indexed depthwise causal conv1d + optional in-place state shift."""
    B, C = int(x.shape[0]), int(x.shape[1])
    k_taps, t_dim = int(weight.shape[1]), state_time_dim % 3
    c_dim = 1 if t_dim == 2 else 2
    k_state, max_slots = int(state_pool.shape[t_dim]), int(state_pool.shape[0])
    if B == 0:
        return x.new_empty((0, C))
    if (not _HAS_TRITON or not x.is_cuda or not state_pool.is_cuda or not weight.is_cuda
            or k_taps < 1 or k_taps > 16 or k_state < k_taps - 1 or k_state > 16
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or (bias is not None and not bias.is_cuda)):
        valid = slot_ids >= 0
        st_b = state_pool.index_select(0, slot_ids.clamp_min(0).to(torch.int64))
        if t_dim == 1:
            st_b = st_b.transpose(1, 2)
        w_f = weight.to(torch.float32)
        acc = x.to(torch.float32) * w_f[:, k_taps - 1].unsqueeze(0)
        if bias is not None:
            acc = acc + bias.to(torch.float32).unsqueeze(0)
        start_k = k_state - (k_taps - 1)
        for j in range(k_taps - 1):
            acc = acc + st_b[:, :, start_k + j].to(torch.float32) * w_f[:, j].unsqueeze(0)
        if apply_silu:
            acc = F.silu(acc)
        out = torch.where(valid.unsqueeze(1), acc.to(x.dtype), 0)
        if update_state and k_state > 0:
            x_st = x.to(state_pool.dtype).unsqueeze(2)
            nxt = torch.cat((st_b[:, :, 1:], x_st), dim=2) if k_state > 1 else x_st
            nxt_store = nxt.transpose(1, 2) if t_dim == 1 else nxt
            for bi in range(B):
                sid = int(slot_ids[bi].item())
                if sid >= 0:
                    state_pool[sid].copy_(nxt_store[bi])
        return out

    out = torch.empty((B, C), dtype=x.dtype, device=x.device)
    slot_c = contig_1d(slot_ids)
    has_b = bias is not None
    b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_b else weight
    block_c = min(256, max(16, triton.next_power_of_2(C)))
    use_pdl, pdl_kw = device_pdl(x.device)
    _slot_conv1d_step_kernel[(B, triton.cdiv(C, block_c))](
        x, state_pool, weight, b_c, slot_c, out,
        x.stride(0), x.stride(1),
        state_pool.stride(0), state_pool.stride(c_dim), state_pool.stride(t_dim),
        weight.stride(0), weight.stride(1), out.stride(0), out.stride(1),
        C, max_slots, K_STATE=k_state, K_TAPS=k_taps, BLOCK_C=block_c,
        HAS_BIAS=has_b, APPLY_SILU=apply_silu, UPDATE_STATE=update_state,
        LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out


@_native_slot_conv1d_step_op.register_fake
def _native_slot_conv1d_step_fake(
    x: torch.Tensor, state_pool: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
    slot_ids: torch.Tensor, state_time_dim: int, apply_silu: bool, update_state: bool,
) -> torch.Tensor:
    return x.new_empty(x.shape)


@torch.library.custom_op(
    'infergen::native_gpu_decode_advance',
    mutates_args=('static_x', 'static_pos', 'static_slots', 'static_kvlens', 'step_rem', 'out_buf'),
)
def _native_gpu_decode_advance_op(
    next_tok: torch.Tensor, static_x: torch.Tensor, static_pos: torch.Tensor,
    static_slots: torch.Tensor, static_kvlens: torch.Tensor, step_rem: torch.Tensor,
    out_buf: torch.Tensor, eos_ids_t: torch.Tensor, step_idx: int,
) -> None:
    B = int(static_slots.shape[0])
    if B == 0:
        return
    n_eos, row = int(eos_ids_t.numel()), out_buf[step_idx]
    if not _HAS_TRITON or not static_slots.is_cuda or B > 1024:
        active = static_slots >= 0
        row.copy_(torch.where(active, next_tok, -1))
        step_rem.sub_(active.to(torch.int64))
        is_eos = torch.isin(next_tok, eos_ids_t) if n_eos > 0 else torch.zeros_like(active)
        keep = active & (~((step_rem <= 0) | is_eos))
        static_slots.copy_(torch.where(keep, static_slots, -1))
        static_x.copy_(torch.where(keep, next_tok, 0))
        static_pos.add_(keep.to(torch.int64))
        static_kvlens.add_(keep.to(torch.int64))
        return
    block_b = max(32, triton.next_power_of_2(B))
    use_pdl, pdl_kw = device_pdl(static_slots.device)
    _gpu_decode_advance_kernel[(1,)](
        next_tok, static_x, static_pos, static_slots, static_kvlens,
        step_rem, row, eos_ids_t, row.stride(0), B, n_eos,
        BLOCK_B=block_b, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )


@_native_gpu_decode_advance_op.register_fake
def _native_gpu_decode_advance_fake(
    next_tok: torch.Tensor, static_x: torch.Tensor, static_pos: torch.Tensor,
    static_slots: torch.Tensor, static_kvlens: torch.Tensor, step_rem: torch.Tensor,
    out_buf: torch.Tensor, eos_ids_t: torch.Tensor, step_idx: int,
) -> None:
    return None


def native_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _launch_gated_act(gate, up, 0) if eager_fast_ok(gate) else torch.ops.infergen.native_swiglu(gate, up)


def native_relu_sq(x: torch.Tensor) -> torch.Tensor:
    return _native_relu_sq_op._init_fn(x) if eager_fast_ok(x) else torch.ops.infergen.native_relu_sq(x)


def native_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: Optional[torch.Tensor], eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if eager_fast_ok(x):
        return _launch_rms_norm(x, residual, weight, float(eps), 0.0, True)
    return torch.ops.infergen.native_add_rms_norm(x, residual, weight, float(eps))


def native_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _native_rope_half_op._init_fn(x, cos, sin) if eager_fast_ok(x) else torch.ops.infergen.native_rope_half(x, cos, sin)


def native_slot_conv1d_step(
    x: torch.Tensor, state_pool: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor],
    slot_ids: torch.Tensor, *, state_time_dim: int = 2, apply_silu: bool = False, update_state: bool = True,
) -> torch.Tensor:
    args = (x, state_pool, weight, bias, slot_ids, int(state_time_dim), bool(apply_silu), bool(update_state))
    if eager_fast_ok(x):
        return _native_slot_conv1d_step_op._init_fn(*args)
    return torch.ops.infergen.native_slot_conv1d_step(*args)


def native_gpu_decode_advance(
    next_tok: torch.Tensor, static_x: torch.Tensor, static_pos: torch.Tensor,
    static_slots: torch.Tensor, static_kvlens: torch.Tensor, step_rem: torch.Tensor,
    out_buf: torch.Tensor, eos_ids_t: torch.Tensor, step_idx: int,
) -> None:
    torch.ops.infergen.native_gpu_decode_advance(
        next_tok, static_x, static_pos, static_slots, static_kvlens,
        step_rem, out_buf, eos_ids_t, int(step_idx),
    )
