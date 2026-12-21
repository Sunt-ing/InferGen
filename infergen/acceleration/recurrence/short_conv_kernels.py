"""Request segment helpers, finite checks, and fused gated short-conv Triton kernels."""
import torch
import triton
import triton.language as tl

from infergen.kernels.device import device_props as _device_props


def _request_segments(metadata):
    segments = []
    if metadata.num_decodes:
        starts = (metadata.query_start_loc_d.tolist() if metadata.query_start_loc_d is not None
                  else list(range(metadata.num_decodes + 1)))
        slots = metadata.state_indices_tensor_d.reshape(metadata.num_decodes, -1)[:, 0].tolist()
        segments.extend(zip(starts[:-1], starts[1:], slots))
    if metadata.num_prefills:
        starts = metadata.query_start_loc_p.tolist()
        slots = metadata.state_indices_tensor_p.reshape(metadata.num_prefills, -1)[:, 0].tolist()
        offset = metadata.num_decode_tokens
        segments.extend((a + offset, b + offset, slot) for a, b, slot in zip(starts[:-1], starts[1:], slots))
    return segments


def check_scan_state(state, invalid_index):
    if invalid_index is not None and bool(state[0].reshape(-1)[invalid_index] != 0):
        raise ArithmeticError('nonfinite or underflowed symbolic state transition; cache was not committed')


def _assert_finite_tensor(cond, message):
    if isinstance(cond, torch.Tensor) and cond.is_cuda:
        torch._assert_async(cond, message)
    else:
        torch._assert(cond, message)


@triton.jit
def _assert_finite_kernel(x_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    vals = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    bad = (~(tl.abs(vals) < float('inf'))) & mask
    tl.device_assert(tl.sum(bad.to(tl.int32)) == 0, 'nonfinite history contraction output')


def _check_finite_output(tensor):
    if tensor.is_cuda:
        if tensor.numel() == 0 or not tensor.is_floating_point():
            return
        if tensor.is_contiguous() and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32):
            n = tensor.numel()
            block = 1024
            _assert_finite_kernel[(triton.cdiv(n, block),)](
                tensor, n, BLOCK=block, num_warps=4, debug=True,
            )
            return
        torch._assert_async(torch.isfinite(tensor).all(), 'nonfinite history contraction output')
    elif not bool(torch.isfinite(tensor).all()):
        raise ArithmeticError('nonfinite history contraction output')


def _ring_write(buf, src, first, cap):
    seg_len = src.shape[0]
    if seg_len >= cap:
        tail = src[seg_len - cap:]
        start_pos = (first + seg_len - cap) % cap
        if start_pos == 0:
            buf.copy_(tail)
        else:
            n1 = cap - start_pos
            buf[start_pos:].copy_(tail[:n1])
            buf[:start_pos].copy_(tail[n1:])
    else:
        start_pos = first % cap
        if start_pos + seg_len <= cap:
            buf[start_pos:start_pos + seg_len].copy_(src)
        else:
            n1 = cap - start_pos
            buf[start_pos:].copy_(src[:n1])
            buf[:seg_len - n1].copy_(src[n1:])


def _ring_unwrap(buf, length, cap):
    if length <= cap:
        return buf[:length]
    head = length % cap
    if head == 0:
        return buf
    return torch.cat((buf[head:], buf[:head]), dim=0)


def build_history_meta(contraction, capacity, axes, out_axis, *,
                       retained=None, window=None, max_length=None, sdpa=None):
    axes_t = tuple(axes)
    ret_t = tuple(range(len(axes_t))) if retained is None else tuple(retained)
    ret_map = {idx: pos for pos, idx in enumerate(ret_t)}
    return {
        'contraction': contraction,
        'capacity': int(capacity),
        'max_length': int(capacity if max_length is None else max_length),
        'window': None if window is None else int(window),
        'axes': axes_t,
        'retained': ret_t,
        'ret_map': ret_map,
        'out_axis': int(out_axis),
        'sdpa': sdpa,
    }


def _unpack_history_meta(meta):
    if isinstance(meta, dict):
        return meta
    contraction, capacity, axes, out_axis = meta
    return build_history_meta(contraction, capacity, axes, out_axis)


def _can_use_triton_sdpa(sdpa):
    if sdpa.get('head_mix') is not None and sdpa['sub'] != 1:
        return False
    return (sdpa['head_dim'] <= 256 and sdpa['v_head_dim'] <= 256
            and sdpa['q_heads'] % sdpa['kv_heads'] == 0)


@triton.jit
def _load_bx(b_col, x_col, tok_off, mask_w, bcx_dtype):
    return (
        tl.load(b_col + tok_off, mask=mask_w, other=0.0).to(tl.float32)
        * tl.load(x_col + tok_off, mask=mask_w, other=0.0).to(tl.float32)
    ).to(bcx_dtype)


@triton.jit
def _init_conv_tap(
    b_col, x_col, istate_base, tok_lo, local_t, stride_bcx_tok, stride_istate_tok,
    mask_w, is_valid_slot, load_init, bcx_dtype,
    BACK: tl.constexpr, TAP_IDX: tl.constexpr, BLOCK_N: tl.constexpr,
):
    val = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if is_valid_slot:
        if local_t >= BACK:
            val = _load_bx(b_col, x_col, (tok_lo - BACK) * stride_bcx_tok, mask_w, bcx_dtype).to(tl.float32)
        elif load_init:
            val = tl.load(
                istate_base + (local_t + TAP_IDX) * stride_istate_tok,
                mask=mask_w, other=0.0,
            ).to(tl.float32)
    return val


@triton.jit
def _load_conv_state_tap(istate_base, tap_idx, stride_istate_tok, mask_w, active, BLOCK_N: tl.constexpr):
    val = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if active:
        val = tl.load(istate_base + tap_idx * stride_istate_tok, mask=mask_w, other=0.0).to(tl.float32)
    return val


@triton.jit
def _load_conv_seq_meta(
    cache_indices_ptr, has_initial_states_ptr, conv_states_ptr, s,
    num_slots,
    stride_cache_indices, stride_istate_seq, idx_feats64, stride_istate_dim,
    null_block_id: tl.constexpr, HAS_NULL_BLOCK: tl.constexpr,
):
    conv_slot = tl.load(cache_indices_ptr + s * stride_cache_indices).to(tl.int64)
    is_valid_slot = (conv_slot >= 0) and (conv_slot < num_slots)
    if HAS_NULL_BLOCK:
        is_valid_slot = is_valid_slot and (conv_slot != null_block_id)
    safe_slot = tl.where(is_valid_slot, conv_slot, 0)
    istate_base = conv_states_ptr + safe_slot * stride_istate_seq + idx_feats64 * stride_istate_dim
    load_init = tl.load(has_initial_states_ptr + s).to(tl.int1)
    return is_valid_slot, istate_base, load_init


@triton.jit
def _locate_conv_seq(query_start_loc_ptr, num_seqs, tok_lo):
    lo = tl.full((), 0, dtype=tl.int32)
    hi = num_seqs
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tl.load(query_start_loc_ptr + mid).to(tl.int64) <= tok_lo:
            lo = mid
        else:
            hi = mid
    s = lo
    seq_start = tl.load(query_start_loc_ptr + s).to(tl.int64)
    seq_end = tl.load(query_start_loc_ptr + s + 1).to(tl.int64)
    while (s + 1 < num_seqs) and (seq_end <= tok_lo):
        s += 1
        seq_start = seq_end
        seq_end = tl.load(query_start_loc_ptr + s + 1).to(tl.int64)
    return s, seq_start, seq_end


@triton.jit
def _fused_gated_short_conv_fwd_kernel(
    bcx_ptr, w_ptr, bias_ptr, conv_states_ptr,
    cache_indices_ptr, has_initial_states_ptr, query_start_loc_ptr,
    o_ptr,
    num_seqs, total_tokens, num_slots,
    dim: tl.constexpr,
    stride_bcx_tok, stride_bcx_dim: tl.constexpr,
    stride_w_dim: tl.constexpr, stride_w_width: tl.constexpr,
    stride_istate_seq, stride_istate_dim, stride_istate_tok,
    stride_cache_indices: tl.constexpr,
    stride_o_tok, stride_o_dim: tl.constexpr,
    null_block_id: tl.constexpr,
    B_OFF: tl.constexpr,
    C_OFF: tl.constexpr,
    X_OFF: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    state_len: tl.constexpr = KERNEL_WIDTH - 1
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()

    pid_m = tl.program_id(0).to(tl.int64)
    tok_lo = pid_m * BLOCK_M
    actual_tokens = tl.load(query_start_loc_ptr + num_seqs).to(tl.int64)
    eff_tokens = tl.minimum(total_tokens.to(tl.int64), actual_tokens)
    if tok_lo >= eff_tokens:
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    idx_feats64 = idx_feats.to(tl.int64)

    s, seq_start, seq_end = _locate_conv_seq(query_start_loc_ptr, num_seqs, tok_lo)
    if seq_end <= tok_lo:
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    bcx_dtype = bcx_ptr.dtype.element_ty
    out_dtype = o_ptr.dtype.element_ty
    b_col = bcx_ptr + (B_OFF + idx_feats64) * stride_bcx_dim
    c_col = bcx_ptr + (C_OFF + idx_feats64) * stride_bcx_dim
    x_col = bcx_ptr + (X_OFF + idx_feats64) * stride_bcx_dim
    o_col = o_ptr + idx_feats64 * stride_o_dim

    if HAS_BIAS:
        acc_preload = tl.load(bias_ptr + idx_feats64, mask=mask_w, other=0.0).to(tl.float32)
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)

    w_base = w_ptr + idx_feats64 * stride_w_dim
    if KERNEL_WIDTH >= 2:
        w0 = tl.load(w_base, mask=mask_w, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + stride_w_width, mask=mask_w, other=0.0).to(tl.float32)
    if KERNEL_WIDTH >= 3:
        w2 = tl.load(w_base + 2 * stride_w_width, mask=mask_w, other=0.0).to(tl.float32)
    if KERNEL_WIDTH >= 4:
        w3 = tl.load(w_base + 3 * stride_w_width, mask=mask_w, other=0.0).to(tl.float32)
    if KERNEL_WIDTH >= 5:
        w4 = tl.load(w_base + 4 * stride_w_width, mask=mask_w, other=0.0).to(tl.float32)

    is_valid_slot, istate_base, load_init = _load_conv_seq_meta(
        cache_indices_ptr, has_initial_states_ptr, conv_states_ptr, s, num_slots,
        stride_cache_indices, stride_istate_seq, idx_feats64, stride_istate_dim, null_block_id, HAS_NULL_BLOCK,
    )
    local_t = tok_lo - seq_start

    if KERNEL_WIDTH >= 2:
        col0 = _init_conv_tap(b_col, x_col, istate_base, tok_lo, local_t, stride_bcx_tok, stride_istate_tok, mask_w, is_valid_slot, load_init, bcx_dtype, state_len, 0, BLOCK_N)
    if KERNEL_WIDTH >= 3:
        col1 = _init_conv_tap(b_col, x_col, istate_base, tok_lo, local_t, stride_bcx_tok, stride_istate_tok, mask_w, is_valid_slot, load_init, bcx_dtype, state_len - 1, 1, BLOCK_N)
    if KERNEL_WIDTH >= 4:
        col2 = _init_conv_tap(b_col, x_col, istate_base, tok_lo, local_t, stride_bcx_tok, stride_istate_tok, mask_w, is_valid_slot, load_init, bcx_dtype, state_len - 2, 2, BLOCK_N)
    if KERNEL_WIDTH >= 5:
        col3 = _init_conv_tap(b_col, x_col, istate_base, tok_lo, local_t, stride_bcx_tok, stride_istate_tok, mask_w, is_valid_slot, load_init, bcx_dtype, state_len - 3, 3, BLOCK_N)

    bad = tl.zeros((BLOCK_N,), dtype=tl.int1)
    tok_hi = tl.minimum(tok_lo + BLOCK_M, eff_tokens)
    for idx_tok in range(tok_lo, tok_hi):
        if idx_tok >= seq_end:
            while (s + 1 < num_seqs) and (seq_end <= idx_tok):
                s += 1
                seq_start = seq_end
                seq_end = tl.load(query_start_loc_ptr + s + 1).to(tl.int64)
            is_valid_slot, istate_base, load_init = _load_conv_seq_meta(
                cache_indices_ptr, has_initial_states_ptr, conv_states_ptr, s, num_slots,
                stride_cache_indices, stride_istate_seq, idx_feats64, stride_istate_dim, null_block_id, HAS_NULL_BLOCK,
            )
            use_init = is_valid_slot and load_init
            if KERNEL_WIDTH >= 2:
                col0 = _load_conv_state_tap(istate_base, 0, stride_istate_tok, mask_w, use_init, BLOCK_N)
            if KERNEL_WIDTH >= 3:
                col1 = _load_conv_state_tap(istate_base, 1, stride_istate_tok, mask_w, use_init, BLOCK_N)
            if KERNEL_WIDTH >= 4:
                col2 = _load_conv_state_tap(istate_base, 2, stride_istate_tok, mask_w, use_init, BLOCK_N)
            if KERNEL_WIDTH >= 5:
                col3 = _load_conv_state_tap(istate_base, 3, stride_istate_tok, mask_w, use_init, BLOCK_N)

        if is_valid_slot:
            t_off = idx_tok * stride_bcx_tok
            c_cur = tl.load(c_col + t_off, mask=mask_w, other=0.0)
            bx_cur = _load_bx(b_col, x_col, t_off, mask_w, bcx_dtype).to(tl.float32)

            if KERNEL_WIDTH == 2:
                acc = acc_preload + col0 * w0 + bx_cur * w1
                col0 = bx_cur
            elif KERNEL_WIDTH == 3:
                acc = acc_preload + col0 * w0 + col1 * w1 + bx_cur * w2
                col0, col1 = col1, bx_cur
            elif KERNEL_WIDTH == 4:
                acc = acc_preload + col0 * w0 + col1 * w1 + col2 * w2 + bx_cur * w3
                col0, col1, col2 = col1, col2, bx_cur
            elif KERNEL_WIDTH == 5:
                acc = acc_preload + col0 * w0 + col1 * w1 + col2 * w2 + col3 * w3 + bx_cur * w4
                col0, col1, col2, col3 = col1, col2, col3, bx_cur

            y_out = (c_cur.to(tl.float32) * acc.to(bcx_dtype).to(tl.float32)).to(out_dtype)
            y_chk = y_out.to(tl.float32)
            bad = bad | ((~(tl.abs(y_chk) < float('inf'))) & mask_w)
            tl.store(o_col + idx_tok * stride_o_tok, y_out, mask=mask_w)

    tl.device_assert(tl.sum(bad.to(tl.int32)) == 0, 'nonfinite history contraction output')
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fused_gated_short_conv_state_kernel(
    bcx_ptr, conv_states_ptr,
    cache_indices_ptr, has_initial_states_ptr, query_start_loc_ptr,
    num_slots,
    dim: tl.constexpr,
    stride_bcx_tok, stride_bcx_dim: tl.constexpr,
    stride_istate_seq, stride_istate_dim, stride_istate_tok,
    stride_cache_indices: tl.constexpr,
    null_block_id: tl.constexpr,
    B_OFF: tl.constexpr,
    X_OFF: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    state_len: tl.constexpr = KERNEL_WIDTH - 1
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()

    pid_s = tl.program_id(0)
    seq_start = tl.load(query_start_loc_ptr + pid_s).to(tl.int64)
    seq_end = tl.load(query_start_loc_ptr + pid_s + 1).to(tl.int64)
    seqlen = seq_end - seq_start
    if seqlen <= 0:
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    conv_slot = tl.load(cache_indices_ptr + pid_s * stride_cache_indices).to(tl.int64)
    if conv_slot < 0 or conv_slot >= num_slots:
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return
    if HAS_NULL_BLOCK:
        if conv_slot == null_block_id:
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    idx_feats64 = idx_feats.to(tl.int64)

    bcx_dtype = bcx_ptr.dtype.element_ty
    state_dtype = conv_states_ptr.dtype.element_ty
    b_col = bcx_ptr + (B_OFF + idx_feats64) * stride_bcx_dim
    x_col = bcx_ptr + (X_OFF + idx_feats64) * stride_bcx_dim
    istate_base = conv_states_ptr + conv_slot * stride_istate_seq + idx_feats64 * stride_istate_dim
    load_init = tl.load(has_initial_states_ptr + pid_s).to(tl.int1)

    for i in tl.static_range(0, state_len):
        if state_len - i == 1:
            c_val = _load_bx(b_col, x_col, (seq_end - 1) * stride_bcx_tok, mask_w, bcx_dtype).to(state_dtype)
        elif seqlen >= (state_len - i):
            c_val = _load_bx(b_col, x_col, (seq_end - (state_len - i)) * stride_bcx_tok, mask_w, bcx_dtype).to(state_dtype)
        elif load_init:
            c_val = tl.load(istate_base + (i + seqlen) * stride_istate_tok, mask=mask_w, other=0.0).to(state_dtype)
        else:
            c_val = tl.zeros((BLOCK_N,), dtype=state_dtype)
        tl.store(istate_base + i * stride_istate_tok, c_val, mask=mask_w)

    if LAUNCH_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fused_gated_short_conv_update_kernel(
    bcx_ptr, w_ptr, bias_ptr, conv_state_ptr, state_indices_ptr, o_ptr,
    batch, num_slots,
    dim: tl.constexpr,
    stride_bcx_tok, stride_bcx_dim: tl.constexpr,
    stride_w_dim: tl.constexpr, stride_w_width: tl.constexpr,
    stride_istate_seq, stride_istate_dim, stride_istate_tok,
    stride_state_indices: tl.constexpr,
    stride_o_tok, stride_o_dim: tl.constexpr,
    null_block_id: tl.constexpr,
    B_OFF: tl.constexpr,
    C_OFF: tl.constexpr,
    X_OFF: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LAUNCH_PDL: tl.constexpr,
):
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()

    idx_seq = tl.program_id(0).to(tl.int64)
    if idx_seq >= batch:
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    idx_feats64 = idx_feats.to(tl.int64)
    o_ptrs = o_ptr + idx_seq * stride_o_tok + idx_feats64 * stride_o_dim

    conv_slot = tl.load(state_indices_ptr + idx_seq * stride_state_indices).to(tl.int64)
    is_skip = (conv_slot < 0) or (conv_slot >= num_slots)
    if HAS_NULL_BLOCK:
        is_skip = is_skip or (conv_slot == null_block_id)
    if is_skip:
        tl.store(o_ptrs, tl.zeros((BLOCK_N,), dtype=o_ptr.dtype.element_ty), mask=mask_w)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()
        return

    bcx_dtype = bcx_ptr.dtype.element_ty
    state_dtype = conv_state_ptr.dtype.element_ty
    out_dtype = o_ptr.dtype.element_ty

    tok_base = bcx_ptr + idx_seq * stride_bcx_tok
    b_cur = tl.load(tok_base + (B_OFF + idx_feats64) * stride_bcx_dim, mask=mask_w, other=0.0)
    c_cur = tl.load(tok_base + (C_OFF + idx_feats64) * stride_bcx_dim, mask=mask_w, other=0.0)
    x_cur = tl.load(tok_base + (X_OFF + idx_feats64) * stride_bcx_dim, mask=mask_w, other=0.0)
    bx_act = (b_cur.to(tl.float32) * x_cur.to(tl.float32)).to(bcx_dtype)
    bx_st = bx_act.to(state_dtype)
    bx_f32 = bx_act.to(tl.float32)

    st_base = conv_state_ptr + conv_slot * stride_istate_seq + idx_feats64 * stride_istate_dim
    w_base = w_ptr + idx_feats64 * stride_w_dim

    if HAS_BIAS:
        acc = tl.load(bias_ptr + idx_feats64, mask=mask_w, other=0.0).to(tl.float32)
    else:
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    c0 = tl.load(st_base, mask=mask_w, other=0.0)
    w0 = tl.load(w_base, mask=mask_w, other=0.0).to(tl.float32)
    acc = acc + c0.to(tl.float32) * w0
    for i in tl.static_range(0, KERNEL_WIDTH - 2):
        c_next = tl.load(st_base + (i + 1) * stride_istate_tok, mask=mask_w, other=0.0)
        w_next = tl.load(w_base + (i + 1) * stride_w_width, mask=mask_w, other=0.0).to(tl.float32)
        acc = acc + c_next.to(tl.float32) * w_next
        tl.store(st_base + i * stride_istate_tok, c_next, mask=mask_w)
    w_last = tl.load(w_base + (KERNEL_WIDTH - 1) * stride_w_width, mask=mask_w, other=0.0).to(tl.float32)
    acc = acc + bx_f32 * w_last
    tl.store(st_base + (KERNEL_WIDTH - 2) * stride_istate_tok, bx_st, mask=mask_w)

    y_out = (c_cur.to(tl.float32) * acc.to(bcx_dtype).to(tl.float32)).to(out_dtype)
    y_chk = y_out.to(tl.float32)
    bad = (~(tl.abs(y_chk) < float('inf'))) & mask_w
    tl.device_assert(tl.sum(bad.to(tl.int32)) == 0, 'nonfinite history contraction output')
    tl.store(o_ptrs, y_out, mask=mask_w)
    if LAUNCH_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_gated_short_conv_prefill(
    bcx, weight, bias, conv_state, query_start_loc, cache_indices,
    has_initial_states, out, gate_order,
    *, null_block_id=0,
):
    dim, width = int(weight.shape[0]), int(weight.shape[1])
    if width not in (2, 3, 4, 5):
        raise ValueError(f'fused gated short conv supports kernel width in (2, 3, 4, 5), got {width}')
    num_seqs = int(query_start_loc.shape[0]) - 1
    total_tokens = int(bcx.shape[0])
    if num_seqs <= 0 or total_tokens <= 0:
        return
    _, _, use_pdl = _device_props(bcx.device)
    block_m = 128 if total_tokens >= 256 else 64
    block_n = 128 if dim >= 128 else 64
    null_val = 0 if null_block_id is None else int(null_block_id)
    bias_arg = bias if bias is not None else weight
    fwd_kwargs = {'num_stages': 2, 'num_warps': 4, 'debug': True}
    state_kwargs = {'num_warps': 4}
    if use_pdl:
        fwd_kwargs['launch_pdl'] = True
        state_kwargs['launch_pdl'] = True
    num_slots = int(conv_state.shape[0])
    _fused_gated_short_conv_fwd_kernel[(triton.cdiv(total_tokens, block_m), triton.cdiv(dim, block_n))](
        bcx, weight, bias_arg, conv_state,
        cache_indices, has_initial_states, query_start_loc,
        out,
        num_seqs, total_tokens, num_slots,
        dim,
        bcx.stride(0), bcx.stride(1),
        weight.stride(0), weight.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        cache_indices.stride(0),
        out.stride(0), out.stride(1),
        null_val,
        B_OFF=int(gate_order[0]) * dim,
        C_OFF=int(gate_order[1]) * dim,
        X_OFF=int(gate_order[2]) * dim,
        HAS_BIAS=(bias is not None),
        KERNEL_WIDTH=width,
        HAS_NULL_BLOCK=(null_block_id is not None),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        LAUNCH_PDL=use_pdl,
        **fwd_kwargs,
    )
    state_block_n = 256 if dim >= 256 else 64
    _fused_gated_short_conv_state_kernel[(num_seqs, triton.cdiv(dim, state_block_n))](
        bcx, conv_state,
        cache_indices, has_initial_states, query_start_loc,
        num_slots,
        dim,
        bcx.stride(0), bcx.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        cache_indices.stride(0),
        null_val,
        B_OFF=int(gate_order[0]) * dim,
        X_OFF=int(gate_order[2]) * dim,
        KERNEL_WIDTH=width,
        HAS_NULL_BLOCK=(null_block_id is not None),
        BLOCK_N=state_block_n,
        LAUNCH_PDL=use_pdl,
        **state_kwargs,
    )


def fused_gated_short_conv_decode(
    bcx, weight, bias, conv_state, state_indices, out, gate_order,
    *, null_block_id=0,
):
    batch = int(bcx.shape[0])
    dim, width = int(weight.shape[0]), int(weight.shape[1])
    if width not in (2, 3, 4, 5):
        raise ValueError(f'fused gated short conv supports kernel width in (2, 3, 4, 5), got {width}')
    if batch <= 0:
        return
    idx_1d = state_indices[:, 0] if state_indices.ndim > 1 else state_indices
    _, _, use_pdl = _device_props(bcx.device)
    block_n = 256
    null_val = 0 if null_block_id is None else int(null_block_id)
    bias_arg = bias if bias is not None else weight
    kwargs = {'num_warps': 4, 'debug': True}
    if use_pdl:
        kwargs['launch_pdl'] = True
    _fused_gated_short_conv_update_kernel[(batch, triton.cdiv(dim, block_n))](
        bcx, weight, bias_arg, conv_state, idx_1d, out,
        batch, int(conv_state.shape[0]),
        dim,
        bcx.stride(0), bcx.stride(1),
        weight.stride(0), weight.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        idx_1d.stride(0),
        out.stride(0), out.stride(1),
        null_val,
        B_OFF=int(gate_order[0]) * dim,
        C_OFF=int(gate_order[1]) * dim,
        X_OFF=int(gate_order[2]) * dim,
        HAS_BIAS=(bias is not None),
        KERNEL_WIDTH=width,
        HAS_NULL_BLOCK=(null_block_id is not None),
        BLOCK_N=block_n,
        LAUNCH_PDL=use_pdl,
        **kwargs,
    )


