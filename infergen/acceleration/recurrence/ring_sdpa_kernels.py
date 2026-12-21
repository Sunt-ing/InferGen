"""Ring SDPA decode and head-mix Triton kernels."""
import torch
import triton
import triton.language as tl

from infergen.kernels.kv_decode import _tiled_lse_reduce_kernel
from infergen.acceleration.recurrence.short_conv_kernels import (
    _check_finite_output,
    _device_props,
)

@triton.jit
def _ring_k_bounds(pos, cap, win_sub, SUB: tl.constexpr, IS_RING: tl.constexpr, HAS_WINDOW: tl.constexpr):
    next_len = pos + 1
    if IS_RING:
        k_start = 0
        k_limit = tl.minimum(next_len, cap)
        pos_mod = pos % cap
    else:
        k_limit = next_len
        if HAS_WINDOW:
            if SUB == 1:
                k_start = tl.maximum(0, pos - win_sub + 1)
            else:
                win_tok = (win_sub + SUB - 1) // SUB + 1
                k_start = tl.maximum(0, pos - win_tok + 1)
        else:
            k_start = 0
        pos_mod = pos
    return k_start, k_limit, pos_mod


@triton.jit
def _ring_k_age_doc(
    offs_k, in_bounds, pos, pos_mod, cap, doc_q, doc_k_ptr, dk_slot_base, sdk_t,
    IS_RING: tl.constexpr, HAS_DOC: tl.constexpr,
):
    if IS_RING:
        diff = pos_mod - offs_k
        tok_age = tl.where(diff >= 0, diff, diff + cap)
    else:
        tok_age = pos - offs_k
    if HAS_DOC:
        doc_k = tl.load(
            doc_k_ptr + dk_slot_base + offs_k.to(tl.int64) * sdk_t,
            mask=in_bounds, other=doc_q + 1,
        )
        doc_ok = in_bounds & (doc_k == doc_q)
    else:
        doc_ok = in_bounds
    return tok_age, doc_ok


@triton.jit
def _ring_k_valid(
    offs_k, in_bounds, pos, pos_mod, cap, win_sub, doc_q, doc_k_ptr, dk_slot_base, sdk_t,
    IS_RING: tl.constexpr, HAS_WINDOW: tl.constexpr, HAS_DOC: tl.constexpr,
):
    tok_age, doc_ok = _ring_k_age_doc(
        offs_k, in_bounds, pos, pos_mod, cap, doc_q, doc_k_ptr, dk_slot_base, sdk_t,
        IS_RING, HAS_DOC,
    )
    valid = doc_ok & (tok_age >= 0)
    if HAS_WINDOW:
        valid = valid & (tok_age < win_sub)
    return valid


@triton.jit
def _online_softmax_update(qk, valid, m_i, l_i, AXIS: tl.constexpr, USE_FP32_DOT: tl.constexpr):
    tile_max = tl.max(qk, axis=AXIS)
    m_new = tl.maximum(m_i, tile_max)
    m_safe = tl.where(m_new > -float('inf'), m_new, 0.0)
    if AXIS == 1:
        diff_qk = qk - m_safe[:, None]
    else:
        diff_qk = qk - m_safe
    if USE_FP32_DOT:
        alpha = tl.where(m_i > -float('inf'), tl.exp(m_i - m_safe), 0.0)
        p = tl.where(valid, tl.exp(diff_qk), 0.0)
    else:
        alpha = tl.where(m_i > -float('inf'), tl.math.exp2(m_i - m_safe), 0.0)
        p = tl.where(valid, tl.math.exp2(diff_qk), 0.0)
    l_new = l_i * alpha + tl.sum(p, axis=AXIS)
    return m_new, l_new, alpha, p


@triton.jit
def _finalize_nan_safe_out(acc, m_i, l_i, IS_2D: tl.constexpr):
    is_nan = (l_i != l_i) | (m_i != m_i)
    has_val = (l_i > 0.0) & (~is_nan)
    l_safe = tl.where(has_val, l_i, 1.0)
    if IS_2D:
        out = tl.where(is_nan[:, None], float('nan'), tl.where(has_val[:, None], acc / l_safe[:, None], 0.0))
    else:
        out = tl.where(is_nan, float('nan'), tl.where(has_val, acc / l_safe, 0.0))
    return out, is_nan, has_val, l_safe


@triton.jit
def _load_v_dot(
    p, v_ptr, va_ptr, v_slot_base, va_slot_base, offs_k64, sv_t, sv_d, sva_t, sva_d,
    offs_dv64, v_mask, HAS_V_ADD: tl.constexpr, USE_FP32_DOT: tl.constexpr,
):
    v_ptrs = v_ptr + v_slot_base + offs_k64[:, None] * sv_t + offs_dv64[None, :] * sv_d
    v_raw = tl.load(v_ptrs, mask=v_mask, other=0.0)
    if HAS_V_ADD:
        va_ptrs = va_ptr + va_slot_base + offs_k64[:, None] * sva_t + offs_dv64[None, :] * sva_d
        va_raw = tl.load(va_ptrs, mask=v_mask, other=0.0)
        v_f32 = v_raw.to(tl.float32) + va_raw.to(tl.float32)
        if USE_FP32_DOT:
            pv = tl.dot(p, v_f32, input_precision='ieee', out_dtype=tl.float32)
        else:
            pv = tl.dot(p.to(v_raw.dtype), v_f32.to(v_raw.dtype), out_dtype=tl.float32)
    else:
        if USE_FP32_DOT:
            pv = tl.dot(p, v_raw.to(tl.float32), input_precision='ieee', out_dtype=tl.float32)
        else:
            pv = tl.dot(p.to(v_raw.dtype), v_raw, out_dtype=tl.float32)
    return pv


@triton.jit
def _ring_sdpa_decode_kernel(
    q_ptr, k_ptr, v_ptr, va_ptr, doc_q_ptr, doc_k_ptr,
    slots_ptr, pos_ptr, out_ptr,
    sq_b, sq_sub, sq_h, sq_d,
    sk_s, sk_t, sk_sub, sk_h, sk_d,
    sv_s, sv_t, sv_sub, sv_h, sv_d,
    sva_s, sva_t, sva_sub, sva_h, sva_d,
    sdk_s, sdk_t,
    so_b, so_sub, so_h, so_d,
    scale, cap, win_sub,
    SUB: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    IS_RING: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    HAS_V_ADD: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    qs = tl.program_id(2)
    kv_h = h // GQA_GROUP

    slot = tl.load(slots_ptr + b).to(tl.int64)
    pos = tl.load(pos_ptr + b).to(tl.int32)
    k_start, k_limit, pos_mod = _ring_k_bounds(pos, cap, win_sub, SUB, IS_RING, HAS_WINDOW)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < DQ
    offs_dv = tl.arange(0, BLOCK_DV)
    dv_mask = offs_dv < DV

    q_base = b.to(tl.int64) * sq_b + qs.to(tl.int64) * sq_sub + h.to(tl.int64) * sq_h
    q = tl.load(q_ptr + q_base + offs_d.to(tl.int64) * sq_d, mask=d_mask, other=0.0).to(tl.float32) * scale
    if HAS_DOC:
        doc_q = tl.load(doc_q_ptr + b)
    else:
        doc_q = 0

    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    k_slot_base = slot * sk_s + kv_h.to(tl.int64) * sk_h
    v_slot_base = slot * sv_s + kv_h.to(tl.int64) * sv_h
    va_slot_base = slot * sva_s + kv_h.to(tl.int64) * sva_h
    dk_slot_base = slot * sdk_s

    for k_base in range(k_start, k_limit, BLOCK_K):
        offs_k = k_base + tl.arange(0, BLOCK_K)
        in_bounds = offs_k < k_limit
        tok_age, doc_ok = _ring_k_age_doc(
            offs_k, in_bounds, pos, pos_mod, cap, doc_q, doc_k_ptr, dk_slot_base, sdk_t, IS_RING, HAS_DOC,
        )
        offs_k64 = offs_k.to(tl.int64)
        for ks in tl.static_range(SUB):
            sub_dist = tok_age * SUB + (qs - ks)
            valid = doc_ok & (sub_dist >= 0)
            if HAS_WINDOW:
                valid = valid & (sub_dist < win_sub)
            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                k_ptrs = k_ptr + k_slot_base + offs_k64[:, None] * sk_t + ks * sk_sub + offs_d[None, :].to(tl.int64) * sk_d
                k_tile = tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
                qk = tl.where(valid, tl.sum(k_tile * q[None, :], axis=1), -float('inf'))
                m_i, l_i, alpha, p = _online_softmax_update(qk, valid, m_i, l_i, 0, True)

                v_ptrs = v_ptr + v_slot_base + offs_k64[:, None] * sv_t + ks * sv_sub + offs_dv[None, :].to(tl.int64) * sv_d
                v_tile = tl.load(v_ptrs, mask=valid[:, None] & dv_mask[None, :], other=0.0).to(tl.float32)
                if HAS_V_ADD:
                    va_ptrs = va_ptr + va_slot_base + offs_k64[:, None] * sva_t + ks * sva_sub + offs_dv[None, :].to(tl.int64) * sva_d
                    v_tile = v_tile + tl.load(va_ptrs, mask=valid[:, None] & dv_mask[None, :], other=0.0).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)

    out, _, _, _ = _finalize_nan_safe_out(acc, m_i, l_i, False)
    out_base = b.to(tl.int64) * so_b + qs.to(tl.int64) * so_sub + h.to(tl.int64) * so_h
    tl.store(out_ptr + out_base + offs_dv.to(tl.int64) * so_d, out.to(out_ptr.dtype.element_ty), mask=dv_mask)


@triton.jit
def _ring_sdpa_decode_gqa_kernel(
    q_ptr, k_ptr, v_ptr, va_ptr, doc_q_ptr, doc_k_ptr,
    slots_ptr, pos_ptr, mid_o_ptr, mid_lse_ptr, out_ptr,
    sq_b, sq_h, sq_d,
    sk_s, sk_t, sk_h, sk_d,
    sv_s, sv_t, sv_h, sv_d,
    sva_s, sva_t, sva_h, sva_d,
    sdk_s, sdk_t,
    sm_b, sm_h, sm_s, sm_d,
    sl_b, sl_h, sl_s,
    so_b, so_h, so_d,
    scale, cap, win_sub, num_splits,
    GQA_GROUP: tl.constexpr,
    BLOCK_G: tl.constexpr,
    IS_RING: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    HAS_V_ADD: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
):
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    split_id = tl.program_id(2)

    slot = tl.load(slots_ptr + b).to(tl.int64)
    pos = tl.load(pos_ptr + b).to(tl.int32)
    k_start, k_limit, pos_mod = _ring_k_bounds(pos, cap, win_sub, 1, IS_RING, HAS_WINDOW)
    if SINGLE_SPLIT:
        s_lo, s_hi = k_start, k_limit
    else:
        total_k = tl.maximum(0, k_limit - k_start)
        n_tiles = (total_k + BLOCK_K - 1) // BLOCK_K
        tiles_per_split = (n_tiles + num_splits - 1) // num_splits
        s_lo = k_start + split_id * tiles_per_split * BLOCK_K
        s_hi = tl.minimum(s_lo + tiles_per_split * BLOCK_K, k_limit)

    offs_g = tl.arange(0, BLOCK_G)
    g_mask = offs_g < GQA_GROUP
    h_q64 = (kv_h * GQA_GROUP + offs_g).to(tl.int64)
    offs_d, offs_dv = tl.arange(0, BLOCK_D), tl.arange(0, BLOCK_DV)
    d_mask, dv_mask = offs_d < DQ, offs_dv < DV
    offs_d64, offs_dv64 = offs_d.to(tl.int64), offs_dv.to(tl.int64)

    b64 = b.to(tl.int64)
    q_ptrs = q_ptr + b64 * sq_b + h_q64[:, None] * sq_h + offs_d64[None, :] * sq_d
    q_raw = tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0)
    q_tile = q_raw.to(tl.float32) if USE_FP32_DOT else q_raw
    qk_scale = tl.cast(scale if USE_FP32_DOT else (scale * 1.4426950408889634), tl.float32)
    if HAS_DOC:
        doc_q = tl.load(doc_q_ptr + b)
    else:
        doc_q = 0

    m_i = tl.full([BLOCK_G], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_G], dtype=tl.float32)
    acc = tl.zeros([BLOCK_G, BLOCK_DV], dtype=tl.float32)
    k_slot_base = slot * sk_s + kv_h.to(tl.int64) * sk_h
    v_slot_base = slot * sv_s + kv_h.to(tl.int64) * sv_h
    va_slot_base = slot * sva_s + kv_h.to(tl.int64) * sva_h
    dk_slot_base = slot * sdk_s

    for k_base in range(s_lo, s_hi, BLOCK_K):
        offs_k = k_base + tl.arange(0, BLOCK_K)
        valid = _ring_k_valid(
            offs_k, offs_k < s_hi, pos, pos_mod, cap, win_sub, doc_q,
            doc_k_ptr, dk_slot_base, sdk_t, IS_RING, HAS_WINDOW, HAS_DOC,
        )
        offs_k64 = offs_k.to(tl.int64)
        k_ptrs = k_ptr + k_slot_base + offs_k64[:, None] * sk_t + offs_d64[None, :] * sk_d
        k_raw = tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
        if USE_FP32_DOT:
            qk = tl.dot(q_tile, tl.trans(k_raw.to(tl.float32)), input_precision='ieee', out_dtype=tl.float32) * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_raw), out_dtype=tl.float32) * qk_scale
        qk = tl.where(valid[None, :], qk, -float('inf'))
        m_i, l_i, alpha, p = _online_softmax_update(qk, valid[None, :], m_i, l_i, 1, USE_FP32_DOT)
        pv = _load_v_dot(
            p, v_ptr, va_ptr, v_slot_base, va_slot_base, offs_k64, sv_t, sv_d, sva_t, sva_d,
            offs_dv64, valid[:, None] & dv_mask[None, :], HAS_V_ADD, USE_FP32_DOT,
        )
        acc = acc * alpha[:, None] + pv

    out, is_nan, has_val, l_safe = _finalize_nan_safe_out(acc, m_i, l_i, True)
    if SINGLE_SPLIT:
        out_ptrs = out_ptr + b64 * so_b + h_q64[:, None] * so_h + offs_dv64[None, :] * so_d
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=g_mask[:, None] & dv_mask[None, :])
    else:
        m_nat = m_i if USE_FP32_DOT else (m_i * 0.6931471805599453)
        lse = tl.where(is_nan, float('nan'), tl.where(has_val, m_nat + tl.log(l_safe), -float('inf')))
        s64 = split_id.to(tl.int64)
        tl.store(mid_o_ptr + b64 * sm_b + h_q64[:, None] * sm_h + s64 * sm_s + offs_dv64[None, :] * sm_d, out, mask=g_mask[:, None] & dv_mask[None, :])
        tl.store(mid_lse_ptr + b64 * sl_b + h_q64 * sl_h + s64 * sl_s, lse, mask=g_mask)


@triton.jit
def _ring_head_mix_p_kernel(
    q_ptr, k_ptr, w1_ptr, doc_q_ptr, doc_k_ptr,
    slots_ptr, pos_ptr, out_ptr,
    sq_b, sq_h, sq_d,
    sk_s, sk_t, sk_h, sk_d,
    sw1_b, sw1_h,
    sdk_s, sdk_t,
    so_b, so_h, so_k,
    scale, cap, win_sub,
    GQA_GROUP: tl.constexpr,
    IS_RING: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    USE_ATOMIC: tl.constexpr,
    DQ: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // GQA_GROUP
    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)

    slot = tl.load(slots_ptr + b).to(tl.int64)
    pos = tl.load(pos_ptr + b).to(tl.int32)
    k_start, k_limit, pos_mod = _ring_k_bounds(pos, cap, win_sub, 1, IS_RING, HAS_WINDOW)

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < DQ
    offs_d64 = offs_d.to(tl.int64)
    q = tl.load(q_ptr + b64 * sq_b + h64 * sq_h + offs_d64 * sq_d, mask=d_mask, other=0.0).to(tl.float32) * scale
    w1_h = tl.load(w1_ptr + b64 * sw1_b + h64 * sw1_h).to(tl.float32)
    if HAS_DOC:
        doc_q = tl.load(doc_q_ptr + b)
    else:
        doc_q = 0

    k_slot_base = slot * sk_s + kv_h.to(tl.int64) * sk_h
    dk_slot_base = slot * sdk_s

    m_i = -float('inf')
    l_i = 0.0
    for k_base in range(k_start, k_limit, BLOCK_K):
        offs_k = k_base + tl.arange(0, BLOCK_K)
        valid = _ring_k_valid(
            offs_k, offs_k < k_limit, pos, pos_mod, cap, win_sub, doc_q,
            doc_k_ptr, dk_slot_base, sdk_t, IS_RING, HAS_WINDOW, HAS_DOC,
        )
        if tl.sum(valid.to(tl.int32), axis=0) > 0:
            k_ptrs = k_ptr + k_slot_base + offs_k.to(tl.int64)[:, None] * sk_t + offs_d64[None, :] * sk_d
            k_tile = tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            qk = tl.where(valid, tl.sum(k_tile * q[None, :], axis=1), -float('inf'))
            m_i, l_i, _, _ = _online_softmax_update(qk, valid, m_i, l_i, 0, True)

    is_nan = (l_i != l_i) | (m_i != m_i)
    has_mass = (l_i > 0.0) & (~is_nan)
    lse = tl.where(is_nan, float('nan'), tl.where(has_mass, m_i + tl.log(tl.where(has_mass, l_i, 1.0)), 0.0))
    out_base = b64 * so_b + (0 if USE_ATOMIC else h64 * so_h)

    for k_base in range(k_start, k_limit, BLOCK_K):
        offs_k = k_base + tl.arange(0, BLOCK_K)
        in_bounds = offs_k < k_limit
        valid = _ring_k_valid(
            offs_k, in_bounds, pos, pos_mod, cap, win_sub, doc_q,
            doc_k_ptr, dk_slot_base, sdk_t, IS_RING, HAS_WINDOW, HAS_DOC,
        )
        rel_k64 = (offs_k - k_start).to(tl.int64)
        if (has_mass | is_nan) and tl.sum(valid.to(tl.int32), axis=0) > 0:
            k_ptrs = k_ptr + k_slot_base + offs_k.to(tl.int64)[:, None] * sk_t + offs_d64[None, :] * sk_d
            k_tile = tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
            qk = tl.sum(k_tile * q[None, :], axis=1)
            contrib = tl.where(valid, w1_h * tl.exp(qk - lse), 0.0)
        else:
            contrib = tl.zeros([BLOCK_K], dtype=tl.float32)
        if USE_ATOMIC:
            tl.atomic_add(out_ptr + out_base + rel_k64 * so_k, contrib, mask=in_bounds)
        else:
            tl.store(out_ptr + out_base + rel_k64 * so_k, contrib, mask=in_bounds)


@triton.jit
def _ring_head_mix_v_kernel(
    a_ptr, v_ptr, va_ptr, w2_ptr,
    slots_ptr, pos_ptr, out_ptr,
    sa_b, sa_k,
    sv_s, sv_t, sv_h, sv_d,
    sva_s, sva_t, sva_h, sva_d,
    sw2_b, sw2_h,
    so_b, so_h, so_d,
    cap, win_sub,
    GQA_GROUP: tl.constexpr,
    IS_RING: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_V_ADD: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // GQA_GROUP
    b64 = b.to(tl.int64)
    h64 = h.to(tl.int64)

    slot = tl.load(slots_ptr + b).to(tl.int64)
    pos = tl.load(pos_ptr + b).to(tl.int32)
    k_start, k_limit, _ = _ring_k_bounds(pos, cap, win_sub, 1, IS_RING, HAS_WINDOW)

    offs_dv = tl.arange(0, BLOCK_DV)
    dv_mask = offs_dv < DV
    offs_dv64 = offs_dv.to(tl.int64)
    w2_h = tl.load(w2_ptr + b64 * sw2_b + h64 * sw2_h).to(tl.float32)

    v_slot_base = slot * sv_s + kv_h.to(tl.int64) * sv_h
    va_slot_base = slot * sva_s + kv_h.to(tl.int64) * sva_h
    a_base = b64 * sa_b
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    for k_base in range(k_start, k_limit, BLOCK_K):
        offs_k = k_base + tl.arange(0, BLOCK_K)
        in_bounds = offs_k < k_limit
        rel_k64 = (offs_k - k_start).to(tl.int64)
        a_vals = tl.load(a_ptr + a_base + rel_k64 * sa_k, mask=in_bounds, other=0.0).to(tl.float32)
        valid_v = in_bounds & (a_vals != 0.0)
        if tl.sum(valid_v.to(tl.int32), axis=0) > 0:
            offs_k64 = offs_k.to(tl.int64)
            v_ptrs = v_ptr + v_slot_base + offs_k64[:, None] * sv_t + offs_dv64[None, :] * sv_d
            v_tile = tl.load(v_ptrs, mask=valid_v[:, None] & dv_mask[None, :], other=0.0).to(tl.float32)
            if HAS_V_ADD:
                va_ptrs = va_ptr + va_slot_base + offs_k64[:, None] * sva_t + offs_dv64[None, :] * sva_d
                v_tile = v_tile + tl.load(va_ptrs, mask=valid_v[:, None] & dv_mask[None, :], other=0.0).to(tl.float32)
            acc = acc + tl.sum(a_vals[:, None] * v_tile, axis=0)

    out_vals = w2_h * acc
    tl.store(out_ptr + b64 * so_b + h64 * so_h + offs_dv64 * so_d,
             out_vals.to(out_ptr.dtype.element_ty), mask=dv_mask)


def _prep_sdpa_launch(sdpa, q_batch, k_cache, v_cache, doc_q_batch, doc_k_cache, d_slots, d_pos, cap, v_add_cache):
    B = q_batch.shape[0]
    sub = sdpa['sub']
    hq, hkv = sdpa['q_heads'], sdpa['kv_heads']
    dq, dv = sdpa['head_dim'], sdpa['v_head_dim']
    scale = float(sdpa['scale'])
    win_sub = sdpa['window_sub']
    out_tail = tuple(sdpa['out_shape_tail'])
    gqa_group = hq // hkv
    num_slots = k_cache.shape[0]
    has_v_add = v_add_cache is not None
    has_doc = doc_q_batch is not None and doc_k_cache is not None
    doc_q_1d = doc_q_batch.reshape(B).contiguous() if has_doc else d_pos
    doc_k_2d = doc_k_cache.reshape(num_slots, cap) if has_doc else d_pos.unsqueeze(0)
    sdk_s, sdk_t = (doc_k_2d.stride(0), doc_k_2d.stride(1)) if has_doc else (0, 0)
    block_d = max(16, triton.next_power_of_2(dq))
    block_dv = max(16, triton.next_power_of_2(dv))
    d_slots_c, d_pos_c = d_slots.contiguous(), d_pos.contiguous()
    return (
        B, sub, hq, hkv, dq, dv, scale, win_sub, out_tail, gqa_group, num_slots,
        has_v_add, has_doc, doc_q_1d, doc_k_2d, sdk_s, sdk_t, block_d, block_dv, d_slots_c, d_pos_c,
    )


def _triton_ring_head_mix_sdpa_decode(sdpa, q_batch, k_cache, v_cache, doc_q_batch, doc_k_cache,
                                      d_slots, d_pos, cap, window, w1_batch, w2_batch, v_add_cache=None):
    _check_finite_output(w1_batch)
    _check_finite_output(w2_batch)
    (
        B, _sub, hq, hkv, dq, dv, scale, win_sub, out_tail, gqa_group, num_slots,
        has_v_add, has_doc, doc_q_1d, doc_k_2d, sdk_s, sdk_t, block_d, block_dv, d_slots_c, d_pos_c,
    ) = _prep_sdpa_launch(sdpa, q_batch, k_cache, v_cache, doc_q_batch, doc_k_cache, d_slots, d_pos, cap, v_add_cache)

    q_3d = q_batch.reshape(B, hq, dq)
    k_4d = k_cache.reshape(num_slots, cap, hkv, dq)
    v_4d = v_cache.reshape(num_slots, cap, hkv, dv)
    va_4d = v_add_cache.reshape(num_slots, cap, hkv, dv) if has_v_add else v_4d
    w1_2d = w1_batch.reshape(B, hq).contiguous()
    w2_2d = w2_batch.reshape(B, hq).contiguous()

    is_ring = window is not None
    buf_k = int(cap) if is_ring else (min(int(cap), int(win_sub)) if win_sub is not None else int(cap))
    use_atomic = buf_k > 1024
    block_k = 64 if max(block_d, block_dv) <= 128 else 32

    if use_atomic:
        a_buf = torch.zeros((B, buf_k), dtype=torch.float32, device=q_batch.device)
        p_out, so_b, so_h, so_k = a_buf, a_buf.stride(0), 0, a_buf.stride(1)
    else:
        pw_buf = torch.zeros((B, hq, buf_k), dtype=torch.float32, device=q_batch.device)
        p_out, so_b, so_h, so_k = pw_buf, pw_buf.stride(0), pw_buf.stride(1), pw_buf.stride(2)

    _ring_head_mix_p_kernel[(B, hq)](
        q_3d, k_4d, w1_2d, doc_q_1d, doc_k_2d,
        d_slots_c, d_pos_c, p_out,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_4d.stride(0), k_4d.stride(1), k_4d.stride(2), k_4d.stride(3),
        w1_2d.stride(0), w1_2d.stride(1),
        sdk_s, sdk_t,
        so_b, so_h, so_k,
        scale, int(cap), 0 if win_sub is None else int(win_sub),
        GQA_GROUP=gqa_group,
        IS_RING=is_ring,
        HAS_WINDOW=(win_sub is not None),
        HAS_DOC=has_doc,
        USE_ATOMIC=use_atomic,
        DQ=dq,
        BLOCK_D=block_d,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    if not use_atomic:
        a_buf = pw_buf.sum(dim=1)

    out_3d = torch.empty((B, hq, dv), dtype=q_batch.dtype, device=q_batch.device)
    _ring_head_mix_v_kernel[(B, hq)](
        a_buf, v_4d, va_4d, w2_2d,
        d_slots_c, d_pos_c, out_3d,
        a_buf.stride(0), a_buf.stride(1),
        v_4d.stride(0), v_4d.stride(1), v_4d.stride(2), v_4d.stride(3),
        va_4d.stride(0), va_4d.stride(1), va_4d.stride(2), va_4d.stride(3),
        w2_2d.stride(0), w2_2d.stride(1),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        int(cap), 0 if win_sub is None else int(win_sub),
        GQA_GROUP=gqa_group,
        IS_RING=is_ring,
        HAS_WINDOW=(win_sub is not None),
        HAS_V_ADD=has_v_add,
        DV=dv,
        BLOCK_DV=block_dv,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    return out_3d.reshape(B, *out_tail)


def _triton_ring_sdpa_decode(sdpa, q_batch, k_cache, v_cache, doc_q_batch, doc_k_cache,
                             d_slots, d_pos, cap, window, v_add_cache=None,
                             w1_batch=None, w2_batch=None):
    if sdpa.get('head_mix') is not None:
        return _triton_ring_head_mix_sdpa_decode(
            sdpa, q_batch, k_cache, v_cache, doc_q_batch, doc_k_cache,
            d_slots, d_pos, cap, window, w1_batch, w2_batch, v_add_cache=v_add_cache,
        )
    (
        B, sub, hq, hkv, dq, dv, scale, win_sub, out_tail, gqa_group, num_slots,
        has_v_add, has_doc, doc_q_1d, doc_k_2d, sdk_s, sdk_t, block_d, block_dv, d_slots_c, d_pos_c,
    ) = _prep_sdpa_launch(sdpa, q_batch, k_cache, v_cache, doc_q_batch, doc_k_cache, d_slots, d_pos, cap, v_add_cache)
    fp32 = bool(sdpa.get('compute_fp32', False))

    q_4d = q_batch.reshape(B, sub, hq, dq)
    k_5d = k_cache.reshape(num_slots, cap, sub, hkv, dq)
    v_5d = v_cache.reshape(num_slots, cap, sub, hkv, dv)
    va_5d = v_add_cache.reshape(num_slots, cap, sub, hkv, dv) if has_v_add else v_5d

    out_4d = torch.empty((B, sub, hq, dv), dtype=q_batch.dtype, device=q_batch.device)
    use_fp32_dot = (fp32 or q_batch.dtype == torch.float32
                    or k_cache.dtype != q_batch.dtype or v_cache.dtype != q_batch.dtype)
    sm_count, smem_optin, _ = _device_props(q_batch.device)
    elem_bytes = 4 if use_fp32_dot else 2
    kv_row_bytes = (block_d + block_dv * (2 if has_v_add else 1)) * elem_bytes
    smem_budget = (smem_optin * 3) // 4
    if not use_fp32_dot and not has_v_add and max(block_d, block_dv) <= 128 and 3 * 128 * kv_row_bytes <= smem_budget:
        block_k, n_stages = 128, 3
    elif max(block_d, block_dv) <= 128:
        block_k = 64
        n_stages = 3 if (not use_fp32_dot and 3 * 64 * kv_row_bytes <= smem_budget) else 2
    else:
        block_k, n_stages = 32, 2

    if sub == 1 and 1 < gqa_group <= 16:
        q_3d, k_4d, v_4d, va_4d, out_3d = q_4d.squeeze(1), k_5d.squeeze(2), v_5d.squeeze(2), va_5d.squeeze(2), out_4d.squeeze(1)
        block_g = max(16, triton.next_power_of_2(gqa_group))
        eff_k = int(cap) if win_sub is None else min(int(cap), int(win_sub))
        eff_tiles = max(1, (eff_k + block_k - 1) // block_k)
        base_ctas = B * hkv
        if base_ctas < sm_count and eff_tiles >= 8:
            want_splits = max(1, (2 * sm_count + base_ctas - 1) // base_ctas)
            num_splits = min(want_splits, eff_tiles // 4, 64)
        else:
            num_splits = 1
        if num_splits == 1:
            mid_o, mid_lse = out_3d.unsqueeze(2), d_pos
            sm_b = sm_h = sm_s = sm_d = sl_b = sl_h = sl_s = 0
        else:
            mid_o = torch.empty((B, hq, num_splits, dv), dtype=torch.float32, device=q_batch.device)
            mid_lse = torch.empty((B, hq, num_splits), dtype=torch.float32, device=q_batch.device)
            sm_b, sm_h, sm_s, sm_d = mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3)
            sl_b, sl_h, sl_s = mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2)
        _ring_sdpa_decode_gqa_kernel[(B, hkv, num_splits)](
            q_3d, k_4d, v_4d, va_4d, doc_q_1d, doc_k_2d,
            d_slots_c, d_pos_c, mid_o, mid_lse, out_3d,
            q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
            k_4d.stride(0), k_4d.stride(1), k_4d.stride(2), k_4d.stride(3),
            v_4d.stride(0), v_4d.stride(1), v_4d.stride(2), v_4d.stride(3),
            va_4d.stride(0), va_4d.stride(1), va_4d.stride(2), va_4d.stride(3),
            sdk_s, sdk_t,
            sm_b, sm_h, sm_s, sm_d,
            sl_b, sl_h, sl_s,
            out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
            scale, int(cap), 0 if win_sub is None else int(win_sub), int(num_splits),
            GQA_GROUP=gqa_group,
            BLOCK_G=block_g,
            IS_RING=(window is not None),
            HAS_WINDOW=(win_sub is not None),
            HAS_DOC=has_doc,
            HAS_V_ADD=has_v_add,
            USE_FP32_DOT=use_fp32_dot,
            DQ=dq,
            DV=dv,
            BLOCK_D=block_d,
            BLOCK_DV=block_dv,
            BLOCK_K=block_k,
            SINGLE_SPLIT=(num_splits == 1),
            num_warps=4,
            num_stages=n_stages,
        )
        if num_splits > 1:
            block_s = triton.next_power_of_2(num_splits)
            _tiled_lse_reduce_kernel[(B, hq)](
                mid_o, mid_lse, out_3d,
                sm_b, sm_h, sm_s, sm_d, sl_b, sl_h, sl_s,
                out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
                int(num_splits), DV=dv, BLOCK_DV=block_dv,
                BLOCK_S=block_s, TILE_S=min(32, block_s), BATCHED=True, num_warps=4,
            )
        return out_4d.reshape(B, *out_tail)

    _ring_sdpa_decode_kernel[(B, hq, sub)](
        q_4d, k_5d, v_5d, va_5d, doc_q_1d, doc_k_2d,
        d_slots_c, d_pos_c, out_4d,
        q_4d.stride(0), q_4d.stride(1), q_4d.stride(2), q_4d.stride(3),
        k_5d.stride(0), k_5d.stride(1), k_5d.stride(2), k_5d.stride(3), k_5d.stride(4),
        v_5d.stride(0), v_5d.stride(1), v_5d.stride(2), v_5d.stride(3), v_5d.stride(4),
        va_5d.stride(0), va_5d.stride(1), va_5d.stride(2), va_5d.stride(3), va_5d.stride(4),
        sdk_s, sdk_t,
        out_4d.stride(0), out_4d.stride(1), out_4d.stride(2), out_4d.stride(3),
        scale, int(cap), 0 if win_sub is None else int(win_sub),
        SUB=sub,
        GQA_GROUP=gqa_group,
        IS_RING=(window is not None),
        HAS_WINDOW=(win_sub is not None),
        HAS_DOC=has_doc,
        HAS_V_ADD=has_v_add,
        DQ=dq,
        DV=dv,
        BLOCK_D=block_d,
        BLOCK_DV=block_dv,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )
    return out_4d.reshape(B, *out_tail)


