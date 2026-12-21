"""Window SDPA prefill kernels and history segment/batched decode runners."""
import torch
import triton
import triton.language as tl

from infergen.acceleration.recurrence.short_conv_kernels import (
    _check_finite_output,
    _ring_write,
    _ring_unwrap,
    _can_use_triton_sdpa,
    _device_props,
)

@triton.jit
def _sdpa_prefill_tile_step(
    q_tile, k_ptr, v_ptr, va_ptr,
    offs_n64, k_h_off, v_h_off, va_h_off,
    sk_t, sk_d, sv_t, sv_d, sva_t, sva_d,
    offs_d64, offs_dv64, d_mask, dv_mask,
    n_mask, valid, qk_scale, m_i, l_i, acc,
    MASKED: tl.constexpr,
    HAS_V_ADD: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
):
    k_ptrs = k_ptr + offs_n64[:, None] * sk_t + k_h_off + offs_d64[None, :] * sk_d
    if MASKED:
        k_raw = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
    else:
        k_raw = tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)
    if USE_FP32_DOT:
        qk = tl.dot(q_tile, tl.trans(k_raw.to(tl.float32)), input_precision='ieee', out_dtype=tl.float32) * qk_scale
    else:
        qk = tl.dot(q_tile, tl.trans(k_raw), out_dtype=tl.float32) * qk_scale
    if MASKED:
        qk = tl.where(valid, qk, -float('inf'))

    tile_max = tl.max(qk, axis=1)
    m_new = tl.maximum(m_i, tile_max)
    m_safe = tl.where(m_new > -float('inf'), m_new, 0.0)
    if USE_FP32_DOT:
        alpha = tl.where(m_i > -float('inf'), tl.exp(m_i - m_safe), 0.0)
        p = tl.exp(qk - m_safe[:, None])
    else:
        alpha = tl.where(m_i > -float('inf'), tl.math.exp2(m_i - m_safe), 0.0)
        p = tl.math.exp2(qk - m_safe[:, None])
    if MASKED:
        p = tl.where(valid, p, 0.0)
    l_i = l_i * alpha + tl.sum(p, axis=1)

    v_ptrs = v_ptr + offs_n64[:, None] * sv_t + v_h_off + offs_dv64[None, :] * sv_d
    if MASKED:
        v_raw = tl.load(v_ptrs, mask=n_mask[:, None] & dv_mask[None, :], other=0.0)
    else:
        v_raw = tl.load(v_ptrs, mask=dv_mask[None, :], other=0.0)
    if HAS_V_ADD:
        va_ptrs = va_ptr + offs_n64[:, None] * sva_t + va_h_off + offs_dv64[None, :] * sva_d
        if MASKED:
            va_raw = tl.load(va_ptrs, mask=n_mask[:, None] & dv_mask[None, :], other=0.0)
        else:
            va_raw = tl.load(va_ptrs, mask=dv_mask[None, :], other=0.0)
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
    acc = acc * alpha[:, None] + pv
    return m_new, l_i, acc


@triton.jit
def _sdpa_prefill_band(
    band_lo, band_hi, k_hi, q_global, m_mask, doc_q, doc_k_ptr, sdk_t, win_sub,
    q_tile, k_ptr, v_ptr, va_ptr,
    k_h_off, v_h_off, va_h_off,
    sk_t, sk_d, sv_t, sv_d, sva_t, sva_d,
    offs_d64, offs_dv64, d_mask, dv_mask,
    qk_scale, m_i, l_i, acc,
    SUB: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    HAS_V_ADD: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
):
    for k_base in range(band_lo, band_hi, BLOCK_N):
        offs_n = k_base + tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        if MASKED:
            n_mask = offs_n < k_hi
            dist = q_global[:, None] - offs_n[None, :]
            valid = m_mask[:, None] & n_mask[None, :] & (dist >= 0)
            if HAS_WINDOW:
                valid = valid & (dist < win_sub)
            if HAS_DOC:
                doc_k = tl.load(doc_k_ptr + (offs_n // SUB).to(tl.int64) * sdk_t, mask=n_mask, other=-2)
                valid = valid & (doc_q[:, None] == doc_k[None, :])
                if tl.sum(valid.to(tl.int32)) > 0:
                    m_i, l_i, acc = _sdpa_prefill_tile_step(
                        q_tile, k_ptr, v_ptr, va_ptr,
                        offs_n64, k_h_off, v_h_off, va_h_off,
                        sk_t, sk_d, sv_t, sv_d, sva_t, sva_d,
                        offs_d64, offs_dv64, d_mask, dv_mask,
                        n_mask, valid, qk_scale, m_i, l_i, acc,
                        True, HAS_V_ADD, USE_FP32_DOT,
                    )
            else:
                m_i, l_i, acc = _sdpa_prefill_tile_step(
                    q_tile, k_ptr, v_ptr, va_ptr,
                    offs_n64, k_h_off, v_h_off, va_h_off,
                    sk_t, sk_d, sv_t, sv_d, sva_t, sva_d,
                    offs_d64, offs_dv64, d_mask, dv_mask,
                    n_mask, valid, qk_scale, m_i, l_i, acc,
                    True, HAS_V_ADD, USE_FP32_DOT,
                )
        else:
            m_i, l_i, acc = _sdpa_prefill_tile_step(
                q_tile, k_ptr, v_ptr, va_ptr,
                offs_n64, k_h_off, v_h_off, va_h_off,
                sk_t, sk_d, sv_t, sv_d, sva_t, sva_d,
                offs_d64, offs_dv64, d_mask, dv_mask,
                0, 0, qk_scale, m_i, l_i, acc,
                False, HAS_V_ADD, USE_FP32_DOT,
            )
    return m_i, l_i, acc


@triton.jit
def _window_sdpa_prefill_kernel(
    q_ptr, k_ptr, v_ptr, va_ptr, doc_q_ptr, doc_k_ptr, out_ptr,
    sq_t, sq_h, sq_d,
    sk_t, sk_h, sk_d,
    sv_t, sv_h, sv_d,
    sva_t, sva_h, sva_d,
    sdq_t, sdk_t,
    so_t, so_h, so_d,
    scale, n_q, n_k, base_off_sub, win_sub,
    SUB: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_DOC: tl.constexpr,
    HAS_V_ADD: tl.constexpr,
    USE_FP32_DOT: tl.constexpr,
    DQ: tl.constexpr,
    DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    offs_m = q_start + tl.arange(0, BLOCK_M)
    m_mask = offs_m < n_q
    q_global = base_off_sub + offs_m

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < DQ
    offs_dv = tl.arange(0, BLOCK_DV)
    dv_mask = offs_dv < DV
    offs_d64 = offs_d.to(tl.int64)
    offs_dv64 = offs_dv.to(tl.int64)

    q_ptrs = q_ptr + offs_m[:, None].to(tl.int64) * sq_t + h.to(tl.int64) * sq_h + offs_d64[None, :] * sq_d
    q_raw = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
    q_tile = q_raw.to(tl.float32) if USE_FP32_DOT else q_raw
    qk_scale = tl.cast(scale if USE_FP32_DOT else (scale * 1.4426950408889634), tl.float32)

    if HAS_DOC:
        doc_q = tl.load(doc_q_ptr + (offs_m // SUB).to(tl.int64) * sdq_t, mask=m_mask, other=-1)
    else:
        doc_q = tl.zeros([BLOCK_M], dtype=tl.int32)

    q_min = base_off_sub + q_start
    q_max = tl.minimum(base_off_sub + n_q - 1, q_min + BLOCK_M - 1)
    k_hi = tl.minimum(n_k, base_off_sub + q_start + BLOCK_M)
    if HAS_WINDOW:
        k_lo = tl.maximum(0, q_min - win_sub + 1)
    else:
        k_lo = 0

    m_i = tl.full([BLOCK_M], -float('inf'), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)

    k_h_off = kv_h.to(tl.int64) * sk_h
    v_h_off = kv_h.to(tl.int64) * sv_h
    va_h_off = kv_h.to(tl.int64) * sva_h

    if HAS_DOC:
        m_i, l_i, acc = _sdpa_prefill_band(
            k_lo, k_hi, k_hi, q_global, m_mask, doc_q, doc_k_ptr, sdk_t, win_sub,
            q_tile, k_ptr, v_ptr, va_ptr, k_h_off, v_h_off, va_h_off,
            sk_t, sk_d, sv_t, sv_d, sva_t, sva_d, offs_d64, offs_dv64, d_mask, dv_mask,
            qk_scale, m_i, l_i, acc, SUB, BLOCK_N, True, HAS_WINDOW, True, HAS_V_ADD, USE_FP32_DOT,
        )
    else:
        if HAS_WINDOW:
            full_lo_raw = tl.maximum(k_lo, q_max - win_sub + 1)
            steps_lo = (full_lo_raw - k_lo + BLOCK_N - 1) // BLOCK_N
            mid_lo = tl.minimum(k_hi, k_lo + steps_lo * BLOCK_N)
        else:
            mid_lo = k_lo
        max_full_end = tl.minimum(k_hi, q_min + 1)
        steps_hi = tl.maximum(0, (max_full_end - k_lo) // BLOCK_N)
        mid_hi = tl.maximum(mid_lo, k_lo + steps_hi * BLOCK_N)

        m_i, l_i, acc = _sdpa_prefill_band(
            k_lo, mid_lo, k_hi, q_global, m_mask, doc_q, doc_k_ptr, sdk_t, win_sub,
            q_tile, k_ptr, v_ptr, va_ptr, k_h_off, v_h_off, va_h_off,
            sk_t, sk_d, sv_t, sv_d, sva_t, sva_d, offs_d64, offs_dv64, d_mask, dv_mask,
            qk_scale, m_i, l_i, acc, SUB, BLOCK_N, True, HAS_WINDOW, False, HAS_V_ADD, USE_FP32_DOT,
        )
        m_i, l_i, acc = _sdpa_prefill_band(
            mid_lo, mid_hi, k_hi, q_global, m_mask, doc_q, doc_k_ptr, sdk_t, win_sub,
            q_tile, k_ptr, v_ptr, va_ptr, k_h_off, v_h_off, va_h_off,
            sk_t, sk_d, sv_t, sv_d, sva_t, sva_d, offs_d64, offs_dv64, d_mask, dv_mask,
            qk_scale, m_i, l_i, acc, SUB, BLOCK_N, False, HAS_WINDOW, False, HAS_V_ADD, USE_FP32_DOT,
        )
        m_i, l_i, acc = _sdpa_prefill_band(
            mid_hi, k_hi, k_hi, q_global, m_mask, doc_q, doc_k_ptr, sdk_t, win_sub,
            q_tile, k_ptr, v_ptr, va_ptr, k_h_off, v_h_off, va_h_off,
            sk_t, sk_d, sv_t, sv_d, sva_t, sva_d, offs_d64, offs_dv64, d_mask, dv_mask,
            qk_scale, m_i, l_i, acc, SUB, BLOCK_N, True, HAS_WINDOW, False, HAS_V_ADD, USE_FP32_DOT,
        )

    is_nan = (l_i != l_i) | (m_i != m_i)
    has_val = (l_i > 0.0) & (~is_nan)
    l_safe = tl.where(has_val, l_i, 1.0)
    out = tl.where(is_nan[:, None], float('nan'), tl.where(has_val[:, None], acc / l_safe[:, None], 0.0))
    out_ptrs = out_ptr + offs_m[:, None].to(tl.int64) * so_t + h.to(tl.int64) * so_h + offs_dv64[None, :] * so_d
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & dv_mask[None, :])


def _triton_window_sdpa_prefill(sdpa, q_stream, k_full, v_full, doc_q_stream, doc_k_full, base_off,
                                v_add_full=None):
    sub = sdpa['sub']
    hq, hkv = sdpa['q_heads'], sdpa['kv_heads']
    dq, dv = sdpa['head_dim'], sdpa['v_head_dim']
    scale = float(sdpa['scale'])
    win_sub = sdpa['window_sub']
    fp32 = bool(sdpa['compute_fp32'])
    out_tail = tuple(sdpa['out_shape_tail'])
    seg_len = q_stream.shape[0]
    k_total = k_full.shape[0]
    n_q = seg_len * sub
    n_k = k_total * sub

    q_3d = q_stream.reshape(n_q, hq, dq)
    k_3d = k_full.reshape(n_k, hkv, dq)
    v_3d = v_full.reshape(n_k, hkv, dv)
    has_v_add = v_add_full is not None
    va_3d = v_add_full.reshape(n_k, hkv, dv) if has_v_add else v_3d

    has_doc = doc_q_stream is not None and doc_k_full is not None
    doc_q_1d = doc_q_stream.reshape(seg_len) if has_doc else q_3d
    doc_k_1d = doc_k_full.reshape(k_total) if has_doc else k_3d
    sdq_t = doc_q_1d.stride(0) if has_doc else 0
    sdk_t = doc_k_1d.stride(0) if has_doc else 0

    out_3d = torch.empty((n_q, hq, dv), dtype=q_stream.dtype, device=q_stream.device)
    block_d = max(16, triton.next_power_of_2(dq))
    block_dv = max(16, triton.next_power_of_2(dv))
    use_fp32_dot = fp32 or (q_stream.dtype == torch.float32) or (k_full.dtype != q_stream.dtype) or (v_full.dtype != q_stream.dtype)
    sm_count, smem_optin, _ = _device_props(q_stream.device)
    elem_bytes = 4 if use_fp32_dot else 2
    kv_stage_64 = 64 * (block_d + block_dv * (2 if has_v_add else 1)) * elem_bytes
    smem_budget = (smem_optin * 3) // 4
    if max(block_d, block_dv) <= 128 and not use_fp32_dot:
        q_128 = 128 * block_d * elem_bytes
        q_64 = 64 * block_d * elem_bytes
        if (win_sub is None and triton.cdiv(n_q, 128) * hq >= sm_count
                and q_128 + 3 * kv_stage_64 <= smem_budget):
            block_m, block_n = 128, 64
            n_warps = 8
            n_stages = 3
        else:
            block_m, block_n = 64, 64
            n_warps = 4
            n_stages = 3 if (q_64 + 3 * kv_stage_64 <= smem_budget) else 2
    else:
        block_m, block_n = 32, 32
        n_warps = 4
        n_stages = 2

    _window_sdpa_prefill_kernel[(triton.cdiv(n_q, block_m), hq)](
        q_3d, k_3d, v_3d, va_3d, doc_q_1d, doc_k_1d, out_3d,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_3d.stride(0), k_3d.stride(1), k_3d.stride(2),
        v_3d.stride(0), v_3d.stride(1), v_3d.stride(2),
        va_3d.stride(0), va_3d.stride(1), va_3d.stride(2),
        sdq_t, sdk_t,
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        scale, n_q, n_k, int(base_off * sub), 0 if win_sub is None else int(win_sub),
        SUB=sub,
        GQA_GROUP=hq // hkv,
        HAS_WINDOW=(win_sub is not None),
        HAS_DOC=has_doc,
        HAS_V_ADD=has_v_add,
        USE_FP32_DOT=use_fp32_dot,
        DQ=dq,
        DV=dv,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        BLOCK_DV=block_dv,
        num_warps=n_warps,
        num_stages=n_stages,
    )
    return out_3d.reshape(seg_len, *out_tail)


def _head_mix_attend(q, k, v, mask, scale, hq, hkv, dv, w1, w2, n_tok, k_len, out_tail, orig_dtype, fp32, *, batched_kv):
    if hq != hkv:
        rep = hq // hkv
        dim = 1 if batched_kv else 0
        k = k.repeat_interleave(rep, dim=dim)
        v = v.repeat_interleave(rep, dim=dim)
    if batched_kv:
        scores = (torch.matmul(q, k.transpose(-2, -1)) * scale).masked_fill(~mask, float('-inf'))
        probs = torch.softmax(scores, dim=-1).squeeze(2)
        a = torch.bmm(w1.reshape(n_tok, 1, hq).to(probs.dtype), probs).squeeze(1)
        out = torch.bmm(a.unsqueeze(1), v.transpose(1, 2).reshape(n_tok, k_len, hq * dv)).reshape(n_tok, hq, dv)
    else:
        scores = (torch.bmm(q, k.transpose(1, 2)) * scale).masked_fill(~mask.unsqueeze(0), float('-inf'))
        probs = torch.softmax(scores, dim=-1)
        a = torch.bmm(w1.reshape(n_tok, 1, hq).to(probs.dtype), probs.transpose(0, 1)).squeeze(1)
        out = torch.matmul(a, v.transpose(0, 1).reshape(k_len, hq * dv)).reshape(n_tok, hq, dv)
    out = out * w2.reshape(n_tok, hq, 1).to(out.dtype)
    if fp32:
        out = out.to(orig_dtype)
    return out.reshape(n_tok, *out_tail)


def _sdpa_prefill_segment(sdpa, q_stream, k_full, v_full, doc_q_stream, doc_k_full, base_off,
                          v_add_full=None, w1_stream=None, w2_stream=None):
    from torch.nn import functional as F
    sub = sdpa['sub']
    hq, hkv = sdpa['q_heads'], sdpa['kv_heads']
    dq, dv = sdpa['head_dim'], sdpa['v_head_dim']
    scale = sdpa['scale']
    win_sub = sdpa['window_sub']
    fp32 = sdpa['compute_fp32']
    hm = sdpa.get('head_mix')
    out_tail = tuple(sdpa['out_shape_tail'])
    seg_len = q_stream.shape[0]
    k_total = k_full.shape[0]
    orig_dtype = q_stream.dtype
    device = q_stream.device
    enable_gqa = hq != hkv

    if hm is not None:
        _check_finite_output(w1_stream)
        _check_finite_output(w2_stream)

    # Fast single-call FlashAttention when full causal without window, doc_id, v_add, or head_mix
    if hm is None and win_sub is None and doc_q_stream is None and base_off == 0 and v_add_full is None:
        q = q_stream.reshape(1, seg_len * sub, hq, dq).transpose(1, 2)
        k = k_full.reshape(1, k_total * sub, hkv, dq).transpose(1, 2)
        v = v_full.reshape(1, k_total * sub, hkv, dv).transpose(1, 2)
        if fp32:
            q, k, v = q.float(), k.float(), v.float()
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
        if fp32:
            out = out.to(orig_dtype)
        return out.transpose(1, 2).reshape(seg_len, *out_tail)

    if hm is None and q_stream.is_cuda and _can_use_triton_sdpa(sdpa):
        return _triton_window_sdpa_prefill(
            sdpa, q_stream, k_full, v_full, doc_q_stream, doc_k_full, base_off,
            v_add_full=v_add_full,
        )

    chunk_tok = (256 if win_sub is not None else 512) if hm is not None else (512 if (win_sub is not None or doc_q_stream is not None) else 1024)
    win_tok = None if win_sub is None else (1 + (win_sub - 1 + sub - 1) // sub)
    chunks = []
    for off in range(0, seg_len, chunk_tok):
        blk = min(chunk_tok, seg_len - off)
        hi = base_off + off + blk
        lo = 0 if win_tok is None else max(0, base_off + off - (win_tok - 1))
        q_blk = q_stream[off:off + blk].reshape(1, blk * sub, hq, dq).transpose(1, 2)
        k_blk = k_full[lo:hi].reshape(1, (hi - lo) * sub, hkv, dq).transpose(1, 2)
        v_slice = v_full[lo:hi]
        if v_add_full is not None:
            v_slice = v_slice + v_add_full[lo:hi].reshape(v_slice.shape)
        v_blk = v_slice.reshape(1, (hi - lo) * sub, hkv, dv).transpose(1, 2)
        q_pos = torch.arange((base_off + off) * sub, hi * sub, device=device)
        k_pos = torch.arange(lo * sub, hi * sub, device=device)
        dist = q_pos[:, None] - k_pos[None, :]
        mask = dist >= 0
        if win_sub is not None:
            mask = mask & (dist < win_sub)
        if doc_q_stream is not None and doc_k_full is not None:
            dq_v = doc_q_stream[off:off + blk].reshape(-1)
            dk_v = doc_k_full[lo:hi].reshape(-1)
            if sub > 1:
                dq_v = dq_v.repeat_interleave(sub)
                dk_v = dk_v.repeat_interleave(sub)
            mask = mask & (dq_v[:, None] == dk_v[None, :])
        if fp32:
            q_blk, k_blk, v_blk = q_blk.float(), k_blk.float(), v_blk.float()
        if hm is not None:
            chunks.append(_head_mix_attend(
                q_blk.squeeze(0), k_blk.squeeze(0), v_blk.squeeze(0), mask, scale,
                hq, hkv, dv, w1_stream[off:off + blk], w2_stream[off:off + blk],
                blk, hi - lo, out_tail, orig_dtype, fp32, batched_kv=False,
            ))
        else:
            out_blk = F.scaled_dot_product_attention(
                q_blk, k_blk, v_blk, attn_mask=mask.unsqueeze(0).unsqueeze(0),
                scale=scale, enable_gqa=enable_gqa,
            )
            if fp32:
                out_blk = out_blk.to(orig_dtype)
            chunks.append(out_blk.transpose(1, 2).reshape(blk, *out_tail))
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)


def _sdpa_batched_decode(sdpa, q_batch, k_batch, v_batch, doc_q_batch, doc_k_batch,
                         d_pos, cap, window, v_add_batch=None, *, sanitize_invalid=False,
                         w1_batch=None, w2_batch=None):
    from torch.nn import functional as F
    B = q_batch.shape[0]
    k_len = k_batch.shape[1]
    sub = sdpa['sub']
    hq, hkv = sdpa['q_heads'], sdpa['kv_heads']
    dq, dv = sdpa['head_dim'], sdpa['v_head_dim']
    scale = sdpa['scale']
    win_sub = sdpa['window_sub']
    fp32 = sdpa['compute_fp32']
    hm = sdpa.get('head_mix')
    out_tail = tuple(sdpa['out_shape_tail'])
    orig_dtype = q_batch.dtype
    device = q_batch.device
    enable_gqa = hq != hkv

    if hm is not None:
        _check_finite_output(w1_batch)
        _check_finite_output(w2_batch)

    q = q_batch.reshape(B, sub, hq, dq).transpose(1, 2)

    s_idx = torch.arange(k_len, device=device)[None, :]  # [1, k_len]
    d_next = d_pos + 1  # [B]
    if window is not None:
        valid = (d_next[:, None] > cap) | (s_idx < d_next[:, None])
        tok_age = torch.remainder(d_pos[:, None] - s_idx, cap)
    else:
        valid = s_idx < d_next[:, None]
        tok_age = d_pos[:, None] - s_idx
    if sanitize_invalid:
        valid_kv = valid.view(B, k_len, 1, 1, 1)
        k = torch.where(
            valid_kv, k_batch.reshape(B, k_len, sub, hkv, dq), 0,
        ).reshape(B, k_len * sub, hkv, dq).transpose(1, 2)
        v_clean = torch.where(valid_kv, v_batch.reshape(B, k_len, sub, hkv, dv), 0)
        if v_add_batch is not None:
            v_clean = v_clean + torch.where(valid_kv, v_add_batch.reshape(B, k_len, sub, hkv, dv), 0)
        v = v_clean.reshape(B, k_len * sub, hkv, dv).transpose(1, 2)
    else:
        k = k_batch.reshape(B, k_len * sub, hkv, dq).transpose(1, 2)
        v_src = v_batch if v_add_batch is None else (v_batch + v_add_batch.reshape(v_batch.shape))
        v = v_src.reshape(B, k_len * sub, hkv, dv).transpose(1, 2)
    if sub == 1:
        mask = valid & (tok_age >= 0)
        if win_sub is not None:
            mask = mask & (tok_age < win_sub)
        if doc_q_batch is not None and doc_k_batch is not None:
            mask = mask & (doc_k_batch.reshape(B, k_len) == doc_q_batch.reshape(B, 1))
        mask = mask.view(B, 1, 1, k_len)
    else:
        q_sub = torch.arange(sub, device=device).view(1, sub, 1, 1)
        k_sub = torch.arange(sub, device=device).view(1, 1, 1, sub)
        sub_dist = tok_age.view(B, 1, k_len, 1) * sub + q_sub - k_sub
        mask = valid.view(B, 1, k_len, 1) & (sub_dist >= 0)
        if win_sub is not None:
            mask = mask & (sub_dist < win_sub)
        if doc_q_batch is not None and doc_k_batch is not None:
            doc_ok = (doc_k_batch.reshape(B, k_len) == doc_q_batch.reshape(B, 1)).view(B, 1, k_len, 1)
            mask = mask & doc_ok
        mask = mask.reshape(B, 1, sub, k_len * sub)
    if fp32:
        q, k, v = q.float(), k.float(), v.float()
    if hm is not None:
        return _head_mix_attend(
            q, k, v, mask, scale, hq, hkv, dv, w1_batch, w2_batch,
            B, k_len, out_tail, orig_dtype, fp32, batched_kv=True,
        )
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale, enable_gqa=enable_gqa,
    )
    if fp32:
        out = out.to(orig_dtype)
    return out.transpose(1, 2).reshape(B, *out_tail)


def _run_history_segment(owner, meta, slot_bufs, streams, extra, start, stop, first, *, write_back=True):
    contraction, cap, window = meta['contraction'], meta['capacity'], meta['window']
    axes, retained, ret_map = meta['axes'], meta['retained'], meta['ret_map']
    out_axis, sdpa = meta['out_axis'], meta['sdpa']
    n_streams, n_ret, seg_len = len(axes), len(retained), stop - start

    if window is not None:
        if first == 0:
            full_ret = [streams[idx][start:stop] for idx in retained]
            base_off = 0
        else:
            prev_ret = [_ring_unwrap(slot_bufs[r], first, cap) for r in range(n_ret)]
            full_ret = [torch.cat((prev_ret[r], streams[idx][start:stop]), dim=0)
                        for r, idx in enumerate(retained)]
            base_off = prev_ret[0].shape[0]
    else:
        n_tot = first + seg_len
        for r, idx in enumerate(retained):
            slot_bufs[r][first:n_tot].copy_(streams[idx][start:stop])
        full_ret = [slot_bufs[r][:n_tot] for r in range(n_ret)]
        base_off = first

    if sdpa is not None:
        dq_i, dk_i = sdpa['doc_q_idx'], sdpa['doc_k_idx']
        va_i, hm = sdpa.get('v_add_idx'), sdpa.get('head_mix')
        seg_out = _sdpa_prefill_segment(
            sdpa,
            streams[sdpa['q_idx']][start:stop],
            full_ret[ret_map[sdpa['k_idx']]],
            full_ret[ret_map[sdpa['v_idx']]],
            None if dq_i is None else streams[dq_i][start:stop],
            None if dk_i is None else full_ret[ret_map[dk_i]],
            base_off,
            v_add_full=None if va_i is None else full_ret[ret_map[va_i]],
            w1_stream=None if hm is None else streams[hm['w1_idx']][start:stop],
            w2_stream=None if hm is None else streams[hm['w2_idx']][start:stop],
        )
    else:
        chunk_outs = []
        for off in range(0, seg_len, 256):
            blk = min(256, seg_len - off)
            hi = base_off + off + blk
            lo = max(0, base_off + off - (cap - 1)) if window is not None else 0
            operands = [
                full_ret[ret_map[idx]][lo:hi].movedim(0, axes[idx]) if idx in ret_map
                else streams[idx][start + off:start + off + blk].movedim(0, axes[idx])
                for idx in range(n_streams)
            ]
            operands.append(blk)
            if extra:
                operands.extend(extra)
            chunk_outs.append(contraction(owner, *operands).movedim(out_axis, 0))
        seg_out = chunk_outs[0] if len(chunk_outs) == 1 else torch.cat(chunk_outs, dim=0)

    if window is not None and write_back:
        for r, idx in enumerate(retained):
            _ring_write(slot_bufs[r], streams[idx][start:stop], first, cap)
    return seg_out


