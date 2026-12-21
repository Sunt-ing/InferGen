"""Triton paged SDPA decode and prefill kernels."""

import torch


from infergen.kernels.kv_decode import _sdpa_online_softmax_step, _tiled_lse_reduce_kernel
from infergen.runtime.paged.rows import (
    _HAS_TRITON,
    _tl,
    _triton,
    _device_sm_count,
    _device_smem_optin,
)

if _HAS_TRITON:
    @_triton.jit
    def _paged_kv_tile_ptrs(
        ptr, bt_ptr, b, b_hi, h_off, s_b, s_r, s_d,
        offs_n64, offs_d64, page_in_tile, row_in_page64,
        PAGES_PER_TILE: _tl.constexpr,
        CHECK_HI: _tl.constexpr,
    ):
        if PAGES_PER_TILE == 1:
            phys = _tl.load(bt_ptr + b).to(_tl.int64)
            return ptr + phys * s_b + offs_n64[:, None] * s_r + h_off + offs_d64[None, :] * s_d
        b_idx = b + page_in_tile
        if CHECK_HI:
            phys = _tl.load(bt_ptr + b_idx, mask=(b_idx < b_hi), other=0).to(_tl.int64)
        else:
            phys = _tl.load(bt_ptr + b_idx).to(_tl.int64)
        return ptr + phys[:, None] * s_b + row_in_page64[:, None] * s_r + h_off + offs_d64[None, :] * s_d

    @_triton.jit
    def _paged_prefill_band(
        b_lo, b_hi, end_blk, seq_len, window, q_tile, q_pos, m_mask, d_mask, dv_mask,
        k_ptr, v_ptr, k_bt_ptr, v_bt_ptr, k_h_off, v_h_off,
        sk_b, sk_r, sk_d, sv_b, sv_r, sv_d,
        offs_n, r_in_blk, offs_n64, offs_d64, offs_dv64, page_in_tile, row_in_page, row_in_page64,
        qk_scale, m_i, l_i, acc,
        PAGES_PER_TILE: _tl.constexpr,
        BLOCK_ROWS: _tl.constexpr,
        IS_MASKED: _tl.constexpr,
        HAS_WINDOW: _tl.constexpr,
        USE_FP32_DOT: _tl.constexpr,
    ):
        for b in range(b_lo, b_hi, PAGES_PER_TILE):
            k_ptrs = _paged_kv_tile_ptrs(
                k_ptr, k_bt_ptr, b, end_blk, k_h_off, sk_b, sk_r, sk_d,
                offs_n64, offs_d64, page_in_tile, row_in_page64, PAGES_PER_TILE, IS_MASKED,
            )
            if IS_MASKED:
                if PAGES_PER_TILE == 1:
                    k_pos = b * BLOCK_ROWS + offs_n
                    in_blk = r_in_blk & (k_pos < seq_len)
                else:
                    b_idx = b + page_in_tile
                    k_pos = b_idx * BLOCK_ROWS + row_in_page
                    in_blk = (b_idx < end_blk) & (k_pos < seq_len)
                dist = q_pos[:, None] - k_pos[None, :]
                valid = m_mask[:, None] & in_blk[None, :] & (dist >= 0)
                if HAS_WINDOW:
                    valid = valid & (dist < window)
                k_raw = _tl.load(k_ptrs, mask=in_blk[:, None] & d_mask[None, :], other=0.0)
            else:
                k_raw = _tl.load(k_ptrs, mask=d_mask[None, :], other=0.0)
            if USE_FP32_DOT:
                qk = _tl.dot(q_tile, _tl.trans(k_raw.to(_tl.float32)), input_precision='ieee', out_dtype=_tl.float32) * qk_scale
            else:
                qk = _tl.dot(q_tile, _tl.trans(k_raw), out_dtype=_tl.float32) * qk_scale
            if IS_MASKED:
                qk = _tl.where(valid, qk, -float('inf'))

            tile_max = _tl.max(qk, axis=1)
            m_new = _tl.maximum(m_i, tile_max)
            m_safe = _tl.where(m_new > -float('inf'), m_new, 0.0)
            if USE_FP32_DOT:
                alpha = _tl.where(m_i > -float('inf'), _tl.exp(m_i - m_safe), 0.0)
                p = _tl.where(valid, _tl.exp(qk - m_safe[:, None]), 0.0) if IS_MASKED else _tl.exp(qk - m_safe[:, None])
            else:
                alpha = _tl.where(m_i > -float('inf'), _tl.math.exp2(m_i - m_safe), 0.0)
                p = _tl.where(valid, _tl.math.exp2(qk - m_safe[:, None]), 0.0) if IS_MASKED else _tl.math.exp2(qk - m_safe[:, None])
            l_i = l_i * alpha + _tl.sum(p, axis=1)

            v_ptrs = _paged_kv_tile_ptrs(
                v_ptr, v_bt_ptr, b, end_blk, v_h_off, sv_b, sv_r, sv_d,
                offs_n64, offs_dv64, page_in_tile, row_in_page64, PAGES_PER_TILE, IS_MASKED,
            )
            v_mask = (in_blk[:, None] & dv_mask[None, :]) if IS_MASKED else dv_mask[None, :]
            v_raw = _tl.load(v_ptrs, mask=v_mask, other=0.0)
            if USE_FP32_DOT:
                pv = _tl.dot(p, v_raw.to(_tl.float32), input_precision='ieee', out_dtype=_tl.float32)
            else:
                pv = _tl.dot(p.to(v_raw.dtype), v_raw, out_dtype=_tl.float32)
            acc = acc * alpha[:, None] + pv
            m_i = m_new
        return m_i, l_i, acc

    @_triton.jit
    def _paged_sdpa_decode_kernel(
        q_ptr, k_ptr, v_ptr, k_bt_ptr, v_bt_ptr,
        mid_o_ptr, mid_lse_ptr, out_ptr,
        sq_h, sq_d,
        sk_b, sk_r, sk_h, sk_d,
        sv_b, sv_r, sv_h, sv_d,
        sm_h, sm_s, sm_d,
        sl_h, sl_s,
        so_h, so_d,
        scale, seq_len, start_pos, start_blk, end_blk, blocks_per_split,
        GQA_GROUP: _tl.constexpr,
        USE_EXP2: _tl.constexpr,
        PAGES_PER_TILE: _tl.constexpr,
        BLOCK_ROWS: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        DQ: _tl.constexpr,
        DV: _tl.constexpr,
        BLOCK_D: _tl.constexpr,
        BLOCK_DV: _tl.constexpr,
        SINGLE_SPLIT: _tl.constexpr,
    ):
        h_q = _tl.program_id(0)
        split_id = _tl.program_id(1)
        h_kv = h_q // GQA_GROUP

        b_lo = start_blk + split_id * blocks_per_split
        b_hi = _tl.minimum(b_lo + blocks_per_split, end_blk)

        offs_d = _tl.arange(0, BLOCK_D)
        d_mask = offs_d < DQ
        offs_dv = _tl.arange(0, BLOCK_DV)
        dv_mask = offs_dv < DV
        offs_n = _tl.arange(0, BLOCK_N)
        r_in_blk = offs_n < BLOCK_ROWS
        page_in_tile = offs_n // BLOCK_ROWS
        row_in_page = offs_n % BLOCK_ROWS
        row_in_page64 = row_in_page.to(_tl.int64)

        eff_scale = scale * 1.4426950408889634 if USE_EXP2 else scale
        q = _tl.load(
            q_ptr + h_q.to(_tl.int64) * sq_h + offs_d.to(_tl.int64) * sq_d,
            mask=d_mask, other=0.0,
        ).to(_tl.float32) * eff_scale

        m_i = -float('inf')
        l_i = 0.0
        acc = _tl.zeros([BLOCK_DV], dtype=_tl.float32)

        k_h_off = h_kv.to(_tl.int64) * sk_h
        v_h_off = h_kv.to(_tl.int64) * sv_h
        offs_n64 = offs_n.to(_tl.int64)
        offs_d64 = offs_d.to(_tl.int64)
        offs_dv64 = offs_dv.to(_tl.int64)

        for b in range(b_lo, b_hi, PAGES_PER_TILE):
            if PAGES_PER_TILE == 1:
                pos = b * BLOCK_ROWS + offs_n
                valid = r_in_blk & (pos >= start_pos) & (pos < seq_len)
            else:
                b_idx = b + page_in_tile
                pos = b_idx * BLOCK_ROWS + row_in_page
                valid = (b_idx < b_hi) & (pos >= start_pos) & (pos < seq_len)
            k_ptrs = _paged_kv_tile_ptrs(
                k_ptr, k_bt_ptr, b, b_hi, k_h_off, sk_b, sk_r, sk_d,
                offs_n64, offs_d64, page_in_tile, row_in_page64, PAGES_PER_TILE, True,
            )
            k_tile = _tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0).to(_tl.float32)
            qk = _tl.sum(k_tile * q[None, :], axis=1)
            qk = _tl.where(valid, qk, -float('inf'))

            tile_max = _tl.max(qk, axis=0)
            m_new = _tl.maximum(m_i, tile_max)
            m_safe = _tl.where(m_new > -float('inf'), m_new, 0.0)
            if USE_EXP2:
                alpha = _tl.where(m_i > -float('inf'), _tl.math.exp2(m_i - m_safe), 0.0)
                p = _tl.where(valid, _tl.math.exp2(qk - m_safe), 0.0)
            else:
                alpha = _tl.where(m_i > -float('inf'), _tl.exp(m_i - m_safe), 0.0)
                p = _tl.where(valid, _tl.exp(qk - m_safe), 0.0)
            l_i = l_i * alpha + _tl.sum(p, axis=0)

            v_ptrs = _paged_kv_tile_ptrs(
                v_ptr, v_bt_ptr, b, b_hi, v_h_off, sv_b, sv_r, sv_d,
                offs_n64, offs_dv64, page_in_tile, row_in_page64, PAGES_PER_TILE, True,
            )
            v_tile = _tl.load(v_ptrs, mask=valid[:, None] & dv_mask[None, :], other=0.0).to(_tl.float32)
            acc = acc * alpha + _tl.sum(p[:, None] * v_tile, axis=0)
            m_i = m_new

        is_nan = (l_i != l_i) | (m_i != m_i)
        has_val = (l_i > 0.0) & (~is_nan)
        l_safe = _tl.where(has_val, l_i, 1.0)
        out = _tl.where(is_nan, float('nan'), _tl.where(has_val, acc / l_safe, 0.0))
        if SINGLE_SPLIT:
            _tl.store(
                out_ptr + h_q.to(_tl.int64) * so_h + offs_dv64 * so_d,
                out.to(out_ptr.dtype.element_ty),
                mask=dv_mask,
            )
        else:
            m_nat = m_i * 0.6931471805599453 if USE_EXP2 else m_i
            lse = _tl.where(is_nan, float('nan'), _tl.where(has_val, m_nat + _tl.log(l_safe), -float('inf')))
            _tl.store(
                mid_o_ptr + h_q.to(_tl.int64) * sm_h + split_id.to(_tl.int64) * sm_s + offs_dv64 * sm_d,
                out,
                mask=dv_mask,
            )
            _tl.store(mid_lse_ptr + h_q.to(_tl.int64) * sl_h + split_id.to(_tl.int64) * sl_s, lse)

    @_triton.jit
    def _paged_sdpa_decode_gqa_kernel(
        q_ptr, k_ptr, v_ptr, k_bt_ptr, v_bt_ptr,
        mid_o_ptr, mid_lse_ptr, out_ptr,
        sq_h, sq_d,
        sk_b, sk_r, sk_h, sk_d,
        sv_b, sv_r, sv_h, sv_d,
        sm_h, sm_s, sm_d,
        sl_h, sl_s,
        so_h, so_d,
        scale, seq_len, start_pos, start_blk, end_blk, blocks_per_split,
        GQA_GROUP: _tl.constexpr,
        BLOCK_G: _tl.constexpr,
        USE_FP32_DOT: _tl.constexpr,
        PAGES_PER_TILE: _tl.constexpr,
        BLOCK_ROWS: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        DQ: _tl.constexpr,
        DV: _tl.constexpr,
        BLOCK_D: _tl.constexpr,
        BLOCK_DV: _tl.constexpr,
        SINGLE_SPLIT: _tl.constexpr,
    ):
        h_kv = _tl.program_id(0)
        split_id = _tl.program_id(1)

        b_lo = start_blk + split_id * blocks_per_split
        b_hi = _tl.minimum(b_lo + blocks_per_split, end_blk)

        offs_g = _tl.arange(0, BLOCK_G)
        g_mask = offs_g < GQA_GROUP
        h_q = h_kv * GQA_GROUP + offs_g
        h_q64 = h_q.to(_tl.int64)

        offs_d = _tl.arange(0, BLOCK_D)
        d_mask = offs_d < DQ
        offs_dv = _tl.arange(0, BLOCK_DV)
        dv_mask = offs_dv < DV
        offs_n = _tl.arange(0, BLOCK_N)
        r_in_blk = offs_n < BLOCK_ROWS
        page_in_tile = offs_n // BLOCK_ROWS
        row_in_page = offs_n % BLOCK_ROWS
        row_in_page64 = row_in_page.to(_tl.int64)

        offs_n64 = offs_n.to(_tl.int64)
        offs_d64 = offs_d.to(_tl.int64)
        offs_dv64 = offs_dv.to(_tl.int64)

        q_ptrs = q_ptr + h_q64[:, None] * sq_h + offs_d64[None, :] * sq_d
        q_raw = _tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0)
        q_tile = q_raw.to(_tl.float32) if USE_FP32_DOT else q_raw
        qk_scale = _tl.cast(scale if USE_FP32_DOT else (scale * 1.4426950408889634), _tl.float32)

        m_i = _tl.full([BLOCK_G], -float('inf'), dtype=_tl.float32)
        l_i = _tl.zeros([BLOCK_G], dtype=_tl.float32)
        acc = _tl.zeros([BLOCK_G, BLOCK_DV], dtype=_tl.float32)

        k_h_off = h_kv.to(_tl.int64) * sk_h
        v_h_off = h_kv.to(_tl.int64) * sv_h

        for b in range(b_lo, b_hi, PAGES_PER_TILE):
            if PAGES_PER_TILE == 1:
                pos = b * BLOCK_ROWS + offs_n
                valid = r_in_blk & (pos >= start_pos) & (pos < seq_len)
            else:
                b_idx = b + page_in_tile
                pos = b_idx * BLOCK_ROWS + row_in_page
                valid = (b_idx < b_hi) & (pos >= start_pos) & (pos < seq_len)
            k_ptrs = _paged_kv_tile_ptrs(
                k_ptr, k_bt_ptr, b, b_hi, k_h_off, sk_b, sk_r, sk_d,
                offs_n64, offs_d64, page_in_tile, row_in_page64, PAGES_PER_TILE, True,
            )
            v_ptrs = _paged_kv_tile_ptrs(
                v_ptr, v_bt_ptr, b, b_hi, v_h_off, sv_b, sv_r, sv_d,
                offs_n64, offs_dv64, page_in_tile, row_in_page64, PAGES_PER_TILE, True,
            )
            k_raw = _tl.load(k_ptrs, mask=valid[:, None] & d_mask[None, :], other=0.0)
            v_raw = _tl.load(v_ptrs, mask=valid[:, None] & dv_mask[None, :], other=0.0)
            m_i, l_i, acc = _sdpa_online_softmax_step(
                q_tile, k_raw, v_raw, valid[None, :], qk_scale, m_i, l_i, acc, USE_FP32_DOT,
            )

        is_nan = (l_i != l_i) | (m_i != m_i)
        has_val = (l_i > 0.0) & (~is_nan)
        l_safe = _tl.where(has_val, l_i, 1.0)
        out = _tl.where(is_nan[:, None], float('nan'), _tl.where(has_val[:, None], acc / l_safe[:, None], 0.0))
        if SINGLE_SPLIT:
            _tl.store(
                out_ptr + h_q64[:, None] * so_h + offs_dv64[None, :] * so_d,
                out.to(out_ptr.dtype.element_ty),
                mask=g_mask[:, None] & dv_mask[None, :],
            )
        else:
            m_nat = m_i if USE_FP32_DOT else (m_i * 0.6931471805599453)
            lse = _tl.where(is_nan, float('nan'), _tl.where(has_val, m_nat + _tl.log(l_safe), -float('inf')))
            s64 = split_id.to(_tl.int64)
            _tl.store(
                mid_o_ptr + h_q64[:, None] * sm_h + s64 * sm_s + offs_dv64[None, :] * sm_d,
                out,
                mask=g_mask[:, None] & dv_mask[None, :],
            )
            _tl.store(
                mid_lse_ptr + h_q64 * sl_h + s64 * sl_s,
                lse,
                mask=g_mask,
            )

    @_triton.jit
    def _paged_sdpa_prefill_kernel(
        q_ptr, k_ptr, v_ptr, k_bt_ptr, v_bt_ptr, out_ptr,
        sq_h, sq_t, sq_d,
        sk_b, sk_r, sk_h, sk_d,
        sv_b, sv_r, sv_h, sv_d,
        so_h, so_t, so_d,
        scale, b_q, seq_len, window,
        GQA_GROUP: _tl.constexpr,
        HAS_WINDOW: _tl.constexpr,
        USE_FP32_DOT: _tl.constexpr,
        FULL_BLK: _tl.constexpr,
        PAGES_PER_TILE: _tl.constexpr,
        BLOCK_ROWS: _tl.constexpr,
        BLOCK_M: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
        DQ: _tl.constexpr,
        DV: _tl.constexpr,
        BLOCK_D: _tl.constexpr,
        BLOCK_DV: _tl.constexpr,
    ):
        pid_m = _tl.program_id(0)
        h_q = _tl.program_id(1)
        h_kv = h_q // GQA_GROUP

        q_start_local = pid_m * BLOCK_M
        offs_m = q_start_local + _tl.arange(0, BLOCK_M)
        m_mask = offs_m < b_q
        q_base_pos = seq_len - b_q
        q_pos = q_base_pos + offs_m

        offs_d = _tl.arange(0, BLOCK_D)
        d_mask = offs_d < DQ
        offs_dv = _tl.arange(0, BLOCK_DV)
        dv_mask = offs_dv < DV
        offs_n = _tl.arange(0, BLOCK_N)
        r_in_blk = offs_n < BLOCK_ROWS
        page_in_tile = offs_n // BLOCK_ROWS
        row_in_page = offs_n % BLOCK_ROWS
        row_in_page64 = row_in_page.to(_tl.int64)

        offs_m64 = offs_m.to(_tl.int64)
        offs_n64 = offs_n.to(_tl.int64)
        offs_d64 = offs_d.to(_tl.int64)
        offs_dv64 = offs_dv.to(_tl.int64)
        h_q64 = h_q.to(_tl.int64)

        q_ptrs = q_ptr + h_q64 * sq_h + offs_m64[:, None] * sq_t + offs_d64[None, :] * sq_d
        q_raw = _tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
        q_tile = q_raw.to(_tl.float32) if USE_FP32_DOT else q_raw
        qk_scale = _tl.cast(scale if USE_FP32_DOT else (scale * 1.4426950408889634), _tl.float32)

        q_min = q_base_pos + q_start_local
        q_max = _tl.minimum(seq_len - 1, q_min + BLOCK_M - 1)
        if HAS_WINDOW:
            k_min = _tl.maximum(0, q_min - window + 1)
        else:
            k_min = 0
        start_blk = k_min // BLOCK_ROWS
        end_blk = (q_max + BLOCK_ROWS) // BLOCK_ROWS

        if FULL_BLK:
            full_hi = _tl.minimum(end_blk, (q_min + 1) // BLOCK_ROWS)
            if HAS_WINDOW:
                full_lo = _tl.maximum(start_blk, _tl.where(q_max >= window, (q_max - window + BLOCK_ROWS) // BLOCK_ROWS, 0))
            else:
                full_lo = start_blk
            mid_lo_raw = _tl.minimum(full_lo, end_blk)
            if PAGES_PER_TILE > 1:
                left_tiles = (mid_lo_raw - start_blk + PAGES_PER_TILE - 1) // PAGES_PER_TILE
                mid_lo = _tl.minimum(end_blk, start_blk + left_tiles * PAGES_PER_TILE)
                mid_hi_raw = _tl.maximum(mid_lo, full_hi)
                mid_tiles = (mid_hi_raw - mid_lo) // PAGES_PER_TILE
                mid_hi = mid_lo + mid_tiles * PAGES_PER_TILE
            else:
                mid_lo = mid_lo_raw
                mid_hi = _tl.maximum(mid_lo, full_hi)
        else:
            mid_lo = start_blk
            mid_hi = start_blk

        m_i = _tl.full([BLOCK_M], -float('inf'), dtype=_tl.float32)
        l_i = _tl.zeros([BLOCK_M], dtype=_tl.float32)
        acc = _tl.zeros([BLOCK_M, BLOCK_DV], dtype=_tl.float32)

        k_h_off = h_kv.to(_tl.int64) * sk_h
        v_h_off = h_kv.to(_tl.int64) * sv_h

        m_i, l_i, acc = _paged_prefill_band(
            start_blk, mid_lo, end_blk, seq_len, window, q_tile, q_pos, m_mask, d_mask, dv_mask,
            k_ptr, v_ptr, k_bt_ptr, v_bt_ptr, k_h_off, v_h_off, sk_b, sk_r, sk_d, sv_b, sv_r, sv_d,
            offs_n, r_in_blk, offs_n64, offs_d64, offs_dv64, page_in_tile, row_in_page, row_in_page64,
            qk_scale, m_i, l_i, acc, PAGES_PER_TILE, BLOCK_ROWS, True, HAS_WINDOW, USE_FP32_DOT,
        )
        m_i, l_i, acc = _paged_prefill_band(
            mid_lo, mid_hi, end_blk, seq_len, window, q_tile, q_pos, m_mask, d_mask, dv_mask,
            k_ptr, v_ptr, k_bt_ptr, v_bt_ptr, k_h_off, v_h_off, sk_b, sk_r, sk_d, sv_b, sv_r, sv_d,
            offs_n, r_in_blk, offs_n64, offs_d64, offs_dv64, page_in_tile, row_in_page, row_in_page64,
            qk_scale, m_i, l_i, acc, PAGES_PER_TILE, BLOCK_ROWS, False, HAS_WINDOW, USE_FP32_DOT,
        )
        m_i, l_i, acc = _paged_prefill_band(
            mid_hi, end_blk, end_blk, seq_len, window, q_tile, q_pos, m_mask, d_mask, dv_mask,
            k_ptr, v_ptr, k_bt_ptr, v_bt_ptr, k_h_off, v_h_off, sk_b, sk_r, sk_d, sv_b, sv_r, sv_d,
            offs_n, r_in_blk, offs_n64, offs_d64, offs_dv64, page_in_tile, row_in_page, row_in_page64,
            qk_scale, m_i, l_i, acc, PAGES_PER_TILE, BLOCK_ROWS, True, HAS_WINDOW, USE_FP32_DOT,
        )

        is_nan = (l_i != l_i) | (m_i != m_i)
        has_val = (l_i > 0.0) & (~is_nan)
        l_safe = _tl.where(has_val, l_i, 1.0)
        out = _tl.where(is_nan[:, None], float('nan'), _tl.where(has_val[:, None], acc / l_safe[:, None], 0.0))
        o_ptrs = out_ptr + h_q64 * so_h + offs_m64[:, None] * so_t + offs_dv64[None, :] * so_d
        _tl.store(o_ptrs, out.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & dv_mask[None, :])


def _slot_runs_pair(k_slots, v_slots, n_blocks):
    runs, i = [], 0
    while i < n_blocks:
        ks0, vs0, j = k_slots[i], v_slots[i], i + 1
        while j < n_blocks and k_slots[j] == ks0 + (j - i) and v_slots[j] == vs0 + (j - i):
            j += 1
        runs.append((ks0, vs0, j - i, i))
        i = j
    return runs

def _get_cached_bt(cache, key, slots, n_blocks, req_seq, device):
    if cache is not None and (hit := cache.get(key)) is not None:
        if hit[0] == req_seq and hit[1] == n_blocks and hit[2].device == device:
            return hit[2]
    bt = torch.tensor(slots[:n_blocks], dtype=torch.int32, device=device)
    if cache is not None:
        cache[key] = (req_seq, n_blocks, bt)
    return bt

def _get_cached_runs(cache, key, k_4d, v_4d, k_slots, v_slots, n_blocks, k_seq, v_seq):
    if cache is not None and (hit := cache.get(key)) is not None:
        if hit[0] == k_seq and hit[1] == v_seq and hit[2] == n_blocks:
            return hit[3]
    hkv, dq, dv = k_4d.shape[2], k_4d.shape[3], v_4d.shape[3]
    runs = [
        (ks, vs, cnt, blk_off,
         k_4d[ks:ks + cnt].reshape(-1, hkv, dq).permute(1, 2, 0),
         v_4d[vs:vs + cnt].reshape(-1, hkv, dv).transpose(0, 1))
        for ks, vs, cnt, blk_off in _slot_runs_pair(k_slots, v_slots, n_blocks)
    ]
    if cache is not None:
        cache[key] = (k_seq, v_seq, n_blocks, runs)
    return runs

def _paged_sdpa_decode_triton(
    q_3d, k_4d, v_4d, k_bt, v_bt, out_3d, seq_len, scale, window, cache,
    hq, hkv, dq, dv, gqa_group, br, pages_per_tile, block_n, block_d, block_dv,
    use_fp32_dot, sm_count, smem_budget, elem_bytes,
):
    q_2d, out_2d = q_3d.squeeze(1), out_3d.squeeze(1)
    start_pos = max(0, seq_len - window) if window > 0 else 0
    start_blk, end_blk = start_pos // br, (seq_len + br - 1) // br
    active_blocks = max(1, end_blk - start_blk)
    use_gqa = (1 < gqa_group <= 16)
    base_ctas = hkv if use_gqa else hq
    active_tiles = (active_blocks + pages_per_tile - 1) // pages_per_tile
    if base_ctas < sm_count and active_tiles >= 8:
        want_splits = max(1, (2 * sm_count + base_ctas - 1) // base_ctas)
        num_splits = min(want_splits, active_tiles // 4, 64)
        blocks_per_split = ((active_tiles + num_splits - 1) // num_splits) * pages_per_tile
    else:
        num_splits, blocks_per_split = 1, active_blocks
    dec_kv_stage = block_n * (block_d + block_dv) * elem_bytes
    dec_stages = 3 if (not use_fp32_dot and max(block_d, block_dv) <= 128 and 3 * dec_kv_stage <= smem_budget) else 2
    if num_splits == 1:
        mid_o, mid_lse = out_2d.unsqueeze(1), k_bt
        sm_h = sm_s = sm_d = sl_h = sl_s = 0
    else:
        sc_key = ('scratch', q_3d.device, hq, dv)
        sc = cache.get(sc_key) if cache is not None else None
        if sc is None or sc[0].shape[1] < num_splits:
            cap_s = max(num_splits, 32)
            mid_o = torch.empty((hq, cap_s, dv), dtype=torch.float32, device=q_3d.device)
            mid_lse = torch.empty((hq, cap_s), dtype=torch.float32, device=q_3d.device)
            if cache is not None:
                cache[sc_key] = (mid_o, mid_lse)
        else:
            mid_o, mid_lse = sc
        sm_h, sm_s, sm_d = mid_o.stride(0), mid_o.stride(1), mid_o.stride(2)
        sl_h, sl_s = mid_lse.stride(0), mid_lse.stride(1)
    common_args = (
        q_2d, k_4d, v_4d, k_bt, v_bt, mid_o, mid_lse, out_2d,
        q_2d.stride(0), q_2d.stride(1),
        k_4d.stride(0), k_4d.stride(1), k_4d.stride(2), k_4d.stride(3),
        v_4d.stride(0), v_4d.stride(1), v_4d.stride(2), v_4d.stride(3),
        sm_h, sm_s, sm_d, sl_h, sl_s, out_2d.stride(0), out_2d.stride(1),
        float(scale), int(seq_len), int(start_pos), int(start_blk), int(end_blk), int(blocks_per_split),
    )
    common_kw = dict(
        GQA_GROUP=gqa_group, PAGES_PER_TILE=pages_per_tile, BLOCK_ROWS=br, BLOCK_N=block_n,
        DQ=dq, DV=dv, BLOCK_D=block_d, BLOCK_DV=block_dv, SINGLE_SPLIT=(num_splits == 1),
        num_warps=4, num_stages=dec_stages,
    )
    if use_gqa:
        _paged_sdpa_decode_gqa_kernel[(hkv, num_splits)](
            *common_args, BLOCK_G=max(16, _triton.next_power_of_2(gqa_group)),
            USE_FP32_DOT=use_fp32_dot, **common_kw,
        )
    else:
        _paged_sdpa_decode_kernel[(hq, num_splits)](*common_args, USE_EXP2=(not use_fp32_dot), **common_kw)
    if num_splits > 1:
        block_s = _triton.next_power_of_2(num_splits)
        _tiled_lse_reduce_kernel[(hq,)](
            mid_o, mid_lse, out_2d, 0, sm_h, sm_s, sm_d, 0, sl_h, sl_s, 0, out_2d.stride(0), out_2d.stride(1),
            int(num_splits), DV=dv, BLOCK_DV=block_dv, BLOCK_S=block_s, TILE_S=min(32, block_s),
            BATCHED=False, num_warps=4,
        )
    return out_3d


def _paged_sdpa_prefill_triton(
    q_3d, k_4d, v_4d, k_bt, v_bt, out_3d, seq_len, scale, window,
    hq, bq, dq, dv, gqa_group, br, pages_per_tile, block_n, block_d, block_dv,
    use_fp32_dot, sm_count, smem_budget, elem_bytes,
):
    kv_stage = block_n * (block_d + block_dv) * elem_bytes
    if not use_fp32_dot and max(block_d, block_dv) <= 128:
        q_128, q_64 = 128 * block_d * elem_bytes, 64 * block_d * elem_bytes
        if _triton.cdiv(bq, 128) * hq >= sm_count and q_128 + 3 * kv_stage <= smem_budget:
            block_m, n_warps, n_stages = 128, 8, 3
        else:
            block_m, n_warps = 64, 4
            n_stages = 3 if (q_64 + 3 * kv_stage <= smem_budget) else 2
    elif max(block_d, block_dv) <= 128:
        block_m, n_warps, n_stages = 32, 4, 2
    else:
        q_32 = 32 * block_d * elem_bytes
        block_m = 32 if (not use_fp32_dot and q_32 + 2 * kv_stage <= smem_budget) else 16
        n_warps, n_stages = 4, 2
    _paged_sdpa_prefill_kernel[(_triton.cdiv(bq, block_m), hq)](
        q_3d, k_4d, v_4d, k_bt, v_bt, out_3d,
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        k_4d.stride(0), k_4d.stride(1), k_4d.stride(2), k_4d.stride(3),
        v_4d.stride(0), v_4d.stride(1), v_4d.stride(2), v_4d.stride(3),
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        float(scale), int(bq), int(seq_len), int(window),
        GQA_GROUP=gqa_group, HAS_WINDOW=(window > 0), USE_FP32_DOT=use_fp32_dot,
        FULL_BLK=(pages_per_tile * br == block_n), PAGES_PER_TILE=pages_per_tile,
        BLOCK_ROWS=br, BLOCK_M=block_m, BLOCK_N=block_n, DQ=dq, DV=dv,
        BLOCK_D=block_d, BLOCK_DV=block_dv, num_warps=n_warps, num_stages=n_stages,
    )
    return out_3d


def _paged_sdpa_triton(q_3d, k_4d, v_4d, k_bt, v_bt, seq_len, scale, window, cache=None):
    hq, bq, dq = q_3d.shape
    br, hkv, dv = k_4d.shape[1], k_4d.shape[2], v_4d.shape[3]
    gqa_group = hq // hkv
    block_d, block_dv = max(16, _triton.next_power_of_2(dq)), max(16, _triton.next_power_of_2(dv))
    use_fp32_dot = q_3d.dtype == torch.float32
    sm_count = _device_sm_count(q_3d.device)
    smem_budget = (_device_smem_optin(q_3d.device) * 3) // 4
    elem_bytes = 4 if use_fp32_dot else 2
    if br in (16, 32) and max(block_d, block_dv) <= 128:
        pages_per_tile = (32 // br) if use_fp32_dot else (64 // br)
        block_n = pages_per_tile * br
    else:
        pages_per_tile, block_n = 1, max(16, _triton.next_power_of_2(br))
    out_3d = torch.empty((hq, bq, dv), dtype=q_3d.dtype, device=q_3d.device)
    if bq == 1:
        return _paged_sdpa_decode_triton(
            q_3d, k_4d, v_4d, k_bt, v_bt, out_3d, seq_len, scale, window, cache,
            hq, hkv, dq, dv, gqa_group, br, pages_per_tile, block_n, block_d, block_dv,
            use_fp32_dot, sm_count, smem_budget, elem_bytes,
        )
    return _paged_sdpa_prefill_triton(
        q_3d, k_4d, v_4d, k_bt, v_bt, out_3d, seq_len, scale, window,
        hq, bq, dq, dv, gqa_group, br, pages_per_tile, block_n, block_d, block_dv,
        use_fp32_dot, sm_count, smem_budget, elem_bytes,
    )


