"""Unified Layer 0 KV FlashDecoding and 2D causal/varlen FlashAttention kernels & custom ops."""
from __future__ import annotations
import torch
import torch.nn.functional as F

from infergen.kernels.device import (
    _HAS_TRITON, _PDL_OFF, _PDL_ON, contig_1d, device_props, num_stages_for_smem, tl, triton,
)

if _HAS_TRITON:
    @triton.jit
    def _sdpa_online_softmax_step(
        q_tile, k_tile, v_tile, keep_mask, qk_scale, m_i, l_i, acc,
        USE_FP32_DOT: tl.constexpr,
    ):
        if USE_FP32_DOT:
            qk = tl.dot(q_tile, tl.trans(k_tile.to(tl.float32)), input_precision='ieee', out_dtype=tl.float32) * qk_scale
        else:
            qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32) * qk_scale
        qk = tl.where(keep_mask, qk, float('-inf'))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new > float('-inf'), m_new, 0.0)
        if USE_FP32_DOT:
            alpha = tl.where(m_i > float('-inf'), tl.exp(m_i - m_safe), 0.0)
            p = tl.where(keep_mask, tl.exp(qk - m_safe[:, None]), 0.0)
            pv = tl.dot(p, v_tile.to(tl.float32), input_precision='ieee', out_dtype=tl.float32)
        else:
            alpha = tl.where(m_i > float('-inf'), tl.math.exp2(m_i - m_safe), 0.0)
            p = tl.where(keep_mask, tl.math.exp2(qk - m_safe[:, None]), 0.0)
            pv = tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
        return m_new, l_i * alpha + tl.sum(p, axis=1), acc * alpha[:, None] + pv

    @triton.jit
    def _check_finite_atomic(out_cast, valid_mask, bad_flag_ptr):
        chk = out_cast.to(tl.float32)
        bad = (chk != chk) | (tl.abs(chk) == float('inf'))
        if tl.sum(tl.where(valid_mask, bad.to(tl.int32), 0)) > 0:
            tl.atomic_or(bad_flag_ptr, 1)

    @triton.jit
    def _kv_decode_meta_and_bounds(
        slot_ids_ptr, pos_or_lens_ptr, b64, window, split_id, NUM_SPLITS,
        BLOCK_N: tl.constexpr, BATCHED: tl.constexpr, PAGED: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        if BATCHED:
            slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
            seq_len = tl.load(pos_or_lens_ptr + b64).to(tl.int32)
            inactive = (slot < 0) | (seq_len <= 0)
        else:
            slot = 0
            seq_len = tl.load(pos_or_lens_ptr).to(tl.int32) + 1
            inactive = seq_len <= 0
        start_pos = tl.where(window > 0, tl.maximum(0, seq_len - window), 0)
        if PAGED:
            first_blk = start_pos // BLOCK_N
            tiles_total = ((seq_len - 1) // BLOCK_N) - first_blk + 1
        else:
            first_blk = 0
            tiles_total = (seq_len - start_pos + BLOCK_N - 1) // BLOCK_N
        if SPLIT_K:
            tiles_per_split = (tiles_total + NUM_SPLITS - 1) // NUM_SPLITS
            t_lo = split_id * tiles_per_split
            t_hi = tl.minimum(t_lo + tiles_per_split, tiles_total)
        else:
            t_lo, t_hi = 0, tiles_total
        return slot, seq_len, inactive, start_pos, first_blk, t_lo, t_hi

    @triton.jit
    def _kv_load_tile(
        k_base, v_base, bt_row, first_blk, start_pos, seq_len, tile_idx,
        offs_n, offs_n64, offs_dk64, dk_mask, offs_dv64, dv_mask,
        sk_s, sk_t, sk_d, sv_s, sv_t, sv_d, sbt_b, CAP,
        BLOCK_N: tl.constexpr, PAGED: tl.constexpr, RING_MOD: tl.constexpr, RING_POW2: tl.constexpr,
    ):
        if PAGED:
            l_blk = first_blk + tile_idx
            phys_blk = tl.load(bt_row + l_blk.to(tl.int64) * sbt_b).to(tl.int64)
            k_pos = l_blk * BLOCK_N + offs_n
            k_mask = (k_pos >= start_pos) & (k_pos < seq_len)
            k_r, v_r = k_base + phys_blk * sk_s + offs_n64[:, None] * sk_t, v_base + phys_blk * sv_s + offs_n64[:, None] * sv_t
        else:
            k_pos = start_pos + tile_idx * BLOCK_N + offs_n
            k_mask = k_pos < seq_len
            k64 = ((k_pos & (CAP - 1)) if RING_POW2 else ((k_pos % CAP) if RING_MOD else k_pos)).to(tl.int64)
            k_r, v_r = k_base + k64[:, None] * sk_t, v_base + k64[:, None] * sv_t
        k_tile = tl.load(k_r + offs_dk64[None, :] * sk_d, mask=k_mask[:, None] & dk_mask[None, :], other=0.0)
        v_tile = tl.load(v_r + offs_dv64[None, :] * sv_d, mask=k_mask[:, None] & dv_mask[None, :], other=0.0)
        return k_tile, v_tile, k_mask

    @triton.jit
    def _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT: tl.constexpr, IS_2D: tl.constexpr):
        is_nan = (l_i != l_i) | (m_i != m_i)
        has_val = (l_i > 0.0) & (~is_nan)
        safe_l = tl.where(has_val, l_i, 1.0)
        inv_l = tl.where(has_val, 1.0 / safe_l, 0.0)
        out = tl.where(is_nan[:, None], float('nan'), acc * inv_l[:, None]) if IS_2D else tl.where(is_nan, float('nan'), acc * inv_l)
        log_l = tl.log(safe_l) if USE_FP32_DOT else (tl.log(safe_l) * 1.4426950408889634)
        lse = tl.where(is_nan, float('nan'), tl.where(has_val, m_i + log_l, float('-inf')))
        return out, lse

    @triton.jit
    def _kv_decode_gqa_kernel(
        q_ptr, k_ptr, v_ptr, bt_ptr, slot_ids_ptr, pos_or_lens_ptr,
        mid_acc_ptr, mid_lse_ptr, out_ptr, bad_flag_ptr,
        sbt_s, sbt_b, sq_h, sq_b, sq_d, sk_s, sk_h, sk_t, sk_d, sv_s, sv_h, sv_t, sv_d,
        sma_b, sma_h, sma_s, sma_d, sml_b, sml_h, sml_s, so_h, so_b, so_d,
        scale, window, KV_HEADS, NUM_SPLITS, CAP,
        GQA_GROUP: tl.constexpr, BLOCK_G: tl.constexpr, BLOCK_N: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_DK: tl.constexpr, BLOCK_DV: tl.constexpr,
        USE_FP32_DOT: tl.constexpr, BATCHED: tl.constexpr, PAGED: tl.constexpr,
        SPLIT_K: tl.constexpr, RING_MOD: tl.constexpr, RING_POW2: tl.constexpr,
        CHECK_FINITE: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid0, split_id = tl.program_id(0), tl.program_id(1)
        b64 = (pid0 // KV_HEADS).to(tl.int64) if BATCHED else 0
        kv64 = (pid0 % KV_HEADS).to(tl.int64) if BATCHED else pid0.to(tl.int64)
        s64 = split_id.to(tl.int64)
        offs_g = tl.arange(0, BLOCK_G)
        g_mask, h_idx = offs_g < GQA_GROUP, kv64 * GQA_GROUP + offs_g.to(tl.int64)
        offs_dk, offs_dv = tl.arange(0, BLOCK_DK), tl.arange(0, BLOCK_DV)
        dk_mask, offs_dk64 = offs_dk < DK, offs_dk.to(tl.int64)
        dv_mask, offs_dv64 = offs_dv < DV, offs_dv.to(tl.int64)
        gd_mask = g_mask[:, None] & dv_mask[None, :]
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        slot, seq_len, inactive, start_pos, first_blk, t_lo, t_hi = _kv_decode_meta_and_bounds(
            slot_ids_ptr, pos_or_lens_ptr, b64, window, split_id, NUM_SPLITS, BLOCK_N, BATCHED, PAGED, SPLIT_K,
        )
        if (inactive | (t_lo >= t_hi)) if SPLIT_K else inactive:
            if SPLIT_K:
                tl.store(mid_lse_ptr + b64 * sml_b + h_idx * sml_h + s64 * sml_s, tl.full((BLOCK_G,), float('-inf'), dtype=tl.float32), mask=g_mask)
            else:
                tl.store(out_ptr + h_idx[:, None] * so_h + b64 * so_b + offs_dv64[None, :] * so_d, tl.zeros((BLOCK_G, BLOCK_DV), dtype=out_ptr.dtype.element_ty), mask=gd_mask)
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        q_tile = tl.load(q_ptr + h_idx[:, None] * sq_h + b64 * sq_b + offs_dk64[None, :] * sq_d, mask=g_mask[:, None] & dk_mask[None, :], other=0.0)
        if USE_FP32_DOT:
            q_tile = q_tile.to(tl.float32)
        m_i, l_i = tl.full((BLOCK_G,), float('-inf'), dtype=tl.float32), tl.zeros((BLOCK_G,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_G, BLOCK_DV), dtype=tl.float32)
        offs_n = tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        qk_scale = tl.cast(scale if USE_FP32_DOT else (scale * 1.4426950408889634), tl.float32)
        bt_row = (bt_ptr + slot * sbt_s) if PAGED else bt_ptr
        k_base = k_ptr + (0 if PAGED else (slot * sk_s if BATCHED else 0)) + kv64 * sk_h
        v_base = v_ptr + (0 if PAGED else (slot * sv_s if BATCHED else 0)) + kv64 * sv_h
        for tile_idx in range(t_lo, t_hi):
            k_tile, v_tile, k_mask = _kv_load_tile(
                k_base, v_base, bt_row, first_blk, start_pos, seq_len, tile_idx,
                offs_n, offs_n64, offs_dk64, dk_mask, offs_dv64, dv_mask,
                sk_s, sk_t, sk_d, sv_s, sv_t, sv_d, sbt_b, CAP, BLOCK_N, PAGED, RING_MOD, RING_POW2,
            )
            m_i, l_i, acc = _sdpa_online_softmax_step(q_tile, k_tile, v_tile, k_mask[None, :], qk_scale, m_i, l_i, acc, USE_FP32_DOT)
        out_tile, lse = _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT, True)
        if SPLIT_K:
            tl.store(mid_acc_ptr + b64 * sma_b + h_idx[:, None] * sma_h + s64 * sma_s + offs_dv64[None, :] * sma_d, out_tile, mask=gd_mask)
            tl.store(mid_lse_ptr + b64 * sml_b + h_idx * sml_h + s64 * sml_s, lse, mask=g_mask)
        else:
            out_cast = out_tile.to(out_ptr.dtype.element_ty)
            if CHECK_FINITE:
                _check_finite_atomic(out_cast, gd_mask, bad_flag_ptr)
            tl.store(out_ptr + h_idx[:, None] * so_h + b64 * so_b + offs_dv64[None, :] * so_d, out_cast, mask=gd_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _kv_decode_head_kernel(
        q_ptr, k_ptr, v_ptr, bt_ptr, slot_ids_ptr, pos_or_lens_ptr,
        mid_acc_ptr, mid_lse_ptr, out_ptr, bad_flag_ptr,
        sbt_s, sbt_b, sq_h, sq_b, sq_d, sk_s, sk_h, sk_t, sk_d, sv_s, sv_h, sv_t, sv_d,
        sma_b, sma_h, sma_s, sma_d, sml_b, sml_h, sml_s, so_h, so_b, so_d,
        scale, window, H_HEADS, NUM_SPLITS, CAP,
        GQA_GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_DK: tl.constexpr, BLOCK_DV: tl.constexpr,
        USE_FP32_DOT: tl.constexpr, BATCHED: tl.constexpr, PAGED: tl.constexpr,
        SPLIT_K: tl.constexpr, RING_MOD: tl.constexpr, RING_POW2: tl.constexpr,
        CHECK_FINITE: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid0, split_id = tl.program_id(0), tl.program_id(1)
        b64 = (pid0 // H_HEADS).to(tl.int64) if BATCHED else 0
        h = (pid0 % H_HEADS) if BATCHED else pid0
        h64, kv64, s64 = h.to(tl.int64), (h // GQA_GROUP).to(tl.int64), split_id.to(tl.int64)
        offs_dk, offs_dv = tl.arange(0, BLOCK_DK), tl.arange(0, BLOCK_DV)
        dk_mask, offs_dk64 = offs_dk < DK, offs_dk.to(tl.int64)
        dv_mask, offs_dv64 = offs_dv < DV, offs_dv.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        slot, seq_len, inactive, start_pos, first_blk, t_lo, t_hi = _kv_decode_meta_and_bounds(
            slot_ids_ptr, pos_or_lens_ptr, b64, window, split_id, NUM_SPLITS, BLOCK_N, BATCHED, PAGED, SPLIT_K,
        )
        if (inactive | (t_lo >= t_hi)) if SPLIT_K else inactive:
            if SPLIT_K:
                tl.store(mid_lse_ptr + b64 * sml_b + h64 * sml_h + s64 * sml_s, float('-inf'))
            else:
                tl.store(out_ptr + h64 * so_h + b64 * so_b + offs_dv64 * so_d, tl.zeros((BLOCK_DV,), dtype=out_ptr.dtype.element_ty), mask=dv_mask)
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        q_vec = tl.load(q_ptr + h64 * sq_h + b64 * sq_b + offs_dk64 * sq_d, mask=dk_mask, other=0.0).to(tl.float32)
        m_i, l_i, acc = float('-inf'), 0.0, tl.zeros((BLOCK_DV,), dtype=tl.float32)
        offs_n = tl.arange(0, BLOCK_N)
        offs_n64 = offs_n.to(tl.int64)
        qk_scale = tl.cast(scale if USE_FP32_DOT else (scale * 1.4426950408889634), tl.float32)
        bt_row = (bt_ptr + slot * sbt_s) if PAGED else bt_ptr
        k_base = k_ptr + (0 if PAGED else (slot * sk_s if BATCHED else 0)) + kv64 * sk_h
        v_base = v_ptr + (0 if PAGED else (slot * sv_s if BATCHED else 0)) + kv64 * sv_h
        for tile_idx in range(t_lo, t_hi):
            k_tile, v_tile, k_mask = _kv_load_tile(
                k_base, v_base, bt_row, first_blk, start_pos, seq_len, tile_idx,
                offs_n, offs_n64, offs_dk64, dk_mask, offs_dv64, dv_mask,
                sk_s, sk_t, sk_d, sv_s, sv_t, sv_d, sbt_b, CAP, BLOCK_N, PAGED, RING_MOD, RING_POW2,
            )
            qk = tl.where(k_mask, tl.sum(q_vec[None, :] * k_tile.to(tl.float32), axis=1) * qk_scale, float('-inf'))
            m_new = tl.maximum(m_i, tl.max(qk, axis=0))
            m_safe = tl.where(m_new > float('-inf'), m_new, 0.0)
            alpha = tl.where(m_i > float('-inf'), tl.exp(m_i - m_safe) if USE_FP32_DOT else tl.math.exp2(m_i - m_safe), 0.0)
            p = tl.where(k_mask, tl.exp(qk - m_safe) if USE_FP32_DOT else tl.math.exp2(qk - m_safe), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v_tile.to(tl.float32), axis=0)
            m_i = m_new
        out_vec, lse = _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT, False)
        if SPLIT_K:
            tl.store(mid_acc_ptr + b64 * sma_b + h64 * sma_h + s64 * sma_s + offs_dv64 * sma_d, out_vec, mask=dv_mask)
            tl.store(mid_lse_ptr + b64 * sml_b + h64 * sml_h + s64 * sml_s, lse)
        else:
            out_cast = out_vec.to(out_ptr.dtype.element_ty)
            if CHECK_FINITE:
                _check_finite_atomic(out_cast, dv_mask, bad_flag_ptr)
            tl.store(out_ptr + h64 * so_h + b64 * so_b + offs_dv64 * so_d, out_cast, mask=dv_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _kv_decode_reduce_kernel(
        mid_acc_ptr, mid_lse_ptr, out_ptr, bad_flag_ptr, out_idx_ptr,
        sma_b, sma_h, sma_s, sma_d, sml_b, sml_h, sml_s, so_h, so_b, so_d,
        H_HEADS, NUM_SPLITS,
        BLOCK_S: tl.constexpr, DV: tl.constexpr, BLOCK_DV: tl.constexpr,
        USE_FP32_DOT: tl.constexpr, BATCHED: tl.constexpr, CHECK_FINITE: tl.constexpr,
        LAUNCH_PDL: tl.constexpr, INDIRECT_OUT: tl.constexpr = False,
    ):
        pid0 = tl.program_id(0)
        b64 = (pid0 // H_HEADS).to(tl.int64) if BATCHED else 0
        h64 = (pid0 % H_HEADS).to(tl.int64) if BATCHED else pid0.to(tl.int64)
        offs_s, offs_dv = tl.arange(0, BLOCK_S), tl.arange(0, BLOCK_DV)
        s_mask, offs_s64 = offs_s < NUM_SPLITS, offs_s.to(tl.int64)
        dv_mask, offs_dv64 = offs_dv < DV, offs_dv.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        lse = tl.load(mid_lse_ptr + b64 * sml_b + h64 * sml_h + offs_s64 * sml_s, mask=s_mask, other=float('-inf'))
        lse_nan = s_mask & (lse != lse)
        m_max = tl.max(lse, axis=0)
        valid_s = s_mask & (lse > float('-inf')) & (~lse_nan)
        m_safe = tl.where(m_max > float('-inf'), m_max, 0.0)
        w = tl.where(valid_s, tl.exp(lse - m_safe) if USE_FP32_DOT else tl.math.exp2(lse - m_safe), 0.0)
        w_sum = tl.sum(w, axis=0)
        any_nan = (tl.sum(lse_nan.to(tl.int32), axis=0) > 0) | (w_sum != w_sum)
        inv_w = tl.where(w_sum > 0.0, 1.0 / tl.where(w_sum > 0.0, w_sum, 1.0), 0.0)
        acc_tile = tl.load(
            mid_acc_ptr + b64 * sma_b + h64 * sma_h + offs_s64[:, None] * sma_s + offs_dv64[None, :] * sma_d,
            mask=valid_s[:, None] & dv_mask[None, :], other=0.0,
        )
        out_cast = tl.where(any_nan, float('nan'), tl.sum(w[:, None] * acc_tile, axis=0) * inv_w).to(out_ptr.dtype.element_ty)
        if CHECK_FINITE:
            _check_finite_atomic(out_cast, dv_mask, bad_flag_ptr)
        out_b64 = tl.load(out_idx_ptr + b64).to(tl.int64) if INDIRECT_OUT else b64
        tl.store(out_ptr + h64 * so_h + out_b64 * so_b + offs_dv64 * so_d, out_cast, mask=dv_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _tiled_lse_reduce_kernel(
        mid_o_ptr, mid_lse_ptr, out_ptr,
        sm_b, sm_h, sm_s, sm_d, sl_b, sl_h, sl_s, so_b, so_h, so_d,
        num_splits,
        DV: tl.constexpr, BLOCK_DV: tl.constexpr, BLOCK_S: tl.constexpr,
        TILE_S: tl.constexpr, BATCHED: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64) if BATCHED else 0
        h_q = (tl.program_id(1) if BATCHED else tl.program_id(0)).to(tl.int64)
        offs_s, offs_dv = tl.arange(0, BLOCK_S), tl.arange(0, BLOCK_DV)
        s_mask, dv_mask, offs_dv64 = offs_s < num_splits, offs_dv < DV, offs_dv.to(tl.int64)
        lse_base = mid_lse_ptr + b * sl_b + h_q * sl_h
        o_base = mid_o_ptr + b * sm_b + h_q * sm_h
        lses = tl.load(lse_base + offs_s.to(tl.int64) * sl_s, mask=s_mask, other=-float('inf'))
        lse_nan = s_mask & (lses != lses)
        m_all = tl.max(lses, axis=0)
        m_safe = tl.where(m_all > -float('inf'), m_all, 0.0)
        w = tl.where(s_mask & (lses > -float('inf')) & (~lse_nan), tl.exp(lses - m_safe), 0.0)
        w_sum = tl.sum(w, axis=0)
        any_nan = (tl.sum(lse_nan.to(tl.int32), axis=0) > 0) | (w_sum != w_sum)
        acc = tl.zeros([BLOCK_DV], dtype=tl.float32)
        if BLOCK_S == TILE_S:
            o_t = tl.load(o_base + offs_s.to(tl.int64)[:, None] * sm_s + offs_dv64[None, :] * sm_d,
                          mask=s_mask[:, None] & dv_mask[None, :], other=0.0)
            acc = tl.sum(w[:, None] * o_t, axis=0)
        else:
            for s_base in range(0, num_splits, TILE_S):
                t_s = s_base + tl.arange(0, TILE_S)
                t_mask, t_s64 = t_s < num_splits, t_s.to(tl.int64)
                lse_t = tl.load(lse_base + t_s64 * sl_s, mask=t_mask, other=-float('inf'))
                wt = tl.where(t_mask & (lse_t > -float('inf')) & (lse_t == lse_t), tl.exp(lse_t - m_safe), 0.0)
                o_t = tl.load(o_base + t_s64[:, None] * sm_s + offs_dv64[None, :] * sm_d,
                              mask=t_mask[:, None] & dv_mask[None, :], other=0.0)
                acc = acc + tl.sum(wt[:, None] * o_t, axis=0)
        out = tl.where(any_nan, float('nan'), tl.where(w_sum > 0.0, acc / tl.where(w_sum > 0.0, w_sum, 1.0), 0.0))
        tl.store(out_ptr + b * so_b + h_q * so_h + offs_dv64 * so_d, out.to(out_ptr.dtype.element_ty), mask=dv_mask)

    @triton.jit
    def _causal_sdpa_2d_kernel(
        q_ptr, k_ptr, v_ptr, slot_ids_ptr, meta_ptr, out_ptr, bad_flag_ptr,
        sq_h, sq_q, sq_d, sk_s, sk_h, sk_k, sk_d, sv_s, sv_h, sv_k, sv_d, so_h, so_q, so_d,
        scale, q_len, k_len_arg, q_base_arg, window, H_HEADS, CAP,
        GQA_GROUP: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_DK: tl.constexpr, BLOCK_DV: tl.constexpr,
        MODE: tl.constexpr,  # 0=chunk, 1=static_multiq, 2=batched_multiq, 3=varlen
        USE_FP32_DOT: tl.constexpr, RING_MOD: tl.constexpr, RING_POW2: tl.constexpr,
        CHECK_FINITE: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid0, pid_m = tl.program_id(0), tl.program_id(1)
        b64 = (pid0 // H_HEADS).to(tl.int64) if MODE == 2 else 0
        h_q = (pid0 % H_HEADS) if MODE == 2 else pid0
        hq64, hkv64 = h_q.to(tl.int64), (h_q // GQA_GROUP).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_dk, offs_dv = tl.arange(0, BLOCK_DK), tl.arange(0, BLOCK_DV)
        dk_mask, offs_dk64 = offs_dk < DK, offs_dk.to(tl.int64)
        dv_mask, offs_dv64 = offs_dv < DV, offs_dv.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        if MODE == 3:
            seg_id = tl.program_id(2)
            seg_start = tl.load(meta_ptr + seg_id).to(tl.int32)
            seg_len = tl.load(meta_ptr + seg_id + 1).to(tl.int32) - seg_start
            if pid_m * BLOCK_M >= seg_len:
                if LAUNCH_PDL:
                    tl.extra.cuda.gdc_launch_dependents()
                return
            q_row_len, k_len, q_base = seg_len, seg_len, 0
            seg_start64 = seg_start.to(tl.int64)
            q_row64 = (seg_start + offs_m).to(tl.int64)
            k_base, v_base = k_ptr + hkv64 * sk_h + seg_start64 * sk_k, v_ptr + hkv64 * sv_h + seg_start64 * sv_k
        elif MODE == 2:
            slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
            seq_len = tl.load(meta_ptr + b64).to(tl.int32)
            q_row64 = b64 * q_len + offs_m.to(tl.int64)
            if (slot < 0) | (seq_len <= 0):
                tl.store(out_ptr + hq64 * so_h + q_row64[:, None] * so_q + offs_dv64[None, :] * so_d, tl.zeros((BLOCK_M, BLOCK_DV), dtype=out_ptr.dtype.element_ty), mask=(offs_m < q_len)[:, None] & dv_mask[None, :])
                if LAUNCH_PDL:
                    tl.extra.cuda.gdc_launch_dependents()
                return
            q_row_len, k_len = q_len, seq_len * q_len
            q_base = k_len - q_len
            k_base, v_base = k_ptr + slot * sk_s + hkv64 * sk_h, v_ptr + slot * sv_s + hkv64 * sv_h
        else:
            q_row_len, q_row64 = q_len, offs_m.to(tl.int64)
            k_len = ((tl.load(meta_ptr).to(tl.int32) + 1) * q_len) if MODE == 1 else k_len_arg
            q_base = (k_len - q_len) if MODE == 1 else q_base_arg
            k_base, v_base = k_ptr + hkv64 * sk_h, v_ptr + hkv64 * sv_h
        m_mask = offs_m < q_row_len
        q_tile = tl.load(q_ptr + hq64 * sq_h + q_row64[:, None] * sq_q + offs_dk64[None, :] * sq_d, mask=m_mask[:, None] & dk_mask[None, :], other=0.0)
        if USE_FP32_DOT:
            q_tile = q_tile.to(tl.float32)
        q_pos, q_first = q_base + offs_m, q_base + pid_m * BLOCK_M
        q_last = tl.minimum(q_base + q_row_len - 1, q_first + BLOCK_M - 1)
        k_lo = tl.where(window > 0, tl.maximum(0, q_first - window + 1), 0)
        k_hi = tl.minimum(k_len, q_last + 1)
        m_i, l_i = tl.full((BLOCK_M,), float('-inf'), dtype=tl.float32), tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_DV), dtype=tl.float32)
        offs_n = tl.arange(0, BLOCK_N)
        qk_scale = tl.cast(scale if USE_FP32_DOT else (scale * 1.4426950408889634), tl.float32)
        for k0 in range(k_lo, k_hi, BLOCK_N):
            k_pos = k0 + offs_n
            k_in = k_pos < k_hi
            k64 = ((k_pos & (CAP - 1)) if RING_POW2 else ((k_pos % CAP) if RING_MOD else k_pos)).to(tl.int64)
            k_tile = tl.load(k_base + k64[:, None] * sk_k + offs_dk64[None, :] * sk_d, mask=k_in[:, None] & dk_mask[None, :], other=0.0)
            v_tile = tl.load(v_base + k64[:, None] * sv_k + offs_dv64[None, :] * sv_d, mask=k_in[:, None] & dv_mask[None, :], other=0.0)
            keep = k_in[None, :] & (k_pos[None, :] <= q_pos[:, None])
            if window > 0:
                keep = keep & (k_pos[None, :] > q_pos[:, None] - window)
            m_i, l_i, acc = _sdpa_online_softmax_step(q_tile, k_tile, v_tile, keep, qk_scale, m_i, l_i, acc, USE_FP32_DOT)
        out_tile, _ = _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT, True)
        out_cast = out_tile.to(out_ptr.dtype.element_ty)
        if CHECK_FINITE:
            _check_finite_atomic(out_cast, m_mask[:, None] & dv_mask[None, :], bad_flag_ptr)
        tl.store(out_ptr + hq64 * so_h + q_row64[:, None] * so_q + offs_dv64[None, :] * so_d, out_cast, mask=m_mask[:, None] & dv_mask[None, :])
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _as_3d(t: torch.Tensor, h: int, n: int, d: int) -> torch.Tensor:
    v = t.squeeze(0) if (t.ndim == 4 and t.shape[0] == 1) else t
    return v if v.ndim == 3 else t.reshape(h, n, d)


def _as_4d(t: torch.Tensor, h: int, n: int, d: int) -> torch.Tensor:
    v = t.squeeze(1) if (t.ndim == 5 and t.shape[1] == 1) else t
    return v if v.ndim == 4 else t.reshape(int(t.shape[0]), h, n, d)


def _kv_strides(t: torch.Tensor, batched: bool) -> tuple[int, int, int, int]:
    return (t.stride(0), t.stride(1), t.stride(2), t.stride(3)) if batched else (0, t.stride(0), t.stride(1), t.stride(2))


def _sdpa_tile_config(q: torch.Tensor, d_k: int, d_v: int, *, q_len: int = 0, fixed_block_n: int = 0):
    use_fp32_dot = (q.dtype == torch.float32)
    block_dk, block_dv = max(16, triton.next_power_of_2(d_k)), max(16, triton.next_power_of_2(d_v))
    sm_count, smem_optin, use_pdl = device_props(q.device)
    pdl_kw = _PDL_ON if use_pdl else _PDL_OFF
    large_d = (block_dk + block_dv) * q.element_size() >= 1024
    block_n = fixed_block_n if fixed_block_n > 0 else (32 if (use_fp32_dot or large_d) else 64)
    block_m = 16 if (0 < q_len <= 16) else (32 if (use_fp32_dot or large_d) else 64)
    if not fixed_block_n and use_fp32_dot and (block_m * block_dk + block_n * (block_dk + block_dv)) * q.element_size() + 8192 > smem_optin:
        block_m = block_n = 16
    n_stages = 2 if large_d else num_stages_for_smem(smem_optin, block_n * (block_dk + block_dv) * q.element_size(), 3, use_fp32_dot)
    return use_fp32_dot, block_dk, block_dv, sm_count, use_pdl, pdl_kw, block_m, block_n, n_stages


def _sdpa_fallback(
    q: torch.Tensor, k_s: torch.Tensor, v_s: torch.Tensor,
    scale: float, window: int, enable_gqa: bool, *, is_decode_single: bool = False,
) -> torch.Tensor:
    if is_decode_single:
        return F.scaled_dot_product_attention(q, k_s, v_s, scale=scale, is_causal=False, enable_gqa=enable_gqa)
    q_sub, k_sub = int(q.shape[-2]), int(k_s.shape[-2])
    if window <= 0 and q_sub == k_sub:
        return F.scaled_dot_product_attention(q, k_s, v_s, scale=scale, is_causal=True, enable_gqa=enable_gqa)
    k_idx = torch.arange(k_sub, device=q.device)[None, :]
    q_idx = torch.arange(k_sub - q_sub, k_sub, device=q.device)[:, None]
    cm = (k_idx <= q_idx) if window <= 0 else ((k_idx <= q_idx) & (k_idx > q_idx - window))
    return F.scaled_dot_product_attention(q, k_s, v_s, attn_mask=cm, scale=scale, enable_gqa=enable_gqa)


def _launch_causal_2d(
    q_3d, k_t, v_t, out_shape, scale, window, h_q, gqa_group, d_k, d_v, *,
    mode: int, q_len: int = 0, k_len: int = 0, q_base: int = 0,
    slot_c=None, meta_ptr=None, cap: int = 0, ring_mod: bool = False,
    bad_flag=None, check_f: bool = False, B: int = 1, k_segs: int = 1, max_seqlen: int = 0,
) -> torch.Tensor:
    use_fp32_dot, block_dk, block_dv, _, use_pdl, pdl_kw, block_m, block_n, n_stages = _sdpa_tile_config(
        q_3d, d_k, d_v, q_len=(q_len if mode in (1, 2) else 0),
    )
    out_3d = torch.empty((h_q, int(q_3d.shape[1]), d_v), dtype=q_3d.dtype, device=q_3d.device)
    batched = (mode == 2)
    sk_s, sk_h, sk_k, sk_d = _kv_strides(k_t, batched)
    sv_s, sv_h, sv_k, sv_d = _kv_strides(v_t, batched)
    ring_pow2 = bool(ring_mod and cap > 0 and (cap & (cap - 1)) == 0)
    grid = (h_q, triton.cdiv(max_seqlen, block_m), k_segs) if mode == 3 else (B * h_q if batched else h_q, triton.cdiv(q_len, block_m))
    _causal_sdpa_2d_kernel[grid](
        q_3d, k_t, v_t, (q_3d if slot_c is None else slot_c), (q_3d if meta_ptr is None else meta_ptr),
        out_3d, (out_3d if bad_flag is None else bad_flag),
        q_3d.stride(0), q_3d.stride(1), q_3d.stride(2),
        sk_s, sk_h, sk_k, sk_d, sv_s, sv_h, sv_k, sv_d,
        out_3d.stride(0), out_3d.stride(1), out_3d.stride(2),
        float(scale), int(q_len), int(k_len), int(q_base), int(window), int(h_q), int(cap),
        GQA_GROUP=gqa_group, BLOCK_M=block_m, BLOCK_N=block_n,
        DK=d_k, DV=d_v, BLOCK_DK=block_dk, BLOCK_DV=block_dv,
        MODE=mode, USE_FP32_DOT=use_fp32_dot, RING_MOD=ring_mod, RING_POW2=ring_pow2,
        CHECK_FINITE=check_f, LAUNCH_PDL=use_pdl, num_warps=4, num_stages=n_stages, **pdl_kw,
    )
    return out_3d.reshape(out_shape)


def _kv_decode_cpu_fallback(
    q, k_view, v_view, pos_or_lens, out_shape, B, q_len, scale, window, enable_gqa, *,
    batched: bool, ring_mod: bool, block_table, block_size: int, bad_flag, check_f: bool,
) -> torch.Tensor:
    if not batched:
        seq_len = (int(pos_or_lens.item()) + 1) * q_len
        start = max(0, seq_len - (window + q_len - 1)) if window > 0 else 0
        return _sdpa_fallback(
            q, k_view.narrow(-2, start, seq_len - start), v_view.narrow(-2, start, seq_len - start),
            scale, window, enable_gqa, is_decode_single=(q_len == 1),
        )
    out = torch.zeros(out_shape, dtype=q.dtype, device=q.device)
    cap, (slot_ids, seq_lens) = int(k_view.shape[-2]), pos_or_lens
    for b in range(B):
        slot, seq_len = int(slot_ids[b].item()), int(seq_lens[b].item())
        if slot < 0 or seq_len <= 0:
            continue
        if block_table is not None:
            start = max(0, seq_len - window) if window > 0 else 0
            fb, lb = start // block_size, (seq_len - 1) // block_size
            pblks = block_table[slot, fb:lb + 1].to(torch.int64)
            k_cat = k_view.index_select(0, pblks).movedim(0, -3).flatten(-3, -2)
            v_cat = v_view.index_select(0, pblks).movedim(0, -3).flatten(-3, -2)
            off = start - fb * block_size
            k_s, v_s = k_cat.narrow(-2, off, seq_len - start), v_cat.narrow(-2, off, seq_len - start)
        else:
            k_len = seq_len * q_len
            start = max(0, k_len - (window + q_len - 1)) if window > 0 else 0
            if ring_mod:
                idx = torch.arange(start, k_len, device=q.device) % cap
                k_s, v_s = k_view[slot].index_select(-2, idx), v_view[slot].index_select(-2, idx)
            else:
                k_s, v_s = k_view[slot].narrow(-2, start, k_len - start), v_view[slot].narrow(-2, start, k_len - start)
        q_b = q[..., b * q_len:(b + 1) * q_len, :]
        out[..., b * q_len:(b + 1) * q_len, :].copy_(
            _sdpa_fallback(q_b, k_s, v_s, scale, window, enable_gqa, is_decode_single=(q_len == 1))
        )
    if check_f and bad_flag is not None and not bool(torch.isfinite(out).all()):
        bad_flag.fill_(1)
    return out


def _launch_kv_decode_triton(
    q, q_3d, k_t, v_t, slot_c, pos_or_lens_c, out_shape, B, q_tot, q_len,
    h_q, h_kv, gqa_group, d_k, d_v, scale, window, *,
    batched: bool, ring_mod: bool, block_table, block_size: int, bad_flag, check_f: bool,
) -> torch.Tensor:
    paged = block_table is not None
    cap = int(k_t.shape[2]) if batched else int(k_t.shape[1])
    if q_len > 1:
        return _launch_causal_2d(
            q_3d, k_t, v_t, out_shape, scale, window, h_q, gqa_group, d_k, d_v,
            mode=(2 if batched else 1), q_len=q_len, slot_c=slot_c, meta_ptr=pos_or_lens_c,
            cap=cap, ring_mod=ring_mod, bad_flag=bad_flag, check_f=check_f, B=B,
        )
    ring_pow2 = bool(ring_mod and cap > 0 and (cap & (cap - 1)) == 0)
    use_fp32_dot, block_dk, block_dv, sm_count, use_pdl, pdl_kw, _, block_n, n_stages = _sdpa_tile_config(
        q, d_k, d_v, fixed_block_n=(block_size if paged else 0),
    )
    sk_s, sk_h, sk_t, sk_d = _kv_strides(k_t, batched)
    sv_s, sv_h, sv_t, sv_d = _kv_strides(v_t, batched)
    out_3d = torch.empty((h_q, q_tot, d_v), dtype=q.dtype, device=q.device)
    flag_ptr = out_3d if bad_flag is None else bad_flag
    use_gqa = (1 < gqa_group <= 16)
    base_ctas = B * (h_kv if use_gqa else h_q)
    short_win = (window > 0 and window <= 2 * block_n)
    num_splits = 1 if (base_ctas >= sm_count or short_win) else min(32, max(1, (sm_count + base_ctas - 1) // base_ctas))
    use_split_k = (num_splits > 1)
    if use_split_k:
        mid_acc = torch.empty((B, h_q, num_splits, d_v), dtype=torch.float32, device=q.device)
        mid_lse = torch.empty((B, h_q, num_splits), dtype=torch.float32, device=q.device)
        sma_b, sma_h, sma_s, sma_d = (mid_acc.stride(0) if batched else 0), mid_acc.stride(1), mid_acc.stride(2), mid_acc.stride(3)
        sml_b, sml_h, sml_s = (mid_lse.stride(0) if batched else 0), mid_lse.stride(1), mid_lse.stride(2)
    else:
        mid_acc = mid_lse = out_3d
        sma_b = sma_h = sma_s = sma_d = sml_b = sml_h = sml_s = 0
    bt_c = block_table if paged else q_3d
    sbt_s, sbt_b = (block_table.stride(0), block_table.stride(1)) if paged else (0, 0)
    sq_b, so_b = (q_3d.stride(1) if batched else 0), (out_3d.stride(1) if batched else 0)
    common_args = (
        q_3d, k_t, v_t, bt_c, slot_c, pos_or_lens_c, mid_acc, mid_lse, out_3d, flag_ptr,
        sbt_s, sbt_b, q_3d.stride(0), sq_b, q_3d.stride(2),
        sk_s, sk_h, sk_t, sk_d, sv_s, sv_h, sv_t, sv_d,
        sma_b, sma_h, sma_s, sma_d, sml_b, sml_h, sml_s,
        out_3d.stride(0), so_b, out_3d.stride(2),
        float(scale), int(window), int(h_kv if use_gqa else h_q), int(num_splits), cap,
    )
    common_kw = dict(
        GQA_GROUP=gqa_group, BLOCK_N=block_n, DK=d_k, DV=d_v, BLOCK_DK=block_dk, BLOCK_DV=block_dv,
        USE_FP32_DOT=use_fp32_dot, BATCHED=batched, PAGED=paged, SPLIT_K=use_split_k,
        RING_MOD=ring_mod, RING_POW2=ring_pow2, CHECK_FINITE=(check_f and not use_split_k),
        LAUNCH_PDL=use_pdl, num_warps=4, num_stages=n_stages, **pdl_kw,
    )
    if use_gqa:
        _kv_decode_gqa_kernel[(base_ctas, num_splits)](*common_args, BLOCK_G=max(16, triton.next_power_of_2(gqa_group)), **common_kw)
    else:
        _kv_decode_head_kernel[(base_ctas, num_splits)](*common_args, **common_kw)
    if use_split_k:
        _kv_decode_reduce_kernel[(B * h_q,)](
            mid_acc, mid_lse, out_3d, flag_ptr, out_3d,
            sma_b, sma_h, sma_s, sma_d, sml_b, sml_h, sml_s,
            out_3d.stride(0), so_b, out_3d.stride(2), int(h_q), int(num_splits),
            BLOCK_S=max(1, triton.next_power_of_2(num_splits)), DV=d_v, BLOCK_DV=block_dv,
            USE_FP32_DOT=use_fp32_dot, BATCHED=batched, CHECK_FINITE=check_f,
            LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
        )
    return out_3d.reshape(out_shape)


def _run_kv_decode(
    q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos_or_lens: torch.Tensor,
    scale: float, window: int, k_transposed: bool, *,
    slot_ids: torch.Tensor | None = None, ring_mod: bool = False,
    block_table: torch.Tensor | None = None, block_size: int = 0,
    bad_flag: torch.Tensor | None = None,
) -> torch.Tensor:
    batched, paged, orig_shape = slot_ids is not None, block_table is not None, q.shape
    h_q, q_tot, d_k = int(orig_shape[-3]), int(orig_shape[-2]), int(orig_shape[-1])
    B = int(slot_ids.shape[0]) if batched else 1
    q_len = (q_tot // B) if (batched and B > 0) else q_tot
    extra_d = 2 if batched else 1
    k_view = k_buf.squeeze(-3) if (k_buf.ndim == q.ndim + extra_d and k_buf.shape[-3] == 1) else k_buf
    v_view = v_buf.squeeze(-3) if (v_buf.ndim == q.ndim + extra_d and v_buf.shape[-3] == 1) else v_buf
    d_v, out_shape = int(v_view.shape[-1]), (*orig_shape[:-1], int(v_view.shape[-1]))
    if B == 0:
        return q.new_empty(out_shape)
    if k_transposed:
        k_view = k_view.transpose(-2, -1)
    h_kv = int(k_view.shape[-3])
    gqa_ok = (h_kv > 0 and h_q % h_kv == 0)
    gqa_group = (h_q // h_kv) if gqa_ok else 1
    check_f = (bad_flag is not None and bad_flag.numel() > 0)
    if batched:
        shape_ok = (
            q_len >= 1 and q_len * B == q_tot
            and (not paged or (q_tot == B and block_size in (16, 32, 64)))
            and all(s == 1 for s in orig_shape[:-3])
            and all(s == 1 for s in k_view.shape[1:-3]) and all(s == 1 for s in v_view.shape[1:-3])
        )
    else:
        k_3d = k_view.squeeze(0) if (k_view.ndim == 4 and k_view.shape[0] == 1) else k_view
        v_3d = v_view.squeeze(0) if (v_view.ndim == 4 and v_view.shape[0] == 1) else v_view
        shape_ok = ((q.ndim == 3 or (q.ndim == 4 and q.shape[0] == 1)) and q_len >= 1 and k_3d.ndim == 3 and v_3d.ndim == 3)
    if (not _HAS_TRITON or not q.is_cuda or not gqa_ok or not shape_ok or d_k > 256 or d_v > 256
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or k_view.dtype != q.dtype or v_view.dtype != q.dtype):
        return _kv_decode_cpu_fallback(
            q, k_view, v_view, (slot_ids, pos_or_lens) if batched else pos_or_lens,
            out_shape, B, q_len, scale, window, (gqa_ok and gqa_group != 1),
            batched=batched, ring_mod=ring_mod, block_table=block_table,
            block_size=block_size, bad_flag=bad_flag, check_f=check_f,
        )
    q_3d = _as_3d(q, h_q, q_tot, d_k)
    if batched:
        n_kv = block_size if paged else int(k_view.shape[-2])
        k_t, v_t = _as_4d(k_view, h_kv, n_kv, d_k), _as_4d(v_view, h_kv, n_kv, d_v)
        slot_c, pos_c = contig_1d(slot_ids), contig_1d(pos_or_lens)
    else:
        k_t, v_t, slot_c, pos_c = k_3d, v_3d, pos_or_lens, pos_or_lens
    return _launch_kv_decode_triton(
        q, q_3d, k_t, v_t, slot_c, pos_c, out_shape, B, q_tot, q_len,
        h_q, h_kv, gqa_group, d_k, d_v, scale, window,
        batched=batched, ring_mod=ring_mod, block_table=block_table,
        block_size=block_size, bad_flag=bad_flag, check_f=check_f,
    )


@torch.library.custom_op('infergen::native_kv_decode', mutates_args=())
def _native_kv_decode_op(
    q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos_t: torch.Tensor,
    scale: float, window: int, k_transposed: bool,
) -> torch.Tensor:
    return _run_kv_decode(q, k_buf, v_buf, pos_t, scale, window, k_transposed)


@_native_kv_decode_op.register_fake
def _native_kv_decode_fake(
    q: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor, pos_t: torch.Tensor,
    scale: float, window: int, k_transposed: bool,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v_buf.shape[-1]))


@torch.library.custom_op('infergen::native_batched_kv_decode', mutates_args=())
def _native_batched_kv_decode_op(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    slot_ids: torch.Tensor, seq_lens: torch.Tensor,
    scale: float, window: int, k_transposed: bool,
) -> torch.Tensor:
    return _run_kv_decode(q, k_pool, v_pool, seq_lens, scale, window, k_transposed, slot_ids=slot_ids)


@_native_batched_kv_decode_op.register_fake
def _native_batched_kv_decode_fake(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    slot_ids: torch.Tensor, seq_lens: torch.Tensor,
    scale: float, window: int, k_transposed: bool,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v_pool.shape[-1]))


@torch.library.custom_op('infergen::native_batched_kv_decode_ext', mutates_args=('bad_flag',))
def _native_batched_kv_decode_ext_op(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    slot_ids: torch.Tensor, seq_lens: torch.Tensor,
    scale: float, window: int, k_transposed: bool, ring_mod: bool, bad_flag: torch.Tensor,
) -> torch.Tensor:
    return _run_kv_decode(
        q, k_pool, v_pool, seq_lens, scale, window, k_transposed,
        slot_ids=slot_ids, ring_mod=ring_mod, bad_flag=bad_flag,
    )


@_native_batched_kv_decode_ext_op.register_fake
def _native_batched_kv_decode_ext_fake(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    slot_ids: torch.Tensor, seq_lens: torch.Tensor,
    scale: float, window: int, k_transposed: bool, ring_mod: bool, bad_flag: torch.Tensor,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v_pool.shape[-1]))


@torch.library.custom_op('infergen::native_paged_kv_decode', mutates_args=('bad_flag',))
def _native_paged_kv_decode_op(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    block_table: torch.Tensor, slot_ids: torch.Tensor, seq_lens: torch.Tensor,
    scale: float, window: int, k_transposed: bool, block_size: int, bad_flag: torch.Tensor,
) -> torch.Tensor:
    return _run_kv_decode(
        q, k_pool, v_pool, seq_lens, scale, window, k_transposed,
        slot_ids=slot_ids, block_table=block_table, block_size=block_size, bad_flag=bad_flag,
    )


@_native_paged_kv_decode_op.register_fake
def _native_paged_kv_decode_fake(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    block_table: torch.Tensor, slot_ids: torch.Tensor, seq_lens: torch.Tensor,
    scale: float, window: int, k_transposed: bool, block_size: int, bad_flag: torch.Tensor,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v_pool.shape[-1]))


@torch.library.custom_op('infergen::native_causal_chunk_sdpa', mutates_args=())
def _native_causal_chunk_sdpa_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, window: int,
) -> torch.Tensor:
    q_len, k_len = int(q.shape[-2]), int(k.shape[-2])
    h_q, h_kv, d_k, d_v = int(q.shape[-3]), int(k.shape[-3]), int(q.shape[-1]), int(v.shape[-1])
    gqa_group = h_q // h_kv
    batch_ok = all(s == 1 for s in q.shape[:-3]) and all(s == 1 for s in k.shape[:-3])
    if (not _HAS_TRITON or not q.is_cuda or not batch_ok or d_k > 256 or d_v > 256
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or k.dtype != q.dtype or v.dtype != q.dtype):
        return _sdpa_fallback(q, k, v, scale, window, (gqa_group != 1))
    return _launch_causal_2d(
        _as_3d(q, h_q, q_len, d_k), _as_3d(k, h_kv, k_len, d_k), _as_3d(v, h_kv, k_len, d_v),
        (*q.shape[:-1], d_v), scale, window, h_q, gqa_group, d_k, d_v,
        mode=0, q_len=q_len, k_len=k_len, q_base=(k_len - q_len),
    )


@_native_causal_chunk_sdpa_op.register_fake
def _native_causal_chunk_sdpa_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, window: int,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


def native_causal_chunk_sdpa(q, k, v, *, scale, window=0):
    """Zero-mask FlashAttention for chunked causal or sliding-window prefill (B > 1)."""
    return torch.ops.infergen.native_causal_chunk_sdpa(q, k, v, float(scale), int(window))
