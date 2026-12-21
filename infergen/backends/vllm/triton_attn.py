"""Unified Triton block-sparse and history-paged attention kernels for vLLM."""
from __future__ import annotations

import torch

from infergen.kernels.device import (
    _HAS_TRITON as _HAS_VLLM_TRITON,
    _PDL_OFF,
    _PDL_ON,
    device_props as _vllm_device_props,
    num_stages_for_smem as _vllm_num_stages,
    tl as _tl,
    triton as _triton,
)
from infergen.kernels.kv_decode import (
    _kv_decode_reduce_kernel,
    _sdpa_finalize,
    _sdpa_online_softmax_step,
)


def launch_splitk_reduce(
    mid_acc: torch.Tensor, mid_lse: torch.Tensor, output: torch.Tensor, *,
    batch: int, heads: int, num_splits: int, dim: int, block_d: int,
    use_fp32_dot: bool, use_pdl: bool, pdl_kw: dict,
    so_h: int, so_b: int, so_d: int, out_idx: torch.Tensor | None = None,
) -> None:
    bad_flag = torch.zeros(1, dtype=torch.int32, device=output.device)
    _kv_decode_reduce_kernel[(batch * heads,)](
        mid_acc, mid_lse, output, bad_flag, (out_idx if out_idx is not None else mid_lse),
        mid_acc.stride(0), mid_acc.stride(1), mid_acc.stride(2), mid_acc.stride(3),
        mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2),
        so_h, so_b, so_d, int(heads), int(num_splits),
        BLOCK_S=max(1, _triton.next_power_of_2(num_splits)),
        DV=dim, BLOCK_DV=block_d, USE_FP32_DOT=use_fp32_dot,
        BATCHED=True, CHECK_FINITE=True, LAUNCH_PDL=use_pdl,
        INDIRECT_OUT=(out_idx is not None), num_warps=4, **pdl_kw,
    )
    torch._assert_async(bad_flag.eq(0), 'nonfinite output in split-k attention reduce')


if _HAS_VLLM_TRITON:
    @_triton.jit
    def _sdpa_head_step(
        q_vec, k_tile, v_tile, mask, qk_scale, m_i, l_i, acc,
        USE_FP32_DOT: _tl.constexpr,
    ):
        qk = _tl.sum(q_vec[None, :] * k_tile, axis=1) * qk_scale
        qk = _tl.where(mask, qk, float('-inf'))
        m_new = _tl.maximum(m_i, _tl.max(qk, axis=0))
        m_safe = _tl.where(m_new > float('-inf'), m_new, 0.0)
        if USE_FP32_DOT:
            alpha = _tl.where(m_i > float('-inf'), _tl.exp(m_i - m_safe), 0.0)
            p = _tl.where(mask, _tl.exp(qk - m_safe), 0.0)
        else:
            alpha = _tl.where(m_i > float('-inf'), _tl.math.exp2(m_i - m_safe), 0.0)
            p = _tl.where(mask, _tl.math.exp2(qk - m_safe), 0.0)
        return m_new, l_i * alpha + _tl.sum(p, axis=0), acc * alpha + _tl.sum(p[:, None] * v_tile, axis=0)

    @_triton.jit
    def _block_sparse_attn_gqa_kernel(
        q_ptr, k_ptr, v_ptr, vis_ptr, pos_ptr, mid_acc_ptr, mid_lse_ptr, out_ptr,
        sq_b, sq_h, sq_q, sq_d, sk_b, sk_kv, sk_k, sk_d, sv_b, sv_kv, sv_k, sv_d,
        sm_b, sm_kv, sm_q, sm_blk, sp_b, sp_q,
        sma_b, sma_h, sma_s, sma_d, sml_b, sml_h, sml_s, so_b, so_h, so_q, so_d,
        scale, seq_k, num_blocks, block_size, KV_HEADS, NUM_SPLITS,
        GQA_GROUP: _tl.constexpr, BLOCK_G: _tl.constexpr, BLOCK_N: _tl.constexpr,
        D: _tl.constexpr, BLOCK_D: _tl.constexpr, USE_FP32_DOT: _tl.constexpr,
        SPLIT_K: _tl.constexpr, LAUNCH_PDL: _tl.constexpr,
    ):
        pid_bkv, pid1 = _tl.program_id(0), _tl.program_id(1)
        b64, kv64 = (pid_bkv // KV_HEADS).to(_tl.int64), (pid_bkv % KV_HEADS).to(_tl.int64)
        q64 = 0 if SPLIT_K else pid1.to(_tl.int64)
        s64 = pid1.to(_tl.int64) if SPLIT_K else 0
        offs_g, offs_d = _tl.arange(0, BLOCK_G), _tl.arange(0, BLOCK_D)
        g_mask, d_mask, offs_d64 = offs_g < GQA_GROUP, offs_d < D, offs_d.to(_tl.int64)
        h_idx = kv64 * GQA_GROUP + offs_g.to(_tl.int64)
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_wait()
        q_tile = _tl.load(
            q_ptr + b64 * sq_b + h_idx[:, None] * sq_h + q64 * sq_q + offs_d64[None, :] * sq_d,
            mask=g_mask[:, None] & d_mask[None, :], other=0.0,
        )
        if USE_FP32_DOT:
            q_tile = q_tile.to(_tl.float32)
        pos_q = _tl.load(pos_ptr + b64 * sp_b + q64 * sp_q).to(_tl.int64)
        m_i = _tl.full((BLOCK_G,), float('-inf'), dtype=_tl.float32)
        l_i = _tl.zeros((BLOCK_G,), dtype=_tl.float32)
        acc = _tl.zeros((BLOCK_G, BLOCK_D), dtype=_tl.float32)
        if pos_q >= 0:
            max_blk = _tl.minimum(num_blocks, (pos_q // block_size) + 1)
            k_limit = _tl.minimum(seq_k.to(_tl.int64), pos_q + 1)
            vis_row = vis_ptr + b64 * sm_b + kv64 * sm_kv + q64 * sm_q
            k_base, v_base = k_ptr + b64 * sk_b + kv64 * sk_kv, v_ptr + b64 * sv_b + kv64 * sv_kv
            offs_n64 = _tl.arange(0, BLOCK_N).to(_tl.int64)
            qk_scale = scale if USE_FP32_DOT else (scale * 1.4426950408889634)
            blk_start_i = pid1 if SPLIT_K else 0
            blk_step_i = NUM_SPLITS if SPLIT_K else 1
            for blk in range(blk_start_i, max_blk, blk_step_i):
                if _tl.load(vis_row + blk.to(_tl.int64) * sm_blk) != 0:
                    blk_start = blk.to(_tl.int64) * block_size
                    blk_end = _tl.minimum(blk_start + block_size, k_limit)
                    for k0 in range(blk_start, blk_end, BLOCK_N):
                        k_offs = k0 + offs_n64
                        k_mask = k_offs < blk_end
                        k_tile = _tl.load(k_base + k_offs[:, None] * sk_k + offs_d64[None, :] * sk_d,
                                          mask=k_mask[:, None] & d_mask[None, :], other=0.0)
                        v_tile = _tl.load(v_base + k_offs[:, None] * sv_k + offs_d64[None, :] * sv_d,
                                          mask=k_mask[:, None] & d_mask[None, :], other=0.0)
                        m_i, l_i, acc = _sdpa_online_softmax_step(
                            q_tile, k_tile, v_tile, k_mask[None, :], qk_scale, m_i, l_i, acc, USE_FP32_DOT,
                        )
        out_tile, lse = _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT, True)
        if SPLIT_K:
            _tl.store(mid_acc_ptr + b64 * sma_b + h_idx[:, None] * sma_h + s64 * sma_s + offs_d64[None, :] * sma_d,
                      out_tile, mask=g_mask[:, None] & d_mask[None, :])
            _tl.store(mid_lse_ptr + b64 * sml_b + h_idx * sml_h + s64 * sml_s, lse, mask=g_mask)
        else:
            _tl.store(out_ptr + b64 * so_b + h_idx[:, None] * so_h + q64 * so_q + offs_d64[None, :] * so_d,
                      out_tile.to(out_ptr.dtype.element_ty), mask=g_mask[:, None] & d_mask[None, :])
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_launch_dependents()

    @_triton.jit
    def _block_sparse_attn_head_kernel(
        q_ptr, k_ptr, v_ptr, vis_ptr, pos_ptr, out_ptr,
        sq_b, sq_h, sq_q, sq_d, sk_b, sk_kv, sk_k, sk_d, sv_b, sv_kv, sv_k, sv_d,
        sm_b, sm_kv, sm_q, sm_blk, sp_b, sp_q, so_b, so_h, so_q, so_d,
        scale, seq_k, num_blocks, block_size, H_HEADS,
        GQA_GROUP: _tl.constexpr, BLOCK_N: _tl.constexpr, D: _tl.constexpr,
        BLOCK_D: _tl.constexpr, USE_FP32_DOT: _tl.constexpr, LAUNCH_PDL: _tl.constexpr,
    ):
        pid_bh, q_idx = _tl.program_id(0), _tl.program_id(1)
        b64, h64, q64 = (pid_bh // H_HEADS).to(_tl.int64), (pid_bh % H_HEADS).to(_tl.int64), q_idx.to(_tl.int64)
        kv64 = ((pid_bh % H_HEADS) // GQA_GROUP).to(_tl.int64)
        offs_d = _tl.arange(0, BLOCK_D)
        d_mask, offs_d64 = offs_d < D, offs_d.to(_tl.int64)
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_wait()
        q_vec = _tl.load(q_ptr + b64 * sq_b + h64 * sq_h + q64 * sq_q + offs_d64 * sq_d,
                         mask=d_mask, other=0.0).to(_tl.float32)
        pos_q = _tl.load(pos_ptr + b64 * sp_b + q64 * sp_q).to(_tl.int64)
        m_i, l_i, acc = float('-inf'), 0.0, _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        if pos_q >= 0:
            max_blk = _tl.minimum(num_blocks, (pos_q // block_size) + 1)
            k_limit = _tl.minimum(seq_k.to(_tl.int64), pos_q + 1)
            vis_row = vis_ptr + b64 * sm_b + kv64 * sm_kv + q64 * sm_q
            k_base, v_base = k_ptr + b64 * sk_b + kv64 * sk_kv, v_ptr + b64 * sv_b + kv64 * sv_kv
            offs_n64 = _tl.arange(0, BLOCK_N).to(_tl.int64)
            qk_scale = scale if USE_FP32_DOT else (scale * 1.4426950408889634)
            for blk in range(0, max_blk):
                if _tl.load(vis_row + blk.to(_tl.int64) * sm_blk) != 0:
                    blk_start = blk.to(_tl.int64) * block_size
                    blk_end = _tl.minimum(blk_start + block_size, k_limit)
                    for k0 in range(blk_start, blk_end, BLOCK_N):
                        k_offs = k0 + offs_n64
                        k_mask = k_offs < blk_end
                        k_tile = _tl.load(k_base + k_offs[:, None] * sk_k + offs_d64[None, :] * sk_d,
                                          mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(_tl.float32)
                        v_tile = _tl.load(v_base + k_offs[:, None] * sv_k + offs_d64[None, :] * sv_d,
                                          mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(_tl.float32)
                        m_i, l_i, acc = _sdpa_head_step(q_vec, k_tile, v_tile, k_mask, qk_scale, m_i, l_i, acc, USE_FP32_DOT)
        out_vec, _ = _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT, False)
        _tl.store(out_ptr + b64 * so_b + h64 * so_h + q64 * so_q + offs_d64 * so_d,
                  out_vec.to(out_ptr.dtype.element_ty), mask=d_mask)
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_launch_dependents()

    @_triton.jit
    def _check_history_pages_kernel(
        bt_ptr, req_ptr, first_blk_ptr, end_blk_ptr, ok_ptr,
        sbt_r, sbt_c, num_cache_blocks,
        BLOCK_B: _tl.constexpr, LAUNCH_PDL: _tl.constexpr,
    ):
        d_idx = _tl.program_id(0)
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_wait()
        req_id = _tl.load(req_ptr + d_idx).to(_tl.int64)
        f_blk = _tl.load(first_blk_ptr + d_idx).to(_tl.int32)
        e_blk = _tl.load(end_blk_ptr + d_idx).to(_tl.int32)
        offs, bad = _tl.arange(0, BLOCK_B), 0
        for b0 in range(f_blk, e_blk + 1, BLOCK_B):
            b_idx = b0 + offs
            b_mask = b_idx <= e_blk
            phys = _tl.load(bt_ptr + req_id * sbt_r + b_idx.to(_tl.int64) * sbt_c, mask=b_mask, other=1)
            if _tl.sum((b_mask & ((phys <= 0) | (phys >= num_cache_blocks))).to(_tl.int32), axis=0) > 0:
                bad = 1
        if bad != 0:
            _tl.store(ok_ptr, _tl.full((), 0, dtype=ok_ptr.dtype.element_ty))
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_launch_dependents()

    @_triton.jit
    def _history_paged_decode_gqa_kernel(
        q_ptr, cache_ptr, bt_ptr, req_ptr, begin_ptr, first_ptr, len_ptr,
        mid_acc_ptr, mid_lse_ptr, out_ptr,
        sq_t, sq_h, sq_d, sc_p, sc_kv, sc_r, sc_d, sbt_r, sbt_c,
        sma_d, sma_h, sma_s, sma_k, sml_d, sml_h, sml_s, so_t, so_h, so_d,
        scale, storage_dim, num_cache_blocks, KV_HEADS, NUM_SPLITS,
        GQA_GROUP: _tl.constexpr, BLOCK_G: _tl.constexpr, BLOCK_ROWS: _tl.constexpr,
        PAGES_PER_TILE: _tl.constexpr, BLOCK_N: _tl.constexpr, D: _tl.constexpr,
        BLOCK_D: _tl.constexpr, USE_FP32_DOT: _tl.constexpr,
        SPLIT_K: _tl.constexpr, LAUNCH_PDL: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        d_idx, kv = pid // KV_HEADS, pid % KV_HEADS
        d64, kv64 = d_idx.to(_tl.int64), kv.to(_tl.int64)
        split_id = _tl.program_id(1) if SPLIT_K else 0
        s64 = split_id.to(_tl.int64) if SPLIT_K else 0
        offs_g, offs_d = _tl.arange(0, BLOCK_G), _tl.arange(0, BLOCK_D)
        g_mask, d_mask, offs_d64 = offs_g < GQA_GROUP, offs_d < D, offs_d.to(_tl.int64)
        h_idx = kv64 * GQA_GROUP + offs_g.to(_tl.int64)
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_wait()
        req_id = _tl.load(req_ptr + d_idx).to(_tl.int64)
        tok = _tl.load(begin_ptr + d_idx).to(_tl.int64)
        first_pos = _tl.load(first_ptr + d_idx).to(_tl.int32)
        seq_len = _tl.load(len_ptr + d_idx).to(_tl.int32)
        q_tile = _tl.load(q_ptr + tok * sq_t + h_idx[:, None] * sq_h + offs_d64[None, :] * sq_d,
                          mask=g_mask[:, None] & d_mask[None, :], other=0.0)
        if USE_FP32_DOT:
            q_tile = q_tile.to(_tl.float32)
        m_i = _tl.full((BLOCK_G,), float('-inf'), dtype=_tl.float32)
        l_i = _tl.zeros((BLOCK_G,), dtype=_tl.float32)
        acc = _tl.zeros((BLOCK_G, BLOCK_D), dtype=_tl.float32)
        first_blk, last_blk = first_pos // BLOCK_ROWS, (seq_len - 1) // BLOCK_ROWS
        v_off, max_phys = storage_dim.to(_tl.int64) * sc_d, num_cache_blocks.to(_tl.int64) - 1
        offs_n = _tl.arange(0, BLOCK_N)
        page_in_tile, row_in_page = offs_n // BLOCK_ROWS, offs_n % BLOCK_ROWS
        row_in_page_off, in_tile = row_in_page.to(_tl.int64) * sc_r, page_in_tile < PAGES_PER_TILE
        qk_scale = scale if USE_FP32_DOT else (scale * 1.4426950408889634)
        kv_base = cache_ptr + kv64 * sc_kv
        blk_lo = first_blk + split_id * PAGES_PER_TILE if SPLIT_K else first_blk
        blk_step = NUM_SPLITS * PAGES_PER_TILE if SPLIT_K else PAGES_PER_TILE
        for blk in range(blk_lo, last_blk + 1, blk_step):
            b_idx = blk + page_in_tile
            b_ok = in_tile & (b_idx <= last_blk)
            pos = b_idx * BLOCK_ROWS + row_in_page
            p_mask = b_ok & (pos >= first_pos) & (pos < seq_len)
            phys = _tl.load(bt_ptr + req_id * sbt_r + b_idx.to(_tl.int64) * sbt_c, mask=b_ok, other=0).to(_tl.int64)
            phys = _tl.maximum(0, _tl.minimum(phys, max_phys))
            row_base = kv_base + phys * sc_p + row_in_page_off
            k_tile = _tl.load(row_base[:, None] + offs_d64[None, :] * sc_d, mask=p_mask[:, None] & d_mask[None, :], other=0.0)
            v_tile = _tl.load(row_base[:, None] + v_off + offs_d64[None, :] * sc_d, mask=p_mask[:, None] & d_mask[None, :], other=0.0)
            m_i, l_i, acc = _sdpa_online_softmax_step(
                q_tile, k_tile, v_tile, p_mask[None, :], qk_scale, m_i, l_i, acc, USE_FP32_DOT,
            )
        out_tile, lse = _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT, True)
        if SPLIT_K:
            _tl.store(mid_acc_ptr + d64 * sma_d + h_idx[:, None] * sma_h + s64 * sma_s + offs_d64[None, :] * sma_k,
                      out_tile, mask=g_mask[:, None] & d_mask[None, :])
            _tl.store(mid_lse_ptr + d64 * sml_d + h_idx * sml_h + s64 * sml_s, lse, mask=g_mask)
        else:
            _tl.store(out_ptr + tok * so_t + h_idx[:, None] * so_h + offs_d64[None, :] * so_d,
                      out_tile.to(out_ptr.dtype.element_ty), mask=g_mask[:, None] & d_mask[None, :])
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_launch_dependents()

    @_triton.jit
    def _history_paged_decode_head_kernel(
        q_ptr, cache_ptr, bt_ptr, req_ptr, begin_ptr, first_ptr, len_ptr, out_ptr,
        sq_t, sq_h, sq_d, sc_p, sc_kv, sc_r, sc_d, sbt_r, sbt_c, so_t, so_h, so_d,
        scale, storage_dim, num_cache_blocks, H_HEADS,
        GQA_GROUP: _tl.constexpr, BLOCK_ROWS: _tl.constexpr, PAGES_PER_TILE: _tl.constexpr,
        BLOCK_N: _tl.constexpr, D: _tl.constexpr, BLOCK_D: _tl.constexpr,
        USE_FP32_DOT: _tl.constexpr, LAUNCH_PDL: _tl.constexpr,
    ):
        pid = _tl.program_id(0)
        d_idx, h = pid // H_HEADS, pid % H_HEADS
        h64, kv64 = h.to(_tl.int64), (h // GQA_GROUP).to(_tl.int64)
        offs_d = _tl.arange(0, BLOCK_D)
        d_mask, offs_d64 = offs_d < D, offs_d.to(_tl.int64)
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_wait()
        req_id = _tl.load(req_ptr + d_idx).to(_tl.int64)
        tok = _tl.load(begin_ptr + d_idx).to(_tl.int64)
        first_pos = _tl.load(first_ptr + d_idx).to(_tl.int32)
        seq_len = _tl.load(len_ptr + d_idx).to(_tl.int32)
        q_vec = _tl.load(q_ptr + tok * sq_t + h64 * sq_h + offs_d64 * sq_d, mask=d_mask, other=0.0).to(_tl.float32)
        m_i, l_i, acc = float('-inf'), 0.0, _tl.zeros((BLOCK_D,), dtype=_tl.float32)
        first_blk, last_blk = first_pos // BLOCK_ROWS, (seq_len - 1) // BLOCK_ROWS
        v_off, max_phys = storage_dim.to(_tl.int64) * sc_d, num_cache_blocks.to(_tl.int64) - 1
        offs_n = _tl.arange(0, BLOCK_N)
        page_in_tile, row_in_page = offs_n // BLOCK_ROWS, offs_n % BLOCK_ROWS
        row_in_page_off, in_tile = row_in_page.to(_tl.int64) * sc_r, page_in_tile < PAGES_PER_TILE
        qk_scale = scale if USE_FP32_DOT else (scale * 1.4426950408889634)
        kv_base = cache_ptr + kv64 * sc_kv
        for blk in range(first_blk, last_blk + 1, PAGES_PER_TILE):
            b_idx = blk + page_in_tile
            b_ok = in_tile & (b_idx <= last_blk)
            pos = b_idx * BLOCK_ROWS + row_in_page
            p_mask = b_ok & (pos >= first_pos) & (pos < seq_len)
            phys = _tl.load(bt_ptr + req_id * sbt_r + b_idx.to(_tl.int64) * sbt_c, mask=b_ok, other=0).to(_tl.int64)
            phys = _tl.maximum(0, _tl.minimum(phys, max_phys))
            row_base = kv_base + phys * sc_p + row_in_page_off
            k_tile = _tl.load(row_base[:, None] + offs_d64[None, :] * sc_d,
                              mask=p_mask[:, None] & d_mask[None, :], other=0.0).to(_tl.float32)
            v_tile = _tl.load(row_base[:, None] + v_off + offs_d64[None, :] * sc_d,
                              mask=p_mask[:, None] & d_mask[None, :], other=0.0).to(_tl.float32)
            m_i, l_i, acc = _sdpa_head_step(q_vec, k_tile, v_tile, p_mask, qk_scale, m_i, l_i, acc, USE_FP32_DOT)
        out_vec, _ = _sdpa_finalize(acc, m_i, l_i, USE_FP32_DOT, False)
        _tl.store(out_ptr + tok * so_t + h64 * so_h + offs_d64 * so_d,
                  out_vec.to(out_ptr.dtype.element_ty), mask=d_mask)
        if LAUNCH_PDL:
            _tl.extra.cuda.gdc_launch_dependents()
