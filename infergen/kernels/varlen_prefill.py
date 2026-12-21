"""Layer 0 variable-length packed prefill kernels (varlen SDPA, KV deposit, causal conv1d)."""
from __future__ import annotations
from typing import Optional
import torch

from infergen.kernels.device import _HAS_TRITON, contig_1d, device_pdl, tl, triton
from infergen.kernels.kv_decode import _as_3d, _launch_causal_2d, _sdpa_fallback
from infergen.kernels.kv_write import _view_kv_3d

if _HAS_TRITON:
    # ------------------------------------------------------------------
    # 1. Variable-length packed KV deposit (dense, ring-windowed, or paged)
    # ------------------------------------------------------------------
    @triton.jit
    def _varlen_kv_deposit_kernel(
        src_ptr, pool_ptr, cu_ptr, slot_ids_ptr, bt_ptr, start_pos_ptr,
        row_width, cap,
        ss_r, ss_t, ss_c,
        sp_0, sp_r, sp_t, sp_c,
        sbt_s, sbt_b,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
        MODE: tl.constexpr,       # 0 = dense, 1 = ring_mod, 2 = paged
        BLOCK_SIZE: tl.constexpr,
        HAS_START_POS: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        seg_id = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_r = tl.program_id(2)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        seg_start = tl.load(cu_ptr + seg_id).to(tl.int32)
        seg_end = tl.load(cu_ptr + seg_id + 1).to(tl.int32)
        seg_len = seg_end - seg_start
        slot = tl.load(slot_ids_ptr + seg_id).to(tl.int64)
        if (slot < 0) | (seg_len <= 0):
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        base_pos = tl.load(start_pos_ptr + seg_id).to(tl.int32) if HAS_START_POS else 0
        start_local = tl.maximum(0, seg_len - cap) if MODE == 1 else 0
        local_pos = start_local + pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = local_pos < seg_len
        if tl.sum(t_mask.to(tl.int32)) == 0:
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        r64 = pid_r.to(tl.int64)
        src_tok64 = (seg_start + local_pos).to(tl.int64)
        abs_pos = base_pos + local_pos
        if MODE == 0:
            dst_row_ptrs = pool_ptr + slot * sp_0 + r64 * sp_r + abs_pos.to(tl.int64) * sp_t
        elif MODE == 1:
            dst_row_ptrs = pool_ptr + slot * sp_0 + r64 * sp_r + (abs_pos % cap).to(tl.int64) * sp_t
        elif not HAS_START_POS:
            l_blk = (start_local + pid_t * BLOCK_T) // BLOCK_SIZE
            phys_blk = tl.load(bt_ptr + slot * sbt_s + l_blk.to(tl.int64) * sbt_b).to(tl.int64)
            in_blk = (local_pos - l_blk * BLOCK_SIZE).to(tl.int64)
            dst_row_ptrs = pool_ptr + phys_blk * sp_0 + r64 * sp_r + in_blk * sp_t
        else:
            l_blk_v = abs_pos // BLOCK_SIZE
            phys_blk_v = tl.load(
                bt_ptr + slot * sbt_s + l_blk_v.to(tl.int64) * sbt_b,
                mask=t_mask, other=0,
            ).to(tl.int64)
            in_blk_v = (abs_pos - l_blk_v * BLOCK_SIZE).to(tl.int64)
            dst_row_ptrs = pool_ptr + phys_blk_v * sp_0 + r64 * sp_r + in_blk_v * sp_t
        for c0 in range(0, row_width, BLOCK_C):
            offs_c = c0 + tl.arange(0, BLOCK_C)
            c_mask = offs_c < row_width
            c64 = offs_c.to(tl.int64)
            val = tl.load(
                src_ptr + r64 * ss_r + src_tok64[:, None] * ss_t + c64[None, :] * ss_c,
                mask=t_mask[:, None] & c_mask[None, :], other=0.0,
            )
            tl.store(
                dst_row_ptrs[:, None] + c64[None, :] * sp_c,
                val, mask=t_mask[:, None] & c_mask[None, :],
            )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    # ------------------------------------------------------------------
    # 2. Variable-length packed causal depthwise conv1d
    # ------------------------------------------------------------------
    @triton.jit
    def _varlen_causal_conv1d_kernel(
        x_ptr, w_ptr, b_ptr, cu_ptr, out_ptr,
        sx_t, sx_c, sw_c, sw_k, so_t, so_c,
        C,
        K_TAPS: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        seg_id = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        seg_start = tl.load(cu_ptr + seg_id).to(tl.int32)
        seg_end = tl.load(cu_ptr + seg_id + 1).to(tl.int32)
        seg_len = seg_end - seg_start
        t0 = pid_t * BLOCK_T
        if t0 >= seg_len:
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < seg_len
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = offs_c < C
        c64 = offs_c.to(tl.int64)
        acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        if HAS_BIAS:
            b_val = tl.load(b_ptr + c64, mask=c_mask, other=0.0).to(tl.float32)
            acc = acc + b_val[None, :]
        for j in tl.static_range(0, K_TAPS):
            off = (K_TAPS - 1) - j
            src_local = offs_t - off
            valid = t_mask & (src_local >= 0)
            src_tok64 = (seg_start + tl.maximum(0, src_local)).to(tl.int64)
            xv = tl.load(
                x_ptr + src_tok64[:, None] * sx_t + c64[None, :] * sx_c,
                mask=valid[:, None] & c_mask[None, :], other=0.0,
            ).to(tl.float32)
            wj = tl.load(w_ptr + c64 * sw_c + j * sw_k, mask=c_mask, other=0.0).to(tl.float32)
            acc = acc + xv * wj[None, :]
        out_tok64 = (seg_start + offs_t).to(tl.int64)
        tl.store(
            out_ptr + out_tok64[:, None] * so_t + c64[None, :] * so_c,
            acc.to(out_ptr.dtype.element_ty),
            mask=t_mask[:, None] & c_mask[None, :],
        )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    # ------------------------------------------------------------------
    # 3. Variable-length packed trailing ring deposit
    # ------------------------------------------------------------------
    @triton.jit
    def _varlen_ring_deposit_kernel(
        src_ptr, ring_ptr, cu_ptr, slot_ids_ptr,
        C,
        ss_t, ss_c,
        sr_s, sr_k, sr_c,
        SPAN: tl.constexpr,
        BLOCK_C: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        seg_id = tl.program_id(0)
        pid_c = tl.program_id(1)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        slot = tl.load(slot_ids_ptr + seg_id).to(tl.int64)
        if slot < 0:
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        seg_start = tl.load(cu_ptr + seg_id).to(tl.int32)
        seg_end = tl.load(cu_ptr + seg_id + 1).to(tl.int32)
        seg_len = seg_end - seg_start
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = offs_c < C
        c64 = offs_c.to(tl.int64)
        ring_base = ring_ptr + slot * sr_s + c64 * sr_c
        for k in tl.static_range(0, SPAN):
            src_local = seg_len - SPAN + k
            valid = src_local >= 0
            src_tok64 = (seg_start + tl.maximum(0, src_local)).to(tl.int64)
            val = tl.load(
                src_ptr + src_tok64 * ss_t + c64 * ss_c,
                mask=c_mask & valid, other=0.0,
            )
            tl.store(ring_base + k * sr_k, val.to(ring_ptr.dtype.element_ty), mask=c_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    # ------------------------------------------------------------------
    # 4. Variable-length packed causal right-shift (zero-padded per segment)
    # ------------------------------------------------------------------
    @triton.jit
    def _varlen_causal_shift_kernel(
        src_ptr, cu_ptr, out_ptr,
        ss_t, ss_c, so_t, so_c,
        C, OFFSET,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        seg_id = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_c = tl.program_id(2)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        seg_start = tl.load(cu_ptr + seg_id).to(tl.int32)
        seg_end = tl.load(cu_ptr + seg_id + 1).to(tl.int32)
        seg_len = seg_end - seg_start
        t0 = pid_t * BLOCK_T
        if t0 >= seg_len:
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return
        offs_t = t0 + tl.arange(0, BLOCK_T)
        t_mask = offs_t < seg_len
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = offs_c < C
        c64 = offs_c.to(tl.int64)
        src_local = offs_t - OFFSET
        valid = t_mask & (src_local >= 0)
        src_tok64 = (seg_start + tl.maximum(0, src_local)).to(tl.int64)
        val = tl.load(
            src_ptr + src_tok64[:, None] * ss_t + c64[None, :] * ss_c,
            mask=valid[:, None] & c_mask[None, :], other=0.0,
        )
        out_tok64 = (seg_start + offs_t).to(tl.int64)
        tl.store(
            out_ptr + out_tok64[:, None] * so_t + c64[None, :] * so_c,
            val, mask=t_mask[:, None] & c_mask[None, :],
        )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


@torch.library.custom_op('infergen::native_varlen_causal_sdpa', mutates_args=())
def _native_varlen_causal_sdpa_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens: torch.Tensor, max_seqlen: int, scale: float, window: int,
) -> torch.Tensor:
    """Variable-length packed causal / sliding-window attention across K segments."""
    orig_shape = q.shape
    h_q, t_tot, d_k = int(orig_shape[-3]), int(orig_shape[-2]), int(orig_shape[-1])
    d_v, h_kv = int(v.shape[-1]), int(k.shape[-3])
    gqa_group, k_segs = h_q // h_kv, int(cu_seqlens.shape[0]) - 1
    out_shape = (*orig_shape[:-1], d_v)
    if k_segs <= 0 or t_tot == 0 or max_seqlen <= 0:
        return q.new_empty(out_shape)
    batch_ok = all(s == 1 for s in orig_shape[:-3]) and all(s == 1 for s in k.shape[:-3])
    if (not _HAS_TRITON or not q.is_cuda or not batch_ok or h_q % h_kv != 0
            or d_k > 256 or d_v > 256
            or q.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or k.dtype != q.dtype or v.dtype != q.dtype):
        cu = cu_seqlens.tolist()
        out = torch.empty(out_shape, dtype=q.dtype, device=q.device)
        for i in range(k_segs):
            s0, s1 = int(cu[i]), int(cu[i + 1])
            if s1 > s0:
                out[..., s0:s1, :].copy_(
                    _sdpa_fallback(q[..., s0:s1, :], k[..., s0:s1, :], v[..., s0:s1, :], scale, window, (gqa_group != 1))
                )
        return out
    return _launch_causal_2d(
        _as_3d(q, h_q, t_tot, d_k), _as_3d(k, h_kv, t_tot, d_k), _as_3d(v, h_kv, t_tot, d_v),
        out_shape, scale, window, h_q, gqa_group, d_k, d_v,
        mode=3, meta_ptr=contig_1d(cu_seqlens), k_segs=k_segs, max_seqlen=max_seqlen,
    )


@_native_varlen_causal_sdpa_op.register_fake
def _native_varlen_causal_sdpa_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    cu_seqlens: torch.Tensor, max_seqlen: int, scale: float, window: int,
) -> torch.Tensor:
    return q.new_empty((*q.shape[:-1], v.shape[-1]))


def native_varlen_kv_deposit(
    src: torch.Tensor,
    pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slot_ids: torch.Tensor,
    faxis: int,
    max_seqlen: int,
    *,
    ring_mod: bool = False,
    block_table: Optional[torch.Tensor] = None,
    block_size: int = 0,
    start_positions: Optional[torch.Tensor] = None,
) -> None:
    """Deposit variable-length packed KV tensor into dense, ring-windowed, or paged pool in 1 launch."""
    k_segs = int(slot_ids.shape[0])
    ax = faxis % src.ndim
    t_tot = int(src.shape[ax])
    if k_segs <= 0 or max_seqlen <= 0 or t_tot <= 0:
        return
    cap = int(pool.shape[ax + 1])
    mode = 2 if (block_table is not None and block_size > 0) else (1 if ring_mod else 0)
    has_sp = start_positions is not None
    if (not _HAS_TRITON or not src.is_cuda or not pool.is_cuda or not pool.is_contiguous()
            or (ax == src.ndim - 1 and src.ndim < 2)
            or (mode == 2 and block_size not in (16, 32, 64))):
        cu, sids = cu_seqlens.tolist(), slot_ids.tolist()
        sps = start_positions.tolist() if has_sp else [0] * k_segs
        for i in range(k_segs):
            sid = int(sids[i])
            if sid < 0:
                continue
            s0, s1, sp = int(cu[i]), int(cu[i + 1]), int(sps[i])
            L = s1 - s0
            if L <= 0:
                continue
            seg = src.narrow(ax, s0, L)
            if mode == 0:
                pool[sid].narrow(ax, sp, L).copy_(seg)
            elif mode == 1:
                take = min(L, cap)
                start_l = L - take
                tail = seg.narrow(ax, start_l, take)
                p0 = (sp + start_l) % cap
                first = min(take, cap - p0)
                pool[sid].narrow(ax, p0, first).copy_(tail.narrow(ax, 0, first))
                if first < take:
                    pool[sid].narrow(ax, 0, take - first).copy_(tail.narrow(ax, first, take - first))
            else:
                pos_cur, src_off = sp, 0
                while src_off < L:
                    lb = pos_cur // block_size
                    in_b = pos_cur % block_size
                    cnt = min(block_size - in_b, L - src_off)
                    pb = int(block_table[sid, lb].item())
                    pool[pb].narrow(ax, in_b, cnt).copy_(seg.narrow(ax, src_off, cnt))
                    pos_cur += cnt
                    src_off += cnt
        return

    src_3d, pool_4d, n_rows, width, cap = _view_kv_3d(src, pool, ax, t_tot, has_pool_dim=True)
    cu_c, slot_c = contig_1d(cu_seqlens), contig_1d(slot_ids)
    bt_c = block_table if (mode == 2) else slot_c
    sp_c = contig_1d(start_positions) if has_sp else cu_c
    sbt_s, sbt_b = (bt_c.stride(0), bt_c.stride(1)) if mode == 2 else (0, 0)
    block_t = block_size if mode == 2 else 32
    block_c = min(128, max(16, triton.next_power_of_2(width)))
    max_work = min(max_seqlen, cap) if mode == 1 else max_seqlen
    use_pdl, pdl_kw = device_pdl(pool.device)
    _varlen_kv_deposit_kernel[(k_segs, triton.cdiv(max_work, block_t), n_rows)](
        src_3d, pool_4d, cu_c, slot_c, bt_c, sp_c,
        width, cap,
        src_3d.stride(0), src_3d.stride(1), src_3d.stride(2),
        pool_4d.stride(0), pool_4d.stride(1), pool_4d.stride(2), pool_4d.stride(3),
        sbt_s, sbt_b,
        BLOCK_T=block_t, BLOCK_C=block_c, MODE=mode, BLOCK_SIZE=max(1, block_size),
        HAS_START_POS=has_sp, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )


def native_varlen_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """Single-launch variable-length causal depthwise conv1d over packed x: (T_tot, C)."""
    t_tot, C = int(x.shape[0]), int(x.shape[1])
    k_taps = int(weight.shape[1])
    k_segs = int(cu_seqlens.shape[0]) - 1
    if k_segs <= 0 or t_tot == 0 or max_seqlen <= 0:
        return x.new_empty(x.shape)
    if (not _HAS_TRITON or not x.is_cuda or k_taps < 1 or k_taps > 16
            or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        cu = cu_seqlens.tolist()
        w_ord = weight.unsqueeze(1).contiguous()
        out = torch.empty_like(x)
        for i in range(k_segs):
            s0, s1 = int(cu[i]), int(cu[i + 1])
            seg = x[s0:s1].transpose(0, 1).unsqueeze(0)
            if k_taps > 1:
                seg = torch.nn.functional.pad(seg, (k_taps - 1, 0))
            out[s0:s1].copy_(torch.nn.functional.conv1d(seg, w_ord, bias, groups=C).squeeze(0).transpose(0, 1))
        return out
    out = torch.empty((t_tot, C), dtype=x.dtype, device=x.device)
    has_b = bias is not None
    b_c = (bias if bias.is_contiguous() else bias.contiguous()) if has_b else weight
    cu_c = contig_1d(cu_seqlens)
    block_t = 32
    block_c = min(128, max(16, triton.next_power_of_2(C)))
    use_pdl, pdl_kw = device_pdl(x.device)
    _varlen_causal_conv1d_kernel[(k_segs, triton.cdiv(max_seqlen, block_t), triton.cdiv(C, block_c))](
        x, weight, b_c, cu_c, out,
        x.stride(0), x.stride(1), weight.stride(0), weight.stride(1), out.stride(0), out.stride(1),
        C, K_TAPS=k_taps, BLOCK_T=block_t, BLOCK_C=block_c, HAS_BIAS=has_b,
        LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out


def native_varlen_ring_deposit(
    src: torch.Tensor,
    ring_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    slot_ids: torch.Tensor,
    span: int,
) -> None:
    """Single-launch deposit of trailing span rows (zero-padded if L < span) for K packed segments."""
    k_segs, C = int(slot_ids.shape[0]), int(src.shape[1])
    if k_segs <= 0 or C <= 0 or span <= 0:
        return
    if not _HAS_TRITON or not src.is_cuda or not ring_pool.is_cuda or span > 16:
        cu, sids = cu_seqlens.tolist(), slot_ids.tolist()
        for i in range(k_segs):
            sid = int(sids[i])
            if sid < 0:
                continue
            s0, s1 = int(cu[i]), int(cu[i + 1])
            L = s1 - s0
            dst = ring_pool[sid]
            if L < span:
                dst[:span - L].zero_()
                if L > 0:
                    dst[span - L:].copy_(src[s0:s1])
            else:
                dst.copy_(src[s1 - span:s1])
        return
    cu_c, slot_c = contig_1d(cu_seqlens), contig_1d(slot_ids)
    block_c = min(256, max(16, triton.next_power_of_2(C)))
    use_pdl, pdl_kw = device_pdl(ring_pool.device)
    _varlen_ring_deposit_kernel[(k_segs, triton.cdiv(C, block_c))](
        src, ring_pool, cu_c, slot_c, C,
        src.stride(0), src.stride(1),
        ring_pool.stride(0), ring_pool.stride(1), ring_pool.stride(2),
        SPAN=int(span), BLOCK_C=block_c, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )


def native_varlen_causal_shift(
    src: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    offset: int,
    b_axis: int,
) -> torch.Tensor:
    """Single-launch zero-padded variable-length causal right-shift along b_axis."""
    ax = b_axis % src.ndim
    k_segs, t_tot = int(cu_seqlens.shape[0]) - 1, int(src.shape[ax])
    if offset <= 0 or k_segs <= 0 or t_tot == 0 or max_seqlen <= 0:
        return src
    out = torch.empty_like(src)
    if (_HAS_TRITON and src.is_cuda and src.ndim >= 2
            and ax in (src.ndim - 2, src.ndim - 1)
            and all(src.shape[i] == 1 for i in range(src.ndim - 2))):
        if ax == src.ndim - 2:
            C = int(src.shape[-1])
            s2, o2 = src.view(t_tot, C), out.view(t_tot, C)
        else:
            C = int(src.shape[-2])
            s2, o2 = src.view(C, t_tot).transpose(0, 1), out.view(C, t_tot).transpose(0, 1)
        cu_c = contig_1d(cu_seqlens)
        block_t, block_c = 32, min(128, max(16, triton.next_power_of_2(C)))
        use_pdl, pdl_kw = device_pdl(src.device)
        _varlen_causal_shift_kernel[(k_segs, triton.cdiv(max_seqlen, block_t), triton.cdiv(C, block_c))](
            s2, cu_c, o2,
            s2.stride(0), s2.stride(1), o2.stride(0), o2.stride(1),
            C, int(offset), BLOCK_T=block_t, BLOCK_C=block_c,
            LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
        )
        return out
    cu = cu_seqlens.tolist()
    for i in range(k_segs):
        s0, s1 = int(cu[i]), int(cu[i + 1])
        L = s1 - s0
        pad = min(offset, L)
        out.narrow(ax, s0, pad).zero_()
        if L > offset:
            out.narrow(ax, s0 + offset, L - offset).copy_(src.narrow(ax, s0, L - offset))
    return out


def native_varlen_causal_sdpa(q, k, v, cu_seqlens, max_seqlen, *, scale, window=0):
    return torch.ops.infergen.native_varlen_causal_sdpa(q, k, v, cu_seqlens, int(max_seqlen), float(scale), int(window))
