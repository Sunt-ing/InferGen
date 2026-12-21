"""Batched KV, source-row, and packed prefill runtime helpers."""
from __future__ import annotations

import math

import torch

import infergen.kernels.custom_ops  # noqa: F401 - register infergen custom ops
from infergen.compiler.program import _fast_op, _replay_layout, _replay_layout_axis
from infergen.compiler.program.banks import _apply_taps, _get_ordered_conv_weights


def _unwrap_program(program):
    return getattr(program, 'program', program)


def _has_batched_kv_write_op():
    ns = getattr(torch.ops, 'infergen', None)
    return ns is not None and hasattr(ns, 'native_batched_kv_write')


def _has_batched_kv_decode_op():
    ns = getattr(torch.ops, 'infergen', None)
    return ns is not None and hasattr(ns, 'native_batched_kv_decode')


def _fallback_batched_kv_write(rows, pool, slot_ids, pos_vec, axis):
    ax = axis % rows.ndim
    b_size = int(slot_ids.shape[0])
    s_rows = int(rows.shape[ax]) // b_size if b_size > 0 else 1
    s_list = slot_ids.tolist()
    p_list = pos_vec.tolist()
    for b in range(b_size):
        sid = s_list[b]
        if sid >= 0:
            pool[sid].narrow(ax, p_list[b] * s_rows, s_rows).copy_(rows.narrow(ax, b * s_rows, s_rows))


def _batched_lag1_gather(pool, slot_ids, pos_vec, f_ax):
    """Static-shape, CUDA-graph-safe lag-1 gather across B sequence slots."""
    safe_s = slot_ids.clamp_min(0)
    lag_p = (pos_vec - 1).clamp_min(0)
    idx = [slice(None)] * pool.ndim
    idx[0] = safe_s
    idx[1 + f_ax] = lag_p
    out = pool[tuple(idx)]
    return out if f_ax == 0 else out.movedim(0, f_ax)


def _batched_scan_step(x, pool, slot_ids, s_axis, out_dtype, fold):
    """Vectorized, static-shape, CUDA-graph-safe associative scan step across B slots."""
    if isinstance(fold, bool):
        fold = 'prod' if fold else 'sum'
    safe_slots, valid = _safe_ring_slots(slot_ids, pool)
    cur = pool.index_select(0, safe_slots).select(1 + s_axis, 0).movedim(0, s_axis)
    x_cast = x.to(out_dtype).to(pool.dtype)
    if fold == 'prod':
        nxt = cur * x_cast
    elif fold == 'logsumexp':
        nxt = torch.logaddexp(cur, x_cast)
    elif fold == 'max':
        nxt = torch.maximum(cur, x_cast)
    elif fold == 'min':
        nxt = torch.minimum(cur, x_cast)
    else:
        nxt = cur + x_cast
    nxt_slot = nxt.movedim(s_axis, 0).unsqueeze(1 + s_axis)
    valid_v = valid.view(slot_ids.shape[0], *([1] * (nxt_slot.ndim - 1)))
    cur_slot = pool.index_select(0, safe_slots)
    pool.index_copy_(0, safe_slots, torch.where(valid_v, nxt_slot, cur_slot))
    return nxt.to(out_dtype)


def _batched_recurrence_step(body, extra, f_args, f_axes, pools, slot_ids, out_axis, b_size, out_idx=-1):
    """Static-shape, CUDA-graph-safe recurrence step across B slots (uses trailing scratch slot)."""
    dummy = pools[0].shape[0] - 1
    valid = slot_ids >= 0
    safe_slots = slot_ids.clamp_min(0) + (~valid).to(torch.int64) * dummy
    outs = []
    for b in range(b_size):
        s_idx = safe_slots[b:b + 1]
        st_in = [p.index_select(0, s_idx).squeeze(0) for p in pools]
        f_b = [fa.select(ax, b) for fa, ax in zip(f_args, f_axes)]
        res = body(*st_in, *f_b, *extra)
        for k_i, p in enumerate(pools):
            p.index_copy_(0, s_idx, res[k_i].unsqueeze(0))
        outs.append(res[out_idx].unsqueeze(out_axis))
    return torch.cat(outs, dim=out_axis)


def _run_per_slot_history(slot_ids, seq_lens, b_size, out_axis, eval_slot, eval_dummy):
    s_list, l_list = slot_ids.tolist(), seq_lens.tolist()
    pieces, ref_out = [], None
    for b in range(b_size):
        sid = s_list[b]
        if sid < 0:
            pieces.append(None)
            continue
        res = eval_slot(b, sid, l_list[b])
        if ref_out is None:
            ref_out = res
        pieces.append(res)
    if ref_out is None:
        ref_out = eval_dummy()
        return torch.zeros(
            [b_size if i == out_axis else s for i, s in enumerate(ref_out.shape)],
            dtype=ref_out.dtype, device=ref_out.device,
        )
    zero_piece = torch.zeros_like(ref_out)
    return torch.cat([zero_piece if p is None else p for p in pieces], dim=out_axis)


def _make_fallback_batched_decode_kernel(sub):
    static_kern = sub._get_fast_static_decode_kernel()
    if static_kern is None:
        return None
    frontier_axes, frontier_newest, out_axis = sub.frontier_axes, sub._frontier_newest, sub.output_axis

    def _fallback_batched(*args):
        n_f = len(frontier_axes)
        f_args = args[:n_f]
        k_pool, v_pool, slot_ids, seq_lens, b_size = args[n_f:]

        def _eval(b, sid, slen):
            pos_t = torch.tensor([slen - 1], dtype=torch.int64, device=slot_ids.device)
            call_f = [fa.narrow(ax, b, 1) if is_new else fa[sid] for fa, ax, is_new in zip(f_args, frontier_axes, frontier_newest)]
            return static_kern(*call_f, k_pool[sid], v_pool[sid], pos_t)

        def _dummy():
            pos_t = torch.zeros(1, dtype=torch.int64, device=slot_ids.device)
            call_f = [fa.narrow(ax, 0, 1) if is_new else fa[0] for fa, ax, is_new in zip(f_args, frontier_axes, frontier_newest)]
            return static_kern(*call_f, k_pool[0], v_pool[0], pos_t)

        return _run_per_slot_history(slot_ids, seq_lens, b_size, out_axis, _eval, _dummy)

    return _fallback_batched


def _get_batched_history_kernel(sub):
    if _has_batched_kv_decode_op() and hasattr(sub, '_get_fast_batched_decode_kernel'):
        return sub._get_fast_batched_decode_kernel()
    return _make_fallback_batched_decode_kernel(sub)


def _read_kv_slice(pool, sid, ax, start, kept, mode, block_table, block_size):
    if mode == 'paged':
        bs = int(block_size)
        bt_row = block_table[sid]
        chunks, pos, rem = [], start, kept
        while rem > 0:
            lb, in_b = pos // bs, pos % bs
            cnt = min(bs - in_b, rem)
            pb = int(bt_row[lb].item())
            chunks.append(pool[pb].narrow(ax, in_b, cnt))
            pos += cnt
            rem -= cnt
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=ax)
    slot_t = pool[sid]
    cap = int(slot_t.shape[ax])
    if mode == 'ring' or start + kept > cap:
        p0 = start % cap
        first = min(kept, cap - p0)
        if first == kept:
            return slot_t.narrow(ax, p0, kept)
        return torch.cat((slot_t.narrow(ax, p0, first), slot_t.narrow(ax, 0, kept - first)), dim=ax)
    return slot_t.narrow(ax, start, kept)


def _batched_generic_history_step(
    fast_k, sub, sub_band, frontier_axes, frontier_modes, out_axis, f_args, slot_ids, kv_lens, b_size,
    block_table=None, block_size=0,
):
    """Generic per-slot fallback for multi-frontier / subpositions>1 / uncompiled history contractions."""
    s_rows = int(getattr(sub, 'subpositions', 1)) if sub is not None else 1

    def _eval(b, sid, cur_len):
        kept = min(sub_band, cur_len) if sub_band is not None else cur_len
        start = cur_len - kept
        call_args = [
            fa.narrow(ax, b * s_rows, s_rows)
            if mode == 'newest'
            else _read_kv_slice(fa, sid, ax, start * s_rows, kept * s_rows, mode, block_table, block_size)
            for fa, ax, mode in zip(f_args, frontier_axes, frontier_modes)
        ]
        if fast_k is not None:
            return fast_k(*call_args, kept, 1)
        ops = dict(zip(sub._frontier_names, call_args))
        res, _ = sub.step({'length': cur_len - 1}, ops, allow_unverified_numerics=True)
        return res.unsqueeze(out_axis)

    def _dummy():
        call_args = [
            fa.narrow(ax, 0, s_rows) if mode == 'newest' else fa[0].narrow(ax, 0, s_rows)
            for fa, ax, mode in zip(f_args, frontier_axes, frontier_modes)
        ]
        if fast_k is not None:
            return fast_k(*call_args, 1, 1)
        ops = dict(zip(sub._frontier_names, call_args))
        res, _ = sub.step({'length': 0}, ops, allow_unverified_numerics=True)
        return res.unsqueeze(out_axis)

    return _run_per_slot_history(slot_ids, kv_lens, b_size, out_axis, _eval, _dummy)


def _safe_ring_slots(slot_ids, ring_pool):
    """Map inactive slots (< 0) to the trailing scratch slot (ring_pool.shape[0] - 1)."""
    dummy = ring_pool.shape[0] - 1
    valid = slot_ids >= 0
    return slot_ids.clamp_min(0) + (~valid).to(torch.int64) * dummy, valid


def _batched_source_row_read(base_val, ring_pool, slot_ids, detail, b_axis, span):
    """Vectorized, static-shape, CUDA-graph-safe source_row read for bucket B.

    base_val: (..., B, ...) where dim b_axis has length B.
    ring_pool: (max_slots + 1, ..., span, ...) where dim b_axis + 1 has length span.
    slot_ids: (B,) int64 (< 0 marks inactive padded slots).
    """
    offsets = detail.get('offsets')
    max_off = max(offsets) if offsets else detail['offset']
    if not offsets:
        if max_off == 0:
            row = base_val
        else:
            safe_slots, _ = _safe_ring_slots(slot_ids, ring_pool)
            slice_t = ring_pool.select(b_axis + 1, span - max_off)
            row = slice_t.index_select(0, safe_slots).movedim(0, b_axis)
        return _replay_layout(row, detail['layout'])[0] if detail.get('layout') else row

    # Causal depthwise convolution over bounded ring + current row (vectorized across B).
    safe_slots, _ = _safe_ring_slots(slot_ids, ring_pool)
    cur = base_val.movedim(b_axis, 0).unsqueeze(b_axis + 1)
    if max_off == 0:
        window = cur
    else:
        past = ring_pool.narrow(b_axis + 1, span - max_off, max_off).index_select(0, safe_slots)
        window = torch.cat((past, cur), dim=b_axis + 1)

    layout = detail.get('layout')
    channel_axis = detail['channel_axis']
    out_t_axis = _replay_layout_axis(base_val.ndim, layout, b_axis)
    if out_t_axis is None or out_t_axis == channel_axis:
        raise RuntimeError('Batched tapped source_row lost the stream or channel axis')
    if detail.get('conv_general'):
        from infergen.compiler.program.banks import _get_general_conv_weights
        full_win, _ = _replay_layout(window, layout, (b_axis,), axis_offset=1) if layout else (window, (b_axis,))
        w_3d, b_vec = _get_general_conv_weights(detail, full_win.dtype, full_win.device)
        moved = full_win.movedim((channel_axis + 1, out_t_axis + 1), (-2, -1))
        lead = moved.shape[:-2]
        conv_in = moved.reshape(-1, int(moved.shape[-2]), int(moved.shape[-1])).contiguous()
        conv_out = torch.nn.functional.conv1d(conv_in, w_3d, b_vec, dilation=detail['dilation'], groups=detail['groups'])
        return conv_out.reshape(*lead, int(w_3d.shape[0])).movedim(-1, channel_axis + 1).movedim(0, out_t_axis)

    channels = detail['weights'].shape[0]
    k_taps = len(offsets)
    contiguous_taps = (max_off == k_taps - 1 and len(set(offsets)) == k_taps)

    w_mat, b_vec, tap_idx = _get_ordered_conv_weights(detail, base_val.dtype, base_val.device, contiguous_taps=contiguous_taps)
    out_rank = _replay_layout(window[:1], layout, (b_axis,), axis_offset=1)[0].ndim - 1 if layout else base_val.ndim
    w_shape = [1] * (out_rank + 1)
    w_shape[channel_axis + 1], w_shape[out_t_axis + 1] = channels, k_taps
    w_b = (w_mat.transpose(0, 1) if out_t_axis < channel_axis else w_mat).reshape(w_shape)
    b_b = None
    if b_vec is not None:
        b_shape = [1] * out_rank
        b_shape[channel_axis + 1 - int(channel_axis > out_t_axis)] = channels
        b_b = b_vec.reshape(b_shape)
    if tap_idx is not None:
        window = window.index_select(b_axis + 1, tap_idx)
    full_win, _ = _replay_layout(window, layout, (b_axis,), axis_offset=1) if layout else (window, (b_axis,))
    total = (full_win * w_b).sum(dim=out_t_axis + 1)
    if b_b is not None:
        total = total + b_b
    return total.movedim(0, out_t_axis)


def _batched_ring_update_inplace(base_val, ring_pool, slot_ids, b_axis, span):
    """Update per-slot ring buffers in-place for active slots (slot_ids >= 0)."""
    safe_slots, valid = _safe_ring_slots(slot_ids, ring_pool)
    cur_row = base_val.movedim(b_axis, 0).unsqueeze(b_axis + 1)
    if span > 1:
        cur_rings = ring_pool.index_select(0, safe_slots)
        new_rings = torch.cat((cur_rings.narrow(b_axis + 1, 1, span - 1), cur_row), dim=b_axis + 1)
    else:
        new_rings = cur_row
    valid_view = valid.view(slot_ids.shape[0], *([1] * (new_rings.ndim - 1)))
    if span > 1:
        new_rings.masked_fill_(~valid_view, 0)
    else:
        new_rings = torch.where(valid_view, cur_row, 0)
    ring_pool.index_copy_(0, safe_slots, new_rings)


def _batched_source_bound_read(src_v, pos_vec, axis, offset, limit, layout=None):
    """Gather rows from a static source-bound table at per-sequence positions."""
    idx = pos_vec + offset if offset != 0 else pos_vec
    gathered = src_v.index_select(axis, idx.clamp(0, limit - 1))
    if offset != 0:
        valid = (idx >= 0) & (idx < limit)
        mask_shape = [1] * gathered.ndim
        mask_shape[axis] = -1
        gathered.masked_fill_(~valid.view(mask_shape), 0)
    return _replay_layout(gathered, layout)[0] if layout else gathered


def _collect_ring_fills(program):
    """Map each ring base_name -> fill tensor (or None). Returns None on conflicting fills."""
    region = program.region
    fills = {}
    for kind, _node, _sub, detail in program.schedule:
        if kind != 'source_row' or not isinstance(detail, dict):
            continue
        src = detail['source']
        if region.source_bound(src):
            continue
        bname = src.name
        fill = detail.get('fill')
        if bname not in fills:
            fills[bname] = fill
        else:
            prev = fills[bname]
            if prev is None and fill is None:
                continue
            if (prev is None) != (fill is None):
                return None
            if prev.shape != fill.shape or prev.dtype != fill.dtype or not torch.equal(prev, fill):
                return None
    return fills


def _write_ring_slice(dst_slot, src, faxis, start, cap):
    kept = int(src.shape[faxis])
    take = min(kept, cap)
    if take < kept:
        src = src.narrow(faxis, kept - take, take)
        start += kept - take
    p0 = start % cap
    first = min(take, cap - p0)
    dst_slot.narrow(faxis, p0, first).copy_(src.narrow(faxis, 0, first))
    if first < take:
        dst_slot.narrow(faxis, 0, take - first).copy_(src.narrow(faxis, first, take - first))


def _packed_source_row_prefill(base_val, seg_starts, seg_lens, detail, b_axis):
    """Evaluate causal shifted or depthwise-conv1d source_row over packed prompt segments."""
    offsets = detail.get('offsets')
    max_off = max(offsets) if offsets else detail['offset']
    layout = detail.get('layout')
    fill = detail.get('fill')
    k_segs = len(seg_lens)
    equal_len = (k_segs > 1 and len(set(seg_lens)) == 1)

    if not offsets:
        if max_off == 0:
            return _replay_layout(base_val, layout)[0] if layout else base_val
        if equal_len:
            seg_l = seg_lens[0]
            seg_k = base_val.unflatten(b_axis, (k_segs, seg_l))
            t_dim = b_axis + 1
            pad_len = min(max_off, seg_l)
            pad_shape = list(seg_k.shape)
            pad_shape[t_dim] = pad_len
            if fill is not None:
                f_t = fill.to(device=base_val.device, dtype=base_val.dtype).unsqueeze(b_axis)
                pad_t = f_t.expand(pad_shape)
            else:
                pad_t = torch.zeros(pad_shape, dtype=base_val.dtype, device=base_val.device)
            if seg_l <= max_off:
                shifted = pad_t.flatten(b_axis, t_dim)
            else:
                shifted = torch.cat((pad_t, seg_k.narrow(t_dim, 0, seg_l - max_off)), dim=t_dim).flatten(b_axis, t_dim)
            return _replay_layout(shifted, layout)[0] if layout else shifted
        parts = []
        f_t = fill.to(device=base_val.device, dtype=base_val.dtype) if fill is not None else None
        for s_i, L_i in zip(seg_starts, seg_lens):
            pad_len = min(max_off, L_i)
            pad_shape = [pad_len if i == b_axis else s for i, s in enumerate(base_val.shape)]
            pad_t = f_t.expand(pad_shape) if f_t is not None else torch.zeros(
                pad_shape, dtype=base_val.dtype, device=base_val.device,
            )
            if L_i <= max_off:
                parts.append(pad_t)
            else:
                parts.append(torch.cat((pad_t, base_val.narrow(b_axis, s_i, L_i - max_off)), dim=b_axis))
        shifted = parts[0] if len(parts) == 1 else torch.cat(parts, dim=b_axis)
        return _replay_layout(shifted, layout)[0] if layout else shifted

    # Depthwise causal convolution over packed segments.
    channels = detail['weights'].shape[0]
    channel_axis = detail['channel_axis']
    k_taps = len(offsets)
    contiguous_taps = (max_off == k_taps - 1 and len(set(offsets)) == k_taps)
    out_t_axis = _replay_layout_axis(base_val.ndim, layout, b_axis)
    if out_t_axis is None or out_t_axis == channel_axis:
        raise RuntimeError('Packed tapped source_row lost the stream or channel axis')

    full_in = _replay_layout(base_val, layout, (b_axis,))[0] if layout else base_val
    if contiguous_taps and fill is None and not detail.get('conv_general'):
        w_mat, b_vec, _ = _get_ordered_conv_weights(detail, full_in.dtype, full_in.device, contiguous_taps=True)
        w_ord = w_mat.unsqueeze(1)
        moved = full_in.movedim((channel_axis, out_t_axis), (-2, -1))
        lead = moved.shape[:-2]
        lead_n = math.prod(lead) if lead else 1
        if equal_len:
            seg_l = seg_lens[0]
            conv_in = moved.reshape(lead_n, channels, k_segs, seg_l).permute(0, 2, 1, 3).reshape(lead_n * k_segs, channels, seg_l)
            padded = torch.nn.functional.pad(conv_in, (max_off, 0)) if max_off > 0 else conv_in
            conv_out = torch.nn.functional.conv1d(padded, w_ord, b_vec, groups=channels)
            out_m = conv_out.reshape(lead_n, k_segs, channels, seg_l).permute(0, 2, 1, 3).reshape(*lead, channels, k_segs * seg_l)
            return out_m.movedim((-2, -1), (channel_axis, out_t_axis))
        seg_outs = []
        for s_i, L_i in zip(seg_starts, seg_lens):
            seg_in = moved.narrow(-1, s_i, L_i).reshape(lead_n, channels, L_i)
            padded = torch.nn.functional.pad(seg_in, (max_off, 0)) if max_off > 0 else seg_in
            seg_outs.append(torch.nn.functional.conv1d(padded, w_ord, b_vec, groups=channels))
        cat_out = seg_outs[0] if len(seg_outs) == 1 else torch.cat(seg_outs, dim=-1)
        return cat_out.reshape(*lead, channels, full_in.shape[out_t_axis]).movedim((-2, -1), (channel_axis, out_t_axis))

    # General fallback for dilated taps or non-zero fill.
    seg_outs = []
    f_t = fill.to(device=base_val.device, dtype=base_val.dtype) if fill is not None else None
    for s_i, L_i in zip(seg_starts, seg_lens):
        seg = base_val.narrow(b_axis, s_i, L_i)
        if max_off > 0:
            pad_shape = [max_off if i == b_axis else s for i, s in enumerate(seg.shape)]
            pad_t = f_t.expand(pad_shape) if f_t is not None else torch.zeros(
                pad_shape, dtype=seg.dtype, device=seg.device,
            )
            padded = torch.cat((pad_t, seg), dim=b_axis)
        else:
            padded = seg
        seg_outs.append(_apply_taps(detail, lambda off: padded.narrow(b_axis, max_off - off, L_i), (b_axis,)))
    return seg_outs[0] if len(seg_outs) == 1 else torch.cat(seg_outs, dim=out_t_axis)


def _packed_ring_deposit(base_val, ring_pool, seg_starts, seg_lens, slot_ids_list, slot_ids_t, b_axis, span, fill):
    """Deposit the trailing min(L_i, span) rows of each packed segment into ring_pool[slot_i]."""
    k_segs = len(seg_lens)
    if k_segs > 1 and len(set(seg_lens)) == 1 and seg_lens[0] >= span:
        seg_l = seg_lens[0]
        tail_k = base_val.unflatten(b_axis, (k_segs, seg_l)).narrow(b_axis + 1, seg_l - span, span).movedim(b_axis, 0)
        ring_pool.index_copy_(0, slot_ids_t, tail_k)
        return
    f_t = fill.to(device=ring_pool.device, dtype=ring_pool.dtype) if fill is not None else None
    for s_i, L_i, slot_i in zip(seg_starts, seg_lens, slot_ids_list):
        dst = ring_pool[slot_i]
        if L_i < span:
            need = span - L_i
            pad_view = dst.narrow(b_axis, 0, need)
            if f_t is not None:
                pad_view.copy_(f_t.expand_as(pad_view))
            else:
                pad_view.zero_()
            dst.narrow(b_axis, need, L_i).copy_(base_val.narrow(b_axis, s_i, L_i))
        else:
            dst.copy_(base_val.narrow(b_axis, s_i + L_i - span, span))


def _packed_gd_prefill(sub, src_v, seg_starts, seg_lens, slot_ids_list, slot_ids_t, gd_pool_tuple):
    """Evaluate gated_delta / mixer prefill over packed prompt segments and store final states."""
    k_segs = len(seg_lens)
    if (k_segs > 1 and len(set(seg_lens)) == 1
            and src_v.ndim == 3 and src_v.shape[0] == 1 and src_v.shape[1] == k_segs * seg_lens[0]):
        seg_l = seg_lens[0]
        src_k = src_v.reshape(k_segs, seg_l, src_v.shape[2])
        init_k = tuple(t.expand(k_segs, *t.shape[1:]).contiguous() for t in sub.initialize())
        y_k, final_st = sub.step_chunk(init_k, src_k)
        for pool, st in zip(gd_pool_tuple, final_st):
            pool.index_copy_(0, slot_ids_t, st)
        return y_k.reshape(1, k_segs * seg_l, y_k.shape[2])
    outs = []
    for s_i, L_i, slot_i in zip(seg_starts, seg_lens, slot_ids_list):
        seg_in = src_v.narrow(1, s_i, L_i)
        y_i, st_i = sub.step_chunk(sub.initialize(), seg_in)
        for pool, st in zip(gd_pool_tuple, st_i):
            pool[slot_i].copy_(st[0])
        outs.append(y_i)
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)


def _batch_fast_op(op_name, target, has_kwargs, kwarg_keys=()):
    if op_name == 'aten.view.default' and not has_kwargs:
        return torch.reshape
    return _fast_op(op_name, target, has_kwargs, kwarg_keys)


