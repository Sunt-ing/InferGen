"""Packed & single-slot suffix-prefill codegen for cached paged KV and COW-restored states."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F
from torch.fx import Node

from infergen.compiler.program import (
    CodeBuilder,
    CodegenAbort,
    Program,
    _peephole_fusions,
    _replay_layout,
    _replay_layout_axis,
    classify_frontier_retention,
    collect_ring_specs,
    compute_window_limits,
    emit_source_bound_batched_read,
    format_tuple_expr,
    history_demand_ok,
    stream_axis,
    validate_gated_delta_init,
    validate_scan_shape,
)
from infergen.compiler.program.banks import _apply_taps, _get_ordered_conv_weights
from infergen.kernels.kv_decode import native_causal_chunk_sdpa
from infergen.kernels.varlen_prefill import native_varlen_kv_deposit
from infergen.runtime.batch.helpers import (
    _batch_fast_op,
    _batched_source_bound_read,
    _collect_ring_fills,
    _unwrap_program,
    _write_ring_slice,
)
from infergen.runtime.batch.varlen_helpers import _detect_equal_len_sdpa


@dataclass(frozen=True)
class _SuffixBatchContext:
    seg_starts: list[int]
    seg_lens: list[int]
    cu_seqlens: torch.Tensor
    max_seg_len: int
    start_positions: list[int]
    start_pos_t: torch.Tensor
    slot_ids_list: list[int]
    slot_ids_t: torch.Tensor
    bt_gpu: torch.Tensor | None
    pblks_by_seg: list[torch.Tensor] | None
    pblks_2d: torch.Tensor | None
    bt_cpu_rows: list[list[int]] | None
    block_size: int


@dataclass(frozen=True)
class _SuffixHistorySpec:
    fast_k: Any
    frontier_axes: tuple[int, ...]
    frontier_newest: tuple[bool, ...]
    out_axis: int
    direct_sdpa_spec: Any
    kv_modes: tuple[str, ...]
    sub_band: int | None


def _suffix_kv_deposit(
    fv: torch.Tensor,
    kv_pool: torch.Tensor,
    faxis: int,
    kv_mode: str,
    batch: _SuffixBatchContext,
) -> None:
    if fv.is_cuda and kv_pool.is_cuda:
        native_varlen_kv_deposit(
            fv, kv_pool, batch.cu_seqlens, batch.slot_ids_t, faxis, batch.max_seg_len,
            ring_mod=(kv_mode == 'ring'),
            block_table=(batch.bt_gpu if kv_mode == 'paged' else None),
            block_size=(batch.block_size if kv_mode == 'paged' else 0),
            start_positions=batch.start_pos_t,
        )
        return
    block_size = batch.block_size
    for idx, (s_i, seg_l, start_p, sid) in enumerate(
        zip(batch.seg_starts, batch.seg_lens, batch.start_positions, batch.slot_ids_list)
    ):
        seg = fv if (len(batch.seg_lens) == 1 and s_i == 0) else fv.narrow(faxis, s_i, seg_l)
        if kv_mode == 'dense':
            kv_pool[sid].narrow(faxis, start_p, seg_l).copy_(seg)
            continue
        if kv_mode == 'ring':
            _write_ring_slice(kv_pool[sid], seg, faxis, start_p, int(kv_pool.shape[faxis + 1]))
            continue
        bt_row = batch.bt_cpu_rows[idx]
        pos_cur = start_p
        src_off = 0
        while src_off < seg_l:
            lb = pos_cur // block_size
            in_b = pos_cur % block_size
            cnt = min(block_size - in_b, seg_l - src_off)
            kv_pool[bt_row[lb]].narrow(faxis, in_b, cnt).copy_(seg.narrow(faxis, src_off, cnt))
            pos_cur += cnt
            src_off += cnt


def _gather_kv_range(
    kv_pool: torch.Tensor,
    cur_fv: torch.Tensor,
    s_i: int,
    seg_l: int,
    start_p: int,
    sid: int,
    lo: int,
    total_len: int,
    faxis: int,
    kv_mode: str,
    pblks_full: torch.Tensor | None,
    block_size: int,
) -> torch.Tensor:
    kept = total_len - lo
    if kv_mode == 'dense':
        return kv_pool[sid].narrow(faxis, lo, kept)
    if kv_mode == 'ring':
        cur_off = max(0, lo - start_p)
        cur_cnt = total_len - max(lo, start_p)
        cur_slice = cur_fv.narrow(faxis, s_i + cur_off, cur_cnt)
        if lo >= start_p:
            return cur_slice
        cap = int(kv_pool.shape[faxis + 1])
        idx = torch.arange(lo, start_p, dtype=torch.int64, device=kv_pool.device) % cap
        return torch.cat((kv_pool[sid].index_select(faxis, idx), cur_slice), dim=faxis)
    fb = lo // block_size
    lb = (total_len - 1) // block_size
    gathered = kv_pool.index_select(0, pblks_full[fb:lb + 1]).movedim(0, faxis).flatten(faxis, faxis + 1)
    return gathered.narrow(faxis, lo - fb * block_size, kept)


def _eval_batched_equal_suffix_sdpa(
    fq: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    pblks_2d: torch.Tensor,
    k_segs: int,
    seg_l: int,
    start_p: int,
    sc: float,
    cast_dt: Any,
    k_trans: bool,
    out_hdims: Any,
    block_size: int,
) -> torch.Tensor:
    total_len = start_p + seg_l
    n_blks = (total_len + block_size - 1) // block_size
    flat_pblks = pblks_2d[:, :n_blks].reshape(-1)
    k_raw = k_pool.index_select(0, flat_pblks)
    v_raw = v_pool.index_select(0, flat_pblks)
    k_4d = k_raw.squeeze(-3) if (k_raw.ndim == 6 and k_raw.shape[-3] == 1) else k_raw
    k_4d = k_4d.squeeze(1) if (k_4d.ndim == 5 and k_4d.shape[1] == 1) else k_4d
    v_4d = v_raw.squeeze(-3) if (v_raw.ndim == 6 and v_raw.shape[-3] == 1) else v_raw
    v_4d = v_4d.squeeze(1) if (v_4d.ndim == 5 and v_4d.shape[1] == 1) else v_4d
    if k_trans:
        k_4d = k_4d.transpose(-2, -1)
    h_kv, d_k, d_v = int(k_4d.shape[1]), int(k_4d.shape[3]), int(v_4d.shape[3])
    k_k = k_4d.reshape(k_segs, n_blks, h_kv, block_size, d_k).transpose(1, 2).reshape(k_segs, h_kv, n_blks * block_size, d_k).narrow(2, 0, total_len)
    v_k = v_4d.reshape(k_segs, n_blks, h_kv, block_size, d_v).transpose(1, 2).reshape(k_segs, h_kv, n_blks * block_size, d_v).narrow(2, 0, total_len)
    h_q = int(fq.shape[1])
    q_k = fq.squeeze(0).unflatten(1, (k_segs, seg_l)).transpose(0, 1)
    if cast_dt is not None:
        q_k, k_k, v_k = q_k.to(cast_dt), k_k.to(cast_dt), v_k.to(cast_dt)
    if start_p == 0:
        out_k = F.scaled_dot_product_attention(q_k, k_k, v_k, scale=sc, is_causal=True, enable_gqa=(h_q != h_kv))
    else:
        cm = torch.arange(total_len, device=fq.device)[None, :] <= torch.arange(start_p, total_len, device=fq.device)[:, None]
        out_k = F.scaled_dot_product_attention(q_k, k_k, v_k, attn_mask=cm, scale=sc, enable_gqa=(h_q != h_kv))
    t_tot = k_segs * seg_l
    res = out_k.transpose(0, 1).reshape(1, h_q, t_tot, d_v)
    if cast_dt is not None:
        res = res.to(cast_dt)
    if out_hdims is not None:
        res = res.reshape(*out_hdims, t_tot, -1)
    return res


def _suffix_history_eval(
    spec: _SuffixHistorySpec,
    f_args: tuple[torch.Tensor, ...],
    kv_pools: tuple[torch.Tensor | None, ...],
    batch: _SuffixBatchContext,
) -> torch.Tensor:
    seg_starts = batch.seg_starts
    seg_lens = batch.seg_lens
    start_positions = batch.start_positions
    slot_ids_list = batch.slot_ids_list
    pblks_by_seg = batch.pblks_by_seg
    pblks_2d = batch.pblks_2d
    block_size = batch.block_size
    k_segs = len(seg_lens)
    if spec.direct_sdpa_spec is not None:
        q_idx, k_idx, v_idx, sc, cast_dt, win, k_trans, q_fn, out_hdims = spec.direct_sdpa_spec
        t_tot = sum(seg_lens)
        fq = q_fn(*f_args, t_tot) if q_fn is not None else f_args[q_idx]
        km_k = spec.kv_modes[k_idx]
        km_v = spec.kv_modes[v_idx]
        if (k_segs == 1 and start_positions[0] == 0
                and fq.ndim == 4 and fq.shape[0] == 1 and fq.shape[2] == t_tot):
            fk, fv = f_args[k_idx], f_args[v_idx]
            fk4 = fk.squeeze(-3) if fk.ndim == 5 else fk
            if k_trans:
                fk4 = fk4.transpose(-2, -1)
            fv4 = fv.squeeze(-3) if fv.ndim == 5 else fv
            if fq.dtype == fk4.dtype == fv4.dtype:
                q_c, k_c, v_c = (fq.to(cast_dt), fk4.to(cast_dt), fv4.to(cast_dt)) if cast_dt is not None else (fq, fk4, fv4)
                res = (
                    F.scaled_dot_product_attention(q_c, k_c, v_c, scale=sc, is_causal=True, enable_gqa=(q_c.shape[1] != k_c.shape[1]))
                    if win == 0 else native_causal_chunk_sdpa(q_c, k_c, v_c, scale=sc, window=win)
                )
                if cast_dt is not None:
                    res = res.to(cast_dt)
                if out_hdims is not None:
                    res = res.reshape(*out_hdims, t_tot, -1)
                return res

        if (k_segs > 1 and win == 0 and km_k == 'paged' and km_v == 'paged'
                and pblks_2d is not None and len(set(seg_lens)) == 1 and len(set(start_positions)) == 1
                and fq.ndim == 4 and fq.shape[0] == 1 and fq.shape[2] == t_tot
                and kv_pools[k_idx] is not None and kv_pools[v_idx] is not None
                and fq.dtype == kv_pools[k_idx].dtype == kv_pools[v_idx].dtype):
            return _eval_batched_equal_suffix_sdpa(
                fq, kv_pools[k_idx], kv_pools[v_idx], pblks_2d,
                k_segs, seg_lens[0], start_positions[0], sc, cast_dt, k_trans, out_hdims, block_size,
            )

        if (fq.ndim == 4 and fq.shape[0] == 1 and fq.shape[2] == t_tot
                and kv_pools[k_idx] is not None and kv_pools[v_idx] is not None
                and fq.dtype == kv_pools[k_idx].dtype == kv_pools[v_idx].dtype):
            pieces = []
            for j, (s_i, seg_l, start_p, sid) in enumerate(zip(seg_starts, seg_lens, start_positions, slot_ids_list)):
                total_len = start_p + seg_l
                lo = max(0, total_len - (win + seg_l - 1)) if win > 0 else 0
                pblks_j = pblks_by_seg[j] if pblks_by_seg is not None else None
                fk = _gather_kv_range(kv_pools[k_idx], f_args[k_idx], s_i, seg_l, start_p, sid, lo, total_len, spec.frontier_axes[k_idx], km_k, pblks_j, block_size)
                fv = _gather_kv_range(kv_pools[v_idx], f_args[v_idx], s_i, seg_l, start_p, sid, lo, total_len, spec.frontier_axes[v_idx], km_v, pblks_j, block_size)
                fk4 = fk.squeeze(-3) if fk.ndim == 5 else fk
                if k_trans:
                    fk4 = fk4.transpose(-2, -1)
                fv4 = fv.squeeze(-3) if fv.ndim == 5 else fv
                fq_j = fq.narrow(2, s_i, seg_l)
                if cast_dt is not None:
                    fq_j, fk4, fv4 = fq_j.to(cast_dt), fk4.to(cast_dt), fv4.to(cast_dt)
                res_j = native_causal_chunk_sdpa(fq_j, fk4, fv4, scale=sc, window=win)
                if cast_dt is not None:
                    res_j = res_j.to(cast_dt)
                if out_hdims is not None:
                    res_j = res_j.reshape(*out_hdims, seg_l, -1)
                pieces.append(res_j)
            return pieces[0] if k_segs == 1 else torch.cat(pieces, dim=spec.out_axis)

    pieces = []
    for j, (s_i, seg_l, start_p, sid) in enumerate(zip(seg_starts, seg_lens, start_positions, slot_ids_list)):
        total_len = start_p + seg_l
        lo = max(0, total_len - (spec.sub_band + seg_l - 1)) if spec.sub_band is not None else 0
        pblks_j = pblks_by_seg[j] if pblks_by_seg is not None else None
        call_args = [
            fa.narrow(ax, s_i, seg_l) if (is_new or kv_pools[idx] is None)
            else _gather_kv_range(kv_pools[idx], fa, s_i, seg_l, start_p, sid, lo, total_len, ax, km, pblks_j, block_size)
            for idx, (fa, ax, is_new, km) in enumerate(zip(f_args, spec.frontier_axes, spec.frontier_newest, spec.kv_modes))
        ]
        pieces.append(spec.fast_k(*call_args, total_len - lo, seg_l))
    return pieces[0] if k_segs == 1 else torch.cat(pieces, dim=spec.out_axis)


def _run_contiguous_conv1d(
    full_in: torch.Tensor,
    detail: dict[str, Any],
    b_axis: int,
    channels: int,
    channel_axis: int,
    out_t_axis: int,
    max_off: int,
    seg_l: int,
    *,
    axis_offset: int = 0,
) -> torch.Tensor:
    layout = detail.get('layout')
    laid = _replay_layout(full_in, layout, (b_axis,), axis_offset=axis_offset)[0] if layout else full_in
    w_mat, b_vec, _ = _get_ordered_conv_weights(detail, laid.dtype, laid.device, contiguous_taps=True)
    moved = laid.movedim((channel_axis + axis_offset, out_t_axis + axis_offset), (-2, -1))
    lead = moved.shape[:-2]
    lead_n = math.prod(lead) if lead else 1
    conv_out = F.conv1d(moved.reshape(lead_n, channels, max_off + seg_l), w_mat.unsqueeze(1), b_vec, groups=channels)
    return conv_out.reshape(*lead, channels, seg_l).movedim((-2, -1), (channel_axis + axis_offset, out_t_axis + axis_offset))


def _suffix_source_row_eval(
    base_val: torch.Tensor,
    ring_pool: torch.Tensor,
    seg_starts: list[int],
    seg_lens: list[int],
    start_positions: list[int],
    slot_ids_list: list[int],
    slot_ids_t: torch.Tensor,
    detail: dict[str, Any],
    b_axis: int,
    span: int,
) -> torch.Tensor:
    offsets = detail.get('offsets')
    max_off = max(offsets) if offsets else detail['offset']
    layout = detail.get('layout')
    fill = detail.get('fill')
    k_segs = len(seg_lens)
    out_t_axis = _replay_layout_axis(base_val.ndim, layout, b_axis)
    channels = int(detail['weights'].shape[0]) if offsets else 0
    channel_axis = detail.get('channel_axis', -1) if offsets else -1
    contiguous_taps = bool(offsets) and max_off == len(offsets) - 1 and len(set(offsets)) == len(offsets)
    can_conv1d = contiguous_taps and out_t_axis is not None and out_t_axis != channel_axis

    if can_conv1d and k_segs > 1 and len(set(seg_lens)) == 1 and all(p > 0 for p in start_positions):
        seg_l = seg_lens[0]
        cur_k = base_val.unflatten(b_axis, (k_segs, seg_l)).movedim(b_axis, 0)
        if max_off > 0:
            past_k = ring_pool.index_select(0, slot_ids_t).narrow(b_axis + 1, span - max_off, max_off)
            if past_k.dtype != cur_k.dtype:
                past_k = past_k.to(cur_k.dtype)
            full_k = torch.cat((past_k, cur_k), dim=b_axis + 1)
        else:
            full_k = cur_k
        out_m = _run_contiguous_conv1d(full_k, detail, b_axis, channels, channel_axis, out_t_axis, max_off, seg_l, axis_offset=1)
        return out_m.movedim(0, out_t_axis).flatten(out_t_axis, out_t_axis + 1)

    pieces = []
    out_axis_cat = out_t_axis if layout else b_axis
    for s_i, seg_l, start_p, sid in zip(seg_starts, seg_lens, start_positions, slot_ids_list):
        seg = base_val if (k_segs == 1 and s_i == 0) else base_val.narrow(b_axis, s_i, seg_l)
        if max_off > 0:
            if start_p > 0:
                past = ring_pool[sid].narrow(b_axis, span - max_off, max_off)
                if past.dtype != seg.dtype:
                    past = past.to(seg.dtype)
            else:
                pad_shape = [max_off if i == b_axis else s for i, s in enumerate(seg.shape)]
                past = fill.to(device=seg.device, dtype=seg.dtype).expand(pad_shape) if fill is not None else torch.zeros(pad_shape, dtype=seg.dtype, device=seg.device)
            full_in = torch.cat((past, seg), dim=b_axis)
        else:
            full_in = seg

        if not offsets:
            shifted = full_in.narrow(b_axis, 0, seg_l) if max_off > 0 else seg
            pieces.append(_replay_layout(shifted, layout)[0] if layout else shifted)
        elif can_conv1d:
            pieces.append(_run_contiguous_conv1d(full_in, detail, b_axis, channels, channel_axis, out_t_axis, max_off, seg_l))
        else:
            pieces.append(_apply_taps(detail, lambda off: full_in.narrow(b_axis, max_off - off, seg_l), (b_axis,)))
    return pieces[0] if k_segs == 1 else torch.cat(pieces, dim=out_axis_cat)


def _suffix_ring_deposit(
    base_val: torch.Tensor,
    ring_pool: torch.Tensor,
    seg_starts: list[int],
    seg_lens: list[int],
    start_positions: list[int],
    slot_ids_list: list[int],
    slot_ids_t: torch.Tensor,
    b_axis: int,
    span: int,
    fill: torch.Tensor | None,
) -> None:
    k_segs = len(seg_lens)
    if k_segs > 1 and len(set(seg_lens)) == 1 and seg_lens[0] >= span:
        seg_l = seg_lens[0]
        tail_k = base_val.unflatten(b_axis, (k_segs, seg_l)).narrow(b_axis + 1, seg_l - span, span).movedim(b_axis, 0)
        if tail_k.dtype != ring_pool.dtype:
            tail_k = tail_k.to(ring_pool.dtype)
        ring_pool.index_copy_(0, slot_ids_t, tail_k)
        return
    for s_i, seg_l, start_p, sid in zip(seg_starts, seg_lens, start_positions, slot_ids_list):
        seg = base_val if (k_segs == 1 and s_i == 0) else base_val.narrow(b_axis, s_i, seg_l)
        dst = ring_pool[sid]
        if seg_l >= span:
            dst.copy_(seg.narrow(b_axis, seg_l - span, span))
            continue
        need = span - seg_l
        if start_p > 0:
            keep_old = dst.narrow(b_axis, seg_l, need).clone()
            dst.narrow(b_axis, 0, need).copy_(keep_old)
        else:
            pad_view = dst.narrow(b_axis, 0, need)
            if fill is not None:
                pad_view.copy_(fill.to(device=dst.device, dtype=dst.dtype).expand_as(pad_view))
            else:
                pad_view.zero_()
        dst.narrow(b_axis, need, seg_l).copy_(seg)


def _suffix_gd_eval(
    sub: Any,
    src_v: torch.Tensor,
    seg_starts: list[int],
    seg_lens: list[int],
    start_positions: list[int],
    slot_ids_list: list[int],
    slot_ids_t: torch.Tensor,
    gd_pool_tuple: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    k_segs = len(seg_lens)
    if (k_segs > 1 and len(set(seg_lens)) == 1 and src_v.ndim == 3 and src_v.shape[0] == 1
            and src_v.shape[1] == k_segs * seg_lens[0] and (all(p > 0 for p in start_positions) or all(p == 0 for p in start_positions))):
        seg_l = seg_lens[0]
        src_k = src_v.reshape(k_segs, seg_l, src_v.shape[2])
        init_k = (
            tuple(t.expand(k_segs, *t.shape[1:]).contiguous() for t in sub.initialize())
            if start_positions[0] == 0 else tuple(pool.index_select(0, slot_ids_t) for pool in gd_pool_tuple)
        )
        y_k, final_st = sub.step_chunk(init_k, src_k)
        for pool, st in zip(gd_pool_tuple, final_st):
            pool.index_copy_(0, slot_ids_t, st)
        return y_k.reshape(1, k_segs * seg_l, y_k.shape[2])
    outs = []
    for s_i, seg_l, start_p, sid in zip(seg_starts, seg_lens, start_positions, slot_ids_list):
        seg_in = src_v if (k_segs == 1 and s_i == 0) else src_v.narrow(1, s_i, seg_l)
        init_st = sub.initialize() if start_p == 0 else tuple(pool[sid].unsqueeze(0) for pool in gd_pool_tuple)
        y_i, final_st = sub.step_chunk(init_st, seg_in)
        for pool, st in zip(gd_pool_tuple, final_st):
            pool[sid].copy_(st[0])
        outs.append(y_i)
    return outs[0] if k_segs == 1 else torch.cat(outs, dim=1)


def _suffix_scan_eval(
    x: torch.Tensor,
    pool: torch.Tensor,
    seg_starts: list[int],
    seg_lens: list[int],
    start_positions: list[int],
    slot_ids_list: list[int],
    s_axis: int,
    out_dtype: torch.dtype,
    fold: str | bool,
) -> torch.Tensor:
    if isinstance(fold, bool):
        fold = 'prod' if fold else 'sum'
    pieces = []
    for s_i, seg_l, start_p, sid in zip(seg_starts, seg_lens, start_positions, slot_ids_list):
        seg = x.narrow(s_axis, s_i, seg_l).to(out_dtype).to(pool.dtype)
        if fold == 'prod':
            acc = seg.cumprod(dim=s_axis)
        elif fold == 'logsumexp':
            acc = torch.logcumsumexp(seg, dim=s_axis)
        elif fold == 'max':
            acc = torch.cummax(seg, dim=s_axis).values
        elif fold == 'min':
            acc = torch.cummin(seg, dim=s_axis).values
        else:
            acc = seg.cumsum(dim=s_axis)
        if start_p > 0:
            prev = pool[sid]
            if fold == 'prod':
                acc = acc * prev
            elif fold == 'logsumexp':
                acc = torch.logaddexp(prev, acc)
            elif fold == 'max':
                acc = torch.maximum(prev, acc)
            elif fold == 'min':
                acc = torch.minimum(prev, acc)
            else:
                acc = acc + prev
        pool[sid].copy_(acc.select(s_axis, seg_l - 1).unsqueeze(s_axis))
        pieces.append(acc.to(out_dtype))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=s_axis)


@dataclass
class _SuffixPrefillState:
    cb: CodeBuilder
    inner: Program
    region: Any
    window_limits: dict[str, int]
    kv_modes: tuple[str, ...]
    block_size: int
    ring_specs: list[tuple[str, int, int, Any]]
    ring_index: dict[str, int]
    kv_index: dict[str, int] = field(default_factory=dict)
    kv_specs: list[tuple[str, int, int | None]] = field(default_factory=list)
    deposited_names: set[str] = field(default_factory=set)
    deferred_ring_kv: list[tuple[str, int, int]] = field(default_factory=list)
    gd_specs: list[tuple[str, Any, int]] = field(default_factory=list)
    fixed_specs: list[tuple[str, str, int]] = field(default_factory=list)


def _emit_suffix_source_row(st: _SuffixPrefillState, node: Node, detail: dict[str, Any]) -> None:
    if not isinstance(detail, dict) or detail.get('prefix') is not None:
        raise CodegenAbort()
    src_node = detail['source']
    if st.region.source_bound(src_node):
        emit_source_bound_batched_read(st.cb, node, detail, 'pos_seg')
        return
    base_name = src_node.name
    if base_name not in st.ring_index:
        raise CodegenAbort()
    ridx = st.ring_index[base_name]
    _, b_axis, span, _fill = st.ring_specs[ridx]
    st.cb.emit(
        f'_suffix_source_row_eval({st.cb.ensure(src_node)}, ring_{ridx}, seg_starts, seg_lens, start_positions, slot_ids_list, slot_ids_t, {st.cb.add_const(detail)}, {b_axis}, {span})',
        node,
    )


def _emit_suffix_history(st: _SuffixPrefillState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    static_spec = getattr(sub, '_static_decode_spec', None)
    if static_spec is not None and static_spec[0] == 'sdpa_derived':
        raise CodegenAbort()
    fast_k = sub._get_fast_kernel()
    if fast_k is None or not all(history_demand_ok(sub, f, sub.band) for f in detail['frontier']):
        raise CodegenAbort()
    f_vars, f_kv_modes, f_kv_pool_exprs = [], [], []
    for front in detail['frontier']:
        fv = st.cb.ensure(front)
        fname, faxis = front.name, st.inner.bank_axes[front.name]
        if fname not in st.deposited_names:
            st.deposited_names.add(fname)
            ret_kind, wlim = classify_frontier_retention(st.inner, fname, st.window_limits)
            if ret_kind == 'kv':
                kidx = len(st.kv_specs)
                st.kv_index[fname] = kidx
                st.kv_specs.append((fname, faxis, wlim))
                km = st.kv_modes[kidx] if kidx < len(st.kv_modes) else 'dense'
                if km == 'ring':
                    st.deferred_ring_kv.append((fv, kidx, faxis))
                else:
                    st.cb.emit_stmt(f'_suffix_kv_deposit({fv}, kv_{kidx}, {faxis}, {km!r}, _batch)')
        f_vars.append(fv)
        if fname in st.kv_index:
            ki = st.kv_index[fname]
            f_kv_modes.append(st.kv_modes[ki] if ki < len(st.kv_modes) else 'dense')
            f_kv_pool_exprs.append(f'kv_{ki}')
        else:
            f_kv_modes.append('none')
            f_kv_pool_exprs.append('None')

    spec_c = st.cb.add_const(_SuffixHistorySpec(
        fast_k=fast_k,
        frontier_axes=tuple(st.inner.bank_axes[f.name] for f in detail['frontier']),
        frontier_newest=tuple(sub.demand.get(f) == ('newest', 1) for f in detail['frontier']),
        out_axis=sub.output_axis,
        direct_sdpa_spec=_detect_equal_len_sdpa(sub),
        kv_modes=tuple(f_kv_modes),
        sub_band=sub.band,
    ))
    v = st.cb.emit(
        f'_suffix_history_eval({spec_c}, {format_tuple_expr(f_vars)}, {format_tuple_expr(f_kv_pool_exprs)}, _batch)',
        node,
    )
    st.cb.record_hist_ok(v)


def _emit_suffix_gated_delta(st: _SuffixPrefillState, node: Node, sub: Any, detail: dict[str, Any]) -> None:
    init_st = validate_gated_delta_init(sub, required_attrs=('step_chunk', 'initialize'), require_b1_dim0=True)
    gidx, n_st = len(st.gd_specs), len(init_st)
    st.gd_specs.append((node.name, sub, n_st))
    pool_tuple = format_tuple_expr([f'gd_{gidx}_{j}' for j in range(n_st)])
    v = st.cb.emit(
        f'_suffix_gd_eval({st.cb.add_const(sub)}, {st.cb.ensure(detail["source"])}, seg_starts, seg_lens, start_positions, slot_ids_list, slot_ids_t, {pool_tuple})',
        node,
    )
    st.cb.record_hist_ok(v)


def _emit_suffix_scan(st: _SuffixPrefillState, node: Node, detail: Any) -> None:
    val, s_axis, _st_sh, _st_dt = validate_scan_shape(st.region, node, detail)
    fidx = len(st.fixed_specs)
    st.fixed_specs.append((node.name, 'scan', 1))
    fold = detail.get('fold') if isinstance(detail, dict) else None
    if fold is None:
        fold = 'prod' if str(node.target) == 'aten.cumprod.default' else 'sum'
    src_node = detail.get('source', node.args[0]) if isinstance(detail, dict) else node.args[0]
    st.cb.emit(
        f'_suffix_scan_eval({st.cb.ensure(src_node)}, fst_{fidx}_0, seg_starts, seg_lens, start_positions, slot_ids_list, {s_axis}, {st.cb.add_const(val.dtype)}, {fold!r})',
        node,
    )


def compile_suffix_prefill(
    program: Any,
    parallel_linears: Any,
    *,
    kv_modes: tuple[str, ...],
    block_size: int,
) -> dict[str, Any] | None:
    inner = _unwrap_program(program)
    if (not isinstance(inner, Program) or inner.block is not None
            or inner.declared_block is not None
            or not inner._unified
            or inner.domain_min > 1
            or inner.region.terminal_output
            or stream_axis(inner.region, inner.output) != 0
            or inner.prelude != 0):
        return None
    region = inner.region
    ring_fills = _collect_ring_fills(inner)
    if ring_fills is None or (collected := collect_ring_specs(inner, fills=ring_fills)) is None:
        return None
    ring_specs, ring_index = collected

    cb = CodeBuilder(
        region, inner, dim_expr='S', input_var='x_seg',
        extra_consts={
            '_batched_source_bound_read': _batched_source_bound_read,
            '_SuffixBatchContext': _SuffixBatchContext,
            '_suffix_kv_deposit': _suffix_kv_deposit,
            '_suffix_history_eval': _suffix_history_eval,
            '_suffix_source_row_eval': _suffix_source_row_eval,
            '_suffix_ring_deposit': _suffix_ring_deposit,
            '_suffix_gd_eval': _suffix_gd_eval,
            '_suffix_scan_eval': _suffix_scan_eval,
        },
    )
    st = _SuffixPrefillState(
        cb=cb, inner=inner, region=region, window_limits=compute_window_limits(inner),
        kv_modes=tuple(kv_modes), block_size=int(block_size),
        ring_specs=ring_specs, ring_index=ring_index,
    )
    peep = _peephole_fusions(inner)
    try:
        cb.run_schedule(
            {
                'source_row': lambda _i, n, _s, d: _emit_suffix_source_row(st, n, d),
                'history': lambda _i, n, s, d: _emit_suffix_history(st, n, s, d),
                'gated_delta': lambda _i, n, s, d: _emit_suffix_gated_delta(st, n, s, d),
                'scan': lambda _i, n, _s, d: _emit_suffix_scan(st, n, d),
            },
            op_resolver=_batch_fast_op,
            parallel_linears=parallel_linears,
            peephole=peep,
            view_as_reshape=True,
            unpack_linears=True,
            position_emitter=lambda n, d: cb.emit_position(
                n, d, inner.input_device, 'pos_seg', prelude=0, skip_int64_noop=True,
            ),
        )
        out_v = cb.ensure(inner.output)
        for fv_ring, kidx, faxis in st.deferred_ring_kv:
            cb.emit_stmt(f"_suffix_kv_deposit({fv_ring}, kv_{kidx}, {faxis}, 'ring', _batch)")
        for ridx, (base_name, b_axis, span, fill) in enumerate(ring_specs):
            fill_c = 'None' if fill is None else cb.add_const(fill)
            cb.emit_stmt(
                f'_suffix_ring_deposit({cb.ensure(region.nodes[base_name])}, ring_{ridx}, seg_starts, seg_lens, start_positions, slot_ids_list, slot_ids_t, {b_axis}, {span}, {fill_c})'
            )
    except CodegenAbort:
        return None

    cb.emit_stmt(f'_out_ok = torch.isfinite({out_v}).all()')
    hist_ret = '_hist_ok' if cb.has_direct_history else '_out_ok'
    last_v = cb.emit(f'{out_v}.index_select(0, last_indices)')
    ret_items = [last_v, hist_ret, '_out_ok']
    all_params = [
        'x_seg', 'pos_seg', 'seg_starts', 'seg_lens', 'cu_seqlens', 'max_seg_len',
        'start_positions', 'start_pos_t', 'slot_ids_list', 'slot_ids_t', 'last_indices',
        'bt_gpu', 'pblks_by_seg', 'pblks_2d', 'bt_cpu_rows',
        *(f'kv_{i}' for i in range(len(st.kv_specs))),
        *(f'ring_{i}' for i in range(len(st.ring_specs))),
        *(f'gd_{gidx}_{j}' for gidx, (_nm, _sub, n_st) in enumerate(st.gd_specs) for j in range(n_st)),
        *(f'fst_{fidx}_{j}' for fidx, (_nm, _k, n_st) in enumerate(st.fixed_specs) for j in range(n_st)),
    ]
    preamble = (
        '    S = x_seg.shape[0]',
        f'    _batch = _SuffixBatchContext(seg_starts, seg_lens, cu_seqlens, max_seg_len, start_positions, start_pos_t, slot_ids_list, slot_ids_t, bt_gpu, pblks_by_seg, pblks_2d, bt_cpu_rows, {st.block_size})',
    )
    fn = cb.compile_fn(
        '_suffix_prefill', all_params, f'({", ".join(ret_items)})',
        filename='<infergen_native_suffix_prefill>', preamble=preamble, ret_items=ret_items,
    )
    return {
        'fn': fn, 'kv_specs': st.kv_specs, 'ring_specs': st.ring_specs,
        'gd_specs': st.gd_specs, 'fixed_specs': st.fixed_specs,
    }
