"""Engine-owned recurrent scan layer runtime and state management."""
from __future__ import annotations

from functools import lru_cache
import math
from types import SimpleNamespace

import torch
from torch import nn

from infergen.acceleration.primitives.engine_delta import _get_forward_context
from infergen.acceleration.recurrence.ring_sdpa_kernels import _triton_ring_sdpa_decode
from infergen.acceleration.recurrence.scan_lowering import (
    ScanReference,
    _bind_engine_scan_dispatch,
    _convolution_forward,
    _convolution_state_dtypes,
    _resolve_runtime_dtype,
    _supports_compiled_recurrence,
    _supports_convolution,
    _try_affine_scan,
)
from infergen.acceleration.recurrence.short_conv_kernels import (
    _assert_finite_tensor,
    _can_use_triton_sdpa,
    _check_finite_output,
    _request_segments,
    _ring_unwrap,
    build_history_meta,
    check_scan_state,
)
from infergen.acceleration.recurrence.window_sdpa import (
    _run_history_segment,
    _sdpa_batched_decode,
)
from infergen.kernels.affine_scan import _affine_reduction


@lru_cache(maxsize=1)
def _scan_vllm_ops():
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    return SimpleNamespace(
        MambaBase=MambaBase,
        MambaAttentionBackendEnum=MambaAttentionBackendEnum,
    )


@lru_cache(maxsize=1)
def _vllm_null_block_id():
    try:
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
        return int(NULL_BLOCK_ID)
    except Exception:
        return 0


def _validate_decode_slots(kv_counters, d_slots_raw, d_pos_raw, is_cuda, *,
                           max_len=None, clean_slots=None, cache_views=None, n_ret=0, cap=0):
    d_next = d_pos_raw + 1
    if is_cuda:
        null_block = _vllm_null_block_id()
        is_pad = (d_slots_raw < 0) | (d_slots_raw == null_block)
        in_bounds = (d_slots_raw >= 0) & (d_slots_raw < kv_counters.shape[0])
        safe_slots = torch.where(is_pad | ~in_bounds, null_block, d_slots_raw)
        safe_pos = torch.where(is_pad, 0, d_pos_raw)
        safe_next = safe_pos + 1
        valid = is_pad | (in_bounds & ((safe_pos == 0) | (kv_counters[safe_slots].view(-1) == safe_pos)))
        if max_len is not None:
            valid = is_pad | (valid & (safe_pos >= 0) & (safe_next <= max_len))
            torch._assert_async(valid.all(), 'recurrence history decode metadata or continuation check failed')
            return safe_slots, safe_pos.clamp(0, max_len - 1), safe_next
        torch._assert_async(valid.all(), 'recurrence cache position does not match request continuation')
        return safe_slots, safe_pos, safe_next
    B = d_slots_raw.shape[0]
    for b in range(B):
        sl = int(d_slots_raw[b].item())
        fp = int(d_pos_raw[b].item())
        if sl < 0:
            raise ValueError('recurrence requires a live request slot and nonempty segment')
        if fp > 0 and int(kv_counters[sl].item()) != fp:
            raise ValueError('recurrence cache position does not match request continuation')
        if max_len is not None:
            if fp < 0 or fp + 1 > max_len:
                raise ValueError('history request exceeds its allocated prefix capacity')
            if fp == 0 and clean_slots is not None and sl not in clean_slots:
                if cap > 1:
                    for r in range(n_ret):
                        cache_views[r][sl, 1:].zero_()
                clean_slots.add(sl)
    return d_slots_raw, d_pos_raw, d_next


def _history_decode_batch(layer, meta, cache_views, metadata, positions, streams, extra):
    cap, max_len, window = meta['capacity'], meta['max_length'], meta['window']
    retained, ret_map, sdpa = meta['retained'], meta['ret_map'], meta['sdpa']
    n_ret, is_cuda, B = len(retained), positions.is_cuda, metadata.num_decodes
    d_slots_raw = metadata.state_indices_tensor_d.reshape(B, -1)[:, 0].long()
    d_slots, d_pos, d_next = _validate_decode_slots(
        layer.kv_cache[-1], d_slots_raw, positions[:B], is_cuda,
        max_len=max_len, clean_slots=layer._clean_slots, cache_views=cache_views, n_ret=n_ret, cap=cap,
    )
    write_idx = torch.remainder(d_pos, cap) if window is not None else d_pos
    for r, idx in enumerate(retained):
        cache_views[r][d_slots, write_idx] = streams[idx][:B]
    d_next_col = d_next.unsqueeze(-1)
    cache_views[n_ret].index_copy_(0, d_slots, d_next_col)
    layer.kv_cache[-1].index_copy_(0, d_slots, d_next_col)
    if sdpa is not None:
        k_ret, v_ret = ret_map[sdpa['k_idx']], ret_map[sdpa['v_idx']]
        va_i, dq_i, dk_i, hm = sdpa.get('v_add_idx'), sdpa['doc_q_idx'], sdpa['doc_k_idx'], sdpa.get('head_mix')
        w1_b = None if hm is None else streams[hm['w1_idx']][:B]
        w2_b = None if hm is None else streams[hm['w2_idx']][:B]
        if is_cuda and _can_use_triton_sdpa(sdpa):
            dec_out = _triton_ring_sdpa_decode(
                sdpa, streams[sdpa['q_idx']][:B], cache_views[k_ret], cache_views[v_ret],
                None if dq_i is None else streams[dq_i][:B],
                None if dk_i is None else cache_views[ret_map[dk_i]],
                d_slots, d_pos, cap, window,
                v_add_cache=None if va_i is None else cache_views[ret_map[va_i]],
                w1_batch=w1_b, w2_batch=w2_b,
            )
        else:
            if is_cuda and window is not None and cap <= 1024:
                k_len = cap
            else:
                max_following = int(d_next.max().item())
                k_len = min(max_following, cap) if window is not None else max_following
            need_sanitize = is_cuda or any(int(d_slots[b].item()) not in layer._clean_slots for b in range(B))
            dec_out = _sdpa_batched_decode(
                sdpa, streams[sdpa['q_idx']][:B],
                cache_views[k_ret][d_slots, :k_len], cache_views[v_ret][d_slots, :k_len],
                None if dq_i is None else streams[dq_i][:B],
                None if dk_i is None else cache_views[ret_map[dk_i]][d_slots, :k_len],
                d_pos, cap, window,
                v_add_batch=None if va_i is None else cache_views[ret_map[va_i]][d_slots, :k_len],
                sanitize_invalid=need_sanitize, w1_batch=w1_b, w2_batch=w2_b,
            )
        return [dec_out], d_slots[-1:]
    axes, out_axis, contraction = meta['axes'], meta['out_axis'], meta['contraction']
    n_streams = len(axes)
    dec_segs = [
        (b, b + 1, int(d_slots[b].item()), int(d_pos[b].item()), int(d_pos[b].item()) + 1)
        for b in range(B)
    ]
    out_parts = []
    for start, stop, slot, _first, following in dec_segs:
        operands = []
        for idx in range(n_streams):
            r = ret_map.get(idx)
            if r is not None:
                buf = cache_views[r][slot]
                view = _ring_unwrap(buf, following, cap) if window is not None else buf[:following]
                operands.append(view.movedim(0, axes[idx]))
            else:
                operands.append(streams[idx][start:stop].movedim(0, axes[idx]))
        operands.append(1)
        if extra:
            operands.extend(extra)
        out_parts.append(contraction(layer, *operands).movedim(out_axis, 0))
    return out_parts, d_slots[-1:]


def _history_prefill_segments(layer, meta, cache_views, metadata, positions, streams, extra, single_tok_decodes):
    if single_tok_decodes and not metadata.num_prefills:
        return [], None
    prefill_segs = _request_segments(metadata)[(metadata.num_decodes if single_tok_decodes else 0):]
    if not prefill_segs:
        return [], None
    cap, max_len, n_ret, is_cuda = meta['capacity'], meta['max_length'], len(meta['retained']), positions.is_cuda
    p_slots_list, p_next_list, out_parts = [], [], []
    for start, stop, slot in prefill_segs:
        if slot < 0 or stop <= start:
            raise ValueError('recurrence requires a live request slot and nonempty segment')
    first_list = positions[[s[0] for s in prefill_segs]].tolist()
    for seg_i, (start, stop, slot) in enumerate(prefill_segs):
        seg_len = stop - start
        first = int(first_list[seg_i])
        p = positions[start:stop]
        expected_p = torch.arange(first, first + seg_len, device=p.device)
        if is_cuda:
            torch._assert_async((p == expected_p).all(), 'recurrence positions must be consecutive within a request')
        elif not torch.equal(p, expected_p):
            raise ValueError('recurrence positions must be consecutive within a request')
        following = first + seg_len
        if first < 0 or first + seg_len > max_len:
            raise ValueError('history request exceeds its allocated prefix capacity')
        if first > 0:
            if is_cuda:
                torch._assert_async(
                    (layer.kv_cache[-1][slot] == first).all(),
                    'recurrence cache position does not match request continuation',
                )
            elif int(layer.kv_cache[-1][slot].item()) != first:
                raise ValueError('recurrence cache position does not match request continuation')
        slot_bufs = [cache_views[r][slot] for r in range(n_ret)]
        if first == 0 and slot not in layer._clean_slots:
            if seg_len < cap:
                for r in range(n_ret):
                    slot_bufs[r][seg_len:].zero_()
            layer._clean_slots.add(slot)
        out_parts.append(_run_history_segment(layer, meta, slot_bufs, streams, extra, start, stop, first, write_back=True))
        p_slots_list.append(slot)
        p_next_list.append(following)
    p_slots_t = torch.tensor(p_slots_list, dtype=torch.long, device=positions.device)
    p_next_t = torch.tensor(p_next_list, dtype=torch.int64, device=positions.device).unsqueeze(-1)
    cache_views[n_ret].index_copy_(0, p_slots_t, p_next_t)
    layer.kv_cache[-1].index_copy_(0, p_slots_t, p_next_t)
    return out_parts, p_slots_t[-1:]


def _decode_single_step_epilogue(layer, cache_views, metadata, positions, d_slots, d_next, updated_cache, out_val):
    cache_views[0][d_slots] = updated_cache
    layer.kv_cache[-1].index_copy_(0, d_slots, d_next.unsqueeze(-1))
    out = layer._fit_padded_tokens(out_val, metadata, positions)
    _check_finite_output(out)
    if layer._output_only:
        return (None, out)
    return (cache_views[0].index_select(0, d_slots[-1:]).squeeze(0), out)


def _recurrence_fast_delay(layer, cache_views, metadata, positions, initial, streams):
    B = metadata.num_decodes
    d_slots_raw = metadata.state_indices_tensor_d.reshape(B, -1)[:, 0].long()
    d_slots, d_pos, d_next = _validate_decode_slots(layer.kv_cache[-1], d_slots_raw, positions[:B], positions.is_cuda)
    init_row = initial[0].squeeze(-1).unsqueeze(0) if initial else torch.zeros_like(streams[0][:1])
    cached_row = cache_views[0][d_slots].squeeze(-1)
    mask_zero = (d_pos == 0).view(B, *([1] * (cached_row.ndim - 1)))
    out = torch.where(mask_zero, init_row, cached_row)
    return _decode_single_step_epilogue(
        layer, cache_views, metadata, positions, d_slots, d_next, streams[0][:B].unsqueeze(-1), out,
    )


def _recurrence_fast_fold(layer, cache_views, metadata, positions, streams):
    B = metadata.num_decodes
    d_slots_raw = metadata.state_indices_tensor_d.reshape(B, -1)[:, 0].long()
    d_slots, d_pos, d_next = _validate_decode_slots(layer.kv_cache[-1], d_slots_raw, positions[:B], positions.is_cuda)
    c_out_dt = layer._out_dtype if layer._out_dtype is not None else streams[0].dtype
    x_in = streams[0][:B].to(c_out_dt).to(cache_views[0].dtype)
    prev = cache_views[0][d_slots]
    mask_zero = (d_pos == 0).view(B, *([1] * (prev.ndim - 1)))
    updated = torch.where(mask_zero, x_in, prev + x_in if layer._spec['fold'] == 'sum' else prev * x_in)
    return _decode_single_step_epilogue(
        layer, cache_views, metadata, positions, d_slots, d_next, updated, updated.to(c_out_dt),
    )


def _validate_segments(segments, positions, *, max_capacity=None):
    resolved = []
    for start, stop, slot in segments:
        if slot < 0 or stop <= start:
            raise ValueError('recurrence requires a live request slot and nonempty segment')
        p = positions[start:stop]
        first = int(p[0])
        if not torch.equal(p, torch.arange(first, first + stop - start, device=p.device)):
            raise ValueError('recurrence positions must be consecutive within a request')
        seg_len = stop - start
        if max_capacity is not None and (first < 0 or first + seg_len > max_capacity):
            raise ValueError('history request exceeds its allocated prefix capacity')
        resolved.append((start, stop, slot, first, int(p[-1]) + 1, seg_len))
    return resolved


def _recurrence_static_history(layer, cache_views, metadata, positions, streams, extra, segments):
    resolved = _validate_segments(segments, positions, max_capacity=layer._history_capacity)
    if not resolved:
        raise ValueError('recurrence metadata does not cover input tokens')
    dev, n_front, out_axis = positions.device, len(layer._history_axes), layer._history_output_axis
    slots_t = torch.tensor([r[2] for r in resolved], device=dev, dtype=torch.long)
    firsts_t = torch.tensor([r[3] for r in resolved], device=dev, dtype=torch.long)
    followings_t = torch.tensor([r[4] for r in resolved], device=dev, dtype=torch.long)
    counters = layer.kv_cache[-1].view(-1)
    pos_ok = ((firsts_t == 0) | (counters.index_select(0, slots_t) == firsts_t)).all()
    if positions.is_cuda:
        torch._assert_async(pos_ok, 'recurrence cache position does not match request continuation')
    elif not bool(pos_ok):
        raise ValueError('recurrence cache position does not match request continuation')
    dec_idx = [i for i, r in enumerate(resolved) if r[5] == 1]
    if len(dec_idx) > 1:
        d_starts = torch.tensor([resolved[i][0] for i in dec_idx], device=dev, dtype=torch.long)
        d_slots, d_firsts = slots_t[dec_idx], firsts_t[dec_idx]
        for j in range(n_front):
            cache_views[j][d_slots, d_firsts] = streams[j].index_select(0, d_starts)
        dec_done = set(dec_idx)
    else:
        dec_done = set()
    rows = []
    for idx_r, (start, stop, slot, first, _following, seg_len) in enumerate(resolved):
        slot_bufs = [cache_views[j][slot] for j in range(n_front)]
        if idx_r not in dec_done:
            for j in range(n_front):
                slot_bufs[j][first:first + seg_len].copy_(streams[j][start:stop])
        segment_rows = []
        for offset in range(seg_len):
            n_end = first + offset + 1
            operands = [slot_bufs[j][:n_end].movedim(0, layer._history_axes[j]) for j in range(n_front)]
            if extra:
                operands.extend(extra)
            segment_rows.append(layer._contraction(layer, *operands).select(out_axis, 0))
        rows.append(segment_rows[0].unsqueeze(0) if seg_len == 1 else torch.stack(segment_rows))
    all_out = layer._fit_padded_tokens(rows[0] if len(rows) == 1 else torch.cat(rows, dim=0), metadata, positions)
    _check_finite_output(all_out)
    cache_views[n_front].view(-1).index_copy_(0, slots_t, followings_t.to(cache_views[n_front].dtype))
    counters.index_copy_(0, slots_t, followings_t)
    if layer._output_only:
        return (*(None,) * (len(cache_views) - 1), all_out)
    last_slot = resolved[-1][2]
    return (*(cache[last_slot] for cache in cache_views[:-1]), all_out)


def _recurrence_generic_segments(layer, cache_views, metadata, positions, initial, streams, extra, segments):
    spec, rows, final = layer._spec, [], None
    for start, stop, slot, first, following, _seg_len in _validate_segments(segments, positions):
        if first == 0:
            state = ScanReference._materialize_initial(layer, initial, streams)
        else:
            if positions.is_cuda:
                torch._assert_async((layer.kv_cache[-1][slot] == first).all(), 'recurrence cache position does not match request continuation')
            elif int(layer.kv_cache[-1][slot]) != first:
                raise ValueError('recurrence cache position does not match request continuation')
            state = tuple(cache[slot].clone() for cache in cache_views[:-1])
        if 'delay' in spec:
            history = torch.cat((state[0].movedim(-1, 0), streams[0][start:stop]), dim=0)
            rows.append(history[:stop - start])
            state = (history[-spec['delay']:].movedim(0, -1),)
        elif 'convolution' in spec:
            cinfo, hist = spec['convolution'], spec['state_shapes'][0][-1]
            window = torch.cat((state[0], streams[0][start:stop].permute(1, 2, 0)), dim=-1)
            weight, bias = extra[0], (extra[1] if len(extra) > 1 else None)
            rows.append(torch.nn.functional.conv1d(
                window, weight, bias, stride=1, padding=0, dilation=cinfo['dilation'], groups=cinfo['groups'],
            ).permute(2, 0, 1))
            state = (window[..., -hist:].contiguous(),)
        elif spec.get('fold') in ('sum', 'prod'):
            c_out_dt = (layer._out_dtype if layer._out_dtype is not None
                        else getattr(torch, spec.get('fold_out_dtype', spec['state_dtypes'][0])))
            seg = streams[0][start:stop].to(c_out_dt).to(state[0].dtype)
            if spec['fold'] == 'sum':
                acc = torch.cumsum(seg, dim=0)
                if first > 0:
                    acc = acc + state[0].unsqueeze(0)
            else:
                acc = torch.cumprod(seg, dim=0)
                if first > 0:
                    acc = acc * state[0].unsqueeze(0)
            rows.append(acc.to(c_out_dt))
            state = (acc[-1],)
        else:
            fused = (_try_affine_scan(layer.affine_mode, state[0], tuple(v[start:stop] for v in streams))
                     if layer.affine_mode and len(state) == 1 and not extra else None)
            if fused is not None:
                final_carry, output = fused
                state = (final_carry,)
                rows.append(output)
            else:
                segment_rows, n_st = [], len(state)
                for i in range(start, stop):
                    result = layer.step(layer, *state, *(v[i] for v in streams), *extra)
                    state = tuple(result[:n_st])
                    segment_rows.append(result[n_st])
                rows.append(torch.stack(segment_rows))
        check_scan_state(state, layer.invalid_state_index)
        for cache, value in zip(cache_views[:-1], state):
            cache[slot].copy_(value)
        layer.kv_cache[-1][slot].fill_(following)
        final = state
    if not rows:
        raise ValueError('recurrence metadata does not cover input tokens')
    return (*final, layer._fit_padded_tokens(torch.cat(rows, dim=0), metadata, positions))


def _init_engine_scan_layer(layer, spec, vllm_config, prefix):
    layer._spec = spec
    layer._native_convolution = _supports_convolution(spec)
    layer._compiled_recurrence = _supports_compiled_recurrence(spec)
    layer._output_only = bool(spec.get('output_only'))
    layer._out_tail = list(spec['output_shape_tail']) if spec.get('output_shape_tail') is not None else None
    layer._out_dtype = (_resolve_runtime_dtype(spec['output_dtype'], vllm_config)
                        if spec.get('output_dtype') is not None else None)
    layer._logical_shapes = tuple(tuple(s) for s in spec['state_shapes'])
    layer._resolved_dtypes = _convolution_state_dtypes(spec, vllm_config)
    storage_shapes = []
    for shape, dtype in zip(layer._logical_shapes, layer._resolved_dtypes, strict=True):
        size = torch.empty((), dtype=dtype).element_size()
        count = math.prod(shape)
        storage_shapes.append(shape if count * size % 8 == 0 else ((count * size + 7) // 8 * 8 // size,))
    layer._storage_shapes = tuple(storage_shapes)
    if (vllm_config.parallel_config.tensor_parallel_size != 1
            or vllm_config.parallel_config.data_parallel_size != 1
            or (not layer._compiled_recurrence and not vllm_config.model_config.enforce_eager)
            or vllm_config.speculative_config is not None
            or vllm_config.cache_config.use_replayssm
            or vllm_config.cache_config.mamba_cache_mode not in ('none', 'align')
            or (vllm_config.cache_config.enable_prefix_caching
                and vllm_config.cache_config.mamba_cache_mode != 'align')):
        raise ValueError('tensor recurrence requires TP=DP=1, eager, no speculative decoding; prefix caching requires mamba_cache_mode=align')
    namespace = dict(torch=torch, device=torch.device, inf=math.inf, nan=math.nan, _assert_finite=_assert_finite_tensor)
    exec(spec['body'].replace('torch._assert(', '_assert_finite('), namespace)
    layer.step = namespace['forward']
    layer._state_shapes = layer._logical_shapes
    layer._state_dtypes = tuple(spec['state_dtypes'])
    layer._contraction = namespace.get('_contraction')
    layer._history_capacity = spec.get('history_capacity')
    layer._history_max_length = spec.get('history_max_length', layer._history_capacity)
    layer._history_window = spec.get('history_window')
    layer._history_axes = spec.get('history_axes')
    layer._history_output_axis = spec.get('history_output_axis')
    layer._history_dynamic_block = bool(spec.get('history_dynamic_block'))
    layer._history_meta = (
        build_history_meta(
            layer._contraction, layer._history_capacity, layer._history_axes,
            layer._history_output_axis, retained=spec.get('history_retained'),
            window=layer._history_window, max_length=layer._history_max_length,
            sdpa=spec.get('history_sdpa'),
        )
        if (layer._history_dynamic_block and layer._contraction is not None
            and layer._history_capacity is not None and layer._history_axes is not None
            and layer._history_output_axis is not None)
        else None
    )
    skip_affine = (layer._native_convolution or layer._history_meta is not None
                   or spec.get('delay') is not None or spec.get('fold') is not None)
    layer.affine_mode = None if skip_affine else _affine_reduction(spec['body'])
    layer.fuse_affine = bool(layer.affine_mode)
    layer.prefix = prefix
    layer.invalid_state_index = spec.get('invalid_state_index')
    layer.kv_cache = ()
    layer._clean_slots = set()
    layer._cache_id = None
    context = vllm_config.compilation_config.static_forward_context
    if prefix in context:
        raise ValueError(f'duplicate recurrence layer: {prefix}')
    context[prefix] = layer
    splitting = getattr(vllm_config.compilation_config, 'splitting_ops', None)
    if isinstance(splitting, list) and splitting:
        if layer._native_convolution and 'infergen::engine_convolution_scan' not in splitting:
            splitting.append('infergen::engine_convolution_scan')
        elif layer._compiled_recurrence and not layer._native_convolution and 'infergen::engine_recurrence_scan' not in splitting:
            splitting.append('infergen::engine_recurrence_scan')
    if layer._compiled_recurrence and not layer._native_convolution and layer._history_meta is not None:
        sdpa = layer._history_meta.get('sdpa')
        if not (sdpa is not None and _can_use_triton_sdpa(sdpa)):
            cg = getattr(vllm_config.compilation_config, 'cudagraph_mode', None)
            if cg is not None and getattr(cg, 'has_full_cudagraphs', lambda: False)():
                from vllm.config import CUDAGraphMode
                vllm_config.compilation_config.cudagraph_mode = (
                    CUDAGraphMode.PIECEWISE if cg.has_piecewise_cudagraphs() else CUDAGraphMode.NONE
                )


@lru_cache(maxsize=1)
def _get_engine_scan_cls():
    ops = _scan_vllm_ops()

    class EngineScan(nn.Module, ops.MambaBase):
        def __init__(self, spec, vllm_config, prefix):
            super().__init__()
            _init_engine_scan_layer(self, spec, vllm_config, prefix)

        def _logical_cache(self, cache):
            return tuple(
                value if tuple(value.shape[1:]) == shape
                else value[..., :math.prod(shape)].reshape(value.shape[0], *shape)
                for value, shape in zip(cache[:-1], self._logical_shapes, strict=True)
            ) + (cache[-1],)

        _materialize_initial = ScanReference._materialize_initial

        def _run_native_convolution(self, positions, x, weight, bias):
            metadata = _get_forward_context().attn_metadata
            metadata = metadata.get(self.prefix) if metadata is not None else None
            cache = self._logical_cache(self.kv_cache) if self.kv_cache else self.kv_cache
            extra = (weight,) if bias is None else (weight, bias)
            return _convolution_forward(cache, metadata, positions, (None,), (x,), extra)[1]

        @property
        def mamba_type(self):
            return ops.MambaAttentionBackendEnum.MAMBA1

        def get_state_shape(self):
            return self._storage_shapes + ((1,),)

        def get_state_dtype(self):
            return self._resolved_dtypes + (torch.int64,)

        def _fit_padded_tokens(self, out, metadata, positions):
            total = positions.numel()
            if out.shape[0] == total:
                return out
            live = metadata.num_decode_tokens + metadata.num_prefill_tokens
            if self._compiled_recurrence and 0 < out.shape[0] == live < total:
                padded = out.new_zeros((total, *out.shape[1:]))
                padded[:live] = out
                return padded
            raise ValueError('recurrence metadata does not cover input tokens')

        def _forward_history(self, cache_views, metadata, positions, streams, extra):
            meta = self._history_meta
            if id(self.kv_cache) != self._cache_id:
                self._cache_id = id(self.kv_cache)
                self._clean_slots.clear()
            single_tok_decodes = (metadata.num_decodes > 0 and metadata.num_decode_tokens == metadata.num_decodes)
            out_parts, last_slot = [], None
            if single_tok_decodes:
                dec_parts, last_slot = _history_decode_batch(self, meta, cache_views, metadata, positions, streams, extra)
                out_parts.extend(dec_parts)
            pref_parts, pref_last = _history_prefill_segments(
                self, meta, cache_views, metadata, positions, streams, extra, single_tok_decodes,
            )
            out_parts.extend(pref_parts)
            if pref_last is not None:
                last_slot = pref_last
            out = self._fit_padded_tokens(out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0), metadata, positions)
            _check_finite_output(out)
            if self._output_only:
                return (*(None,) * (len(cache_views) - 1), out)
            final = tuple(cache.index_select(0, last_slot).squeeze(0) for cache in cache_views[:-1])
            return (*final, out)

        def _run_engine_recurrence(self, positions, initial, streams, extra):
            fc = _get_forward_context()
            metadata = fc.attn_metadata.get(self.prefix) if fc.attn_metadata is not None else None
            is_pad = getattr(fc, 'is_padding', None)
            is_dummy_prefill = (
                metadata is not None and metadata.num_prefills > 0 and is_pad is not None
                and (not positions.is_cuda or not torch.cuda.is_current_stream_capturing()) and bool(is_pad.all())
            )
            if metadata is None or is_dummy_prefill:
                capacity = self._spec.get('history_max_length', self._spec.get('history_capacity'))
                if capacity is not None and streams[0].shape[0] > capacity:
                    outputs = []
                    for start in range(0, streams[0].shape[0], capacity):
                        result = ScanReference.run(self, initial, tuple(v[start:start + capacity] for v in streams), extra)
                        outputs.append(result[-1])
                    return (*result[:-1], torch.cat(outputs, dim=0))
                return ScanReference.run(self, initial, streams, extra)
            if not self.kv_cache:
                raise ValueError('recurrence engine cache is not bound')
            cache_views = self._logical_cache(self.kv_cache)
            if self._history_meta is not None:
                return self._forward_history(cache_views, metadata, positions, streams, extra)
            pure_decode = (metadata.num_decodes > 0 and metadata.num_decode_tokens == metadata.num_decodes and metadata.num_prefills == 0)
            if pure_decode and self._spec.get('delay') == 1:
                return _recurrence_fast_delay(self, cache_views, metadata, positions, initial, streams)
            if pure_decode and self._spec.get('fold') in ('sum', 'prod'):
                return _recurrence_fast_fold(self, cache_views, metadata, positions, streams)
            segments = _request_segments(metadata)
            if (self._history_capacity is not None and self._contraction is not None
                    and self._history_axes is not None and self._history_output_axis is not None):
                return _recurrence_static_history(self, cache_views, metadata, positions, streams, extra, segments)
            return _recurrence_generic_segments(self, cache_views, metadata, positions, initial, streams, extra, segments)

        def forward(self, positions, initial, streams, extra):
            if self._native_convolution:
                fc = _get_forward_context()
                no_compile = getattr(fc, 'no_compile_layers', None)
                if torch.compiler.is_compiling() or (no_compile is not None and self.prefix in no_compile):
                    bias = extra[1] if len(extra) == 2 else None
                    out = torch.empty_like(streams[0])
                    torch.ops.infergen.engine_convolution_scan(positions, streams[0], extra[0], bias, out, self.prefix)
                    return (initial[0] if initial else None, out)
                metadata = fc.attn_metadata.get(self.prefix) if fc.attn_metadata is not None else None
                cache = self._logical_cache(self.kv_cache) if self.kv_cache else self.kv_cache
                return _convolution_forward(cache, metadata, positions, initial, streams, extra)
            if self._compiled_recurrence and self._output_only and self._out_tail is not None and self._out_dtype is not None:
                fc = _get_forward_context()
                no_compile = getattr(fc, 'no_compile_layers', None)
                if torch.compiler.is_compiling() or (no_compile is not None and self.prefix in no_compile):
                    out_dtype = (streams[0].dtype
                                 if streams and streams[0].is_floating_point() and self._out_dtype.is_floating_point
                                 else self._out_dtype)
                    out = positions.new_empty((positions.shape[0], *self._out_tail), dtype=out_dtype)
                    torch.ops.infergen.engine_recurrence_scan(
                        positions, list(initial), list(streams), list(extra), out, self.prefix,
                    )
                    return (*(None,) * len(self._logical_shapes), out)
            return self._run_engine_recurrence(positions, initial, streams, extra)

        @property
        def count(self):
            return len(self._spec['state_shapes'])

        def body(self, *args):
            return self.step(self, *args)

    return EngineScan


def engine_scan(spec, vllm_config, prefix):
    _bind_engine_scan_dispatch()
    return _get_engine_scan_cls()(spec, vllm_config, prefix)
