"""Row chunking, lazy pool bank, and O(1) lazy static bank."""

import torch

from infergen import state as paged_state
from infergen.compiler.analysis.stream_rules import expression

from infergen.compiler.program.context import (
    LAYER_PATH,
    _FAST_OP_MAP,
    _FAST_KWARG_OPS,
    _static,
    _replay_layout,
)

class Unattributable(Exception):
    def __init__(self, item, owners, stacks):
        self.item, self.owners, self.stacks = item, owners, stacks
        super().__init__(
            f'{item}: {("belongs to layers " + ", ".join(map(str, owners))) if owners else "names no layer"}'
            f' -- a stage assignment needs exactly one, and the module stacks this item came from are {stacks}')

def layer_of(stack):
    found = None
    for key, value in (stack.items() if isinstance(stack, dict) else enumerate(stack or ())):
        texts = ([key] if isinstance(key, str) else []) + (
            [value] if isinstance(value, str) else
            [value[0]] if isinstance(value, (tuple, list)) and value and isinstance(value[0], str) else [])
        for text in texts:
            for match in LAYER_PATH.finditer(text):
                found = int(match.group(1))
    return found

def _plan_extent(dimension):
    return expression(dimension) if isinstance(dimension, (torch.SymInt, torch.SymFloat, torch.SymBool)) else int(dimension)

def _fast_op(op_name, target, has_kwargs, kwarg_keys=()):
    if not has_kwargs:
        return _FAST_OP_MAP.get(op_name, target)
    entry = _FAST_KWARG_OPS.get(op_name)
    return entry[0] if entry is not None and entry[1].issuperset(kwarg_keys) else target

def _get_general_conv_weights(detail, dtype, device):
    cache_key = (dtype, device, 'general')
    w_cache = detail.setdefault('_conv_weight_cache', {})
    if (entry := w_cache.get(cache_key)) is not None:
        return entry
    w_3d = detail['weights'].to(dtype=dtype, device=device).contiguous()
    b_vec = None if detail['bias'] is None else detail['bias'].to(dtype=dtype, device=device).reshape(int(w_3d.shape[0])).contiguous()
    entry = (w_3d, b_vec)
    w_cache[cache_key] = entry
    return entry

def _apply_general_conv_taps(detail, fetch_row, layout_axes, err_suffix=''):
    ch_axis = detail['channel_axis']
    rows = []
    for offset in detail['offsets']:
        row, _ = _replay_layout(fetch_row(offset), detail['layout'], layout_axes)
        if ch_axis >= row.ndim:
            raise ArithmeticError(f'Tap frame lost the channel axis{err_suffix}')
        rows.append(row)
    stacked = torch.stack(rows, dim=-1)
    moved = stacked.movedim((ch_axis, -1), (-2, -1))
    lead = moved.shape[:-2]
    in_ch, k_taps = int(moved.shape[-2]), int(moved.shape[-1])
    w_3d, b_vec = _get_general_conv_weights(detail, moved.dtype, moved.device)
    conv_out = torch.nn.functional.conv1d(
        moved.reshape(-1, in_ch, k_taps).contiguous(), w_3d, b_vec, groups=detail['groups'],
    )
    return conv_out.reshape(*lead, int(w_3d.shape[0])).movedim(-1, ch_axis)

def _apply_taps(detail, fetch_row, layout_axes, err_suffix=''):
    if detail.get('conv_general'):
        return _apply_general_conv_taps(detail, fetch_row, layout_axes, err_suffix)
    channels, ch_axis, total = detail['weights'].shape[0], detail['channel_axis'], None
    for tap, offset in enumerate(detail['offsets']):
        row, _ = _replay_layout(fetch_row(offset), detail['layout'], layout_axes)
        if ch_axis >= row.ndim:
            raise ArithmeticError(f'Tap frame lost the channel axis{err_suffix}')
        shape = [channels if i == ch_axis else 1 for i in range(row.ndim)]
        tap_val = row * detail['weights'][:, tap].reshape(shape).to(dtype=row.dtype, device=row.device)
        total = tap_val if total is None else total + tap_val
    if detail['bias'] is not None and total is not None:
        total = total + detail['bias'].reshape([channels if i == ch_axis else 1 for i in range(total.ndim)]).to(dtype=total.dtype, device=total.device)
    return total

def _replay_layout_axis(ndim, layout, track_axis):
    axes = list(range(ndim))
    for node in reversed(layout or ()):
        name, args = str(node.target), node.args
        if name in ('aten.t.default', 'aten.t'):
            axes[0], axes[1] = axes[1], axes[0]
        elif name == 'aten.permute.default':
            dims = _static(args[1])
            axes = [axes[int(d) % len(axes)] for d in dims]
        elif name == 'aten.transpose.int':
            a, b = int(_static(args[1])) % len(axes), int(_static(args[2])) % len(axes)
            axes[a], axes[b] = axes[b], axes[a]
        elif name == 'aten.unsqueeze.default':
            ax = int(_static(args[1])) % (len(axes) + 1)
            axes.insert(ax, -1)
        elif name == 'aten.select.int':
            ax = int(_static(args[1])) % len(axes)
            if axes[ax] == track_axis:
                return None
            axes.pop(ax)
        elif name in ('aten.squeeze.dim', 'aten.squeeze.dims'):
            saxes = args[1] if name == 'aten.squeeze.dim' else _static(args[1])
            saxes = (saxes,) if isinstance(saxes, int) else tuple(int(v) for v in saxes)
            saxes = sorted({a % len(axes) for a in saxes}, reverse=True)
            for ax in saxes:
                if axes[ax] == track_axis:
                    return None
                axes.pop(ax)
        else:
            return None
    try:
        return axes.index(track_axis)
    except ValueError:
        return None


def _fetch_bound_slice(src_t, axis, pos, offset, B):
    limit = src_t.shape[axis]
    start = pos + offset
    end = start + B
    if 0 <= start and end <= limit:
        return src_t.narrow(axis, start, B)
    if end <= 0 or start >= limit:
        return torch.zeros([B if i == axis else s for i, s in enumerate(src_t.shape)],
                           dtype=src_t.dtype, device=src_t.device)
    parts = []
    if start < 0:
        parts.append(torch.zeros([-start if i == axis else s for i, s in enumerate(src_t.shape)],
                                 dtype=src_t.dtype, device=src_t.device))
    lo, hi = max(0, start), min(limit, end)
    parts.append(src_t.narrow(axis, lo, hi - lo))
    if end > limit:
        parts.append(torch.zeros([end - limit if i == axis else s for i, s in enumerate(src_t.shape)],
                                 dtype=src_t.dtype, device=src_t.device))
    return torch.cat(parts, dim=axis)


def _source_bound_row_chunk(src_t, detail, pos, B):
    axis, offsets = detail['axis'], detail.get('offsets')
    if not offsets:
        raw = _fetch_bound_slice(src_t, axis, pos, detail['offset'], B)
        return _replay_layout(raw, detail['layout'])[0] if detail['layout'] else raw
    return _apply_taps(detail, lambda off: _fetch_bound_slice(src_t, axis, pos, off, B), (axis,))


def _get_ordered_conv_weights(detail, dtype, device, *, contiguous_taps: bool = True):
    """Cache ordered depthwise-conv1d (w_mat [C, K], b_vec [C] | None, tap_idx | None)."""
    cache_key = (dtype, device, contiguous_taps)
    w_cache = detail.setdefault('_conv_weight_cache', {})
    if (entry := w_cache.get(cache_key)) is not None:
        return entry
    offsets, w_src = detail['offsets'], detail['weights']
    channels, k_taps, max_off = int(w_src.shape[0]), len(offsets), max(offsets)
    if contiguous_taps:
        tap_idx = None
        w_mat = torch.empty((channels, k_taps), dtype=dtype, device=device)
        for tap, offset in enumerate(offsets):
            w_mat[:, max_off - offset] = w_src[:, tap].to(dtype=dtype, device=device)
        w_mat = w_mat.contiguous()
    else:
        tap_idx = torch.tensor([max_off - off for off in offsets], dtype=torch.int64, device=device)
        w_mat = w_src.to(dtype=dtype, device=device).contiguous()
    b_vec = (
        None if detail['bias'] is None
        else detail['bias'].to(dtype=dtype, device=device).reshape(channels).contiguous()
    )
    entry = (w_mat, b_vec, tap_idx)
    w_cache[cache_key] = entry
    return entry


def _eval_padded_source_row(padded, detail, axis, B, *, check_channel_axis: bool = True):
    """Evaluate shifted or causal depthwise-conv1d source_row over an already-padded tensor."""
    offsets = detail.get('offsets')
    max_off = max(offsets) if offsets else detail['offset']
    if not offsets:
        raw = padded.narrow(axis, max_off - detail['offset'], B)
        return _replay_layout(raw, detail['layout'])[0] if detail.get('layout') else raw
    if detail.get('conv_general'):
        channel_axis = detail['channel_axis']
        out_t_axis = _replay_layout_axis(padded.ndim, detail['layout'], axis)
        if out_t_axis is not None and out_t_axis != channel_axis:
            full_row, _ = _replay_layout(padded, detail['layout'], (axis,))
            if check_channel_axis and channel_axis >= full_row.ndim:
                raise ArithmeticError('Tap frame lost the channel axis')
            w_3d, b_vec = _get_general_conv_weights(detail, full_row.dtype, full_row.device)
            moved = full_row.movedim((channel_axis, out_t_axis), (-2, -1))
            lead = moved.shape[:-2]
            conv_in = moved.reshape(-1, int(moved.shape[-2]), int(moved.shape[-1])).contiguous()
            conv_out = torch.nn.functional.conv1d(conv_in, w_3d, b_vec, dilation=detail['dilation'], groups=detail['groups'])
            return conv_out.reshape(*lead, int(w_3d.shape[0]), B).movedim((-2, -1), (channel_axis, out_t_axis))
        return _apply_taps(detail, lambda off: padded.narrow(axis, max_off - off, B), (axis,))
    channels, channel_axis, k_taps = int(detail['weights'].shape[0]), detail['channel_axis'], len(offsets)
    if max_off == k_taps - 1 and len(set(offsets)) == k_taps:
        out_t_axis = _replay_layout_axis(padded.ndim, detail['layout'], axis)
        if out_t_axis is not None and out_t_axis != channel_axis:
            full_row, _ = _replay_layout(padded, detail['layout'], (axis,))
            if check_channel_axis and channel_axis >= full_row.ndim:
                raise ArithmeticError('Tap frame lost the channel axis')
            w_mat, b_vec, _ = _get_ordered_conv_weights(detail, full_row.dtype, full_row.device, contiguous_taps=True)
            if B == 1:
                b1_shape = [1] * full_row.ndim
                b1_shape[channel_axis], b1_shape[out_t_axis] = channels, k_taps
                w_b1 = (w_mat.transpose(0, 1) if out_t_axis < channel_axis else w_mat).reshape(b1_shape)
                total = (full_row * w_b1).sum(dim=out_t_axis, keepdim=True)
                if b_vec is not None:
                    total = total + b_vec.reshape([channels if i == channel_axis else 1 for i in range(full_row.ndim)])
                return total
            moved = full_row.movedim((channel_axis, out_t_axis), (-2, -1))
            lead = moved.shape[:-2]
            conv_in = moved.reshape(-1, channels, moved.shape[-1]).contiguous()
            conv_out = torch.nn.functional.conv1d(conv_in, w_mat.unsqueeze(1), b_vec, groups=channels)
            return conv_out.reshape(*lead, channels, B).movedim((-2, -1), (channel_axis, out_t_axis))
    return _apply_taps(detail, lambda off: padded.narrow(axis, max_off - off, B), (axis,))


def _source_row_chunk(owner, base_val, detail, B, base_axis=None):
    axis = detail['axis'] if base_axis is None else base_axis
    ring, offsets = owner.row_rings[detail['source'].name], detail.get('offsets')
    if B == 1 and not offsets:
        off = detail['offset']
        if off == 0:
            row = base_val
        elif (idx := len(ring) - off) >= 0:
            row = ring[idx]
        else:
            fill = detail.get('fill')
            row = fill.to(device=base_val.device, dtype=base_val.dtype) if fill is not None else torch.zeros_like(base_val)
        return _replay_layout(row, detail['layout'])[0] if detail['layout'] else row
    max_off = max(offsets) if offsets else detail['offset']
    if max_off == 0:
        padded = base_val
    else:
        have, parts = len(ring), []
        if have < max_off:
            need, fill = max_off - have, detail.get('fill')
            if fill is not None:
                f = fill.to(device=base_val.device, dtype=base_val.dtype)
                parts.append(f.expand(*[need if i == axis else s for i, s in enumerate(f.shape)]) if need > 1 else f)
            else:
                parts.append(torch.zeros([need if i == axis else s for i, s in enumerate(base_val.shape)],
                                         dtype=base_val.dtype, device=base_val.device))
        if have > 0:
            parts.extend(ring[-max_off:] if have > max_off else ring)
        padded = torch.cat((*parts, base_val), dim=axis)
    return _eval_padded_source_row(padded, detail, axis, B)

def _update_row_rings(owner, base_vals, B):
    for base_name, val, axis, span in base_vals:
        ring, take = owner.row_rings[base_name], min(B, span)
        if take >= span:
            ring.clear()
        elif len(ring) + take > span:
            del ring[:len(ring) + take - span]
        for idx in range(B - take, B):
            ring.append(val.narrow(axis, idx, 1).detach().clone())

class _LazyPoolBank(dict):
    """Dict view over Program.bank that materializes pooled KV slots only on demand."""
    __slots__ = ('_owner', '_lazy', '_mat_stamps')

    def __init__(self, owner, initial=(), lazy=()):
        super().__init__(initial)
        self._owner, self._lazy, self._mat_stamps = owner, set(lazy), {}

    def _clear_key(self, name):
        dict.pop(self, name, None)
        self._mat_stamps.pop(name, None)

    def mark_lazy(self, name):
        if name not in self._lazy:
            self._clear_key(name)
            self._lazy.add(name)

    def drop_key(self, name):
        self._clear_key(name)
        self._lazy.discard(name)

    def _materialize(self, name):
        if name not in self._lazy:
            raise KeyError(name)
        self._lazy.discard(name)
        owner, pool = self._owner, self._owner._pool
        if pool is not None and name in owner._pool_slots and (geom := owner._pool_slots[name])['rows'] > 0:
            val, _ = paged_state.bank_view(pool.pools, geom)
            dict.__setitem__(self, name, val)
            is_pool = val.untyped_storage().data_ptr() == pool.pools[name].untyped_storage().data_ptr()
            self._mat_stamps[name] = (
                pool._req_seq.get((owner._pool_request, name), 0), id(val), None if is_pool else val._version,
                val.untyped_storage(), val.dtype, val.device, val.shape, val.stride(), val.storage_offset())
            return val
        raise KeyError(name)

    def _materialize_all(self):
        for name in list(self._lazy):
            self._materialize(name)

    def __contains__(self, key):
        return dict.__contains__(self, key) or key in self._lazy

    def __len__(self):
        return dict.__len__(self) + len(self._lazy)

    def __iter__(self):
        yield from dict.__iter__(self)
        yield from self._lazy

    def __getitem__(self, key):
        return dict.__getitem__(self, key) if dict.__contains__(self, key) else self._materialize(key)

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        return self._materialize(key) if key in self._lazy else default

    def __setitem__(self, key, val):
        self._lazy.discard(key)
        self._mat_stamps.pop(key, None)
        dict.__setitem__(self, key, val)

    def __delitem__(self, key):
        self._mat_stamps.pop(key, None)
        self._lazy.discard(key) if key in self._lazy else dict.__delitem__(self, key)

    def pop(self, key, *args):
        if key in self._lazy:
            val = self._materialize(key)
            self._clear_key(key)
            return val
        self._mat_stamps.pop(key, None)
        return dict.pop(self, key, *args)

    def keys(self):
        return {*dict.keys(self), *self._lazy} if self._lazy else dict.keys(self)

    def items(self):
        self._materialize_all()
        return dict.items(self)

    def values(self):
        self._materialize_all()
        return dict.values(self)

    def copy(self, owner=None):
        out = _LazyPoolBank(self._owner if owner is None else owner, dict.items(self), self._lazy)
        out._mat_stamps.update(self._mat_stamps)
        return out


def _make_wake_dict_method(dict_fn):
    def _method(self, *args, **kwargs):
        if self._cg_active:
            self._cg_owner._cuda_decoder.materialize_cg_fast()
        return dict_fn(self, *args, **kwargs)
    return _method


class _LazyStaticBank(dict):
    """O(1) tamper-evident bank for steady-state CUDA-Graph decode; materializes views on any external access."""
    __slots__ = ('_cg_owner', '_cg_active')

    def __init__(self, owner, base_items=()):
        super().__init__(base_items)
        self._cg_owner = owner
        self._cg_active = True

    def _wake(self):
        if self._cg_active:
            self._cg_owner._cuda_decoder.materialize_cg_fast()

    def copy(self):
        self._wake()
        return dict(self)


for _mname in (
    '__contains__', '__len__', '__iter__', '__getitem__', 'get', '__setitem__',
    '__delitem__', 'pop', 'clear', 'update', 'setdefault', 'keys', 'items',
    'values', '__eq__', '__repr__',
):
    setattr(_LazyStaticBank, _mname, _make_wake_dict_method(getattr(dict, _mname)))


class _LazyStaticStates(_LazyStaticBank):
    """O(1) tamper-evident states dict for steady-state CUDA-Graph decode."""
    __slots__ = ()


def _static_bound_taps(detail, tap_vals):
    it = iter(tap_vals)
    return _apply_taps(detail, lambda _off: next(it), (detail['axis'],))


_PEEP_EXTERNAL = object()

