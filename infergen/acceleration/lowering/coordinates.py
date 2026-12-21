"""Expert banks, RoPE rounding, causal masks, and coordinate inference."""
from __future__ import annotations

from functools import lru_cache
import math

import torch
from torch import nn
from torch.fx import Graph, Node

from infergen.acceleration import emission as _em, specs as _ms, structured_region as _sr
from infergen.acceleration.lowering.graph_utils import (
    RoutedExpertMath,
    WeightedSharedExpertMath,
    _collect_ancestors,
    _output_nodes,
    _reject,
    _resolve_attr,
)
from infergen.acceleration.lowering.rope_rounding import _rope_rounding
from infergen.compiler.capture.contract import export_forward


def _sliding_window(mask):
    pending, seen, windows = [mask], set(), set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if str(node.target) == 'aten.gt.Tensor':
            right = node.args[1]
            if isinstance(right, Node) and str(right.target) == 'aten.sub.Tensor':
                window = right.args[1]
                if type(window) is int and window > 0:
                    windows.add(window)
        pending.extend(node.all_input_nodes)
    _reject(len(windows) > 1, 'unsupported mask: multiple sliding windows have no single Attention parameter')
    return next(iter(windows), None)

def _expected_causal_mask(length, dtype, window=None, inverted=False, alibi_slopes=None, scalar_zero=False):
    expected = torch.ones(1, 1, length, length, dtype=torch.bool).tril()
    if window is not None:
        pos = torch.arange(length)
        expected &= pos[None, :] > pos[:, None] - window
    if inverted:
        expected = ~expected
    if dtype != torch.bool:
        expected = torch.where(expected, 0.0 if scalar_zero else torch.zeros([], dtype=dtype), torch.finfo(dtype).min)
        if alibi_slopes is not None:
            pos = torch.arange(length)
            expected = expected + torch.tensor(alibi_slopes, dtype=dtype)[None, :, None, None] * (pos[None, :] - pos[:, None])
    return expected

def _sample_lengths(max_length, proven):
    return (sorted({n for n in (1, 2, 3, 5, 17, 257, 1024, max(1, max_length - 1), max_length) if 1 <= n <= max_length})
            if proven else range(1, max_length + 1))

def _verify_coord_loop(graph, nodes, lengths, check_fn, err_msg):
    evaluate = _em.coordinate_graph(graph, tuple(nodes))
    for length in lengths:
        values = evaluate(torch.zeros(length, dtype=torch.long))
        _reject(not check_fn(length, values), err_msg.format(length=length))

def _partitioned_coordinates(graph, tensors, dim, theta, max_length):
    _causal_coordinates(graph, tensors[-1], max_length)
    inv = 1.0 / theta ** (torch.arange(0, dim, 2, dtype=torch.int64) / dim)
    def _check(length, vals):
        angles = torch.arange(length).float()[None, :, None] * inv
        return torch.equal(vals[0], angles.sin()) and torch.equal(vals[1], angles.cos())
    _verify_coord_loop(graph, tensors[1:3], range(1, max_length + 1), _check, 'unsupported partitioned RoPE at length {length}')

class _CausalTableMath(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.register_buffer('table', table)
    def forward(self, tokens):
        length = tokens.shape[0]
        return self.table[:, :, length - length:length, :length]

def _causal_table_coordinates(graph, mask, max_length, window):
    coordinates = _em.coordinate_graph(graph, (mask,))
    boundary = {n: 'tokens' for n in graph.graph.nodes if n.op == 'placeholder'}
    for node in coordinates.graph.nodes:
        if node.op != 'get_attr':
            continue
        table = _resolve_attr(coordinates, node.target)
        if (not isinstance(table, torch.Tensor) or table.dtype != torch.bool or table.ndim != 4
                or table.shape[:2] != (1, 1) or table.shape[2] != table.shape[3] or max_length > table.shape[2]):
            continue
        positions = torch.arange(table.shape[2], device=table.device)
        expected = positions[None, :] <= positions[:, None]
        if window is not None:
            expected &= positions[None, :] > positions[:, None] - window
        if not torch.equal(table, expected[None, None]):
            continue
        source_nodes = [n for n in graph.graph.nodes if n.op == 'get_attr' and n.target == node.target]
        actual = _sr.signature(mask, {**boundary, **{n: 'mask_table' for n in source_nodes}})
        reference = export_forward(_CausalTableMath(table), (torch.zeros(8, dtype=torch.long),),
                                   dynamic_shapes=({0: torch.export.Dim('tokens', min=3, max=max(9, max_length))},), strict=False).module()
        refs = {n: 'tokens' if n.op == 'placeholder' else 'mask_table' for n in reference.graph.nodes if n.op in ('placeholder', 'get_attr')}
        if actual == _sr.signature(_output_nodes(reference)[0], refs):
            return True
    return False

class _AdditiveMaskAsBool(nn.Module):
    def __init__(self, dtype=torch.float32):
        super().__init__()
        self.dtype = dtype
    def forward(self, tokens):
        length = tokens.shape[0]
        key = (torch.arange(length, device='cpu') + 0).unsqueeze(0).unsqueeze(1).unsqueeze(2)
        query = (torch.arange(length, device='cpu') + 0).unsqueeze(0).unsqueeze(1).unsqueeze(3)
        return torch.where((key <= query).expand(1, -1, length, length), torch.zeros([], dtype=self.dtype), torch.finfo(self.dtype).min).to(torch.bool)

def _build_mask_ops(positions, t, packed, window, additive_mode, mask_dtype):
    if packed:
        groups = positions.diff(dim=-1, prepend=positions[:, :1] - 1).ne(1).cumsum(-1)
        batch = torch.arange(1, device='cpu')[:, None, None, None]
        query = (torch.arange(t, device='cpu') + 0)[None, None, :, None]
        key = (torch.arange(t, device='cpu') + 0)[None, None, None, :]
        causal = key <= query
        to_bool = lambda v: torch.ops.aten.to.dtype_layout(v, dtype=torch.bool, layout=torch.strided, device=torch.device('cpu'))
        if window is not None:
            causal = query.new_ones([], dtype=torch.bool) & to_bool(key > query - window) & to_bool(causal)
        mask = (query.new_ones([], dtype=torch.bool) & to_bool(causal) & to_bool(groups[batch, query] == groups[batch, key])).expand(1, -1, t, t)
    else:
        mask = torch.ones(1, 1, t, t, dtype=torch.bool).tril()
    if additive_mode == 'tensor_zero':
        return torch.where(mask, torch.tensor(0.0, device=mask.device, dtype=mask_dtype), torch.finfo(mask_dtype).min)
    if additive_mode == 'scalar':
        return torch.where(mask, 0.0, torch.finfo(mask_dtype).min).to(mask_dtype)
    if additive_mode == 'zeros':
        return torch.where(mask, torch.zeros([], dtype=torch.float32), torch.finfo(torch.float32).min)
    return mask

class _RopeMath(nn.Module):
    def __init__(self, inv, rope_neox, scaling=1.0, matmul=False, cast_inv=True, copy_positions=False, rope_dtype=torch.float32):
        super().__init__()
        self.register_buffer('inv', inv)
        self.rope_neox, self.scaling, self.matmul, self.cast_inv, self.copy_positions, self.rope_dtype = (
            rope_neox, scaling, matmul, cast_inv, copy_positions, rope_dtype)
    def forward(self, tokens):
        position = torch.arange(tokens.shape[0], device='cpu') + 0
        floating = lambda v: torch.ops.aten._to_copy.default(v, dtype=torch.float32) if self.copy_positions else v.float()
        if self.matmul:
            angles = (self.inv[None, :, None].expand(1, -1, 1) @ floating(position.unsqueeze(0).unsqueeze(1))).transpose(1, 2)
        else:
            inv = self.inv.to(device='cpu', dtype=torch.float32) if self.cast_inv else self.inv
            angles = floating(position.unsqueeze(0).unsqueeze(2)) * inv
        angles = torch.cat((angles, angles), -1) if self.rope_neox else angles.repeat_interleave(2, dim=-1)
        return (angles.cos() * self.scaling).to(self.rope_dtype), (angles.sin() * self.scaling).to(self.rope_dtype)

class _MaskMath(nn.Module):
    def __init__(self, packed, window=None, additive_mode=None, mask_dtype=torch.float32):
        super().__init__()
        self.packed, self.window, self.additive_mode, self.mask_dtype = packed, window, additive_mode, mask_dtype
    def forward(self, tokens):
        t = tokens.shape[0]
        return _build_mask_ops((torch.arange(t, device='cpu') + 0).unsqueeze(0), t, self.packed, self.window, self.additive_mode, self.mask_dtype)

class _CoordinateMath(nn.Module):
    def __init__(self, inv, window, additive, scaling, rope_dtype, interleaved_sections):
        super().__init__()
        self.register_buffer('inv', inv)
        self.window, self.additive, self.scaling, self.rope_dtype, self.interleaved_sections = (
            window, additive, scaling, rope_dtype, interleaved_sections)
    def forward(self, tokens):
        t = tokens.shape[0]
        grids = (torch.arange(t, device='cpu') + 0).view(1, 1, -1).expand(4, 1, -1)
        angles = torch.ops.aten._to_copy.default(grids[1:].expand(3, -1, -1).unsqueeze(3), dtype=torch.float32) * self.inv
        def interleave(value):
            first = value[0]
            for axis in (1, 2):
                lanes = slice(axis, self.interleaved_sections[axis] * 3, 3)
                first[..., lanes] = value[axis, ..., lanes]
            return torch.cat((first, first), -1)
        cos = interleave(angles.cos() * self.scaling).to(self.rope_dtype)
        sin = interleave(angles.sin() * self.scaling).to(self.rope_dtype)
        return cos, sin, _build_mask_ops(grids[0], t, True, self.window, 'zeros' if self.additive else None, torch.float32)

def _coordinate_signatures(graph, tensors, inv):
    ancestors = _collect_ancestors(tensors)
    boundary = {n: 'tokens' for n in ancestors if n.op == 'placeholder'}
    for node in ancestors:
        if node.op == 'get_attr':
            value = _resolve_attr(graph, node.target)
            if isinstance(value, torch.Tensor) and torch.equal(value, inv):
                boundary[node] = 'inv_freq'
    return tuple(_sr.signature(n, boundary) for n in tensors)

def _sig_ops(sig):
    ops, stack = set(), [sig]
    while stack:
        cur = stack.pop()
        if isinstance(cur, tuple) and cur:
            if isinstance(cur[0], str) and cur[0].startswith('aten.'):
                ops.add(cur[0])
            stack.extend(cur)
    return ops

def _fast_rope_sigs(rope_neox, scaling, matmul, cast_inv, copy_positions, rope_dtype, inv_dtype):
    if matmul or not rope_neox or (cast_inv and inv_dtype != torch.float32):
        return None
    dev = torch.device('cpu')
    ar = ('aten.arange.default', ('T',), (('device', dev), ('pin_memory', False)))
    pos_u = ('aten.unsqueeze.default', (('aten.unsqueeze.default', (ar, 0), ()), 2), ())
    pos_f = ('aten._to_copy.default', (pos_u,), (('dtype', torch.float32),)) if copy_positions else ('aten.to.dtype', (pos_u, torch.float32), ())
    ang = _ms._sig_mul(pos_f, 'inv_freq')
    cat = ('aten.cat.default', ((ang, ang), -1), ())
    cos_s = _ms._sig_mul(('aten.cos.default', (cat,), ()), scaling)
    sin_s = _ms._sig_mul(('aten.sin.default', (cat,), ()), scaling)
    if rope_dtype != torch.float32:
        cos_s = ('aten.to.dtype', (cos_s, rope_dtype), ())
        sin_s = ('aten.to.dtype', (sin_s, rope_dtype), ())
    return cos_s, sin_s

def _fast_mask_sig(packed, window, additive_mode, mask_dtype):
    if additive_mode is not None:
        return None
    dev = torch.device('cpu')
    if not packed:
        return ('aten.tril.default', (('aten.ones.default', ((1, 1, 'T', 'T'),), (('dtype', torch.bool), ('device', dev), ('pin_memory', False))),), ())
    ar_t = ('aten.arange.default', ('T',), (('device', dev), ('pin_memory', False)))
    ar_1 = ('aten.arange.default', (1,), (('device', dev), ('pin_memory', False)))
    pos = ('aten.unsqueeze.default', (ar_t, 0), ())
    q = ('aten.unsqueeze.default', (('aten.unsqueeze.default', (('aten.unsqueeze.default', (ar_t, 0), ()), 1), ()), 3), ())
    k = ('aten.unsqueeze.default', (('aten.unsqueeze.default', (('aten.unsqueeze.default', (ar_t, 0), ()), 1), ()), 2), ())
    b = ('aten.unsqueeze.default', (('aten.unsqueeze.default', (('aten.unsqueeze.default', (ar_1, 1), ()), 2), ()), 3), ())
    ones = ('aten.new_ones.default', (q, ()), (('dtype', torch.bool), ('pin_memory', False)))
    causal = ('aten.le.Tensor', (k, q), ())
    if window is not None:
        gt = ('aten.gt.Tensor', (k, ('aten.sub.Tensor', (q, window), ())), ())
        causal = ('aten.__and__.Tensor', (('aten.__and__.Tensor', (ones, gt), ()), causal), ())
    prepend = ('aten.sub.Tensor', (('aten.slice.Tensor', (pos, 1, 0, 1), ()), 1), ())
    groups = ('aten.cumsum.default', (('aten.ne.Scalar', (('aten.diff.default', (pos, 1, -1, prepend), ()), 1), ()), -1), ())
    eq = ('aten.eq.Tensor', (('aten.index.Tensor', (groups, (b, q)), ()), ('aten.index.Tensor', (groups, (b, k)), ())), ())
    return ('aten.expand.default', (('aten.__and__.Tensor', (('aten.__and__.Tensor', (ones, causal), ()), eq), ()), (1, -1, 'T', 'T')), ())

def _export_coord_sigs(module, inv, max_dim, *, decompose=False):
    ep = export_forward(module, (torch.zeros(8, dtype=torch.long),),
                        dynamic_shapes=({0: torch.export.Dim('tokens', min=3, max=max_dim)},), strict=False)
    ref = (ep.run_decompositions({}) if decompose else ep).module()
    return _coordinate_signatures(ref, _output_nodes(ref), inv)

@lru_cache(maxsize=64)
def _cached_additive_mask_as_bool_sig(dtype, max_dim):
    return _export_coord_sigs(_AdditiveMaskAsBool(dtype), torch.ones(1), max_dim)[0]

@lru_cache(maxsize=512)
def _cached_rope_math_sigs(inv_shape, inv_dtype, rope_neox, scaling, matmul, cast_inv, copy_positions, rope_dtype, max_dim):
    inv = torch.full(inv_shape, 0.123456789, dtype=inv_dtype)
    return _export_coord_sigs(_RopeMath(inv, rope_neox, scaling, matmul, cast_inv, copy_positions, rope_dtype), inv, max_dim)

@lru_cache(maxsize=256)
def _cached_mask_math_sig(packed, window, additive_mode, mask_dtype, max_dim):
    return _export_coord_sigs(_MaskMath(packed, window, additive_mode, mask_dtype), torch.ones(1), max_dim, decompose=additive_mode == 'tensor_zero')[0]

@lru_cache(maxsize=512)
def _cached_coordinate_math_sigs(inv_shape, inv_dtype, window, additive, scaling, rope_dtype, interleaved_sections, max_dim):
    inv = torch.full(inv_shape, 0.123456789, dtype=inv_dtype)
    return _export_coord_sigs(_CoordinateMath(inv, window, additive, scaling, rope_dtype, interleaved_sections), inv, max_dim, decompose=True)

def _match_mask_sig(actual, mask_dtype, window, max_dim):
    order = (False, True) if 'aten.tril.default' in _sig_ops(actual) else (True, False)
    if mask_dtype == torch.bool:
        if any((fast := _fast_mask_sig(p, window, None, torch.float32)) is not None and actual == fast for p in (True, False)):
            return True
        return any(actual == _cached_mask_math_sig(p, window, None, torch.float32, max_dim) for p in order)
    combos = ((p, mode, dt) for p in order for mode, dt in (('tensor_zero', mask_dtype), ('zeros', torch.float32), ('scalar', mask_dtype)))
    return any(actual == _cached_mask_math_sig(p, window, m, dt, max_dim) for p, m, dt in combos)

def _causal_coordinates(graph, mask, max_length, inverted=False, window=None):
    proven, max_dim = False, max(9, max_length)
    actual = _coordinate_signatures(graph, (mask,), torch.ones(1))[0]
    if inverted and window is None:
        proven = any(actual == _cached_additive_mask_as_bool_sig(dt, max_dim) for dt in (torch.float32, torch.bfloat16, torch.float16))
    elif not inverted:
        proven = _match_mask_sig(actual, mask.meta['val'].dtype, window, max_dim) or _causal_table_coordinates(graph, mask, max_length, window)
    _reject(not proven and max_length > 256, 'packed attention mask requires exhaustive contexts up to 256')
    _verify_coord_loop(
        graph, (mask,), _sample_lengths(max_length, proven),
        lambda length, vals: torch.equal(vals[0], _expected_causal_mask(length, vals[0].dtype, window, inverted)),
        'unsupported packed causal mask at length {length}',
    )

def _is_smooth_band_rope(parameters):
    return isinstance(parameters, dict) and all(
        k in parameters for k in ('factor', 'low_freq_factor', 'high_freq_factor', 'original_max_position_embeddings'))

def _rope_inv_freq(dim, theta, max_length, rope_parameters):
    inv, scaling = 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim), 1.0
    if not rope_parameters:
        return inv, scaling
    rtype = rope_parameters.get('rope_type')
    base = rope_parameters.get('rope_theta', theta)
    if _is_smooth_band_rope(rope_parameters):
        inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        factor = rope_parameters['factor']
        low_f, high_f = rope_parameters['low_freq_factor'], rope_parameters['high_freq_factor']
        old_len = rope_parameters['original_max_position_embeddings']
        low_wl, high_wl = old_len / low_f, old_len / high_f
        wavelen = 2 * math.pi / inv
        inv_scaled = torch.where(wavelen > low_wl, inv / factor, inv)
        smooth = (old_len / wavelen - low_f) / (high_f - low_f)
        smoothed = (1 - smooth) * inv_scaled / factor + smooth * inv_scaled
        is_mid = ~(wavelen < high_wl) * ~(wavelen > low_wl)
        return torch.where(is_mid, smoothed, inv_scaled), 1.0
    if rtype == 'yarn':
        original = rope_parameters.get('original_max_position_embeddings', max_length)
        factor = rope_parameters.get('factor')
        if factor is None:
            factor = float(original) / original
        def _mscale(sc, ms=1):
            return 1.0 if sc <= 1 else (0.1 * ms * math.log(sc) + 1.0)
        scaling = rope_parameters.get('attention_factor')
        if scaling is None:
            ms, ms_all = rope_parameters.get('mscale'), rope_parameters.get('mscale_all_dim')
            scaling = float(_mscale(factor, ms) / _mscale(factor, ms_all)) if (ms and ms_all) else _mscale(factor)
        beta_fast = rope_parameters.get('beta_fast') or 32
        beta_slow = rope_parameters.get('beta_slow') or 1
        low = (dim * math.log(original / (beta_fast * 2 * math.pi))) / (2 * math.log(base))
        high = (dim * math.log(original / (beta_slow * 2 * math.pi))) / (2 * math.log(base))
        if rope_parameters.get('truncate', True):
            low, high = math.floor(low), math.ceil(high)
        low, high = max(low, 0), min(high, dim - 1)
        if low == high:
            high += 0.001
        ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
        pos_freqs = base ** (torch.arange(0, dim, 2).float() / dim)
        extrap_f = 1 - ramp
        inv = (1.0 / (factor * pos_freqs)) * (1 - extrap_f) + (1.0 / pos_freqs) * extrap_f
        return inv, scaling
    if rtype == 'proportional':
        factor = rope_parameters.get('factor', 1.0)
        prop = rope_parameters.get('partial_rotary_factor', 1.0)
        rope_angles = int(prop * dim // 2)
        inv_rot = 1.0 / (base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.int64).float() / dim))
        nope_angles = dim // 2 - rope_angles
        inv = torch.cat((inv_rot, torch.zeros(nope_angles, dtype=torch.float32)), dim=0) if nope_angles > 0 else inv_rot
        return inv / factor, 1.0
    return inv, scaling

def _is_transposed_affine(module):
    return (isinstance(module, nn.Module) and type(module) is not nn.Linear
            and isinstance(getattr(module, 'weight', None), torch.Tensor) and module.weight.ndim == 2
            and isinstance(getattr(module, 'bias', None), torch.Tensor) and module.bias.ndim == 1
            and module.bias.shape[0] == module.weight.shape[1]
            and getattr(module, 'nf', None) == module.weight.shape[1])

def _prove_coordinate_signatures(actual, inv_shape, inv_dtype, rope_dtype, mask_dtype, max_dim, rope_neox, window, scaling, rope_parameters):
    proven = [False, False, False]
    sections = (rope_parameters or {}).get('mrope_section')
    if (rope_neox and (rope_parameters or {}).get('mrope_interleaved') and isinstance(sections, (list, tuple))
            and len(sections) == 3 and all(type(n) is int and n > 0 for n in sections)):
        expected = _cached_coordinate_math_sigs(inv_shape, inv_dtype, window, mask_dtype != torch.bool, scaling, rope_dtype, tuple(sections), max_dim)
        proven = [a == e for a, e in zip(actual, expected)]
    if not (proven[0] and proven[1]):
        for copy_pos in (False, True):
            fast = _fast_rope_sigs(rope_neox, scaling, False, True, copy_pos, rope_dtype, inv_dtype)
            if fast is not None:
                proven[0] = proven[0] or (actual[0] == fast[0])
                proven[1] = proven[1] or (actual[1] == fast[1])
                if proven[0] and proven[1]:
                    break
    if not (proven[0] and proven[1]):
        a_ops = _sig_ops(actual[0])
        has_mm = 'aten.bmm.default' in a_ops or 'aten.matmul.default' in a_ops
        has_cp = 'aten._to_copy.default' in a_ops
        combos = sorted(
            ((False, True, True), (True, False, True), (False, True, False), (True, False, False),
             (True, True, False), (False, False, False), (True, True, True), (False, False, True)),
            key=lambda c: (c[0] != has_mm, c[2] != has_cp),
        )
        for matmul, cast_inv, copy_pos in combos:
            exp_cos, exp_sin = _cached_rope_math_sigs(inv_shape, inv_dtype, rope_neox, scaling, matmul, cast_inv, copy_pos, rope_dtype, max_dim)
            proven[0] = proven[0] or (actual[0] == exp_cos)
            proven[1] = proven[1] or (actual[1] == exp_sin)
            if proven[0] and proven[1]:
                break
    if not proven[2]:
        proven[2] = _match_mask_sig(actual[2], mask_dtype, window, max_dim)
    return proven


def _verify_coordinate_group(graph, group, ok, max_length, inv, scaling, window, alibi_slopes, half_rope, rope_neox):
    lengths = _sample_lengths(max_length, ok)
    evaluate = _em.coordinate_graph(graph, tuple(t for _, _, t in group))
    for length in lengths:
        values = evaluate(torch.zeros(length, dtype=torch.long))
        angles = None
        for (index, name, _), value in zip(group, values):
            if index == 2:
                expected = _expected_causal_mask(length, value.dtype, window, alibi_slopes=alibi_slopes)
            else:
                if angles is None:
                    base_angles = torch.arange(length).float().view(1, length, 1) * inv
                    angles = base_angles if half_rope else (
                        torch.cat((base_angles, base_angles), dim=-1) if rope_neox else base_angles.repeat_interleave(2, dim=-1)
                    )
                expected = ((angles.cos() if index == 0 else angles.sin()) * scaling).to(value.dtype)
            if not torch.equal(value, expected):
                raise ValueError(f'unsupported {name} at length {length}: no certified engine mapping for this mask/position bias')
    return list(lengths)


def _coordinates(graph, tensors, dim, theta, max_length, rope_neox, window=None, alibi_slopes=None, half_rope=False, rope_parameters=None):
    inv, scaling = _rope_inv_freq(dim, theta, max_length, rope_parameters)
    actual = _coordinate_signatures(graph, tensors, inv)
    max_dim = max(9, max_length)
    inv_shape = tuple(inv.shape)
    inv_dtype = inv.dtype
    rope_dtype = tensors[0].meta['val'].dtype
    mask_dtype = tensors[-1].meta['val'].dtype
    with torch.no_grad():
        proven = _prove_coordinate_signatures(
            actual, inv_shape, inv_dtype, rope_dtype, mask_dtype, max_dim, rope_neox, window, scaling, rope_parameters,
        )
    names = ('cos', 'sin', 'mask')
    unmatched = [name for name, ok in zip(names, proven) if not ok]
    if unmatched and max_length > 256:
        raise ValueError('coordinate structure not certified for ' + ', '.join(unmatched) + '; these paths require exhaustive contexts up to 256')
    checked = {}
    with torch.no_grad():
        by_ok = {}
        for index, (name, tensor, ok) in enumerate(zip(names, tensors, proven)):
            by_ok.setdefault(ok, []).append((index, name, tensor))
        for ok, group in by_ok.items():
            lengths = _verify_coordinate_group(
                graph, group, ok, max_length, inv, scaling, window, alibi_slopes, half_rope, rope_neox,
            )
            for _, name, _ in group:
                checked[name] = dict(structural=ok, lengths=lengths)
    return dict(checked, attention_scaling=scaling)

def _verify_complex_coordinates(graph, tensors, dim, rope_theta, max_length, label):
    _reject(max_length > 256, f'{label} coordinates require exhaustive contexts up to 256')
    inv = 1.0 / rope_theta ** (torch.arange(0, dim, 2).float() / dim)
    def _check(length, vals):
        angles = torch.arange(length).float().view(1, length, 1) * inv
        causal = _expected_causal_mask(length, vals[1].dtype, scalar_zero=True)
        return torch.equal(vals[0], torch.polar(torch.ones_like(angles), angles)) and torch.equal(vals[1], causal)
    _verify_coord_loop(graph, tensors, range(1, max_length + 1), _check, f'unsupported {label} coordinates at length {{length}}')

def _verify_arange_positions(graph, node, max_length, err_msg):
    _verify_coord_loop(
        graph, (node,), range(1, max_length + 1),
        lambda length, vals: torch.equal(vals[0], torch.arange(length).unsqueeze(0)),
        err_msg,
    )

def _alibi_slopes(graph, mask, heads):
    if mask.meta['val'].dtype == torch.bool:
        return None
    value, = _em.coordinate_graph(graph, (mask,))(torch.zeros(2, dtype=torch.long))
    if value.shape != (1, heads, 2, 2):
        return None
    slopes = -value[0, :, 1, 0]
    if not bool(torch.isfinite(slopes).all()) or not bool((slopes >= 0).all()):
        return None
    return slopes.tolist() if bool((slopes != 0).any()) else None

def _emission_reference(graph, members, output, tensors, example, kind, native, *, coordinate_roles=None):
    region, env, scalars = Graph(), {}, []
    member_set = members if isinstance(members, (set, frozenset)) else set(members)
    for i, node in enumerate(tensors):
        env[node] = region.placeholder(f'arg{i}')
    def copy_node(node):
        if node not in env:
            value = node.meta.get('val')
            if node not in member_set and isinstance(value, (torch.SymInt, torch.SymBool)):
                env[node] = region.placeholder(f'scalar{len(scalars)}')
                scalars.append((value.node.expr, bool if isinstance(value, torch.SymBool) else int))
            else:
                env[node] = region.node_copy(node, copy_node)
        return env[node]
    region.output(torch.fx.map_arg(output, copy_node))
    mode = ('direct' if isinstance(native, (RoutedExpertMath, WeightedSharedExpertMath)) or kind == 'prefix_attention'
            else 'named_attention' if isinstance(native, _ms.SharedKVAttentionMath)
            else 'token_routed_moe' if isinstance(native, _ms.TokenRoutedMoEMath) else 'default')
    coordinates = None
    if len(tensors) > 1 and kind in ('attention', 'routed_attention', 'sparse_attention', 'dense_mla', 'block_sparse_attention'):
        coordinate_nodes = tensors[1:4] if isinstance(native, _ms.SharedKVAttentionMath) else tensors[1:]
        _reject(coordinate_roles is None, 'attention region requires explicit certified coordinate roles')
        roles = tuple(coordinate_roles[:len(coordinate_nodes)])
        ccache = graph.meta.setdefault('_coord_mod_cache', {})
        ckey = (tuple(coordinate_nodes), roles)
        if (coordinates := ccache.get(ckey)) is None:
            coordinates = ccache[ckey] = _em.EmissionCoordinates(graph, coordinate_nodes, roles)
    return _em.EmissionReference((graph, region), coordinates, example, tensors[0].meta['val'].ndim, kind, scalars, native, mode=mode)

