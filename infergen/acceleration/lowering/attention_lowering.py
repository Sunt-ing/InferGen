"""Packed and standard attention lowering helpers."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
import math
from typing import Any

import torch
from torch import nn
from torch.fx import Node

from infergen.acceleration import emission as _em, specs as _ms, structured_region as _sr
from infergen.acceleration.lowering.coordinates import (
    _alibi_slopes,
    _causal_coordinates,
    _coordinate_signatures,
    _coordinates,
    _is_smooth_band_rope,
    _partitioned_coordinates,
    _sliding_window,
    _verify_arange_positions,
    _verify_coord_loop,
)
from infergen.acceleration.lowering.graph_utils import _reject, _resolve_attr, _tril_mask
from infergen.acceleration.lowering.invocations import _attention_contract_gap, _module_rope_params


@dataclass(frozen=True)
class AttentionLoweringContext:
    graph: Any
    module: nn.Module
    path: str
    members: list[Node]
    output: Node
    tensors: list[Node]
    boundary: dict[Node, Any]
    x: torch.Tensor
    seq_len: int
    time: Any
    rope_theta: float
    max_length: int
    max_position: int
    checked_coordinates: dict[Any, Any]
    reference_signature: Any
    aliases: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _StandardAttnSetup:
    tensors: list[Node]
    boundary: dict[Node, Any]
    ps_spec: dict[str, Any] | None
    d: int
    layout: str | None
    no_rope: bool
    rotary_dim: int
    coordinate_dim: int
    rope_chunk: bool
    cos: torch.Tensor
    actual: Any
    scale: float
    softcap: Any
    eager: bool
    mask: torch.Tensor
    norm_names: tuple[str, str]
    norms: tuple[bool, ...]
    projection_norm: bool


def _fast_norm_sig(reference, x_dtype, *, inp='x', prefix=''):
    if reference.layer_norm is not False or reference.flatten_width is not None or reference.bias is not None or reference.centered:
        return None
    eps = torch.finfo(x_dtype).eps if reference.eps is None else reference.eps
    return _ms._sig_rms_norm(inp, x_dtype, eps, None if reference.weight is None else f'{prefix}weight')


def _fast_attention_sig(native, module, x_shape, x_dtype, cos_dtype):
    if (native.layout is not None or native.eager or native.softcap is not None or native.no_rope
            or native.rope_neox is not True or native.rotary_dim != native.dim or native.value_dim != native.dim
            or native.value_scale is not None or native.key_multiplier is not None or native.rope_repeat
            or native.rope_chunk or native.output_gate or native.sinks is not None or native.dynamic_bias
            or native.position_scaling is not None or native.norm_post_rope or native.norm_after == 'projection'
            or not isinstance(native.attn_sub_norm, nn.Identity) or len(x_shape) != 3 or x_dtype != cos_dtype):
        return None
    if not all(_ms._is_plain_linear(getattr(module, n)) for n in ('q_proj', 'k_proj', 'v_proj', native.output)):
        return None
    b = int(x_shape[0])
    d = native.dim
    h = native.q_width // d
    kv_h = native.kv_width // d
    groups = native.groups
    lin = lambda n, inp: _ms._sig_linear(inp, n, getattr(module, n))
    q = ('aten.reshape.default', (lin('q_proj', 'x'), (b, 'T', h, d)), ())
    k = ('aten.reshape.default', (lin('k_proj', 'x'), (b, 'T', kv_h, d)), ())
    v = ('aten.transpose.int', (('aten.reshape.default', (lin('v_proj', 'x'), (b, 'T', kv_h, d)), ()), 1, 2), ())
    qn = getattr(native, native.norm_names[0])
    kn = getattr(native, native.norm_names[1])
    if not isinstance(qn, nn.Identity):
        if native.norm_after:
            q = _fast_norm_sig(qn, x_dtype, inp=('aten.transpose.int', (q, 1, 2), ()), prefix=f'{native.norm_names[0]}.')
            k = _fast_norm_sig(kn, x_dtype, inp=('aten.transpose.int', (k, 1, 2), ()), prefix=f'{native.norm_names[1]}.')
        else:
            q = _fast_norm_sig(qn, x_dtype, inp=q, prefix=f'{native.norm_names[0]}.')
            k = _fast_norm_sig(kn, x_dtype, inp=k, prefix=f'{native.norm_names[1]}.')
            if q is not None and k is not None:
                q = ('aten.transpose.int', (q, 1, 2), ())
                k = ('aten.transpose.int', (k, 1, 2), ())
        if q is None or k is None:
            return None
    else:
        q = ('aten.transpose.int', (q, 1, 2), ())
        k = ('aten.transpose.int', (k, 1, 2), ())
    cos_u = ('aten.unsqueeze.default', ('cos', 1), ())
    sin_u = ('aten.unsqueeze.default', ('sin', 1), ())
    half = d // 2
    q = _ms._sig_rotary_neox(q, cos_u, sin_u, half)
    k = _ms._sig_rotary_neox(k, cos_u, sin_u, half)
    if groups != 1:
        k = _ms._sig_repeat_heads(k, b, kv_h, groups, h, d)
        v = _ms._sig_repeat_heads(v, b, kv_h, groups, h, d)
    sdpa = ('aten.scaled_dot_product_attention.default', (q, k, v, 'mask'), (('scale', native.scale),))
    out = ('aten.reshape.default', (('aten.transpose.int', (sdpa, 1, 2), ()), (b, 'T', h * d)), ())
    return lin(native.output, out)


def _resolve_packed_features(module, path, members, d, partitioned, bmm, alibi_matmul):
    if partitioned:
        divisor = module.scale_attn
        _reject(not isinstance(divisor, (int, float)) or not math.isfinite(divisor) or divisor <= 0,
                f'{path}: partitioned attention requires a positive static divisor')
        scale, softcap, eager = 1.0 / divisor, None, False
    elif len(bmm) == 1:
        scale, softcap, eager = bmm[0].kwargs.get('alpha', 1.0), None, True
    else:
        scale, softcap, eager = _ms.attention_features(members, d, module)
    _reject(softcap is not None or (eager and not bmm and not alibi_matmul),
            f'{path}: packed eager logits have no certified engine mapping')
    return scale


def _bind_packed_lifted_indices(graph, members, boundary, path):
    for node in members:
        if str(node.target) != 'aten.lift_fresh_copy.default' or node.args[0].op != 'get_attr':
            continue
        constant = node.args[0]
        value = _resolve_attr(graph, constant.target)
        for idx, offset in enumerate((-2, -1)):
            if not isinstance(value, nn.Parameter) and value.dtype == torch.int64 and torch.equal(value, torch.tensor([offset])):
                boundary[constant] = ('weight', f'lifted_tensor_{idx}')
                break
        else:
            _reject(any(str(u.target) == 'aten.index.Tensor' for u in node.users), f'{path}: unsupported packed QKV index constant')


def _packed_candidate_styles(module, partitioned, alibi_matmul, alibi_bmm, bmm, no_rope):
    if partitioned:
        return ('partitioned_qvk',)
    if alibi_matmul:
        return ('contiguous_alibi',)
    if bmm:
        return ('head_alibi_bmm' if alibi_bmm else 'head_rotary_bmm',)
    if no_rope:
        return ('head_split', 'contiguous_split')
    extra = ('contiguous_sizes',) if isinstance(getattr(module, 'clip_qkv', None), (int, float)) else ()
    return ('head_chunk', 'head_select', 'head_select_reshape', 'contiguous_select', 'grouped_select', 'contiguous_slice', *extra)


def _match_packed_attention_style(req: AttentionLoweringContext, d, rd, scale, bmm, partitioned, alibi_bmm, alibi_matmul, no_rope):
    module = req.module
    path = req.path
    boundary = req.boundary
    actual = _sr.signature(req.output, boundary, path + '.')
    cos = torch.zeros(1, req.seq_len, rd)
    mask = _tril_mask(req.seq_len)
    styles = _packed_candidate_styles(module, partitioned, alibi_matmul, alibi_bmm, bmm, no_rope)
    rope_dyn = ({1: req.time}, {1: req.time}, {1: req.time}, {2: req.time, 3: req.time})
    mask_dyn = ({1: req.time}, {2: req.time, 3: req.time})
    for style in styles:
        native = (_ms.BmmPackedAttentionMath if bmm else _ms.HeadPackedAttentionMath)(module, style, scale)
        h = native.heads
        kv = native.kv_heads
        if not isinstance(getattr(getattr(module, native.projection), 'weight', None), torch.Tensor):
            reason = _attention_contract_gap(req.members, req.tensors)
            raise ValueError(f'{path}: {reason or "packed projection contains non-linear or recurrent state; one linear QKV weight is required"}')
        if style.startswith('head_') or partitioned or alibi_matmul:
            required = 3 * h * d
        elif style in ('grouped_select', 'contiguous_slice', 'contiguous_sizes'):
            required = (h + 2 * kv) * d
        else:
            required = (h + 2) * d
        if getattr(module, native.projection).weight.shape[0] != required:
            continue
        if partitioned:
            if h % 4 or kv != h or len(req.tensors) != 4:
                continue
            boundary = dict(zip(req.tensors, ('x', 'sin', 'cos', 'mask')))
            half = torch.zeros(1, req.seq_len, rd // 2)
            actual = _sr.signature(req.output, boundary, path + '.')
            expected = req.reference_signature(native, (req.x, half, half.clone(), torch.zeros(1, 1, req.seq_len, req.seq_len)), rope_dyn)
        elif alibi_bmm:
            alibi = torch.zeros(h, 1, req.seq_len)
            amask = torch.zeros(1, 1, req.seq_len, req.seq_len, dtype=torch.bool if alibi_matmul else torch.float32)
            raw_expected = req.reference_signature(native, (req.x, alibi, amask), ({1: req.time}, {2: req.time}, {2: req.time, 3: req.time}))
            expected = _sr.rename_boundary(_sr.rename_boundary(raw_expected, 'sin', 'mask'), 'cos', 'alibi')
            boundary = dict(zip(req.tensors, ('x', 'alibi', 'mask')))
            actual = _sr.signature(req.output, boundary, path + '.')
        elif no_rope:
            class NoRope(_ms.HeadPackedAttentionMath):
                def forward(self, x, mask):
                    return _ms.HeadPackedAttentionMath.forward(self, x, None, None, mask)
            native = NoRope(module, style, scale)
            expected = _sr.rename_boundary(req.reference_signature(native, (req.x, mask), mask_dyn), 'cos', 'mask')
            boundary = dict(zip(req.tensors, ('x', 'mask')))
            actual = _sr.signature(req.output, boundary, path + '.')
        else:
            expected = req.reference_signature(native, (req.x, cos, cos.clone(), mask), rope_dyn)
        if actual == expected:
            return style, native, expected, boundary
    raise ValueError(f'{path}: packed QKV layout or attention arithmetic has no certified engine mapping')


def _verify_packed_coordinates(req: AttentionLoweringContext, rd, alibi_bmm, alibi_matmul, no_rope, partitioned):
    if no_rope:
        ckey = ('packed', _coordinate_signatures(req.graph, tuple(req.tensors[1:]), torch.ones(1)), alibi_matmul)
        if ckey not in req.checked_coordinates:
            _causal_coordinates(req.graph, req.tensors[-1], req.max_length, inverted=alibi_matmul)
            slopes = None
            if alibi_bmm:
                sample, = _em.coordinate_graph(req.graph, (req.tensors[1],))(torch.zeros(2, dtype=torch.long))
                slopes = sample[:, 0, 1] - sample[:, 0, 0] if alibi_matmul else sample[:, 0, 1]
                _verify_coord_loop(
                    req.graph, (req.tensors[1],), range(1, req.max_length + 1),
                    lambda length, vals: torch.equal(vals[0], slopes[:, None, None] * (torch.arange(length) - (length - 1 if alibi_matmul else 0))),
                    f'{req.path}: unverified packed ALiBi coordinates',
                )
                slopes = slopes.tolist()
            req.checked_coordinates[ckey] = slopes
        return req.checked_coordinates[ckey]
    if partitioned:
        _partitioned_coordinates(req.graph, req.tensors, rd, req.rope_theta, req.max_length)
    else:
        _coordinates(req.graph, tuple(req.tensors[1:]), rd, req.rope_theta, req.max_length, True)
    return None


def _packed_qkv_chunks(match, rows, h, kv, d):
    indices = torch.arange(rows)
    if match == 'partitioned_qvk':
        q, v, k = indices.view(4, -1).chunk(3, dim=-1)
        return q, k, v
    if match.startswith('head_'):
        return indices.view(h, 3, d).unbind(1)
    if match == 'grouped_select':
        grouped = indices.view(kv, h // kv + 2, d)
        return grouped[:, :-2], grouped[:, -2], grouped[:, -1]
    return indices.split((h * d, kv * d, kv * d))


def _lower_packed_attention(req: AttentionLoweringContext):
    module = req.module
    path = req.path
    _reject(req.x.ndim != 3, f'{path}: attention lowering requires rank-3 (B, T, D) hidden states, got shape {tuple(req.x.shape)}')
    d = getattr(module, 'head_dim', getattr(module, 'head_size', None))
    default_rd = int(d * getattr(getattr(module, 'config', None), 'partial_rotary_factor', 1.0))
    rd = getattr(module, 'rotary_dim', None) or getattr(module, 'rotary_ndims', default_rd)
    partitioned = hasattr(module, 'scale_attn') and hasattr(module, 'embed_positions')
    alibi_bmm = len(req.tensors) == 3
    no_rope = len(req.tensors) in (2, 3)
    _reject(len(req.tensors) not in (2, 3, 4), f'{path}: packed attention requires certified positions and a causal mask')
    bmm = [n for n in req.members if str(n.target) == 'aten.baddbmm.default']
    alibi_matmul = alibi_bmm and not bmm and not partitioned
    scale = _resolve_packed_features(module, path, req.members, d, partitioned, bmm, alibi_matmul)
    _bind_packed_lifted_indices(req.graph, req.members, req.boundary, path)
    match, native, expected, boundary = _match_packed_attention_style(
        req, d, rd, scale, bmm, partitioned, alibi_bmm, alibi_matmul, no_rope,
    )
    slopes = _verify_packed_coordinates(req, rd, alibi_bmm, alibi_matmul, no_rope, partitioned)
    projection = getattr(module, native.projection)
    out = getattr(module, native.output)
    for linear in (projection, out):
        _ms.certify_linear(linear, req.time, req.seq_len)
    _reject(out.weight.shape != (projection.weight.shape[1], native.heads * d), f'{path}: packed output projection must restore hidden width')
    _reject(hasattr(native, 'dense_bias') and out.bias is not None, f'{path}: separate and fused output biases cannot both be loaded')
    if hasattr(native, 'q_layernorm'):
        qln = module.q_layernorm
        kln = module.k_layernorm
        _reject((type(qln) is not nn.LayerNorm or type(kln) is not nn.LayerNorm or qln.eps != kln.eps
                or qln.normalized_shape != (d,) or kln.normalized_shape != (d,) or any(v is None for v in (qln.weight, qln.bias, kln.weight, kln.bias))),
                f'{path}: packed Q/K normalization requires affine LayerNorm with shared epsilon')
    h = native.heads
    kv = native.kv_heads
    chunks = _packed_qkv_chunks(match, projection.weight.shape[0], h, kv, d)
    detail = dict(
        width=projection.weight.shape[1], head_dim=d, heads=h, kv_heads=kv,
        qk_norm=hasattr(native, 'q_layernorm'), qk_layer_norm=hasattr(native, 'q_layernorm'),
        rope_neox=not partitioned, no_rope=no_rope, rotary_dim=rd,
        packed_linear=dict(projection=native.projection, output=native.output, indices=[a.flatten().tolist() for a in chunks],
                           layout=match, output_bias='dense_bias' if hasattr(native, 'dense_bias') else None),
        mask_kind='full_causal', sliding_window=None, scale=scale, logits_soft_cap=None, alibi_slopes=slopes,
        mask_inverted=alibi_matmul, eps=module.q_layernorm.eps if hasattr(native, 'q_layernorm') else None,
        biases=[name for name, p in zip(('q_proj', 'k_proj', 'v_proj', 'o_proj'), (projection, projection, projection, out))
                if p.bias is not None or (name == 'o_proj' and hasattr(native, 'dense_bias'))],
        rope_theta=req.rope_theta, max_position=req.max_position,
    )
    if alibi_matmul or match == 'contiguous_sizes':
        clip = native.clip_qkv
        _reject(clip is not None and (not isinstance(clip, (int, float)) or not math.isfinite(clip) or clip < 0),
                f'{path}: QKV clipping requires a finite nonnegative bound')
        detail['clip_qkv'] = clip
    return detail, native, expected, boundary


def _extract_log_position_scaling(members, pos_node):
    if not isinstance(pos_node, Node):
        return None
    def _unwrap(n):
        while isinstance(n, Node) and str(n.target) in ('aten._to_copy.default', 'aten.to.dtype', 'aten.detach.default', 'aten.alias.default'):
            n = n.args[0]
        return n
    floor_div = {}
    for n in members:
        if str(n.target) in ('aten.div.Tensor', 'aten.div.Scalar') and len(n.args) >= 2:
            if _unwrap(n.args[0]) is pos_node and isinstance(n.args[1], (int, float)) and n.args[1] > 0:
                floor_div[n] = n.args[1]
    log_orig = {}
    for n in members:
        if str(n.target) == 'aten.floor.default' and n.args and _unwrap(n.args[0]) in floor_div:
            log_orig[n] = floor_div[_unwrap(n.args[0])]
    log_arg = {}
    for n in members:
        if str(n.target) in ('aten.add.Tensor', 'aten.add.Scalar') and len(n.args) >= 2:
            a, b = n.args[0], n.args[1]
            if _unwrap(a) in log_orig and b == 1:
                log_arg[n] = log_orig[_unwrap(a)]
            elif _unwrap(b) in log_orig and a == 1:
                log_arg[n] = log_orig[_unwrap(b)]
    logs = {}
    for n in members:
        if str(n.target) == 'aten.log.default' and n.args and _unwrap(n.args[0]) in log_arg:
            logs[n] = log_arg[_unwrap(n.args[0])]
    for n in members:
        if str(n.target) in ('aten.mul.Tensor', 'aten.mul.Scalar') and len(n.args) >= 2:
            a, b = n.args[0], n.args[1]
            if _unwrap(a) in logs and isinstance(b, (int, float)):
                return float(b), int(logs[_unwrap(a)])
            if _unwrap(b) in logs and isinstance(a, (int, float)):
                return float(a), int(logs[_unwrap(b)])
    return None


def _detect_standard_attention_layout(module, members, tensors):
    if hasattr(module, 'embed_positions') and hasattr(module, 'scale_attn'):
        return 'rotary_before_heads'
    if len(tensors) == 2 and any(str(n.target) == 'aten.bmm.default' for n in members):
        return 'query_bmm_clamp' if any(str(n.target) == 'aten.max.other' for n in members) else 'query_bmm'
    if len(tensors) == 2 and any(
        str(n.target) == 'aten.mul.Tensor' and isinstance(n.args[0], Node) and n.args[0].op == 'call_function'
        and str(n.args[0].target) == 'aten.linear.default'
        for n in members
    ):
        return 'query_sdpa'
    if len(tensors) == 3 and tensors[1].meta['val'].dtype == torch.bool and all(t.meta['val'].ndim == 4 for t in tensors[1:]):
        return 'causal_where'
    return None


def _prepare_standard_attention_setup(req: AttentionLoweringContext) -> _StandardAttnSetup:
    module = req.module
    path = req.path
    tensors = req.tensors
    boundary = req.boundary
    extracted_scaling = _extract_log_position_scaling(req.members, tensors[3]) if len(tensors) == 5 else None
    ps_spec = None
    if extracted_scaling is not None:
        beta, original = extracted_scaling
        _reject(not isinstance(beta, (int, float)) or not math.isfinite(beta) or not isinstance(original, int) or original <= 0 or req.max_length > 256,
                f'{path}: position-dependent query scaling requires finite beta, positive context and exhaustive contexts up to 256')
        _verify_arange_positions(req.graph, tensors[3], req.max_length, f'{path}: query scaling positions are not consecutive stream positions')
        tensors = [*tensors[:3], tensors[4], tensors[3]]
        boundary = dict(zip(tensors, ('x', 'cos', 'sin', 'mask', 'positions')))
        ps_spec = dict(beta=beta, original=original)
    d = module.head_dim
    layout = _detect_standard_attention_layout(module, req.members, tensors)
    no_rope = layout in ('query_bmm', 'query_bmm_clamp', 'query_sdpa', 'causal_where') or len(tensors) == 2
    if layout == 'rotary_before_heads':
        raw_rotary_dim = getattr(module, 'rotary_dim', d)
    elif no_rope:
        raw_rotary_dim = d
    else:
        raw_rotary_dim = int(tensors[1].meta['val'].shape[-1])
    rope_chunk = not no_rope and raw_rotary_dim * 2 == d and any(str(n.target) == 'aten.chunk.default' for n in req.members)
    coordinate_dim = raw_rotary_dim
    rotary_dim = raw_rotary_dim * 2 if rope_chunk else raw_rotary_dim
    cos = torch.zeros(1, req.seq_len, coordinate_dim, dtype=tensors[1].meta['val'].dtype)
    actual = _sr.signature(req.output, boundary, path + '.')
    scale, softcap, eager = _ms.attention_features(req.members, d, module)
    if layout == 'query_sdpa':
        scale = module.scaling
    mask_tensor = tensors[3] if ps_spec is not None else tensors[-1]
    mask = _tril_mask(req.seq_len, dtype=mask_tensor.meta['val'].dtype if eager else torch.bool)
    if hasattr(module, 'q_norm'):
        norm_names = ('q_norm', 'k_norm')
    elif hasattr(module, 'q_layernorm'):
        norm_names = ('q_layernorm', 'k_layernorm')
    else:
        norm_names = ('query_layernorm', 'key_layernorm')
    has_norms = all(any(hasattr(getattr(module, n, None), a) for a in ('variance_epsilon', 'eps')) for n in norm_names)
    norms = (True, False) if has_norms else (False,)
    projection_norm = bool(
        True in norms and hasattr(module, 'q_norm')
        and getattr(module.q_norm, 'weight', None) is not None and module.q_norm.weight.numel() != d
    )
    return _StandardAttnSetup(
        tensors=tensors, boundary=boundary, ps_spec=ps_spec, d=d, layout=layout, no_rope=no_rope,
        rotary_dim=rotary_dim, coordinate_dim=coordinate_dim, rope_chunk=rope_chunk, cos=cos,
        actual=actual, scale=scale, softcap=softcap, eager=eager, mask=mask,
        norm_names=norm_names, norms=norms, projection_norm=projection_norm,
    )


def _match_layout_attention(req: AttentionLoweringContext, setup: _StandardAttnSetup):
    layout = setup.layout
    cand = dict(
        layout=layout,
        rotary_dim=setup.rotary_dim,
        permuted_heads=layout == 'causal_where' and any(
            str(n.target) == 'aten.permute.default' and tuple(n.args[1]) == (0, 2, 1, 3) for n in req.members
        ),
    )
    native = _ms.AttentionMath(req.module, False, False, setup.scale, setup.softcap, setup.eager, **cand)
    boundary = setup.boundary
    rope_dyn = ({1: req.time}, {1: req.time}, {1: req.time}, {2: req.time, 3: req.time})
    mask_dyn = ({1: req.time}, {2: req.time, 3: req.time})
    if layout == 'rotary_before_heads':
        boundary = dict(zip(setup.tensors, ('x', 'sin', 'cos', 'mask')))
        half = torch.zeros(1, req.seq_len, setup.rotary_dim // 2)
        inputs, dynamics = (req.x, half, half.clone(), setup.mask), rope_dyn
    elif layout in ('query_bmm', 'query_bmm_clamp', 'query_sdpa'):
        inputs, dynamics = (req.x, setup.mask), mask_dyn
    else:
        inputs = (req.x, _tril_mask(req.seq_len), setup.mask)
        dynamics = ({1: req.time}, {2: req.time, 3: req.time}, {2: req.time, 3: req.time})
    actual = _sr.signature(req.output, boundary, req.path + '.')
    expected = req.reference_signature(native, inputs, dynamics)
    if actual == expected:
        return (False, False, False), native, cand, expected, boundary
    return None, None, {}, expected, boundary


def _standard_attention_search_space(module, members, d, norms, projection_norm):
    has_explicit_heads = any(
        str(n.target) == 'aten.view.default' and len(n.args[1]) == 4 and n.args[1][-1] == d and n.args[1][-2] != -1
        for n in members
    )
    explicit_opts = (False, True) if has_explicit_heads else (False,)
    flat_gate = any(str(n.target) == 'aten.sigmoid.default' and str(n.args[0].target) == 'aten.linear.default' for n in members)
    packed_q_gate = (
        hasattr(module, 'o_proj')
        and _ms.linear_binding(module.q_proj)[1].weight.shape[0] == 2 * _ms.linear_binding(module.o_proj)[1].weight.shape[1]
        and any(str(n.target) == 'aten.sigmoid.default' for n in members)
    )
    if packed_q_gate:
        gate_opts = ('packed_query',)
    elif hasattr(module, 'g_proj'):
        gate_opts = ('softplus',)
    elif hasattr(module, 'gate_proj') and flat_gate:
        gate_opts = (True, 'flat')
    else:
        gate_opts = (hasattr(module, 'gate_proj'),)
    norm_after_opts = ('projection', False, True) if projection_norm else ((False, True) if True in norms else (False,))
    return product(
        norms,
        (True, 'inverse', False),
        norm_after_opts,
        (False, 'weight_first') if True in norms else (False,),
        (False, True) if hasattr(module, 'attn_sub_norm') else (False,),
        (None, module.key_multiplier) if hasattr(module, 'key_multiplier') else (None,),
        (False, True) if any(str(n.target) == 'aten.repeat_interleave.self_int' for n in members) else (False,),
        (False, True) if True in norms else (False,),
        explicit_opts,
        (False, True),
        (False, 'stabilized', 'lse', 'plain') if hasattr(module, 'sinks') else (False,),
        gate_opts,
    )


def _match_general_attention(req: AttentionLoweringContext, setup: _StandardAttnSetup):
    rope_dyn = ({1: req.time}, {1: req.time}, {1: req.time}, {2: req.time, 3: req.time})
    mask_dyn = ({1: req.time}, {2: req.time, 3: req.time})
    position_scaling = setup.ps_spec is not None
    space = _standard_attention_search_space(req.module, req.members, setup.d, setup.norms, setup.projection_norm)
    expected = None
    for (qk_norm, rope_neox, norm_after, centered, output_norm, key_multiplier,
         rope_repeat, norm_post_rope, explicit_heads, explicit_contiguous, sink, output_gate) in space:
        if (not qk_norm and (norm_after or centered or norm_post_rope)) or (norm_after and norm_after != 'projection' and norm_post_rope):
            continue
        cand = dict(
            centered=centered, output_norm=output_norm, key_multiplier=key_multiplier, rope_repeat=rope_repeat,
            rotary_dim=setup.rotary_dim, norm_post_rope=norm_post_rope, explicit_heads=explicit_heads,
            norm_names=setup.norm_names, output_gate=output_gate, explicit_contiguous=explicit_contiguous,
            sink=sink, rope_chunk=setup.rope_chunk, no_rope=setup.no_rope, position_scaling=setup.ps_spec,
        )
        native = _ms.AttentionMath(req.module, qk_norm, rope_neox, setup.scale, setup.softcap, setup.eager, norm_after, **cand)
        fast = None if (position_scaling or setup.no_rope) else _fast_attention_sig(
            native, req.module, req.x.shape, req.x.dtype, setup.cos.dtype,
        )
        if fast is not None and setup.actual == fast:
            expected = fast
        elif position_scaling:
            expected = req.reference_signature(
                native, (req.x, setup.cos, setup.cos.clone(), setup.mask, torch.arange(req.seq_len)[None, :]),
                (*rope_dyn, {1: req.time}), all_outputs=True, names=('x', 'cos', 'sin', 'mask', 'positions'),
            )[0]
        else:
            inputs = (req.x, setup.mask) if setup.no_rope else (req.x, setup.cos, setup.cos.clone(), setup.mask)
            expected = req.reference_signature(native, inputs, mask_dyn if setup.no_rope else rope_dyn)
        if setup.actual == expected:
            return (qk_norm, rope_neox, norm_after), native, cand, expected
    return None, None, {}, expected


def _verify_standard_coordinates(req: AttentionLoweringContext, setup: _StandardAttnSetup, rope_neox, rope_repeat, attention_theta, parameters):
    tensors = setup.tensors
    if setup.layout == 'rotary_before_heads':
        _partitioned_coordinates(req.graph, tensors, setup.rotary_dim, attention_theta, req.max_length)
        return None, None, [tensors[0], tensors[2], tensors[1], tensors[3]], parameters
    if setup.no_rope:
        window = None
        _causal_coordinates(req.graph, tensors[-1], req.max_length)
        if setup.layout == 'causal_where':
            window = req.module.config.window_size if getattr(req.module, 'attention_type', None) == 'local' else None
            _causal_coordinates(req.graph, tensors[1], req.max_length, window=window)
        return window, None, tensors, parameters
    coords = tuple(tensors[1:4])
    coord_neox = True if rope_repeat else rope_neox
    q_heads = _ms.linear_binding(req.module.q_proj)[1].weight.shape[0] // setup.d
    ckey = (coords, attention_theta, coord_neox, setup.rotary_dim, setup.rope_chunk, repr(parameters), q_heads)
    if ckey not in req.checked_coordinates:
        window = _sliding_window(coords[-1])
        slopes = _alibi_slopes(req.graph, coords[-1], q_heads)
        checked = _coordinates(
            req.graph, coords, setup.rotary_dim, attention_theta, req.max_length, coord_neox,
            window, slopes, half_rope=setup.rope_chunk, rope_parameters=parameters,
        )
        req.checked_coordinates[ckey] = window, slopes, checked['attention_scaling']
    window, slopes, attention_scaling = req.checked_coordinates[ckey]
    if parameters.get('rope_type') == 'yarn':
        parameters = dict(parameters, apply_yarn_scaling=False, attn_factor=attention_scaling)
    return window, slopes, tensors, parameters


def _certify_standard_projections(req: AttentionLoweringContext, native):
    module = req.module
    gate_names = ('g_proj',) if hasattr(module, 'g_proj') else ('gate_proj',) if hasattr(module, 'gate_proj') else ()
    proj_names = ('q_proj', 'k_proj', 'v_proj', native.output) + gate_names
    projections = [getattr(module, n) for n in proj_names]
    projection_paths = {}
    for name, projection in zip(proj_names, projections):
        leaf_path, linear = _ms.linear_binding(projection)
        if not (leaf_path == '' and _ms._is_plain_linear(projection)):
            expected_linear = _ms._sig_linear('x', leaf_path, linear)
            _reject(_sr.reference(projection, (torch.zeros(1, req.seq_len, linear.weight.shape[1]),), ({1: req.time},)) != expected_linear,
                    f'{req.path}.{name}: projection arithmetic is not one linear with optional bias')
        projection_paths[name] = req.aliases.get(name, name) + ('.' + leaf_path if leaf_path else '')
    return proj_names, projections, projection_paths


def _attach_dynamic_key_bias(req: AttentionLoweringContext, detail, native, window, slopes, softcap, cand, d):
    module = req.module
    path = req.path
    _reject(window or slopes is not None or softcap is not None or cand.get('sink'),
            f'{path}: dynamic key bias runtime requires causal attention without ALiBi, softcap or sinks')
    bias_heads = module.dt_proj.out_features
    _reject((type(module.dt_proj) is not nn.Linear or bias_heads not in (detail['kv_heads'], detail['heads'])
            or module.A.shape != (bias_heads,) or module.dt_proj.weight.shape != (bias_heads, detail['kv_heads'] * d)
            or not isinstance(module.keep_window_size, int) or module.keep_window_size < 1),
            f'{path}: dynamic key bias requires a per-query-head or per-KV-head linear projection and positive top-k')
    detail['dynamic_key_bias'] = dict(keep=module.keep_window_size, bias=module.dt_proj.bias is not None, heads=bias_heads)
    _ms.certify_dynamic_bias_branches(module, native, req.max_length)


def _lower_standard_attention(req: AttentionLoweringContext):
    module = req.module
    path = req.path
    _reject(req.x.ndim != 3, f'{path}: attention lowering requires rank-3 (B, T, D) hidden states, got shape {tuple(req.x.shape)}')
    _reject(not all(hasattr(module, n) for n in ('k_proj', 'v_proj', 'head_dim')),
            f'{path}: missing canonical K/V projection and head geometry; convolutional or delayed projections need a separate state mapping')
    parameters, attention_theta = _module_rope_params(module, req.rope_theta, use_layer_idx=True)
    setup = _prepare_standard_attention_setup(req)
    if setup.layout is not None:
        match, native, cand, expected, boundary = _match_layout_attention(req, setup)
    else:
        boundary = setup.boundary
        match, native, cand, expected = _match_general_attention(req, setup)
    if match is None:
        reason = _attention_contract_gap(req.members, setup.tensors)
        raise ValueError(f'{path}: {reason or "unsupported attention feature: Q/K/V, positional transform, logits bias or softmax arithmetic has no certified engine mapping"}')
    qk_norm, rope_neox, norm_after = match
    window, slopes, tensors, parameters = _verify_standard_coordinates(
        req, setup, rope_neox, cand.get('rope_repeat', False), attention_theta, parameters,
    )
    proj_names, projections, projection_paths = _certify_standard_projections(req, native)
    d = setup.d
    norm_names = setup.norm_names
    rope_params_out = parameters if (_is_smooth_band_rope(parameters) or parameters.get('rope_type') == 'yarn') else {}
    detail = dict(
        width=_ms.linear_binding(module.q_proj)[1].weight.shape[1], head_dim=d,
        output_width=_ms.linear_binding(getattr(module, native.output))[1].weight.shape[0], value_head_dim=native.value_dim,
        value_scale=native.value_scale, heads=native.q_width // d, kv_heads=_ms.linear_binding(module.k_proj)[1].weight.shape[0] // d,
        qk_norm=qk_norm, qk_affine=[getattr(getattr(module, n, None), 'weight', None) is not None for n in norm_names],
        rope_neox=bool(rope_neox), inverse_rope=rope_neox == 'inverse',
        rope_parameters=rope_params_out,
        position_scaling=dict(setup.ps_spec) if setup.ps_spec is not None else None,
        output_projection=native.output, projection_paths=projection_paths, no_rope=setup.no_rope, arithmetic_layout=setup.layout,
        output_gate=cand.get('output_gate', False), gate_per_head=getattr(module, 'gate_per_head', False),
        gate_bias=hasattr(module, 'gate_bias'), attention_sink=cand.get('sink', False), qk_centered=bool(cand.get('centered', False)),
        key_multiplier=cand.get('key_multiplier'), rotary_dim=setup.rotary_dim, norm_post_rope=cand.get('norm_post_rope', False),
        norm_names=norm_names, norm_projection=norm_after == 'projection',
        output_norm_eps=_ms.NormMath(module.attn_sub_norm, False).eps if cand.get('output_norm', False) else None,
        mask_kind='sliding_causal' if window else 'full_causal', sliding_window=window,
        scale=1.0 if setup.layout == 'query_sdpa' else setup.scale, query_multiplier=setup.scale if setup.layout == 'query_sdpa' else None,
        logits_soft_cap=setup.softcap, alibi_slopes=slopes, eps=_ms.NormMath(getattr(module, norm_names[0]), False).eps if qk_norm else None,
        biases=['o_proj' if n == native.output else n for n, p in zip(proj_names, projections) if _ms.linear_binding(p)[1].bias is not None],
        rope_theta=attention_theta, max_position=req.max_position,
    )
    if native.dynamic_bias:
        _attach_dynamic_key_bias(req, detail, native, window, slopes, setup.softcap, cand, d)
    _reject(qk_norm and _ms.NormMath(getattr(module, norm_names[1]), False).eps != detail['eps'],
            f'{path}: different Q and K norm epsilon; native vLLM parity is not comparable')
    return detail, native, expected, boundary, tensors
