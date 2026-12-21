"""Declarative OpLoweringRegistry and per-invocation region lowering rules."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from types import SimpleNamespace
from typing import Callable

import torch
from torch import nn
from torch.fx import Graph, Node

from infergen.acceleration import (
    specs as _ms,
    structured_region as _sr,
)
from infergen.acceleration.lowering.coordinates import (
    _causal_coordinates,
    _coordinates,
    _emission_reference,
    _is_transposed_affine,
    _sliding_window,
    _verify_arange_positions,
    _verify_complex_coordinates,
)
from infergen.acceleration.lowering.graph_utils import (
    _DENSE_ACTIVATIONS,
    _attn_detail,
    _proj_biases,
    _reject,
    _tril_mask,
    _zero_probe,
)
from infergen.acceleration.lowering.invocations import (
    _RetentionCall,
    _SharedKVCall,
    _angle_roles,
    _certify_mixer_call,
    _certify_routed_sig,
    _mixer_boundary,
    _module_rope_params,
    _retention_candidate,
    _retention_describe,
    _shared_kv_consumer_candidate,
    _shared_roles,
)
from infergen.acceleration.lowering.op_lowering import (
    AttentionLoweringContext,
    _lower_gated_mlp,
    _lower_moe,
    _lower_norm,
    _lower_packed_attention,
    _lower_standard_attention,
)


@dataclass
class _LoweringContext:
    source: nn.Module
    graph: Graph
    example: torch.Tensor
    seq_len: int
    time: object
    max_length: int
    rope_theta: float | None
    max_position: int | None
    functionalize: bool
    finite_causal_floor: bool
    indexed_experts: dict
    mixer_specs: dict
    attention_aliases: dict
    nested_attention: set
    bucket_attention: set
    mlp_bindings: dict
    get_attr_by_target: dict
    reference_signature: Callable
    specs: list = field(default_factory=list)
    replacements: list = field(default_factory=list)
    references: list = field(default_factory=list)
    checked_coordinates: dict = field(default_factory=dict)
    kv_producers: dict = field(default_factory=dict)
    concrete_shapes: dict | None = None

    @property
    def rope_dyn(self):
        return ({1: self.time}, {1: self.time}, {1: self.time}, {2: self.time, 3: self.time})

    @property
    def mask_dyn(self):
        return ({1: self.time}, {2: self.time, 3: self.time})

    def token_dim(self, dim):
        expr = dim.node.expr
        if len(expr.free_symbols) != 1:
            return self.time
        sym, = expr.free_symbols
        s, off = expr.coeff(sym), expr.subs(sym, 0)
        if not s.is_Integer or not off.is_Integer or s < 1 or off < 0 or expr != s * sym + off:
            return self.time
        derived = self.time if s == 1 else int(s) * self.time
        return derived if off == 0 else derived + int(off)

    def get_concrete_shapes(self):
        if self.concrete_shapes is None:
            interp = torch.fx.Interpreter(self.graph, garbage_collect_values=False)
            with torch.no_grad():
                interp.run(self.example)
            self.concrete_shapes = {
                n: v.shape for n, v in interp.env.items() if isinstance(v, torch.Tensor)
            }
            del interp
        return self.concrete_shapes


@dataclass
class _Invocation:
    path: str
    module: nn.Module
    members: list
    attention_region: object
    aliases: dict
    weight: object
    member_set: set | None = None
    exits: list | None = None
    output: Node | None = None
    tensors: list | None = None
    boundary: dict | None = None
    input_shape: tuple | None = None
    x: torch.Tensor | None = None
    x_dynamics: tuple | None = None

    def actual_signature(self, *, sparse: bool = False, boundary=None):
        fn = _sr.sparse_signature if sparse else _sr.signature
        return fn(self.output, self.boundary if boundary is None else boundary, self.path + '.')

    def certify(self, ctx: _LoweringContext, native, inputs, dynamics, err_msg: str, *,
                sparse: bool = False, names=None, all_outputs: bool = False, boundary=None):
        actual = self.actual_signature(sparse=sparse, boundary=boundary)
        kw = {'sparse': sparse}
        if names is not None:
            kw['names'] = names
        if all_outputs:
            kw['all_outputs'] = True
        expected = ctx.reference_signature(native, inputs, dynamics, **kw)
        if all_outputs:
            expected = expected[0]
        _reject(actual != expected, err_msg)
        return actual

    def coord_roles(self) -> list:
        return [self.boundary.get(t) for t in self.tensors[1:]]

    def register(self, ctx: _LoweringContext, kind, detail, native_or_ref, *,
                 out=None, arg=None, ref_tensors=None, coord_roles=None,
                 is_ref=False, spec_kind=None, rep_kind=None):
        o = self.output if out is None else out
        rt = self.tensors if ref_tensors is None else ref_tensors
        idx = len(ctx.specs)
        mset = set(self.members) if self.member_set is None else self.member_set
        ctx.specs.append({**detail, 'kind': spec_kind or kind, 'source': self.path})
        ctx.references.append(
            native_or_ref if is_ref
            else _emission_reference(
                ctx.graph, mset, o, rt, ctx.example, kind, native_or_ref, coordinate_roles=coord_roles,
            )
        )
        ctx.replacements.append((mset, o, rt[0] if arg is None else arg, idx, rep_kind or kind))
        if isinstance(o, tuple) and 'outputs' in detail:
            omap = dict(zip(detail['outputs'], o))
            if 'key' in omap and 'value' in omap:
                ctx.kv_producers[(omap['key'], omap['value'])] = idx


@dataclass(frozen=True)
class _LoweringRule:
    name: str
    predicate: Callable
    handler: Callable
    verifies_inline: bool = True


class OpLoweringRegistry:
    """Ordered Open-Closed registry for op-family region lowering rules."""

    def __init__(self) -> None:
        self._rules: list[_LoweringRule] = []
        self._by_name: dict[str, _LoweringRule] = {}

    def register(self, name: str, predicate: Callable, *, verifies_inline: bool = True):
        if name in self._by_name:
            raise ValueError(f'duplicate op lowering rule: {name}')

        def decorator(handler: Callable) -> Callable:
            rule = _LoweringRule(name=name, predicate=predicate, handler=handler, verifies_inline=verifies_inline)
            self._rules.append(rule)
            self._by_name[name] = rule
            return handler

        return decorator

    def names(self) -> tuple[str, ...]:
        return tuple(r.name for r in self._rules)

    def get(self, name: str) -> _LoweringRule | None:
        return self._by_name.get(name)

    def dispatch(self, ctx: _LoweringContext, inv: _Invocation) -> None:
        for rule in self._rules:
            if not rule.predicate(ctx, inv):
                continue
            if rule.verifies_inline:
                rule.handler(ctx, inv)
                return
            result = rule.handler(ctx, inv)
            if result is None:
                return
            kind, detail, native, expected, verified = result
            if not verified:
                _reject(
                    inv.actual_signature() != expected,
                    f'{inv.path}: {kind} arithmetic does not match the kernel lowering',
                )
            if detail.get('packed_linear', {}).get('layout') == 'partitioned_qvk':
                inv.tensors = [inv.tensors[0], inv.tensors[2], inv.tensors[1], inv.tensors[3]]
            coord_roles = (
                ['mask'] * (len(inv.tensors) - 1)
                if isinstance(native, _ms.AttentionMath) and detail.get('no_rope')
                else inv.coord_roles()
            )
            inv.register(ctx, kind, detail, native, coord_roles=coord_roles)
            return


OP_LOWERING_REGISTRY = OpLoweringRegistry()


@OP_LOWERING_REGISTRY.register('retention', lambda _c, i: _retention_candidate(i.module))
def _rule_retention(ctx: _LoweringContext, inv: _Invocation) -> None:
    described = _retention_describe(inv.module)
    width, head_dim = described['width'], described['head_dim']
    hidden, rope, _ = _mixer_boundary(inv.tensors, width, head_dim)
    if len(hidden) != 1 or len(rope) != 2:
        raise ValueError(f'{inv.path}: gated retention requires one hidden stream and one RoPE pair at its boundary, got {[tuple(map(str, n.meta["val"].shape)) for n in inv.tensors]}')
    ordered = _angle_roles(rope)
    reference, agreements, args_used = _certify_mixer_call(
        ctx.graph, inv.members, inv.output, ctx.example, 'retention', inv.module, _RetentionCall(inv.module),
        [(hidden[0], *pair) for pair in ((ordered,) if ordered else (tuple(rope), tuple(rope[::-1])))],
        lambda L: ((1, L, width), (L, head_dim // 2), (L, head_dim // 2)), ({1: ctx.time}, {0: ctx.time}, {0: ctx.time}),
        ctx.functionalize, inv.path, 'captured gated retention is not one mixer call',
    )
    inv.register(ctx, 'retention', dict(
        chunk_size=getattr(inv.module, 'chunk_size', None), form=dict(prefill='chunked', step='recurrent'),
        region_call=agreements, **described,
    ), reference, arg=args_used, is_ref=True)


@OP_LOWERING_REGISTRY.register('shared_kv_consumer', lambda _c, i: _shared_kv_consumer_candidate(i.module))
def _rule_shared_kv_consumer(ctx: _LoweringContext, inv: _Invocation) -> None:
    module = inv.module
    width, head_dim, kv_heads = module.q_proj.in_features, module.head_dim, module.num_kv_heads
    hidden, rope, shared = _mixer_boundary(inv.tensors, width, head_dim, kv_heads)
    if len(hidden) != 1 or len(rope) != 2 or len(shared) != 2:
        raise ValueError(f'{inv.path}: query-only mixer requires one hidden stream, one RoPE pair and one shared K/V pair, got {[tuple(map(str, n.meta["val"].shape)) for n in inv.tensors]}')
    ar, sr = _angle_roles(rope), _shared_roles(shared)
    angles = (ar,) if ar else (tuple(rope), tuple(rope[::-1]))
    pairs = (sr,) if sr else (tuple(shared), tuple(shared[::-1]))
    reference, agreements, args_used = _certify_mixer_call(
        ctx.graph, inv.members, inv.output, ctx.example, 'cross_attention', module, _SharedKVCall(module),
        [(hidden[0], k, v, a, b) for k, v in pairs for a, b in angles],
        lambda L: ((1, L, width), (1, L, kv_heads, head_dim), (1, L, kv_heads, head_dim), (L, head_dim // 2), (L, head_dim // 2)),
        ({1: ctx.time}, {1: ctx.time}, {1: ctx.time}, {0: ctx.time}, {0: ctx.time}),
        ctx.functionalize, inv.path, 'captured query-only mixer is not one shared-K/V mixer call',
    )
    inv.register(ctx, 'cross_attention', dict(
        width=width, heads=module.num_heads, kv_heads=kv_heads, head_dim=head_dim,
        region_call=agreements, shared_kv=dict(projections=1, history='one_pair'),
    ), reference, arg=args_used, is_ref=True)


@OP_LOWERING_REGISTRY.register('bucket_attention', lambda c, i: i.path in c.bucket_attention)
def _rule_bucket_attention(ctx: _LoweringContext, inv: _Invocation) -> None:
    module, path = inv.module, inv.path
    inv.tensors = [inv.tensors[0], *sorted(inv.tensors[1:], key=lambda n: n.meta['val'].ndim)]
    if (len(inv.tensors) != 3 or inv.tensors[1].meta['val'].ndim != 3 or inv.tensors[2].meta['val'].ndim != 4
            or module.q_proj.out_features != module.k_proj.out_features or module.q_proj.out_features != module.v_proj.out_features
            or module.q_proj.out_features % module.head_dim):
        raise ValueError(f'{path}: bucket attention requires hidden, square content mask and per-head bias; got {[(n.name, tuple(map(str, n.meta["val"].shape))) for n in inv.tensors]}')
    native, tdim = _ms.BucketAttentionMath(module), inv.x_dynamics[0][1]
    inv.boundary.update(dict(zip(inv.tensors, ('x', 'mask', 'bias'))))
    inv.certify(
        ctx, native, tuple(_zero_probe(n) for n in inv.tensors),
        (*inv.x_dynamics, {1: tdim, 2: tdim}, {2: tdim, 3: tdim}),
        f'{path}: masked bucket attention arithmetic differs from the kernel mapping',
        all_outputs=True, names=('x', 'mask', 'bias'),
    )
    detail = dict(
        width=module.q_proj.in_features, head_dim=module.head_dim,
        heads=module.q_proj.out_features // module.head_dim, kv_heads=module.k_proj.out_features // module.head_dim,
        arithmetic_layout='learned_bucket', no_rope=True, qk_norm=False, scale=module.head_dim ** -0.5,
        mask_kind='content_prefix', full_prefix_refresh=True, projection_paths=inv.aliases,
        prefix_rows=int(inv.input_shape[1].node.expr.subs(dict.fromkeys(inv.input_shape[1].node.expr.free_symbols, 0))),
        biases=_proj_biases(module),
    )
    inv.register(ctx, 'prefix_attention', detail, native, arg=tuple(inv.tensors))


@OP_LOWERING_REGISTRY.register('history_attention', lambda _c, i: _ms.candidate(i.module))
def _rule_history_attention(ctx: _LoweringContext, inv: _Invocation) -> None:
    module, path, tensors, L = inv.module, inv.path, inv.tensors, ctx.seq_len
    history = _ms.describe(module)
    native, no_rope = _ms.HistoryAttentionMath(module, history), history['mode'] == 'kv_short_relative'
    _reject(len(tensors) != (2 if no_rope else 4), f'{path}: history attention requires hidden states, certified coordinates and one causal mask')
    window = _sliding_window(tensors[-1])
    _reject(window != history['sliding_window'], f'{path}: history attention mask and projection window disagree')
    parameters, theta = _module_rope_params(module, ctx.rope_theta)
    rotary_dim, mask = (0 if no_rope else int(tensors[1].meta['val'].shape[-1])), _tril_mask(L)
    if tensors[-1].meta['val'].dtype != torch.bool:
        mask = torch.where(mask, 0.0, torch.finfo(inv.x.dtype).min)
    inputs = (inv.x, mask) if no_rope else (inv.x, torch.zeros(1, L, rotary_dim), torch.zeros(1, L, rotary_dim), mask)
    inv.certify(
        ctx, native, inputs, ctx.mask_dyn if no_rope else ctx.rope_dyn,
        f'{path}: causal projection, relative bias or attention arithmetic differs from the history certificate',
    )
    (_causal_coordinates(ctx.graph, tensors[-1], ctx.max_length, window=window) if no_rope
     else _coordinates(ctx.graph, tuple(tensors[1:]), rotary_dim, theta, ctx.max_length, True, window, rope_parameters=parameters))
    detail = dict(
        history_projection=history, width=history['width'], head_dim=history['head_dim'], heads=history['heads'],
        kv_heads=history['kv_heads'], qk_norm=False, no_rope=no_rope, rope_neox=True, rotary_dim=rotary_dim,
        rope_theta=theta, rope_parameters=parameters, scale=history['scale'], max_position=ctx.max_position,
        mask_kind='sliding_causal' if window else 'full_causal', sliding_window=window, logits_soft_cap=None, alibi_slopes=None, biases=[],
    )
    inv.register(ctx, 'attention', detail, native, coord_roles=['mask'] if no_rope else inv.coord_roles())


@OP_LOWERING_REGISTRY.register('rotated_value', lambda _c, i: _ms.rotated_value_candidate(i.module))
def _rule_rotated_value(ctx: _LoweringContext, inv: _Invocation) -> None:
    module, path, tensors = inv.module, inv.path, inv.tensors
    _reject(len(tensors) != 4, f'{path}: rotated shared values require hidden states, cosine, sine and a causal mask')
    comp = getattr(module, 'compressor', None)
    _reject(
        comp is not None and (type(getattr(comp, 'compress_rate', None)) is not int or ctx.max_length >= comp.compress_rate),
        f'{path}: compressed shared values require an engine compression-state contract at the compression boundary',
    )
    rotary_dim = 2 * int(tensors[1].meta['val'].shape[-1])
    native = _ms.RotatedValueAttentionMath(module, rotary_dim)
    inv.certify(
        ctx, native, tuple(_zero_probe(n) for n in tensors),
        (*inv.x_dynamics, {1: ctx.time}, {1: ctx.time}, {2: ctx.time, 3: ctx.time}),
        f'{path}: rotated shared values, inverse output RoPE or grouped projections differ from the canonical attention region',
    )
    parameters, theta = _module_rope_params(module, ctx.rope_theta, attr='rope_layer_type')
    parameters, window = dict(parameters), _sliding_window(tensors[3])
    _coordinates(ctx.graph, tensors[1:], rotary_dim, theta, ctx.max_length, False, window, half_rope=True, rope_parameters=parameters)
    detail = dict(
        rotated_shared_values=True, width=inv.x.shape[-1], heads=native.heads, kv_heads=1, head_dim=native.dim,
        q_rank=module.q_a_proj.out_features, groups=native.groups, output_rank=module.o_b_proj.in_features // native.groups,
        q_eps=native.q_a_norm.eps, q_head_eps=native.q_b_norm.eps, kv_eps=native.kv_norm.eps, scale=native.scale,
        rotary_dim=rotary_dim, rope_theta=theta, rope_parameters=parameters, max_position=ctx.max_position, sliding_window=window,
    )
    inv.register(ctx, 'attention', detail, native, coord_roles=inv.coord_roles())


@OP_LOWERING_REGISTRY.register('indexed_experts', lambda c, i: i.path in c.indexed_experts)
def _rule_indexed_experts(ctx: _LoweringContext, inv: _Invocation) -> None:
    cert = ctx.indexed_experts[inv.path]
    native = _ms.IndexedMoEMath(inv.module, cert)
    inv.certify(ctx, native, (inv.x,), inv.x_dynamics, f'{inv.path}: indexed expert router or weighted reduction has no certified mapping')
    detail = dict(
        width=cert['width'], intermediate=cert['intermediate'], experts=cert['experts'],
        routed_experts=cert['routed_experts'], top_k=native.top_k, normalize=False,
        activation='silu', indexed_experts=cert['kind'], router_norm=native.normalize,
    )
    if not native.separate:
        detail['route_scale'] = inv.module.router.routed_scaling_factor
    inv.register(ctx, 'moe', detail, native)


@OP_LOWERING_REGISTRY.register('routed_attention', lambda _c, i: _ms.routed_attention_candidate(i.module))
def _rule_routed_attention(ctx: _LoweringContext, inv: _Invocation) -> None:
    native, path, tensors = _ms.RoutedAttentionMath(inv.module), inv.path, inv.tensors
    _reject(len(tensors) != 4 or inv.x.ndim != 3 or inv.x.shape[0] != 1, f'{path}: routed attention needs hidden states, cosine, sine and mask')
    seq_len = inv.x.shape[1]
    inputs = (inv.x, torch.zeros(1, seq_len, native.dim), torch.zeros(1, seq_len, native.dim),
              torch.ones(1, 1, seq_len, seq_len, dtype=tensors[-1].meta['val'].dtype))
    _certify_routed_sig(
        ctx.graph, inv.output, tensors, path, native, inputs,
        (*inv.x_dynamics, {1: ctx.time}, {1: ctx.time}, {2: ctx.time, 3: ctx.time}),
        f'{path}: routed attention projection, grouping or mask arithmetic has no certified engine mapping',
    )
    _coordinates(ctx.graph, tensors[1:], native.dim, ctx.rope_theta, ctx.max_length, True)
    detail = dict(
        width=native.width, head_dim=native.dim, kv_heads=native.kv_width // native.dim,
        heads=native.top_k * native.kv_width // native.dim, top_k=native.top_k,
        experts=native.experts.router.layer.out_features, scale=native.dim ** -0.5,
        rope_theta=ctx.rope_theta, max_position=ctx.max_position,
    )
    inv.register(ctx, 'routed_attention', detail, native, coord_roles=inv.coord_roles())


@OP_LOWERING_REGISTRY.register('segmented_moe', lambda _c, i: _ms.segmented_moe_candidate(i.module))
def _rule_segmented_moe(ctx: _LoweringContext, inv: _Invocation) -> None:
    native = _ms.SegmentedMoEMath(inv.module)
    _certify_routed_sig(
        ctx.graph, inv.output, inv.tensors, inv.path, native, (inv.x,), inv.x_dynamics,
        f'{inv.path}: segmented expert routing, activation or output arithmetic has no certified engine mapping',
    )
    count, twice_i, width = inv.module.input_linear.weight.shape
    inv.register(ctx, 'moe', dict(
        width=width, intermediate=twice_i // 2, experts=count, top_k=native.top_k, normalize=False,
        activation='silu', routing_rule='topk_softmax_packed_silu', router_weight='router.layer.weight', segmented_experts=True,
    ), native)


@OP_LOWERING_REGISTRY.register('moe', lambda _c, i: _sr.moe_candidate(i.module))
def _rule_moe(ctx: _LoweringContext, inv: _Invocation) -> None:
    res = _lower_moe(inv.module, inv.path, inv.output, inv.tensors, inv.boundary, inv.x, inv.x_dynamics, ctx.time, ctx.reference_signature)
    inv.register(ctx, res['ref_kind'], res['detail'], res['native'], arg=res['rep_arg'], spec_kind=res['spec_kind'], rep_kind=res['rep_kind'])


@OP_LOWERING_REGISTRY.register('block_sparse', lambda _c, i: _ms.block_candidate(i.module))
def _rule_block_sparse(ctx: _LoweringContext, inv: _Invocation) -> None:
    module, path, L = inv.module, inv.path, ctx.seq_len
    cfg = module.config
    config = SimpleNamespace(
        hidden_size=module.q_proj.in_features, num_attention_heads=module.q_proj.out_features // module.head_dim,
        num_key_value_heads=module.k_proj.out_features // module.head_dim, head_dim=module.head_dim, rms_norm_eps=cfg.rms_norm_eps,
        index_n_heads=module.indexer.num_heads, index_head_dim=module.indexer.head_dim, index_block_size=module.indexer.block_size,
        index_topk_blocks=module.indexer.topk_blocks, index_local_blocks=module.indexer.local_blocks,
        num_hidden_layers=1, rope_parameters=cfg.rope_parameters, max_position_embeddings=ctx.max_position,
    )
    native = _ms.BlockAttentionMath(config)
    native.attention.load_state_dict(module.state_dict(), strict=True)
    pos = next(n for n in inv.tensors[1:] if n.meta['val'].ndim == 2)
    mask_node = next(n for n in inv.tensors[1:] if n.meta['val'].ndim == 4)
    rope = [n for n in inv.tensors[1:] if n.meta['val'].ndim == 3]
    inv.tensors = [inv.tensors[0], *rope, pos, mask_node]
    inv.boundary = dict(zip(inv.tensors, ('x', 'cos', 'sin', 'positions', 'mask')))
    rd = rope[0].meta['val'].shape[-1]
    cos = torch.zeros(1, L, rd)
    actual = inv.certify(
        ctx, native, (inv.x, cos, cos.clone(), torch.arange(L).unsqueeze(0), _tril_mask(L)),
        ({1: ctx.time}, {1: ctx.time}, {1: ctx.time}, {1: ctx.time}, {2: ctx.time, 3: ctx.time}),
        f'{path}: block selection or attention arithmetic differs from the certified region',
        sparse=True, names=('x', 'cos', 'sin', 'positions', 'mask'),
    )
    _coordinates(ctx.graph, (*rope, mask_node), rd, ctx.rope_theta, ctx.max_length, True)
    _verify_arange_positions(ctx.graph, pos, ctx.max_length, f'{path}: block index positions differ at length {{length}}')
    detail = dict(
        config={n: getattr(config, n) for n in (
            'hidden_size', 'num_attention_heads', 'num_key_value_heads', 'head_dim', 'rms_norm_eps',
            'index_n_heads', 'index_head_dim', 'index_block_size', 'index_topk_blocks', 'index_local_blocks', 'rope_parameters',
        )},
        rotary_dim=rd, sliding_window=None, state=('key', 'value', 'index_key'),
        arithmetic_signature=hashlib.sha256(repr(actual).encode()).hexdigest(),
    )
    inv.register(ctx, 'block_sparse_attention', detail, native, coord_roles=inv.coord_roles())


@OP_LOWERING_REGISTRY.register('dense_mla', lambda _c, i: hasattr(i.module, 'kv_a_proj_with_mqa') and not hasattr(i.module, 'indexer'))
def _rule_dense_mla(ctx: _LoweringContext, inv: _Invocation) -> None:
    module, path, tensors, L = inv.module, inv.path, inv.tensors, ctx.seq_len
    config = _ms.dense_mla_candidate(module, ctx.rope_theta, ctx.max_position)
    complex_rope = len(tensors) == 3 and tensors[1].meta['val'].is_complex()
    if complex_rope:
        config.rope_interleave = True
    native, d = _ms.DenseMLAMath(config, complex_rope), config.qk_rope_head_dim
    mask = torch.zeros(1, 1, L, L, dtype=tensors[-1].meta['val'].dtype)
    if complex_rope:
        inv.boundary = dict(zip(tensors, ('x', 'phase', 'mask')))
        inputs, dyn, names = (inv.x, torch.ones(1, L, d // 2, dtype=torch.complex64), mask), ({1: ctx.time}, {1: ctx.time}, {2: ctx.time, 3: ctx.time}), ('x', 'phase', 'mask')
        _verify_complex_coordinates(ctx.graph, tensors[1:], d, ctx.rope_theta, ctx.max_length, 'complex MLA')
    else:
        cos = torch.zeros(1, L, d)
        inputs, dyn, names = (inv.x, cos, cos.clone(), mask), ctx.rope_dyn, None
        _coordinates(ctx.graph, tuple(tensors[1:]), d, ctx.rope_theta, ctx.max_length, True)
    inv.certify(ctx, native, inputs, dyn, f'{path}: dense MLA arithmetic has no certified engine mapping', sparse=True, names=names)
    native.attention.load_state_dict(module.state_dict(), strict=True)
    inv.register(ctx, 'dense_mla', dict(config=config.to_dict(), sliding_window=None), native, coord_roles=inv.coord_roles())


@OP_LOWERING_REGISTRY.register('sparse_attention', lambda _c, i: hasattr(i.module, 'indexer') and hasattr(i.module, 'kv_a_proj_with_mqa'))
def _rule_sparse_attention(ctx: _LoweringContext, inv: _Invocation) -> None:
    module, path, tensors, L = inv.module, inv.path, inv.tensors, ctx.seq_len
    config = _ms.sparse_candidate(module, ctx.rope_theta, ctx.max_position)
    d, cos = config.qk_rope_head_dim, torch.zeros(1, L, config.qk_rope_head_dim)
    mask, actual = torch.zeros(1, 1, L, L, dtype=tensors[-1].meta['val'].dtype), inv.actual_signature(sparse=True)
    idx_in = (inv.x, torch.zeros(1, L, config.q_lora_rank), (cos, cos.clone()), mask[:, 0], None)
    idx_dyn = ({1: ctx.time}, {1: ctx.time}, ({1: ctx.time}, {1: ctx.time}), {1: ctx.time, 2: ctx.time}, None)
    idx_names = ('x', 'q_resid', 'cos', 'sin', 'mask', 'position_ids')
    idx_actual = ctx.reference_signature(module.indexer, idx_in, idx_dyn, sparse=True, names=idx_names)
    cands = [('normalized', False, False), ('normalized', False, True)]
    if isinstance(getattr(module, 'q_gate_proj', None), nn.Linear):
        cands.append(('normalized_raw_q_gate', False, False))
    if hasattr(module, 'sinks') and isinstance(getattr(module, 'gate_proj', None), nn.Linear):
        cands.append(('normalized', True, False))
    for projection, sink, interleave in cands:
        config.indexer_rope_interleave = interleave
        native = _ms.SparseAttentionMath(config, projection=projection, sink=sink)
        if (actual == ctx.reference_signature(native, (inv.x, cos, cos.clone(), mask), ctx.rope_dyn, sparse=True)
                and idx_actual == ctx.reference_signature(native.attention.indexer, idx_in, idx_dyn, sparse=True, names=idx_names)):
            break
    else:
        raise ValueError(f'{path}: sparse attention arithmetic has no certified engine mapping')
    _coordinates(ctx.graph, tuple(tensors[1:]), d, ctx.rope_theta, ctx.max_length, True)
    native.attention.load_state_dict(module.state_dict(), strict=True)
    detail = dict(config=config.to_dict(), index_topk=config.index_topk, index_mode='learned_token_topk', sliding_window=None)
    if sink:
        detail.update(index_mode='tail_token_topk', attention_sink=True, output_gate='sigmoid', requires_full_prefix=True)
    if projection == 'normalized_raw_q_gate':
        detail['fused_q_gate'] = True
    inv.register(ctx, 'sparse_attention', detail, native, coord_roles=inv.coord_roles())


@OP_LOWERING_REGISTRY.register(
    'packed_attention',
    lambda _c, i: (hasattr(i.module, 'query_key_value') or hasattr(i.module, 'qkv_proj')
                   or hasattr(i.module, 'Wqkv') or (hasattr(i.module, 'c_attn') and isinstance(i.module.c_attn, nn.Linear))),
    verifies_inline=False,
)
def _rule_packed_attention(ctx: _LoweringContext, inv: _Invocation):
    req = AttentionLoweringContext(
        graph=ctx.graph, module=inv.module, path=inv.path, members=inv.members, output=inv.output,
        tensors=inv.tensors, boundary=inv.boundary, x=inv.x, seq_len=ctx.seq_len, time=ctx.time,
        rope_theta=ctx.rope_theta, max_length=ctx.max_length, max_position=ctx.max_position,
        checked_coordinates=ctx.checked_coordinates, reference_signature=ctx.reference_signature,
    )
    detail, native, expected, inv.boundary = _lower_packed_attention(req)
    return 'attention', detail, native, expected, True


@OP_LOWERING_REGISTRY.register(
    'dense_mlp',
    lambda c, i: (i.path in c.mlp_bindings or _ms.linear_mlp_pair(i.module) or hasattr(i.module, 'dense_h_to_4h')
                  or (hasattr(i.module, 'fc_in') and hasattr(i.module, 'fc_out'))
                  or (hasattr(i.module, 'up_proj') and not hasattr(i.module, 'gate_proj') and not hasattr(i.module, 'gate_up_proj'))
                  or (hasattr(i.module, 'c_fc') and isinstance(i.module.c_fc, nn.Linear))),
    verifies_inline=False,
)
def _rule_dense_mlp(ctx: _LoweringContext, inv: _Invocation):
    module, path = inv.module, inv.path
    actual = _sr.signature(inv.output, inv.boundary, path + '.')
    for activation in _DENSE_ACTIVATIONS:
        native = _ms.LinearMLPMath(module, activation, ctx.mlp_bindings.get(path))
        expected = ctx.reference_signature(native, (inv.x,), inv.x_dynamics)
        if actual == expected:
            break
    else:
        if (sum(str(n.target) == 'aten.linear.default' for n in inv.members) == 2
                and all(str(n.target) == 'aten.linear.default' or torch.Tag.pointwise in getattr(n.target, 'tags', ()) for n in inv.members)):
            return None
        raise ValueError(f'{path}: dense activation has no certified engine mapping')
    up, down = getattr(module, native.up_name), getattr(module, native.down_name)
    for linear in (up, down):
        _ms.certify_linear(linear, ctx.time, ctx.seq_len)
    _reject(down.weight.shape != (up.weight.shape[1], up.weight.shape[0]), f'{path}: dense MLP must restore hidden width')
    detail = dict(
        width=up.weight.shape[1], intermediate=up.weight.shape[0],
        linear_mlp=dict(up=native.up_name, down=native.down_name, activation=activation),
        up_bias=up.bias is not None, down_bias=down.bias is not None,
    )
    return 'dense_mlp', detail, native, expected, True


@OP_LOWERING_REGISTRY.register('conv1d_packed_attention', lambda _c, i: hasattr(i.module, 'c_attn'), verifies_inline=False)
def _rule_conv1d_packed_attention(ctx: _LoweringContext, inv: _Invocation):
    module, path, tensors = inv.module, inv.path, inv.tensors
    _reject(
        not _is_transposed_affine(module.c_attn) or not _is_transposed_affine(module.c_proj)
        or module.c_attn.weight.shape[1] != 3 * module.split_size
        or module.c_proj.weight.shape != (module.split_size, module.split_size),
        f'{path}: packed attention requires contiguous equal Q/K/V transposed-affine projections',
    )
    internal = len(tensors) == 1
    if internal:
        _reject(not ctx.finite_causal_floor, f'{path}: internal packed attention requires an engine finite-mask runtime guard')
        heads = getattr(module, 'n_head', None)
        _reject(type(heads) is not int or heads <= 0 or module.split_size % heads, f'{path}: internal packed attention requires integral head geometry')
        dim = module.split_size // heads
        floors = [n.args[1] for n in inv.members if str(n.target) == 'aten.mul.Tensor' and isinstance(n.args[0], Node)
                  and str(n.args[0].target) == 'aten.rsub.Scalar' and n.args[0].args[1:] == (1,) and type(n.args[1]) in (int, float)]
        _reject(len(floors) != 1 or not math.isfinite(floors[0]) or floors[0] >= -1024, f'{path}: internal packed attention needs a finite causal floor below -1024')
        bias = getattr(module, 'bias', None)
        _reject(
            not isinstance(bias, torch.Tensor) or bias.ndim != 4 or bias.shape[:2] != (1, 1)
            or min(bias.shape[-2:]) < ctx.max_length
            or not torch.equal(bias[..., :ctx.max_length, :ctx.max_length], bias.new_ones(1, 1, ctx.max_length, ctx.max_length).tril()),
            f'{path}: internal packed attention requires a lower-triangular binary table',
        )
        native = _ms.InternalPackedAttentionMath(module, dim, floors[0])
        scale, expected = native.scale, ctx.reference_signature(native, (inv.x,), inv.x_dynamics)
        inv.boundary, native.engine_math = {tensors[0]: 'x'}, True
    else:
        _reject(len(tensors) != 2, f'{path}: packed attention requires hidden states and one causal mask')
        dim = module.head_dim
        scale, softcap, eager = _ms.attention_features(inv.members, dim, module)
        _reject(eager or softcap is not None, f'{path}: packed attention currently requires SDPA logits')
        native = _ms.PackedAttentionMath(module, scale)
        expected = _sr.rename_boundary(ctx.reference_signature(native, (inv.x, _tril_mask(ctx.seq_len)), ctx.mask_dyn), 'cos', 'mask')
        inv.boundary = {tensors[0]: 'x', tensors[1]: 'mask'}
        _causal_coordinates(ctx.graph, tensors[1], ctx.max_length)
    detail = dict(
        width=module.split_size, head_dim=dim, heads=module.split_size // dim, kv_heads=module.split_size // dim,
        qk_norm=False, rope_neox=True, no_rope=True, packed_conv1d=True, mask_kind='full_causal', sliding_window=None,
        scale=scale, logits_soft_cap=None, alibi_slopes=None, eps=None, biases=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        rope_theta=ctx.rope_theta, max_position=ctx.max_position,
    )
    if internal:
        detail['finite_mask_floor'] = native.floor
    return 'attention', detail, native, expected, False


@OP_LOWERING_REGISTRY.register('conv1d_dense_mlp', lambda _c, i: hasattr(i.module, 'c_fc'), verifies_inline=False)
def _rule_conv1d_dense_mlp(ctx: _LoweringContext, inv: _Invocation):
    if not _is_transposed_affine(inv.module.c_fc) or not _is_transposed_affine(inv.module.c_proj):
        return None
    native = _ms.DenseMLPMath(inv.module)
    expected = ctx.reference_signature(native, (inv.x,), inv.x_dynamics)
    detail = dict(width=inv.module.c_fc.weight.shape[0], intermediate=inv.module.c_fc.weight.shape[1])
    return 'dense_mlp', detail, native, expected, False


@OP_LOWERING_REGISTRY.register(
    'complex_rotary_attention',
    lambda _c, i: hasattr(i.module, 'q_proj') and any(str(n.target) == 'aten.view_as_complex.default' for n in i.members),
    verifies_inline=False,
)
def _rule_complex_rotary_attention(ctx: _LoweringContext, inv: _Invocation):
    module, path, tensors = inv.module, inv.path, inv.tensors
    roles = ('x', 'phase', 'mask')
    _reject(len(tensors) != 3 or not tensors[1].meta['val'].is_complex(), f'{path}: complex rotary attention requires phase and causal mask')
    inv.boundary = dict(zip(tensors, roles))
    scale, softcap, eager = _ms.attention_features(inv.members, module.head_dim, module)
    _reject(softcap is not None or eager, f'{path}: complex rotary logits have no certified engine mapping')
    native = _ms.ComplexAttentionMath(module, scale)
    phase = torch.ones(1, ctx.seq_len, module.head_dim // 2, dtype=torch.complex64)
    expected = ctx.reference_signature(
        native, (inv.x, phase, _tril_mask(ctx.seq_len)),
        ({1: ctx.time}, {1: ctx.time}, {2: ctx.time, 3: ctx.time}), all_outputs=True, names=roles,
    )[0]
    _verify_complex_coordinates(ctx.graph, tensors[1:], module.head_dim, ctx.rope_theta, ctx.max_length, f'{path}: complex rotary')
    detail = _attn_detail(
        module, module.head_dim, scale, ctx.rope_theta, ctx.max_position, complex_rope=True, rope_neox=False,
        qk_l2_eps=getattr(getattr(module, 'qk_norm', None), 'eps', None), biases=_proj_biases(module),
    )
    return 'attention', detail, native, expected, False


@OP_LOWERING_REGISTRY.register(
    'differential_attention',
    lambda _c, i: all(hasattr(i.module, n) for n in ('q_proj', 'lambda_q1', 'lambda_k1', 'lambda_q2', 'lambda_k2', 'groupnorm')),
    verifies_inline=False,
)
def _rule_differential_attention(ctx: _LoweringContext, inv: _Invocation):
    module, path, d = inv.module, inv.path, inv.module.head_dim
    _reject(
        type(module.groupnorm) is not nn.RMSNorm or module.groupnorm.weight is not None
        or module.groupnorm.normalized_shape != (2 * d,) or module.k_proj.out_features // d % 2,
        f'{path}: differential attention requires even KV heads and unaffined pair RMSNorm',
    )
    _reject(len(inv.tensors) != 4, f'{path}: differential attention requires hidden, cosine, sine and causal mask')
    _ms.attention_features(inv.members, d, module)
    native, cos = _ms.DifferentialAttentionMath(module), torch.zeros(1, ctx.seq_len, d)
    expected = ctx.reference_signature(native, (inv.x, cos, cos.clone(), _tril_mask(ctx.seq_len)), ctx.rope_dyn)
    _coordinates(ctx.graph, inv.tensors[1:], d, ctx.rope_theta, ctx.max_length, True, None)
    _reject(any(type(getattr(module, n)) is not nn.Linear for n in ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
            f'{path}: differential attention requires unquantized linear projections')
    detail = _attn_detail(
        module, d, module.scaling, ctx.rope_theta, ctx.max_position, differential=True, rope_neox=True,
        lambda_init=module.lambda_init, pair_norm_eps=module.groupnorm.eps, biases=_proj_biases(module),
    )
    return 'attention', detail, native, expected, False


@OP_LOWERING_REGISTRY.register('standard_attention', lambda _c, i: hasattr(i.module, 'q_proj'), verifies_inline=False)
def _rule_standard_attention(ctx: _LoweringContext, inv: _Invocation):
    req = AttentionLoweringContext(
        graph=ctx.graph, module=inv.module, path=inv.path, members=inv.members, output=inv.output,
        tensors=inv.tensors, boundary=inv.boundary, aliases=inv.aliases, x=inv.x, seq_len=ctx.seq_len,
        time=ctx.time, rope_theta=ctx.rope_theta, max_length=ctx.max_length, max_position=ctx.max_position,
        checked_coordinates=ctx.checked_coordinates, reference_signature=ctx.reference_signature,
    )
    detail, native, expected, inv.boundary, inv.tensors = _lower_standard_attention(req)
    return 'attention', detail, native, expected, True


@OP_LOWERING_REGISTRY.register(
    'gated_mlp',
    lambda _c, i: (_ms.gated_mlp_candidate(i.module) or bool(_ms.gated_mlp_triples(i.module))
                   or _ms.linear_mlp_pair(i.module, packed=True)),
    verifies_inline=False,
)
def _rule_gated_mlp(ctx: _LoweringContext, inv: _Invocation):
    res = _lower_gated_mlp(inv.module, inv.path, inv.output, inv.boundary, inv.x, inv.x_dynamics, ctx.reference_signature)
    if res is None:
        return None
    detail, native, expected = res
    return 'mlp', detail, native, expected, True


@OP_LOWERING_REGISTRY.register('norm', lambda _c, _i: True, verifies_inline=False)
def _rule_norm(ctx: _LoweringContext, inv: _Invocation):
    res = _lower_norm(
        inv.module, inv.path, inv.members, inv.output, inv.boundary, inv.weight,
        inv.input_shape, inv.x, inv.x_dynamics, ctx.reference_signature,
    )
    if res is None:
        return None
    detail, native, expected, verified = res
    _reject(not verified, f'{inv.path}: norm arithmetic does not match the kernel lowering')
    return 'norm', detail, native, expected, verified
