"""Top-level lower() driver and TokenHiddenStream."""
from __future__ import annotations

from contextlib import nullcontext
import copy
from functools import partial
from itertools import permutations, product
import logging

import torch
from torch import nn
from torch.fx import Graph

from infergen.acceleration import (
    emission as _em,
    primitives as gated_delta,
    recurrence as _rk,
    specs as _ms,
    structured_region as _sr,
)
from infergen.acceleration.lowering.coordinates import _rope_rounding
from infergen.acceleration.lowering.driver_dispatch import (
    OP_LOWERING_REGISTRY,
    _Invocation,
    _LoweringContext,
)
from infergen.acceleration.lowering.graph_utils import (
    RoutedExpertMath,
    WeightedSharedExpertMath,
    _attn_detail,
    _describe_expert_bank,
    _expert_bank_candidate,
    _proj_biases,
    _reject,
    _sym_dynamics,
    _zero_probe,
)
from infergen.acceleration.lowering.history_pass import lower_histories
from infergen.acceleration.lowering.invocations import (
    _bind_alias_weights,
    _boundary_tensors,
    _check_residual_time_operations,
    _cleanup_captured_graph,
    _collect_invocations,
    _extract_head_suffix,
    _lower_shared_kv_attention,
    _prepare_invocation_members,
    _validate_sparse_asserts,
)
from infergen.acceleration.lowering.op_lowering import (
    _apply_replacements,
    _scale_embedding_buffers,
    fuse_residual_norms,
)
from infergen.acceleration.lowering.outline import (
    _ACTIVE_OUTLINE,
    _OutlineFallback,
    _check_outlined_input_mutations,
    _inline_outlined_graph,
    _modular_capture,
)
from infergen.compiler.capture.contract import _no_opt_einsum, export_forward
from infergen.compiler.capture.feature_bridge import validate_purity
from infergen.compiler.capture.normalize import unconditional_zero_padding
from infergen.compiler.decomp import fold_single_segment_search
from infergen.compiler.history.state_regions import attention_signatures
from infergen.ir import lowered_state_contract


_MIXER_KINDS = (
    'prefix_attention', 'attention', 'routed_attention', 'sparse_attention', 'dense_mla',
    'block_sparse_attention', 'mixer', 'gated_delta', 'recurrence', 'retention', 'cross_attention',
)


def _capture_and_prepare(
    source, example, time, max_length, sparse, base_functionalize, mixer_acceleration,
    emit_head_suffix_req, _head_suffix_capture, is_moe_node, param_aliases, *, use_outline,
):
    functionalize = base_functionalize
    mixer_ctx = _ms.capture_mixer_regions(source, delta_primitive=gated_delta) if mixer_acceleration else nullcontext((source, {}))
    with mixer_ctx as (capture_source, mixer_specs):
        emit_head_suffix = emit_head_suffix_req and capture_source is source
        if emit_head_suffix:
            source._emit_logits = True
        outline_ctx = (
            _modular_capture(capture_source, mixer_specs)
            if (use_outline and not sparse)
            else nullcontext(dict(by_tid={}, calls=[]))
        )
        expert_certificates = []
        try:
            with (torch.no_grad(), _no_opt_einsum(), unconditional_zero_padding(capture_source),
                  outline_ctx as outline_session):
                ep = export_forward(
                    capture_source, (example,), dynamic_shapes=({0: time},), strict=False, _preserve_moe=True,
                    **({'prefer_deferred_runtime_asserts_over_guards': True} if sparse else {}),
                )
        finally:
            if emit_head_suffix:
                source._emit_logits = False
    has_outline = bool(outline_session['by_tid'])
    if has_outline:
        _check_outlined_input_mutations(ep)
    if not functionalize:
        _sr.fx_functionalize(ep, skip_node=is_moe_node, recompile=False)
    functionalize = functionalize or any(
        getattr(getattr(n.target, '_schema', None), 'is_mutable', False) and not is_moe_node(n)
        for n in ep.graph.nodes
    )
    prev_outline = _ACTIVE_OUTLINE[0]
    if has_outline:
        _ACTIVE_OUTLINE[0] = outline_session
    try:
        ep = _sr.pure_moe_export(ep, source, functionalize=functionalize, recompile=False)
    finally:
        _ACTIVE_OUTLINE[0] = prev_outline
    if sparse:
        _validate_sparse_asserts(ep, max_length)
    expected_outputs = 3 if emit_head_suffix else 1
    if has_outline or mixer_specs:
        _ms.validate_mixer_capture(ep, mixer_specs, expected_outputs=expected_outputs, allow_outlined=has_outline)
    else:
        validate_purity(ep, expected_outputs=expected_outputs)
    fold_single_segment_search(ep)
    graph = ep.module()
    graph.meta['parameter_aliases'] = param_aliases
    if emit_head_suffix:
        out_node = next(n for n in graph.graph.nodes if n.op == 'output')
        stream_out, raw_hidden, raw_logits = out_node.args[0]
        suffix_info = _extract_head_suffix(
            graph, source, raw_hidden, raw_logits, example.numel(),
            bool(getattr(source, '_head_token_stream', False)),
        )
        if suffix_info is not None:
            _head_suffix_capture.update(suffix_info)
        out_node.args = ((stream_out,),)
    _cleanup_captured_graph(graph)
    if has_outline:
        _inline_outlined_graph(graph, source, outline_session)
    return ep, graph, functionalize, expert_certificates, mixer_specs, outline_session


def _annotate_rope_fp16_steps(source, example, time, ep, specs, outline_session):
    rope_specs = [
        s for s in specs if s['kind'] == 'attention' and s.get('rope_neox')
        and not any(s.get(k) for k in ('no_rope', 'inverse_rope', 'complex_rope', 'differential'))
        and s.get('rotary_dim', s['head_dim']) == s['head_dim']
    ]
    if not rope_specs:
        return
    try:
        rope_paths, rope_alias_map = {s['source'] for s in rope_specs}, {}
        calls = outline_session.get('calls', ())
        for ci in calls:
            tmpl = outline_session['by_tid'][ci['tid']]
            if not tmpl['branched'] and ci['path'] != tmpl['path']:
                cp, tp = ci['path'], tmpl['path']
                for rp in rope_paths:
                    if rp == cp or rp.startswith(cp + '.'):
                        rope_alias_map[rp] = tp + rp[len(cp):]
        unique_rope_paths = {rope_alias_map.get(p, p) for p in rope_paths}
        disjoint = lambda p: p not in unique_rope_paths and not any(rp.startswith(p + '.') for rp in unique_rope_paths)
        passthrough_paths = {s['source'] for s in specs if s['kind'] in ('mlp', 'dense_mlp') and disjoint(s['source'])}
        for ci in calls:
            tmpl = outline_session['by_tid'][ci['tid']]
            if not tmpl['branched'] and tmpl['n_out'] == 1 and disjoint(ci['path']):
                passthrough_paths.add(ci['path'])
        rounding = _rope_rounding(
            source, example, time, ep=ep, rope_paths=unique_rope_paths, passthrough_paths=passthrough_paths,
        )
    except Exception as error:
        logging.getLogger(__name__).debug('RoPE dtype capture unavailable: %s', error)
    else:
        for spec in rope_specs:
            spec['rope_fp16_steps'] = rounding.get(rope_alias_map.get(spec['source'], spec['source'])) == 'fp16_steps'


def _finalize_lowered_graph(
    source, graph, specs, replacements, references, *, max_length, fuse_residual_norm,
    allow_unverified_numerics, summary_recenter, bind_request_positions,
):
    _rk.lower_scans(graph, specs, covered={node for members, *_ in replacements for node in members})
    first = next(n for n in graph.graph.nodes if n.op not in ('placeholder', 'get_attr'))
    positions = next((n for n in graph.graph.nodes if n.op == 'placeholder' and n.target == 'positions'), None)
    if positions is None:
        with graph.graph.inserting_before(first):
            positions = graph.graph.placeholder('positions')
    _apply_replacements(graph, replacements, references, positions)
    for node in list(graph.graph.nodes):
        if (node.op == 'call_module' and node.target == '_guards_fn') or str(node.target) == 'aten._assert_tensor_metadata.default':
            graph.graph.erase_node(node)
    graph.graph.eliminate_dead_code(is_impure_node=lambda n: n.op in ('placeholder', 'output'))
    _rk.lower_cumulative(graph, specs, positions)
    _rk.lower_solves(graph, specs, positions, allow_unverified_numerics=allow_unverified_numerics)
    _rk.lower_summaries(graph, specs, positions, allow_unverified_numerics=allow_unverified_numerics, summary_recenter=summary_recenter)
    lower_histories(graph, specs, positions, max_length=max_length, allow_unverified_numerics=allow_unverified_numerics)
    if not any(s['kind'] in _MIXER_KINDS for s in specs):
        sigs = attention_signatures(graph)
        for k, msg in (('recurrence', 'tensor recurrence requires an engine state mapping'),
                       ('dense', 'dense attention requires a certified projection/mask kernel mapping')):
            if hits := [item for item in sigs if item['kind'] == k]:
                raise ValueError(f'{msg}: {hits}')
        raise ValueError('no matching dense attention subgraph')
    if bind_request_positions:
        _em.bind_position_ranges(graph, positions)
    _check_residual_time_operations(graph)
    scaled_embeddings = _scale_embedding_buffers(graph, source)
    if fuse_residual_norm:
        fuse_residual_norms(graph, specs, scaled_embeddings)
    graph.graph.lint()
    graph.recompile()
    for spec in specs:
        spec['state_contract'] = lowered_state_contract(spec)


def _prepare_invocation(ctx: _LoweringContext, path: str, members: list, attention_region) -> _Invocation:
    module = ctx.source.get_submodule(path)
    if _expert_bank_candidate(module) or _ms.short_conv_candidate(module):
        members = [n for n in members if not isinstance(n.meta.get('val'), (torch.SymInt, torch.SymBool))]
    aliases = dict(attention_region.projection_paths) if attention_region is not None else ctx.attention_aliases.get(path, {})
    if aliases:
        module = copy.copy(module)
        module._modules = dict(module._modules)
        for name, original in aliases.items():
            setattr(module, name, module.get_submodule(original))
        if path in ctx.nested_attention or path in ctx.bucket_attention or attention_region is not None:
            module.head_dim = (
                getattr(module, 'self').attention_head_size if path in ctx.nested_attention
                else module.dim_head if path in ctx.bucket_attention else attention_region.head_dim
            )
    weight = getattr(module, 'weight', None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 1:
        region = set(members)
        for node in members:
            if (str(node.target) in (
                    'aten.view.default', 'aten.reshape.default', 'aten.select.int',
                    'aten.slice.Tensor', 'aten.unsqueeze.default', 'aten.squeeze.dim')
                    and node.args[0] not in region):
                region.remove(node)
        members = [n for n in members if n in region]
    return _Invocation(path=path, module=module, members=members, attention_region=attention_region, aliases=aliases, weight=weight)


def _attach_dense_bias(inv: _Invocation) -> None:
    if getattr(inv.module, 'dense_bias', None) is None:
        return
    for user in list(inv.output.users):
        if str(user.target) != 'aten.add.Tensor':
            continue
        other = next((n for n in user.all_input_nodes if n is not inv.output), None)
        if (other is not None and str(other.target) == 'aten.expand_as.default'
                and other.args[0].op == 'get_attr' and other.args[0].target == inv.path + '.dense_bias'):
            inp_node = next(
                n.args[0] for n in inv.members
                if str(n.target) == 'aten.linear.default' and n.args[1].target == inv.path + '.query_key_value.weight'
            )
            _reject(
                tuple(map(str, inp_node.meta['val'].shape)) != tuple(map(str, other.args[1].meta['val'].shape)),
                f'{inv.path}: output bias broadcast shape differs from hidden states',
            )
            other.args = (other.args[0], inp_node)
            inv.members = [*inv.members, other, user]
            inv.member_set, inv.output = set(inv.members), user
            break


def _lower_pre_boundary(ctx: _LoweringContext, inv: _Invocation) -> bool:
    module, path, tensors = inv.module, inv.path, inv.tensors
    if _expert_bank_candidate(module):
        descriptor = _describe_expert_bank(module)
        kind, routed = descriptor['kind'], descriptor['kind'] == 'routed_expert_bank'
        _reject(len(tensors) != (3 if routed else 2), f'{path}: expert bank requires hidden states and explicit routing inputs')
        names = ('x', 'ids', 'weights') if routed else ('x', 'gammas')
        for inputs, grouped in product(permutations(tensors), (False, True) if routed else (False,)):
            vals = [n.meta['val'] for n in inputs]
            if (not vals[0].is_floating_point() or vals[0].ndim not in ((2,) if routed else (2, 3)) or vals[0].shape[-1] != descriptor['width']
                    or any(v.ndim != 2 for v in vals[1:])
                    or (routed and (vals[1].dtype not in (torch.int32, torch.int64) or not vals[2].is_floating_point()
                                    or tuple(map(str, vals[1].shape)) != tuple(map(str, vals[2].shape))))
                    or (not routed and (not vals[1].is_floating_point() or vals[1].shape[-1] != descriptor['experts']))):
                continue
            native = RoutedExpertMath(module, grouped=grouped) if routed else WeightedSharedExpertMath(module)
            if (_sr.signature(inv.output, dict(zip(inputs, names)), path + '.')
                    == ctx.reference_signature(native, tuple(_zero_probe(v) for v in vals),
                                               tuple(_sym_dynamics(v.shape, ctx.time) for v in vals),
                                               all_outputs=True, names=names)[0]):
                inv.tensors = list(inputs)
                break
        else:
            raise ValueError(f'{path}: complete expert indexing, activation, weighting or reduction differs from the bank certificate')
        inv.register(ctx, kind, dict(descriptor, grouped=grouped), native, arg=tuple(inv.tensors))
        return True
    if _ms.short_conv_candidate(module):
        _reject(len(tensors) != 1 or tensors[0].meta['val'].ndim != 3, f'{path}: short convolution requires one [B,T,D] input')
        native = _ms.ShortConvMath(module.conv1d)
        inv.certify(
            ctx, native, (_zero_probe(tensors[0], dtype=torch.float32),), ({1: ctx.time},),
            f'{path}: complete causal convolution, FP32 residual or dtype differs from its certificate',
            boundary={tensors[0]: 'x'},
        )
        inv.register(ctx, 'causal_short_conv', dict(
            width=module.conv1d.in_channels, conv_kernel=module.conv1d.kernel_size[0],
            conv_bias=module.conv1d.bias is not None, weights=list(dict(module.named_parameters())),
        ), native)
        return True
    if inv.attention_region is not None and len(tensors) == 1 and tensors[0].meta['val'].ndim == 2:
        boundary = {tensors[0]: 'x'}
        _bind_alias_weights(boundary, ctx.get_attr_by_target, path, inv.aliases)
        probe = torch.zeros(ctx.seq_len, module.q_proj.in_features, dtype=module.q_proj.weight.dtype)
        actual = _sr.signature(inv.output, boundary, path + '.' if path else '')
        for batch_axis in (False, True):
            native = _ms.CausalProjectionMath(module, batch_axis=batch_axis)
            if actual == ctx.reference_signature(native, (probe,), ({0: ctx.time},)):
                break
        else:
            raise ValueError(f'{path}: intrinsic causal attention does not match projected SDPA')
        d = module.head_dim
        _reject(
            module.q_proj.out_features % module.k_proj.out_features
            or module.v_proj.out_features != module.k_proj.out_features
            or module.k_proj.out_features % d,
            'intrinsic single-stream SDPA requires divisible Q/K/V head geometry',
        )
        detail = _attn_detail(
            module, d, d ** -0.5, ctx.rope_theta, ctx.max_position, output_width=module.o_proj.out_features,
            value_head_dim=d, projection_paths=inv.aliases, biases=_proj_biases(module, inv.aliases), no_rope=True,
            value_scale=None, inverse_rope=False, rope_parameters={}, position_scaling=None, output_projection='o_proj',
            arithmetic_layout=None, output_gate=False, gate_per_head=False, gate_bias=False, attention_sink=False,
            qk_centered=False, key_multiplier=None, norm_post_rope=False, norm_projection=False, output_norm_eps=None,
            sliding_window=None, query_multiplier=None, logits_soft_cap=None, alibi_slopes=None, rope_neox=True,
            rotary_dim=d, norm_names=(), qk_affine=[], eps=None,
        )
        inv.register(ctx, 'attention', detail, native)
        return True
    return False


def _prepare_boundary_inputs(ctx: _LoweringContext, inv: _Invocation) -> None:
    _reject(
        hasattr(inv.module, 'q_proj') and len(inv.tensors) < 2,
        f'{inv.path}: attention boundary needs hidden states and coordinate or mask inputs, got {len(inv.tensors)} tensor inputs',
    )
    inv.boundary = dict(zip(inv.tensors, ('x', 'cos', 'sin', 'mask')))
    _bind_alias_weights(inv.boundary, ctx.get_attr_by_target, inv.path, inv.aliases)
    inv.input_shape = inv.tensors[0].meta['val'].shape
    if any(isinstance(d, torch.SymInt) and d.node.hint is None for d in inv.input_shape):
        shapes = ctx.get_concrete_shapes()
        inv.x = torch.zeros(shapes[inv.tensors[0]], dtype=inv.tensors[0].meta['val'].dtype)
    else:
        inv.x = _zero_probe(inv.tensors[0])
    inv.x_dynamics = ({
        axis: ctx.token_dim(d)
        for axis, d in enumerate(inv.input_shape)
        if isinstance(d, torch.SymInt) and d.node.hint is not None
    },)


def _lower_invocation(ctx: _LoweringContext, path: str, members: list, attention_region) -> None:
    inv = _prepare_invocation(ctx, path, members, attention_region)
    if path in ctx.mixer_specs:
        _reject(len(inv.members) != 1 or str(inv.members[0].target) != 'infergen.engine_mixer_capture.default',
                'expected one certified mixer boundary')
        kind = ctx.mixer_specs[path].get('kind', 'mixer')
        ref = gated_delta.DeltaReference(inv.module) if kind == 'gated_delta' else _ms.MixerReference(inv.module)
        inv.register(
            ctx, kind, dict(ctx.mixer_specs[path], weights=list(dict(inv.module.named_parameters()))),
            ref, out=inv.members[0], arg=inv.members[0].args[0], is_ref=True,
        )
        return
    inv.members = _prepare_invocation_members(inv.module, path, inv.members)
    inv.member_set = set(inv.members)
    inv.exits = [n for n in inv.members if any(u not in inv.member_set for u in n.users) and isinstance(n.meta.get('val'), torch.Tensor)]
    if hasattr(inv.module, 'q_proj') and hasattr(inv.module, 'q_norm') and (hasattr(inv.module, 'v_norm') or not hasattr(inv.module, 'k_proj')):
        detail, native, inv.tensors, coord_roles = _lower_shared_kv_attention(
            ctx.graph, inv.module, path, inv.members, inv.exits, ctx.time, ctx.rope_theta,
            ctx.max_length, ctx.max_position, ctx.functionalize, ctx.specs, ctx.replacements,
            ctx.checked_coordinates, ctx.kv_producers,
        )
        inv.register(ctx, 'attention', detail, native, out=tuple(inv.exits),
                     arg=(inv.tensors[0], *inv.tensors[4:]), coord_roles=coord_roles)
        return
    _reject(len(inv.exits) != 1, f'{path}: expected one tensor output, got {len(inv.exits)}')
    inv.output = inv.exits[0]
    _attach_dense_bias(inv)
    inv.tensors = _boundary_tensors(inv.members, inv.member_set)
    if _lower_pre_boundary(ctx, inv):
        return
    _prepare_boundary_inputs(ctx, inv)
    OP_LOWERING_REGISTRY.dispatch(ctx, inv)


def lower(
    source: nn.Module, example: torch.Tensor, *, max_length: int, rope_theta: float | None,
    max_position: int | None, fuse_residual_norm: bool = True, _mixer_acceleration: bool = False,
    _finite_causal_floor: bool = False, allow_unverified_numerics: bool = False,
    summary_recenter: bool = False, bind_request_positions: bool = True,
    detect_rope_fp16: bool = True, _head_suffix_capture: object = None,
) -> tuple[list[dict], Graph]:
    all_mods = list(source.modules())
    block_sparse = any(_ms.block_candidate(m) for m in all_mods)
    base_functionalize = any(hasattr(m, 'kv_a_proj_with_mqa') for m in all_mods)
    capture_min = max([3] + [
        m.keep_window_size + 1 for m in all_mods
        if hasattr(m, 'dt_proj') and hasattr(m, 'A') and hasattr(m, 'keep_window_size') and m.keep_window_size < max_length
    ])
    if example.numel() < capture_min:
        example = example.new_zeros(capture_min)
    time = torch.export.Dim('tokens', min=capture_min, max=max(max_length, capture_min + 1))
    sparse = block_sparse or any(hasattr(m, 'indexer') and hasattr(m, 'kv_a_proj_with_mqa') for m in all_mods)
    emit_head_suffix_req = _head_suffix_capture is not None and bool(getattr(source, '_can_emit_logits', False))
    modules = dict(source.named_modules())
    is_moe_node = lambda node: any(p in modules and _sr.moe_candidate(modules[p]) for p, _ in node.meta.get('nn_module_stack', {}).values())
    parameter_aliases_map = {}
    for name, param in source.named_parameters(remove_duplicate=False):
        parameter_aliases_map.setdefault(id(param), []).append(name)
    param_aliases = {name: names for names in parameter_aliases_map.values() if len(names) > 1 for name in names}
    capture_args = (
        source, example, time, max_length, sparse, base_functionalize, _mixer_acceleration,
        emit_head_suffix_req, _head_suffix_capture, is_moe_node, param_aliases,
    )
    try:
        ep, graph, functionalize, expert_certificates, mixer_specs, outline_session = _capture_and_prepare(*capture_args, use_outline=True)
    except _OutlineFallback:
        if _head_suffix_capture is not None:
            _head_suffix_capture.clear()
        ep, graph, functionalize, expert_certificates, mixer_specs, outline_session = _capture_and_prepare(*capture_args, use_outline=False)
    indexed_experts = {item['source'].rsplit('.', 1)[0]: item for item in expert_certificates}
    reference_signature = partial(_sr.reference, functionalize=functionalize)
    nodes, invocations, attention_aliases, nested_attention, bucket_attention, mlp_bindings = _collect_invocations(
        graph, modules, indexed_experts, mixer_specs, time, reference_signature,
    )
    get_attr_by_target = {}
    for n in nodes:
        if n.op == 'get_attr':
            get_attr_by_target.setdefault(n.target, []).append(n)
    ctx = _LoweringContext(
        source=source, graph=graph, example=example, seq_len=example.numel(), time=time,
        max_length=max_length, rope_theta=rope_theta, max_position=max_position,
        functionalize=functionalize, finite_causal_floor=_finite_causal_floor,
        indexed_experts=indexed_experts, mixer_specs=mixer_specs,
        attention_aliases=attention_aliases, nested_attention=nested_attention,
        bucket_attention=bucket_attention, mlp_bindings=mlp_bindings,
        get_attr_by_target=get_attr_by_target, reference_signature=reference_signature,
    )
    for path, members, attention_region in invocations:
        _lower_invocation(ctx, path, members, attention_region)
    if detect_rope_fp16:
        _annotate_rope_fp16_steps(source, example, time, ep, ctx.specs, outline_session)
    _finalize_lowered_graph(
        source, graph, ctx.specs, ctx.replacements, ctx.references,
        max_length=max_length, fuse_residual_norm=fuse_residual_norm,
        allow_unverified_numerics=allow_unverified_numerics,
        summary_recenter=summary_recenter, bind_request_positions=bind_request_positions,
    )
    return ctx.specs, graph


class TokenHiddenStream(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self._emit_logits = False
        self._head_token_stream = _em._is_token_stream(inner)
        self._can_emit_logits = self._head_token_stream

    def get_input_embeddings(self):
        return self.inner.get_input_embeddings()

    def get_output_embeddings(self):
        return self.inner.get_output_embeddings()

    def forward(self, tokens):
        err = 'token-to-logits source requires one output head invocation'
        raw_hidden, logits = _em._hook_capture(
            self.get_output_embeddings().register_forward_pre_hook,
            lambda _module, args: args[0],
            lambda: self.inner(tokens),
            err,
        )
        result = raw_hidden.squeeze(0) if raw_hidden.ndim == 3 and raw_hidden.shape[0] == 1 else raw_hidden
        _reject(result.ndim != 2 or result.shape[0] != tokens.shape[0], 'token-to-logits head input must have one hidden row per token')
        if self._emit_logits:
            _reject(not isinstance(logits, torch.Tensor), err)
            return result, raw_hidden, logits
        return result
