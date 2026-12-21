"""MoE, packed/standard attention, gated MLP, norm lowering, and residual norm fusion."""

from itertools import product
import math
import operator

import torch
from torch import nn
from torch.fx import Node

from infergen.acceleration import emission as _em, specs as _ms, structured_region as _sr

from infergen.acceleration.lowering.graph_utils import (
    _ACTIVATIONS,
    _UNVERIFIED_ACTIVATIONS,
    _resolve_attr,
    _zero_probe,
    _sym_dynamics,
    _reject,
)
from infergen.acceleration.lowering.coordinates import (
    _sig_ops,
)
from infergen.acceleration.lowering.invocations import (
    _certify_region_module,
)
from infergen.acceleration.lowering.attention_lowering import (
    AttentionLoweringContext,
    _extract_log_position_scaling,
    _fast_attention_sig,
    _fast_norm_sig,
    _lower_packed_attention,
    _lower_standard_attention,
)


def _moe_result(kind, detail, native, *, ref=None, rep=None, arg=None):
    return dict(spec_kind=kind, ref_kind=ref or kind, rep_kind=rep or kind, rep_arg=arg, detail=detail, native=native)


def _lower_token_routed_moe(module, path, output, tensors, boundary, x, x_dynamics, time, reference_signature):
    _reject(len(tensors) != 2 or tensors[1].meta['val'].dtype != torch.int64 or tensors[1].meta['val'].ndim != 2,
            f'{path}: token-routed MoE requires aligned int64 token ids as its second input')
    native = _ms.TokenRoutedMoEMath(module)
    expected = reference_signature(native, (x, _zero_probe(tensors[1], dtype=torch.int64)), (*x_dynamics, _sym_dynamics(tensors[1], time)))
    _reject(_sr.signature(output, boundary, path + '.') != expected,
            f'{path}: token-table routing, sqrt-softplus scores or clamped expert arithmetic differs from the canonical region')
    e, twice_i, width = module.experts.gate_up_proj.shape
    config = dict(
        hidden_size=width, intermediate_size=twice_i // 2, num_local_experts=e, num_experts_per_tok=native.top_k,
        shared_intermediate_size=module.shared_experts.gate_proj.out_features, swiglu_limit=native.limit,
        routed_scaling_factor=native.scale, token_table_size=module.gate.tid2eid.shape[0],
    )
    return _moe_result('token_routed_moe', dict(config=config), native, ref='moe', arg=tuple(tensors))


def _lower_specialized_moe(module, path, actual, x, x_dynamics, reference_signature):
    if not hasattr(module.experts, 'gate_up_proj'):
        config = {
            n: getattr(module.config, n) for n in (
                'hidden_size', 'n_routed_experts', 'n_shared_experts', 'moe_intermediate_size',
                'moe_shared_expert_intermediate_size', 'moe_latent_size', 'mlp_hidden_act', 'mlp_bias',
                'num_experts_per_tok', 'routed_scaling_factor', 'n_group', 'topk_group', 'norm_topk_prob',
            )
        }
        _reject(config.get('moe_latent_size') is not None or config.get('mlp_bias') or config.get('n_shared_experts') != 1 or config.get('mlp_hidden_act') != 'relu2',
                f'{path}: ungated experts require bias-free ReLU-squared projections, one shared expert and no latent projection')
        native = _ms.UngatedMoEMath(config)
        _certify_region_module(native, module, x, x_dynamics, actual, reference_signature, f'{path}: ungated expert arithmetic differs from the certified region')
        return _moe_result('ungated_moe', dict(config=config), native)
    if hasattr(module, 'router') and hasattr(module.router, 'bias') and all(hasattr(module.experts, f) for f in ('gate_up_proj_bias', 'down_proj_bias', 'alpha', 'limit')):
        experts = module.experts
        router = module.router
        e, width = router.weight.shape
        intermediate = experts.down_proj.shape[1]
        _reject((not getattr(experts, 'is_transposed', False) or getattr(experts, 'is_concatenated', True)
                or experts.gate_up_proj.shape != (e, width, 2 * intermediate) or experts.down_proj.shape != (e, intermediate, width)
                or experts.gate_up_proj_bias.shape != (e, 2 * intermediate) or experts.down_proj_bias.shape != (e, width)
                or router.bias.shape != (e,) or type(router.top_k) is not int or not 0 < router.top_k <= e
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in (experts.alpha, experts.limit))),
                f'{path}: biased clamped experts require interleaved transposed weights and finite activation bounds')
        config = dict(hidden_size=width, intermediate_size=intermediate, num_local_experts=e, num_experts_per_tok=router.top_k,
                      swiglu_alpha=experts.alpha, swiglu_limit=experts.limit)
        native = _ms.BiasedClampedMoEMath(config)
        _certify_region_module(native, module, x, x_dynamics, actual, reference_signature, f'{path}: biased clamped expert arithmetic differs from the canonical region')
        return _moe_result('biased_clamped_moe', dict(config=config), native, ref='moe', rep='moe')
    if (hasattr(module, 'router') and hasattr(module.router, 'weight') and hasattr(module.router, 'top_k')
            and module.experts.gate_up_proj.ndim == 3 and module.experts.gate_up_proj.shape[1] == module.router.weight.shape[1]
            and hasattr(module, 'shared_expert') and not hasattr(module, 'shared_expert_gate') and _ms.gated_mlp_candidate(module.shared_expert)):
        native = _ms.InputWeightedMoEMath(module)
        _reject(actual != reference_signature(native, (x,), x_dynamics), f'{path}: input-weighted MoE arithmetic has no certified engine mapping')
        e, d, twice_i = module.experts.gate_up_proj.shape
        detail = dict(width=d, intermediate=twice_i // 2, experts=e, top_k=native.top_k, normalize=False, activation='silu',
                      input_weighted=True, transposed_experts=True, router_weight='router.weight', shared_mlp='shared_expert',
                      shared_intermediate=module.shared_expert.gate_proj.out_features,
                      engine_entry='vllm.model_executor.layers.fused_moe.fused_moe.fused_experts')
        return _moe_result('moe', detail, native)
    if hasattr(module.experts, 'swiglu_alpha') and hasattr(module, 'shared_experts') and hasattr(module.gate, 'e_score_correction_bias'):
        e, twice_i, width = module.experts.gate_up_proj.shape
        config = dict(hidden_size=width, intermediate_size=twice_i // 2, num_local_experts=e, num_experts_per_tok=module.gate.top_k,
                      shared_intermediate_size=module.shared_experts.gate_up_proj.out_features // 2,
                      swiglu_alpha=module.experts.swiglu_alpha, swiglu_limit=module.experts.swiglu_limit,
                      routed_scaling_factor=module.routed_scaling_factor)
        native = _ms.ClampedMoEMath(config)
        _certify_region_module(native, module, x, x_dynamics, actual, reference_signature, f'{path}: clamped MoE arithmetic differs from the canonical region')
        return _moe_result('clamped_moe', dict(config=config), native)
    return None


def _collect_moe_router_rules(module, router):
    return [rule for cond, rule in (
        (hasattr(router, 'expert_selection_fn'), 'selected_activation'),
        (hasattr(router, 'norm_min'), 'softmax_bias_clamp'),
        (hasattr(router, 'router_scaling_factor'), 'sigmoid_bias_epsilon_scale'),
        (hasattr(router, 'norm_topk_prob') and hasattr(router, 'e_score_correction_bias'), 'logit_bias_selected_sigmoid'),
        (hasattr(router, 'topk_method'), 'unrenormalized_softmax_scale'),
        (hasattr(router, 'router_jitter_noise'), 'masked_independent_softmax'),
        (hasattr(router, 'router_logit_softcapping'), 'sigmoid_bias_output_scale'),
        (hasattr(module, 'expert_bias') and hasattr(router, 'route_scale'), 'sigmoid_external_bias_scale'),
        (hasattr(module, 'expert_bias') and hasattr(router, 'routed_scaling_factor') and hasattr(router, 'norm_topk_prob'), 'sigmoid_external_bias_epsilon_scale'),
        (getattr(router, 'num_group', None) is None and all(hasattr(router, f) for f in ('e_score_correction_bias', 'routed_scaling_factor', 'norm_topk_prob')), 'sigmoid_bias_probability_scale'),
    ) if cond]


def _build_moe_detail(module, router, native, normalize, topk_softmax, satr):
    e, twice_i, d = module.experts.gate_up_proj.shape
    if native.transposed_experts:
        twice_i, d = d, twice_i
    rparam = 'router' if topk_softmax else 'gate'
    shared_int = native.shared_experts.gate_proj.out_features if native.shared_experts is not None else None
    engine_entry = (
        'vllm.model_executor.layers.activation.SiluAndMulWithClamp' if native.swiglu_limit is not None
        else 'vllm.model_executor.layers.fused_moe.fused_moe.fused_experts'
    )
    detail = dict(
        width=d, intermediate=twice_i // 2, experts=e, top_k=native.top_k, normalize=normalize, activation='silu',
        biased_selection=native.biased_selection, transposed_experts=native.transposed_experts,
        softmax_before_topk=native.softmax_before_topk, engine_entry=engine_entry,
    )
    if native.swiglu_limit is not None:
        detail['swiglu_limit'] = native.swiglu_limit
    if topk_softmax and shared_int is not None:
        detail['shared_sum_intermediate'] = shared_int
    for attr, wname in (('wg', 'gate.wg.weight'), ('gate', 'router.gate.weight')):
        if type(getattr(router, attr, None)) is nn.Linear:
            detail['router_weight'] = wname
    if hasattr(module, 'shared_mlp'):
        detail['shared_mlp'] = 'shared_mlp'
        detail['shared_intermediate'] = module.shared_mlp.gate_proj.out_features
    if native.router_rule is not None:
        router_attr_names = (
            'expert_selection_fn', 'norm_topk_prob', 'norm_min', 'router_scaling_factor',
            'routed_scaling_factor', 'topk_method', 'num_group', 'topk_group', 'router_jitter_noise',
            'router_logit_softcapping', 'route_scale',
        )
        detail.update(
            router_math=dict(
                rule=native.router_rule,
                attributes={n: getattr(native.gate, n) for n in router_attr_names if hasattr(native.gate, n)},
                gate_bias=hasattr(native.gate, 'e_score_correction_bias'),
                statics_bias=hasattr(native.gate, 'moe_statics'),
                shared_combination=native.shared_combination,
                fp32_combine=native.fp32_combine,
                output_scale=native.output_scale,
            ),
            shared_intermediate=shared_int,
            router_parameter=rparam,
        )
    if native.shared_expert is not None:
        detail.update(routing_rule='softmax_topk_sigmoid_shared_packed_silu', shared_intermediate=native.shared_expert.gate_proj.out_features)
    if native.post_mlp_layernorm is not None:
        detail['post_mlp_norm_eps'] = native.post_mlp_layernorm.eps
    if topk_softmax and native.router_rule is None:
        detail['routing_rule'] = 'topk_softmax_packed_silu'
    if satr and native.shared_expert is None:
        detail.update(routing_rule='softmax_all_then_topk_renormalize', router_parameter=rparam)
    if native.group_limited:
        detail.update(
            group_limited={n: getattr(native.gate, n) for n in ('num_group', 'topk_group', 'norm_topk_prob', 'routed_scaling_factor')},
            shared_intermediate=shared_int,
        )
    return detail


def _lower_moe(module, path, output, tensors, boundary, x, x_dynamics, time, reference_signature):
    if isinstance(getattr(getattr(module, 'gate', None), 'tid2eid', None), torch.Tensor):
        return _lower_token_routed_moe(module, path, output, tensors, boundary, x, x_dynamics, time, reference_signature)
    actual = _sr.signature(output, boundary, path + '.')
    specialized = _lower_specialized_moe(module, path, actual, x, x_dynamics, reference_signature)
    if specialized is not None:
        return specialized
    topk_softmax = not hasattr(module, 'gate') and hasattr(module, 'router')
    router = module.router if topk_softmax else module.gate
    router_rules = _collect_moe_router_rules(module, router)
    candidates = [(True, False, None, False), (False, False, None, False), (True, True, None, False), (False, False, None, True)] + [
        (True, False, r, False) for r in router_rules
    ]
    for normalize, satr, router_rule, sbt in candidates:
        native = _ms.MoEMath(module, normalize, topk_softmax=topk_softmax, softmax_all_then_topk_renormalize=satr, router_rule=router_rule, softmax_before_topk=sbt)
        expected = reference_signature(native, (x,), x_dynamics)
        if type(getattr(router, 'wg', None)) is nn.Linear:
            expected = _sr.rename_boundary(expected, 'gate.weight', 'gate.wg.weight')
        if hasattr(module, 'shared_mlp'):
            for name in module.shared_mlp.state_dict():
                expected = _sr.rename_boundary(expected, 'shared_experts.' + name, 'shared_mlp.' + name)
        if topk_softmax:
            expected = _sr.rename_boundary(expected, 'gate.weight', 'router.gate.weight' if type(getattr(router, 'gate', None)) is nn.Linear else 'router.weight')
        if actual == expected:
            break
    _reject(actual != expected, f'{path}: MoE routing, experts or weighted reduction has no certified engine mapping')
    detail = _build_moe_detail(module, router, native, normalize, topk_softmax, satr)
    return _moe_result('moe', detail, native)


def _fast_mlp_sig(native, module):
    if (native.packed_name or native.gate_multiplier is not None or native.down_multiplier is not None
            or native.activation_sparsity > 0.0 or native.ffn_sub_norm is not None
            or native.hidden_act not in ('silu', 'gelu', 'gelu_pytorch_tanh')):
        return None
    names = (native.gate_name, native.up_name, native.down_name)
    projs = [getattr(module, n) for n in names]
    if not all(_ms._is_plain_linear(p) for p in projs):
        return None
    g, u = _ms._sig_linear('x', names[0], projs[0]), _ms._sig_linear('x', names[1], projs[1])
    act = (('aten.silu.default', (g,), ()) if native.hidden_act == 'silu'
           else ('aten.gelu.default', (g,), ()) if native.hidden_act == 'gelu'
           else ('aten.gelu.default', (g,), (('approximate', 'tanh'),)))
    return _ms._sig_linear(_ms._sig_mul(act, u), names[2], projs[2])

def _lower_gated_mlp(module, path, output, boundary, x, x_dynamics, reference_signature):
    actual, hidden_act, matched_names, packed_view = _sr.signature(output, boundary, path + '.'), None, None, False
    standard_gated, pair = _ms.gated_mlp_candidate(module), _ms.linear_mlp_pair(module, packed=True)
    packed_mlp = hasattr(module, 'gate_up_proj') or bool(pair)
    options = (*_ACTIVATIONS, *_UNVERIFIED_ACTIVATIONS, *(('swiglu_clamp',) if hasattr(module, 'swiglu_alpha') and hasattr(module, 'swiglu_limit') else ()))
    a_ops = _sig_ops(actual)
    def _act_prio(act):
        if act == 'silu':
            return 0 if 'aten.silu.default' in a_ops else 2
        if act in ('gelu', 'gelu_pytorch_tanh'):
            if 'aten.gelu.default' not in a_ops:
                return 2
            want_tanh = "('approximate', 'tanh')" in repr(actual)
            return 0 if (act == 'gelu_pytorch_tanh') == want_tanh else 1
        if act == 'relu2':
            return 0 if 'aten.relu.default' in a_ops else 2
        return 1
    options = tuple(sorted(options, key=_act_prio))
    variants = ((False, True) if pair else (False,)) if packed_mlp else _ms.gated_mlp_triples(module)
    expected = None
    for cand, variant in product(options, variants):
        native = (_ms.MLPMath(module, cand, variant) if packed_mlp
                  else _ms.MLPMath(module, cand, False, names=None if variant == ('gate_proj', 'up_proj', 'down_proj') else variant))
        fast = _fast_mlp_sig(native, module)
        if fast is not None and actual == fast:
            expected = fast
        else:
            expected = reference_signature(native, (x,), x_dynamics)
        if actual == expected:
            hidden_act = cand
            if packed_mlp:
                packed_view = variant
            else:
                matched_names = variant
            break
    if hidden_act is None:
        if not standard_gated and not packed_mlp:
            return None
        act_name = type(getattr(module, 'act_fn', None)).__name__
        raise ValueError(f'{path}: unsupported gated activation {act_name}; missing certified vLLM {act_name} + Mul mapping '
                         '(certified: SiluAndMul, GeluAndMul none/tanh, ReLUSquaredActivation + Mul)')
    if hidden_act in _UNVERIFIED_ACTIVATIONS:
        raise ValueError(f'{path}: {hidden_act} is not certified: vLLM {_UNVERIFIED_ACTIVATIONS[hidden_act]} '
                         'CUDA rounding differs from the captured formula; native checkpoint token parity has not been established')
    proj_names = pair if pair else ('gate_up_proj', 'down_proj') if packed_mlp else matched_names
    projections = [getattr(module, n) for n in proj_names]
    _reject(any(type(p) is not nn.Linear for p in projections), f'{path}: only unquantized gated linear projections are lowered')
    up = projections[0]
    _reject(packed_mlp and (up.out_features != 2 * projections[1].in_features or projections[1].out_features != up.in_features),
            f'{path}: packed gated MLP must restore hidden width')
    detail = dict(width=up.in_features, intermediate=up.out_features // (2 if packed_mlp else 1), packed_mlp=packed_mlp,
                  packed_mlp_names=proj_names if packed_mlp else None, hidden_act=hidden_act,
                  biases=[n for n, p in zip(proj_names, projections) if p.bias is not None])
    if not packed_mlp and matched_names != ('gate_proj', 'up_proj', 'down_proj'):
        detail['mlp_names'] = list(matched_names)
    if hidden_act == 'swiglu_clamp':
        detail.update(alpha=module.swiglu_alpha, limit=module.swiglu_limit)
    sparsity = getattr(module, 'activation_sparsity', 0.0)
    _reject(type(sparsity) not in (int, float) or not math.isfinite(sparsity) or not 0 <= sparsity < 1,
            f'{path}: activation sparsity must be finite and in [0, 1)')
    if sparsity:
        detail['activation_sparsity'] = sparsity
    for name in ('gate_multiplier', 'down_multiplier'):
        if hasattr(module, name):
            val = getattr(module, name)
            _reject(type(val) not in (int, float) or not math.isfinite(val), f'{path}: MLP multiplier must be a finite scalar')
            detail[name] = val
    if hasattr(module, 'ffn_sub_norm'):
        norm = _ms.NormMath(module.ffn_sub_norm, False)
        _reject(norm.weight.shape != (getattr(module, proj_names[-1]).in_features,), f'{path}: intermediate RMSNorm must match down projection input')
        detail['ffn_sub_norm_eps'] = norm.eps
    if packed_mlp and up.bias is not None:
        detail['biases'] = ['gate_proj', 'up_proj', *(['down_proj'] if projections[1].bias is not None else [])]
    return detail, native, expected

def _lower_norm(module, path, members, output, boundary, weight, input_shape, x, x_dynamics, reference_signature):
    actual = _sr.signature(output, boundary, path + '.')
    flatten_affine = (isinstance(weight, torch.Tensor) and weight.ndim == 1 and x.ndim >= 3 and weight.numel() != x.shape[-1]
                      and all(type(d) is int for d in input_shape[-2:]) and weight.numel() == x.shape[-2] * x.shape[-1]
                      and tuple(output.meta['val'].shape) == (*input_shape[:-2], weight.numel()))
    _reject(isinstance(weight, torch.Tensor) and weight.ndim == 1 and weight.shape[-1] != x.shape[-1] and not flatten_affine,
            f'{path}: normalization reshapes head dimensions before applying its affine weight; no certified kernel mapping')
    member_ops = {str(n.target) for n in members}
    if flatten_affine:
        raw_options = ((False, False), (True, False), (False, 'variance'))
    else:
        raw_options = []
        if 'aten.rms_norm.default' in member_ops:
            raw_options.append((False, 'rms'))
        raw_options.extend(((False, False), (True, False)))
        if 'aten.native_layer_norm.default' in member_ops or 'aten.layer_norm.default' in member_ops:
            raw_options.extend(((False, 'native'), (True, 'native')))
        if 'aten.sub.Tensor' in member_ops:
            raw_options.append((False, 'math'))
    flatten_width = (-1 if any(str(n.target) in ('aten.view.default', 'aten.reshape.default')
                               and n.args[1][-1] == -1 and n.meta['val'].ndim == x.ndim - 1 for n in members) else weight.numel()) if flatten_affine else None
    reference, layer_norm, expected = None, False, None
    for centered, layer_norm in raw_options:
        reference = _ms.NormMath(module, centered, layer_norm, flatten_width)
        fast = _fast_norm_sig(reference, x.dtype)
        if fast is not None and actual == fast:
            expected = fast
            break
        expected = reference_signature(reference, (x,), x_dynamics)
        if actual == expected:
            break
    else:
        if (not list(module.parameters()) and not list(module.buffers())
                and all(torch.Tag.pointwise in getattr(n.target, 'tags', ())
                        or (str(n.target) == 'aten.mean.dim' and n.args[1:] == ([-1], True)) for n in members)):
            return None
        if reference is None:
            reference = _ms.NormMath(module, False, False, flatten_width)
    detail = dict(width=int(x.shape[-1]), eps=torch.finfo(x.dtype).eps if reference.eps is None else reference.eps,
                  affine=reference.weight is not None, centered=reference.centered,
                  layer_norm=bool(layer_norm) and layer_norm != 'rms', bias=reference.bias is not None,
                  **({'affine_width': weight.numel()} if flatten_affine else {}))
    return detail, reference, expected, actual == expected

def _apply_replacements(graph, replacements, references, positions):
    lowered, resolve = {}, lambda n: lowered.get(n, n)
    _WITH_POS_EXTRA = ('retention', 'cross_attention')
    _DIRECT_TUPLE = ('prefix_attention', 'token_routed_moe', 'routed_expert_bank', 'weighted_shared_expert_bank')
    _WITH_POS = ('attention', 'routed_attention', 'sparse_attention', 'dense_mla', 'block_sparse_attention', 'gated_delta', 'causal_short_conv')
    for _, output, x, index, kind in replacements:
        graph.add_submodule(f'kernels_{index}', references[index])
        inputs = x if isinstance(x, tuple) else (x,)
        anchor = output[0] if isinstance(output, tuple) else output
        with graph.graph.inserting_before(anchor):
            if isinstance(output, tuple) or kind in _WITH_POS_EXTRA:
                arguments = (resolve(inputs[0]), positions, *(resolve(n) for n in inputs[1:]))
            elif kind in _DIRECT_TUPLE:
                arguments = tuple(resolve(n) for n in inputs)
            elif kind in _WITH_POS:
                arguments = (resolve(inputs[0]), positions)
            else:
                arguments = (resolve(inputs[0]),)
            rep = graph.graph.call_module(f'kernels_{index}', arguments)
            if isinstance(output, tuple):
                for i, node in enumerate(output):
                    value = graph.graph.call_function(operator.getitem, (rep, i))
                    value.meta = node.meta.copy()
                    node.replace_all_uses_with(value)
                    lowered[node] = value
                continue
        rep.meta = output.meta.copy()
        output.replace_all_uses_with(rep)
        lowered[output] = rep

def _scale_embedding_buffers(graph, source):
    embedding_buffers = {id(v) for m in source.modules() if isinstance(m, nn.Embedding)
                         for v in m.buffers(recurse=False) if v.numel() == 1}
    scaled = set()
    for node in graph.graph.nodes:
        if str(node.target) != 'aten.mul.Tensor':
            continue
        left, right = node.args
        if isinstance(left, Node) and str(left.target) == 'aten.embedding.default' and isinstance(right, Node) and right.op == 'get_attr':
            value = _resolve_attr(graph, right.target)
            if id(value) in embedding_buffers:
                node.target = torch.ops.aten.mul.Scalar
                node.args = (left, value.item())
                scaled.add(node)
    graph.graph.eliminate_dead_code()
    return scaled

_FRESH_RESIDUAL_OPS = frozenset({
    'aten.embedding.default', 'aten.linear.default', 'aten.addmm.default', 'aten.mm.default',
    'aten.bmm.default', 'aten.matmul.default', 'aten.add.Tensor', 'aten.sub.Tensor',
    'aten.mul.Tensor', 'aten.mul.Scalar', 'aten.div.Tensor', 'aten.div.Scalar',
    'aten.clone.default', 'aten.contiguous.default', 'aten.cat.default',
})
_VIEW_RESIDUAL_OPS = frozenset({
    'aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default',
    'aten.slice.Tensor', 'aten.select.int', 'aten.transpose.int', 'aten.permute.default',
    'aten.expand.default', 'aten.expand_as.default', 'aten.unsqueeze.default',
    'aten.squeeze.dim', 'aten.squeeze.default', 'aten.narrow.default', 'aten.movedim.int',
    'aten.split.Tensor', 'aten.split_with_sizes.default', 'aten.chunk.default',
    'aten.unbind.int', 'aten.alias.default', 'aten.t.default',
})

def fuse_residual_norms(graph, specs, scaled_embeddings=()):
    scaled = set(scaled_embeddings)
    order = {node: i for i, node in enumerate(graph.graph.nodes)}

    def _can_mutate_residual(arg, add_node):
        is_fresh = (
            arg.op == 'call_module'
            or arg in scaled
            or str(arg.target) in _FRESH_RESIDUAL_OPS
            or (arg.target is operator.getitem and isinstance(arg.args[0], Node)
                and arg.args[0].op == 'call_module')
        )
        if not is_fresh:
            return False
        add_pos = order[add_node]
        for user in arg.users:
            if user is add_node:
                continue
            if order.get(user, add_pos + 1) >= add_pos:
                return False
            if str(user.target) in _VIEW_RESIDUAL_OPS:
                return False
            if not (user.op == 'call_module' or str(user.target) in _FRESH_RESIDUAL_OPS):
                return False
        return True

    for norm in list(graph.graph.nodes):
        if (norm.op != 'call_module' or len(norm.args) != 1
                or not str(norm.target).startswith('kernels_')):
            continue
        norm_spec = specs[int(str(norm.target).removeprefix('kernels_'))]
        if norm_spec['kind'] != 'norm' or norm_spec.get('layer_norm') or norm_spec.get('affine_width'):
            continue
        add = norm.args[0]
        if not isinstance(add, Node) or str(add.target) != 'aten.add.Tensor' or add.kwargs.get('alpha', 1) != 1:
            continue
        if len(add.args) != 2 or not all(isinstance(arg, Node) and isinstance(arg.meta.get('val'), torch.Tensor)
                                       for arg in add.args):
            continue
        left, right = add.args
        if left is right:
            continue
        lval, rval = left.meta['val'], right.meta['val']
        if (tuple(map(str, lval.shape)) != tuple(map(str, rval.shape))
                or lval.dtype != rval.dtype
                or lval.shape[-1] != norm_spec['width']):
            continue
        if _can_mutate_residual(left, add):
            x_arg, res_arg = right, left
        elif _can_mutate_residual(right, add):
            x_arg, res_arg = left, right
        else:
            continue
        with graph.graph.inserting_before(add):
            fused = graph.graph.call_module(norm.target, (x_arg, res_arg))
            normalized = graph.graph.call_function(operator.getitem, (fused, 0))
            residual = graph.graph.call_function(operator.getitem, (fused, 1))
        order[fused] = order[normalized] = order[residual] = order[add]
        normalized.meta, residual.meta = norm.meta.copy(), add.meta.copy()
        norm.replace_all_uses_with(normalized)
        add.replace_all_uses_with(residual)
        graph.graph.erase_node(norm)
        graph.graph.erase_node(add)

