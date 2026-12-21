"""Residual-time checks, invocation collection, and shared-KV attention lowering."""

from dataclasses import replace
import json
import math
import operator

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node

from infergen.acceleration import emission as _em, recurrence as _rk, specs as _ms, structured_region as _sr
from infergen.compiler.capture.contract import export_forward
from infergen.compiler.analysis.index_domains import (
    NORMALIZATION_OPERATORS, RESHAPE_OPERATORS, normalization_dimensions, pure_pointwise,
)
from infergen.compiler.capture.normalize import unconditional_zero_padding
from infergen.compiler.region import PERMUTE, POINTWISE, RANGE, range_arguments
from infergen.compiler.history.state_regions import projection_regions

from infergen.acceleration.lowering.graph_utils import (
    _expert_bank_candidate,
    _DENSE_ACTIVATIONS,
    _meta_shape,
    _zero_probe,
    _sym_dynamics,
    _output_nodes,
    _collect_ancestors,
    _proj_biases,
    _reject,
)
from infergen.acceleration.lowering.coordinates import (
    _sliding_window,
    _coordinates,
    _emission_reference,
)

def _shared_kv_consumer_candidate(module):
    query, output = getattr(module, 'q_proj', None), getattr(module, 'out_proj', None)
    heads, kv_heads, head_dim = getattr(module, 'num_heads', None), getattr(module, 'num_kv_heads', None), getattr(module, 'head_dim', None)
    if (type(query) is not nn.Linear or type(output) is not nn.Linear
            or any(not isinstance(v, int) or v <= 0 for v in (heads, kv_heads, head_dim)) or heads % kv_heads
            or any(hasattr(module, n) for n in ('k_proj', 'v_proj', 'o_proj', 'kv_proj', 'Wqkv', 'qkv_proj', 'q_a_proj', 'kv_a_proj_with_mqa'))):
        return False
    return query.out_features == heads * head_dim and output.in_features == heads * head_dim and output.out_features == query.in_features

class _RetentionCall(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.mixer = source
    def forward(self, x, cos, sin):
        return self.mixer(x, (cos, sin))

class _SharedKVCall(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.mixer = source
    def forward(self, x, key, value, cos, sin):
        return self.mixer(x, key, value, (cos, sin))

def _ancestor_targets(node):
    return {str(item.target) for item in _collect_ancestors((node,))}

def _angle_roles(nodes):
    roles = {}
    for node in nodes:
        targets = _ancestor_targets(node)
        cosine, sine = 'aten.cos.default' in targets, 'aten.sin.default' in targets
        role = 'cos' if cosine and not sine else 'sin' if sine and not cosine else None
        if role is None or role in roles:
            return None
        roles[role] = node
    return roles['cos'], roles['sin']

def _shared_roles(nodes):
    rotated = [n for n in nodes if {'aten.cos.default', 'aten.sin.default'} <= _ancestor_targets(n)]
    return (rotated[0], next(n for n in nodes if n is not rotated[0])) if len(rotated) == 1 else None

def _mixer_boundary(tensors, width, head_dim, kv_heads=None):
    shape = {n: n.meta['val'].shape for n in tensors}
    hidden = [n for n in tensors if len(shape[n]) == 3 and shape[n][-1] == width]
    rope = [n for n in tensors if len(shape[n]) == 2 and shape[n][-1] == head_dim // 2]
    shared = [n for n in tensors if len(shape[n]) == 4 and shape[n][-2] == kv_heads and shape[n][-1] == head_dim] if kv_heads is not None else []
    return hidden, rope, shared

class _CapturedScan(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.reference = reference
    def forward(self, initial, streams, extra):
        return self.reference.run(initial, streams, extra)

def _scan_parts(node):
    if (node.op != 'call_function' or 'scan' not in str(node.target).lower()
            or any(name not in ('dim', 'reverse') for name in node.kwargs)
            or node.kwargs.get('dim', 0) != 0 or node.kwargs.get('reverse', False) or len(node.args) < 3):
        return None
    body, initial, streams = node.args[:3]
    if not isinstance(body, Node) or body.op != 'get_attr':
        return None
    owner = node.graph.owning_module
    cand = owner.get_submodule(body.target) if owner is not None else None
    return (cand, initial, streams, node.args[3] if len(node.args) > 3 else ()) if isinstance(cand, GraphModule) else None

def _scan_free(module):
    for node in list(module.graph.nodes):
        parts = _scan_parts(node)
        if parts is None:
            continue
        body, initial, streams, extra = parts
        name = '_infergen_scan_' + node.name
        module.add_submodule(name, _CapturedScan(_rk.ScanReference(body, len(initial))))
        with module.graph.inserting_before(node):
            replacement = module.graph.call_module(name, (initial, streams, extra))
        replacement.meta = node.meta.copy()
        node.replace_all_uses_with(replacement)
        module.graph.erase_node(node)
    return module

def _region_call(reference, arguments):
    length = arguments[0].shape[-2]
    scalars = [cast(expr.subs(dict.fromkeys(expr.free_symbols, length))) for expr, cast in reference.scalars]
    return reference.region(*arguments, *scalars)

def _module_region(graph, members, output, tensors, example, kind, native, probes, dynamics, functionalize):
    reference = _emission_reference(graph, members, output, tensors, example, kind, native)
    _scan_free(reference.region)
    with torch.no_grad(), unconditional_zero_padding(native):
        exported = export_forward(native, probes[-1], dynamic_shapes=dynamics, strict=False, _preserve_moe=True)
    served = _scan_free(_sr.pure_moe_export(exported, native, functionalize=functionalize).module())
    with torch.no_grad():
        agreements = [_em.emission_agreement(_region_call(reference, args), served(*args), len(members)) for args in probes]
    return reference, agreements, all(item['ok'] for item in agreements)

def _node_shape(node):
    return _meta_shape(node) or ()


def _node_axes(node):
    return tuple(i for i, size in enumerate(_node_shape(node)) if isinstance(size, torch.SymInt) and size.node.expr.free_symbols)


def _same_sym(a, b):
    return str(a) == str(b)


def _same_time_axis(parent, node, out):
    return _node_axes(parent) == out and _same_sym(_node_shape(parent)[out[0]], _node_shape(node)[out[0]])


def _check_tuple_or_pointwise_op(node, op, args, parents, live, out, local_tuples, lengths):
    if node.target is operator.getitem:
        return (args[0].op == 'call_module' or args[0] in local_tuples) and type(args[1]) is int
    if op in ('aten.chunk.default', 'aten.split.Tensor', 'aten.split_with_sizes.default', 'aten.unbind.int'):
        source = args[0]
        dim = (args[1] if len(args) > 1 else 0) if op == 'aten.unbind.int' else (args[2] if len(args) > 2 else 0)
        ok = type(dim) is int and len(_node_axes(source)) == 1 and dim % len(_node_shape(source)) not in _node_axes(source)
        if op != 'aten.unbind.int':
            ok = ok and (type(args[1]) is int or (isinstance(args[1], (tuple, list)) and all(type(p) is int for p in args[1])))
        if ok:
            local_tuples.add(node)
        return ok
    if op == 'aten.copy.default':
        return len(out) == 1 and _same_time_axis(args[0], node, out) and _same_time_axis(args[1], node, out)
    if (op in POINTWISE or pure_pointwise(node)
            or (op == 'aten.copy_.default' and str(args[0].target) in ('aten.zeros_like.default', 'aten.new_zeros.default'))):
        return len(out) == 1 and not any(p in lengths for p in parents) and all(
            len(_node_axes(p)) == 1 and _node_axes(p)[0] + len(_node_shape(node)) - len(_node_shape(p)) == out[0]
            and _same_sym(_node_shape(p)[_node_axes(p)[0]], _node_shape(node)[out[0]]) for p in live)
    return None


def _check_view_or_slice_op(node, op, args, out):
    if op in RESHAPE_OPERATORS or op in (
        'aten.contiguous.default', 'aten.alias.default', 'aten.view_as.default',
        'aten.reshape_as.default', 'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.default',
    ):
        source = args[0]
        a = _node_axes(source)
        return (len(a) == len(out) == 1 and _same_sym(_node_shape(source)[a[0]], _node_shape(node)[out[0]])
                and _same_sym(math.prod(_node_shape(source)[:a[0]]), math.prod(_node_shape(node)[:out[0]])))
    if op == 'aten.flip.default':
        return len(_node_axes(args[0])) == len(out) == 1 and all(
            type(d) is int and d % len(_node_shape(args[0])) not in _node_axes(args[0]) for d in args[1])
    if op in PERMUTE:
        return len(_node_axes(args[0])) == len(out) == 1
    if op in ('aten.slice.Tensor', 'aten.select.int'):
        source = args[0]
        dim = args[1] % len(_node_shape(source))
        if dim not in _node_axes(source):
            return True
        if op == 'aten.select.int':
            return args[2] == 0 and bool(node.users) and all(
                str(u.target) in ('aten.zeros_like.default', 'aten.ones_like.default') and u.args == (node,) and not _node_axes(u)
                for u in node.users)
        end = args[3] if len(args) > 3 else None
        val = end.meta.get('val') if isinstance(end, Node) else end
        return args[2] == 0 and (len(args) < 5 or args[4] == 1) and (
            _same_sym(val, _node_shape(source)[dim]) or (type(val) is int and val >= 2**63 - 1))
    return None


def _check_combine_or_repeat_op(node, op, args, parents, out, lengths):
    if op in ('aten.cat.default', 'aten.concat.default', 'aten.concatenate.default'):
        dim = (args[1] if len(args) > 1 else 0) % len(_node_shape(node))
        return len(out) == 1 and (dim not in out or len(args[0]) == 1) and all(_node_axes(p) == out for p in args[0])
    if op == 'aten.stack.default':
        dim = (args[1] if len(args) > 1 else node.kwargs.get('dim', 0)) % len(_node_shape(node))
        return len(out) == 1 and dim not in out and all(
            len(_node_axes(p)) == 1 and _node_axes(p)[0] + (_node_axes(p)[0] >= dim) == out[0]
            and _same_sym(_node_shape(p)[_node_axes(p)[0]], _node_shape(node)[out[0]]) for p in args[0])
    if op in ('aten.expand.default', 'aten.expand_as.default'):
        a = _node_axes(args[0])
        return len(a) == len(out) == 1 and a[0] + len(_node_shape(node)) - len(_node_shape(args[0])) == out[0]
    if op == 'aten.slice_scatter.default':
        dim = (args[2] if len(args) > 2 else node.kwargs.get('dim', 0)) % len(_node_shape(node))
        return (len(out) == 1 and dim not in out and _same_time_axis(args[0], node, out)
                and _same_time_axis(args[1], node, out) and not any(p in lengths for p in parents))
    if op == 'aten.repeat.default':
        a, sizes = _node_axes(args[0]), args[1]
        offset = len(sizes) - len(_node_shape(args[0]))
        return (len(a) == len(out) == 1 and offset >= 0 and all(type(s) is int for s in sizes)
                and sizes[a[0] + offset] == 1 and a[0] + offset == out[0]
                and _same_sym(_node_shape(args[0])[a[0]], _node_shape(node)[out[0]]))
    if op == 'aten.repeat_interleave.self_int':
        dim = args[2] if len(args) > 2 else node.kwargs.get('dim')
        return (type(dim) is int and type(args[1]) is int and args[1] > 0 and len(out) == 1
                and _node_axes(args[0]) == out and dim % len(_node_shape(args[0])) not in out)
    return None


def _check_index_matmul_or_norm_op(node, op, args, parents, out, static, lengths):
    if op in ('aten.index_select.default', 'aten.embedding.default', 'aten.index.Tensor'):
        idx_nodes = ([i for i in args[1] if isinstance(i, Node)] if op == 'aten.index.Tensor'
                     else [args[2 if op == 'aten.index_select.default' else 1]])
        return args[0] in static and len(idx_nodes) == 1 and len(_node_axes(idx_nodes[0])) == len(out) == 1
    if op == 'aten.linear.default':
        return len(out) == 1 and len(_node_shape(args[0])) - 1 not in _node_axes(args[0]) and all(
            p in static for p in args[1:] if isinstance(p, Node))
    if op == 'aten.outer.default':
        a, b = args[:2]
        return (len(out) == 1 and not any(p in lengths for p in parents)
                and ((b in static and _node_axes(a) == (0,) and out == (0,))
                     or (a in static and _node_axes(b) == (0,) and out == (1,))))
    if op in ('aten.mm.default', 'aten.bmm.default', 'aten.matmul.default', 'aten.addmm.default', 'aten.baddbmm.default'):
        offset = int(op in ('aten.addmm.default', 'aten.baddbmm.default'))
        a, b = args[offset:offset + 2]
        return (len(out) == 1 and not any(p in lengths for p in parents)
                and len(_node_shape(a)) - 1 not in _node_axes(a) and max(0, len(_node_shape(b)) - 2) not in _node_axes(b)
                and (not offset or args[0] in static or _same_time_axis(args[0], node, out)))
    if op in NORMALIZATION_OPERATORS:
        source = args[0]
        dims = normalization_dimensions(_node_shape(source), args[1])
        return (len(_node_axes(source)) == len(out) == 1 and _node_axes(source) == out
                and all(d not in _node_axes(source) for d in dims) and all(p in static for p in parents if p is not source))
    return None


def _check_reduction_or_factory_op(node, op, args, out, static):
    if op in ('aten.sum.dim_IntList', 'aten.mean.dim', 'aten.amax.default', 'aten.amin.default',
              'aten._softmax.default', 'aten.softmax.int', 'aten._log_softmax.default', 'aten.linalg_vector_norm.default'):
        dims = args[2] if op == 'aten.linalg_vector_norm.default' else args[1]
        dims = (dims,) if type(dims) is int else dims
        return bool(dims) and len(out) == 1 and all(d % len(_node_shape(args[0])) not in _node_axes(args[0]) for d in dims)
    if op in ('aten.new_full.default', 'aten.zeros.default', 'aten.ones.default', 'aten.zeros_like.default',
              'aten.ones_like.default', 'aten.new_zeros.default', 'aten.new_ones.default'):
        ok = (not out and len(args) == 3 and all(type(s) is int for s in args[1]) and type(args[2]) in (int, float, bool)) if op == 'aten.new_full.default' else len(out) <= 1
        if ok and not out:
            static.add(node)
        return ok
    if op in RANGE:
        start, _, step = range_arguments(node)
        return type(start) is int and start == 0 and type(step) is int and step == 1 and len(out) == 1
    return None


def _check_residual_time_operations(graph):
    static = set()
    lengths = set()
    local_tuples = set()
    for node in graph.graph.nodes:
        if node.op == 'get_attr':
            static.add(node)
            continue
        if node.op in ('placeholder', 'output', 'call_module'):
            continue
        op = str(node.target)
        args = node.args
        parents = node.all_input_nodes
        if (node.target is getattr and len(args) == 2 and args[1] == 'device' and isinstance(args[0], Node)
                and isinstance(args[0].meta.get('val'), torch.Tensor)) or (all(p in static for p in parents) and not _node_axes(node)):
            static.add(node)
            continue
        if op == 'aten.sym_size.int' or (not _node_shape(node) and parents and all(p in static or p in lengths for p in parents)):
            lengths.add(node)
            continue
        live = [p for p in parents if p not in static and p not in lengths]
        out = _node_axes(node)
        ok = _check_tuple_or_pointwise_op(node, op, args, parents, live, out, local_tuples, lengths)
        if ok is None:
            ok = _check_view_or_slice_op(node, op, args, out)
        if ok is None:
            ok = _check_combine_or_repeat_op(node, op, args, parents, out, lengths)
        if ok is None:
            ok = _check_index_matmul_or_norm_op(node, op, args, parents, out, static, lengths)
        if ok is None:
            ok = _check_reduction_or_factory_op(node, op, args, out, static)
        _reject(not ok, f'uncertified residual temporal operation: {node.name} ({op}); no token-local proof or backend state mapping')

def _retention_candidate(module):
    return (all(type(getattr(module, n, None)) is nn.Linear for n in ('q_proj', 'k_proj', 'v_proj', 'g_proj', 'gt_proj', 'out_proj'))
            and not hasattr(module, 'o_proj') and isinstance(getattr(module, 'head_dim', None), int)
            and isinstance(getattr(module, 'num_heads', None), int)
            and isinstance(getattr(module, 'gate_logit_normalizer', None), (int, float))
            and getattr(module, 'subln', None) is not None)

def _retention_describe(source):
    _reject(not _retention_candidate(source), 'gated retention requires q/k/v/g/gt/out projections, a head geometry and a per-head norm')
    head_dim, heads, width = source.head_dim, source.num_heads, source.q_proj.in_features
    _reject((source.q_proj.out_features != width or source.k_proj.out_features != width
            or source.v_proj.out_features != width or source.out_proj.in_features != width
            or source.gt_proj.out_features != heads or width % heads or width // heads != head_dim),
            'gated retention projection geometry is inconsistent')
    normalizer = float(source.gate_logit_normalizer)
    _reject(not math.isfinite(normalizer) or normalizer <= 0, 'gated retention needs a positive finite gate normalizer')
    eps = getattr(getattr(source, 'args', None), 'norm_eps', None)
    return dict(mode='gated_retention', width=width, heads=heads, head_dim=head_dim,
                gate_logit_normalizer=normalizer, eps=getattr(source.subln, 'eps', None) if eps is None else eps,
                weights=[name for name, _ in source.named_parameters()])

def _extract_head_suffix(graph, source, raw_hidden, raw_logits, example_len, token_stream):
    needed = _collect_ancestors((raw_logits,), stop=lambda n: n is raw_hidden)
    if any(n.op == 'placeholder' for n in needed):
        return None
    hidden_ancestors = _collect_ancestors((raw_hidden,))
    if any(n.op != 'get_attr' and n in hidden_ancestors for n in needed):
        return None
    suffix = Graph()
    ph = suffix.placeholder('hidden')
    ph.meta = dict(raw_hidden.meta)
    env = {raw_hidden: ph}
    for n in graph.graph.nodes:
        if n in needed:
            env[n] = suffix.node_copy(n, lambda old: env[old])
    suffix.output((ph, env[raw_logits]))
    suffix_gm = GraphModule(graph, suffix)
    suffix_gm.meta = dict(graph.meta)
    return dict(graph=suffix_gm, capture=source, token_stream=token_stream, example_len=example_len)

def _validate_sparse_asserts(ep, max_length):
    input_symbols = next(
        n.meta['val'].shape[0].node.expr.free_symbols
        for n in ep.graph.nodes
        if n.op == 'placeholder' and n.name in ep.graph_signature.user_inputs
        and isinstance(n.meta.get('val'), torch.Tensor) and n.meta['val'].ndim == 1
        and isinstance(n.meta['val'].shape[0], torch.SymInt))
    for node in ep.graph.nodes:
        if str(node.target) != 'aten._assert_scalar.default':
            continue
        predicate = node.args[0]
        value = predicate.meta.get('val') if isinstance(predicate, Node) else predicate
        expr = value.node.expr if isinstance(value, torch.SymBool) else value
        if (expr is True or expr == True
                or (hasattr(expr, 'free_symbols') and expr.free_symbols <= input_symbols
                    and all(bool(expr.subs(dict.fromkeys(input_symbols, length))) for length in range(3, max_length + 1)))):
            continue
        _reject(not (isinstance(predicate, Node) and predicate.target is operator.le
                and isinstance(predicate.args[0], Node) and predicate.args[0].target is torch.sym_min
                and predicate.args[1] in predicate.args[0].args),
                f'sparse capture has an unproved runtime shape assertion: {expr}')

def _cleanup_captured_graph(graph):
    for node in list(graph.graph.nodes):
        op = str(node.target)
        if op in ('aten._assert_tensor_metadata.default', 'aten._assert_scalar.default'):
            graph.graph.erase_node(node)
        elif (op in ('aten.to.dtype', 'aten.to.dtype_layout', 'aten.to.device', 'aten.type_as.default')
              and all(getattr(node.args[0].meta['val'], name) == getattr(node.meta['val'], name)
                      for name in ('dtype', 'device', 'layout'))):
            node.replace_all_uses_with(node.args[0])
            graph.graph.erase_node(node)
        elif op == 'aten.type_as.default':
            node.target = torch.ops.aten._to_copy.default
            node.args = (node.args[0],)
            node.kwargs = dict(dtype=node.meta['val'].dtype, device=node.meta['val'].device)
    graph.graph.eliminate_dead_code()
    graph.meta['source_parameter_names'] = {
        str(node.target) for node in graph.graph.nodes if node.op == 'get_attr' and node.users}

def _boundary_tensors(members, member_set):
    return list(dict.fromkeys(arg for n in members for arg in n.all_input_nodes
                              if arg not in member_set and arg.op != 'get_attr' and isinstance(arg.meta.get('val'), torch.Tensor)))

def _bind_alias_weights(boundary, get_attr_by_target, path, aliases):
    for name, original in aliases.items():
        for suffix in ('weight', 'bias'):
            for node in get_attr_by_target.get('.'.join(filter(None, (path, original, suffix))), ()):
                boundary[node] = ('weight', f'{name}.{suffix}')

def _discover_attention_scopes(graph, modules):
    proj_keys = ('q_proj', 'k_proj', 'v_proj', 'o_proj')
    has_lin = lambda m, ns: all(type(getattr(m, n, None)) is nn.Linear for n in ns)
    attention_aliases = {
        p: dict(zip(proj_keys, ('Wq', 'Wk', 'Wv', 'dense')))
        for p, m in modules.items()
        if not hasattr(m, 'q_proj') and hasattr(m, 'head_dim') and has_lin(m, ('Wq', 'Wk', 'Wv', 'dense'))
    }
    nested_attention = {
        p for p, m in modules.items()
        if isinstance(getattr(getattr(m, 'self', None), 'attention_head_size', None), int)
        and has_lin(getattr(m, 'self', None), ('query', 'key', 'value'))
        and type(getattr(getattr(m, 'output', None), 'dense', None)) is nn.Linear
    }
    bucket_attention = {
        p for p, m in modules.items()
        if isinstance(getattr(m, 'dim_head', None), int) and has_lin(m, ('project_q', 'project_k', 'project_v', 'attention_out'))
    }
    attention_aliases.update({p: dict(zip(proj_keys, ('self.query', 'self.key', 'self.value', 'output.dense'))) for p in nested_attention})
    attention_aliases.update({p: dict(zip(proj_keys, ('project_q', 'project_k', 'project_v', 'attention_out'))) for p in bucket_attention})
    attention_regions = projection_regions(graph, modules)
    intrinsic_regions = [r for r in attention_regions.values() if r.input_rank == 2]
    scoped_regions = {}
    for region in attention_regions.values():
        if region.input_rank == 2:
            continue
        prev = scoped_regions.get(region.source)
        if prev is not None:
            if prev.projection_paths != region.projection_paths or prev.head_dim != region.head_dim:
                raise ValueError('batched attention scope has incompatible projection boundaries')
            region = replace(region, members=tuple(sorted(set(prev.members) | set(region.members))))
        scoped_regions[region.source] = region
        attention_aliases.setdefault(region.source, dict(region.projection_paths))
    return attention_aliases, nested_attention, bucket_attention, intrinsic_regions, scoped_regions


def _is_eligible_attention_or_mlp(m):
    return (
        hasattr(m, 'kv_a_proj_with_mqa')
        or (hasattr(m, 'q_proj') and (hasattr(m, 'k_proj') or hasattr(m, 'o_proj')))
        or (hasattr(m, 'query_key_value') and hasattr(m, 'dense'))
        or (hasattr(m, 'qkv_proj') and (hasattr(m, 'o_proj') or hasattr(m, 'out_proj')))
        or (hasattr(m, 'Wqkv') and hasattr(m, 'out_proj'))
        or (hasattr(m, 'dense_h_to_4h') and hasattr(m, 'dense_4h_to_h'))
        or (hasattr(m, 'fc_in') and hasattr(m, 'fc_out'))
        or ((hasattr(m, 'c_attn') or hasattr(m, 'c_fc')) and hasattr(m, 'c_proj'))
        or (type(getattr(m, 'up_proj', None)) is nn.Linear and type(getattr(m, 'down_proj', None)) is nn.Linear and not hasattr(m, 'gate_proj'))
        or _ms.gated_mlp_candidate(m) or bool(_ms.gated_mlp_triples(m)) or hasattr(m, 'variance_epsilon')
        or (hasattr(m, 'eps') and ((isinstance(getattr(m, 'weight', None), torch.Tensor) and m.weight.ndim == 1)
                                   or (not list(m.children()) and getattr(m, 'weight', None) is None)))
    )


def _is_eligible_module(path, m, indexed_experts, mixer_specs, attention_aliases):
    return (
        path in indexed_experts or path in mixer_specs or path in attention_aliases
        or _expert_bank_candidate(m) or _ms.short_conv_candidate(m) or _ms.rotated_value_candidate(m)
        or _ms.routed_attention_candidate(m) or _shared_kv_consumer_candidate(m) or _ms.segmented_moe_candidate(m)
        or _ms.linear_mlp_pair(m) or _ms.linear_mlp_pair(m, packed=True) or _sr.moe_candidate(m)
        or _is_eligible_attention_or_mlp(m)
    )


def _group_eligible_nodes(nodes, eligible_paths, attention_members, scoped_regions, nested_attention):
    groups = {}
    for node in nodes:
        if node.op != 'call_function' or node.name in attention_members:
            continue
        stack = node.meta.get('nn_module_stack', {})
        for path, _ in stack.values():
            if path not in eligible_paths or (path in scoped_regions and node.name not in scoped_regions[path].members):
                continue
            if path in nested_attention and not any(s in (path + '.self', path + '.output.dense') for s, _ in stack.values()):
                continue
            groups.setdefault(path, []).append(node)
            break
    return groups


def _collect_linear_pair_region(up_node, down_node, occupied):
    region = set()
    pending = [down_node]
    while pending:
        node = pending.pop()
        if node in region or node.op == 'get_attr':
            continue
        if node in occupied or node.op != 'call_function':
            return None
        region.add(node)
        if node is not up_node:
            pending.extend(node.all_input_nodes)
    return region if up_node in region and len(region) > 2 else None


def _discover_unmatched_linear_mlps(nodes, modules, groups, time, reference_signature):
    mlp_bindings = {}
    occupied = {n for ms in groups.values() for n in ms}
    linear_by_weight = {}
    for n in nodes:
        if str(n.target) == 'aten.linear.default' and n.args[1].op == 'get_attr':
            linear_by_weight.setdefault(str(n.args[1].target), []).append(n)
    for path, module in modules.items():
        pair = [(name, child) for name, child in module.named_children() if type(child) is nn.Linear]
        if path in groups or len(pair) != 2:
            continue
        for (up_name, up), (down_name, down) in (pair, pair[::-1]):
            ups = linear_by_weight.get(f'{path}.{up_name}.weight', ())
            downs = linear_by_weight.get(f'{path}.{down_name}.weight', ())
            if down.weight.shape != tuple(reversed(up.weight.shape)) or len(ups) != 1 or len(downs) != 1:
                continue
            region = _collect_linear_pair_region(ups[0], downs[0], occupied)
            if region is None:
                continue
            inp = ups[0].args[0]
            actual = _sr.signature(downs[0], {inp: 'x'}, path + '.')
            probe = _zero_probe(inp, dtype=torch.float32)
            dyn = (_sym_dynamics(inp, time),)
            if any(actual == reference_signature(_ms.LinearMLPMath(module, act, (up_name, down_name)), (probe,), dyn) for act in _DENSE_ACTIVATIONS):
                groups[path] = [n for n in nodes if n in region]
                mlp_bindings[path] = (up_name, down_name)
                occupied.update(region)
                break
    return mlp_bindings


def _split_connected_invocations(nodes, modules, groups, intrinsic_regions, scoped_regions, mixer_specs):
    node_pos = {n: i for i, n in enumerate(nodes)}
    invocations = [(r.source, [n for n in nodes if n.name in r.members], r) for r in intrinsic_regions]
    for path, members in groups.items():
        m = modules[path]
        repeated_pointwise = (
            (hasattr(m, 'weight') and m.weight is not None and m.weight.ndim == 1)
            or hasattr(m, 'eps') or hasattr(m, 'variance_epsilon') or _ms.gated_mlp_candidate(m) or bool(_ms.gated_mlp_triples(m))
            or (hasattr(m, 'down_proj') and (hasattr(m, 'up_proj') or hasattr(m, 'gate_up_proj')))
        )
        if (not (hasattr(m, 'q_proj') or repeated_pointwise) or hasattr(m, 'kv_a_proj_with_mqa')
                or _ms.block_candidate(m) or _sr.moe_candidate(m) or _expert_bank_candidate(m) or path in mixer_specs):
            invocations.append((path, members, scoped_regions.get(path)))
            continue
        remaining = set(members)
        while remaining:
            component = set()
            pending = [next(n for n in members if n in remaining)]
            while pending:
                node = pending.pop()
                if node in remaining:
                    remaining.remove(node)
                    component.add(node)
                    pending.extend(n for n in (*node.all_input_nodes, *node.users) if n in remaining)
            invocations.append((path, sorted(component, key=node_pos.__getitem__), scoped_regions.get(path)))
    invocations.sort(key=lambda item: node_pos[item[1][0]])
    return invocations


def _collect_invocations(graph, modules, indexed_experts, mixer_specs, time, reference_signature):
    nodes = list(graph.graph.nodes)
    attention_aliases, nested_attention, bucket_attention, intrinsic_regions, scoped_regions = _discover_attention_scopes(graph, modules)
    attention_members = {name for r in intrinsic_regions for name in r.members}
    attention_sources = {r.source for r in intrinsic_regions}
    eligible_paths = {
        p for p, m in modules.items()
        if p not in attention_sources and _is_eligible_module(p, m, indexed_experts, mixer_specs, attention_aliases)
    }
    groups = _group_eligible_nodes(nodes, eligible_paths, attention_members, scoped_regions, nested_attention)
    mlp_bindings = _discover_unmatched_linear_mlps(nodes, modules, groups, time, reference_signature)
    invocations = _split_connected_invocations(nodes, modules, groups, intrinsic_regions, scoped_regions, mixer_specs)
    return nodes, invocations, attention_aliases, nested_attention, bucket_attention, mlp_bindings

def _attention_contract_gap(members, tensors):
    region = set(members)
    _FACTORY = ('aten.new_zeros.default', 'aten.new_ones.default', 'aten.new_full.default',
                'aten.zeros_like.default', 'aten.ones_like.default', 'aten.full_like.default')
    def ancestors(value):
        found, pending = set(), [value]
        while pending:
            node = pending.pop()
            if isinstance(node, Node) and node not in found:
                found.add(node)
                if node in region and str(node.target) not in _FACTORY:
                    pending.extend(n for n in node.all_input_nodes if isinstance(n.meta.get('val'), torch.Tensor))
        return found
    reasons = []
    for attention in members:
        if str(attention.target) != 'aten.scaled_dot_product_attention.default':
            continue
        for role, value in zip(('Q', 'K', 'V'), attention.args[:3]):
            branch, history = ancestors(value), []
            for node in members:
                if node not in branch or tensors[0] not in ancestors(node):
                    continue
                if str(node.target) == 'aten.conv1d.default':
                    k = node.args[1].meta['val'].shape[-1]
                    if type(k) is int and k > 1 and isinstance(node.args[0].meta['val'].shape[-1], torch.SymInt):
                        history.append(f'{node.name}: conv1d kernel={k}, padding={node.args[4] if len(node.args) > 4 else [0]}, groups={node.args[6] if len(node.args) > 6 else 1}')
                elif str(node.target) == 'aten.slice.Tensor':
                    src, axis, start, end = node.args[:4]
                    sh = src.meta['val'].shape
                    if not isinstance(sh[axis], torch.SymInt):
                        continue
                    if (str(src.target) == 'aten.pad.default' and axis % len(sh) == len(sh) - 1 and len(src.args[1]) == 2
                            and all(type(p) is int for p in src.args[1]) and src.args[1][1] == 0 and type(start) is int and 0 <= start < src.args[1][0]):
                        history.append(f'{node.name}: token offset={start - src.args[1][0]}')
                    elif (type(start) is int and start == 0 and type(end) is int and end < 0 and any(
                            u in branch and str(u.target) == 'aten.cat.default' and len(u.args[0]) == 2 and u.args[0][1] is node
                            and u.args[1] % len(sh) == axis % len(sh) and type(u.args[0][0].meta['val'].shape[axis]) is int
                            and u.args[0][0].meta['val'].shape[axis] == -end for u in node.users)):
                        history.append(f'{node.name}: token delay={-end}')
            if history:
                reasons.append(f'{role} projection reads token history ({", ".join(history)}); dense Attention has no request-indexed pre-projection history/restore contract')
        mask_branch = ancestors(attention.args[3] if len(attention.args) > 3 else attention.kwargs.get('attn_mask'))
        if tensors[0] in mask_branch:
            gathers = [n.name for n in members if n in mask_branch and str(n.target) == 'aten.gather.default' and tensors[0] in ancestors(n.args[0])]
            if gathers:
                reasons.append(f'hidden-state-dependent logits gather ({", ".join(gathers)}); dense Attention has no gathered content-bias score contract')
    return '; '.join(reasons)

def _prepare_invocation_members(module, path, members):
    if hasattr(module, 'Wqkv'):
        members = [n for n in members if not isinstance(n.meta.get('val'), (torch.SymInt, torch.SymBool))]
        bias_slices = set()
        for node in members:
            if str(node.target) == 'aten.add.Tensor':
                for arg in node.all_input_nodes:
                    while str(arg.target) == 'aten.slice.Tensor':
                        bias_slices.add(arg)
                        arg = arg.args[0]
        members = [n for n in members if n not in bias_slices]
    if hasattr(module, 'scale_attn') and hasattr(module, 'embed_positions'):
        roots = []
        for node in members:
            if node.target is operator.getitem and isinstance(node.args[0], Node) and str(node.args[0].target) == 'aten.split.Tensor':
                table = node.args[0].args[0]
                while isinstance(table, Node) and str(table.target) in ('aten.index.Tensor', 'aten.gather.default', 'aten.repeat.default'):
                    table = table.args[0]
                if isinstance(table, Node) and str(table.target) == path + '.embed_positions':
                    roots.append(node)
        if roots:
            coords = _collect_ancestors(roots)
            members = [n for n in members if n not in coords]
    if (hasattr(module, 'query_key_value') or hasattr(module, 'dense_h_to_4h')
            or (hasattr(module, 'up_proj') and not hasattr(module, 'gate_proj') and not hasattr(module, 'gate_up_proj'))):
        mset = set(members)
        members = [n for n in members if not (str(n.target) == 'aten.add.Tensor'
                                              and any(a in mset and str(a.target) in ('aten.linear.default', 'aten.matmul.default') for a in n.all_input_nodes)
                                              and any(a.op != 'get_attr' and a not in mset for a in n.all_input_nodes))]
    if hasattr(module, 'q_proj') and isinstance(getattr(module, 'bias', None), torch.Tensor):
        roots = [n.args[0] for n in members if str(n.target) == 'aten.where.self' and n.args[0].meta['val'].dtype == torch.bool]
        if roots:
            coords = _collect_ancestors(roots, skip_get_attr=True)
            members = [n for n in members if n not in coords]
    if hasattr(module, 'q_proj') and getattr(module, 'rotary_emb', None) is not None:
        members = [n for n in members if not any(s == path + '.rotary_emb' for s, _ in n.meta.get('nn_module_stack', {}).values())]
    if hasattr(module, 'indexer') and hasattr(module, 'kv_a_proj_with_mqa'):
        members = [n for n in members if not isinstance(n.meta.get('val'), torch.SymInt)]
    return members

def _module_rope_params(module, rope_theta, *, attr='layer_type', use_layer_idx=False):
    cfg = getattr(module, 'config', None)
    params = getattr(cfg, 'rope_parameters', None) or {}
    layer_type = getattr(module, attr, None)
    if use_layer_idx and layer_type is None and getattr(module, 'layer_idx', None) is not None and getattr(cfg, 'layer_types', ()):
        layer_type = cfg.layer_types[module.layer_idx]
    params = params.get(layer_type, params)
    return params, params.get('rope_theta', rope_theta)

def _certify_region_module(native, module, x, x_dynamics, actual, reference_signature, err_msg):
    native.region.load_state_dict(module.state_dict(), strict=True)
    expected = reference_signature(native, (x,), x_dynamics)
    for key in module.state_dict():
        expected = _sr.rename_boundary(expected, 'region.' + key, key)
    _reject(actual != expected, err_msg)

def _certify_routed_sig(graph, output, tensors, path, native, inputs, dynamics, err_msg):
    with torch.no_grad():
        reference = export_forward(native, inputs, dynamic_shapes=dynamics, strict=False).module()
    placeholders = [n for n in reference.graph.nodes if n.op == 'placeholder']
    _reject(_ms.routed_attention_signature(graph, output, tensors, path + '.') != _ms.routed_attention_signature(reference, _output_nodes(reference)[0], placeholders), err_msg)

def _certify_mixer_call(graph, members, output, example, kind, module, native, role_candidates,
                        probe_shapes_fn, dynamics, functionalize, path, err_prefix):
    probe_dtype, probes = next(module.parameters()).dtype, []
    for length in sorted({example.numel(), max(3, example.numel() - 3)}):
        gen = torch.Generator().manual_seed(length)
        probes.append(tuple(torch.randn(*shape, generator=gen).to(probe_dtype) for shape in probe_shapes_fn(length)))
    for ordered in role_candidates:
        reference, agreements, certified = _module_region(graph, members, output, list(ordered), example, kind, native, probes, dynamics, functionalize)
        if certified:
            return reference, agreements, tuple(ordered)
    raise ValueError(f'{path}: {err_prefix}: ' + json.dumps(agreements))

def _lower_shared_kv_attention(graph, module, path, members, exits, time, rope_theta, max_length,
                               max_position, functionalize, specs, replacements, checked_coordinates, kv_producers):
    tensors = _boundary_tensors(members, set(members))
    native, tensors, inputs, dynamics, expected = _ms.match_shared_attention(module, members, tensors, time, functionalize=functionalize, fast_only=True)
    boundary, names, outputs = dict(zip(tensors, ('x', 'cos', 'sin', 'mask', 'key', 'value'))), ('output', 'key', 'value'), []
    exit_sigs = [_sr.signature(node, boundary, path + '.') for node in exits]
    if expected is None or any(sum(1 for v in expected if v == es) != 1 for es in exit_sigs):
        expected = _sr.reference(native, inputs, dynamics, all_outputs=True, names=('x', 'cos', 'sin', 'mask', 'key', 'value'), functionalize=functionalize)
    for node, es in zip(exits, exit_sigs):
        matches = [i for i, v in enumerate(expected) if v == es]
        _reject(len(matches) != 1, f'{path}: attention exit {node.name} has no unique certified named output')
        outputs.append(names[matches[0]])
    native.outputs = tuple(outputs)
    parameters, theta = _module_rope_params(module, rope_theta)
    coords = tuple(tensors[1:4])
    ckey = ('shared_kv', coords, theta, module.head_dim, repr(parameters))
    if ckey not in checked_coordinates:
        window = _sliding_window(tensors[3])
        _coordinates(graph, coords, module.head_dim, theta, max_length, True, window, rope_parameters=parameters)
        checked_coordinates[ckey] = window
    window = checked_coordinates[ckey]
    producer = None
    if native.shared:
        producer = kv_producers.get((tensors[4], tensors[5]))
        _reject(producer is None, f'{path}: shared K/V must be named outputs from the same certified producer')
        prod_win = specs[producer]['sliding_window']
        _reject(prod_win is not None and (window is None or window > prod_win), f'{path}: shared consumer requires K/V beyond the producer cache window')
    projections = [n for n in ('q_proj', 'k_proj', 'v_proj', 'o_proj') if getattr(module, n, None) is not None]
    _reject(any(type(getattr(module, n)) is not nn.Linear for n in projections), f'{path}: only unquantized shared attention projections are lowered')
    detail = dict(named_kv=True, outputs=outputs, shared_kv_from=producer, width=module.q_proj.in_features,
                  head_dim=module.head_dim, heads=module.q_proj.out_features // module.head_dim, kv_heads=native.kv_heads,
                  scale=native.scale, eps=native.q_norm.eps, kv_eps=None if native.shared else native.k_norm.eps,
                  value_eps=None if native.shared else native.v_norm.eps, attention_k_eq_v=not native.shared and module.v_proj is None,
                  projections=projections, biases=_proj_biases(module, projections), rope_neox=True, qk_norm=True,
                  rope_theta=theta, rope_parameters=parameters, max_position=max_position,
                  mask_kind='sliding_causal' if window else 'full_causal', sliding_window=window)
    return detail, native, tensors, [boundary[t] for t in tensors[1:]]

