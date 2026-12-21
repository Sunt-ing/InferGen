"""Graph-lowering passes for vLLM kernel package emission."""
from __future__ import annotations

import inspect
import operator

import torch
from torch import nn
from torch.fx import Node

from infergen.acceleration.emission import (
    checkpoint_parameter_aliases as _checkpoint_parameter_aliases,
    coordinate_graph as _coordinate_graph,
    head_transform as _head_transform,
    padding_positions as _padding_positions,
    parameter_names as _parameter_names,
)
from infergen.acceleration.specs import (
    AttentionMath as _AttentionMath,
    block_scan_candidate as _block_scan_candidate,
)
from infergen.backends._fx_lower import (
    collect_module_aliases as _collect_aliases,
    find_placeholder,
    kernel_index,
    match_gated_short_conv_core,
    normalize_fx_device_and_dtype,
    resolve_attr,
    verify_linear_positions,
)


def _unwrap_hidden_output(out):
    cur = out
    while isinstance(cur, (tuple, list)) and cur and not hasattr(cur, 'last_hidden_state'):
        cur = cur[0]
    return getattr(cur, 'last_hidden_state', cur)


class _HFHiddenStream(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def get_input_embeddings(self):
        return self.inner.get_input_embeddings()

    def get_output_embeddings(self):
        return self.inner.get_output_embeddings()

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        base = getattr(self.inner, 'model', None)
        if isinstance(base, nn.Module):
            out = base(tokens.unsqueeze(0), use_cache=False)
            hidden = _unwrap_hidden_output(out)
            return hidden.squeeze(0) if hidden.ndim == 3 and hidden.shape[0] == 1 else hidden
        from infergen.acceleration.emission import _hook_capture
        raw_hidden, _ = _hook_capture(
            self.get_output_embeddings().register_forward_pre_hook,
            lambda _module, args: args[0],
            lambda: self.inner(tokens.unsqueeze(0), use_cache=False),
            'token-to-logits source requires one output head invocation',
        )
        return raw_hidden.squeeze(0) if raw_hidden.ndim == 3 and raw_hidden.shape[0] == 1 else raw_hidden


def _wrap_token_hidden_stream(source: nn.Module, example: torch.Tensor) -> nn.Module:
    if hasattr(source, 'inner'):
        return source
    if hasattr(source, 'config'):
        if 'use_cache' in inspect.signature(source.forward).parameters and source.get_output_embeddings() is not None:
            return _HFHiddenStream(source.eval()).eval()
        return source
    from infergen.acceleration.lowering import TokenHiddenStream
    head_calls = []
    hook = source.get_output_embeddings().register_forward_pre_hook(
        lambda module, args: head_calls.append(args[0]))
    try:
        with torch.no_grad():
            probe = example[:min(example.numel(), 4)]
            try:
                source(probe)
            except Exception:
                if probe.numel() == example.numel():
                    raise
                head_calls.clear()
                source(example)
    finally:
        hook.remove()
    return TokenHiddenStream(source).eval() if head_calls else source


def _validate_emit_inputs(source, architecture, max_length, check_length, _validation_target):
    if not architecture.isidentifier():
        raise ValueError('architecture must be a Python identifier')
    if check_length is not None and (type(check_length) is not int or not 1 <= check_length <= max_length):
        raise ValueError('check_length must be an integer in 1..max_length')
    if (_validation_target is not None and _validation_target[1] != torch.float32
            and any(_block_scan_candidate(m) for m in source.modules())):
        raise ValueError('MambaMixer2 rounds SSD output before gated RMSNorm; FP16/BF16 fail atol=1e-5, rtol=1e-4')
    embedding, head = source.get_input_embeddings(), source.get_output_embeddings()
    heads = list(head) if isinstance(head, nn.ModuleList) else [head]
    if isinstance(embedding, nn.ModuleList):
        if (not embedding or len(embedding) != len(heads)
                or any(type(table) is not nn.Embedding for table in embedding)
                or any(type(item) is not nn.Linear or item.bias is not None for item in heads)
                or any(item.weight.shape != heads[0].weight.shape for item in heads)
                or any(table.embedding_dim != heads[0].in_features for table in embedding)):
            raise ValueError('codebook input requires one compatible embedding and unbiased head per row')
        embedding = embedding[0]
    elif len(heads) != 1:
        raise ValueError('multiple output heads require codebook input embeddings')
    return embedding, heads, heads[0]


def _bind_lifted_tensors(graph, source):
    registered = {id(value): (name, value) for name, value in
                  [*source.named_buffers(), *source.named_parameters()]}
    for node in graph.graph.nodes:
        if node.op != 'get_attr' or not str(node.target).split('.')[-1].startswith('lifted_tensor_'):
            continue
        value = resolve_attr(graph, node.target)
        binding = registered.get(id(value))
        if binding is None and isinstance(value, torch.Tensor) and value.layout == torch.strided:
            binding = next(((name, cand) for name, cand in registered.values()
                            if cand.layout == torch.strided and cand.dtype == value.dtype
                            and cand.device == value.device and cand.shape == value.shape
                            and cand.stride() == value.stride()
                            and cand.storage_offset() == value.storage_offset()
                            and cand.untyped_storage() is value.untyped_storage()), None)
        if binding is None:
            continue
        name, value = binding
        owner = graph
        parts = name.split('.')
        for part in parts[:-1]:
            if not hasattr(owner, part):
                owner.add_module(part, nn.Module())
            owner = getattr(owner, part)
        if isinstance(value, nn.Parameter):
            owner.register_parameter(parts[-1], value)
        else:
            owner.register_buffer(parts[-1], value)
        node.target = name
        graph.meta['source_parameter_names'].add(name)


def _check_compile_and_state_compatibility(specs, compile_model, pipeline_parallel_size):
    from infergen.acceleration.recurrence import _supports_compiled_recurrence
    compiled_kinds = (
        'attention', 'norm', 'mlp', 'dense_mlp',
        'moe', 'ungated_moe', 'biased_clamped_moe',
        'gated_delta', 'mixer', 'gated_short_conv',
    )
    def _compile_supported(item):
        if item.get('requires_full_prefix') or item.get('full_prefix_refresh'):
            return False
        if item['kind'] in compiled_kinds:
            return True
        return item['kind'] == 'recurrence' and _supports_compiled_recurrence(item)
    can_compile = pipeline_parallel_size == 1 and all(_compile_supported(item) for item in specs)
    resolved_compile = can_compile if compile_model is None else bool(compile_model)
    if resolved_compile and not can_compile:
        raise ValueError('compiled emission requires pipeline size 1 and compile-compatible attention/norm/MLP/MoE/mixer/gated-delta/compiled-recurrence regions')
    unsupported = sorted({item['kind'] for item in specs} & {'retention', 'cross_attention'})
    if unsupported:
        raise ValueError(f'vLLM backend has no state mapping for {unsupported}; use the Transformers backend')
    deltas = [item for item in specs if item['kind'] == 'gated_delta']
    active_protocols = [k for k in ('gated_delta', 'mixer', 'gated_short_conv', 'recurrence')
                        if any(item['kind'] == k for item in specs)]
    if len(active_protocols) > 1:
        raise ValueError(f'vLLM backend does not support mixing stateful protocols: {active_protocols}')
    if deltas and any(item['config'] != deltas[0]['config'] for item in deltas):
        raise ValueError('engine state interface requires homogeneous gated delta geometry')
    return deltas, resolved_compile


def _probe_base_hidden_and_expected(source, check_example):
    observed_base_hidden = []
    _base_mod = getattr(getattr(source, 'inner', source), 'model', None)
    _base_hook = None
    if isinstance(_base_mod, nn.Module):
        def _record_base_hidden(_m, _inp, out):
            h = _unwrap_hidden_output(out)
            observed_base_hidden.append(h.dtype if isinstance(h, torch.Tensor) else None)
        _base_hook = _base_mod.register_forward_hook(_record_base_hidden)
    try:
        with torch.no_grad():
            expected = source(check_example)
    finally:
        if _base_hook is not None:
            _base_hook.remove()
    if isinstance(_base_mod, nn.Module):
        observed_hidden_dtype = (observed_base_hidden[0]
                                 if len(observed_base_hidden) == 1 and isinstance(observed_base_hidden[0], torch.dtype)
                                 else False)
    else:
        observed_hidden_dtype = None
    return expected, observed_hidden_dtype


def _collect_module_aliases(source, graph, specs):
    needed_sources = {item['source'] for item in specs if item.get('source')}
    for node in graph.graph.nodes:
        if str(node.target) == 'aten.linear.default' and node.args[1].op == 'get_attr':
            needed_sources.add(str(node.args[1].target).removesuffix('.weight'))
    module_aliases, signatures = _collect_aliases(source, needed_sources)
    for item in specs:
        signature = signatures.get(item['source'])
        if signature and len(module_aliases[signature]) > 1:
            item['source_aliases'] = module_aliases[signature]
            item['source'] = item['source_aliases'][0]
    return module_aliases, signatures


def _build_base_spec(source, graph, specs, embedding, heads, head, check_example, example,
                     max_length, head_suffix, observed_hidden_dtype, *,
                     unused_checkpoint_keys=(), ignore_extra_checkpoint_keys=False):
    names = {id(module): name for name, module in source.named_modules()}
    parameters = dict(source.named_parameters(remove_duplicate=False))
    buffers = {f'{path}.{name}'.lstrip('.'): value
               for path, module in source.named_modules(remove_duplicate=False)
               for name, value in module._buffers.items()
               if value is not None and name not in module._non_persistent_buffers_set}
    used = {id(value) for name, value in {**parameters, **buffers}.items()
            if name in graph.meta['source_parameter_names']}
    used.update(id(parameter) for module in (embedding, *heads) for parameter in module.parameters())
    used.update(id(buffer) for module in (embedding, *heads) for buffer in module.buffers())
    logit_transform = []
    head_example = check_example if check_example.numel() >= 3 else example
    head_transform = _head_transform(source, head, max_length, head_example, logit_transform,
                                     _captured_suffix=head_suffix or None,
                                     _hidden_dtype=observed_hidden_dtype)
    for item in head_transform:
        if item['kind'] in ('linear', 'layer_norm'):
            used.update(id(parameter) for parameter in source.get_submodule(item['source']).parameters())
    unused_patterns = sorted({
        pat for module in source.modules()
        for pat in (getattr(module, '_keys_to_ignore_on_load_unexpected', None) or ())
        if isinstance(pat, str)
    })
    spec = dict(kernels=specs, tied_embeddings=embedding.weight is head.weight,
                checkpoint_parameter_aliases=_checkpoint_parameter_aliases(source),
                unused_checkpoint_keys=sorted(
                    set(unused_checkpoint_keys) | {
                        key for module in source.modules()
                        for key in getattr(module, '_infergen_unused_checkpoint_keys', ())
                    }
                ),
                unused_checkpoint_key_patterns=unused_patterns,
                ignore_extra_checkpoint_keys=bool(ignore_extra_checkpoint_keys),
                head_transform=head_transform,
                logit_transform=logit_transform,
                unused_parameters=sorted(name.removeprefix('inner.') for name, parameter in parameters.items()
                                         if id(parameter) not in used),
                unused_buffers=sorted(name.removeprefix('inner.') for name, buffer in buffers.items()
                                      if id(buffer) not in used),
                embedding=names[id(embedding)] + '.weight',
                head=names[id(head)] + '.weight', vocab=head.weight.shape[0],
                embedding_names=_parameter_names(source, embedding.weight),
                head_names=_parameter_names(source, head.weight),
                head_bias_names=_parameter_names(source, getattr(head, 'bias', None)),
                embedding_count=embedding.num_embeddings,
                width=head.weight.shape[1], max_length=max_length,
                node_by_node_plan=False,
                fused_residual_norms=sum(n.op == 'call_module' and len(n.args) == 2
                                        and specs[int(str(n.target).removeprefix('kernels_'))]['kind'] == 'norm'
                                        for n in graph.graph.nodes),
                coordinate_lengths_checked=[1, max_length])
    if len(heads) > 1:
        spec['output_heads'] = [dict(source=names[id(item)] + '.weight',
                                     names=_parameter_names(source, item.weight)) for item in heads]
    spec['position_embedding'] = None
    spec['token_embeddings'] = []
    spec['full_prefix_refresh'] = any(item['kind'] == 'prefix_attention' for item in specs)
    return spec, parameters


def _normalize_embedding_index_ops(graph, spec, max_length):
    padding_positions = {}
    for node in graph.graph.nodes:
        if str(node.target) == 'aten.embedding.default' and node.args[0].op == 'get_attr':
            if node.args[0].target in (spec['embedding'], spec['head']):
                continue
            padding_idx = _padding_positions(graph, node.args[1], max_length)
            if padding_idx is not None:
                padding_positions[node.args[1]] = padding_idx
    for node in graph.graph.nodes:
        if str(node.target) != 'aten.gather.default' or node.args[2] not in padding_positions:
            continue
        table = node.args[0]
        while str(table.target) in ('aten.expand.default', 'aten.to.dtype_layout', 'aten.to.dtype'):
            table = table.args[0]
        if table.op != 'get_attr':
            continue
        value = resolve_attr(graph, table.target)
        padding_idx = padding_positions[node.args[2]]
        if (value.ndim == 2 and value.shape[0] == 1 and value.shape[1] > max_length + padding_idx
                and value.dtype == torch.int64 and bool((value == value.flatten()[0]).all())):
            node.target = torch.ops.aten.full_like.default
            node.args = (node.args[2], int(value.flatten()[0]))
            node.kwargs = {}
    for node in graph.graph.nodes:
        if (str(node.target) == 'aten.index.Tensor' and node.args[0].op == 'get_attr'
                and node.args[0].meta['val'].ndim == 2 and len(node.args[1]) == 1
                and isinstance(node.args[1][0], Node) and node.args[1][0].meta['val'].dtype == torch.int64):
            try:
                _coordinate_graph(graph, (node.args[1][0],))
            except ValueError:
                continue
            node.target = torch.ops.aten.embedding.default
            node.args = (node.args[0], node.args[1][0])
        if (str(node.target) == 'aten.index_select.default' and node.args[1] == 0
                and node.args[0].op == 'get_attr' and node.args[0].meta['val'].ndim == 2
                and not (isinstance(node.args[2], Node) and node.args[2].op == 'placeholder'
                         and node.args[2].target == 'positions'
                         and not isinstance(resolve_attr(graph, node.args[0].target), nn.Parameter))):
            node.target = torch.ops.aten.embedding.default
            node.args = (node.args[0], node.args[2])
    return padding_positions


def _rewrite_embeddings_and_positions(graph, source, spec, specs, max_length, checkpoint_state_fn):
    graph.token_embeddings = nn.ModuleList()
    padding_positions = _normalize_embedding_index_ops(graph, spec, max_length)

    offset = 0
    for node in list(graph.graph.nodes):
        if str(node.target) != 'aten.embedding.default' or node.args[0].op != 'get_attr':
            continue
        weight, indices = node.args[:2]
        if weight.target in (spec['embedding'], spec['head']):
            continue
        if indices in padding_positions:
            table = source.get_submodule(str(weight.target).removesuffix('.weight'))
            if (spec['position_embedding'] is not None or not isinstance(table, nn.Embedding)
                    or table.padding_idx != padding_positions[indices]):
                raise ValueError('padding positions require one matching learned position table')
            spec['position_embedding'] = str(weight.target)
            spec['padding_position'] = dict(padding_idx=table.padding_idx)
            spec['full_prefix_refresh'] = True
            offset = table.padding_idx + 1
            continue
        tokens = next(n for n in graph.graph.nodes if n.op == 'placeholder' and n.target != 'positions')
        def token_indices(value):
            if isinstance(value, (tuple, list)):
                return all(token_indices(arg) for arg in value)
            if not isinstance(value, Node):
                return isinstance(value, (int, float, bool)) or value is None
            if value is tokens or value in padding_positions:
                return True
            return (str(value.target) in ('aten.unsqueeze.default', 'aten.clone.default',
                    'aten.eq.Scalar', 'aten.ge.Scalar', 'aten.lt.Scalar', 'aten.logical_and.default',
                    'aten.sub.Tensor', 'aten.bitwise_or.Tensor', 'aten.__or__.Tensor',
                    'aten.where.ScalarSelf', 'aten.where.ScalarOther', 'aten.where.self',
                    'aten.zeros_like.default', 'aten.to.dtype', 'aten.to.device',
                    'aten.to.dtype_layout', 'aten._to_copy.default',
                    'aten.expand.default', 'aten.view.default', 'aten.reshape.default',
                    'aten.slice.Tensor', 'aten.select.int', 'aten.sym_size.int', 'aten.full_like.default')
                    and all(token_indices(arg) for arg in value.args))
        if token_indices(indices) or any(item['kind'] == 'prefix_attention' for item in specs):
            table = (source.get_submodule(str(weight.target).removesuffix('.weight'))
                     if str(weight.target).endswith('.weight') else None)
            if table is None:
                value = resolve_attr(graph, weight.target)
                if isinstance(value, nn.Parameter) and value.ndim == 2:
                    table = nn.Embedding.from_pretrained(value, freeze=not value.requires_grad)
            if not isinstance(table, nn.Embedding):
                raise ValueError(f'token table is not an embedding: {weight.target}')
            index = next((i for i, entry in enumerate(spec['token_embeddings'])
                          if entry['source'] == str(weight.target)), len(spec['token_embeddings']))
            name = f'token_embeddings.{index}'
            if index == len(spec['token_embeddings']):
                spec['token_embeddings'].append(dict(source=str(weight.target),
                    count=table.num_embeddings, width=table.embedding_dim, padding_idx=table.padding_idx))
                graph.token_embeddings.append(nn.Embedding.from_pretrained(table.weight, padding_idx=table.padding_idx))
            with graph.graph.inserting_before(node):
                embedded = graph.graph.call_module(name, (indices,))
            node.replace_all_uses_with(embedded)
            graph.graph.erase_node(node)
            continue
        if spec['position_embedding'] is not None:
            raise ValueError('only one exhaustively certified learned position embedding is supported')
        evaluate = _coordinate_graph(graph, (indices,))
        first, = evaluate(torch.zeros(1, dtype=torch.long))
        offset = first.item() if first.numel() == 1 else None
        if offset is None or offset < 0 or int(offset) != offset:
            raise ValueError('unsupported learned position indices')
        verify_linear_positions(
            evaluate, int(offset), indices.meta['val'].ndim, max_length,
            'unsupported learned position indices',
        )
        spec['position_embedding'] = str(weight.target)
        positions = find_placeholder(graph, 'positions')
        with graph.graph.inserting_before(node):
            expanded = (graph.graph.call_function(torch.ops.aten.unsqueeze.default, (positions, 0))
                        if indices.meta['val'].ndim == 2 else positions)
            if offset:
                expanded = graph.graph.call_function(torch.ops.aten.add.Scalar, (expanded, int(offset)))
        node.args = (weight, expanded, *node.args[2:])

    if spec.get('padding_position'):
        from infergen.ir import lowered_state_contract
        for index, item in enumerate(specs):
            if item['kind'] != 'attention':
                continue
            native = graph.get_submodule(f'kernels_{index}').native
            if (not isinstance(native, _AttentionMath) or not native.no_rope
                    or native.layout is not None or native.dynamic_bias or item['qk_norm']
                    or native.output_gate or native.value_scale is not None
                    or native.softcap is not None or native.sinks is not None
                    or native.value_dim != native.dim):
                raise ValueError('padding prefix positions require an uncached plain attention mapping')
            item.update(kind='prefix_attention', arithmetic_layout='padding_causal',
                        full_prefix_refresh=True, prefix_eager=native.eager)
            item['state_contract'] = lowered_state_contract(item)
    graph.graph.eliminate_dead_code()
    position_module = None
    if spec['position_embedding']:
        position_weight = resolve_attr(graph, spec['position_embedding'])
        if position_weight.ndim != 2 or position_weight.shape[0] < max_length + offset:
            raise ValueError('position table must cover the declared context')
        position_module = nn.Embedding.from_pretrained(position_weight)
        spec['position_count'], spec['position_width'] = position_weight.shape
        if spec['position_embedding'] not in checkpoint_state_fn():
            spec['position_values'] = position_weight.detach().cpu().tolist()
    return position_module


def _rewrite_residual_linears(graph, source, spec, parameters, module_aliases, signatures):
    for node in graph.graph.nodes:
        if (str(node.target) == 'aten.mul_.Tensor' and isinstance(node.args[0], Node)
                and str(node.args[0].target) == 'aten.add.Tensor'
                and len(node.args[0].users) == 1):
            node.target = torch.ops.aten.mul.Tensor
    spec['residual_linears'] = []
    graph.residual_linears = nn.ModuleList()
    for node in list(graph.graph.nodes):
        if str(node.target) != 'aten.linear.default' or node.args[1].op != 'get_attr':
            continue
        weight = str(node.args[1].target)
        bias = node.args[2] if len(node.args) > 2 else None
        owner = source.get_submodule(weight.removesuffix('.weight')) if weight.endswith('.weight') else None
        if type(owner) is nn.Linear:
            module = owner
            if ((module.bias is not None) != (bias is not None)
                    or bias is not None and (bias.op != 'get_attr' or str(bias.target) != weight.removesuffix('weight') + 'bias')):
                raise ValueError(f'uncertified residual linear: {weight}')
        else:
            parameter = parameters.get(weight)
            if parameter is None or parameter.ndim != 2 or not parameter.is_floating_point() or bias is not None:
                continue
            module = nn.Linear(parameter.shape[1], parameter.shape[0], bias=False)
            module.weight = parameter
        aliases = module_aliases.get(signatures.get(weight.removesuffix('.weight')), [])
        source_name = aliases[0] if aliases else weight.removesuffix('.weight')
        index = next((i for i, entry in enumerate(spec['residual_linears'])
                      if entry['source'] == source_name), len(spec['residual_linears']))
        name = f'residual_linears.{index}'
        if index == len(spec['residual_linears']):
            spec['residual_linears'].append(dict(source=source_name,
                in_features=module.in_features, out_features=module.out_features, bias=module.bias is not None))
            if len(aliases) > 1:
                spec['residual_linears'][-1]['source_aliases'] = aliases
            if not weight.endswith('.weight'):
                spec['residual_linears'][-1]['source_weight'] = weight
            graph.residual_linears.append(module)
        with graph.graph.inserting_before(node):
            replacement = graph.graph.call_module(name, (node.args[0],))
        node.replace_all_uses_with(replacement)
        graph.graph.erase_node(node)
    graph.graph.eliminate_dead_code()


def _unwrap_cast_consumers(node):
    cast_ops = ('aten.to.dtype', 'aten.to.dtype_layout', 'aten.to.device', 'aten._to_copy.default')
    consumers = list(node.users)
    while consumers and all(str(user.target) in cast_ops for user in consumers):
        consumers = list(dict.fromkeys(u for cast in consumers for u in cast.users))
    return consumers


def _is_coefficient_consumer(user, numel):
    op = str(user.target)
    if op == 'aten.split_with_sizes.default':
        return all(type(size) is int for size in user.args[1]) and (user.args[2] if len(user.args) > 2 else 0) == 0
    if op == 'aten.split.Tensor':
        return type(user.args[1]) is int and user.args[1] > 0 and (user.args[2] if len(user.args) > 2 else 0) in (0, -1)
    if op == 'aten.unbind.int':
        return (user.args[1] if len(user.args) > 1 else 0) == 0
    if op in ('aten.add.Tensor', 'aten.mul.Tensor'):
        val = user.meta.get('val')
        return isinstance(val, torch.Tensor) and val.shape[-1] == numel
    return False


def _is_certified_channel_scale(node, value, consumers, spec, specs, source_state):
    if not isinstance(value, torch.Tensor):
        return False
    if any(s['kind'] == 'recurrence' for s in specs) and str(node.target) in source_state and value.is_floating_point():
        return True
    if (str(node.target) in source_state and value.is_floating_point() and value.ndim == 1
            and consumers and all(_is_coefficient_consumer(user, value.numel()) for user in consumers)):
        return True
    if not consumers or (value.shape != (spec['width'],) and value.numel() != 1):
        return False
    if all(str(user.target) == 'aten.mul.Tensor' for user in consumers):
        return True
    scalar_state = value.numel() == 1 and all(torch.Tag.pointwise in getattr(user.target, 'tags', ()) for user in consumers)
    broadcast_state = (
        value.shape == (spec['width'],)
        and all(
            str(user.target) == 'aten.expand_as.default'
            and user.args[0] is not user.args[1]
            and user.meta['val'].shape[-1] == spec['width']
            for user in consumers
        )
    )
    return scalar_state or broadcast_state


def _register_channel_scale_attr(graph, node, value, spec, specs, source_parameters, source_state, constant_tensors, checkpoint_state_fn):
    if node.target not in source_state and str(node.target).split('.')[-1].startswith('lifted_tensor_'):
        if value.ndim != 0 or not bool(torch.isfinite(value)):
            raise ValueError(f'uncertified lifted constant: {node.target}')
        name = f'scalar_constant_{len(spec["scalar_constants"])}'
        spec['scalar_constants'].append(dict(value=value.item(), dtype=str(value.dtype).removeprefix('torch.')))
        graph.register_buffer(name, value)
        node.target = name
        return
    consumers = _unwrap_cast_consumers(node)
    if not _is_certified_channel_scale(node, value, consumers, spec, specs, source_state):
        state_kind = 'parameter' if node.target in source_parameters else 'buffer' if node.target in source_state else 'intermediate'
        frozen = 'frozen ' if state_kind == 'parameter' and not value.requires_grad else ''
        shape_str = list(value.shape) if isinstance(value, torch.Tensor) else None
        raise ValueError(
            f'unlowered source state: {node.target} '
            f'({frozen}{state_kind}, shape={shape_str}, '
            f'consumers={sorted({str(user.target) for user in consumers})})'
        )
    index = len(spec['channel_scales'])
    spec['channel_scales'].append(str(node.target))
    spec['channel_scale_shapes'].append(list(value.shape))
    if str(node.target) not in checkpoint_state_fn():
        constant_tensors[str(index)] = value.detach().cpu().contiguous()
        spec['channel_scale_constants'][str(index)] = dict(
            shape=list(value.shape), dtype=str(value.dtype).removeprefix('torch.'),
        )
    graph.channel_scales.append(nn.Parameter(value, requires_grad=value.requires_grad))
    node.target = f'channel_scales.{index}'


def _rewrite_get_attrs_and_channel_scales(graph, source, spec, specs, checkpoint_state_fn):
    spec['channel_scales'] = []
    spec['channel_scale_shapes'] = []
    spec['channel_scale_constants'] = {}
    constant_tensors = {}
    spec['scalar_constants'] = []
    source_parameters = dict(source.named_parameters())
    source_state = set(source_parameters) | set(dict(source.named_buffers()))
    graph.channel_scales = nn.ParameterList()
    for node in graph.graph.nodes:
        if node.op == 'get_attr':
            if node.target == spec['position_embedding']:
                node.target = 'position_embeddings.weight'
            elif node.target not in (spec['embedding'], spec['head']):
                value = resolve_attr(graph, node.target)
                _register_channel_scale_attr(
                    graph, node, value, spec, specs, source_parameters, source_state, constant_tensors, checkpoint_state_fn,
                )
            else:
                node.target = 'embed_tokens.weight' if node.target == spec['embedding'] else 'lm_head.weight'
        elif node.op == 'placeholder' and node.target != 'positions':
            node.target = node.name = 'input_ids'
        elif node.op == 'output':
            node.args = (node.args[0][0],)
    return constant_tensors


def _cleanup_emitted_fx_graph(graph, specs, embedding, head, position_module, example):
    if position_module is not None:
        graph.position_embeddings = nn.Embedding.from_pretrained(position_module.weight,
                                                                 padding_idx=position_module.padding_idx)
    graph.embed_tokens = nn.Embedding.from_pretrained(
        embedding.weight, freeze=not embedding.weight.requires_grad, padding_idx=embedding.padding_idx)
    for node in list(graph.graph.nodes):
        if str(node.target) == 'aten.embedding.default':
            with graph.graph.inserting_before(node):
                target = ('position_embeddings' if node.args[0].target == 'position_embeddings.weight'
                          else 'embed_tokens')
                embedded = graph.graph.call_module(target, (node.args[1],))
            node.replace_all_uses_with(embedded)
            graph.graph.erase_node(node)
    graph.lm_head = head
    input_ids = find_placeholder(graph, 'input_ids')
    normalize_fx_device_and_dtype(graph.graph, input_ids, require_device_kw_for_dtype=True)
    graph.graph.eliminate_dead_code()
    from infergen.acceleration.emission import check_bound_positions as _check_bound_positions
    _check_bound_positions(graph)
    output = next(n for n in graph.graph.nodes if n.op == 'output')
    squeeze = output.args[0]
    users = list(input_ids.users)
    squeeze_is_batch0 = (
        (str(squeeze.target) == 'aten.squeeze.dim' and squeeze.args[1] == 0)
        or (str(squeeze.target) == 'aten.select.int' and squeeze.args[1:] == (0, 0)
            and isinstance(squeeze.args[0], Node)
            and isinstance(squeeze.args[0].meta.get('val'), torch.Tensor)
            and squeeze.args[0].meta['val'].ndim >= 2
            and squeeze.args[0].meta['val'].shape[0] == 1)
    )
    if (len(users) == 1 and str(users[0].target) == 'aten.unsqueeze.default'
            and users[0].args[1] == 0 and squeeze_is_batch0
            and all(n.op != 'call_function' or n in (users[0], squeeze)
                    or n.target is operator.getitem or str(n.target) in ('aten.add.Tensor', 'aten.to.dtype', 'aten.mul.Scalar', 'aten.alias.default')
                    for n in graph.graph.nodes)):
        users[0].replace_all_uses_with(input_ids)
        squeeze.replace_all_uses_with(squeeze.args[0])
        graph.graph.erase_node(squeeze)
        graph.graph.erase_node(users[0])
    with graph.graph.inserting_after(input_ids):
        captured_ids = graph.graph.call_function(torch.ops.aten.to.dtype, (input_ids, example.dtype))
    for user in list(input_ids.users):
        if user is not captured_ids:
            user.replace_input_with(input_ids, captured_ids)
    _align_residual_coord_dtypes(graph)
    _optimize_recurrence_and_identity_ops(graph, specs)


def _align_residual_coord_dtypes(graph):
    """Align FP32-captured residual trig and indexed constant buffers to runtime embedding dtype."""
    targets = [
        node for node in graph.graph.nodes
        if (str(node.target) in ('aten.cos.default', 'aten.sin.default')
            or (str(node.target) == 'aten.index_select.default'
                and isinstance(node.args[0], Node) and node.args[0].op == 'get_attr'
                and str(node.args[0].target).startswith('channel_scales.')))
        and isinstance(node.meta.get('val'), torch.Tensor)
        and node.meta['val'].dtype == torch.float32
        and node.users
        and not all(str(u.target) in ('aten.to.dtype', 'aten._to_copy.default', 'aten.type_as.default') for u in node.users)
    ]
    if not targets:
        return
    first = next(n for n in graph.graph.nodes if n.op != 'placeholder')
    with graph.graph.inserting_before(first):
        emb_w = graph.graph.get_attr('embed_tokens.weight')
        emb_dt = graph.graph.call_function(getattr, (emb_w, 'dtype'))
    for node in targets:
        users = list(node.users)
        with graph.graph.inserting_after(node):
            cast = graph.graph.call_function(torch.ops.aten.to.dtype, (node, emb_dt))
            cast.meta = node.meta.copy()
        for user in users:
            user.replace_input_with(node, cast)


def _optimize_recurrence_and_identity_ops(graph, specs):
    """Post-lowering FX cleanups for recurrence outputs, conv transposes, and identity wrappers."""
    from infergen.acceleration.recurrence import _supports_convolution as _is_native_conv
    for node in list(graph.graph.nodes):
        idx = kernel_index(node)
        if idx is None or specs[idx]['kind'] != 'recurrence':
            continue
        item = specs[idx]
        out_idx = len(item['state_shapes'])
        if node.users and all(
                u.target is operator.getitem and len(u.args) == 2 and u.args[1] == out_idx
                for u in node.users):
            item['output_only'] = True
            init_arg = node.args[1]
            if (isinstance(init_arg, (list, tuple)) and init_arg
                    and (item.get('history_capacity') is not None or _is_native_conv(item))
                    and all(isinstance(t, Node) and str(t.target) == 'aten.new_zeros.default'
                            and len(t.users) == 1 for t in init_arg)):
                node.args = (node.args[0], (), node.args[2], node.args[3])
    graph.graph.eliminate_dead_code()
    for node in list(graph.graph.nodes):
        idx = kernel_index(node)
        if idx is None or specs[idx]['kind'] != 'recurrence' or not _is_native_conv(specs[idx]):
            continue
        m = match_gated_short_conv_core(
            node, require_movedim_exact=True, allow_bx_init_user=False,
            chunk_dims=(-2,), transpose_pairs=frozenset({(-1, -2), (-2, -1)}),
        )
        if m is not None and len(m['chunk_node'].args) == 3 and m['chunk_node'].args[2] == -2:
            m['chunk_node'].args = (m['proj'], m['chunk_node'].args[1], -1)
            m['moved_in'].args = (m['bx'], 1, 0)
            m['moved_out'].args = (m['stream_out'], 0, 1)
            m['tr_out'].replace_all_uses_with(m['cy'])
            graph.graph.erase_node(m['tr_out'])
            graph.graph.erase_node(m['tr_in'])
    for node in list(graph.graph.nodes):
        if (str(node.target) == 'aten.unsqueeze.default' and len(node.args) == 2
                and isinstance(node.args[0], Node) and str(node.args[0].target) == 'aten.squeeze.dim'
                and node.args[0].args[1] == node.args[1] and len(node.args[0].users) == 1):
            src_node = node.args[0].args[0]
            if (src_node.op == 'get_attr' and hasattr(src_node, 'meta')
                    and isinstance(src_node.meta.get('val'), torch.Tensor)
                    and src_node.meta['val'].ndim > node.args[1]
                    and src_node.meta['val'].shape[node.args[1]] == 1):
                node.replace_all_uses_with(src_node)
                graph.graph.erase_node(node)
        elif (str(node.target) == 'aten.clone.default' and not node.kwargs
                and isinstance(node.args[0], Node) and node.args[0].op == 'get_attr'
                and str(node.args[0].target).startswith('scalar_constant_')):
            if all(not str(u.target).endswith('_') and not str(u.target).endswith('_.default')
                   and not str(u.target).endswith('_.Tensor') and not str(u.target).endswith('_.Scalar')
                   for u in node.users):
                node.replace_all_uses_with(node.args[0])
                graph.graph.erase_node(node)
    graph.graph.eliminate_dead_code()
