import inspect, json, math, operator, os
from functools import lru_cache
from itertools import product

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node
from torch.nn import functional as F

from infergen.acceleration.specs import (
    ScalarDivide as _ScalarDivide,
    _is_plain_linear,
    _sig_linear,
    _sig_mul,
)
from infergen.acceleration.structured_region import (
    pure_moe_export as _pure_moe_export, reference as _reference,
    rename_boundary as _rename_boundary, signature as _signature,
)
from infergen.compiler.capture.contract import export_forward

_POINTWISE_OPS = {
    'sigmoid': lambda x, _: torch.sigmoid(x), 'tanh': lambda x, _: torch.tanh(x),
    'add': operator.add, 'mul': operator.mul, 'div': operator.truediv,
}
_COORD_ROLES = frozenset({'cos', 'sin', 'phase', 'alibi', 'positions', 'mask'})

class LogitPointwise(nn.Module):
    def __init__(self, operations):
        super().__init__()
        self.operations = operations
    def forward(self, logits):
        for item in self.operations:
            if (fn := _POINTWISE_OPS.get(item['op'])) is None:
                raise ValueError('unsupported scalar logit operation')
            logits = fn(logits, item['value'])
        return logits

def _pointwise_suffix(node):
    operations = []
    while isinstance(node, Node):
        op, args = str(node.target), node.args
        if op in ('aten.sigmoid.default', 'aten.tanh.default') and not node.kwargs:
            operations.append(dict(kind='pointwise', op=op.split('.')[1], value=None))
        elif (op in ('aten.add.Tensor', 'aten.mul.Tensor', 'aten.div.Tensor') and len(args) == 2 and not node.kwargs
              and type(args[1]) in (int, float) and math.isfinite(args[1]) and not (op == 'aten.div.Tensor' and args[1] == 0)):
            operations.append(dict(kind='pointwise', op=op.split('.')[1], value=args[1]))
        else:
            break
        node = args[0]
    return node, list(reversed(operations))

def _converted_modules(source):
    return ((f'{prefix}.' if prefix else '', m) for prefix, m in source.named_modules() if getattr(m, '_weight_conversions', None))

def parameter_names(source, tensor):
    if tensor is None:
        return []
    names = {name for name, p in source.named_parameters(remove_duplicate=False) if p is tensor}
    for stem, module in _converted_modules(source):
        from transformers.core_model_loading import revert_weight_conversion
        if params := {name: p for name, p in module.named_parameters(remove_duplicate=False) if p is tensor}:
            names.update(stem + name for name in revert_weight_conversion(module, params))
    return sorted(names)

def checkpoint_parameter_aliases(source):
    aliases = {}
    for stem, module in _converted_modules(source):
        from transformers.core_model_loading import WeightRenaming, revert_weight_conversion
        if any(not isinstance(c, WeightRenaming) for c in module._weight_conversions):
            continue
        params = dict(module.named_parameters(remove_duplicate=False))
        names = {id(v): k for k, v in params.items()}
        for original, value in revert_weight_conversion(module, params).items():
            if (current := names.get(id(value))) is not None and original != current:
                aliases[(stem + original).removeprefix('inner.')] = (stem + current).removeprefix('inner.')
    return aliases

class OutputHeadMath(nn.Module):
    def __init__(self, source, approximate):
        super().__init__()
        self.dense, self.approximate = source.dense, approximate
        self.norm_name = 'layer_norm' if hasattr(source, 'layer_norm') else 'norm'
        self.add_module(self.norm_name, getattr(source, self.norm_name))
        self.decoder = getattr(source, 'decoder', nn.Identity())
        if getattr(source, 'bias', None) is getattr(self.decoder, 'bias', None) and getattr(self.decoder, 'bias', None) is not None:
            self.bias = source.bias
    def forward(self, hidden):
        return self.decoder(getattr(self, self.norm_name)(F.gelu(self.dense(hidden), approximate=self.approximate)))

def _is_token_stream(inner):
    return 'use_cache' not in inspect.signature(inner.forward).parameters and not hasattr(inner, 'config')

def _hook_capture(register, extract, call, err):
    hidden = []
    handle = register(lambda *a: hidden.append(extract(*a)))
    try:
        out = call()
    finally:
        handle.remove()
    if len(hidden) != 1:
        raise ValueError(err)
    return hidden[0], out

def _extract_hidden_state(output):
    cur = output
    while isinstance(cur, (tuple, list)) and cur and not hasattr(cur, 'last_hidden_state'):
        cur = cur[0]
    return cur.last_hidden_state if hasattr(cur, 'last_hidden_state') else cur


class HeadSuffixCapture(nn.Module):
    def __init__(self, inner, *, hook_head_input: bool = False):
        super().__init__()
        self.inner = inner
        self.token_stream = _is_token_stream(inner)
        self.hook_head_input = hook_head_input

    def forward(self, tokens):
        if self.token_stream:
            err = 'token-to-logits source requires one output head invocation'
            h, logits = _hook_capture(self.inner.get_output_embeddings().register_forward_pre_hook,
                                      lambda m, args: args[0], lambda: self.inner(tokens), err)
            if not isinstance(logits, torch.Tensor):
                raise ValueError(err)
            return h, logits
        if self.hook_head_input:
            err = 'output head requires one output head invocation'
            h, out = _hook_capture(self.inner.get_output_embeddings().register_forward_pre_hook,
                                   lambda m, args: args[0],
                                   lambda: self.inner(tokens.unsqueeze(0), use_cache=False), err)
            return h, out.logits
        if (base := getattr(self.inner, 'model', None)) is None:
            out = self.inner(tokens.unsqueeze(0), use_cache=False, output_hidden_states=True)
            return out.hidden_states[-1], out.logits
        h, out = _hook_capture(base.register_forward_hook, lambda m, args, o: _extract_hidden_state(o),
                               lambda: self.inner(tokens.unsqueeze(0), use_cache=False), 'output head requires one base-model output')
        return h, out.logits

class HeadSuffixMath(nn.Module):
    def __init__(self, head, divisor=None, softcap=None, scale=None, cap_first=False):
        super().__init__()
        self.head, self.divisor, self.softcap, self.scale, self.cap_first = head, divisor, softcap, scale, cap_first
    def forward(self, hidden):
        logits = self.head(hidden / self.divisor if self.divisor is not None else hidden)
        if self.softcap is not None:
            capped = torch.tanh(logits / self.softcap)
            logits = self.softcap * capped if self.cap_first else capped * self.softcap
        return logits * self.scale if self.scale is not None else logits

def _fast_head_suffix_sig(head, divisor, softcap, scale):
    x_in = 'x' if divisor is None else ('aten.div.Tensor', ('x', divisor), ())
    logits = _sig_linear(x_in, 'head', head)
    if softcap is not None:
        capped = ('aten.tanh.default', (('aten.div.Tensor', (logits, softcap), ()),), ())
        logits = _sig_mul(capped, softcap)
    return _sig_mul(logits, scale) if scale is not None else logits

def _bias_meta(mod):
    return dict(bias=mod.bias is not None, bias_shape=list(mod.bias.shape) if mod.bias is not None else None)

def _path_of(root, target):
    return next(p for p, m in root.named_modules() if m is target)

def _find_mlp_head_transform(source, inner, head, max_length):
    for path, module in source.named_modules():
        separate = module is getattr(inner, 'lm_head', None) and module is not head
        norm_name = 'layer_norm' if hasattr(module, 'layer_norm') else 'norm'
        if ((getattr(module, 'decoder', None) is not head and not separate)
                or type(getattr(module, 'dense', None)) is not nn.Linear
                or type(getattr(module, norm_name, None)) is not nn.LayerNorm):
            continue
        dense, norm = module.dense, getattr(module, norm_name)
        if dense.out_features != head.in_features or norm.normalized_shape != (head.in_features,) or not norm.elementwise_affine:
            raise ValueError('output head transform has incompatible linear/LayerNorm geometry')
        inputs, dyn = (torch.zeros(1, 8, dense.in_features),), ({1: torch.export.Dim('tokens', min=3, max=max(9, max_length))},)
        actual = _reference(module, inputs, dyn)
        for approx in ('none', 'tanh'):
            if actual == _reference(OutputHeadMath(module, approx), inputs, dyn):
                transform = [
                    dict(kind='linear', source=f'{path}.dense', in_features=dense.in_features, out_features=dense.out_features,
                         weight_shape=list(dense.weight.shape), **_bias_meta(dense)),
                    dict(kind='gelu', source=path, width=dense.out_features, approximate=approx),
                    dict(kind='layer_norm', source=f'{path}.{norm_name}', normalized_shape=list(norm.normalized_shape),
                         eps=norm.eps, weight_shape=list(norm.weight.shape), **_bias_meta(norm)),
                ]
                return (transform, nn.Sequential(module, head), module) if separate else (transform, module, None)
        raise ValueError(f'{path}: output head is not Linear/GELU/LayerNorm/decoder arithmetic')
    return [], head, None


def _try_stub_head_suffix(inner, head, complete_head, example, time, _hidden_dtype, certify_fn):
    base_model = getattr(inner, 'model', None)
    if (_is_token_stream(inner) or not isinstance(base_model, nn.Module)
            or not hasattr(head, 'in_features') or _hidden_dtype is False or getattr(inner, '_head_stub_skip', False)):
        return None
    can_swap = ('model' in inner._modules and inner._modules['model'] is base_model
                and not any(m is complete_head or m is head for m in base_model.modules()))
    for swap_base in ((True, False) if can_swap else (False,)):
        try:
            from transformers.modeling_outputs import BaseModelOutputWithPast
            hdtype = _hidden_dtype if isinstance(_hidden_dtype, torch.dtype) else head.weight.dtype
            stub_hidden = torch.zeros(1, example.numel(), head.in_features, dtype=hdtype, device=head.weight.device)
            orig_base_fwd, current_hidden, calls = base_model.__dict__.get('forward'), [None], [0]

            def _stub_base_forward(*_a, **_kw):
                calls[0] += 1
                return BaseModelOutputWithPast(last_hidden_state=current_hidden[0])

            class _HeadStubCaller(nn.Module):
                def __init__(self, target_inner):
                    super().__init__()
                    self.inner = target_inner
                def forward(self, tokens, hidden):
                    current_hidden[0] = hidden
                    return hidden, self.inner(tokens.unsqueeze(0), use_cache=False).logits

            if swap_base:
                class _StubBase(nn.Module):
                    def __init__(self, real):
                        super().__init__()
                        object.__setattr__(self, '_real_base', real)
                    def __getattr__(self, name):
                        try:
                            return super().__getattr__(name)
                        except AttributeError:
                            return getattr(object.__getattribute__(self, '_real_base'), name)
                    def forward(self, *_a, **_kw):
                        calls[0] += 1
                        return BaseModelOutputWithPast(last_hidden_state=current_hidden[0])
                inner._modules['model'] = _StubBase(base_model)
            else:
                base_model.forward = _stub_base_forward
            try:
                stub_cap = _HeadStubCaller(inner).eval()
                with torch.no_grad():
                    stub_ep = export_forward(stub_cap, (example, stub_hidden), dynamic_shapes=({0: time}, {1: time}), strict=False, _preserve_moe=True)
                if calls[0] != 1:
                    raise RuntimeError(f'head stub expected 1 base_model call, observed {calls[0]}')
                stub_graph = _pure_moe_export(stub_ep, stub_cap, recompile=False).module()
            finally:
                if swap_base:
                    inner._modules['model'] = base_model
                elif orig_base_fwd is None:
                    base_model.__dict__.pop('forward', None)
                else:
                    base_model.__dict__.__setitem__('forward', orig_base_fwd)
            if (matched := certify_fn(stub_graph, stub_cap, False, example.numel())) is not None:
                return matched
        except Exception:
            pass
    return None


def head_transform(source, head, max_length, example=None, logit_transform=None, *, _captured_suffix=None, _hidden_dtype=None):
    inner = getattr(source, 'inner', source)
    transform, complete_head, separate_head = _find_mlp_head_transform(source, inner, head, max_length)
    config = getattr(inner, 'config', None)
    config = getattr(config, 'text_config', config)
    divisor = getattr(config, 'logits_mup_width_multiplier', getattr(config, 'logits_scaling', None))
    softcap = getattr(config, 'final_logit_softcapping', getattr(config, 'logits_soft_cap', getattr(config, 'output_logit_soft_cap', None)))
    scale = getattr(config, 'logit_scale', None)
    if divisor is not None:
        _ScalarDivide(divisor)
    if softcap is not None and (type(softcap) not in (int, float) or not math.isfinite(softcap) or softcap <= 0):
        raise ValueError('output softcap must be a finite positive scalar')
    if scale is not None and (type(scale) not in (int, float) or not math.isfinite(scale)):
        raise ValueError('output scale must be a finite scalar')
    if (softcap is not None or scale is not None) and logit_transform is None:
        raise ValueError('output arithmetic requires a post-projection mapping')
    if example is None:
        raise ValueError('complete output head certification requires the source token example')
    time = torch.export.Dim('tokens', min=3, max=max(9, max_length))
    head_state_names = (*dict(complete_head.named_parameters()), *dict(complete_head.named_buffers()))

    def _certify_from(graph, capture, token_stream, example_len):
        hidden, logits = next(n for n in graph.graph.nodes if n.op == 'output').args[0]
        hval = hidden.meta['val']
        if (token_stream and hval.ndim == 3 and hval.shape[0] == 1
                and ((str(logits.target) == 'aten.squeeze.dim' and logits.args[1:] == (0,))
                     or (str(logits.target) == 'aten.select.int' and logits.args[1:] == (0, 0)))
                and logits.args[0].meta['val'].shape[0] == 1):
            logits = logits.args[0]
        head_path = _path_of(capture, complete_head) if separate_head is None else None
        actual = _signature(logits, {hidden: 'x'}, f'{head_path}.' if head_path is not None else '')
        unbatched = hval.ndim == 2
        inputs = (torch.zeros((example_len, hval.shape[-1]) if unbatched else (1, example_len, hval.shape[-1]), dtype=hval.dtype, device=hval.device),)
        head_dyn = ({0 if unbatched else 1: time},)
        def _rename_head(expected):
            for name in head_state_names:
                target = name if separate_head is None else f'{_path_of(capture, separate_head if name.split(".", 1)[0] == "0" else head)}.{name.split(".", 1)[1]}'
                expected = _rename_boundary(expected, f'head.{name}', target)
            return expected
        plain_head = separate_head is None and _is_plain_linear(complete_head) and hval.dtype == complete_head.weight.dtype
        for cand, cap_first in product(dict.fromkeys((None, divisor)), (False, True) if softcap else (False,)):
            if plain_head and actual == _rename_head(_fast_head_suffix_sig(complete_head, cand, softcap, scale)):
                matched_ok = True
            else:
                matched_ok = actual == _rename_head(_reference(HeadSuffixMath(complete_head, cand, softcap, scale, cap_first), inputs, head_dyn))
            if matched_ok:
                if cand is not None:
                    transform.insert(0, dict(kind='scalar_div', source=_path_of(source, inner), divisor=divisor))
                if logit_transform is not None:
                    logit_transform.extend(dict(kind=k, value=v) for k, v in (('softcap', softcap), ('scale', scale)) if v is not None)
                return transform
        if separate_head is None and logit_transform is not None:
            projection, ops = _pointwise_suffix(logits)
            if ops:
                proj_sig = _signature(projection, {hidden: 'x'}, f'{head_path}.')
                if ((plain_head and proj_sig == _rename_head(_fast_head_suffix_sig(complete_head, None, None, None)))
                        or proj_sig == _rename_head(_reference(HeadSuffixMath(complete_head), inputs, head_dyn))):
                    logit_transform.extend(ops)
                    return transform
        return None

    if _captured_suffix and 'graph' in _captured_suffix:
        if (matched := _certify_from(*(_captured_suffix[k] for k in ('graph', 'capture', 'token_stream', 'example_len')))) is not None:
            return matched
    if (matched := _try_stub_head_suffix(inner, head, complete_head, example, time, _hidden_dtype, _certify_from)) is not None:
        return matched
    def _export_head_suffix(hook_head_input: bool):
        capture = HeadSuffixCapture(inner, hook_head_input=hook_head_input).eval()
        from infergen.acceleration import primitives as gated_delta
        from infergen.acceleration.specs import capture_mixer_regions
        from infergen.compiler.capture.normalize import unconditional_zero_padding
        with capture_mixer_regions(capture, delta_primitive=gated_delta) as (captured, _):
            with torch.no_grad(), unconditional_zero_padding(captured):
                ep = export_forward(captured, (example,), dynamic_shapes=({0: time},), strict=False, _preserve_moe=True)
            graph = _pure_moe_export(ep, captured, recompile=False).module()
        return _certify_from(graph, capture, capture.token_stream, example.numel())

    if (matched := _export_head_suffix(False)) is not None:
        return matched
    base = getattr(inner, 'model', None)
    if base is not None and not _is_token_stream(inner) and inner.get_output_embeddings() is not None:
        with torch.no_grad():
            base_hidden = _extract_hidden_state(base(example.unsqueeze(0), use_cache=False))
            head_in, _ = _hook_capture(
                inner.get_output_embeddings().register_forward_pre_hook,
                lambda m, args: args[0],
                lambda: inner(example.unsqueeze(0), use_cache=False),
                'output head requires one output head invocation',
            )
        if (isinstance(base_hidden, torch.Tensor) and isinstance(head_in, torch.Tensor)
                and base_hidden.shape == head_in.shape
                and torch.allclose(base_hidden, head_in, atol=1e-5, rtol=1e-4)):
            if (matched := _export_head_suffix(True)) is not None:
                return matched
    raise ValueError('complete output head suffix has no certified projection and logit transform')

def coordinate_graph(graph, tensors, *, token_values=False, position_input=False):
    cache = graph.meta.setdefault('_coord_graph_cache', {}) if hasattr(graph, 'meta') else None
    key = (tuple(tensors), bool(token_values), bool(position_input)) if cache is not None else None
    if cache is not None and key in cache:
        return cache[key]
    subgraph, env = Graph(), {}
    positions = subgraph.placeholder('positions') if position_input else None
    tokens_ph = next((n for n in graph.graph.nodes if n.op == 'placeholder' and n.target != 'positions'), None)
    time_sym = (str(tokens_ph.meta['val'].shape[0])
                if tokens_ph is not None and isinstance(tokens_ph.meta.get('val'), torch.Tensor)
                and tokens_ph.meta['val'].ndim >= 1 and isinstance(tokens_ph.meta['val'].shape[0], torch.SymInt)
                else None)
    def copy(node):
        if node not in env:
            val = node.meta.get('val')
            if (time_sym is not None and str(node.target) == 'aten.sym_size.int'
                    and isinstance(val, torch.SymInt) and str(val) == time_sym):
                src_ph = positions if positions is not None else copy(tokens_ph)
                env[node] = subgraph.call_function(torch.ops.aten.sym_size.int, (src_ph, 0))
                return env[node]
            if (position_input and time_sym is not None and str(node.target) == 'aten.slice.Tensor'
                    and len(node.args) >= 4 and isinstance(node.args[0], Node)):
                table, axis, start, end = node.args[:4]
                tval = table.meta.get('val')
                extent = end.meta.get('val') if isinstance(end, Node) else end
                step = node.args[4] if len(node.args) > 4 else 1
                if (isinstance(tval, torch.Tensor) and type(axis) is int and start in (None, 0)
                        and step == 1 and not _has_sym_dim(tval) and str(extent) == time_sym):
                    env[node] = subgraph.call_function(torch.ops.aten.index_select.default, (copy(table), axis, positions))
                    return env[node]
            if (position_input and str(node.target) in ('aten.arange.default', 'aten.arange.start', 'aten.arange.start_step')
                    and isinstance(val, torch.Tensor) and val.ndim == 1 and isinstance(val.shape[0], torch.SymInt)):
                from infergen.compiler.region import range_arguments
                start, _, step = range_arguments(node)
                if type(start) is not int or start != 0 or type(step) is not int or step != 1:
                    raise ValueError('position coordinates require a zero-based unit-step range')
                env[node] = positions
                return positions
            env[node] = subgraph.node_copy(node, copy)
        return env[node]
    subgraph.output(tuple(copy(n) for n in tensors))
    inputs = [n for n in subgraph.nodes if n.op == 'placeholder']
    if (anchor := positions if positions is not None else (inputs[0] if inputs else None)) is not None:
        for node in [n for n in subgraph.nodes if isinstance(n.kwargs.get('device'), torch.device)]:
            with subgraph.inserting_before(node):
                node.kwargs = dict(node.kwargs, device=subgraph.call_function(getattr, (anchor, 'device')))
    for node in subgraph.nodes:
        if (not token_values and node.op == 'placeholder' and node is not positions
                and any(str(u.target) != 'aten.sym_size.int' and not (u.target is getattr and u.args[1] == 'device') for u in node.users)):
            raise ValueError('mask or positions depend on token values')
    gm = GraphModule(graph, subgraph)
    if cache is not None:
        cache[key] = gm
    return gm

class EmissionReference(nn.Module):
    def __init__(self, region, coordinates, example, rank, kind, scalars, native, *, mode='default'):
        super().__init__()
        is_lazy = isinstance(region, tuple)
        object.__setattr__(self, '_region_lazy', region if is_lazy else None)
        object.__setattr__(self, '_region_gm', None if is_lazy else region)
        self.coordinates, self.example, self.rank, self.kind = coordinates, example, rank, kind
        self.scalars, self.native, self.mode, self.serving_math = scalars, native, mode, True
    @property
    def region(self):
        if (gm := self._region_gm) is None and self._region_lazy is not None:
            gm = GraphModule(*self._region_lazy)
            object.__setattr__(self, '_region_gm', gm)
            object.__setattr__(self, '_region_lazy', None)
        return gm
    @region.setter
    def region(self, value):
        object.__setattr__(self, '_region_gm', value)
        object.__setattr__(self, '_region_lazy', None)
    def _eval_scalars(self, length):
        return [cast(expr.subs(dict.fromkeys(expr.free_symbols, length))) for expr, cast in self.scalars]
    def _run(self, x, *coordinates):
        if self.serving_math or getattr(self.native, 'dynamic_bias', False):
            return self.native(x, *(v.to(dtype=x.dtype) if v.is_floating_point() else v for v in coordinates))
        length = x.shape[-3] if getattr(self.native, 'flatten_width', None) is not None else x.shape[-2]
        return self.region(x, *coordinates, *self._eval_scalars(length))
    def forward(self, *args):
        if self.mode == 'direct':
            return self.native(*args)
        x, extra = args[0], (args[1] if len(args) > 1 else None)
        residual = (x + extra) if self.mode == 'default' and self.kind == 'norm' and extra is not None else None
        x = residual if residual is not None else x
        unbatched = x.ndim < self.rank
        x = x.unsqueeze(0) if unbatched else x
        if self.mode == 'token_routed_moe':
            result = self._run(x, extra)
            return result.squeeze(0) if unbatched else result
        coords = tuple(v if v.device == x.device else v.to(x.device)
                       for v in self.coordinates(self.example.new_zeros(x.shape[-2]), extra)) if self.coordinates is not None else ()
        if self.mode == 'named_attention':
            result = self.native(x, *coords, *args[2:]) if self.serving_math else self.region(x, *coords, *args[2:], *self._eval_scalars(x.shape[-2]))
            return tuple(v.squeeze(0) if unbatched and name == 'output' else v for name, v in zip(self.native.outputs, result))
        result = self._run(x, *coords)
        result = result.squeeze(0) if unbatched else result
        return (result, residual) if residual is not None else result

_ACTIVE_COORD_MEMO = None

class EmissionCoordinates(nn.Module):
    def __init__(self, graph, tensors, roles):
        super().__init__()
        if len(roles) != len(tensors) or any(role not in _COORD_ROLES for role in roles):
            raise ValueError('unknown attention coordinate signature')
        self.roles, self.regular = tuple(roles), coordinate_graph(graph, tensors)
        self.mask_indices = {i for i, role in enumerate(roles) if role == 'mask'}
        non_mask = [t for i, t in enumerate(tensors) if i not in self.mask_indices]
        self.positioned = coordinate_graph(graph, non_mask, position_input=True) if non_mask else None
        self._positioned_needs_example = self.positioned is not None and sum(n.op == 'placeholder' for n in self.positioned.graph.nodes) > 1
    def forward(self, example, positions=None):
        memo = _ACTIVE_COORD_MEMO
        if memo is not None:
            key = (id(self), example.shape, example.device,
                   id(positions) if isinstance(positions, torch.Tensor) else positions,
                   positions._version if isinstance(positions, torch.Tensor) else None)
            if (cached := memo.get(key)) is not None:
                return cached
        pos_args = [positions, example] if self._positioned_needs_example else [positions]
        if positions is not None and self.positioned is not None and not self.mask_indices:
            out = self.positioned(*pos_args)
        else:
            values = self.regular(example)
            if positions is None or self.positioned is None:
                out = values
            else:
                moved = iter(self.positioned(*pos_args))
                out = tuple(v if i in self.mask_indices else next(moved) for i, v in enumerate(values))
        if memo is not None:
            memo[key] = out
        return out

def emission_agreement(actual, expected, node_count):
    reading = dict(shape=list(actual.shape), expected_shape=list(expected.shape), dtype=str(actual.dtype), expected_dtype=str(expected.dtype))
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return dict(reading, ok=False, max_abs=None, max_rel=None)
    episodes, is_fp = max(2, expected.numel() * node_count), expected.is_floating_point()
    tol = 8 * (torch.finfo(expected.dtype).eps / 2) * math.ceil(math.log2(episodes)) if is_fp else 0.0
    matches = torch.isclose(actual, expected, atol=tol, rtol=tol).all() if is_fp else torch.equal(actual, expected)
    delta = (actual.double() - expected.double()).abs()
    worst = float(delta.max()) if delta.numel() else 0.0
    rel = float((delta / expected.double().abs().clamp_min(1e-12)).max()) if delta.numel() else 0.0
    return dict(reading, ok=bool(matches), max_abs=worst if math.isfinite(worst) else str(worst),
                max_rel=rel if math.isfinite(rel) else str(rel),
                bound=dict(max_abs=tol, max_rel=tol, episodes=episodes, source='numeric.bound formula, safety=8, scale=1'))

def emission_semantics(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return 'output shape or dtype differs from the same-input reference'
    if not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
        return 'non-finite output in emitted or reference forward'
    return None

def _run_with_coord_memo(fn, *args):
    global _ACTIVE_COORD_MEMO
    prev = _ACTIVE_COORD_MEMO
    _ACTIVE_COORD_MEMO = {}
    try:
        return fn(*args)
    finally:
        _ACTIVE_COORD_MEMO = prev

SOURCE_FP32_TOLERANCE = (3e-5, 2e-4)

def _source_agreement(actual, expected, node_count, declared_fp32_agreement):
    reading = emission_agreement(actual, expected, node_count)
    if (not declared_fp32_agreement or actual.dtype != torch.float32
            or expected.dtype != torch.float32 or actual.shape != expected.shape):
        return reading
    atol, rtol = SOURCE_FP32_TOLERANCE
    return dict(reading, original_bound_check=reading,
                bound=dict(max_abs=atol, max_rel=rtol, source='declared FP32 source comparison'),
                ok=bool(torch.isclose(actual, expected, atol=atol, rtol=rtol).all()))

def check_emission(contents, architecture, graph, example, expected, report_path, *, declared_fp32_agreement=False):
    namespace = {'__file__': str(report_path.parent / 'infergen_vllm_model.py')}
    exec(contents, namespace)
    positions, refs = torch.arange(example.numel(), device=example.device), [m for m in graph.modules() if isinstance(m, EmissionReference)]
    report = dict(contract='purity + semantics + bounded same-computation same-batch comparison',
                  scope='compile-reference graph; not an engine KV-cache execution',
                  cache_append_checked=False, kernel_model_constructed=False, load_weights_checked=False,
                  engine_admission_required=True, lowered_reference_regions=len(refs),
                  lowered_math_checked=bool(refs) and all(m.serving_math for m in refs),
                  device=str(example.device), dtype=str(expected.dtype), torch_version=str(torch.__version__),
                  batch_invariant=os.environ.get('VLLM_BATCH_INVARIANT'),
                  float32_matmul_precision=torch.get_float32_matmul_precision(),
                  batch=dict(lengths=[example.numel()], tokens=[example.tolist()], positions=[positions.tolist()]),
                  rejected_semantics=[], cross_batch_comparison=False, token_equality_gate=False)
    try:
        with torch.no_grad():
            fwd = namespace[architecture].forward.__get__(graph)
            actual = _run_with_coord_memo(fwd, example.clone(), positions.clone())
            repeated = _run_with_coord_memo(fwd, example.clone(), positions.clone())
            for label, val, ref in (('source_shape_and_finiteness', actual, expected), ('repeat_shape_and_finiteness', repeated, actual)):
                if reason := emission_semantics(val, ref):
                    report['rejected_semantics'].append(dict(check=label, reason=reason))
            node_count = len(graph.graph.nodes)
            use_declared_fp32 = bool(declared_fp32_agreement or any(m.kind in ('gated_delta', 'mixer') for m in refs))
            report['source_comparison'] = _source_agreement(actual, expected, node_count, use_declared_fp32)
            report['same_computation_repeat'] = emission_agreement(repeated, actual, node_count)
            report['semantic_review_required'] = not (report['source_comparison']['ok'] and report['same_computation_repeat']['ok'])
            report['ok'] = not report['rejected_semantics'] and not report['semantic_review_required']
    except Exception as error:
        report.update(ok=False, error=f'{type(error).__name__}: {error}')
        report['rejected_semantics'].append(dict(check='execution', reason=report['error']))
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    if not report['ok']:
        raise ValueError('emitted forward semantic check failed: ' + json.dumps(report))
    return report

def _has_sym_dim(tensor):
    return any(isinstance(d, torch.SymInt) and d.node.expr.free_symbols for d in tensor.shape)

def bind_position_ranges(graph, positions):
    from infergen.compiler.region import RANGE, range_arguments
    tokens = next(n for n in graph.graph.nodes if n.op == 'placeholder' and n is not positions)
    if not isinstance(value := tokens.meta.get('val'), torch.Tensor) or value.ndim != 1:
        return
    positions.meta['val'], tok_len = value.new_empty(value.shape, dtype=torch.int64), str(value.shape[0])
    for node in list(graph.graph.nodes):
        if str(node.target) == 'aten.slice.Tensor' and len(node.args) >= 4:
            table, axis, start, end = node.args[:4]
            tval = table.meta.get('val') if isinstance(table, Node) else None
            extent = end.meta.get('val') if isinstance(end, Node) else end
            if (isinstance(tval, torch.Tensor) and isinstance(node.meta.get('val'), torch.Tensor)
                    and type(axis) is int and start in (None, 0) and (node.args[4] if len(node.args) > 4 else 1) == 1
                    and not _has_sym_dim(tval) and str(extent) == tok_len):
                with graph.graph.inserting_before(node):
                    rep = graph.graph.call_function(torch.ops.aten.index_select.default, (table, axis, positions))
                    rep.meta = node.meta.copy()
                node.replace_all_uses_with(rep)
    for node in list(graph.graph.nodes):
        output = node.meta.get('val')
        if str(node.target) not in RANGE or not isinstance(output, torch.Tensor) or output.ndim != 1 or str(output.shape[0]) != tok_len:
            continue
        start, _, step = range_arguments(node)
        if type(start) is not int or type(step) is not int:
            continue
        with graph.graph.inserting_before(node):
            result = positions
            for cond, op, args, kw, val in ((step != 1, torch.ops.aten.mul.Scalar, (step,), {}, positions.meta['val']),
                                            (bool(start), torch.ops.aten.add.Scalar, (start,), {}, positions.meta['val']),
                                            (output.dtype != torch.int64, torch.ops.aten._to_copy.default, (), {'dtype': output.dtype}, output)):
                if cond:
                    result = graph.graph.call_function(op, (result, *args), kw)
                    result.meta['val'] = val
        node.replace_all_uses_with(result)
    graph.graph.eliminate_dead_code()

def check_bound_positions(graph):
    from infergen.compiler.region import RANGE
    graph.graph.eliminate_dead_code()
    for node in graph.graph.nodes:
        if str(node.target) in RANGE and isinstance(val := node.meta.get('val'), torch.Tensor) and _has_sym_dim(val):
            raise ValueError(f'unbound residual position range: {node.name}; no request-position mapping')

class PaddingPositionMath(nn.Module):
    def __init__(self, padding_idx):
        super().__init__()
        self.padding_idx = padding_idx
    def forward(self, tokens):
        mask = tokens.unsqueeze(0).ne(self.padding_idx).int()
        return ((torch.cumsum(mask, dim=1).type_as(mask) + 0) * mask).long() + self.padding_idx

@lru_cache(maxsize=64)
def _cached_padding_position_sig(padding_idx, max_dim):
    ref = export_forward(PaddingPositionMath(padding_idx), (torch.zeros(8, dtype=torch.long),),
                         dynamic_shapes=({0: torch.export.Dim('tokens', min=3, max=max_dim)},), strict=False).module()
    return _signature(next(n for n in ref.graph.nodes if n.op == 'output').args[0][0],
                      {n: 'tokens' for n in ref.graph.nodes if n.op == 'placeholder'})

def padding_positions(graph, indices, max_length):
    if indices.meta['val'].ndim != 2 or indices.meta['val'].dtype != torch.int64:
        return None
    evaluate = coordinate_graph(graph, (indices,), token_values=True)
    if not any(str(n.target) == 'aten.cumsum.default' for n in evaluate.graph.nodes):
        return None
    candidates = {n.args[1] for n in evaluate.graph.nodes if str(n.target) == 'aten.ne.Scalar' and type(n.args[1]) is int}
    actual, max_dim = _signature(indices, {n: 'tokens' for n in graph.graph.nodes if n.op == 'placeholder'}), max(9, max_length)
    return next((idx for idx in candidates if idx >= 0 and actual == _cached_padding_position_sig(idx, max_dim)), None)
