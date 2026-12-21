import contextlib, copy, ctypes, functools, hashlib, json, math, operator, weakref
from collections import OrderedDict
from functools import reduce
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.fx import Node
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.nn import functional as F

from infergen.compiler.capture.contract import export_forward
from infergen.compiler.capture.feature_bridge import validate_purity
from infergen.compiler.capture.functionalize import _is_noop_cast, fx_functionalize

_UNCACHEABLE, _REFERENCE_CACHE, _REFERENCE_CACHE_MAX = object(), OrderedDict(), 4096
_SKIP_MODULE_ATTRS = frozenset({
    '_parameters', '_buffers', '_modules', '_non_persistent_buffers_set', '_backward_hooks',
    '_backward_pre_hooks', '_forward_hooks', '_forward_hooks_with_kwargs', '_forward_hooks_always_called',
    '_forward_pre_hooks', '_forward_pre_hooks_with_kwargs', '_state_dict_hooks', '_state_dict_pre_hooks',
    '_load_state_dict_pre_hooks', '_load_state_dict_post_hooks', '_is_full_backward_hook',
    '_compiled_call_impl', '_version', 'call_super_init', 'dump_patches', 'T_destination',
})
_SAFE_FN_MODULES = ('torch.nn.functional', 'torch._C._nn', 'operator', 'math', 'infergen.acceleration.')
_SCALAR_ATTR_TYPES = (bool, int, str, bytes, torch.dtype, torch.layout, torch.memory_format)

def _canon_float(value):
    return ('float', math.isnan(value), math.copysign(1.0, value), 0.0 if math.isnan(value) else value)

def _tensor_meta(t):
    return (tuple(t.shape), t.dtype, t.device.type, t.layout)

def _canon_small_tensor(t, *, hash_large=False):
    if t.is_meta:
        return _UNCACHEABLE
    if t.numel() > 16:
        if not hash_large:
            return _UNCACHEABLE
        flat = t.detach().cpu().reshape(-1).contiguous()
        nbytes = flat.numel() * flat.element_size()
        raw = (ctypes.c_ubyte * nbytes).from_address(flat.data_ptr()) if nbytes else b''
        return ('tensor_sha256', *_tensor_meta(t), hashlib.sha256(raw).digest())
    flat = tuple(_canon_float(float(x)) if t.is_floating_point() else x for x in t.detach().cpu().flatten().tolist())
    return ('tensor', *_tensor_meta(t), flat)

def _canon_container(val, fn):
    if isinstance(val, dict):
        out = [(fn(k), fn(v)) for k, v in sorted(val.items(), key=lambda kv: repr(kv[0]))]
        return _UNCACHEABLE if any(ck is _UNCACHEABLE or cv is _UNCACHEABLE for ck, cv in out) else ('dict', tuple(out))
    out = [fn(item) for item in val]
    return _UNCACHEABLE if any(c is _UNCACHEABLE for c in out) else (type(val).__qualname__, frozenset(out) if isinstance(val, (set, frozenset)) else tuple(out))

def _canon_dynamics(obj, dim_ids):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, torch.export.dynamic_shapes._Dim):
        return ('dim', dim_ids.setdefault(id(obj), len(dim_ids)), getattr(obj, 'min', None), getattr(obj, 'max', None))
    return _canon_container(obj, lambda x: _canon_dynamics(x, dim_ids)) if isinstance(obj, (tuple, list, dict)) else _UNCACHEABLE

def _canon_module_parts(module, *, structural=False, skip_buffers=(), compare_buffer_values=True, hash_large_buffers=False):
    sub_ids, param_ids, buf_ids, submodules = {}, {}, {}, list(module.named_modules())
    for path, sub in submodules:
        cls = type(sub)
        mod_name, qual = getattr(cls, '__module__', '') or '', getattr(cls, '__qualname__', '') or ''
        if ('<locals>' in qual or getattr(sub, '_forward_hooks', None) or getattr(sub, '_forward_pre_hooks', None)
                or (structural and 'forward' in sub.__dict__)
                or (not structural and not mod_name.startswith(('torch.nn.', 'infergen.acceleration.')))):
            return None
        sub_ids[id(sub)] = path

    def canon_attr(val, depth=0):
        if structural and depth > 6:
            return _UNCACHEABLE
        if val is None or isinstance(val, _SCALAR_ATTR_TYPES):
            return (type(val).__qualname__, val)
        if isinstance(val, float):
            return _canon_float(val)
        if isinstance(val, torch.device):
            return ('device', val.type, val.index)
        if isinstance(val, nn.Parameter):
            return ('param', param_ids.setdefault(id(val), len(param_ids)), *_tensor_meta(val))
        if isinstance(val, torch.Tensor):
            return ('tensor_meta', buf_ids.setdefault(id(val), len(buf_ids)), *_tensor_meta(val)) if structural and not compare_buffer_values else _canon_small_tensor(val, hash_large=hash_large_buffers)
        if isinstance(val, nn.Module):
            return ('mod_ref', ref) if (ref := sub_ids.get(id(val))) is not None else _UNCACHEABLE
        if isinstance(val, (tuple, list, set, frozenset, dict)):
            return _canon_container(val, lambda x: canon_attr(x, depth + 1))
        if isinstance(val, functools.partial):
            fc, ac, kc = canon_attr(val.func, depth + 1), canon_attr(val.args, depth + 1), canon_attr(val.keywords, depth + 1)
            return _UNCACHEABLE if _UNCACHEABLE in (fc, ac, kc) else ('partial', fc, ac, kc)
        if callable(val):
            fm, fq = getattr(val, '__module__', '') or '', getattr(val, '__qualname__', '') or ''
            return ('fn', fm, fq) if fq and '<locals>' not in fq and any(fm == m or fm.startswith(m) for m in _SAFE_FN_MODULES) else _UNCACHEABLE
        if structural and callable(getattr(val, 'to_dict', None)):
            try:
                cd = canon_attr(val.to_dict(), depth + 1)
            except Exception:
                return _UNCACHEABLE
            return _UNCACHEABLE if cd is _UNCACHEABLE else ('cfg', type(val).__module__, type(val).__qualname__, cd)
        return _UNCACHEABLE

    mod_desc, skip_set, bufs_desc = [], set(skip_buffers), []
    for path, sub in submodules:
        cls, attrs = type(sub), []
        for k, v in sorted(sub.__dict__.items()):
            if k in _SKIP_MODULE_ATTRS or (structural and k == 'layer_idx' and type(v) is int):
                continue
            if (cv := canon_attr(v)) is _UNCACHEABLE:
                return None
            attrs.append((k, cv))
        mod_desc.append((path, cls.__module__, cls.__qualname__, *((weakref.ref(cls), getattr(cls.forward, '__code__', None)) if structural else ()), bool(sub.training), tuple(attrs)))
    params_desc = tuple((n, None) if p is None else (n, param_ids.setdefault(id(p), len(param_ids)), *_tensor_meta(p), bool(p.requires_grad))
                        for n, p in module.named_parameters(remove_duplicate=False))
    for n, b in module.named_buffers(remove_duplicate=False):
        if b is None:
            bufs_desc.append((n, None))
        elif n in skip_set or not compare_buffer_values:
            bufs_desc.append((n, buf_ids.setdefault(id(b), len(buf_ids)), *_tensor_meta(b)))
        elif (cb := _canon_small_tensor(b, hash_large=hash_large_buffers)) is _UNCACHEABLE:
            return None
        else:
            bufs_desc.append((n, buf_ids.setdefault(id(b), len(buf_ids)), cb))
    return tuple(mod_desc), params_desc, tuple(bufs_desc), canon_attr, (torch.get_default_dtype(), torch.get_float32_matmul_precision(), torch.is_autocast_enabled())

def _reference_cache_key(module, inputs, dynamics, sparse, all_outputs, names, functionalize, concrete_shapes):
    if not isinstance(inputs, (tuple, list)) or (parts := _canon_module_parts(module)) is None:
        return None
    mod_desc, params_desc, bufs_desc, canon_attr, env = parts
    in_desc = []
    for item in inputs:
        if isinstance(item, torch.Tensor):
            vals = tuple(item.detach().cpu().flatten().tolist()) if not item.is_floating_point() and item.numel() <= 32 else None
            in_desc.append(('tensor', *_tensor_meta(item), vals))
        elif (ci := canon_attr(item)) is _UNCACHEABLE:
            return None
        else:
            in_desc.append(ci)
    if (dyn_desc := _canon_dynamics(dynamics, {})) is _UNCACHEABLE:
        return None
    return (mod_desc, params_desc, bufs_desc, tuple(in_desc), dyn_desc,
            bool(sparse), bool(all_outputs), tuple(names), bool(functionalize), bool(concrete_shapes), *env)

def structural_certify_key(module, *, extra=(), skip_buffers=(), compare_buffer_values=True, hash_large_buffers=False):
    parts = _canon_module_parts(module, structural=True, skip_buffers=skip_buffers, compare_buffer_values=compare_buffer_values, hash_large_buffers=hash_large_buffers)
    return None if parts is None else (parts[0], parts[1], parts[2], tuple(extra), *parts[4])

class _TrackedLayerIdx:
    """Non-int proxy for `layer_idx` recording branching/arithmetic/indexing while preserving identity slot lookup."""
    __slots__ = ('_raw', 'branched')
    def __init__(self, value):
        self._raw, self.branched = int(value), False
    def _mark(self):
        self.branched = True
        return self._raw
    __index__ = __int__ = _mark
    __bool__ = lambda self: bool(self._mark())
    __ne__ = lambda self, other: not self.__eq__(other)
    __hash__ = lambda self: hash(self._raw)
    __repr__ = lambda self: repr(self._mark())
    __str__ = lambda self: str(self._mark())
    __format__ = lambda self, spec: format(self._mark(), spec)
    def __eq__(self, other):
        return True if other is self else self._mark() == (other._mark() if isinstance(other, _TrackedLayerIdx) else other)

for _n in ('lt', 'le', 'gt', 'ge', 'add', 'sub', 'mul', 'mod', 'floordiv'):
    setattr(_TrackedLayerIdx, f'__{_n}__', lambda s, o, _op=getattr(operator, _n): _op(s._mark(), o._mark() if isinstance(o, _TrackedLayerIdx) else o))
for _n in ('add', 'sub', 'mul', 'mod', 'floordiv'):
    setattr(_TrackedLayerIdx, f'__r{_n}__', lambda s, o, _op=getattr(operator, _n): _op(o, s._mark()))
for _n in ('neg', 'pos', 'abs'):
    setattr(_TrackedLayerIdx, f'__{_n}__', lambda s, _op=getattr(operator, _n): _op(s._mark()))

@contextlib.contextmanager
def track_layer_idx(module):
    saved, trackers = [], []
    for sub in module.modules():
        if 'layer_idx' in sub.__dict__ and type(sub.__dict__['layer_idx']) is int:
            orig = sub.__dict__['layer_idx']
            sub.__dict__['layer_idx'] = tracked = _TrackedLayerIdx(orig)
            saved.append((sub, orig))
            trackers.append(tracked)
    try:
        yield trackers
    finally:
        for sub, orig in saved:
            sub.__dict__['layer_idx'] = orig

def moe_candidate(module):
    from infergen.compiler.capture.contract import routed_moe_candidate
    return routed_moe_candidate(module)

def grouped_reference(input, weight, offs):
    rows = torch.arange(input.shape[0], device=input.device)
    ids = (rows[:, None] >= offs[None, :]).sum(-1).clamp_max(weight.shape[0] - 1)
    return torch.bmm(input.unsqueeze(1), weight[ids]).squeeze(1).masked_fill((rows >= offs[-1])[:, None], 0)

def shallow_module_copy(module, *, detach_params=False):
    """Clone a module's Python hierarchy without copying parameter/buffer tensor storages."""
    memo = {}
    for sub in module.modules():
        for v in sub._parameters.values():
            if v is not None:
                memo[id(v)] = nn.Parameter(v.detach(), requires_grad=False) if detach_params else v
        for v in sub._buffers.values():
            if v is not None:
                memo[id(v)] = v.detach() if detach_params else v
        for v in sub.__dict__.values():
            if isinstance(v, torch.Tensor) and id(v) not in memo:
                memo[id(v)] = v.detach() if detach_params else v
    return copy.deepcopy(module, memo)



def pure_moe_export(ep, source, *, functionalize=False, recompile=True):
    if functionalize or any(hasattr(m, 'kv_a_proj_with_mqa') for m in source.modules()):
        ep = ep.run_decompositions({})
    else:
        fx_functionalize(ep, recompile=False)
    for node in ep.graph.nodes:
        if node.target is torch.ops.aten.scatter_.value and str(node.args[0].target) in ('aten.amax.default', 'aten.new_full.default') and len(node.args[0].users) == 1:
            node.target = torch.ops.aten.scatter.value
    from infergen.compiler.capture.contract import normalize_segmented_mm
    from infergen.compiler.decomp import drop_empty_cat_operands
    from torch.fx.experimental.proxy_tensor import make_fx
    drop_empty_cat_operands(ep)
    if any(str(n.target) == 'transformers.grouped_mm_fallback.default' for n in ep.graph.nodes):
        modules = dict(source.named_modules())
        for node in list(ep.graph.nodes):
            if str(node.target) != 'transformers.grouped_mm_fallback.default' or not any(moe_candidate(modules[p]) for p, _ in node.meta.get('nn_module_stack', {}).values() if p in modules):
                continue
            inputs = (node.args[0], node.args[1], node.kwargs.get('offs', node.args[2] if len(node.args) > 2 else None))
            decomp = make_fx(grouped_reference, tracing_mode='fake')(*(a.meta['val'] for a in inputs))
            env = dict(zip((n for n in decomp.graph.nodes if n.op == 'placeholder'), inputs))
            with ep.graph.inserting_before(node):
                for part in decomp.graph.nodes:
                    if part.op == 'output':
                        node.replace_all_uses_with(env[part.args[0]])
                    elif part.op != 'placeholder':
                        env[part] = ep.graph.node_copy(part, lambda n: env[n])
                        env[part].meta['nn_module_stack'] = node.meta.get('nn_module_stack', {})
            ep.graph.erase_node(node)
    ep.graph.lint()
    if recompile:
        ep.graph_module.recompile()
    normalize_segmented_mm(ep)
    return ep

def _symint_sig(val, *, sparse=False):
    expr, syms = val.node.expr, val.node.expr.free_symbols
    if len(syms) > 1:
        raise ValueError('sparse attention has multiple symbolic dimensions' if sparse else f'unsupported symbolic shape: {expr}')
    return (str(expr) if sparse else int(expr)) if not syms else str(expr).replace(str(next(iter(syms))), 'T')

def sparse_signature(node, boundary, prefix=''):
    memo = {}
    def visit(value):
        if isinstance(value, Node):
            if value in memo:
                return memo[value]
            if value in boundary:
                result = boundary[value]
            elif str(value.target) in ('aten.to.dtype', 'aten.type_as.default') and value.args[0].meta['val'].dtype == value.meta['val'].dtype:
                return visit(value.args[0])
            elif isinstance(value.meta.get('val'), torch.SymInt):
                result = _symint_sig(value.meta['val'], sparse=True)
            elif value.op == 'get_attr':
                result = ('weight', str(value.target).removeprefix(prefix))
            else:
                result = (str(value.target), visit(value.args), visit(value.kwargs))
            memo[value] = hashlib.sha256(repr(result).encode()).hexdigest()
            return memo[value]
        return tuple(visit(v) for v in value) if isinstance(value, (tuple, list)) else tuple((k, visit(v)) for k, v in value.items()) if isinstance(value, dict) else value
    return visit(node)

def _sig_digest(value, digest_memo):
    if isinstance(value, tuple):
        if len(value) == 2 and value[0] == 'weight':
            return 'W'
        vid = id(value)
        if vid in digest_memo:
            return digest_memo[vid]
        parts = tuple(_sig_digest(item, digest_memo) for item in value)
        digest = hashlib.sha256(repr(parts).encode()).hexdigest()
        digest_memo[vid] = digest
        return digest
    return repr(value)


def _unwrap_identity_node(value, target, args):
    if target == 'aten.alias.default' or (target == 'aten.contiguous.default' and len(args) == 1) or _is_noop_cast(value):
        return args[0]
    if target == 'aten.slice.Tensor' and (len(args) < 5 or args[4] == 1):
        if args[2:4] == (0, 9223372036854775807):
            return args[0]
        if len(args) >= 4 and args[2] in (None, 0) and isinstance(args[1], int):
            shape = getattr(args[0].meta.get('val'), 'shape', None)
            end = args[3].meta.get('val') if isinstance(args[3], Node) else args[3]
            if shape and end is not None and str(end) == str(shape[args[1] % len(shape)]):
                return args[0]
    if target == 'aten.cat.default' and isinstance(args[0], (list, tuple)) and len(args[0]) == 1:
        return args[0][0]
    if target == 'aten.add.Tensor' and not value.kwargs and len(args) == 2 and type(args[1]) in (int, float) and args[1] == 0:
        return args[0]
    if value.target is operator.getitem and len(args) == 2 and isinstance(args[0], Node) and type(args[1]) is int:
        parent_target, parent_args = str(args[0].target), args[0].args
        dim = parent_args[2] if len(parent_args) > 2 else 0
        src = parent_args[0]
        shape = getattr(src.meta.get('val'), 'shape', None)
        if shape and isinstance(dim, int):
            axis_len = str(shape[dim % len(shape)])
            if parent_target == 'aten.split_with_sizes.default' and 0 <= args[1] < len(parent_args[1]) and str(parent_args[1][args[1]]) == axis_len:
                return src
            if parent_target == 'aten.tensor_split.indices' and args[1] == 0 and len(parent_args[1]) == 1 and str(parent_args[1][0]) == axis_len:
                return src
    return None


def signature(node, boundary, prefix=''):
    memo, digest_memo = {}, {}
    def _node_sig(value):
        if value in boundary:
            return boundary[value]
        target, args = str(value.target), value.args
        unwrapped = _unwrap_identity_node(value, target, args)
        if unwrapped is not None:
            return visit(unwrapped)
        if isinstance(value.meta.get('val'), torch.SymInt):
            return _symint_sig(value.meta['val'])
        if value.op == 'get_attr':
            name = str(value.target)
            if name.split('.')[-1].startswith('lifted_tensor_'):
                const = reduce(getattr, name.split('.'), value.graph.owning_module)
                if not isinstance(const, nn.Parameter) and const.ndim == 0:
                    return ('constant', str(const.dtype), const.item())
            if prefix and not name.startswith(prefix):
                local = [a for a in value.graph.owning_module.meta.get('parameter_aliases', {}).get(name, ()) if a.startswith(prefix)]
                if len(local) == 1:
                    name = local[0]
            return ('weight', name.removeprefix(prefix))
        if target == 'aten.type_as.default' and all(getattr(args[0].meta['val'], a) == getattr(value.meta['val'], a) for a in ('device', 'layout')):
            target, args = 'aten.to.dtype', (args[0], value.meta['val'].dtype)
        if target == 'aten.softmax.int' and isinstance(args[1], int) and args[0].meta['val'].ndim:
            args = (args[0], args[1] % args[0].meta['val'].ndim, *args[2:])
        if target in ('aten.view.default', 'aten._unsafe_view.default', 'aten.reshape.default'):
            target, args = 'aten.reshape.default', (args[0], tuple(value.meta['val'].shape))
        if target == 'aten.arange.start' and type(args[0]) is int and args[0] == 0:
            target, args = 'aten.arange.default', args[1:]
        if target == 'aten.square.default':
            target, args = 'aten.pow.Tensor_Scalar', (args[0], 2)
        if target == 'aten.pow.Tensor_Scalar' and args[1] == -0.5:
            return ('aten.rsqrt.default', (visit(args[0]),), ())
        visited_args = visit(args)
        operands = (tuple(sorted(visited_args, key=lambda item: _sig_digest(item, digest_memo)))
                    if target == 'aten.mul.Tensor' and not value.kwargs else visited_args)
        options = ({**value.kwargs, 'scale': w ** -0.5}
                   if target == 'aten.scaled_dot_product_attention.default' and value.kwargs.get('scale') is None and type(w := args[0].meta['val'].shape[-1]) is int
                   else value.kwargs)
        return (target, operands, visit(options))
    def visit(value):
        if isinstance(value, torch.SymInt):
            return _symint_sig(value)
        if isinstance(value, Node):
            return memo[value] if value in memo else memo.setdefault(value, _node_sig(value))
        return tuple(visit(x) for x in value) if isinstance(value, (list, tuple)) else tuple((k, visit(v)) for k, v in value.items()) if isinstance(value, dict) else value
    return visit(node)

def reference(module, inputs, dynamics, *, sparse=False, all_outputs=False,
              names=('x', 'cos', 'sin', 'mask'), functionalize=False, concrete_shapes=False):
    cache_key = _reference_cache_key(module, inputs, dynamics, sparse, all_outputs, names, functionalize, concrete_shapes)
    if cache_key is not None and cache_key in _REFERENCE_CACHE:
        _REFERENCE_CACHE.move_to_end(cache_key)
        return _REFERENCE_CACHE[cache_key]
    from infergen.compiler.capture.normalize import unconditional_zero_padding
    with torch.no_grad(), unconditional_zero_padding(module):
        ep = export_forward(module, inputs, dynamic_shapes=dynamics, strict=False, _preserve_moe=True,
                            **({'prefer_deferred_runtime_asserts_over_guards': True} if sparse else {}))
    graph = pure_moe_export(ep, module, functionalize=functionalize, recompile=False).module()
    for node in list(graph.graph.nodes):
        if concrete_shapes and str(node.target) in ('aten.view.default', 'aten.reshape.default'):
            node.args = (node.args[0], list(node.meta['val'].shape))
        if str(node.target) == 'aten._assert_tensor_metadata.default':
            graph.graph.erase_node(node)
        elif _is_noop_cast(node):
            node.replace_all_uses_with(node.args[0])
            graph.graph.erase_node(node)
    placeholders = [n for n in graph.graph.nodes if n.op == 'placeholder']
    results = next(n for n in graph.graph.nodes if n.op == 'output').args[0]
    sig = (tuple(signature(n, dict(zip(placeholders, names))) for n in results) if all_outputs
           else sparse_signature(results[0], dict(zip(placeholders, names)), 'attention.') if sparse
           else signature(results[0], dict(zip(placeholders, ('x', 'cos', 'sin', 'mask')))))
    if cache_key is not None:
        _REFERENCE_CACHE[cache_key] = sig
        if len(_REFERENCE_CACHE) > _REFERENCE_CACHE_MAX:
            _REFERENCE_CACHE.popitem(last=False)
    return sig

def rename_boundary(value, old, new):
    return tuple(rename_boundary(v, old, new) for v in value) if isinstance(value, tuple) else (new if value == old else value)

@contextlib.contextmanager
def _finite_shape_proofs():
    original = ShapeEnv._maybe_evaluate_static
    def evaluate(env, expr, *args, **kwargs):
        answer, symbols = original(env, expr, *args, **kwargs), getattr(expr, 'free_symbols', ())
        if answer is None and len(symbols) == 1 and (sym := next(iter(symbols))) in env.var_to_sources:
            bounds = env.var_to_range.get(sym)
            if bounds is not None and bounds.lower.is_Integer and bounds.upper.is_Integer and 0 <= int(bounds.upper) - int(bounds.lower) <= 255:
                values = {expr.subs(sym, v) for v in range(int(bounds.lower), int(bounds.upper) + 1)}
                if len(values) == 1 and not (result := values.pop()).free_symbols:
                    return result
        return answer
    evaluate.cache_clear = original.cache_clear
    with patch.object(ShapeEnv, '_maybe_evaluate_static', evaluate):
        yield

def _graph_tensor(graph, target):
    return graph.get_parameter(target) if target in dict(graph.named_parameters(remove_duplicate=False)) else graph.get_buffer(target)

class RegionSnapshot(nn.Module):
    def __init__(self, exports, axes, certificates=None):
        super().__init__()
        self.axes = axes
        self.certificates = certificates if certificates is not None else getattr(exports[0], '_region_certificates', [])
        self.graphs = nn.ModuleList([ep.module() for ep in exports])
        self.bindings, self._alias_to_target, self._targets = {}, {}, {}
        for index, ep in enumerate(exports):
            for spec in ep.graph_signature.input_specs:
                if spec.kind.name in ('PARAMETER', 'BUFFER'):
                    alias = self.bindings.setdefault(spec.target, f'weight_{len(self.bindings)}')
                    self._alias_to_target[alias] = spec.target
                    self._targets.setdefault(spec.target, []).append(index)
        self.reset()
        self.training = False
    def __getattr__(self, name):
        if (target := self.__dict__.get('_alias_to_target', {}).get(name)) is not None:
            return _graph_tensor(self.graphs[self._targets[target][0]], target)
        return super().__getattr__(name)
    def train(self, mode=True):
        if mode:
            raise ValueError('structured regions require eval mode')
        self.training = False
        return self
    def reset(self):
        self._state = None
    @property
    def state(self):
        return copy.deepcopy(self._state)
    @torch.no_grad()
    def execute(self, *inputs, accelerate=False):
        if self.training:
            raise ValueError('structured regions require eval mode')
        singleton = bool(self.axes) and all(inputs[i].shape[a] == 1 for i, a in self.axes)
        return self.graphs[0 if len(self.graphs) == 1 or singleton else 1](*inputs)
    @torch.no_grad()
    def align(self, *inputs):
        saved = tuple(v.detach().clone() for v in inputs)
        output = self.execute(*saved)
        self._state = (saved, output.detach().clone())
        return output
    step = align
    forward = execute
    @torch.no_grad()
    def load_weights(self, weights):
        pending = []
        for name, value in weights:
            if name not in self.bindings:
                raise ValueError('unknown region weight: ' + name)
            for index in self._targets[name]:
                target = _graph_tensor(self.graphs[index], name)
                if target.shape != value.shape:
                    raise ValueError('region weight shape differs: ' + name)
                pending.append((index, name, target, value.to(device=target.device, dtype=target.dtype)))
        for index, name, target, value in pending:
            graph = self.graphs[index]
            owner_path, _, leaf = name.rpartition('.')
            owner = graph.get_submodule(owner_path) if owner_path else graph
            if isinstance(target, nn.Parameter):
                owner.register_parameter(leaf, nn.Parameter(value.clone(), requires_grad=target.requires_grad))
            else:
                owner.register_buffer(leaf, value.clone(), persistent=(leaf not in owner._non_persistent_buffers_set))
        self.reset()
        return set(self.bindings)
    def describe(self):
        return dict(kind='structured_region', mode='full_recompute', incremental=False, acceleration=False,
                    boundary='explicit complete-input align', state='last aligned complete inputs and outputs',
                    history_contraction=False, expert_certificates=self.certificates)

def _compile(source, examples, dynamic_shapes):
    if any(m.training for m in source.modules()):
        raise ValueError('structured region capture requires eval mode')
    if (not isinstance(examples, tuple) or not examples or not all(isinstance(v, torch.Tensor) for v in examples)
            or not isinstance(dynamic_shapes, (tuple, list)) or len(dynamic_shapes) != len(examples)):
        raise ValueError('expected tensor examples and one explicit shape dictionary per input')
    axes, dimensions = [], []
    for index, (value, shape) in enumerate(zip(examples, dynamic_shapes)):
        if not isinstance(shape, dict):
            raise ValueError('explicit shape dictionaries are required')
        for axis, dim in shape.items():
            if type(axis) is not int or not 0 <= axis < value.ndim or type(dim) is not torch.export.Dim:
                raise ValueError('dynamic axes require direct Dim extents')
            axes.append((index, axis))
            dimensions.append(dim)
    if not dimensions or len(set(dimensions)) != 1:
        raise ValueError('structured regions require one shared direct dynamic extent')
    dim = dimensions[0]
    if dim.min < 1 or any(examples[i].shape[a] < max(2, dim.min) for i, a in axes):
        raise ValueError('capture requires a nonempty extent domain and an example of at least two rows')
    exports, certificates, source = [], [], shallow_module_copy(source)
    def capture(*args, **kwargs):
        return export_forward(source, *args, **kwargs)
    with torch.no_grad(), _finite_shape_proofs():
        if dim.min <= 1:
            exports.append(capture(tuple(v[tuple(slice(0, 1) if (i, a) in axes else slice(None) for a in range(v.ndim))].clone()
                                         for i, v in enumerate(examples)), strict=False))
        many = None if dim.max == 2 else torch.export.Dim(dim.__name__, min=max(2, dim.min), max=dim.max)
        exports.append(capture(examples, strict=False, **({} if many is None else {'dynamic_shapes': tuple({a: many for a in s} for s in dynamic_shapes)})))
    for ep in exports:
        validate_purity(ep)
        ep._region_certificates = certificates
    return exports, axes if dim.min <= 1 else []

def synthesize_region(module, examples, *, dynamic_shapes):
    return RegionSnapshot(*_compile(module, examples, dynamic_shapes))

def emit_region(directory, source, examples, *, dynamic_shapes):
    exports, axes = _compile(source, examples, dynamic_shapes)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = [f'region-{i}.pt2' for i in range(len(exports))]
    for name, ep in zip(files, exports):
        torch.export.save(ep, directory / name)
    path = directory / 'structured_region.py'
    path.write_text('from pathlib import Path\nimport torch\n'
                    'from infergen.acceleration.structured_region import RegionSnapshot\n'
                    'import infergen.compiler.capture.contract as _capture_contract  # Register the torch MoE math before loading.\n\n'
                    'class StructuredRegion(RegionSnapshot):\n    def __init__(self):\n'
                    f'        super().__init__([torch.export.load(Path(__file__).parent / name) for name in {files!r}], {axes!r}, {getattr(exports[0], "_region_certificates", [])!r})\n')
    (directory / 'region.json').write_text(json.dumps(dict(RegionSnapshot(exports, axes).describe(), files=files), indent=2) + '\n')
    return path
