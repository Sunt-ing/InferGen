"""Capture contract, FX graph normalization passes, and purity validation."""
import contextlib, inspect, operator, re, sys, textwrap
import torch
from torch import nn
from torch.backends import opt_einsum
from torch.fx import GraphModule, Node
from torch.fx.experimental import _config
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError
from torch._dynamo.exc import UserError, UserErrorType
from infergen.compiler.analysis.index_domains import _safe_op_cache, extent_expression
from infergen.compiler.analysis.ops import (
    AXIS_SOFTMAX, PARTITION, SCALARS, SYMBOLIC_SCALARS, map_tree, projection_selection, schema_args,
)

try:
    from torch.utils._sympy.functions import Min as SymbolicMin
except ImportError:  # pragma: no cover - older torch keeps only sympy's
    import sympy
    SymbolicMin = sympy.Min

try:
    from torch._higher_order_ops.wrap import wrap_with_set_grad_enabled as _WRAP_SET_GRAD
except ImportError:  # pragma: no cover - older torch has no such higher-order op
    _WRAP_SET_GRAD = None

_FLOAT_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
_LAYOUT_HOPS = frozenset(
    'aten.to.dtype aten.to.dtype_layout aten._to_copy.default aten.alias.default aten.contiguous.default '
    'aten.reshape.default aten.view.default aten.squeeze.default aten.unsqueeze.default '
    'aten.expand.default aten.broadcast_to.default'.split())
_MASK_NOT = ('aten.bitwise_not.default', 'aten.logical_not.default')
_MASK_AND = ('aten.bitwise_and.default', 'aten.logical_and.default')
_MASK_OPS = _MASK_NOT + _MASK_AND + ('aten.bitwise_or.default', 'aten.logical_or.default', 'aten.masked_fill.Scalar')
_SPLIT_PATTERN = re.compile(r'(\w+)\.chunk\((?!\d+\))([^,()]+), dim=(-?\d+)\)')
_STREAM_SPLITS = []
TIME_AXIS_LAW = {
    'library-time-loop': 'the forward pins the time axis at the capture length: it steps over the length in Python, so Dynamo unrolls the loop at the capture length',
    'length-branch': 'the forward pins the time axis at the capture length: it branches in Python on a length-derived value (a padded length or a length cap), so its guards hold at one length only',
    'growing-axis-selection': 'the forward selects across the growing axis (a prefix top-k or a length-dependent reduction), which no incremental plan with bounded state can express',
}
SPECIALIZED_TIME, GUARDED_TIME = 'specialized it to be a constant', 'Not all values of time'
_EMITTED_FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
_GUARD_CLAUSE = re.compile(r'satisfy the generated guard (.+?)(?:Specializations|\n|$)', re.S)
_RANGE_CLAUSE = re.compile(r'in the specified range (.+?) satisfy', re.S)
_SUGGESTED_FIX = re.compile(r'Suggested fixes:\s*\n\s*([^\n]+)')
_PASSTHROUGH = frozenset('aten::type_as aten::to aten::detach aten::alias aten::contiguous aten::lift_fresh aten::_unsafe_view'.split())
_VIEW_CONTAINERS = frozenset(
    'aten::meshgrid aten::meshgrid.indexing aten::broadcast_tensors aten::unsafe_split '
    'aten::unsafe_split_with_sizes aten::unsafe_split.Tensor aten::unsafe_split_with_sizes.default'.split())
_DEFER_FINALIZE_STACK = []

@contextlib.contextmanager
def _defer_finalize():
    state = [False, False]
    _DEFER_FINALIZE_STACK.append(state)
    try:
        yield state
    finally:
        _DEFER_FINALIZE_STACK.pop()

@contextlib.contextmanager
def _no_fx_stack_traces():
    cfg = getattr(torch.fx, 'config', None)
    if cfg is None or not hasattr(cfg, 'do_not_emit_stack_traces'):
        yield
        return
    prev = cfg.do_not_emit_stack_traces
    cfg.do_not_emit_stack_traces = True
    try:
        yield
    finally:
        cfg.do_not_emit_stack_traces = prev

@contextlib.contextmanager
def _noop_nested_no_grad():
    orig_enter, orig_exit = torch.no_grad.__enter__, torch.no_grad.__exit__
    def _enter(self):
        self.prev = torch.is_grad_enabled()
        if self.prev:
            torch.set_grad_enabled(False)
    def _exit(self, exc_type, exc_value, traceback):
        if self.prev:
            torch.set_grad_enabled(True)
    torch.no_grad.__enter__, torch.no_grad.__exit__ = _enter, _exit
    try:
        yield
    finally:
        torch.no_grad.__enter__, torch.no_grad.__exit__ = orig_enter, orig_exit

def _param3(module, attr):
    val = getattr(module, attr, None)
    return val if isinstance(val, nn.Parameter) and val.ndim == 3 else None

def candidate(module):
    packed, down = _param3(module, 'gate_up_proj'), _param3(module, 'down_proj')
    if (packed is not None and down is not None and packed.shape[1] % 2 == 0
            and down.shape == (packed.shape[0], packed.shape[2], packed.shape[1] // 2)
            and not any(getattr(module, f, False) for f in ('is_transposed', 'has_bias', 'has_post_expert_norm'))):
        return 'routed_expert_bank'
    gate, up = _param3(module, 'gate_proj'), getattr(module, 'up_proj', None)
    if (gate is not None and isinstance(up, nn.Parameter) and up.shape == gate.shape
            and down is not None and down.shape == (gate.shape[0], gate.shape[2], gate.shape[1])):
        return 'weighted_shared_expert_bank'
    return None

def split_router_candidate(module):
    routed, shared = getattr(module, 'experts', None), getattr(module, 'shared_experts', None)
    w = getattr(getattr(module, 'gate', None), 'weight', None)
    return (candidate(routed) == 'routed_expert_bank' and candidate(shared) == 'weighted_shared_expert_bank'
            and isinstance(w, nn.Parameter) and w.ndim == 2
            and w.shape == (routed.gate_up_proj.shape[0] + shared.gate_proj.shape[0], routed.gate_up_proj.shape[2]))

def routed_moe_candidate(module):
    if split_router_candidate(module): return False
    exp = getattr(module, 'experts', None)
    has_exp = isinstance(getattr(exp, 'gate_up_proj', None), nn.Parameter) or _param3(exp, 'up_proj') is not None
    return has_exp and any(
        hasattr(g, 'weight') or type(getattr(g, 'wg', None)) is nn.Linear or type(getattr(g, 'gate', None)) is nn.Linear
        for name in ('gate', 'router') if (g := getattr(module, name, None)) is not None)

@torch.library.custom_op('infergen::segmented_mm', mutates_args=())
def segmented_mm(input: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    output, start = torch.zeros(input.size(0), weight.size(2), device=input.device, dtype=input.dtype), 0
    for i, end in enumerate(offs.tolist()):
        if start != end:
            torch.mm(input[start:end], weight[i], out=output[start:end])
            start = end
    return output

@segmented_mm.register_fake
def _fake(input, weight, offs):
    torch._check(input.dim() == 2 and weight.dim() == 3 and offs.dim() == 1
                 and offs.size(0) == weight.size(0) and input.size(1) == weight.size(1)
                 and offs.dtype in (torch.int32, torch.int64))
    return input.new_empty((input.size(0), weight.size(2)))

OP = torch.ops.infergen.segmented_mm.default

def normalize_segmented_mm(exported, source=None):
    changed = []
    if source is not None and (moe_paths := {p for p, m in source.named_modules() if routed_moe_candidate(m)}):
        for node in exported.graph.nodes:
            if any(p in moe_paths for p, _ in node.meta.get('nn_module_stack', {}).values()):
                node.meta['infergen_moe_reference'] = True
    for node in exported.graph.nodes:
        schema = getattr(node.target, '_schema', None)
        if (node.op != 'call_function' or schema is None
                or schema.name != 'transformers::grouped_mm_fallback' or node.meta.get('infergen_moe_reference')):
            continue
        if str(schema) != 'transformers::grouped_mm_fallback(Tensor input, Tensor weight, Tensor offs) -> Tensor':
            raise ValueError(f'Unsupported grouped_mm_fallback signature: {schema}')
        node.target, node.meta['infergen_kind'] = OP, 'segmented_mm'
        changed.append(node.name)
    if changed:
        if _DEFER_FINALIZE_STACK:
            _DEFER_FINALIZE_STACK[-1][0] = True
            _DEFER_FINALIZE_STACK[-1][1] = True
        else:
            exported.graph_module.recompile()
    return changed

@_safe_op_cache()
def _nondet(target):
    return any('nondeterministic' in str(tag) for tag in getattr(target, 'tags', ()))

def _finalize(program, changed=True, recompile=True, *, dce=True, lint=True):
    if changed:
        gm = getattr(program, 'graph_module', None)
        graph = (gm or program).graph
        if dce:
            graph.eliminate_dead_code()
        if _DEFER_FINALIZE_STACK:
            _DEFER_FINALIZE_STACK[-1][0] = True
            if recompile:
                _DEFER_FINALIZE_STACK[-1][1] = True
        else:
            if lint:
                graph.lint()
            target = gm if gm is not None else program
            if recompile and hasattr(target, 'recompile'):
                target.recompile()
    return changed

def _getitem_parts(node, require_call=False):
    if ((require_call and node.op != 'call_function') or node.target is not operator.getitem
            or len(node.args) != 2 or node.kwargs
            or not isinstance(node.args[0], Node) or type(node.args[1]) is not int):
        return None
    return node.args

def _captive(val, env, body):
    if isinstance(val, Node): return val.graph is body and val not in env
    if isinstance(val, (tuple, list, dict)):
        return any(_captive(x, env, body) for x in (val.values() if isinstance(val, dict) else val))
    return False

def eliminate_identity_dropout(exported):
    removed = []
    for node in list(exported.graph.nodes):
        if node.op == 'call_function' and node.target is torch.ops.aten.dropout.default:
            opts = schema_args(node)
            p, train = opts.get('p', 0.5), opts.get('train', True)
            if (type(p) in (int, float) and p == 0) or train is False:
                removed.append(f'{node.target} {node.args[1:]}')
                node.replace_all_uses_with(node.args[0])
                exported.graph.erase_node(node)
    return _finalize(exported, removed)

def eliminate_set_grad_hop(exported):
    removed, graph = [], exported.graph
    for node in list(graph.nodes):
        if (node.op != 'call_function' or node.target is not _WRAP_SET_GRAD or node.kwargs
                or len(node.args) < 2 or type(node.args[0]) is not bool
                or not isinstance(holder := node.args[1], Node) or holder.op != 'get_attr'
                or not isinstance(sub := getattr(exported.graph_module, holder.target, None), GraphModule)):
            continue
        body, operands = sub.graph, list(node.args[2:])
        placeholders = [n for n in body.nodes if n.op == 'placeholder']
        outputs = [n for n in body.nodes if n.op == 'output']
        if (len(placeholders) != len(operands) or len(outputs) != 1
                or not isinstance(results := outputs[0].args[0], (tuple, list)) or not results):
            continue
        projected = [u for u in node.users
                     if (p := _getitem_parts(u, True)) is not None and -len(results) <= p[1] < len(results)]
        if len(projected) != len(node.users): continue
        env, inserted = dict(zip(placeholders, operands)), []
        remap = lambda n: env.get(n, n)
        with graph.inserting_before(node):
            for inner in body.nodes:
                if inner.op in ('placeholder', 'output'): continue
                args, kwargs = map_tree(inner.args, remap), map_tree(inner.kwargs, remap)
                if inner.op != 'call_function' or _captive(args, env, body) or _captive(kwargs, env, body):
                    break
                copy = graph.call_function(inner.target, args, kwargs)
                copy.meta = dict(inner.meta)
                env[inner] = copy
                inserted.append(copy)
            else:
                entries = map_tree(results, remap)
                for user in projected:
                    user.replace_all_uses_with(entries[user.args[1] % len(results)])
                    graph.erase_node(user)
                graph.erase_node(node)
                if not holder.users: graph.erase_node(holder)
                removed.append(f'{node.target} -> {len(inserted)} nodes')
                continue
            for copy in reversed(inserted): graph.erase_node(copy)
    return _finalize(exported, removed)

def eliminate_metadata_asserts(exported):
    removed = []
    for node in list(exported.graph.nodes):
        if node.op == 'call_function' and metadata_assert_proven(node):
            src = schema_args(node).get('a')
            val = src.meta.get('val') if isinstance(src, Node) else None
            if (isinstance(val, torch.Tensor) and val.dtype == torch.bool
                    and sum(not isinstance(e, int) and bool(getattr(extent_expression(e), 'free_symbols', ()))
                            for e in val.shape) >= 2):
                removed.append(node.name)
                exported.graph.erase_node(node)
    return _finalize(exported, removed, recompile=False)

def _canonicalize_slice_defaults(exported):
    changed = []
    full = torch.iinfo(torch.int64).max
    for node in exported.graph.nodes:
        if node.op != 'call_function' or node.target is not torch.ops.aten.slice.Tensor:
            continue
        args, kw, mod = list(node.args), dict(node.kwargs), False
        if len(args) >= 3 and args[2] is None:
            args[2], mod = 0, True
        elif 'start' in kw and kw['start'] is None:
            kw['start'], mod = 0, True
        if len(args) >= 4 and args[3] is None:
            args[3], mod = full, True
        elif 'end' in kw and kw['end'] is None:
            kw['end'], mod = full, True
        if mod:
            node.args, node.kwargs = tuple(args), kw
            changed.append(node.name)
    return _finalize(exported, changed)

def _is_source_extremum_shift(shift, source):
    cur = shift
    for _ in range(6):
        if not isinstance(cur, Node):
            return False
        t = str(cur.target)
        if t in ('aten.detach.default', 'aten.alias.default', 'aten._to_copy.default',
                 'aten.to.dtype', 'aten.expand.default', 'aten.unsqueeze.default'):
            cur = cur.args[0]
        elif t == '<built-in function getitem>' and cur.args and isinstance(cur.args[0], Node):
            cur = cur.args[0]
        else:
            break
    if not isinstance(cur, Node) or str(cur.target) not in ('aten.amax.default', 'aten.max.dim', 'aten.amin.default', 'aten.min.dim'):
        return False
    base = cur.args[0] if cur.args else None
    while isinstance(base, Node) and str(base.target) in ('aten.detach.default', 'aten.alias.default'):
        base = base.args[0]
    src = source
    while isinstance(src, Node) and str(src.target) in ('aten.detach.default', 'aten.alias.default'):
        src = src.args[0]
    return base is src

def _eliminate_softmax_shift(exported):
    removed = []
    for node in list(exported.graph.nodes):
        if (node.op == 'call_function' and str(node.target) in AXIS_SOFTMAX
                and len(node.args) >= 2 and node.kwargs.get('dim') is None and type(node.args[1]) is int
                and isinstance(shifted := node.args[0], Node) and str(shifted.target) == 'aten.sub.Tensor'
                and not shifted.kwargs):
            source, shift = shifted.args[:2]
            out_val = node.meta.get('val')
            src_val = source.meta.get('val') if isinstance(source, Node) else None
            val = shift.meta.get('val') if isinstance(shift, Node) else None
            if (isinstance(out_val, torch.Tensor) and isinstance(src_val, torch.Tensor)
                    and isinstance(val, torch.Tensor) and tuple(src_val.shape) == tuple(out_val.shape)
                    and val.ndim <= out_val.ndim and val.dtype in _FLOAT_DTYPES):
                canon_dim = node.args[1] % out_val.ndim
                shift_dim = canon_dim - (out_val.ndim - val.ndim)
                if (shift_dim < 0 or val.shape[shift_dim] == 1) and _is_source_extremum_shift(shift, source):
                    removed.append(f'{node.target} {node.args[1:]} drops {shifted.name}')
                    node.args = (source, *node.args[1:])
    return _finalize(exported, removed)

def _layout_hop(node):
    seen = set()
    while isinstance(node, Node) and node.name not in seen:
        seen.add(node.name)
        if str(node.target) not in _LAYOUT_HOPS: return node
        node = node.args[0] if isinstance(node.args[0], Node) else None
    return None

def _inert_selection_mask(node, upper):
    if (node.op != 'call_function' or str(node.target) not in ('aten.scatter.value', 'aten.scatter_.value')
            or len(node.args) < 4 or node.kwargs):
        return None
    base, dim, index, value = node.args[:4]
    if not isinstance(base, Node) or type(dim) is not int or len(base.users) != 1: return None
    bt = str(base.target)
    if bt == 'aten.new_ones.default' and value is False: fill = False
    elif bt in ('aten.zeros_like.default', 'aten.new_zeros.default') and type(value) in (bool, int) and value in (True, 1): fill = True
    else: return None
    sel = _layout_hop(index)
    parts = _getitem_parts(sel) if sel is not None else None
    if parts is None or parts[1] != 1: return None
    c = parts[0]
    cschema = getattr(c.target, '_schema', None)
    if cschema is None or cschema.name != 'aten::topk' or len(c.args) < 2: return None
    axis = dim % base.meta['val'].ndim
    scores, sel_count, topk_dim = c.args[0], c.args[1], c.args[2] if len(c.args) > 2 else -1
    if not isinstance(scores, Node) or not isinstance(topk_dim, int) or topk_dim % scores.meta['val'].ndim != axis:
        return None
    kexpr = extent_expression(sel_count.meta.get('val') if isinstance(sel_count, Node) else sel_count)
    texpr = extent_expression(base.meta['val'].shape[axis])
    covers = kexpr == texpr or (
        isinstance(kexpr, SymbolicMin) and len(kexpr.args) == 2 and bool(upper)
        and any(ax == texpr and bool(cap.is_Integer) and int(cap) >= upper
                for cap, ax in (kexpr.args, tuple(reversed(kexpr.args)))))
    return fill if covers else None

def _constant_mask(graph, like, value):
    sizes = {}
    for cand in graph.nodes:
        if cand is like: break
        if isinstance(scalar := cand.meta.get('val'), torch.SymInt): sizes.setdefault(scalar.node.expr, cand)
    val = like.meta['val']
    size = [sizes.get(d.node.expr, d) if isinstance(d, torch.SymInt) else d for d in val.shape]
    with graph.inserting_before(like):
        node = graph.call_function(torch.ops.aten.full.default, args=(size, value), kwargs={'dtype': val.dtype})
    node.meta.update(like.meta)
    return node

def _fold_mask_constants(graph, fill):
    changed = True
    while changed:
        changed = False
        for node in list(graph.nodes):
            target, args, val = str(node.target), node.args, node.meta.get('val')
            if (not args or not isinstance(val, torch.Tensor) or target not in _MASK_OPS
                    or (target != 'aten.masked_fill.Scalar' and val.dtype is not torch.bool)):
                continue
            args = tuple(_layout_hop(a) or a if isinstance(a, Node) else a for a in args)
            replacement, value = None, None
            if target == 'aten.masked_fill.Scalar':
                if len(args) > 1 and fill.get(args[1]) is False: replacement = args[0]
            elif target in _MASK_NOT:
                if args[0] in fill: value = not fill[args[0]]
            elif args[0] in fill or args[1] in fill:
                known, other = (args[0], args[1]) if args[0] in fill else (args[1], args[0])
                both = target in _MASK_AND
                if other in fill: value = (fill[known] and fill[other]) if both else (fill[known] or fill[other])
                elif fill[known] is both: replacement = other
                else: value = not both
            if value is not None:
                replacement = _constant_mask(graph, node, value)
                fill[replacement] = value
            if replacement is not None:
                node.replace_all_uses_with(replacement)
                graph.erase_node(node)
                changed = True

def _flatten_inert_selections(exported):
    bounds = []
    for c in exported.range_constraints.values():
        if getattr(c.upper, 'is_number', False):
            try: bounds.append(int(c.upper))
            except (AttributeError, TypeError, ValueError): pass
    upper, removed, fill = max(bounds, default=None), [], {}
    for node in list(exported.graph.nodes):
        if (fill_value := _inert_selection_mask(node, upper)) is None: continue
        root = _layout_hop(node.args[2])
        const = _constant_mask(exported.graph, node, fill_value)
        fill[const] = fill_value
        node.replace_all_uses_with(const)
        exported.graph.erase_node(node)
        for check in list(exported.graph.nodes):
            if (metadata_assert_proven(check) and root is not None
                    and isinstance(c0 := check.args[0], Node) and (c0 is root or _layout_hop(c0) is root)):
                exported.graph.erase_node(check)
        removed.append(node.name)
    if removed: _fold_mask_constants(exported.graph, fill)
    return _finalize(exported, removed)

def _even_split(x, parts, dim):
    d = dim % x.dim()
    total = x.size(d)
    size = (total + parts - 1) // parts
    idx = [slice(None)] * x.dim()
    out = []
    for s in range(parts):
        start = s * size
        if isinstance(total, int) and start >= total:
            break
        out.append(x[tuple(idx[:d] + [slice(start, (s + 1) * size)] + idx[d + 1:])])
    return out

def respell_stream_splits(module):
    seen, respelled = set(), []
    for sub in getattr(module, 'modules', lambda: [])():
        cls = type(sub)
        if cls in seen or cls.__module__.split('.')[0] in ('torch', 'builtins') or (fwd := getattr(cls, 'forward', None)) is None:
            continue
        seen.add(cls)
        try: src = inspect.getsource(fwd)
        except (OSError, TypeError): continue
        rewritten, lib = _SPLIT_PATTERN.sub(r'_even_split(\1, \2, dim=\3)', src), sys.modules.get(cls.__module__)
        if rewritten == src or lib is None: continue
        lib._even_split = _even_split
        ns = dict(vars(lib))
        exec(compile(textwrap.dedent(rewritten), f'<{cls.__name__} respelt>', 'exec'), ns)
        _STREAM_SPLITS.append((cls, fwd))
        cls.forward = ns['forward']
        respelled.append(cls.__name__)
    return respelled

def restore_stream_splits():
    while _STREAM_SPLITS:
        cls, original = _STREAM_SPLITS.pop()
        cls.forward = original

def _recover_export(exc, args, kwargs):
    text = str(exc)
    if SPECIALIZED_TIME in text:
        from infergen.compiler.capture.loops import recurrence_snapshot
        captured, records = recurrence_snapshot(args[0] if args else kwargs.get('mod'))
        if captured is None: raise exc
        exported = torch.export.export(
            *((captured, *args[1:]) if args else args),
            **(kwargs if args else {**kwargs, 'mod': captured}))
        exported.graph_module.meta['recurrences'] = records
        return exported
    if 'law=length-branch' in (time_axis_specialization(exc) or ''):
        mod = args[0] if args else kwargs.get('module')
        if mod is None or not respell_stream_splits(mod): raise exc
        try: return torch.export.export(*args, **kwargs)
        finally:
            restore_stream_splits()
    if 'marked as skipped' in text and 'distributions' in text:
        import torch.distributions.distribution as _dist
        prev = _dist.Distribution._validate_args
        _dist.Distribution.set_default_validate_args(False)
        try: return torch.export.export(*args, **kwargs)
        finally: _dist.Distribution.set_default_validate_args(prev)
    raise exc

@contextlib.contextmanager
def _no_opt_einsum():
    prev = opt_einsum.enabled
    opt_einsum.enabled = False
    try:
        yield
    finally:
        opt_einsum.enabled = prev

def _is_constraint_violation(exc):
    return (isinstance(exc, ConstraintViolationError)
            or (isinstance(exc, UserError) and getattr(exc, 'error_type', None) == UserErrorType.CONSTRAINT_VIOLATION))

def _export_with_strict_fallback(args, kwargs, *, recover=False):
    strict = kwargs.get('strict')

    def _run(kw, *, no_traces):
        ctx = _no_fx_stack_traces() if no_traces else contextlib.nullcontext()
        try:
            with ctx, _noop_nested_no_grad():
                return torch.export.export(*args, **kw)
        except Exception as exc:
            if not recover:
                raise
            with _noop_nested_no_grad():
                return _recover_export(exc, args, kw)

    if strict is not None:
        return _run(kwargs, no_traces=True)
    base = {k: v for k, v in kwargs.items() if k != 'strict'}
    non_strict_kw = {**base, 'strict': False}
    try:
        with _no_fx_stack_traces(), _noop_nested_no_grad():
            return torch.export.export(*args, **non_strict_kw)
    except Exception as exc:
        if recover and _is_constraint_violation(exc):
            with _noop_nested_no_grad():
                return _recover_export(exc, args, non_strict_kw)
    return _run({**base, 'strict': True}, no_traces=False)


def export_forward(*args, **kwargs):
    preserve_moe = kwargs.pop('_preserve_moe', False)
    from infergen.compiler.analysis.index_domains import bounded_shape_proofs
    from infergen.compiler.capture.normalize import disabled_autocast_regions, integral_arange
    with (_config.patch(backed_size_oblivious=True), integral_arange(),
          disabled_autocast_regions(), bounded_shape_proofs(), _no_opt_einsum()):
        exported = _export_with_strict_fallback(args, kwargs, recover=True)
    with _defer_finalize() as state:
        eliminate_identity_dropout(exported)
        eliminate_set_grad_hop(exported)
        normalize_segmented_mm(exported, (args[0] if args else kwargs.get('mod')) if preserve_moe else None)
        for clean in (_canonicalize_slice_defaults, _eliminate_softmax_shift, eliminate_metadata_asserts, _flatten_inert_selections):
            clean(exported)
    if state[0]:
        exported.graph.lint()
        if state[1]:
            exported.graph_module.recompile()
    from infergen.compiler.capture.feature_bridge import cover_unbacked_sizes
    cover_unbacked_sizes(exported, _declared_time_upper(kwargs.get('dynamic_shapes'), args))
    return exported

def _declared_time_upper(dynamic_shapes, args):
    if isinstance(dynamic_shapes, (tuple, list)):
        for entry in dynamic_shapes:
            if isinstance(entry, dict):
                for dim in entry.values():
                    if isinstance(bound := getattr(dim, 'max', None), int): return bound
    inputs = args[1] if isinstance(args, (tuple, list)) and len(args) > 1 else ()
    shape = getattr(inputs[0], 'shape', ()) if isinstance(inputs, (tuple, list)) and inputs else ()
    return shape[0] if shape and isinstance(shape[0], int) else None

def time_axis_refusal(law, detail=None):
    sentence = f'{TIME_AXIS_LAW[law]}; law={law}'
    return f'{sentence}: {detail}' if detail else sentence

def time_axis_specialization(exc):
    msg = str(exc)
    if SPECIALIZED_TIME in msg:
        frame = next((f'{p.split(m)[-1]}:{ln} in {fn}'
                      for p, ln, fn in reversed(_EMITTED_FRAME.findall(msg))
                      for m in ('site-packages/', '/models/') if m in p), None)
        return time_axis_refusal('library-time-loop', frame)
    if GUARDED_TIME in msg:
        guard, span, fix = _GUARD_CLAUSE.search(msg), _RANGE_CLAUSE.search(msg), _SUGGESTED_FIX.search(msg)
        parts = []
        if guard:
            over = f' over {" ".join(span.group(1).split())}' if span else ''
            parts.append(f'guard {" ".join(guard.group(1).split()).rstrip(". ")}{over}')
        if fix: parts.append(f"Dynamo's own fix: {' '.join(fix.group(1).split())}")
        detail = '; '.join(parts)[:240] if parts else next(
            (ln.strip(' -')[:240] for ln in msg.splitlines()[1:] if ln.strip().startswith('- ')), None)
        return time_axis_refusal('length-branch', detail)
    return None

def time_axis_law_of(sentence):
    text = str(sentence)
    return next((law for law in TIME_AXIS_LAW if f'law={law}' in text), None)

def export_rejection(exc): return time_axis_specialization(exc) or str(exc)

def metadata_assert_proven(node):
    if node.target != torch.ops.aten._assert_tensor_metadata.default: return False
    opts = schema_args(node)
    src = opts.pop('a', None)
    val = src.meta.get('val') if isinstance(src, Node) else None
    if (not isinstance(val, torch.Tensor) or set(opts) - {'size', 'stride', 'dtype', 'device', 'layout'}
            or opts.get('size') is not None or opts.get('stride') is not None):
        return False
    return all(opts.get(k) is None or opts[k] == actual
               for k, actual in (('dtype', val.dtype), ('device', val.device), ('layout', val.layout)))

def static_partition_selection(node):
    parts = _getitem_parts(node, require_call=True)
    if parts is None or str(parts[0].target) not in PARTITION: return False
    vals = parts[0].meta.get('val')
    return (isinstance(vals, (tuple, list)) and bool(vals)
            and all(isinstance(p, torch.Tensor) for p in vals) and -len(vals) <= parts[1] < len(vals))

def _storage_source(node):
    schema = getattr(node.target, '_schema', None)
    if schema is None:
        if (parts := _getitem_parts(node)) is None: return None
        c = parts[0]
        cs = getattr(c.target, '_schema', None)
        if cs is None or not cs.returns: return None
        is_view = (cs.name in _VIEW_CONTAINERS or torch.Tag.maybe_aliasing_or_mutating in c.target.tags
                   or any(r.alias_info is not None and not r.alias_info.is_write for r in cs.returns))
        return _storage_source(c) if is_view else c
    if schema.name in _PASSTHROUGH:
        return node.args[0] if node.args and isinstance(node.args[0], Node) else None
    returned = schema.returns[0].alias_info if schema.returns else None
    if returned is None or returned.is_write: return None
    return next((node.args[i] if isinstance(node.args[i], Node) else None
                 for i, a in enumerate(schema.arguments)
                 if a.alias_info is not None and not a.alias_info.is_write
                 and returned.before_set & a.alias_info.before_set and i < len(node.args)), None)

def _graph_local_write(node):
    schema = getattr(node.target, '_schema', None)
    if (node.op != 'call_function' or schema is None or not schema.name.startswith('aten::')
            or not schema.is_mutable or _nondet(node.target)):
        return False
    targets = [node.args[i] if i < len(node.args) else node.kwargs.get(a.name)
               for i, a in enumerate(schema.arguments) if a.alias_info is not None and a.alias_info.is_write]
    if not targets or any(not isinstance(t, Node) for t in targets): return False
    for cur in targets:
        hops = 0
        while isinstance(cur, Node):
            if hops == 16: return False
            prev, cur, hops = cur, _storage_source(cur), hops + 1
        if prev.op != 'call_function' or getattr(prev.target, '_schema', None) is None: return False
    return True

@_safe_op_cache()
def _is_pure_aten_target(target):
    schema = getattr(target, '_schema', None)
    return (schema is not None and schema.name.startswith('aten::')
            and torch.Tag.maybe_aliasing_or_mutating not in getattr(target, 'tags', ())
            and not _nondet(target)
            and not any(a.alias_info is not None and a.alias_info.is_write
                        for a in (*schema.arguments, *schema.returns)))

def _allowed_call_node(node):
    target = node.target
    if target is OP or metadata_assert_proven(node) or _graph_local_write(node): return True
    if target in (torch.ops.aten.scaled_dot_product_attention.default,
                  torch.ops.aten._scaled_dot_product_attention_math.default):
        p = schema_args(node).get('dropout_p', 0.0)
        return type(p) in (int, float) and p == 0.0
    if (parts := _getitem_parts(node)) is not None:
        cs = getattr(parts[0].target, '_schema', None)
        if cs is not None and cs.name.startswith('aten::') and not cs.is_mutable and not _nondet(parts[0].target):
            return True
    if (target in SCALARS or target in SYMBOLIC_SCALARS) and isinstance(node.meta.get('val'), (torch.SymInt, torch.SymBool)):
        return True
    schema = getattr(target, '_schema', None)
    if schema is None: return False
    if schema.name == 'aten::_assert_scalar':
        return (len(node.args) == 2 and isinstance(node.args[1], str)
                and isinstance(getattr(node.args[0], 'meta', {}).get('val'), (torch.SymBool, torch.SymInt)))
    if schema.name in ('aten::sym_constrain_range', 'aten::sym_constrain_range_for_size'):
        return (all(isinstance(n.meta.get('val'), (torch.SymInt, torch.SymBool)) for n in node.all_input_nodes)
                and all(isinstance(a, (int, bool)) or a is None for a in node.args if not isinstance(a, Node)))
    return False

def validate_graph_purity(graph, error_type):
    from infergen.compiler.capture.loops import scan_body, scan_result
    for node in graph.nodes:
        op = node.op
        if op in ('placeholder', 'output') or (op == 'call_function' and _is_pure_aten_target(node.target) and not node.is_impure()):
            continue
        if op == 'get_attr' and node.users and all(scan_body(u) is not None and u.args[0] is node for u in node.users):
            continue
        if (body := scan_body(node)) is not None:
            validate_graph_purity(body.graph, error_type)
            continue
        if (scan_result(node) is not None or projection_selection(node) is not None
                or static_partition_selection(node) or (op == 'call_function' and _allowed_call_node(node))):
            continue
        raise error_type(f'Only pure deterministic ATen source graphs are supported: {node.target}')
