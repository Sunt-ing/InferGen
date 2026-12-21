"""Extract token-local features from an ordinary Forward, then synthesize moments."""
import inspect, weakref
import sympy, torch
from torch.fx import Node
from torch.utils._sympy.numbers import int_oo
from infergen.compiler.capture import algebra_core
from infergen.compiler.capture.algebra_core import guard_condition
from infergen.compiler.capture.contract import validate_graph_purity
from infergen.compiler.analysis.index_domains import (
    NORMALIZATION_OPERATORS, RESHAPE_OPERATORS, extent_expression, pure_pointwise,
)
from infergen.compiler.analysis.ops import (
    AXIS_SOFTMAX, MATRIX, OTHER, PAD, PERMUTE, POINTWISE, REDUCE, SCALARS,
)
from infergen.compiler.analysis.stream_rules import FUSED_MATRIX, stream_axis

VALUE_OPERATORS = (
    MATRIX | OTHER | PAD | PERMUTE | POINTWISE | REDUCE | AXIS_SOFTMAX
    | NORMALIZATION_OPERATORS | RESHAPE_OPERATORS | FUSED_MATRIX
    | {'aten.squeeze.dim', 'aten.squeeze.dims', 'aten.cumsum.default',
       'aten.index.Tensor', 'aten.index_select.default'}
)
Unsupported = algebra_core.Unsupported
_UNLIFTED_CACHE = weakref.WeakKeyDictionary()
_FLOAT_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
_OUT_ERR = 'Output must be a float stream on the input device with one unchanged leading time axis'

def fixed_tensor(node):
    val = node.meta.get('val')
    return isinstance(val, torch.Tensor) and all(type(s) is int and s >= 0 for s in val.shape)

def last_selection(region, node, available, values):
    if (node.kwargs or not fixed_tensor(node) or not node.args
            or not isinstance(source := node.args[0], Node) or source not in available
            or (axis := stream_axis(region, source)) is None):
        return None
    name, args, src_val = str(node.target), node.args, source.meta['val']
    scalar = lambda v: extent_expression(v.meta.get('val') if isinstance(v, Node) else v)
    is_last = lambda v: ((type(s := scalar(v)) is int and s == -1)
                         or (isinstance(s, sympy.Expr) and sympy.simplify(s - (region.symbol - 1)) == 0))
    remove_axis = name == 'aten.select.int'
    if name in ('aten.slice.Tensor', 'aten.select.int'):
        valid_len = len(args) == 3 if remove_axis else (len(args) in (4, 5) and (len(args) == 4 or args[4] == 1))
        if not valid_len or type(args[1]) is not int or args[1] % src_val.ndim != axis or not is_last(args[2]):
            return None
        if not remove_axis and not ((type(stop := scalar(args[3])) is int and stop == 9223372036854775807) or stop == region.symbol):
            return None
    elif name == 'aten.index.Tensor':
        indices = args[1]
        if (len(indices) <= axis or any(idx is not None for i, idx in enumerate(indices) if i != axis)
                or not isinstance(idx := indices[axis], Node) or not region.source_bound(idx)):
            return None
        idx = values[idx]
        if not isinstance(idx, torch.Tensor) or idx.dtype not in (torch.int32, torch.int64) or tuple(idx.shape) != (1,) or idx.item() != -1:
            return None
    else:
        return None
    expected = tuple(src_val.shape[:axis]) + (() if remove_axis else (1,)) + tuple(src_val.shape[axis + 1:])
    if expected != tuple(node.meta['val'].shape): return None
    return {'source': source, 'axis': axis, 'remove_axis': remove_axis,
            'law': 'source coordinate T-1 of a proved prefix-stable row stream',
            'lifetime': 'current prefix only, never a history frontier'}

def terminal_tail(region, node, terminal):
    if (not fixed_tensor(node) or not any(p in terminal for p in node.all_input_nodes)
            or not all(p in terminal or region.source_bound(p) for p in node.all_input_nodes)
            or not (str(node.target) in VALUE_OPERATORS or pure_pointwise(node))):
        return None
    return {'law': 'complete pure operation on current-prefix terminal values and immutable sources',
            'lifetime': 'current prefix only, never a history frontier'}

def cached_unlifted_module(exported):
    mod = getattr(exported, '_infergen_unlifted', None) or _UNLIFTED_CACHE.get(exported)
    if mod is None:
        mod = exported.module(check_guards=True)
        try: exported._infergen_unlifted = mod
        except Exception:
            try: _UNLIFTED_CACHE[exported] = mod
            except TypeError: pass
    return mod

def validate_purity(exported, expected_outputs=1):
    specs = exported.graph_signature.output_specs
    bad_out = not exported.call_spec.out_spec.is_leaf() if expected_outputs == 1 else len(specs) != expected_outputs
    if bad_out or any(spec.kind.name != 'USER_OUTPUT' for spec in specs):
        raise Unsupported('Source must return one Tensor without mutation')
    validate_graph_purity(exported.graph, Unsupported)

def _token_symbol(exported):
    placeholders = {n.name: n for n in exported.graph.nodes if n.op == 'placeholder'}
    symbols = {sym for spec in exported.graph_signature.input_specs
               if spec.kind.name == 'USER_INPUT' and spec.arg.name in placeholders
               for dim in getattr(placeholders[spec.arg.name].meta.get('val'), 'shape', ())
               if isinstance(dim, torch.SymInt) for sym in dim.node.expr.free_symbols}
    return next(iter(symbols)) if len(symbols) == 1 else None

def cover_unbacked_sizes(exported, upper):
    token = _token_symbol(exported)
    shaped = {str(sym) for node in exported.graph_module.graph.nodes
              if isinstance(val := node.meta.get('val'), torch.Tensor)
              for dim in val.shape if isinstance(dim, torch.SymInt) for sym in dim.node.expr.free_symbols}
    covered, uncovered = {}, []
    for name, c in exported.range_constraints.items():
        if token is not None and name == token: continue
        if (upper is not None and c.upper is not int_oo and c.upper != int_oo
                and c.upper <= upper and (c.lower >= 0 or c.lower == -int_oo)):
            covered[name] = 'shape' if str(name) in shaped else 'assert'
        else:
            uncovered.append(name)
    if covered:
        graph, names, removed = exported.graph_module.graph, {str(n) for n in covered}, []
        for node in list(graph.nodes):
            if str(node.target) == 'aten._assert_scalar.default' and node.args and getattr(node.args[0], 'target', None) in SCALARS:
                try: syms = {str(s) for s in node.args[0].meta.get('val').node.expr.free_symbols}
                except (AttributeError, TypeError): continue
                if syms and syms <= names: removed.append(node)
        if removed:
            for node in removed: graph.erase_node(node)
            graph.eliminate_dead_code()
            graph.lineno = 0
            exported.graph_module.recompile()
    exported.covered_sizes, exported.uncovered_sizes = covered, uncovered
    return covered, uncovered

def _guards_fn_only(exported):
    if (cached := getattr(exported, '_infergen_guards_fn', None)) is not None: return cached
    if (unlifted := getattr(exported, '_infergen_unlifted', None) or _UNLIFTED_CACHE.get(exported)) is not None:
        return unlifted._guards_fn
    try:
        from torch.export import _unlift as _u
        from torch.export.graph_signature import InputKind
        user_names = {s.arg.name for s in exported.graph_signature.input_specs if s.kind == InputKind.USER_INPUT}
        placeholders = [n for n in exported.graph.nodes if n.op == 'placeholder' and n.name in user_names]
        if not (_u._ok_to_generate_guards_fn() and exported.example_inputs and placeholders):
            return cached_unlifted_module(exported)._guards_fn
        sig_entry = exported.module_call_graph[0].signature
        arg_names = sig_entry.forward_arg_names if sig_entry else [p.name for p in placeholders]
        sig = inspect.Signature([inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in arg_names])
        input_paths = _u._get_input_paths(exported.example_inputs, sig)
        guards_code = _u._get_input_guards_for_graph(placeholders, exported.range_constraints, input_paths)
        guards_code.extend(_u._force_gm_signature_match(_u._force_ep_signature_match(exported._guards_code, input_paths), sig))
        fn = _u._convert_guards_code_to_fn(guards_code, input_paths)
        try: exported._infergen_guards_fn = fn
        except Exception: pass
        return fn
    except Exception:
        return cached_unlifted_module(exported)._guards_fn

def _guards(exported, model, example, singleton=False, max_length=None):
    if singleton:
        cover_unbacked_sizes(exported, 1)
    else:
        ranges, token = exported.range_constraints, _token_symbol(exported)
        _, extra = cover_unbacked_sizes(exported, max_length)
        if extra:
            names = ', '.join(str(n) for n in extra[:4]) + (f' and {len(extra) - 4} more' if len(extra) > 4 else '')
            raise Unsupported(f'Source export carries {len(extra)} unbacked size symbol(s) ({names}) '
                              'read off tensor values; no declared token interval covers them')
        if not ranges:
            raise Unsupported(
                'Source export carries no length interval: the token axis was specialised to the capture length. '
                'A symbolic length used to slice a stored tensor is the usual cause (`narrow(0, 0, T)` on a '
                '`(maxT, maxT)` mask or bias), because the constant fixes the extent; build the window from the '
                'token axis instead, or pass the mask as a declared input')
        upper = int_oo if max_length is None else max_length
        if token not in ranges or ranges[token].lower > 2 or ranges[token].upper != upper:
            raise Unsupported('Source capture must cover the complete declared interval starting at T=2')
        lower_bound = int(ranges[token].lower)

    def make_meta(n):
        meta = algebra_core._StreamMetadata(n, example.shape[1:])
        meta.dtype, meta.device = example.dtype, example.device
        return meta

    length = 1 if singleton else sympy.Symbol('stream_length', integer=True, positive=True)
    growth = sympy.Symbol('growth', integer=True, nonnegative=True)
    metadata = (make_meta(length),)
    bound = inspect.signature(model.forward).bind(*metadata)
    bound.apply_defaults()
    from torch.utils._sympy.value_ranges import ValueRanges, bound_sympy
    try:
        def first_failure(start):
            for code in exported._guards_code:
                cond = guard_condition(code, bound.arguments, metadata)
                if start is not None:
                    try:
                        if bound_sympy(cond, {length: ValueRanges(start, int_oo)}).lower == sympy.true: continue
                    except (KeyError, NotImplementedError, TypeError, ValueError): pass
                if not isinstance(cond, (sympy.logic.boolalg.BooleanTrue, bool)):
                    if start is None: return code
                    cond = cond.subs(length, start + growth)
                if sympy.simplify(cond) != sympy.true: return code
            return None

        proved_start = 1 if singleton else lower_bound
        failure = first_failure(None if singleton else proved_start)
        if failure is not None and not singleton:
            limit = lower_bound + (64 if max_length is None else max_length - lower_bound)
            while failure is not None and proved_start <= limit:
                proved_start += 1
                failure = first_failure(proved_start)
        if failure is not None:
            raise Unsupported(f'Source guard not proven for the complete stream domain: {failure}')
        guard = _guards_fn_only(exported)
        if max_length is None or singleton: guard(*metadata)
        else:
            for endpoint in (proved_start, max_length): guard(make_meta(endpoint))
    except Exception as exc:
        raise Unsupported(f'Source guards cannot be established: {exc}') from exc
    return proved_start
