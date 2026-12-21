"""Capture Python recurrence loops into scan higher-order ops and row transition rules."""
import ast, copy, functools, inspect, operator, textwrap, types
import torch
from torch.fx import GraphModule, Node

_FORBIDDEN_ATTRS = frozenset(
    'stride is_contiguous storage untyped_storage storage_offset data_ptr as_strided as_strided_ empty_strided data'.split())
_ALLOWED_BUILTINS = frozenset('len int float bool tuple list ValueError TypeError RuntimeError'.split())
_DISALLOWED_LOOP_NODES = (
    ast.If, ast.For, ast.While, ast.Try, ast.With, ast.Return, ast.Break, ast.Continue,
    ast.AugAssign, ast.NamedExpr, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda,
)

def _clone_tensors(values):
    if any(not isinstance(v, torch.Tensor) for v in values):
        raise TypeError('a recurrence carry and its row outputs must be tensors')
    return tuple(v.clone(memory_format=torch.contiguous_format) for v in values)

def _integer_range(stop, *, reverse=False, device=None):
    if not isinstance(stop, (int, torch.SymInt)): raise TypeError('range boundary must be an integer')
    if stop <= 0: return torch.tensor([], device=device)
    values = torch.arange(int(stop) if type(stop) is bool else stop, device=device)
    return values.flip((0,)) if reverse else values

def _eq_check(lhs, rhs):
    return ast.Expr(ast.Call(ast.Attribute(ast.Name('torch', ast.Load()), '_check', ast.Load()),
                             [ast.Compare(lhs, [ast.Eq()], [rhs])], []))

def _is_bare_slice(d): return isinstance(d, ast.Slice) and d.lower is None and d.upper is None and d.step is None

def _is_call_name(node, name, n_args):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == name and len(node.args) == n_args and not node.keywords)

def _attr_call(node, obj=None, attr=None):
    return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and (obj is None or node.func.value.id == obj) and (attr is None or node.func.attr == attr))

def _index_axes(slc, index):
    dims = slc.elts if isinstance(slc, ast.Tuple) else [slc]
    return dims, [i for i, d in enumerate(dims) if isinstance(d, ast.Name) and d.id == index]

class _RangeTensor(ast.NodeTransformer):
    def __init__(self): self.records = []

    def visit_Call(self, node):
        self.generic_visit(node)
        if not _attr_call(node, 'torch', 'tensor') or len(node.args) != 1 or any(k.arg != 'device' for k in node.keywords):
            return node
        values, reverse = node.args[0], isinstance(node.args[0], ast.Subscript)
        if reverse:
            sel = values.slice
            if (not isinstance(sel, ast.Slice) or sel.lower is not None or sel.upper is not None
                    or not isinstance(sel.step, ast.UnaryOp) or not isinstance(sel.step.op, ast.USub)
                    or not isinstance(sel.step.operand, ast.Constant) or sel.step.operand.value != 1):
                return node
            values = values.value
        if not _is_call_name(values, 'list', 1) or not _is_call_name(values.args[0], 'range', 1): return node
        self.records.append(dict(kind='integer_range', line=node.lineno, reverse=reverse,
                                 state='none; coordinate tensor from the declared length'))
        return ast.copy_location(ast.Call(
            ast.Name('_loop_integer_range', ast.Load()), values.args[0].args,
            [*node.keywords, ast.keyword('reverse', ast.Constant(reverse))]), node)

def scan_body(node):
    if node.op != 'call_function' or str(node.target) != 'scan': return None
    from torch._higher_order_ops.scan import scan_op
    if (node.target is not scan_op or len(node.args) != 4 or node.kwargs
            or not isinstance(node.args[0], Node) or node.args[0].op != 'get_attr'):
        return None
    body = node.graph.owning_module.get_submodule(node.args[0].target)
    return body if isinstance(body, GraphModule) else None

def scan_result(node):
    if (node.target is not operator.getitem or len(node.args) != 2 or node.kwargs
            or not isinstance(node.args[0], Node) or type(node.args[1]) is not int):
        return None
    group, index = node.args
    values = group.meta.get('val')
    if scan_body(group) is not None and isinstance(values, (tuple, list)) and -len(values) <= index < len(values):
        return group, index % len(values)
    return None

class _RowTransition:
    def __init__(self, body, initial, extra, out_idx=-1):
        self.body, self.initial, self.extra = body, initial, extra
        self.n_state = len(initial)
        self.out_idx = out_idx
        body_code = getattr(body, 'code', None)
        if isinstance(body_code, str) and out_idx in (-1, self.n_state) and self.n_state == 1:
            from infergen.kernels.affine_scan import _affine_reduction
            self._affine_mode = _affine_reduction(body_code)
        else:
            self._affine_mode = None

    def initialize(self): return tuple(v.clone() for v in self.initial)
    def step(self, state, rows):
        outputs = self.body(*state, *(r.squeeze(0) for r in rows), *self.extra)
        return outputs[self.out_idx].unsqueeze(0), tuple(outputs[:self.n_state])

    def step_chunk(self, state, rows):
        B = rows[0].shape[0]
        if B == 1:
            return self.step(state, rows)
        if self._affine_mode:
            from infergen.kernels.affine_scan import try_affine_scan
            if (fast := try_affine_scan(self._affine_mode, state, rows, self.extra)) is not None:
                return fast
        cur, outs, extra, body, n_st, o_idx = state, [], self.extra, self.body, self.n_state, self.out_idx
        for idx in range(B):
            res = body(*cur, *(r[idx] for r in rows), *extra)
            cur = tuple(res[:n_st])
            outs.append(res[o_idx])
        return torch.stack(outs, dim=0), cur
    def describe(self):
        return dict(kind='tensor_recurrence', state_shapes=[list(t.shape) for t in self.initial],
                    state_dtypes=[str(t.dtype) for t in self.initial], transition=self.body.code)

def scan_region(node):
    from infergen.ir import RecurrenceRegion
    return None if (body := scan_body(node)) is None else RecurrenceRegion(node, body, *node.args[1:])

def row_rule(region, node, available, values, *, step_constant_rule=None):
    from infergen.compiler.analysis.ops import map_tree
    from infergen.compiler.analysis.stream_rules import stream_axis
    if (result := scan_result(node)) is None or (boundary := scan_region(result[0])) is None: return None
    group, index = result
    body, initial, streams, extra = boundary.body, boundary.initial, boundary.streams, boundary.extra
    n_st = len(initial)
    if (index < n_st or len(group.meta['val']) <= n_st or not streams
            or any(f not in available or stream_axis(region, f) != 0 for f in streams)
            or not region.source_bound(extra)
            or any(u.users and (scan_result(u) is None or scan_result(u)[1] < n_st) for u in group.users)):
        return None

    def constant(operand, depth=0):
        if region.source_bound(operand): return values[operand]
        if step_constant_rule is not None and (detail := step_constant_rule(region, operand)) is not None: return detail['value']
        val = operand.meta.get('val')
        if (depth >= 16 or operand.op != 'call_function' or not isinstance(val, torch.Tensor)
                or not all(type(s) is int for s in val.shape)):
            return None
        parents = {p: constant(p, depth + 1) for p in operand.all_input_nodes}
        if any(v is None for v in parents.values()): return None
        return operand.target(*map_tree(operand.args, parents.__getitem__),
                              **map_tree(operand.kwargs, parents.__getitem__))

    state = [constant(op) for op in initial]
    if any(v is None for v in state): return None
    extra_vals = tuple(values[n] if isinstance(n, Node) else n for n in extra)
    out_idx = -1 if len(group.meta['val']) == n_st + 1 else index
    return _RowTransition(body, tuple(state), extra_vals, out_idx=out_idx), dict(frontier=list(streams))

def _names(tree, context):
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, context)}

def _following(tree, line, suffix=()):
    for _, value in ast.iter_fields(tree):
        if isinstance(value, list):
            for i, child in enumerate(value):
                if isinstance(child, ast.AST):
                    after = tuple(value[i + 1:]) + suffix
                    if isinstance(child, ast.For) and child.lineno == line: return after
                    if (found := _following(child, line, after)) is not None: return found
    return None

def _value_only(tree, namespace, seen=frozenset()):
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and (node.attr in _FORBIDDEN_ATTRS or node.attr.startswith('__')):
            return False
        if not isinstance(node, ast.Call): continue
        if isinstance(node.func, ast.Name):
            val = namespace.get(node.func.id)
            if getattr(val, '__name__', None) in _FORBIDDEN_ATTRS: return False
            if isinstance(val, types.FunctionType) and not (val.__module__ or '').startswith('torch'):
                if val in seen: return False
                try: defn = ast.parse(textwrap.dedent(inspect.getsource(val)))
                except (OSError, TypeError, SyntaxError, IndentationError): return False
                if not _value_only(defn, val.__globals__, seen | {val}): return False
            elif not (getattr(val, '__module__', '') or '').startswith('torch') and node.func.id not in _ALLOWED_BUILTINS:
                return False
        elif isinstance(node.func, ast.Attribute):
            root = node.func.value
            while isinstance(root, ast.Attribute): root = root.value
            if isinstance(root, ast.Name):
                val = namespace.get(root.id)
                if root.id == 'self' or (val is not None and not isinstance(val, torch.Tensor)
                        and not (isinstance(val, types.ModuleType) and val.__name__.startswith(('torch', 'math')))):
                    return False
    return True

class _Lift(ast.NodeTransformer):
    def __init__(self, definition, namespace):
        self.definition, self.namespace = copy.deepcopy(definition), namespace
        self.bound = {a.arg for a in (*definition.args.posonlyargs, *definition.args.args, *definition.args.kwonlyargs)}
        self.initializers, self.reads, self.records, self.stacks = {}, set(), [], {}

    def _record_init(self, target, val):
        if isinstance(target, ast.Name):
            prev = self.initializers.get(target.id, val)
            self.initializers[target.id] = val if prev is not None and ast.dump(prev) == ast.dump(val) else None
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)) and len(target.elts) == len(val.elts):
            for sub_t, sub_v in zip(target.elts, val.elts):
                self._record_init(sub_t, sub_v)

    def visit_Assign(self, node):
        self.reads |= _names(node.value, ast.Load)
        self.bound.update(_names(node, ast.Store))
        for t in node.targets:
            self._record_init(t, node.value)
        return self.generic_visit(node)

    def visit_Expr(self, node):
        self.reads |= _names(node, ast.Load)
        return self.generic_visit(node)

    def visit_If(self, node):
        node.test = self.visit(node.test)
        saved = (set(self.bound), dict(self.initializers), dict(self.stacks), set(self.reads))
        node.body = self.visit(ast.Module(node.body, [])).body
        b_bound, b_init, b_stacks, b_reads = self.bound, self.initializers, self.stacks, self.reads
        self.bound, self.initializers, self.stacks, self.reads = set(saved[0]), dict(saved[1]), dict(saved[2]), set(saved[3])
        node.orelse = self.visit(ast.Module(node.orelse, [])).body
        self.bound &= b_bound
        self.initializers = {k: v for k, v in self.initializers.items()
                             if v is not None and b_init.get(k) is not None and ast.dump(v) == ast.dump(b_init[k])}
        self.stacks = {k: v for k, v in self.stacks.items() if b_stacks.get(k) == v}
        self.reads |= b_reads
        return node

    def _extract_loop_outputs(self, body, index):
        outputs = []
        statements = []
        for stmt in body.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(target := stmt.targets[0], ast.Subscript):
                if not isinstance(target.value, ast.Name):
                    return None
                dims, axes = _index_axes(target.slice, index)
                if len(axes) != 1 or any(not _is_bare_slice(d) for i, d in enumerate(dims) if i != axes[0]):
                    return None
                out = target.value.id
                outputs.append((out, axes[0], False))
                to_call = ast.Call(ast.Attribute(stmt.value, 'to', ast.Load()), [], [
                    ast.keyword('dtype', ast.Name(f'_loop_dtype_{out}', ast.Load())),
                    ast.keyword('device', ast.Name(f'_loop_device_{out}', ast.Load()))])
                statements.append(ast.Assign(
                    [ast.Name(f'_loop_out_{out}', ast.Store())],
                    ast.Call(ast.Attribute(to_call, 'expand', ast.Load()), [ast.Name(f'_loop_shape_{out}', ast.Load())], [])))
            elif isinstance(stmt, ast.Expr) and _attr_call(stmt.value, attr='append') and len(stmt.value.args) == 1 and not stmt.value.keywords:
                out = stmt.value.func.value.id
                outputs.append((out, 0, True))
                statements.append(ast.Assign([ast.Name(f'_loop_out_{out}', ast.Store())], stmt.value.args[0]))
            elif (not isinstance(stmt, ast.Assign)
                  or any(not isinstance(n, (ast.Name, ast.Tuple, ast.List))
                         for t in stmt.targets for n in ast.walk(t) if isinstance(n, ast.expr))):
                return None
            else:
                statements.append(stmt)
        if not outputs or len({o[0] for o in outputs}) != len(outputs):
            return None
        return outputs, statements

    def _validate_loop_outputs(self, node, assigned, states, outputs, index):
        forgotten = (assigned | {index}) - set(states) - {o[0] for o in outputs}
        for stmt in _following(self.definition, node.lineno) or ():
            if _names(stmt, ast.Load) & forgotten:
                return False
            forgotten -= _names(stmt, ast.Store)
        defn_nodes = list(ast.walk(self.definition))
        for out, _, listed in outputs:
            initial = self.initializers.get(out)
            if listed:
                if not isinstance(initial, ast.List) or initial.elts:
                    return False
                permitted = (
                    {id(p.func.value) for p in defn_nodes if _attr_call(p, out, 'append') and node.lineno <= p.lineno <= node.end_lineno}
                    | {id(p.args[0]) for p in defn_nodes if _attr_call(p, 'torch', 'stack') and p.args
                       and isinstance(p.args[0], ast.Name) and p.args[0].id == out and len(p.args) <= 2
                       and all(k.arg == 'dim' for k in p.keywords)})
                if any(id(p) not in permitted for p in defn_nodes
                       if isinstance(p, ast.Name) and isinstance(p.ctx, ast.Load) and p.id == out):
                    return False
            elif (not _attr_call(initial, 'torch')
                  or initial.func.attr not in ('zeros', 'zeros_like', 'empty', 'empty_like') or out in self.reads):
                return False
        return True

    def _rewrite_loop_body(self, statements, index, states, outputs):
        streams = {}

        class Rows(ast.NodeTransformer):
            def visit_Subscript(self, part):
                dims, axes = _index_axes(part.slice, index)
                if len(axes) != 1 or not isinstance(part.value, ast.Name):
                    return self.generic_visit(part)
                axis = axes[0]
                if any(not (_is_bare_slice(d) or (isinstance(d, ast.Constant) and d.value is None))
                       for i, d in enumerate(dims) if i != axis):
                    return part
                phys = sum(not (isinstance(d, ast.Constant) and d.value is None) for d in dims[:axis])
                ref = ast.Name(streams.setdefault((part.value.id, phys), f'_loop_row_{len(streams)}'), ast.Load())
                rem = dims[:axis] + dims[axis + 1:]
                return ast.Subscript(ref, ast.Tuple(rem, ast.Load()), ast.Load()) if rem else ref

        body = Rows().visit(ast.Module(statements, []))
        if index in _names(body, ast.Load) or not streams:
            return None
        row_names = {name: row for (name, _), row in streams.items()}
        buffers = {name for name, _, listed in outputs if not listed}

        class Metadata(ast.NodeTransformer):
            def visit_Attribute(self, part):
                if part.attr in ('dtype', 'device') and isinstance(part.value, ast.Name):
                    if part.value.id in buffers:
                        return ast.Name(f'_loop_{part.attr}_{part.value.id}', ast.Load())
                    if part.value.id in row_names:
                        part.value = ast.Name(row_names[part.value.id], ast.Load())
                return self.generic_visit(part)

        body = Metadata().visit(body)
        if set(row_names) & (_names(body, ast.Load) | set(states)) or {o[0] for o in outputs} & _names(body, ast.Load):
            return None
        locals_written = _names(body, ast.Store)
        initialized = set(states)
        for stmt in body.body:
            if _names(stmt.value, ast.Load) & (locals_written - initialized):
                return None
            initialized |= _names(stmt, ast.Store)
        return body, streams

    def _emit_scan_replacement(self, node, body, states, streams, outputs):
        num = len(self.records)
        fn_name = f'_loop_step_{num}'
        state_t = ', '.join(states) + ','
        row_t = ', '.join(streams.values()) + ','
        out_t = ', '.join(f'_loop_out_{o[0]}' for o in outputs) + ','
        out_names = [f'_loop_values_{num}_{i}' for i in range(len(outputs))]
        args_src = ', '.join(f'{n}.movedim({ax}, 0)' for n, ax in streams) + ','
        step = ast.parse(
            f'def {fn_name}(_carry, _rows):\n'
            f'    ({state_t}) = _carry\n'
            f'    ({row_t}) = _rows\n'
            f'    return (_loop_clone_tensors(({state_t})), _loop_clone_tensors(({out_t})))\n'
        ).body[0]
        step.body[2:2] = body.body
        first_s, first_a = next(iter(streams))
        check = _eq_check(copy.deepcopy(node.iter.args[0]), ast.parse(f'{first_s}.shape[{first_a}]', mode='eval').body)
        assignment = ast.parse(
            f'(({state_t}), ({", ".join(out_names)},)) = _loop_scan({fn_name}, _loop_clone_tensors(({state_t})), ({args_src}))'
        ).body[0]
        dtypes = []
        restore = []
        for (out, axis, listed), vals in zip(outputs, out_names):
            if listed:
                self.stacks[out] = vals
            else:
                dtypes += ast.parse(
                    f'_loop_dtype_{out}, _loop_device_{out} = {out}.dtype, {out}.device\n'
                    f'_loop_shape_{out} = {out}.shape[:{axis}] + {out}.shape[{axis + 1}:]'
                ).body
                dtypes.append(_eq_check(ast.parse(f'{out}.shape[{axis}]', mode='eval').body, copy.deepcopy(node.iter.args[0])))
                restore.append(ast.parse(f'{out} = {out}.copy_({vals}.movedim(0, {axis}))').body[0])
        self.records.append(dict(line=node.lineno, states=states, streams=list(streams), outputs=outputs))
        return dtypes + [step, check, assignment] + restore

    def visit_For(self, node):
        if not isinstance(node.target, ast.Name) or node.orelse or not _is_call_name(node.iter, 'range', 1):
            return node
        index = node.target.id
        body = ast.Module(copy.deepcopy(node.body), [])
        if not _value_only(body, self.namespace) or any(isinstance(n, _DISALLOWED_LOOP_NODES) for n in ast.walk(body)):
            return node
        assigned = _names(body, ast.Store)
        written = set()
        live_in = set()
        for stmt in body.body:
            live_in |= _names(stmt.value if isinstance(stmt, (ast.Assign, ast.Expr)) else stmt, ast.Load) - written
            written |= _names(stmt, ast.Store)
        states = sorted(assigned & live_in & self.bound)
        if not states:
            return node
        extracted = self._extract_loop_outputs(body, index)
        if extracted is None:
            return node
        outputs, statements = extracted
        if not self._validate_loop_outputs(node, assigned, states, outputs, index):
            return node
        rewritten = self._rewrite_loop_body(statements, index, states, outputs)
        if rewritten is None:
            return node
        rewritten_body, streams = rewritten
        return self._emit_scan_replacement(node, rewritten_body, states, streams, outputs)

    def visit_Call(self, node):
        if (isinstance(node.func, ast.Attribute) and node.func.attr == 'stack' and node.args
                and isinstance(node.args[0], ast.Name) and node.args[0].id in self.stacks):
            dim = next((k.value for k in node.keywords if k.arg == 'dim'),
                       node.args[1] if len(node.args) > 1 else ast.Constant(0))
            return ast.Call(ast.Attribute(ast.Name(self.stacks[node.args[0].id], ast.Load()), 'movedim', ast.Load()),
                            [ast.Constant(0), dim], [])
        return self.generic_visit(node)

def _definition(function):
    if (not isinstance(function, types.FunctionType) or function.__closure__
            or function.__globals__.get('torch') is not torch
            or function.__globals__.get('range', range) is not range):
        return None
    try: tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (TypeError, OSError, SyntaxError, IndentationError): return None
    if len(tree.body) != 1 or not isinstance(defn := tree.body[0], ast.FunctionDef): return None
    args = {n.arg for n in ast.walk(defn.args) if isinstance(n, ast.arg)}
    if ({'torch', 'range'} & (args | _names(defn, ast.Store))
            or any(isinstance(n, ast.Name) and n.id.startswith('_loop_') for n in ast.walk(defn))):
        return None
    lift, coords = _Lift(defn, function.__globals__), _RangeTensor()
    tree = lift.visit(tree)
    if function.__globals__.get('list', list) is list and 'list' not in args and 'list' not in _names(defn, ast.Store):
        tree = coords.visit(tree)
    if not (records := lift.records + coords.records): return None
    defn.decorator_list, defn.returns = [], None
    imports = ([ast.ImportFrom('infergen.compiler.capture.loops', [ast.alias('_integer_range', '_loop_integer_range')], 0)]
               if coords.records else [])
    if lift.records:
        imports += [
            ast.ImportFrom('infergen.compiler.capture.loops', [ast.alias('_clone_tensors', '_loop_clone_tensors')], 0),
            ast.ImportFrom('torch._higher_order_ops.scan', [ast.alias('scan', '_loop_scan')], 0),
        ]
    defn.body[:0] = imports
    defn.args.defaults, defn.args.kw_defaults = [], [None] * len(defn.args.kwonlyargs)
    for arg in ast.walk(defn.args):
        if isinstance(arg, ast.arg): arg.annotation = None
    first_line = inspect.getsourcelines(function)[1]
    for rec in records: rec['line'] += first_line - 1
    return ast.increment_lineno(ast.fix_missing_locations(tree), first_line - 1), records

def recurrence_snapshot(source):
    namespaces, replacements, records, methods = {}, {}, [], []
    for path, module in source.named_modules():
        seen = set()
        for cls in type(module).__mro__:
            if cls.__module__.startswith('torch.'): break
            for name, fn in vars(cls).items():
                if name not in seen and isinstance(fn, types.FunctionType):
                    seen.add(name)
                    actual = getattr(module, name)
                    if isinstance(actual, types.MethodType) and actual.__self__ is module:
                        methods.append((path, name, actual.__func__))
                        namespaces.setdefault(id(actual.__func__.__globals__), actual.__func__.__globals__)
        for val in vars(module).values():
            if isinstance(val, types.FunctionType): namespaces.setdefault(id(val.__globals__), val.__globals__)
    for original in list(namespaces.values()):
        for fn in list(original.values()):
            if isinstance(fn, types.FunctionType) and (u := inspect.unwrap(fn)).__globals__ is original:
                if (cand := _definition(u)) is not None: replacements[u] = cand
    for _, _, fn in methods:
        if (cand := _definition(fn)) is not None: replacements[fn] = cand
    if not replacements: return None, []
    private, functions = {k: dict(ns) for k, ns in namespaces.items()}, {}

    def callable_value(val):
        if isinstance(val, types.FunctionType): return project(val)
        if isinstance(val, functools.partial):
            return functools.partial(callable_value(val.func), *(callable_value(v) for v in val.args),
                                     **{k: callable_value(v) for k, v in (val.keywords or {}).items()})
        return val

    def project(fn):
        if fn in functions: return functions[fn]
        ns = private.get(id(fn.__globals__))
        if ns is None and not fn.__closure__: return fn
        functions[fn] = fn
        closure = tuple(types.CellType(callable_value(c.cell_contents)) for c in fn.__closure__) if fn.__closure__ else None
        ns = fn.__globals__ if ns is None else ns
        if fn in replacements:
            tree, loops = replacements[fn]
            defs = {}
            exec(compile(tree, fn.__code__.co_filename, 'exec'), ns, defs)
            projected = defs[tree.body[0].name]
            records.append(dict(function=fn.__qualname__, file=fn.__code__.co_filename, loops=loops))
        else:
            projected = types.FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, closure)
        projected.__defaults__, projected.__kwdefaults__ = fn.__defaults__, fn.__kwdefaults__
        projected.__dict__.update(fn.__dict__)
        if hasattr(fn, '__wrapped__'): projected.__wrapped__ = project(fn.__wrapped__)
        functions[fn] = projected
        return projected

    for key, original in namespaces.items():
        for name, fn in original.items():
            if isinstance(fn, types.FunctionType): private[key][name] = project(fn)
    captured = copy.deepcopy(source)
    modules = dict(captured.named_modules())
    for path, name, fn in methods:
        setattr(modules[path], name, types.MethodType(project(fn), modules[path]))
    for module in captured.modules():
        for name, val in list(vars(module).items()):
            if isinstance(val, (types.FunctionType, functools.partial)): setattr(module, name, callable_value(val))
    return captured, records
