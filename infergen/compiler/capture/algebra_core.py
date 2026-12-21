"""Synthesize online summaries and shift programs for finite separable causal sums from exported graphs."""
import ast, copy, inspect, itertools, math
from dataclasses import dataclass, replace
import sympy as sp, torch
from torch.utils._sympy.numbers import int_oo
from infergen.compiler.analysis.ops import PERMUTE, Unsupported, _req, permutation
from infergen.compiler.capture.contract import export_forward, validate_graph_purity

UNARY = {
    "aten.sin.default": sp.sin, "aten.cos.default": sp.cos, "aten.exp.default": sp.exp,
    "aten.erf.default": sp.erf, "aten.tanh.default": sp.tanh, "aten.neg.default": lambda x: -x,
}
_BINARY = ("aten.add.Tensor", "aten.sub.Tensor", "aten.mul.Tensor", "aten.div.Tensor", "aten.pow.Tensor_Scalar")
TORCH_FUNCTIONS = {name: getattr(torch, name) for name in ("sin", "cos", "exp", "erf", "tanh")}
_COMPARE_NAMES = {ast.Eq: "Eq", ast.NotEq: "Ne", ast.Lt: "Lt", ast.LtE: "Le", ast.Gt: "Gt", ast.GtE: "Ge"}
_GUARD_RELATIONS = {name: getattr(sp, name) for name in ("Eq", "Ne", "Lt", "Le", "Gt", "Ge", "And", "Or", "Not", "Min", "Max")}

def expanded(expression): return sp.expand(sp.expand_trig(sp.expand_power_exp(expression)))
def identity_transport(*moments): return moments
def _lambdify(args, exprs): return sp.lambdify(args, exprs, modules=[TORCH_FUNCTIONS], cse=True)
def _stack_f64(values, device): return torch.stack([torch.as_tensor(v, dtype=torch.float64, device=device) for v in values])
def _is_f64_tensor(value, shape, device, *, reject_grad=True):
    return (isinstance(value, torch.Tensor) and tuple(value.shape) == tuple(shape)
            and value.dtype == torch.float64 and value.device == device and not (reject_grad and value.requires_grad))

def coefficients(expression, dynamic):
    result = {}
    for term in sp.Add.make_args(expanded(expression)):
        number, remainder = term.as_coeff_Mul()
        basis, coeff = remainder.as_independent(*dynamic, as_Add=False)
        result[basis] = result.get(basis, 0) + coeff * number
    return {k: sp.simplify(v) for k, v in result.items() if v != 0}

def _check_tokens(tokens, shapes, device, msg):
    _req(len(tokens) == len(shapes), "wrong token count", ValueError)
    for token, shape in zip(tokens, shapes):
        _req(_is_f64_tensor(token, shape, device), msg, ValueError)
    if tokens:
        ok = torch.isfinite(tokens[0]).all()
        for token in tokens[1:]:
            ok = ok & torch.isfinite(token).all()
        _req(ok.item(), "nonfinite input outside numerical policy", ValueError)

def canonical_placeholder(graph, node, time_axis, name=None):
    order = (time_axis, *(i for i in range(node.meta['val'].ndim) if i != time_axis))
    value = graph.placeholder(name or node.name)
    value.meta = copy.copy(node.meta)
    value.meta['val'] = node.meta['val'].permute(order)
    if time_axis == 0: return value
    restored = graph.call_function(torch.ops.aten.permute.default, (value, tuple(order.index(i) for i in range(len(order)))))
    restored.meta = copy.copy(node.meta)
    return restored

def canonical_output(graph, value, node, time_axis):
    if time_axis == 0: return value
    return graph.call_function(torch.ops.aten.permute.default, (value, (time_axis, *(i for i in range(node.meta['val'].ndim) if i != time_axis))))

def exact_literal(value):
    if type(value) is float:
        _req(math.isfinite(value), "nonfinite literals are outside the real algebra domain")
        return sp.Rational(*value.as_integer_ratio())
    return sp.sympify(value)

@dataclass(frozen=True)
class Indexed:
    value: sp.Expr
    causal: bool = False

@dataclass(frozen=True)
class State:
    moments: torch.Tensor
    started: bool = False
    anchors: torch.Tensor | None = None

class _StreamMetadata:
    def __init__(self, length, features=()):
        self.shape, self.dtype, self.device = (length, *features), torch.float64, torch.device("cpu")
    def size(self, dim=None): return self.shape if dim is None else self.shape[dim]
    def stride(self, dim=None):
        strides = tuple(math.prod(self.shape[i + 1:]) for i in range(len(self.shape)))
        return strides if dim is None else strides[dim]
    def dim(self): return len(self.shape)
    def storage_offset(self): return 0

class _GuardRelations(ast.NodeTransformer):
    @staticmethod
    def _call(name, args): return ast.Call(ast.Name(name, ast.Load()), args, [])
    def visit_Compare(self, node):
        self.generic_visit(node)
        left, conds = node.left, []
        for op, right in zip(node.ops, node.comparators):
            _req(type(op) in _COMPARE_NAMES, "unsupported source guard comparison")
            conds.append(self._call(_COMPARE_NAMES[type(op)], [left, right]))
            left = right
        return self._call("And", conds)
    def visit_BoolOp(self, node):
        self.generic_visit(node)
        return self._call("And" if isinstance(node.op, ast.And) else "Or", node.values)
    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        return self._call("Not", [node.operand]) if isinstance(node.op, ast.Not) else node

def guard_condition(code, arguments, metadata):
    renamed = code.replace("torch.sym_min", "Min").replace("torch.sym_max", "Max")
    tree = ast.fix_missing_locations(_GuardRelations().visit(ast.parse(renamed, mode="eval")))
    return eval(compile(tree, "<source-guard>", "eval"), {"__builtins__": {}},
                {"L": {**arguments, "flat_args": metadata}, **_GUARD_RELATIONS})

class TransportProgram:
    def __init__(self, program):
        self.base, self.state_type = program, type(program.initialize())
        count = len(program.centers)
        coords = program.symbols[1][sum(math.prod(s) for s in program.token_shapes):]
        _req(len(coords) == count, "inconsistent synthesized center coordinates", ValueError)
        if not count:
            self.rows, self.delta, self.expressions = (), (), tuple(program.moments)
            self.nonzero_transfers = [(i, i) for i in range(len(program.moments))]
            self._transport, self._transfer_coefficients = identity_transport, (lambda: (1,) * len(program.moments))
        else:
            delta = sp.symbols(f"delta0:{count}", real=True)
            shift_map = {sym: sym + d for sym, d in zip(coords, delta)}
            moved = [expanded(b.subs(shift_map, simultaneous=True)) for b in program.bases]
            orig, shifted = [coefficients(b, ()) for b in program.bases], [coefficients(b, delta) for b in moved]
            atoms = sorted(set().union(*(set(p) for p in orig + shifted)), key=sp.default_sort_key)
            matrix, rows = sp.Matrix([[p.get(a, 0) for p in orig] for a in atoms]), []
            for expr, parts in zip(moved, shifted):
                try: sol, free = matrix.gauss_jordan_solve(sp.Matrix([parts.get(a, 0) for a in atoms]))
                except ValueError as exc: raise ValueError("synthesized basis is not closed under center translation") from exc
                sol = sol.subs({sym: 0 for sym in free})
                _req(not any(v.free_symbols - set(delta) for v in sol), "transport coefficients depend on discarded historical values", ValueError)
                _req(sp.simplify(expanded(expr - sum(c * b for c, b in zip(sol, program.bases)))) == 0, "transport reconstruction did not prove equality", ValueError)
                rows.append(tuple(sol))
            self.rows, self.delta = tuple(rows), delta
            nz_rows = [(i, nz[0][0], nz[0][1]) for i, row in enumerate(rows)
                       if len(nz := [(col, c) for col, c in enumerate(row) if c != 0]) == 1 and nz[0][1].is_nonzero is True]
            self.nonzero_transfers = [(i, col) for i, col, _ in nz_rows]
            self.expressions = tuple(sum(c * m for c, m in zip(row, program.moments)) for row in rows)
            self._transport = _lambdify((*delta, *program.moments), self.expressions)
            self._transfer_coefficients = _lambdify(delta, tuple(c for _, _, c in nz_rows))
        self._nz_rows = torch.tensor([r for r, _ in self.nonzero_transfers], dtype=torch.long, device=program.device)
        self._nz_cols = torch.tensor([c for _, c in self.nonzero_transfers], dtype=torch.long, device=program.device)
        self._tiny = torch.finfo(torch.float64).tiny

    def initialize(self): return self.base.initialize()

    def _apply_transport(self, old_moments, shifts, underflow_msg, *, check_finite=False):
        moments = _stack_f64(self._transport(*shifts.unbind(), *old_moments.unbind()), self.base.device)
        if check_finite:
            _req(torch.isfinite(moments).all().item(), "nonfinite center transport outside numerical policy", ArithmeticError)
        if self.nonzero_transfers:
            coeff_t = _stack_f64(self._transfer_coefficients(*shifts.unbind()), self.base.device)
            nz_src = old_moments.index_select(0, self._nz_cols) != 0
            underflow = nz_src & ((coeff_t.abs() < self._tiny) | (moments.index_select(0, self._nz_rows).abs() < self._tiny))
            _req(not underflow.any().item(), underflow_msg, ArithmeticError)
        return moments

    @torch.no_grad()
    def step(self, state, *tokens, allow_unverified_numerics=False):
        _req(allow_unverified_numerics, "unverified numerical reassociation: experimental execution requires allow_unverified_numerics=True", ArithmeticError)
        _req(isinstance(state, self.state_type) and type(state.started) is bool, "state must be created by initialize or step", ValueError)
        if not self.base.centers or not state.started:
            return self.base.step(state, *tokens, allow_unverified_numerics=True)
        _check_tokens(tokens, self.base.token_shapes, self.base.device, "tokens must match the captured device and float64 domain")
        for val, size in ((state.moments, len(self.base.bases)), (state.anchors, len(self.base.centers))):
            _req(_is_f64_tensor(val, (size,), self.base.device), "state must match the synthesized device and float64 domain", ValueError)
        _req((torch.isfinite(state.moments).all() & torch.isfinite(state.anchors).all()).item(), "nonfinite state outside numerical policy", ArithmeticError)
        flat = tuple(v for tok in tokens for v in tok.reshape(-1).unbind())
        anchors = _stack_f64(self.base._center_key(*flat), self.base.device)
        _req(torch.isfinite(anchors).all().item(), "nonfinite center transport outside numerical policy", ArithmeticError)
        moments = self._apply_transport(
            state.moments, state.anchors - anchors,
            "center transport underflow entered the subnormal range for a provably nonzero historical moment", check_finite=True)
        return self.base.step(replace(state, moments=moments, anchors=anchors), *tokens, allow_unverified_numerics=True)

    def describe(self):
        result = self.base.describe() | {
            "centering_rule": "A(query)+B(key) = (A(query)+a_current) + (B(key)-a_current); summaries translated when a_current changes",
            "center_policy": "current key coordinate; old moments translated before adding the current token",
            "transport_invariant": "M(a_new) = T(a_old - a_new) M(a_old), proved symbolically over reals",
            "transport_rows": [[str(v) for v in row] for row in self.rows],
            "transport_source": inspect.getsource(self._transport), "nonzero_transport_checks": self.nonzero_transfers,
            "numeric_limit": "translation may still overflow or cancel for unrestricted coordinates; no floating-point error certificate",
        }
        if not self.base.centers: result["transport_identity_size"] = len(self.base.moments)
        return result

def _validate_capture(exported, module, examples, singleton=False):
    _req(all(s.kind.name == "USER_INPUT" for s in exported.graph_signature.input_specs), "lifted parameters, buffers and constants are outside this domain")
    _req(all(s.kind.name == "USER_OUTPUT" for s in exported.graph_signature.output_specs), "mutating source graphs are outside this domain")
    nodes = list(exported.graph.nodes)
    validate_graph_purity(exported.graph, Unsupported)
    output = next(n for n in nodes if n.op == "output").args[0]
    _req(len(output) == 1 and output[0].meta["val"].ndim >= 1, "one tensor output with a leading time axis is required")
    out_shape = output[0].meta["val"].shape
    _req(all(isinstance(s, int) and s >= 1 for s in out_shape[1:]), "output feature dimensions must be positive static integers")
    placeholders = [n for n in nodes if n.op == "placeholder"]
    length = sp.Integer(1) if singleton else sp.Symbol("stream_length", integer=True, positive=True)
    metadata = tuple(_StreamMetadata(length, x.shape[1:]) for x in examples)
    for meta, ex in zip(metadata, examples): meta.device = ex.device
    bound = inspect.signature(module.forward).bind(*metadata)
    bound.apply_defaults()
    if singleton:
        _req(out_shape[0] == 1, "singleton capture must return exactly one token")
    else:
        _req(len(exported.range_constraints) == 1, "dynamic capture must have exactly one time symbol")
        symbol, limits = next(iter(exported.range_constraints.items()))
        _req(limits.lower <= 2 and limits.upper == int_oo, f"capture range does not cover every T >= 2: {limits}")
        _req(all(n.meta["val"].shape[0].node.expr == symbol for n in placeholders), "all inputs must use the same unmodified time symbol")
        _req(out_shape[0] == placeholders[0].meta["val"].shape[0], "output must have one row per input token")
    try:
        for code in exported._guards_code:
            _req(sp.simplify(guard_condition(code, bound.arguments, metadata)) == sp.true,
                 f"source guard not proven for the complete stream domain: {code}")
        graph_module = exported.module()
        graph_module._guards_fn(*metadata)
    except Exception as exc:
        raise Unsupported(f"source guards cannot be established: {exc}") from exc
    return graph_module

class Program:
    def __init__(self, exported, bootstrap, symbols, bases, output, traces, token_shapes, output_shape, centers):
        self.exported, self.device, self.bootstrap = exported, exported.example_inputs[0][0].device, bootstrap
        self.symbols, self.bases, self.output, self.traces = symbols, tuple(bases), output, traces
        self.token_shapes, self.output_shape, self.centers = token_shapes, output_shape, tuple(centers)
        self.math_equivalence = "symbolic reconstruction checked under real arithmetic and the source expression domain"
        self.empirical_numeric = "unverified for this graph and input domain; float64 reassociation can silently change finite outputs"
        self.moments = sp.symbols(f"moment0:{len(bases)}", real=True)
        self._update, self._read = _lambdify(symbols[1], self.bases), _lambdify((*symbols[0], *self.moments), output)
        width = sum(math.prod(shape) for shape in token_shapes)
        self._center_query, self._center_key = _lambdify(symbols[0][:width], tuple(a for a, _ in centers)), _lambdify(symbols[1][:width], tuple(b for _, b in centers))

    def initialize(self):
        return State(torch.zeros(len(self.bases), dtype=torch.float64, device=self.device),
                     anchors=torch.zeros(len(self.centers), dtype=torch.float64, device=self.device))

    @torch.no_grad()
    def step(self, state, *tokens, allow_unverified_numerics=False):
        _req(allow_unverified_numerics, "unverified numerical reassociation: experimental execution requires allow_unverified_numerics=True", ArithmeticError)
        _req(len(tokens) == len(self.token_shapes), "wrong token count", ValueError)
        _req(isinstance(state, State) and type(state.started) is bool, "state must be created by initialize or step", ValueError)
        _req(_is_f64_tensor(state.moments, (len(self.bases),), self.device, reject_grad=False),
             "state must be a float64 vector on the captured device with the synthesized size", ValueError)
        _req(_is_f64_tensor(state.anchors, (len(self.centers),), self.device, reject_grad=False),
             "state anchors must be the synthesized float64 vector on the captured device", ValueError)
        _check_tokens(tokens, self.token_shapes, self.device, "tokens must be float64 tensors on the captured device with the captured feature shapes")
        flat = tuple(v for tok in tokens for v in tok.reshape(-1).unbind())
        key_values = self._center_key(*flat)
        anchors = state.anchors if state.started or not self.centers else _stack_f64(key_values, self.device)
        key_tokens = flat + tuple(v - a for v, a in zip(key_values, anchors.unbind()))
        query_tokens = flat + tuple(v + a for v, a in zip(self._center_query(*flat), anchors.unbind()))
        new_moments = state.moments + _stack_f64(self._update(*key_tokens), self.device)
        result = (_stack_f64(self._read(*query_tokens, *new_moments.unbind()), self.device)
                  if state.started else self.bootstrap(*(tok.unsqueeze(0).contiguous() for tok in tokens))).reshape(self.output_shape)
        _req((torch.isfinite(anchors).all() & torch.isfinite(new_moments).all() & torch.isfinite(result).all()).item(),
             "nonfinite synthesized arithmetic outside numerical policy", ArithmeticError)
        return result, State(new_moments, True, anchors)

    def describe(self):
        n_state = len(self.bases) + len(self.centers)
        return {
            "state_scalars": n_state, "state_bytes": 8 * n_state,
            "moment_scalars": len(self.bases), "anchor_scalars": len(self.centers),
            "centers": [{"query": str(a), "key": str(b)} for a, b in self.centers],
            "centering_rule": "A(query)+B(key) = (A(query)+B(first_key)) + (B(key)-B(first_key)); fixed anchors, no drift guarantee",
            "state_metadata": "one Boolean bootstrap flag, independent of prefix length",
            "source_domain": "T=1 independent source capture; T>=2 dynamic capture with all guards proven on one shared symbolic length",
            "source_guards": self.exported._guards_code, "source_ranges": str(self.exported.range_constraints),
            "token_shapes": self.token_shapes, "output_shape": self.output_shape, "bootstrap_source": self.bootstrap.code,
            "math_equivalence": self.math_equivalence, "empirical_numeric": self.empirical_numeric,
            "basis": [str(x) for x in self.bases], "output": str(self.output), "reductions": self.traces,
            "update_source": inspect.getsource(self._update), "read_source": inspect.getsource(self._read),
            "cost": "fixed by static feature widths and synthesized update/read expressions, independent of prefix length",
        }

class _AlgebraLowerer:
    """Symbolic causal-contraction lowerer from exported FX graph to online moments."""

    def __init__(self, placeholders, token_shapes, device, term_budget):
        self.offsets = tuple(sum(math.prod(s) for s in token_shapes[:i]) for i in range(len(token_shapes)))
        self.symbols = tuple([sp.Symbol(f"{ax}{i}", real=True) for i in range(sum(math.prod(s) for s in token_shapes))] for ax in ("q", "k"))
        self.raw_symbols = tuple(set(group) for group in self.symbols)
        self.inputs = {n: i for i, n in enumerate(placeholders)}
        self.time_size = placeholders[0].meta["val"].shape[0]
        self.device, self.term_budget = device, term_budget
        self.bases, self.traces, self.centers = [], [], []
        self._memo = {}

    @staticmethod
    def shape(node):
        val = node.meta.get("val")
        _req(isinstance(val, torch.Tensor), f"shape-dependent scalar or non-tensor graph value: {node.name}")
        return val.shape

    def child_axes(self, node, axes):
        if not isinstance(node, torch.fx.Node):
            return ()
        dims = self.shape(node)
        return tuple(None if size == 1 else ax for size, ax in zip(dims, axes[len(axes) - len(dims):]))

    def center_argument(self, value):
        if not (value.free_symbols & self.raw_symbols[0]) or not (value.free_symbols & self.raw_symbols[1]):
            return value
        query, key = sp.Integer(0), sp.Integer(0)
        for term in sp.Add.make_args(value):
            if term.free_symbols <= self.raw_symbols[0]:
                query += term
            elif term.free_symbols <= self.raw_symbols[1]:
                key += term
            else:
                return value
        if (query, key) not in self.centers:
            idx = len(self.centers)
            self.centers.append((query, key))
            self.symbols[0].append(sp.Symbol(f"centered_q{idx}", real=True))
            self.symbols[1].append(sp.Symbol(f"centered_k{idx}", real=True))
        idx = self.centers.index((query, key))
        return self.symbols[0][len(self.raw_symbols[0]) + idx] + self.symbols[1][len(self.raw_symbols[1]) + idx]

    def contract(self, value, source):
        _req(value.causal, f"{source}: reduction has no causal domain")
        terms = sp.Add.make_args(expanded(value.value))
        _req(len(terms) <= self.term_budget, "finite expansion budget exceeded")
        groups = {}
        for term in terms:
            key, query = term.as_independent(*self.symbols[0], as_Add=False)
            _req(key.free_symbols <= set(self.symbols[1]) and query.free_symbols <= set(self.symbols[0]),
                 f"{source}: no finite separation under the current algebra rules: {term}")
            groups[key] = groups.get(key, 0) + query
        _req(sp.simplify(value.value - sum(k * q for k, q in groups.items())) == 0, "algebra reconstruction did not prove equality")
        result = sp.Integer(0)
        for key in sorted(groups, key=sp.default_sort_key):
            if key not in self.bases:
                self.bases.append(key)
            result += groups[key] * sp.Symbol(f"moment{self.bases.index(key)}", real=True)
        self.traces.append({"node": source, "integrand": str(value.value), "rule": "sum(j <= t, a(t)*b(j)) = a(t)*prefix_sum(b)(t)"})
        return Indexed(result)

    def reduce_axis(self, size, term_fn, query_ok, name, static_msg, time_msg):
        if isinstance(size, int):
            terms = [term_fn(i) for i in range(size)]
            _req(terms and len({t.causal for t in terms}) == 1, static_msg)
            return Indexed(sum(t.value for t in terms), terms[0].causal)
        _req(size == self.time_size and query_ok, time_msg)
        return self.contract(term_fn("k"), name)

    def lower(self, node, axes):
        key = (node, axes)
        if key in self._memo:
            return self._memo[key]
        res = self._lower_uncached(node, axes)
        self._memo[key] = res
        return res

    def _lower_matmul(self, node, args, kw, axes):
        ls, rs = self.shape(args[0]), self.shape(args[1])
        _req(min(len(ls), len(rs)) >= 1 and max(len(ls), len(rs)) >= 2 and not kw, "contraction requires matrices or a matrix and a vector")
        lv, rv = len(ls) == 1, len(rs) == 1
        vec, size, batches = lv or rv, ls[-1], axes[:-1 if (lv or rv) else -2]
        _req(rs[-1 if rv else -2] == size, "contraction dimensions do not agree")
        def batch_idx(dims):
            _req(len(dims) <= len(batches), "matrix batch rank exceeds the output rank")
            return tuple(0 if d == 1 else idx for d, idx in zip(dims, batches[len(batches) - len(dims):]))
        def product(idx):
            a = self.lower(args[0], (idx,) if lv else batch_idx(ls[:-2]) + (axes[-1 if vec else -2], idx))
            b = self.lower(args[1], (idx,) if rv else batch_idx(rs[:-2]) + (idx, axes[-1]))
            return Indexed(a.value * b.value, a.causal or b.causal)
        return self.reduce_axis(size, product, axes[-1 if vec else -2] == "q", node.name,
                                "feature contraction must have a common domain", "time contraction must retain the query axis")

    def _lower_uncached(self, node, axes):
        if isinstance(node, (int, float)):
            return Indexed(exact_literal(node))
        if node in self.inputs:
            _req(len(axes) == len(self.shape(node)) and axes[0] in ("q", "k"), "input index cannot be assigned to query or key")
            feature = 0
            for size, coord in zip(self.shape(node)[1:], axes[1:]):
                coord = 0 if size == 1 else coord
                _req(isinstance(coord, int) and 0 <= coord < size, "input feature index must be static")
                feature = feature * size + coord
            return Indexed(self.symbols[axes[0] == "k"][self.offsets[self.inputs[node]] + feature])
        _req(node.op == "call_function", f"unsupported graph node: {node.op}")
        op, args, kw = str(node.target), node.args, node.kwargs
        if op in ("aten.ones.default", "aten.zeros.default", "aten.full.default"):
            meta = node.meta["val"]
            _req(meta.dtype == torch.float64 and meta.device == self.device and meta.layout == torch.strided, "constant tensor factories require float64 strided output on the captured device")
            val = args[1] if op == "aten.full.default" else int(op == "aten.ones.default")
            _req(type(val) in (int, float) and math.isfinite(val), "constant tensor fill must be a finite literal")
            _req(not (isinstance(val, float) and val == 0 and math.copysign(1., val) < 0), "signed-zero tensor fill requires a separate numerical contract")
            return Indexed(exact_literal(val))
        if op == "aten.pow.Scalar":
            _req(type(args[0]) in (int, float), "scalar power base must be a finite positive literal")
            base, exp = exact_literal(args[0]), self.lower(args[1], self.child_axes(args[1], axes))
            _req(not kw and not base.free_symbols and base.is_positive is True and not exp.causal, "scalar power requires a positive literal base and unmasked exponent")
            return Indexed(base ** self.center_argument(exp.value))
        if op == "aten.unsqueeze.default":
            return self.lower(args[0], axes[:(d := args[1] % len(axes))] + axes[d + 1:])
        if op == "aten.slice.Tensor":
            _req(tuple(args[2:]) in ((0, 9223372036854775807), (0, 9223372036854775807, 1)), "only identity slices are supported")
            return self.lower(args[0], axes)
        if op == "aten.select.int":
            dim = args[1] % len(self.shape(args[0]))
            size = self.shape(args[0])[dim]
            _req(isinstance(size, int), "time selection is outside the causal contraction domain")
            return self.lower(args[0], axes[:dim] + (args[2] % size,) + axes[dim:])
        if op in PERMUTE:
            if op in ("aten.t.default", "aten.numpy_T.default"):
                _req(len(axes) == 2, "t requires rank two")
            perm = permutation(node, Unsupported)
            return self.lower(args[0], tuple(axes[perm.index(i)] for i in range(len(axes))))
        if op == "aten.tril.default":
            _req(axes[-2:] == ("q", "k") and tuple(self.shape(node))[-2:] == (self.time_size, self.time_size) and (len(args) <= 1 or args[1] == 0), "tril requires query/key axes and diagonal zero")
            return Indexed(self.lower(args[0], axes).value, True)
        if op == "aten.sum.dim_IntList":
            dims = tuple(d % len(self.shape(args[0])) for d in args[1])
            _req(len(dims) == 1 and not kw, "sum requires one axis and no dtype override")
            dim = dims[0]
            mapped = axes if (len(args) > 2 and args[2]) else axes[:dim] + (None,) + axes[dim:]
            return self.reduce_axis(self.shape(args[0])[dim], lambda idx: self.lower(args[0], mapped[:dim] + (idx,) + mapped[dim + 1:]),
                                    "q" in mapped, node.name, "static sum must have a common domain", "time reduction must retain the query axis")
        if op in ("aten.matmul.default", "aten.mv.default", "aten.mm.default", "aten.bmm.default"):
            return self._lower_matmul(node, args, kw, axes)
        _req(op in UNARY or op in _BINARY, f"missing export operator semantics: {op}")
        vals = [self.lower(a, self.child_axes(a, axes)) for a in args[:2]]
        a = vals[0]
        if op in UNARY:
            _req(not a.causal, "nonlinear operation after causal masking is not normalized")
            return Indexed(UNARY[op](self.center_argument(a.value) if op in ("aten.sin.default", "aten.cos.default", "aten.exp.default") else a.value))
        b = vals[1]
        _req(not kw or (op in ("aten.add.Tensor", "aten.sub.Tensor") and set(kw) == {"alpha"}), f"unsupported operator options: {op} {kw}")
        if op in ("aten.add.Tensor", "aten.sub.Tensor"):
            _req(a.causal == b.causal, "addition mixes masked and unmasked domains")
            return Indexed(a.value + (1 if op == "aten.add.Tensor" else -1) * exact_literal(kw.get("alpha", 1)) * b.value, a.causal)
        if op == "aten.mul.Tensor":
            return Indexed(a.value * b.value, a.causal or b.causal)
        _req(not (a.causal or b.causal), "division or power after masking is outside the domain")
        if op == "aten.div.Tensor":
            return Indexed(a.value / b.value)
        _req(b.value.is_Integer and 0 <= b.value <= self.term_budget, "nonnegative integer power exceeds the registered expansion resource budget")
        return Indexed(self.center_argument(a.value) ** b.value)


def synthesize(module, examples, term_budget=64):
    _req(examples and all(x.ndim >= 1 and x.dtype == torch.float64 and x.device.type in ("cpu", "cuda") and x.device == examples[0].device and not x.requires_grad for x in examples),
         "domain requires float64 streams on one CPU or CUDA device with a leading time axis")
    _req(all(x.shape[0] == examples[0].shape[0] for x in examples) and len(examples[0]) >= 2, "streams must have equal length >= 2 for dynamic export")
    _req(all(s >= 1 for x in examples for s in x.shape[1:]), "feature dimensions must be nonempty")
    _req(all(x.is_contiguous() and x.storage_offset() == 0 for x in examples), "source domain requires contiguous streams with storage_offset=0")
    _req(len({x.untyped_storage().data_ptr() for x in examples}) == len(examples), "source domain requires independent input storage; aliasing examples are not supported")
    time = torch.export.Dim("time", min=2)
    try:
        with torch.no_grad():
            exported = export_forward(module, examples, dynamic_shapes=tuple({0: time} for _ in examples))
            singleton = export_forward(module, tuple(x[:1].clone() for x in examples))
    except Exception as exc:
        raise Unsupported(f"source capture cannot establish the stream domain: {exc}") from exc
    _validate_capture(exported, module, examples)
    bootstrap = _validate_capture(singleton, module, examples, singleton=True)
    placeholders = [n for n in exported.graph.nodes if n.op == "placeholder"]
    _req(len(placeholders) == len(examples) and all(s.kind.name == "USER_INPUT" for s in exported.graph_signature.input_specs),
         "lifted parameters, buffers and constants are outside this domain")
    token_shapes = tuple(tuple(x.shape[1:]) for x in examples)
    lowerer = _AlgebraLowerer(placeholders, token_shapes, examples[0].device, term_budget)
    output = next(n for n in exported.graph.nodes if n.op == "output").args[0]
    output_shape = tuple(lowerer.shape(output[0])[1:])
    _req(tuple(next(n for n in singleton.graph.nodes if n.op == "output").args[0][0].meta["val"].shape[1:]) == output_shape,
         "singleton and dynamic output feature shapes must agree")
    exprs = [lowerer.lower(output[0], ("q", *coords)) for coords in itertools.product(*(range(s) for s in output_shape))]
    _req(not any(e.causal for e in exprs) and lowerer.traces, "output must contain a proven causal reduction")
    return Program(exported, bootstrap, lowerer.symbols, lowerer.bases, tuple(e.value for e in exprs),
                   lowerer.traces, token_shapes, output_shape, lowerer.centers)
