"""Classify captured attention arithmetic, solve/summary/history regions, and tensor recurrences."""
from dataclasses import replace
import inspect, math
from types import SimpleNamespace
import torch
from torch.fx import Graph, GraphModule, Node

from infergen.compiler.capture import algebra_core
from infergen.compiler.capture.algebra_core import TransportProgram, Unsupported, _is_f64_tensor, _lambdify, _req, _stack_f64
from infergen.compiler.analysis.stream_rules import stream_axis
from infergen.ir import AttentionRegion, ConvolutionRegion, CumulativeRegion, DelayRegion, SolveRegion, SummaryRegion

_PRODUCTS = {'aten.matmul.default', 'aten.bmm.default'}
_PADS = {'aten.pad.default', 'aten.constant_pad_nd.default'}
_ATTN_TRANSPARENT = {'aten.to.dtype', 'aten._to_copy.default', 'aten.view.default', 'aten.reshape.default', 'aten.clone.default', 'aten.masked_fill.Scalar', 'aten.masked_fill.Tensor'}
_HISTORY_PASSTHROUGH = {'aten.clone.default', 'aten.contiguous.default', 'aten._to_copy.default', 'aten.to.dtype', 'aten.to.device', 'aten.to.dtype_layout'}
_CUMULATIVE_DTYPES = {torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float16, torch.bfloat16, torch.float32, torch.float64}

def _shape(node): return tuple(v.node.expr if isinstance(v, torch.SymInt) else v for v in node.meta['val'].shape)
def _str_shape(tensor): return tuple(map(str, tensor.shape))
def _schema_options(node): return dict(zip((a.name for a in node.target._schema.arguments), node.args)) | dict(node.kwargs)
def _is_prefix_slice(node):
    return (str(node.target) == 'aten.slice.Tensor' and not node.kwargs and len(node.args) in (4, 5)
            and node.args[2] in (0, None) and (len(node.args) == 4 or node.args[4] == 1))

def _replay_layout(tensor, layout):
    for hop in reversed(layout): tensor = hop.target(tensor, *hop.args[1:], **hop.kwargs)
    return tensor

def _single_stream_axis(node, *, floating=True):
    tensor = node.meta.get('val')
    if not isinstance(tensor, torch.Tensor) or (floating and not tensor.is_floating_point()): return None
    dynamic = [i for i, d in enumerate(tensor.shape) if isinstance(d, torch.SymInt)]
    return dynamic[0] if len(dynamic) == 1 else None

def _stream_ancestors(node, extent, *, floating=True):
    pending, ancestors, layouts = [node], set(), {}
    while pending:
        cur = pending.pop()
        if cur in ancestors: continue
        ancestors.add(cur)
        pending.extend(cur.all_input_nodes)
        ax = _single_stream_axis(cur, floating=floating)
        if ax is not None and str(cur.meta['val'].shape[ax]) == str(extent): layouts[cur] = (ax, 1, 1)
    return ancestors, layouts

def _lift_frontier(root, frontier_axis, non_stream_msg):
    graph, env, frontier, axes = Graph(), {}, [], []
    def visit(value):
        if value not in env:
            ax = frontier_axis(value)
            if ax is not None:
                frontier.append(value)
                axes.append(ax)
                env[value] = algebra_core.canonical_placeholder(graph, value, ax)
            elif value.op == 'call_function': env[value] = graph.node_copy(value, visit)
            else: raise Unsupported(non_stream_msg(value))
        return env[value]
    return graph, env, frontier, axes, visit(root)

def _identity(node, region):
    if not isinstance(node, Node) or str(node.target) not in ('aten.eye.default', 'aten.eye.m'): return False
    sizes, meta = node.args[:2] if str(node.target) == 'aten.eye.m' else node.args[:1], node.meta['val']
    return (bool(sizes) and all(isinstance((v := s.meta.get('val') if isinstance(s, Node) else s), torch.SymInt) and v.node.expr == region.symbol for s in sizes)
            and _shape(node) == (region.symbol, region.symbol) and meta.dtype in (torch.float32, torch.float64) and meta.device == region.input_meta.device)

def _kernel(node, region, available):
    opts = _schema_options(node)
    _req(opts.get('upper') is False and opts.get('left', True) is True and type(opts.get('unitriangular', False)) is bool, 'Solve requires upper=False and left=True')
    system, rhs = node.args[:2]
    _req(rhs in available and rhs.meta['val'].ndim >= 2 and stream_axis(region, rhs) == rhs.meta['val'].ndim - 2, 'Solve RHS must be an available stream with time on the row axis')
    _req(isinstance(system, Node) and str(system.target) == 'aten.add.Tensor' and len(system.args) == 2 and system.kwargs.get('alpha', 1) == 1 and not (set(system.kwargs) - {'alpha'}), 'Solve matrix must be eye(T) + tril(kernel, -1)')
    left, right = system.args
    lower = right if _identity(left, region) else left if _identity(right, region) else None
    _req(isinstance(lower, Node) and str(lower.target) == 'aten.tril.default' and len(lower.args) in (1, 2) and not (set(lower.kwargs) - {'diagonal'}), 'Solve matrix needs an original eye(T) and explicit strict lower triangle')
    diag = lower.args[1] if len(lower.args) == 2 else lower.kwargs.get('diagonal', 0)
    _req(type(diag) is int and diag == -1, 'Solve history requires tril(kernel, diagonal=-1)')
    kernel = lower.args[0]
    _req(isinstance(kernel, Node) and _shape(kernel)[-2:] == (region.symbol, region.symbol)
         and all(type(s) is int and s >= 1 for s in _shape(kernel)[:-2])
         and _shape(lower) == _shape(kernel) == _shape(system) and stream_axis(region, node) == node.meta['val'].ndim - 2
         and all(v.meta['val'].dtype == node.meta['val'].dtype and v.meta['val'].device == region.input_meta.device for v in (kernel, lower, system, rhs, node)),
         'Solve must preserve static batches of square float32/float64 time domains on the input device')
    return kernel, rhs

def synthesize_solve(region, node, available, examples, term_budget):
    kernel, rhs = _kernel(node, region, available)
    def frontier_axis(value):
        if value not in available: return None
        ax = stream_axis(region, value)
        _req(ax is not None, 'Solve frontier requires one canonical time axis')
        return ax
    graph, _env, frontier, frontier_axes, lifted_kernel = _lift_frontier(
        kernel, frontier_axis, lambda v: f'Solve kernel retains an unsupported source {v.name}')
    out_axis = stream_axis(region, node)
    unknown = algebra_core.canonical_placeholder(graph, node, out_axis, 'unknown_solution')
    action = graph.call_function(torch.ops.aten.matmul.default, (graph.call_function(torch.ops.aten.tril.default, (lifted_kernel, 0)), unknown))
    graph.output(algebra_core.canonical_output(graph, action, node, out_axis))
    graph.lint()
    module = GraphModule(torch.nn.Module(), graph)
    source_examples = tuple(examples[v].movedim(stream_axis(region, v), 0).to(torch.float64).clone(memory_format=torch.contiguous_format) for v in (*frontier, node))
    program = TriangularProgram(TransportProgram(algebra_core.synthesize(module, source_examples, term_budget=term_budget)))
    return program, dict(frontier=frontier, rhs=rhs, source=module.code, frontier_axes=tuple(frontier_axes),
                         output_axis=out_axis, rhs_axis=stream_axis(region, rhs),
                         proof='original eye(T) + tril(kernel,-1), upper=False, left=True; one shared time symbol')

class TriangularProgram:
    def __init__(self, transport):
        self.transport, self.base = transport, transport.base
        base = self.base
        self.known_shapes, self.output_shape = base.token_shapes[:-1], base.token_shapes[-1]
        _req(bool(self.output_shape) and base.output_shape == self.output_shape, 'Solve action must preserve the fixed RHS feature width')
        self.known_width = sum(math.prod(shape) for shape in self.known_shapes)
        width = self.known_width + math.prod(self.output_shape)
        unknown_q, unknown_k = set(base.symbols[0][self.known_width:width]), tuple(base.symbols[1][self.known_width:width])
        _req(not any(v.free_symbols & unknown_q for v in base.output), 'Historical kernel read depends on the current unknown solution')
        _req(not any((a.free_symbols | b.free_symbols) & (unknown_q | set(unknown_k)) for a, b in base.centers), 'Solve centering depends on the current unknown solution')
        for basis in base.bases:
            poly = basis.as_poly(*unknown_k)
            _req(poly is not None and poly.total_degree() <= 1 and poly.TC().is_zero is True, 'Solve updates must be homogeneous linear functions of historical solutions')
        self._key_centers = _lambdify(base.symbols[1][:self.known_width], tuple(b for _, b in base.centers))
        self._query_centers = _lambdify(base.symbols[0][:self.known_width], tuple(a for a, _ in base.centers))
        self._read_history = _lambdify((*base.symbols[0][:self.known_width], *base.symbols[0][width:], *base.moments), base.output)

    def initialize(self): return self.base.initialize()

    @torch.no_grad()
    def step(self, state, *tokens, rhs, allow_unverified_numerics=False):
        _req(allow_unverified_numerics, 'Unverified solve regrouping requires explicit research opt-in', ArithmeticError)
        _req(isinstance(state, self.transport.state_type) and type(state.started) is bool, 'Solve state must be generated by initialize or step', ValueError)
        _req(len(tokens) == len(self.known_shapes), 'Wrong solve feature count', ValueError)
        rhs, dev = torch.broadcast_to(rhs, self.output_shape), self.base.device
        checked_vals = (*zip(tokens, self.known_shapes), (rhs, self.output_shape),
                        (state.moments, (len(self.base.bases),)), (state.anchors, (len(self.base.centers),)))
        for val, shape in checked_vals:
            _req(_is_f64_tensor(val, shape, dev), 'Solve values must match the captured device and float64 domain', ValueError)
        in_ok = torch.isfinite(checked_vals[0][0]).all()
        for val, _ in checked_vals[1:]:
            in_ok = in_ok & torch.isfinite(val).all()
        _req(in_ok.item(), 'Nonfinite solve input or state', ArithmeticError)
        flat = tuple(v for tok in tokens for v in tok.reshape(-1).unbind())
        key_centers = self._key_centers(*flat)
        anchors = _stack_f64(key_centers, dev) if self.base.centers else state.anchors
        moments = (self.transport._apply_transport(state.moments, state.anchors - anchors, 'Solve center transport underflowed a provably nonzero historical moment')
                   if state.started and self.base.centers else state.moments)
        if state.started:
            query = flat + tuple(v + a for v, a in zip(self._query_centers(*flat), anchors.unbind()))
            solved = rhs - _stack_f64(self._read_history(*query, *moments.unbind()), dev).reshape(self.output_shape)
        else:
            solved = rhs.clone()
        actual_key = flat + tuple(solved.reshape(-1).unbind()) + tuple(v - a for v, a in zip(key_centers, anchors.unbind()))
        new_moments = moments + _stack_f64(self.base._update(*actual_key), dev)
        _req((torch.isfinite(anchors).all() & torch.isfinite(moments).all()
              & torch.isfinite(solved).all() & torch.isfinite(new_moments).all()).item(),
             'Nonfinite generated solve arithmetic', ArithmeticError)
        return solved, self.transport.state_type(new_moments, True, anchors)

    def describe(self):
        result = self.transport.describe()
        for name in ('bootstrap_source', 'source_guards', 'source_ranges', 'read_source', 'reductions', 'token_shapes'):
            result['auxiliary_' + name] = result.pop(name)
        result['history_read_expression'] = result.pop('output')
        return result | dict(
            source_equation='(I + tril(K,-1)) y = rhs',
            derivation_graph='inclusive tril(K,0) @ anonymous_unknown is only an auxiliary graph for basis synthesis',
            source_domain='original Forward guards are checked by state_graph; auxiliary guards describe the extracted kernel action',
            math_equivalence='auxiliary kernel reconstruction plus the proved unit-lower row equation under real arithmetic',
            state_invariant='after commit t, moments equal sum over s<=t of bases(features_s, y_s) in the current anchor coordinates; y_s is the generated float64 solve value with the captured source equation and first-row semantics',
            solve_order='transport old history; read only s<t; y_t=rhs_t-history; update using actual y_t',
            first_token='empty strict lower history, dynamic y_0=rhs_0; outer state_graph independently returns the original singleton output; no inclusive bootstrap or fake-zero update',
            generated_history_read_source=inspect.getsource(self._read_history),
            known_feature_shapes=self.known_shapes, generated_unknown_shape=self.output_shape,
            read_independent_of_current_unknown=True, centers_independent_of_unknown=True, update_homogeneous_linear_in_solved_history=True,
            numeric_limit='real-arithmetic solve identity only; solve history uses float64 generated values before original-dtype readout rounding, and may differ from native triangular-solve')

def _walk_targets(start, targets, backward=True, *, first=False, allow=None):
    pending, seen, found = [start], set(), set()
    while pending:
        cur = pending.pop()
        if cur in seen: continue
        seen.add(cur)
        if str(cur.target) in targets:
            if first: return cur
            found.add(cur)
        elif allow(cur) if allow is not None else cur.op == 'call_function':
            pending.extend(cur.all_input_nodes if backward else cur.users)
    return None if first else (next(iter(found)) if len(found) == 1 else None)

def projection_regions(graph, modules):
    def projection(value):
        linear = _walk_targets(value, {'aten.linear.default'})
        if linear is None or len(linear.args) < 2 or linear.args[1].op != 'get_attr' or not str(linear.args[1].target).endswith('.weight'):
            return None
        path = str(linear.args[1].target).removesuffix('.weight')
        return path if type(modules.get(path)) is torch.nn.Linear else None

    result, nodes = {}, {n.name: n for n in graph.graph.nodes}
    for sig in attention_signatures(graph):
        if sig['kind'] != 'dense': continue
        node = nodes[sig['node']]
        if sig['arithmetic'] == 'SDPA':
            query, key, value = node.args[:3]
            output = _walk_targets(next(iter(node.users)), {'aten.linear.default'}, False) if len(node.users) == 1 else None
        else:
            scores, mixed = _walk_targets(node.args[0], _PRODUCTS), _walk_targets(node, _PRODUCTS, False)
            if scores is None or mixed is None: continue
            query, key, value, output = scores.args[0], scores.args[1], mixed.args[1], _walk_targets(mixed, {'aten.linear.default'}, False)
        if output is None: continue
        paths = [projection(item) for item in (query, key, value, output)]
        parents = {p.rpartition('.')[0] for p in paths if p is not None}
        if len(set(paths)) != 4 or any(p is None for p in paths) or len(parents) != 1: continue
        parent, q_shape = parents.pop(), getattr(query.meta.get('val'), 'shape', ())
        if not q_shape or type(q_shape[-1]) is not int or q_shape[-1] <= 0: continue
        aliases = dict(zip(('q_proj', 'k_proj', 'v_proj', 'o_proj'), (p.rpartition('.')[2] for p in paths)))
        if len(q_shape) == 3 or any(k != v for k, v in aliases.items()) or not hasattr(modules[parent], 'head_dim'):
            inputs = {_walk_targets(item, {'aten.linear.default'}).args[0] for item in (query, key, value)}
            if len(inputs) != 1: continue
            hidden, members, pending = inputs.pop(), set(), [output]
            while pending:
                item = pending.pop()
                if item is not hidden and item.op == 'call_function' and item not in members:
                    members.add(item)
                    pending.extend(item.all_input_nodes)
            result[(parent, output.name)] = AttentionRegion(parent, q_shape[-1], tuple(aliases.items()),
                                                            tuple(sorted(item.name for item in members)), hidden.meta['val'].ndim)
    return result

def attention_signatures(graph):
    from infergen.compiler.capture.loops import scan_region
    product = lambda start, bwd: _walk_targets(start, _PRODUCTS, bwd, first=True, allow=lambda v: (
        v is start or torch.Tag.pointwise in getattr(v.target, 'tags', ()) or str(v.target) in _ATTN_TRANSPARENT))
    result = []
    for node in graph.graph.nodes:
        if (boundary := scan_region(node)) is not None:
            result.append(dict(kind='recurrence', node=node.name, state_shapes=[[str(d) for d in v.meta['val'].shape] for v in boundary.initial]))
        elif str(node.target) in ('aten.scaled_dot_product_attention.default', 'aten._scaled_dot_product_attention_math.default'):
            result.append(dict(kind='dense', node=node.name, arithmetic='SDPA'))
        elif str(node.target) in ('aten.softmax.int', 'aten._softmax.default'):
            val = node.meta.get('val')
            if (isinstance(val, torch.Tensor) and val.ndim >= 3 and node.args[1] in (-1, val.ndim - 1)
                    and isinstance(val.shape[-1], torch.SymInt) and product(node.args[0], True) is not None and product(node, False) is not None):
                result.append(dict(kind='dense', node=node.name, arithmetic='key-token softmax', shape=[str(d) for d in val.shape]))
    return result

def slice_frame(node):
    if str(node.target) != 'aten.slice.Tensor' or len(node.args) not in (4, 5) or node.kwargs: return None
    padded, axis, start, _stop, *step = node.args
    axis, start, layout = axis % padded.meta['val'].ndim, 0 if start is None else start, []
    while isinstance(padded, Node):
        name, args, rank = str(padded.target), padded.args, padded.meta['val'].ndim
        if _is_prefix_slice(padded) and _str_shape(padded.meta['val']) == _str_shape(args[0].meta['val']):
            padded = args[0]
            continue
        if name == 'aten.permute.default': order = [d % rank for d in args[1]]
        elif name == 'aten.transpose.int':
            order, a, b = list(range(rank)), args[1] % rank, args[2] % rank
            order[a], order[b] = order[b], order[a]
        elif name in ('aten.t.default', 'aten.t') and rank == 2: order = [1, 0]
        elif name == 'aten.numpy_T.default': order = list(reversed(range(rank)))
        elif name == 'aten.unsqueeze.default':
            inserted = args[1] % rank
            if axis == inserted: return None
            order = [i - int(i > inserted) for i in range(rank)]
        elif name in ('aten.squeeze.dim', 'aten.squeeze.dims', 'aten.select.int'):
            before = args[0].meta['val'].shape
            removed = {d % len(before) for d in (args[1] if name == 'aten.squeeze.dims' else [args[1]])}
            if any(type(before[d]) is not int or before[d] != 1 for d in removed) or (name == 'aten.select.int' and args[2] not in (0, -1)): return None
            order = [i for i in range(len(before)) if i not in removed]
        else: break
        layout.append(padded)
        axis, padded = order[axis], args[0]
    return None if (step and step != [1] or type(start) is not int) else (padded, axis, start, tuple(layout))

def delay_region(node, *, source_bound=None):
    def static(value):
        if source_bound is not None: return source_bound(value)
        if isinstance(value, Node):
            if value.op == 'get_attr': return True
            schema = getattr(value.target, '_schema', None)
            return (value.op == 'call_function' and schema is not None
                    and not any(a.alias_info is not None and a.alias_info.is_write for a in schema.arguments)
                    and not any('nondeterministic' in str(t) for t in getattr(value.target, 'tags', ()))
                    and static(value.args) and static(value.kwargs))
        if isinstance(value, (list, tuple, dict)):
            return all(static(v) for v in (value.values() if isinstance(value, dict) else value))
        return not isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool))

    def constant_padding(value):
        if not isinstance(value, Node): return None
        if str(value.target) == 'aten.cat.default' and not value.kwargs and len(value.args) in (1, 2):
            parts = value.args[0]
            if not isinstance(parts, (list, tuple)) or len(parts) != 2 or not all(isinstance(p, Node) for p in parts): return None
            head, source = parts
            zero = str(head.target) in ('aten.zeros.default', 'aten.zeros_like.default', 'aten.new_zeros.default')
            if str(head.target) == 'aten.full.default':
                fv = head.args[1] if len(head.args) > 1 else head.kwargs.get('fill_value')
                zero = type(fv) in (int, float) and fv == 0
            shape, head_val = source.meta['val'].shape, head.meta['val']
            axis = (value.args[1] if len(value.args) == 2 else 0) % len(shape)
            if (not (zero or static(head)) or head_val.ndim != len(shape) or any(type(d) is not int for d in head_val.shape)
                    or head_val.shape[axis] <= 0 or head_val.dtype != source.meta['val'].dtype
                    or any(str(a) != str(b) for i, (a, b) in enumerate(zip(head_val.shape, shape)) if i != axis)): return None
            lag, right = head_val.shape[axis], 0
            if _is_prefix_slice(source) and source.args[1] % len(shape) == axis and type(source.args[3]) is int and source.args[3] == -lag:
                source, right = source.args[0], -lag
            return source, [0] * (2 * (len(shape) - axis) - 2) + [lag, right], 0, None if zero else head
        if str(value.target) not in _PADS: return None
        opts = _schema_options(value)
        padding, source, fill = opts.get('pad'), opts.get('self', opts.get('input')), opts.get('value')
        if (opts.get('mode', 'constant') != 'constant' or (fill is not None and type(fill) not in (int, float))
                or not isinstance(source, Node) or not isinstance(source.meta.get('val'), torch.Tensor)
                or not isinstance(padding, (list, tuple)) or len(padding) % 2
                or len(padding) > 2 * source.meta['val'].ndim or any(type(v) is not int for v in padding)): return None
        if _is_prefix_slice(source) and type(source.args[1]) is int and type(source.args[3]) is int and source.args[3] < 0:
            pair = source.meta['val'].ndim - 1 - source.args[1] % source.meta['val'].ndim
            if 2 * pair + 1 < len(padding) and padding[2 * pair] == -source.args[3] and padding[2 * pair + 1] == 0:
                padding, source = list(padding), source.args[0]
                padding[2 * pair + 1] = -padding[2 * pair]
        return source, padding, 0 if fill is None else fill, None

    layout, padded = (), constant_padding(node)
    if padded is not None:
        source, padding, fill, prefix = padded
        pairs = [(i, a) for i, (a, b) in enumerate(zip(padding[::2], padding[1::2])) if a > 0 and b == -a]
        if len(pairs) != 1: return None
        pair, lag = pairs[0]
        shape, axis = source.meta['val'].shape, len(source.meta['val'].shape) - 1 - pair
    elif str(node.target) == 'aten.slice.Tensor' and len(node.args) >= 4 and not node.kwargs:
        frame = slice_frame(node)
        boundary = None if frame is None else constant_padding(frame[0])
        if boundary is None: return None
        _, axis, start, layout = frame
        source, padding, fill, prefix = boundary
        shape = source.meta['val'].shape
        axis %= len(shape)
        pair = len(shape) - 1 - axis
        if 2 * pair + 1 >= len(padding) or padding[2 * pair + 1] != 0 or not 0 <= start <= padding[2 * pair]: return None
        lag = padding[2 * pair] - start
    else: return None
    if (any(v for i, v in enumerate(padding) if i // 2 != pair)
            or _str_shape(node.meta['val']) != _str_shape(_replay_layout(source.meta['val'], layout))
            or not isinstance(shape[axis], torch.SymInt)): return None
    return DelayRegion(node, source, axis, lag, fill, prefix, layout)

def causal_convolution(node):
    if str(node.target) not in ('aten.conv1d.default', 'aten.convolution.default'): return None
    opts = _schema_options(node)
    source, weight, bias = opts.get('input'), opts.get('weight'), opts.get('bias')
    if not isinstance(source, Node) or not isinstance(weight, Node): return None
    x, w = source.meta.get('val'), weight.meta.get('val')
    if (not isinstance(x, torch.Tensor) or not isinstance(w, torch.Tensor) or x.ndim != 3 or w.ndim != 3
            or x.shape[0] != 1 or any(type(d) is not int for d in w.shape) or not isinstance(x.shape[2], torch.SymInt)): return None
    seq = lambda k, d: tuple(v) if isinstance((v := opts.get(k, d)), (list, tuple)) else (v,)
    dilation = seq('dilation', (1,))
    if len(dilation) != 1 or type(dilation[0]) is not int or dilation[0] < 1: return None
    history, padding = (w.shape[2] - 1) * dilation[0], seq('padding', (0,))
    if padding == (0,) and history:
        if str(source.target) not in _PADS: return None
        pad = _schema_options(source)
        if tuple(pad.get('pad', ())) != (history, 0) or pad.get('mode', 'constant') != 'constant' or pad.get('value', 0) not in (None, 0): return None
        source = source.args[0]
    elif padding != (history,): return None
    groups = opts.get('groups', 1)
    if (seq('stride', (1,)) != (1,) or opts.get('transposed', False) or type(groups) is not int
            or groups < 1 or x.shape[1] != w.shape[1] * groups or w.shape[0] % groups): return None
    return ConvolutionRegion(node, source, weight, bias, tuple(range(history, -1, -dilation[0])), dilation[0], groups)

def convolution_region(node):
    frame = slice_frame(node)
    conv, axis, start, layout = (node, 2, 0, ()) if frame is None else frame
    boundary = causal_convolution(conv)
    if boundary is None or axis != boundary.axis or start != 0: return None
    if node is not conv and _str_shape(conv.meta['val']) == _str_shape(boundary.source.meta['val']): return None
    src_val = boundary.source.meta['val']
    probe = src_val.new_empty((1, boundary.weight.meta['val'].shape[0], src_val.shape[2]))
    return replace(boundary, node=node, layout=layout) if _str_shape(_replay_layout(probe, layout)) == _str_shape(node.meta['val']) else None

def cumulative_region(node):
    import operator
    name = str(node.target)
    if node.target is operator.getitem and len(node.args) == 2 and not node.kwargs and node.args[1] == 0 and isinstance(node.args[0], Node):
        group = node.args[0]
        gname = str(group.target)
        if gname not in ('aten.cummax.default', 'aten.cummin.default') or len(group.args) != 2 or group.kwargs:
            return None
        if any(u is not node and (u.target is not operator.getitem or u.args[1] != 0) for u in group.users):
            return None
        source, axis = group.args
        fold = 'max' if gname == 'aten.cummax.default' else 'min'
    elif name in ('aten.cumsum.default', 'aten.cumprod.default', 'aten.logcumsumexp.default'):
        allowed_kw = set() if name == 'aten.logcumsumexp.default' else {'dtype'}
        if len(node.args) != 2 or set(node.kwargs) - allowed_kw:
            return None
        source, axis = node.args
        fold = 'prod' if name == 'aten.cumprod.default' else ('logsumexp' if name == 'aten.logcumsumexp.default' else 'sum')
    else:
        return None
    if not isinstance(source, Node) or type(axis) is not int: return None
    val, res = source.meta.get('val'), node.meta.get('val')
    if (not isinstance(val, torch.Tensor) or not isinstance(res, torch.Tensor) or not val.ndim
            or not -val.ndim <= axis < val.ndim or val.dtype not in _CUMULATIVE_DTYPES
            or res.dtype not in _CUMULATIVE_DTYPES - {torch.bool} or _str_shape(val) != _str_shape(res)): return None
    if fold == 'logsumexp' and (not val.is_floating_point() or not res.is_floating_point()): return None
    axis %= val.ndim
    return CumulativeRegion(node, source, axis, fold) if isinstance(val.shape[axis], torch.SymInt) else None

def summary_region(node, *, term_budget=64):
    from infergen.compiler.capture.normalize import normalize_causal_zero_masks
    output_axis = _single_stream_axis(node)
    if output_axis is None or str(node.target) not in ('aten.matmul.default', 'aten.mm.default', 'aten.bmm.default', 'aten.sum.dim_IntList'): return None
    extent = node.meta['val'].shape[output_axis]
    cross_time = lambda v: isinstance((t := v.meta.get('val')), torch.Tensor) and sum(
        isinstance(d, torch.SymInt) and str(d) == str(extent) for d in t.shape) >= 2
    if not any(cross_time(p) for p in node.all_input_nodes): return None
    def frontier_axis(value):
        ax = _single_stream_axis(value)
        if value is node or ax is None: return None
        _req(str(value.meta['val'].shape[ax]) == str(extent), 'summary frontier has a different token extent')
        return ax
    try:
        graph, env, frontier, axes, lifted = _lift_frontier(node, frontier_axis, lambda _: 'summary retains a non-stream source')
        graph.output(algebra_core.canonical_output(graph, lifted, node, output_axis))
        triangles = [n for n in graph.nodes if str(n.target) == 'aten.tril.default']
        exclusive = bool(triangles) and all((n.args[1] if len(n.args) > 1 else n.kwargs.get('diagonal', 0)) == -1 for n in triangles)
        def strictly_masked(val):
            if val in triangles: return True
            parents = [p for p in val.all_input_nodes if cross_time(p)]
            return bool(parents) and torch.Tag.pointwise in getattr(val.target, 'tags', ()) and all(strictly_masked(p) for p in parents)
        exclusive = exclusive and all(strictly_masked(env[p]) for p in node.all_input_nodes if cross_time(p))
        if exclusive:
            for tri in triangles: tri.args, tri.kwargs = (tri.args[0], 0), {}
        module, _ = normalize_causal_zero_masks(GraphModule(torch.nn.Module(), graph), extent)
        _req(getattr(module, '_coordinate_prefix_limit', None) is None, 'bounded summary mask requires a runtime extent guard')
        examples = tuple(torch.ones((3, *(d for i, d in enumerate(v.meta['val'].shape) if i != ax)), dtype=torch.float64) for v, ax in zip(frontier, axes))
        return SummaryRegion(node, algebra_core.synthesize(module, examples, term_budget=term_budget),
                             tuple(frontier), tuple(axes), output_axis, include_current=not exclusive)
    except Unsupported: return None

def solve_region(node, *, term_budget=64):
    val = node.meta.get('val')
    if str(node.target) != 'aten.linalg_solve_triangular.default' or not isinstance(val, torch.Tensor) or val.ndim < 2: return None
    extent = val.shape[-2]
    if not isinstance(extent, torch.SymInt) or not extent.node.expr.is_Symbol: return None
    _, layouts = _stream_ancestors(node, extent, floating=True)
    examples = {p: torch.ones(tuple(3 if i == ax else s for i, s in enumerate(p.meta['val'].shape)), dtype=p.meta['val'].dtype) for p, (ax, _, _) in layouts.items()}
    domain = SimpleNamespace(symbol=extent.node.expr, input_meta=val, stream_layouts=layouts,
                             axes=lambda p: tuple(i for i, s in enumerate(p.meta['val'].shape) if isinstance(s, torch.SymInt)))
    try: program, detail = synthesize_solve(domain, node, set(layouts) - {node}, examples, term_budget)
    except Unsupported: return None
    return SolveRegion(node, program, tuple(detail['frontier']), detail['frontier_axes'], detail['rhs'], detail['rhs_axis'], detail['output_axis'])

def history_region(graph, node, max_length):
    from infergen.compiler.history import Unsupported as HistoryUnsupported, synthesize_history
    from infergen.compiler.analysis.index_domains import RESHAPE_OPERATORS
    from infergen.compiler.region import MATRIX, PERMUTE, RegionProgram
    from infergen.compiler.analysis.stream_rules import local_rule

    if str(node.target) not in MATRIX | RESHAPE_OPERATORS: return None
    if str(node.target) in RESHAPE_OPERATORS:
        root = node
        while str(root.target) in RESHAPE_OPERATORS | PERMUTE | _HISTORY_PASSTHROUGH: root = root.args[0]
        if str(root.target) not in MATRIX: return None
    ax = _single_stream_axis(node, floating=False)
    if ax is None or not node.meta['val'].shape[ax].node.expr.is_Symbol: return None
    val, extent = node.meta['val'], node.meta['val'].shape[ax]
    class Domain(RegionProgram):
        _get_attr_source_bound = True
    domain = Domain.__new__(Domain)
    ancestors, layouts = _stream_ancestors(node, extent, floating=False)
    domain.__dict__.update(graph_module=graph, nodes={n.name: n for n in graph.graph.nodes}, parameters={}, original_metadata={}, source_bound_memo={}, axes_cache={}, shape_cache={},
                           input_meta=val.movedim(ax, 0), input_name='', symbol=extent.node.expr, placed_law={},
                           stream_layouts=layouts, bound_inputs=frozenset(layouts) - {node})
    available = set(domain.bound_inputs)
    for parent in graph.graph.nodes:
        if parent in ancestors and parent not in available and parent is not node and local_rule(domain, parent, available) is not None:
            available.add(parent)
    try: program, detail = synthesize_history(domain, node, domain.bound_inputs, True)
    except HistoryUnsupported: return None
    if program.block not in (None, 1) or program.future_mask_check is not None or (program.prefix_limit is not None and program.prefix_limit < max_length): return None
    return program, detail
