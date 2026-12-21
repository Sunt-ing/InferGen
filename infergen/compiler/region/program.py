"""RegionProgram core class and compile_model entry point."""
from __future__ import annotations

import operator

import sympy
import torch
from torch.fx import Node
from torch.fx.experimental import _config
from torch.utils._pytree import tree_flatten

from infergen.compiler.analysis.index_domains import (
    NORMALIZATION_OPERATORS,
    RESHAPE_OPERATORS,
    extent_expression,
    factory_fill,
    normalization_dimensions,
    reshape_mapping,
    validate_value_contract,
)
from infergen.compiler.analysis.ops import (
    AXIS_SOFTMAX,
    COUNTED_PROJECTION,
    FACTORY,
    LAYOUT_SCALARS,
    MATRIX,
    OTHER,
    PAD,
    PARTITION,
    PERMUTE,
    POINTWISE,
    PROJECTION,
    RANGE,
    REDUCE,
    REDUCED_PROJECTION,
    SCALARS,
    SOFTMAX,
    SYMBOLIC_SCALARS,
    is_tensor_node as tensor,
    map_tree,
    projection_selection,
    range_arguments,
    schema_args,
    static_integer,
)
from infergen.compiler.analysis.support import contraction_stability

from infergen.compiler.region.capture import (
    MemoizedState,
    RegionError,
    _SYM_SELF,
    _box_shape,
    _broadcast_shape,
    _compile_shape_spec,
    _free_sym_axes,
    _is_pure_source_op,
    _pure_pointwise,
    _req,
    _unsupported,
    _user_input_specs,
    _valid_tiling,
    partition_arguments,
    projection_arguments,
    source_identity,
)
from infergen.compiler.region.program_eval import (
    RegionEvaluator,
)
from infergen.compiler.region.stability import (
    stable_aggregate_or_factory,
    stable_cat,
    stable_index_or_slice,
    stable_matrix,
    stable_pointwise,
    stable_reshape,
)

class RegionProgram:
    bound_inputs = frozenset()
    _STATE_ATTRS = ('length', 'inputs', 'caches', 'prefix_flat', 'finite_rows', 'old_finite_rows', 'shape_cache',
                    'projection_requests', 'original_metadata', 'value_bounds', 'numerical_backend',
                    '_committed_transition', '_committed_state', 'execution_policy')

    def _init_graph_inputs(self, ep, boundary_ep, captured):
        self.nodes = {n.name: n for n in self.graph.nodes}
        self.parameters = {}
        users = []
        if captured is None:
            for spec in ep.graph_signature.input_specs:
                k = spec.kind.name
                if k == 'USER_INPUT':
                    users.append(spec.arg.name)
                elif k in ('PARAMETER', 'BUFFER'):
                    store = ep.state_dict if (spec.persistent if k == 'BUFFER' else True) else ep.constants
                    self.parameters[spec.arg.name] = store[spec.target]
                elif k == 'CONSTANT_TENSOR':
                    self.parameters[spec.arg.name] = ep.constants[spec.target]
                else:
                    raise RegionError(f'Unsupported input role {k}')
        else:
            for spec in captured.input_specs:
                if spec.kind == 'USER_INPUT':
                    users.append(spec.name)
                else:
                    val = captured.state[spec.name]
                    _req(isinstance(val, torch.Tensor), 'Non-tensor captured state requires a separate value contract')
                    self.parameters[spec.name] = val
        _req(len(users) == 1, 'One tensor stream is required')
        for g in ((ep,) if boundary_ep is None else (ep, boundary_ep)):
            specs = g.graph_signature.output_specs
            _req(all(s.kind.name == 'USER_OUTPUT' for s in specs) and (captured is not None or len(specs) == 1),
                 'Mutations or unselected multiple outputs need a separate effect contract')
        self.input_name = users[0]
        self.input_meta = self.nodes[self.input_name].meta['val']
        dyn = _free_sym_axes(self.input_meta.shape)
        _req(len(dyn) == 1, 'Input must have one symbolic token dimension')
        self.input_axis = dyn[0]
        size = self.input_meta.shape[self.input_axis]
        _req(size.node.expr.is_Symbol, 'Input token dimension must directly bind the captured symbol')
        self.symbol = size.node.expr
        self.original_metadata = {}

    def _init_argument_specs(self, ep, captured):
        self.example_flat, self.argument_spec = tree_flatten(ep.example_inputs)
        orig_users = _user_input_specs(ep)
        orig_nodes = {n.name: n for n in ep.graph.nodes}
        self.argument_axes = {}
        self.argument_meta = {}
        self.input_index = next(i for i, s in enumerate(orig_users) if s.arg.name == self.input_name)
        for i, spec in enumerate(orig_users):
            meta = orig_nodes[spec.arg.name].meta.get('val')
            if isinstance(meta, torch.Tensor):
                axes = _free_sym_axes(meta.shape)
                _req(all(meta.shape[a].node.expr == self.symbol for a in axes), 'Complete Forward inputs must share one direct token symbol')
                _req(len(axes) <= 1, 'Each Forward input must have at most one token dimension')
                self.argument_axes[i] = axes[0] if axes else None
                self.argument_meta[i] = meta
        _req(captured is None or not any(sh and not idn for _, _, idn, sh in captured.input_alias_signature[1]),
             'Distinct input view aliases require a prefix storage contract')

    def _init_runtime_metadata(self, model, ep, boundary, boundary_ep, captured):
        out = next(n for n in self.graph.nodes if n.op == 'output').args[0]
        self.output = out if isinstance(out, Node) else out[0]
        from infergen.compiler.capture.feature_bridge import _guards_fn_only
        self.guard = _guards_fn_only(ep)
        self.sources = dict(model.named_parameters()) | dict(model.named_buffers())
        self.boundary_owner = boundary
        self.boundary_state = (
            {} if boundary is None else
            dict(boundary.state) if captured is not None else dict(boundary_ep.state_dict) | dict(boundary_ep.constants)
        )
        tensors = {
            id(p): p
            for p in (*self.parameters.values(), *self.sources.values(), *self.boundary_state.values())
            if isinstance(p, torch.Tensor)
        }
        self.frozen_parameters = [(p, p._version) for p in tensors.values()]
        self.frozen_source_identity = [(p, source_identity(p)) for p in tensors.values()]
        self.source_bound_memo = {}
        self.validate()
        self.cpu_fp32_matmul = any(
            (str(n.target) in MATRIX or str(n.target) == 'aten.linear.default')
            and n.meta['val'].dtype == torch.float32 and n.meta['val'].device.type == 'cpu'
            for n in self.graph.nodes if tensor(n)
        )
        self.materialized = {
            c for n in self.graph.nodes
            for c in (n.args[:2] if str(n.target) in MATRIX else n.args[:1] if str(n.target) in REDUCE or str(n.target) in AXIS_SOFTMAX else ())
            if c.op != 'placeholder' and str(c.target) != 'aten.linear.default' and len(self.axes(c)) == 1
        }

    def __init__(self, model, ep, boundary, max_length, captured=None, external_libraries=()):
        _req(not any(m.training for m in model.modules()), 'Every captured module must remain in eval mode')
        self.external_libraries = tuple(external_libraries)
        self._evaluator = RegionEvaluator(self)
        self.source_contract = MemoizedState(model, [], self.external_libraries)
        self.shape_cache = {}
        self.axes_cache = {}
        self._shape_specs = {}
        self._op_names = {}
        self.model = model
        self.ep = ep
        self.captured = captured
        self.graph_module = ep.graph_module if captured is None else captured.graph_module
        self.graph = ep.graph if captured is None else captured.graph_module.graph
        boundary_ep = None if boundary is None else (boundary if captured is None else boundary.exported_program)
        self._boundary_ep, self._boundary_fn = (boundary, None) if captured is None else (None, boundary.run)
        self.reference_layout = 'contiguous_zero_offset_prefix_of_token_values'
        self.maximum = max_length
        self._init_graph_inputs(ep, boundary_ep, captured)
        self._init_argument_specs(ep, captured)
        self._init_runtime_metadata(model, ep, boundary, boundary_ep, captured)
        self.reset()

    @property
    def boundary(self):
        if self._boundary_fn is None and self._boundary_ep is not None:
            from infergen.compiler.capture.feature_bridge import cached_unlifted_module
            self._boundary_fn = cached_unlifted_module(self._boundary_ep)
        return self._boundary_fn
    @boundary.setter
    def boundary(self, value): self._boundary_fn, self._boundary_ep = value, None
    def op_name(self, node):
        names = self.__dict__.setdefault('_op_names', {})
        if (name := names.get(node)) is None: name = names[node] = str(node.target)
        return name
    def axes(self, node):
        if (cached := self.axes_cache.get(node)) is None: cached = self.axes_cache[node] = _free_sym_axes(node.meta['val'].shape)
        return cached
    def shape(self, node, length=None):
        length = self.length if length is None else length
        key = (node, length)
        if (cached := self.shape_cache.get(key)) is not None: return cached
        specs = self.__dict__.setdefault('_shape_specs', {})
        if (compiled := specs.get(node)) is None: compiled = specs[node] = _compile_shape_spec(node.meta['val'].shape, self.symbol)
        kind, spec = compiled
        res = (spec if kind == 'const' else tuple(self.metadata_at(length)[node].shape) if kind == 'meta'
               else tuple(d if type(d) is int else (length if d is _SYM_SELF else (d[0] * length + d[1] if type(d) is tuple else d(length))) for d in spec))
        self.shape_cache[key] = res
        return res

    def source_bound(self, value):
        memo = self.source_bound_memo
        get_attr_ok = getattr(self, '_get_attr_source_bound', False)

        def _extract_nodes(val):
            out, flat = [], [val]
            while flat:
                cur = flat.pop()
                if isinstance(cur, Node):
                    out.append(cur)
                elif isinstance(cur, (tuple, list)):
                    flat.extend(reversed(cur))
                elif isinstance(cur, dict):
                    flat.extend(reversed(list(cur.values())))
                elif isinstance(cur, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                    if cur.node.expr.free_symbols:
                        return None
                elif isinstance(cur, torch.Tensor):
                    return None
            return out

        if (roots := _extract_nodes(value)) is None:
            return False

        def _push(n, stack):
            if n in memo:
                return memo[n]
            if n.op == 'get_attr':
                memo[n] = get_attr_ok
                return get_attr_ok
            if n.op == 'placeholder':
                res = n.name in self.parameters
                memo[n] = res
                return res
            if n.op != 'call_function' or not _is_pure_source_op(n.target):
                memo[n] = False
                return False
            if (children := _extract_nodes((n.args, n.kwargs))) is None:
                memo[n] = False
                return False
            if not children:
                memo[n] = True
                return True
            stack.append((n, children, 0))
            return None

        for root in roots:
            stack = []
            quick = _push(root, stack)
            if quick is False:
                return False
            if quick is True:
                continue
            while stack:
                n, children, idx = stack[-1]
                if n in memo:
                    stack.pop()
                    continue
                if idx >= len(children):
                    memo[n] = True
                    stack.pop()
                    continue
                child = children[idx]
                if child in memo:
                    if not memo[child]:
                        memo[n] = False
                        stack.pop()
                    else:
                        stack[-1] = (n, children, idx + 1)
                    continue
                res = _push(child, stack)
                if res is False:
                    memo[n] = False
                    stack.pop()
                elif res is True:
                    stack[-1] = (n, children, idx + 1)
            if not memo[root]:
                return False
        return True

    def metadata_at(self, length):
        if length not in self.original_metadata:
            from torch._functorch import config as functorch_config
            from torch._subclasses.fake_tensor import FakeTensorMode, disable_fake_tensor_cache
            sh = tuple(int(d.node.expr.subs(self.symbol, length)) if isinstance(d, torch.SymInt) else int(d) for d in self.input_meta.shape)
            with functorch_config.patch(fake_tensor_propagate_real_tensors=False):
                mode = FakeTensorMode(allow_fallback_kernels=False)
            with torch.no_grad(), mode, disable_fake_tensor_cache(mode):
                inp = torch.empty(sh, dtype=self.input_meta.dtype, device=self.input_meta.device)
                args = [inp if n.name == self.input_name else mode.from_tensor(self.parameters[n.name], static_shapes=True)
                        for n in self.graph_module.graph.nodes if n.op == 'placeholder']
                interp = torch.fx.Interpreter(self.graph_module, garbage_collect_values=False)
                interp.run(*args)
            self.original_metadata[length] = interp.env
            if hasattr(self, 'stats'):
                self.stats['metadata_graph_replays'] += 1
                self.stats['metadata_nodes'] += len(interp.env)
        return self.original_metadata[length]

    def scalar(self, value, length=None):
        length = self.length if length is None else length
        if not isinstance(value, Node): return value
        _req(not tensor(value), 'A tensor was used as a shape scalar')
        tgt = str(value.target)
        if tgt == 'aten.sym_size.int': return self.shape(value.args[0], length)[value.args[1]]
        if tgt in LAYOUT_SCALARS: return self.metadata_at(length)[value]
        if value.target is getattr and len(value.args) == 2 and value.args[1] in ('device', 'dtype', 'layout'):
            attr = value.args[1]
            if (mv := value.meta.get('val')) is not None:
                return mv
            src = value.args[0]
            if isinstance(src, Node) and isinstance((sv := src.meta.get('val')), torch.Tensor):
                return getattr(sv, attr)
            if attr == 'device' and isinstance(getattr(self, 'input_meta', None), torch.Tensor):
                return self.input_meta.device
        if value.target in SCALARS or value.target in SYMBOLIC_SCALARS:
            kw = map_tree(value.kwargs, lambda v: self.scalar(v, length)) if value.kwargs else {}
            return value.target(*(self.scalar(a, length) for a in value.args), **kw)
        raise RegionError(f'Unsupported scalar computation {value.target}')

    def dim(self, dim, rank):
        _req(isinstance(dim, int) and -rank <= dim < rank, 'Dimension outside the original tensor rank')
        return dim % rank
    def _axis_arg(self, args, pos, rank, default=0): return self.dim(args[pos] if len(args) > pos else default, rank)
    def _empty_box(self, box, node): return torch.empty(_box_shape(box), dtype=node.meta['val'].dtype, device=node.meta['val'].device)

    def permutation(self, node):
        from infergen.compiler.analysis.ops import permutation as _permutation
        return _permutation(node, RegionError)

    def pad_options(self, node): return schema_args(node)
    def pad_fill(self, node): return 0 if (v := self.pad_options(node).get('value')) is None else v
    def padding(self, node): return tuple(before for before, _ in self.pad_pairs(node))

    def pad_pairs(self, node):
        opts = self.pad_options(node)
        _req(str(node.target) != 'aten.pad.default' or opts.get('mode', 'constant') == 'constant', 'Only constant padding has a region rule')
        pads, rank = opts.get('pad'), len(node.meta['val'].shape)
        _req(isinstance(pads, (tuple, list)) and all(isinstance(v, int) for v in pads), 'Padding must be static integers')
        _req(len(pads) % 2 == 0 and len(pads) <= 2 * rank, 'Padding must pair up inside the original rank')
        res = [(0, 0)] * rank
        for i in range(len(pads) // 2): res[rank - 1 - i] = pads[2 * i], pads[2 * i + 1]
        return tuple(res)

    def validate(self):
        self.fallback_nodes, self.value_contract_proofs, self.metadata_guards, self.metadata_guard_proofs = set(), [], [], []
        self.validate_partitions()
        ranges, allowed = [], (POINTWISE | MATRIX | REDUCE | AXIS_SOFTMAX | PAD | PERMUTE | FACTORY
                               | OTHER | RESHAPE_OPERATORS | NORMALIZATION_OPERATORS | RANGE)
        for n in self.graph.nodes:
            if n.op in ('placeholder', 'output'): continue
            _req(n.op == 'call_function', f'Unsupported graph node {n.op}')
            name = str(n.target)
            if not tensor(n):
                if name in PARTITION or name in PROJECTION: continue
                if name == 'aten._assert_tensor_metadata.default' and n.args[0].op != 'placeholder':
                    vals, meta = schema_args(n), n.args[0].meta['val']
                    _req(vals.get('size') is None and vals.get('stride') is None, 'Intermediate shape/stride assertions need a full-layout proof')
                    n.target(torch.empty((0,), dtype=meta.dtype, device=meta.device), *n.args[1:], **n.kwargs)
                    self.metadata_guard_proofs.append(dict(node=n.name, source=n.args[0].name, rule='fixed_dtype_device_layout_checked_on_each_region'))
                elif name in ('aten._assert_tensor_metadata.default', 'aten._assert_scalar.default'):
                    self.metadata_guards.append(n)
                elif n.target is getattr and len(n.args) == 2 and n.args[1] in ('device', 'dtype', 'layout'):
                    continue
                elif name not in ({'aten.sym_size.int'} | LAYOUT_SCALARS) and n.target not in SCALARS:
                    raise RegionError(f'Unsupported scalar {n.target}')
                continue
            if (proof := validate_value_contract(n)) is not None: self.value_contract_proofs.append(proof)
            if n.target is operator.getitem: (self.tuple_projection if projection_selection(n) is not None else self.partition)(n)
            elif name not in allowed:
                from infergen.compiler.analysis.index_domains import admissible
                _req(admissible(n), f'No total region rule or conservative admission for {name}')
                self.fallback_nodes.add(n)
            meta = n.meta['val']
            _req(meta.device.type in ('cpu', 'cuda'), 'This research backend supports CPU and CUDA tensors')
            if name.startswith(('aten.div.', 'aten.pow.')) and not meta.is_floating_point():
                div = n.args[1]
                _req(name.startswith('aten.div.') and isinstance(div, int) and meta.dtype != torch.bool
                     and 0 < div <= torch.iinfo(meta.dtype).max and n.kwargs.get('rounding_mode') in ('floor', 'trunc'),
                     'Integer division/power needs full-domain exception validation')
            if name == 'aten.linear.default':
                _req(self.source_bound(n.args[1]) and not self.axes(n.args[1]), 'Linear weights must depend only on captured immutable sources')
                _req(len(n.args) <= 2 or n.args[2] is None or self.source_bound(n.args[2]), 'Linear bias must depend only on captured immutable sources')
                _req(len(axes := self.axes(n)) <= 1 and (not axes or axes[0] != meta.ndim - 1),
                     'Projection caching requires at most one non-feature dynamic axis')
            if name in PAD: self.padding(n)
            if name in RANGE:
                start, _, step = range_arguments(n)
                _req(type(start) is int and type(step) is int and step != 0, 'Range slicing requires fixed integer start and nonzero step')
                exact = {torch.int64: torch.iinfo(torch.int64).max, torch.int32: torch.iinfo(torch.int32).max,
                         torch.float32: 2**24, torch.float64: 2**53}.get(meta.dtype)
                _req(exact is not None, 'Range coordinates exceed the exact dtype domain')
                ranges.append((n, start, step, exact))
            if name in NORMALIZATION_OPERATORS:
                sh = n.args[0].meta['val'].shape
                try: dims = normalization_dimensions(sh, n.args[1])
                except ValueError as err: raise RegionError('Normalization needs fixed feature dimensions') from err
                _req(not any(i in self.axes(n.args[0]) or type(sh[i]) is not int for i in dims), 'Normalization needs fixed feature dimensions')
            _req(name != 'aten.embedding.default' or not self.axes(n.args[0]), 'Embedding table must have a fixed domain')
            _req(name not in MATRIX or all(a.meta['val'].ndim >= 2 for a in n.args[:2]), 'Vector matmul has no region rule yet')
        for node, start, step, exact in ranges:
            last, val = start + max(0, self.shape(node, self.maximum)[0] - 1) * step, node.meta['val']
            lo = torch.iinfo(val.dtype).min if not val.is_floating_point() else -exact
            _req(min(start, last) >= lo and max(start, last) <= exact, 'Range coordinates exceed the exact dtype domain')
        out_axes = self.axes(self.output)
        _req(len(out_axes) == 1 and self.output.meta['val'].shape[out_axes[0]].node.expr == self.symbol,
             'Output must preserve one complete token dimension')
        self.output_axis = out_axes[0]

    def partition_group(self, group):
        name, src, opts, axis = partition_arguments(group)
        _req(tensor(src), 'Partition source must be one captured tensor')
        _req(axis is not None, 'Partition axis must be a static integer')
        rank = src.meta['val'].ndim
        axis = self.dim(axis, rank)
        _req(axis not in self.axes(src), 'Partitioning a growing axis needs a cardinality contract')
        parts = group.meta.get('val')
        _req(isinstance(parts, (tuple, list)) and all(isinstance(p, torch.Tensor) for p in parts),
             'Partition results must be one static tuple of tensors')
        shape = src.meta['val'].shape
        _req((size := static_integer(shape[axis])) is not None, 'Partition axis size must be a static integer')
        rem, squeeze, sizes = tuple(extent_expression(d) for i, d in enumerate(shape) if i != axis), name == 'aten.unbind.int', []
        for part in parts:
            dims = tuple(map(extent_expression, part.shape))
            off = dims if squeeze else tuple(d for i, d in enumerate(dims) if i != axis)
            _req(part.ndim == rank - int(squeeze) and len(off) == len(rem) and all(sympy.simplify(a - b) == 0 for a, b in zip(off, rem)),
                 'Partition entries must retain the source shape off the partitioned axis')
            _req((entry := 1 if squeeze else static_integer(part.shape[axis])) is not None, 'Partition entry sizes must be static integers')
            sizes.append(entry)
        if squeeze: _req(len(parts) == size, 'unbind cardinality differs from its static axis size')
        elif name == 'aten.split.Tensor':
            _req((w := static_integer(opts.get('split_size'))) is not None and w >= 0, 'split requires a static nonnegative split size')
            if w == 0: _req(size == 0 and sizes == [0], 'A zero split size is only legal for an empty axis')
            elif size == 0: _req(sizes == [0], 'split of an empty axis returns one empty entry')
            else: _req(_valid_tiling(sizes, size, w), 'split entries must tile the static axis at the declared size')
        elif name == 'aten.split_with_sizes.default':
            raw = opts.get('split_sizes')
            decl = [static_integer(v) for v in raw] if isinstance(raw, (tuple, list)) else None
            _req(decl is not None and all(v is not None and v >= 0 for v in decl) and decl == sizes and sum(decl) == size,
                 'split sizes must be static nonnegative integers matching the axis')
        elif name == 'aten.chunk.default':
            _req((cnt := static_integer(opts.get('chunks'))) is not None and cnt > 0, 'chunk requires a positive static chunk count')
            _req(len(parts) <= cnt, 'chunk cannot return more entries than requested')
            if size == 0: _req(sizes == [0] * cnt, 'chunk of an empty axis returns one empty entry per chunk')
            else: _req(_valid_tiling(sizes, size, -(-size // cnt)), 'chunk entries must tile the static axis at the declared width')
        return src, axis, squeeze, parts, sizes

    def partition(self, node):
        if node.target is not operator.getitem or len(node.args) != 2 or node.kwargs:
            _unsupported('Tuple selection has no region rule')
        group, index = node.args
        _req(isinstance(group, Node), 'Tuple selection requires a captured tuple producer')
        _req(type(index) is int, 'Tuple selection index must be a static integer', TypeError)
        src, axis, squeeze, parts, sizes = self.partition_group(group)
        _req(-len(parts) <= index < len(parts), 'Tuple selection is out of range', IndexError)
        idx = index % len(parts)
        start = sum(sizes[:idx])
        return src, axis, start, start + sizes[idx], squeeze

    def tuple_projection(self, node):
        if (sel := projection_selection(node)) is None: _unsupported('Tuple projection has no region rule')
        group, index = sel
        name, opts = projection_arguments(group)
        src = opts['self']
        _req(tensor(src), 'Tuple projection source must be one captured tensor')
        val = src.meta['val']
        _req((axis := static_integer(opts.get('dim', -1))) is not None, 'Tuple projection axis must be a static integer')
        axis = self.dim(axis, val.ndim)
        if axis in self.axes(src):
            if name in COUNTED_PROJECTION:
                w = opts.get('k')
                w = w.meta.get('val') if isinstance(w, Node) else w
                if isinstance(w, torch.SymInt) and w.node.expr.free_symbols: return src, axis, w
            from infergen.compiler.capture.contract import time_axis_refusal
            _unsupported(time_axis_refusal('growing-axis-selection',
                                           f'projecting {name.split(".")[1] if name.startswith("aten.") else name} reads every stream row'))
        size = static_integer(val.shape[axis])
        if name in REDUCED_PROJECTION and opts.get('keepdim') is not True:
            _unsupported('A rank-changing tuple projection has no region rule')
        count = 1 if name in REDUCED_PROJECTION else static_integer(opts.get('k')) if name in COUNTED_PROJECTION else size
        _req(count is not None and size is not None, 'Tuple projection width must be a static integer')
        _req(0 <= count <= size, 'Tuple projection width exceeds its static axis')
        for opt in ('largest', 'sorted', 'descending', 'stable'):
            _req(opt not in opts or type(opts[opt]) is bool, f'Tuple projection {opt} must be a static bool')
        exp = (*map(static_integer, val.shape[:axis]), count, *map(static_integer, val.shape[axis + 1:]))
        _req(tuple(map(static_integer, group.meta['val'][index].shape)) == exp, 'Tuple projection entry does not match the declared width')
        return src, axis, count

    def validate_partitions(self):
        from infergen.compiler.capture.loops import scan_result
        for n in self.graph.nodes:
            if n.op != 'call_function': continue
            if str(n.target) in PARTITION: self.partition_group(n)
            elif projection_selection(n) is not None: self.tuple_projection(n)
            elif (n.target is operator.getitem and scan_result(n) is None
                  and not (len(n.args) == 2 and not n.kwargs and n.args[1] == 0 and isinstance(n.args[0], Node)
                           and str(n.args[0].target) in ('aten.cummax.default', 'aten.cummin.default'))):
                self.partition(n)

    def full(self, node): return tuple((0, d) for d in self.shape(node))
    def broadcast(self, node, box): return _broadcast_shape(self.shape(node), box)

    def stable(self, node):
        if node in self.stability:
            return self.stability[node]
        sh = self.shape
        st = self.stable
        old_len = self.old_length
        old = sh(node, old_len)
        new = sh(node)
        rank = len(new)
        bound = [min(a, b) for a, b in zip(old, new)]
        name = self.op_name(node)
        args = node.args
        if node in self.fallback_nodes:
            return self.stability.setdefault(node, (0,) * rank)
        if (name in SOFTMAX or name in MATRIX) and (proved := contraction_stability(self, node)) is not None:
            self.stability[node] = proved
            return proved
        if node.op == 'placeholder' or name == 'aten.scalar_tensor.default':
            pass
        elif (indexed := stable_index_or_slice(self, node, name, args, rank, old_len)) is not None:
            bound = indexed
        elif name == 'aten.embedding.default':
            bound = [*st(args[1]), new[-1]] if self.unchanged(args[0]) else [0] * rank
        elif name == 'aten.type_as.default':
            bound = list(st(args[0]))
        elif name == 'aten.outer.default':
            bound = [st(args[0])[0], st(args[1])[0]]
        elif name in POINTWISE or _pure_pointwise(node) or name == 'aten.expand.default':
            bound = stable_pointwise(self, node, name, args, bound, rank, old_len)
        elif name == 'aten.linear.default':
            first = st(args[0])
            bound = [*first[:-1], bound[-1]] if first[-1] == sh(args[0])[-1] else [0] * rank
        elif name in PERMUTE:
            cb = st(args[0])
            bound = [cb[i] for i in self.permutation(node)]
        elif name == 'aten.unsqueeze.default':
            bound = list(st(args[0]))
            bound.insert(self.dim(args[1], rank), int(bool(sh(args[0])) or self.unchanged(args[0])))
        elif name == 'aten.stack.default':
            axis = self._axis_arg(args, 1, rank)
            children = [st(c) for c in args[0]]
            bound = [min(b[i] for b in children) for i in range(rank - 1)]
            bound.insert(axis, len(children) if all(sh(c) or self.unchanged(c) for c in args[0]) else 0)
        elif name in RESHAPE_OPERATORS:
            bound = stable_reshape(self, node, args[0], bound, rank)
        elif name == 'aten.cat.default':
            bound = stable_cat(self, args, bound, rank, old_len)
        elif name in MATRIX:
            bound = stable_matrix(self, args, bound, rank, old_len)
        elif (agg := stable_aggregate_or_factory(self, node, name, args, bound, old, new, rank, old_len)) is not None:
            bound = agg
        else:
            raise RegionError(f'Missing stability rule {name}')
        result = tuple(max(0, min(b, a, z)) for b, a, z in zip(bound, old, new))
        self.stability[node] = result
        return result

    def unchanged(self, node):
        if node in self.fallback_nodes: return False
        if node in self.unchanged_memo: return self.unchanged_memo[node]
        if node.op == 'placeholder': res = node.name != self.input_name
        elif self.shape(node): res = self.shape(node, self.old_length) == self.shape(node) == self.stable(node)
        else:
            res = True
            def check(child):
                nonlocal res
                res &= self.unchanged(child) if tensor(child) else self.scalar(child, self.old_length) == self.scalar(child)
                return child
            map_tree((node.args, node.kwargs), check)
        self.unchanged_memo[node] = res
        return res

    def slice_spec(self, node, length):
        axis = self.dim(node.args[1], len(node.meta['val'].shape))
        s, e, step = slice(*([self.scalar(a, length) for a in node.args[2:]] + [None, None, None])[:3]).indices(
            self.shape(node.args[0], length)[axis])
        _req(step > 0, 'Slice region rule requires positive strides')
        return s, e, step

    def reduction_dims(self, node):
        rank, name = node.args[0].meta['val'].ndim, self.op_name(node)
        pos = 2 if name == 'aten.linalg_vector_norm.default' else 1
        dims = [node.args[1]] if name in AXIS_SOFTMAX else (node.args[pos] if len(node.args) > pos else node.kwargs.get('dim'))
        return tuple(self.dim(d, rank) for d in ([dims] if isinstance(dims, int) else (dims or range(rank))))

    def reduction_keepdim(self, node):
        if (name := self.op_name(node)) in AXIS_SOFTMAX: return True
        pos = 3 if name == 'aten.linalg_vector_norm.default' else 2
        return node.args[pos] if len(node.args) > pos else node.kwargs.get('keepdim', False)

    @property
    def _eval(self) -> RegionEvaluator:
        ev = self.__dict__.get('_evaluator')
        if ev is None:
            self._evaluator = ev = RegionEvaluator(self)
        return ev

    def get(self, node, box): return self._eval.get(node, box)
    def evaluate(self, node, box): return self._eval.evaluate(node, box)
    def linear_value(self, node, source): return self._eval.linear_value(node, source)
    def projection(self, node, box): return self._eval.projection(node, box)
    def memoized_region(self, node, box, compute): return self._eval.memoized_region(node, box, compute)
    def retire_projection_state(self): return self._eval.retire_projection_state()
    def require_finite(self, value, node): return self._eval.require_finite(value, node)
    def softmax_query_axis(self, node): return self._eval.softmax_query_axis(node)
    def certify_softmax(self, node, box): return self._eval.certify_softmax(node, box)
    def certified_prefix(self, node): return self._eval.certified_prefix(node)
    def softmax_finite(self, node, box): return self._eval.softmax_finite(node, box)
    def ensure_cache_valid(self, node): return self._eval.ensure_cache_valid(node)
    def _clear_step_state(self): return self._eval.clear_step_state()
    def reset(self): return self._eval.reset()
    def state_binding(self): return self._eval.state_binding()
    def check_state(self): return self._eval.check_state()
    def state_manifest(self): return self._eval.state_manifest()
    def append(self, *args, **kwargs): return self._eval.append(*args, **kwargs)


@torch.inference_mode(False)
def compile_model(model, example, max_length=257):
    _req(not model.training and example.ndim >= 1 and len(example) >= 3 and not example.requires_grad,
         'Expected eval module and at least three inference example tokens')
    _req(example.is_contiguous() and example.storage_offset() == 0, 'Capture requires canonical contiguous zero-offset input')
    with torch.no_grad(), _config.patch(backed_size_oblivious=True):
        ep = torch.export.export(model, (example,), dynamic_shapes=({0: torch.export.Dim('time', min=2, max=max_length)},), strict=True)
        first = torch.export.export(model, (example[:1].clone(),), strict=True)
    from infergen.compiler.capture.contract import normalize_segmented_mm
    normalize_segmented_mm(ep)
    normalize_segmented_mm(first)
    return RegionProgram(model, ep, first, max_length)


class _FeatureAnalysis(RegionProgram):
    def __init__(self, *args, static_output_rank=False, **kwargs):
        self.static_output_rank = static_output_rank
        super().__init__(*args, **kwargs)

    def validate(self):
        from infergen.compiler.analysis.ops import Unsupported
        from infergen.compiler.capture.feature_bridge import (
            _FLOAT_DTYPES, _OUT_ERR, fixed_tensor, validate_purity,
        )
        value = self.output.meta.get('val')
        valid_float = (isinstance(value, torch.Tensor) and value.ndim >= 1
                       and value.dtype in _FLOAT_DTYPES and value.device == self.input_meta.device
                       and value.layout == torch.strided and (value.ndim in (1, 2) or self.static_output_rank))
        self.terminal_output = valid_float and fixed_tensor(self.output) and value.shape[0] == 1
        self.fallback_nodes, self.output_axis = set(), 0
        validate_purity(self.ep)
        self.validate_partitions()
        if self.terminal_output:
            return
        if not valid_float:
            raise Unsupported(_OUT_ERR)
        leading = value.shape[0]
        canvas = None if isinstance(leading, torch.SymInt) or int(leading) <= 0 else int(leading)
        if canvas is None and (self.axes(self.output) != (0,) or leading.node.expr != self.symbol):
            raise Unsupported(_OUT_ERR)
        self.output_canvas = canvas
