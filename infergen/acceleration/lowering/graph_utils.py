"""Graph lowering constants, metadata helpers, and current_output_graph."""

import operator

import torch
from torch import nn
from torch.fx import Graph, GraphModule, Node
from torch.fx.node import map_arg
from torch.nn import functional as F

from infergen.acceleration import specs as _ms
from infergen.compiler.capture.contract import candidate, segmented_mm
from infergen.compiler.analysis.index_domains import RESHAPE_OPERATORS, pure_pointwise, reshape_mapping, same_extent
from infergen.compiler.region import MATRIX, PERMUTE, POINTWISE, RANGE, SOFTMAX
from infergen.compiler.analysis.stream_rules import _reshape_layout, _stream_shape


_ACTIVATIONS = (*_ms.FUSED_ACTIVATIONS, 'relu2')
_UNVERIFIED_ACTIVATIONS = {'gelu_new': 'NewGELU', 'quick_gelu': 'QuickGELU'}
_DENSE_ACTIVATIONS = ('none', 'tanh', 'relu2', 'gelu_tanh_07978', 'gelu_new', 'silu', 'relu')
_CAST_OPS = frozenset({'aten._to_copy.default', 'aten.to.dtype'})
_NO_PERMUTE_LAYOUT = frozenset({
    'aten.expand.default', 'aten.view.default', 'aten.reshape.default', 'aten.unsqueeze.default',
    'aten.squeeze.dim', 'aten.squeeze.default', 'aten.clone.default', 'aten.contiguous.default', 'aten.alias.default',
})
_PURE_LAYOUT = _NO_PERMUTE_LAYOUT | _CAST_OPS | frozenset({
    'aten._unsafe_view.default', 'aten.permute.default', 'aten.transpose.int', 'aten.t.default', 'aten.repeat_interleave.self_int',
})
_FLOAT_DTYPES = frozenset({None, torch.float16, torch.bfloat16, torch.float32})
_INT_DTYPES = frozenset({None, torch.int32, torch.int64, torch.uint8, torch.bool})
_ARITH_OPS = (operator.add, operator.sub, operator.mul, operator.floordiv)

def _resolve_attr(module, target):
    return operator.attrgetter(str(target))(module)

def _meta_shape(node):
    value = node.meta.get('val') if isinstance(node, Node) else node
    return tuple(value.shape) if isinstance(value, torch.Tensor) else None

def _zero_probe(node_or_val, dtype=None):
    val = node_or_val.meta['val'] if isinstance(node_or_val, Node) else node_or_val
    return torch.zeros(tuple(d.node.hint if isinstance(d, torch.SymInt) else d for d in val.shape),
                       dtype=val.dtype if dtype is None else dtype)

def _sym_dynamics(node_or_shape, time_dim):
    shape = node_or_shape.meta['val'].shape if isinstance(node_or_shape, Node) else node_or_shape
    return {axis: time_dim for axis, d in enumerate(shape) if isinstance(d, torch.SymInt)}

def _output_nodes(graph):
    return next(n for n in graph.graph.nodes if n.op == 'output').args[0]

def _collect_ancestors(roots, *, stop=None, skip_get_attr=False):
    seen, pending = set(), list(roots)
    while pending:
        node = pending.pop()
        if not isinstance(node, Node) or node in seen or (skip_get_attr and node.op == 'get_attr') or (stop and stop(node)):
            continue
        seen.add(node)
        pending.extend(node.all_input_nodes)
    return seen

def _is_sym(d, target):
    return isinstance(d, torch.SymInt) and isinstance(target, torch.SymInt) and d.node.expr == target.node.expr

def _is_sym_pair(pair, target):
    return len(pair) == 2 and _is_sym(pair[0], target) and _is_sym(pair[1], target)

def _tril_mask(length, dtype=torch.bool):
    return torch.ones(1, 1, length, length, dtype=dtype).tril() if dtype == torch.bool else torch.zeros(1, 1, length, length, dtype=dtype)

def _proj_biases(module, names=('q_proj', 'k_proj', 'v_proj', 'o_proj')):
    return [n for n in names if getattr(module, n).bias is not None]

def _reject(cond, msg):
    if cond:
        raise ValueError(msg)

def _attn_detail(module, d, scale, rope_theta, max_position, *, qk_norm=False, mask_kind='full_causal', **extra):
    return dict(width=module.q_proj.in_features, head_dim=d, heads=module.q_proj.out_features // d,
                kv_heads=module.k_proj.out_features // d, qk_norm=qk_norm, scale=scale, mask_kind=mask_kind,
                rope_theta=rope_theta, max_position=max_position, **extra)

class _NewestDemandError(Exception):
    def __init__(self, index):
        self.index = index

class _CurrentOutputLowerer:
    def __init__(self, program, *, dynamic_block=False, newest_indices=()):
        self.program = program
        self.dynamic_block = dynamic_block
        self.graph = Graph()
        self.memo = {}
        self.inputs = {}
        self.extra = []
        self.cf = self.graph.call_function
        newest_set = frozenset(newest_indices)
        self.frontier_pos = {node: i for i, node in enumerate(program.frontier)}
        self.newest_nodes = frozenset(program.frontier[i] for i in newest_set)
        for i, node in enumerate(program.frontier):
            self.inputs[node] = self.graph.placeholder(f'operand_{i}')
        self.block_node = self.graph.placeholder('block') if dynamic_block else None
        ref_idx = next((i for i in range(len(program.frontier)) if i not in newest_set), 0)
        ref_in = self.inputs[program.frontier[ref_idx]]
        self.length = self.cf(torch.ops.aten.sym_size.int, (ref_in, program.frontier_axes[ref_idx]))
        self.device = self.cf(getattr, (ref_in, 'device'))

    def rows_per_token(self, extent):
        if type(extent) is int:
            return 1
        ratio = extent.node.expr / self.program.region.symbol
        if ratio.is_Integer and ratio > 0:
            return int(ratio)
        raise ValueError('history demand has no integral token-row mapping')

    def scale_extent(self, base, extent, dynamic=True):
        rpt = self.rows_per_token(extent)
        return rpt if not dynamic else (base if rpt == 1 else self.cf(operator.mul, (base, rpt)))

    def block_rows(self, ext):
        return self.scale_extent(self.block_node, ext, self.dynamic_block)

    def prefix_extent(self, ext):
        return ext if type(ext) is int else self.scale_extent(self.length, ext, True)

    @staticmethod
    def align_axes(axes_in, ch_dims, rank):
        return frozenset(
            i - (rank - len(ch_dims)) for i in axes_in
            if i >= rank - len(ch_dims) and str(ch_dims[i - (rank - len(ch_dims))]) != '1'
        )

    def slice_last(self, value, axes, dims):
        for axis in sorted(axes):
            n_rows = self.block_rows(dims[axis])
            neg = -n_rows if type(n_rows) is int else self.cf(operator.neg, (n_rows,))
            value = self.cf(torch.ops.aten.slice.Tensor, (value, axis, neg, None))
        return value

    def mapped(self, value, axes, rank):
        dims = _meta_shape(value)
        return self.get(value) if dims is None else self.get(value, self.align_axes(axes, dims, rank))

    def call(self, node, args, kwargs=None):
        options = map_arg(node.kwargs, self.get) if kwargs is None else kwargs
        if isinstance(options.get('device'), torch.device):
            options = dict(options, device=self.device)
        return self.cf(node.target, args, options)

    def lower_scalar(self, node, op, args):
        if node.target is getattr and len(args) == 2 and args[1] == 'device':
            return self.device
        if op == 'aten.sym_size.int':
            return self.prefix_extent(args[0].meta['val'].shape[args[1]])
        if node.target in _ARITH_OPS:
            return self.call(node, map_arg(args, self.get))
        raise ValueError(f'history scalar has no output-demand mapping: {op}')

    def lower_matrix(self, node, dims, args, selected):
        a, b = args[0], args[1]
        batch = selected - {len(dims) - 2, len(dims) - 1}
        left = set(self.align_axes(batch, _meta_shape(a), len(dims)))
        right = set(self.align_axes(batch, _meta_shape(b), len(dims)))
        if len(dims) - 2 in selected:
            left.add(len(_meta_shape(a)) - 2)
        if len(dims) - 1 in selected:
            right.add(len(_meta_shape(b)) - 1)
        _reject(self.program.region.axes(node) and not selected.intersection(self.program.region.axes(node)),
                'history contraction requires old output rows')
        return self.call(node, (self.get(a, frozenset(left)), self.get(b, frozenset(right)), *map_arg(args[2:], self.get)))

    def lower_reshape(self, node, dims, args, selected, sized):
        src_shape = _meta_shape(args[0])
        mapping = reshape_mapping(src_shape, dims, self.program.region.axes(args[0]), self.program.region.axes(node))
        if selected and (not selected <= set(mapping.values())
                         or any(not same_extent(src_shape[i], dims[j]) for i, j in mapping.items() if j in selected)):
            before = _stream_shape(self.program.region, args[0])
            after = _stream_shape(self.program.region, node)
            _reject((before is None or after is None or selected != frozenset({after[0]})
                    or _reshape_layout(self.program.region, args[0], node, (before[0], 1, self.rows_per_token(src_shape[before[0]])), after)
                    != (after[0], 1, self.rows_per_token(dims[after[0]]))),
                    'history reshape demand has no preserved token rows')
            source = frozenset({before[0]})
        else:
            source = frozenset(i for i, j in mapping.items() if j in selected)
        return self.call(node, (self.get(args[0], source), sized(args[1])))

    def lower_triangle(self, node, op, dims, args, selected):
        value = self.get(args[0], selected)
        coords = []
        for axis in (len(dims) - 2, len(dims) - 1):
            stop = self.prefix_extent(dims[axis])
            _reject(not isinstance(stop, (Node, int)), 'history triangle extent is not a prefix')
            start = self.cf(operator.sub, (stop, self.block_rows(dims[axis]))) if axis in selected else 0
            coords.append(self.cf(torch.arange, (start, stop), {'device': self.device}))
        diag = args[1] if len(args) > 1 else node.kwargs.get('diagonal', 0)
        row = self.cf(operator.add, (self.cf(torch.ops.aten.unsqueeze.default, (coords[0], -1)), diag))
        col = self.cf(torch.ops.aten.unsqueeze.default, (coords[1], 0))
        mask = self.cf(operator.le if op == 'aten.tril.default' else operator.ge, (col, row))
        return self.cf(torch.where, (mask, value, self.cf(torch.ops.aten.zeros_like.default, (value,))))

    def get(self, node, selected=frozenset()):
        if not isinstance(node, Node):
            return node
        key = node, selected
        if key in self.memo:
            return self.memo[key]
        dims = _meta_shape(node)
        op = str(node.target)
        args = node.args
        sized = lambda raw: [self.block_rows(dims[i]) if i in selected else sz for i, sz in enumerate(map_arg(raw, self.get))]
        if node in self.inputs:
            if node in self.newest_nodes:
                idx = self.frontier_pos[node]
                if selected != frozenset({self.program.frontier_axes[idx]}):
                    raise _NewestDemandError(idx)
                result = self.inputs[node]
            else:
                result = self.slice_last(self.inputs[node], selected, dims)
        elif node.op == 'get_attr':
            if node not in self.extra:
                self.extra.append(node)
                self.inputs[node] = self.graph.placeholder(f'extra_{len(self.extra) - 1}')
            result = self.slice_last(self.inputs[node], selected, dims)
        elif dims is None:
            result = self.lower_scalar(node, op, args)
        elif op in POINTWISE or pure_pointwise(node):
            fn = lambda v: self.mapped(v, selected, len(dims))
            result = self.call(node, map_arg(args, fn), map_arg(node.kwargs, fn))
        elif op in MATRIX and len(dims) >= 2 and all(len(_meta_shape(x)) >= 2 for x in args[:2]):
            result = self.lower_matrix(node, dims, args, selected)
        elif op in SOFTMAX:
            _reject(args[1] % len(dims) in selected, 'history output demand crosses a softmax reduction')
            result = self.call(node, (self.get(args[0], selected), *map_arg(args[1:], self.get)))
        elif op in PERMUTE:
            order = self.program.region.permutation(node)
            result = self.call(node, (self.get(args[0], frozenset(order[i] for i in selected)), *args[1:]))
        elif op == 'aten.unsqueeze.default':
            axis = args[1] % len(dims)
            result = self.call(node, (self.get(args[0], frozenset(i if i < axis else i - 1 for i in selected if i != axis)), args[1]))
        elif op in RESHAPE_OPERATORS:
            result = self.lower_reshape(node, dims, args, selected, sized)
        elif op == 'aten.expand.default':
            result = self.call(node, (self.mapped(args[0], selected, len(dims)), sized(args[1])))
        elif op in RANGE:
            result = self.slice_last(self.call(node, map_arg(args, self.get)), selected, dims)
        elif op in ('aten.tril.default', 'aten.triu.default'):
            result = self.lower_triangle(node, op, dims, args, selected)
        elif op in ('aten.ones.default', 'aten.zeros.default', 'aten.full.default'):
            result = self.call(node, (sized(args[0]), *map_arg(args[1:], self.get)))
        elif op in ('aten.ones_like.default', 'aten.zeros_like.default', 'aten.full_like.default'):
            result = self.call(node, (self.get(args[0], selected), *map_arg(args[1:], self.get)))
        elif not selected and not self.program.region.axes(node):
            result = self.call(node, map_arg(args, self.get))
        else:
            raise ValueError(f'history operator has no current-output lowering: {op}')
        self.memo[key] = result
        return result


def current_output_graph(program, *, dynamic_block=False, newest_indices=(), as_module=True):
    lowerer = _CurrentOutputLowerer(program, dynamic_block=dynamic_block, newest_indices=newest_indices)
    for factor, query_axis in program.finite_factors:
        value = lowerer.get(factor, frozenset() if query_axis is None else frozenset({query_axis}))
        lowerer.cf(torch._assert, (lowerer.cf(torch.all, (lowerer.cf(torch.isfinite, (value,)),)), 'Causal history mixture requires finite query factors'))
    lowerer.graph.output(lowerer.get(program.output, frozenset({program.output_axis})))
    lowerer.graph.lint()
    return (GraphModule(nn.Module(), lowerer.graph) if as_module else lowerer.graph), lowerer.extra

def _check_cast(node, allow_int):
    target_dt = node.kwargs.get('dtype', node.args[1] if len(node.args) > 1 else None)
    if target_dt not in (_INT_DTYPES if allow_int else _FLOAT_DTYPES):
        return False, False
    return True, (not allow_int and target_dt == torch.float32)

def _unwrap_layout(node, *, stop_at=None, allow_int=False):
    cur, cast_fp32, seen = node, False, set()
    while isinstance(cur, Node) and id(cur) not in seen:
        seen.add(id(cur))
        if stop_at is not None and cur in stop_at:
            return cur, cast_fp32, True
        op = str(cur.target)
        if op in _CAST_OPS:
            ok, is_fp32 = _check_cast(cur, allow_int)
            if not ok:
                return cur, cast_fp32, False
            cast_fp32 = cast_fp32 or is_fp32
            cur = cur.args[0]
        elif op in _PURE_LAYOUT:
            cur = cur.args[0]
        else:
            return cur, cast_fp32, stop_at is None
    return cur, cast_fp32, stop_at is None

def describe(source):
    kind = candidate(source)
    _reject(kind is None or source.training, 'expert bank requires an eval-mode unquantized packed or shared tensor geometry')
    weights = ('gate_up_proj', 'down_proj') if kind == 'routed_expert_bank' else ('gate_proj', 'up_proj', 'down_proj')
    _reject(set(dict(source.named_parameters())) != set(weights) or list(source.buffers()), 'expert bank has parameters or buffers outside its arithmetic certificate')
    e, i, d = getattr(source, weights[0]).shape
    _reject(not all(type(n) is int and n > 0 for n in (e, i, d)), 'expert bank extents must be positive static integers')
    return dict(kind=kind, experts=e, intermediate=i // 2 if kind == 'routed_expert_bank' else i,
                width=d, activation='silu', weights=list(weights))

_expert_bank_candidate = candidate
_describe_expert_bank = describe

class RoutedExpertMath(nn.Module):
    def __init__(self, source, grouped=False):
        super().__init__()
        self.gate_up_proj, self.down_proj = source.gate_up_proj, source.down_proj
        self.grouped = grouped
    def forward(self, hidden, expert_ids, route_weights):
        slots, tokens, width = expert_ids.size(-1), hidden.size(0), hidden.size(-1)
        ids, weights = expert_ids.reshape(-1), route_weights.reshape(-1)
        if self.grouped:
            ids, order = torch.sort(ids)
            repeated, weights = hidden[order // slots], weights[order]
            counts = torch.histc(ids.float(), bins=self.gate_up_proj.shape[0], min=0, max=self.gate_up_proj.shape[0] - 1)
            offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
            gate, up = segmented_mm(repeated, self.gate_up_proj.transpose(-2, -1), offsets).chunk(2, dim=-1)
            projected = segmented_mm(F.silu(gate) * up, self.down_proj.transpose(-2, -1), offsets)
            weighted = projected * weights.unsqueeze(-1)
            inverse = torch.empty_like(order)
            inverse[order] = torch.arange(order.size(0), device=hidden.device)
            return weighted[inverse].view(tokens, slots, width).sum(dim=1).to(hidden.dtype)
        repeated = hidden.repeat_interleave(slots, dim=0)
        gate, up = torch.bmm(self.gate_up_proj[ids], repeated.unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
        projected = torch.bmm(self.down_proj[ids], (F.silu(gate) * up).unsqueeze(-1)).squeeze(-1)
        return (projected * weights.unsqueeze(-1)).view(tokens, slots, width).sum(dim=1).to(hidden.dtype)

class WeightedSharedExpertMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = source.gate_proj, source.up_proj, source.down_proj
        self.experts = self.gate_proj.shape[0]
    def forward(self, hidden, gammas):
        shape = hidden.shape
        hidden = hidden.reshape(1, -1, shape[-1]).expand(self.experts, -1, -1)
        gammas = gammas.reshape(-1, self.experts, 1).transpose(0, 1)
        gate = torch.bmm(hidden, self.gate_proj.transpose(1, 2))
        up = torch.bmm(hidden, self.up_proj.transpose(1, 2))
        projected = torch.bmm(F.silu(gate) * up * gammas, self.down_proj.transpose(1, 2))
        return projected.float().sum(dim=0).to(hidden.dtype).view(shape)

class RoutedExpertBank(nn.Module):
    def __init__(self, spec):
        super().__init__()
        e, i, d = spec['experts'], spec['intermediate'], spec['width']
        self.gate_up_proj = nn.Parameter(torch.empty(e, 2 * i, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, i))
    def forward(self, hidden, expert_ids, route_weights):
        _reject((hidden.ndim != 2 or expert_ids.ndim != 2 or expert_ids.shape != route_weights.shape
                or expert_ids.shape[0] != hidden.shape[0] or hidden.shape[-1] != self.gate_up_proj.shape[-1]
                or expert_ids.dtype not in (torch.int32, torch.int64)),
                'routed expert inputs require hidden[N,D], integer IDs[N,K] and weights[N,K]')
        _reject(bool(((expert_ids < 0) | (expert_ids >= self.gate_up_proj.shape[0])).any()), 'routed expert ID is outside the certified bank')
        projected = hidden.new_empty((*expert_ids.shape, hidden.shape[-1]))
        for expert in range(self.gate_up_proj.shape[0]):
            rows, slots = torch.where(expert_ids == expert)
            if rows.numel() == 0:
                continue
            gate, up = F.linear(hidden[rows], self.gate_up_proj[expert]).chunk(2, dim=-1)
            projected[rows, slots] = F.linear(F.silu(gate) * up, self.down_proj[expert])
        return (projected * route_weights[..., None]).sum(dim=1).to(hidden.dtype)

class WeightedSharedExpertBank(WeightedSharedExpertMath):
    def __init__(self, spec):
        nn.Module.__init__(self)
        e, i, d = spec['experts'], spec['intermediate'], spec['width']
        self.experts = e
        self.gate_proj = nn.Parameter(torch.empty(e, i, d))
        self.up_proj = nn.Parameter(torch.empty(e, i, d))
        self.down_proj = nn.Parameter(torch.empty(e, d, i))

