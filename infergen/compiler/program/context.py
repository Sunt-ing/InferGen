"""StepContext, weight materialization, position/conv/source-row/summary rules."""
from dataclasses import dataclass
import operator
import os
import re

import torch
from torch._dynamo.exc import TorchRuntimeError, Unsupported as DynamoUnsupported
from torch.export.graph_signature import InputKind, InputSpec, TensorArgument
from torch.fx import Graph, GraphModule, Node
from torch.fx.experimental.symbolic_shapes import GuardOnDataDependentSymNode
from torch.utils._pytree import tree_map

from infergen.compiler.capture import algebra_core
from infergen.compiler.capture.algebra_core import TransportProgram
from infergen.compiler.capture.contract import static_partition_selection
from infergen.compiler.capture.feature_bridge import validate_purity
from infergen.compiler.history import folded_history_root
from infergen.compiler.analysis.index_domains import NORMALIZATION_OPERATORS, admissible, proved_extent
from infergen.compiler.capture.loops import scan_result
from infergen.compiler.capture.normalize import normalize_causal_zero_masks
from infergen.compiler.region import (
    AXIS_SOFTMAX,
    FACTORY,
    MATRIX,
    OTHER,
    PAD,
    PERMUTE,
    POINTWISE,
    RANGE,
    REDUCE,
    RESHAPE_OPERATORS,
    binding,
    map_tree,
    numerical_policy,
    projection_selection,
    range_arguments,
)
from infergen.compiler.history.state_regions import (
    causal_convolution,
    convolution_region,
    cumulative_region,
    delay_region,
)
from infergen.compiler.analysis.stream_rules import (
    FUSED_MATRIX,
    _stream_shape,
    local_arguments,
    row_frontier_layout,
    stream_axis,
)
from infergen.ir import ConvolutionRegion


_ORIG_NUMERICAL_POLICY = numerical_policy
_ORIG_BINDING = binding
STEP_SYNC = os.environ.get('INFERGEN_STEP_SYNC') == '1'
DEFERRED = object()
Unsupported = algebra_core.Unsupported
ExportRejected = (DynamoUnsupported, TorchRuntimeError, Unsupported, GuardOnDataDependentSymNode)
FLOAT_DTYPES = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
_FLOAT_NAMES = 'float32/float64/float16/bfloat16'

_LAYOUT = {
    'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.dims',
    'aten.view.default', 'aten.reshape.default', 'aten.expand.default',
    'aten.transpose.int', 'aten.t.default', 'aten.numpy_T.default', 'aten.permute.default',
    'aten.slice.Tensor', 'aten.select.int', 'aten.clone.default',
    'aten.contiguous.default', 'aten.alias.default', 'aten.to.dtype', 'aten._to_copy.default',
    'aten.to.dtype_layout', 'aten.index.Tensor', 'aten.index_select.default',
    'aten.repeat_interleave.self_int', 'aten.repeat.default',
}
_SHIFT = {'aten.__rshift__.Tensor', 'aten.__rshift__.Scalar',
          'aten.bitwise_right_shift.Tensor', 'aten.bitwise_right_shift.Tensor_Scalar'}
_MASK = {'aten.bitwise_and.Tensor', 'aten.bitwise_and.Scalar', 'aten.__and__.Tensor', 'aten.__and__.Scalar'}
_ARITHMETIC = {'aten.sub.Tensor', 'aten.add.Tensor', 'aten.mul.Tensor'}
_FLOAT8 = {getattr(torch, n) for n in ('float8_e4m3fn', 'float8_e5m2', 'float8_e4m3fnuz', 'float8_e5m2fnuz')
           if hasattr(torch, n)}
_EVAL_OPS = _LAYOUT | _SHIFT | _MASK | _ARITHMETIC
_ARANGE_OPS = ('aten.arange.default', 'aten.arange.start', 'aten.arange.start_step')
_DEFINED_EXTRA = frozenset({
    'aten.tril.default', 'aten.triu.default', 'aten.cumsum.default', 'aten.cumprod.default',
    'aten.logcumsumexp.default', 'aten.eye.default', 'aten.eye.m',
    'aten.linalg_solve_triangular.default', 'aten.searchsorted.Tensor',
})
_CONSTANT_BLOCK_OPS = frozenset((
    'aten.unsqueeze.default', 'aten.squeeze.dims', 'aten.squeeze.default', 'aten.slice.Tensor',
    'aten.view.default', 'aten.reshape.default', 'aten.add.Tensor', 'aten.sub.Tensor', 'aten.mul.Tensor',
    'aten.cat.default', 'aten.to.dtype', 'aten.to.dtype_layout', 'aten._to_copy.default', 'aten.clone.default',
    'aten.sum.dim_IntList', 'aten.sum.default', 'aten.transpose.int', 'aten.permute.default',
))
_STEP_FILLS = {
    'aten.zeros.default': 0, 'aten.ones.default': 1, 'aten.zeros_like.default': 0,
    'aten.ones_like.default': 1, 'aten.full.default': None, 'aten.full_like.default': None,
}
_NEVER_FINITE_RANK_OPS = frozenset({
    'aten.softmax.int', 'aten._softmax.default', 'aten._safe_softmax.default',
    'aten.log_softmax.int', 'aten._log_softmax.default',
    'aten.scaled_dot_product_attention.default', 'aten._scaled_dot_product_flash_attention.default',
    'aten._scaled_dot_product_efficient_attention.default',
    'aten._scaled_dot_product_cudnn_attention.default', 'aten._scaled_dot_product_attention_math.default',
    'aten.amax.default', 'aten.max.dim', 'aten.amin.default', 'aten.min.dim',
})
MEASURE_TEXT = {
    'prefix': 'whole retained prefix', 'newest': 'newest row only',
    'window': 'a fixed window of rows', 'shared': 'storage held by another operand',
}
LAYER_PATH = re.compile(r'(?:^|[._])(?:layers|blocks|layer|h)[._](\d+)(?:[._]|$)')
_VREF_RE = re.compile(r'\bv\d+\b')
_CHUNK_PREFILL_SIZE = 256
_CHUNK_PREFILL_SIZE_CUDA = 2048
_FAST_OP_MAP = {
    'aten.linear.default': torch._C._nn.linear, 'aten.silu.default': torch._C._nn.silu,
    'aten.gelu.default': torch._C._nn.gelu, 'aten.view.default': torch.Tensor.view,
    'aten.expand.default': torch.Tensor.expand, 'aten.contiguous.default': lambda x: x.contiguous(),
    **{f'aten.{op}': getattr(torch, op.split('.')[0]) for op in (
        'relu.default', 'rms_norm.default', 'layer_norm.default', 'embedding.default',
        'matmul.default', 'bmm.default', 'mm.default',
        'add.Tensor', 'add.Scalar', 'sub.Tensor', 'sub.Scalar',
        'mul.Tensor', 'mul.Scalar', 'div.Tensor', 'div.Scalar',
        'exp.default', 'tanh.default', 'sigmoid.default', 'rsqrt.default', 'sqrt.default',
        'neg.default', 'sin.default', 'cos.default', 'cat.default', 'transpose.int',
        'permute.default', 'reshape.default', 'unsqueeze.default', 'squeeze.dim', 'squeeze.dims',
        'select.int', 'chunk.default', 'clone.default', 'pow.Tensor_Scalar', 'pow.Tensor_Tensor',
        'mean.dim', 'sum.dim_IntList', 'amax.default', 'amin.default', 'abs.default',
        'clamp.default', 'where.self', 'where.ScalarOther', 'eq.Tensor', 'ne.Tensor',
        'lt.Tensor', 'le.Tensor', 'gt.Tensor', 'ge.Tensor', 'bitwise_and.Tensor',
        'bitwise_or.Tensor', 'logical_not.default', 'reciprocal.default', 'floor.default', 'ceil.default',
    )},
}
_FAST_KWARG_OPS = {
    'aten.clone.default': (torch.clone, frozenset(('memory_format',))),
    'aten.mean.dim': (torch.mean, frozenset(('dtype',))),
    'aten.sum.dim_IntList': (torch.sum, frozenset(('dtype',))),
    'aten.full.default': (torch.full, frozenset(('dtype', 'device', 'layout'))),
}


def _static(value):
    return value.meta.get('val') if isinstance(value, Node) else value

def _cat_pair(node):
    if str(getattr(node, 'target', '')) != 'aten.cat.default' or not node.args:
        return None
    parts = node.args[0]
    return tuple(parts) if isinstance(parts, (list, tuple)) and len(parts) == 2 else None

def _other_shape(shape, axis):
    return tuple(size for i, size in enumerate(shape) if i != axis)

def materialize_weights(exported):
    validate_purity(exported)
    graph = exported.graph
    values = {
        spec.arg.name: (exported.state_dict if spec.target in exported.state_dict else exported.constants)[spec.target]
        for spec in exported.graph_signature.input_specs
        if spec.kind in (InputKind.PARAMETER, InputKind.BUFFER, InputKind.CONSTANT_TENSOR)}
    candidates = {
        n.args[1] for n in graph.nodes
        if str(n.target) in ('aten.linear.default', 'aten.mm.default', 'aten.matmul.default')
        and len(n.args) > 1 and isinstance(n.args[1], Node)}
    memo = {}

    def _call(node, parents):
        resolve = lambda item: parents[item][0] if isinstance(item, Node) else item
        return node.target(*tree_map(resolve, node.args), **tree_map(resolve, node.kwargs))

    def evaluate(node):
        if node in memo:
            return memo[node]
        res = None
        if node.op == 'placeholder' and node.name in values:
            val = values[node.name]
            res = (val, set(), val.dtype in _FLOAT8)
        elif node.op == 'call_function' and str(node.target) in _EVAL_OPS:
            parents = {p: evaluate(p) for p in node.all_input_nodes}
            if all(v is not None for v in parents.values()):
                with torch.no_grad():
                    val = _call(node, parents)
                res = (val, {str(node.target)}.union(*(v[1] for v in parents.values())), any(v[2] for v in parents.values()))
        memo[node] = res
        return res

    folded, occupied = [], {n.name for n in graph.nodes} | exported.constants.keys() | exported.state_dict.keys()
    for node in graph.nodes:
        if node not in candidates or (result := evaluate(node)) is None:
            continue
        value, flags, fp8 = result
        packed = bool(flags & _SHIFT and flags & _MASK and 'aten.sub.Tensor' in flags)
        if (not (packed or fp8) or 'aten.mul.Tensor' not in flags
                or not isinstance(value, torch.Tensor) or value.ndim != 2 or value.dtype not in FLOAT_DTYPES):
            continue
        idx = len(folded)
        while (name := f'packed_quant_weight_{idx}') in occupied:
            idx += 1
        occupied.add(name)
        with graph.inserting_before(next(n for n in graph.nodes if n.op != 'placeholder')):
            replacement = graph.placeholder(name)
        replacement.meta = dict(node.meta)
        node.replace_all_uses_with(replacement)
        exported.graph_signature.input_specs.append(InputSpec(InputKind.CONSTANT_TENSOR, TensorArgument(name), name))
        exported.constants[name] = value.detach().clone()
        folded.append({'node': node.name, 'kind': 'packed' if packed else 'float8',
                       'shape': list(value.shape), 'dtype': str(value.dtype)})
    if folded:
        for check in list(graph.nodes):
            if str(check.target) == 'aten._assert_tensor_metadata.default':
                parents = {p: memo.get(p) for p in check.all_input_nodes}
                if parents and all(v is not None for v in parents.values()):
                    _call(check, parents)
                    graph.erase_node(check)
        graph.eliminate_dead_code()
        graph.lint()
        exported.graph_module.recompile()
    return folded

@dataclass
class StepContext:
    owner: object
    get: object
    states: dict
    bank: dict
    deposited: set
    position_index: int
    stop_at_history: bool

    def local(self, node, program, detail):
        args, kwargs = local_arguments(self.owner.region, node, self.get)
        return node.target(*args, **kwargs)

    def gated_delta(self, node, program, detail):
        val, self.states[node.name] = program.step(self.states[node.name], self.get(detail['source']))
        return val

    def recurrence(self, node, program, detail):
        val, self.states[node.name] = program.step(self.states[node.name], tuple(self.get(f) for f in detail['frontier']))
        return val

    def constant(self, node, program, detail):
        return detail['value']

    def terminal_selection(self, node, program, detail):
        val = self.get(detail['source'])
        return val.squeeze(detail['axis']) if detail['remove_axis'] else val

    def terminal_tail(self, node, program, detail):
        return node.target(*map_tree(node.args, self.get), **map_tree(node.kwargs, self.get))

    def source_row(self, node, program, detail):
        val = self.get(node)
        return val.narrow(detail['axis'], 0, 1) if 'offsets' not in detail and val.shape[detail['axis']] != 1 else val

    def scan(self, node, program, detail):
        out_dtype = node.meta['val'].dtype
        src = detail.get('source', node.args[0]) if isinstance(detail, dict) else node.args[0]
        fold = detail.get('fold', 'prod' if str(node.target) == 'aten.cumprod.default' else 'sum') if isinstance(detail, dict) else ('prod' if str(node.target) == 'aten.cumprod.default' else 'sum')
        val = self.get(src).to(out_dtype)
        val = val.to(torch.float64) if val.is_floating_point() else val
        head = detail.get('head') if isinstance(detail, dict) else None
        offset = int(detail.get('offset', 0)) if isinstance(detail, dict) else 0
        ax = detail.get('axis') if isinstance(detail, dict) else None
        prefix_part = None
        if offset > 0 and ax is not None:
            prefix_part = val.narrow(ax, 0, offset)
            val = val.narrow(ax, offset, val.shape[ax] - offset)
        if node.name not in self.states:
            val = val.clone()
            if head is not None:
                h_t = head.to(val.dtype)
                if fold == 'prod':
                    val = h_t.prod(dim=ax, keepdim=True) * val
                elif fold == 'logsumexp':
                    val = torch.logaddexp(torch.logsumexp(h_t, dim=ax, keepdim=True), val)
                elif fold == 'max':
                    val = torch.maximum(h_t.amax(dim=ax, keepdim=True), val)
                elif fold == 'min':
                    val = torch.minimum(h_t.amin(dim=ax, keepdim=True), val)
                else:
                    val = h_t.sum(dim=ax, keepdim=True) + val
        else:
            prev = self.states[node.name]
            if fold == 'prod':
                val = prev * val
            elif fold == 'logsumexp':
                val = torch.logaddexp(prev, val)
            elif fold == 'max':
                val = torch.maximum(prev, val)
            elif fold == 'min':
                val = torch.minimum(prev, val)
            else:
                val = prev + val
        self.states[node.name] = val
        if prefix_part is not None:
            return torch.cat((prefix_part, val), dim=ax).to(out_dtype)
        return val.to(out_dtype)

    def prefix_count(self, node, program, detail):
        inc = self.get(detail['source']).sum(dim=detail['axis'], dtype=detail['dtype'])
        prev = self.states.get(node.name)
        self.states[node.name] = cnt = inc if prev is None else prev + inc
        return cnt.to(node.meta['val'].dtype).reshape(tuple(node.meta['val'].shape))

    def position(self, node, program, detail):
        start, meta = detail['start'] + (detail['prelude'] + self.position_index) * detail['step'], node.meta['val']
        return torch.arange(start, start + detail['step'], detail['step'], dtype=meta.dtype, device=meta.device)

    def history(self, node, program, detail):
        length = self.states[node.name]['length'] + 1
        for f in detail['frontier']:
            if f.name not in self.deposited:
                self.deposited.add(f.name)
                dep = self.owner._deposit_mgr
                self.bank[f.name] = dep.deposit(
                    f.name, self.bank.get(f.name), self.get(f),
                    self.owner.bank_axes[f.name], dep.bank_rows(f.name, length))
        if self.stop_at_history:
            self.states[node.name] = {'length': length}
            return DEFERRED
        ops = {f.name: self.bank[f.name] for f in detail['frontier']}
        val, self.states[node.name] = program.step(self.states[node.name], ops, allow_unverified_numerics=True)
        return val.unsqueeze(program.output_axis)

    def frontier(self, node, program, detail, *, solve=False):
        args = tuple(self.get(f).squeeze(ax).to(torch.float64) for f, ax in zip(detail['frontier'], detail['frontier_axes']))
        opts = {'rhs': self.get(detail['rhs']).squeeze(detail['rhs_axis']).to(torch.float64)} if solve else {}
        val, self.states[node.name] = program.step(self.states[node.name], *args, allow_unverified_numerics=True, **opts)
        return val.unsqueeze(detail['output_axis']).to(node.meta['val'].dtype)

    def solve(self, node, program, detail):
        return self.frontier(node, program, detail, solve=True)

def _is_cum_extremum_value(node):
    return (node.target is operator.getitem and len(node.args) == 2 and not node.kwargs
            and node.args[1] == 0 and isinstance(node.args[0], Node)
            and str(node.args[0].target) in ('aten.cummax.default', 'aten.cummin.default'))


def validate_defined_graph(exported):
    validate_purity(exported)
    defined = (POINTWISE | MATRIX | REDUCE | AXIS_SOFTMAX | PAD | PERMUTE | FACTORY | OTHER | RANGE
               | RESHAPE_OPERATORS | NORMALIZATION_OPERATORS | FUSED_MATRIX | _DEFINED_EXTRA)
    for node in exported.graph.nodes:
        if (not (static_partition_selection(node) or projection_selection(node) is not None
                 or scan_result(node) is not None or _is_cum_extremum_value(node))
                and node.op == 'call_function' and isinstance(node.meta.get('val'), torch.Tensor)
                and str(node.target) not in defined and not admissible(node)):
            raise Unsupported(f'No initialized deterministic value rule for {node.target}')

def row_tensor(region, node):
    val = node.meta.get('val')
    return (isinstance(val, torch.Tensor) and val.dtype in FLOAT_DTYPES and val.ndim >= 1
            and region.axes(node) == (0,) and val.shape[0].node.expr == region.symbol)

def prelude_head(region, node):
    shape, pair = _stream_shape(region, node), _cat_pair(node)
    if shape is None or not shape[2] or pair is None or not all(isinstance(p, Node) for p in pair):
        return None
    axis = shape[0]
    for block, stream in (pair, (pair[1], pair[0])):
        bv, sv = block.meta.get('val'), stream.meta.get('val')
        if (isinstance(bv, torch.Tensor) and isinstance(sv, torch.Tensor) and region.source_bound(block)
                and bv.ndim == sv.ndim and bv.shape[axis] == shape[2] and str(sv.shape[axis]) == str(region.symbol)):
            return block
    return None

def scan_rule(region, node, available):
    boundary = cumulative_region(node)
    shape = row_frontier_layout(region, node) if boundary is not None else None
    if boundary is None or shape is None or boundary.source not in available or boundary.axis != shape[0]:
        return None
    head = prelude_head(region, boundary.source)
    head_val = None
    if head is not None:
        head_val = _constant_block(region, head)
        head_val = head.meta.get('val') if head_val is None else head_val
        head_val = head_val if isinstance(head_val, torch.Tensor) else None
    if shape[2] and head_val is None:
        return None
    if shape[2]:
        region.shifted_layouts = getattr(region, 'shifted_layouts', {})
        region.shifted_layouts[node] = shape
    return {'source': boundary.source, 'axis': shape[0], 'offset': shape[2], 'head': head_val, 'fold': boundary.fold}

def position_rule(region, node):
    meta = node.meta.get('val')
    if not isinstance(meta, torch.Tensor):
        return None
    shape = _stream_shape(region, node)
    if (str(node.target) not in _ARANGE_OPS or shape is None or shape[0] != 0 or shape[1] != 1
            or meta.ndim != 1 or meta.device.type not in ('cpu', 'cuda')):
        return None
    start, stop, step = range_arguments(node)
    stop = _static(stop)
    prelude = shape[2] if type(shape[2]) is int else 0
    if (type(start) is not int or type(step) is not int or step == 0 or not isinstance(stop, torch.SymInt)
            or stop.node.expr != region.symbol * step + start + prelude * step
            or set(node.kwargs) - {'start', 'end', 'step', 'dtype', 'device', 'layout', 'pin_memory'}
            or node.kwargs.get('pin_memory') not in (None, False)
            or node.kwargs.get('layout') not in (None, torch.strided)):
        return None
    if meta.dtype in FLOAT_DTYPES:
        lim = {torch.float16: 2**11, torch.bfloat16: 2**8, torch.float32: 2**24, torch.float64: 2**53}[meta.dtype]
        low, high = -lim + 1, lim - 1
    elif meta.dtype in (torch.int32, torch.int64):
        low, high = torch.iinfo(meta.dtype).min, torch.iinfo(meta.dtype).max
    else:
        return None
    if not low <= start <= high:
        return None
    count = (high - start) // step + 1 if step > 0 else (start - low) // (-step) + 1
    i64 = torch.iinfo(torch.int64)
    count = min(count, (i64.max - start) // step if step > 0 else (start - i64.min) // (-step))
    return {'start': start, 'step': step, 'limit': count, 'prelude': prelude}

def _axis_through(node, axis, rank):
    name, args = str(node.target), node.args
    if name in ('aten.t.default', 'aten.t'):
        return 1 - axis if rank == 2 else None
    if name == 'aten.permute.default':
        dims = _static(args[1])
        return int(dims[axis]) if isinstance(dims, (list, tuple)) and len(dims) == rank else None
    if name == 'aten.transpose.int':
        a, b = _static(args[1]), _static(args[2])
        if type(a) is not int or type(b) is not int:
            return None
        return {a % rank: b % rank, b % rank: a % rank}.get(axis, axis)
    return axis

def _constant_lane(region, node, axis):
    val = node.meta.get('val') if isinstance(node, Node) else None
    if not isinstance(val, torch.Tensor) or not 0 <= axis < val.ndim or val.shape[axis] != 1:
        return None
    block = _constant_block(region, node)
    return (block if isinstance(block, torch.Tensor) and block.ndim == val.ndim
            and _other_shape(block.shape, axis) == _other_shape(val.shape, axis) else None)

def _shift_base(region, node, axis, rows, layout=()):
    args, name = getattr(node, 'args', ()), str(getattr(node, 'target', ''))
    val = node.meta.get('val') if isinstance(node, Node) else None
    rank = val.ndim if isinstance(val, torch.Tensor) else None
    if rank is None or not 0 <= axis < rank:
        return None
    if name in _ARANGE_OPS:
        sh = _stream_shape(region, node)
        return (node, sh[2], layout, None) if sh is not None and sh[1] == 1 and sh[2] != 0 else None
    if name in PAD and args:
        before = region.pad_pairs(node)[axis][0]
        if before > 0 and region.pad_fill(node) != 0:
            return None
        res = _shift_base(region, args[0], axis, rows, layout)
        return (res[0], res[1] + before, res[2], res[3]) if res is not None else None
    if name == 'aten.slice.Tensor' and len(args) >= 4 and isinstance(args[0], Node) and args[1] % args[0].meta['val'].ndim == axis:
        if type(start := _static(args[2])) is not int:
            return None
        res = _shift_base(region, args[0], axis, rows, layout)
        return (res[0], res[1] - start, res[2], res[3]) if res is not None else None
    if (pair := _cat_pair(node)) is not None and region.dim(args[1] if len(args) > 1 else 0, rank) == axis:
        head, tail = pair
        if isinstance(tail, Node):
            if _zero_block(region, head) and (res := _shift_base(region, tail, axis, rows, layout)) is not None:
                return res[0], res[1] + int(head.meta['val'].shape[axis]), res[2], res[3]
            if (lane := _constant_lane(region, head, axis)) is not None and (res := _shift_base(region, tail, axis, rows, layout)) is not None:
                return None if res[3] is not None else (res[0], res[1] + int(head.meta['val'].shape[axis]), res[2], lane)
        if _zero_block(region, tail) and isinstance(head, Node) and (res := _shift_base(region, head, axis, rows, layout)) is not None:
            return res
    if node in rows or region.source_bound(node):
        return node, 0, layout, None
    if node.op == 'call_function' and (inner := _axis_through(node, axis, rank)) not in (None, axis):
        return _shift_base(region, args[0], inner, rows, layout + (node,))
    return None

def _eval_node(node, resolve_node):
    operands = []
    for item in node.args:
        val = resolve_node(item) if isinstance(item, Node) else item
        if isinstance(item, Node) and val is None:
            return None
        operands.append(val)
    try:
        with torch.no_grad():
            return node.target(*operands, **node.kwargs)
    except Exception:
        return None

def _parameter_value(region, node, depth=0):
    if depth > 4 or not isinstance(node, Node) or not region.source_bound(node):
        return None
    if node.name in region.parameters:
        return region.parameters[node.name]
    return _eval_node(node, lambda n: _parameter_value(region, n, depth + 1)) if node.op == 'call_function' else None

def _zero_block(region, node):
    val = node.meta.get('val') if isinstance(node, Node) else None
    if not isinstance(val, torch.Tensor) or not all(isinstance(e, int) for e in val.shape):
        return False
    name = str(node.target)
    if name in ('aten.zeros_like.default', 'aten.zeros.default', 'aten.new_zeros.default'):
        return True
    if name == 'aten.full.default':
        fill = node.args[1] if len(node.args) > 1 else node.kwargs.get('fill_value')
        return isinstance(fill, (int, float)) and fill == 0
    return False

def _constant_block(region, node, depth=0, allow_sym_size=False):
    if depth > 6 or not isinstance(node, Node):
        return None
    name = str(node.target)
    if name == 'aten.sym_size.int':
        return 1 if allow_sym_size else None
    val = node.meta.get('val')
    if not isinstance(val, torch.Tensor) or (depth == 0 and any(not isinstance(e, int) for e in val.shape)):
        return None
    if name in ('aten.sum.dim_IntList', 'aten.sum.default'):
        src = node.args[0]
        if any(ax in region.axes(src) or type(src.meta['val'].shape[ax]) is not int for ax in region.reduction_dims(node)):
            return None
    if name in _ARANGE_OPS:
        stop_i = 0 if name == 'aten.arange.default' else 1
        ops = [_constant_block(region, it, depth + 1, allow_sym_size=(i == stop_i)) if isinstance(it, Node) else it
               for i, it in enumerate(node.args[:3])]
        if any(it is None for it in ops):
            return None
        s, e, st = (0, ops[0], 1) if name == 'aten.arange.default' else ((ops[0], ops[1], 1) if name == 'aten.arange.start' else tuple(ops[:3]))
        try:
            return torch.arange(int(s), int(e), int(st), dtype=val.dtype)
        except Exception:
            return None
    if region.source_bound(node) and (rep := _parameter_value(region, node)) is not None:
        return rep
    args = node.args
    if name == 'aten.slice.Tensor' and args and isinstance(args[0], Node) and isinstance(args[1], int) and (pair := _cat_pair(args[0])) is not None:
        head_sh, base_sh = getattr(pair[0].meta.get('val'), 'shape', None), getattr(args[0].meta.get('val'), 'shape', None)
        if head_sh is not None and base_sh is not None and 0 <= args[1] < len(base_sh):
            width, start, end = head_sh[args[1]], args[2], args[3] if len(args) > 3 else None
            if isinstance(width, int) and start == 0 and type(end) is int and end <= width and (lane := _constant_block(region, pair[0], depth + 1)) is not None:
                try:
                    with torch.no_grad():
                        return node.target(lane, *args[1:])
                except Exception:
                    return None
    if node.op != 'call_function' or name not in _CONSTANT_BLOCK_OPS or any(isinstance(it, str) for it in args):
        return None
    return _eval_node(node, lambda n: _constant_block(region, n, depth + 1))

def _replay_layout(row, layout, row_axes=(), *, axis_offset: int = 0):
    for node in reversed(layout or ()):
        name, args = str(node.target), node.args
        inner_rank = row.ndim - axis_offset
        if name in ('aten.t.default', 'aten.t'):
            row = row.transpose(axis_offset, axis_offset + 1)
        elif name == 'aten.permute.default':
            dims = _static(args[1])
            row = row.permute(*range(axis_offset), *(int(d) % inner_rank + axis_offset for d in dims))
        elif name == 'aten.transpose.int':
            row = row.transpose(int(_static(args[1])) % inner_rank + axis_offset,
                                int(_static(args[2])) % inner_rank + axis_offset)
        elif name == 'aten.unsqueeze.default':
            ax = int(_static(args[1])) % (inner_rank + 1)
            row, row_axes = row.unsqueeze(ax + axis_offset), tuple(a + int(a >= ax) for a in row_axes)
        elif name == 'aten.select.int':
            ax = int(_static(args[1])) % inner_rank
            if ax in row_axes or row.shape[ax + axis_offset] != 1:
                raise Unsupported(f'Layout node {name} selects the retained row away')
            row, row_axes = row.select(ax + axis_offset, 0), tuple(a - int(a > ax) for a in row_axes)
        elif name in ('aten.squeeze.dim', 'aten.squeeze.dims'):
            raw = args[1] if name == 'aten.squeeze.dim' else _static(args[1])
            axes = tuple(int(v) % inner_rank for v in ((raw,) if isinstance(raw, int) else raw))
            if any(ax in row_axes for ax in axes):
                raise Unsupported(f'Layout node {name} squeezes the retained row away')
            row = row.squeeze(*(ax + axis_offset for ax in axes))
            row_axes = tuple(a - sum(1 for ax in axes if ax < a) for a in row_axes)
        else:
            raise Unsupported(f'Layout node {name} has no row replay')
    return row, row_axes

def _conv_kernel(region, node):
    boundary = node if isinstance(node, ConvolutionRegion) else causal_convolution(node)
    if boundary is None or not isinstance(val := _parameter_value(region, boundary.weight), torch.Tensor):
        return None
    if val.ndim != 3:
        return None
    out_ch, in_per_g, kern = int(val.shape[0]), int(val.shape[1]), int(val.shape[2])
    bnode = boundary.bias
    bias = _parameter_value(region, bnode) if isinstance(bnode, Node) else _static(bnode)
    if bnode is not None and not isinstance(bias, torch.Tensor):
        return None
    bias_out = None if bias is None else bias.detach().to(torch.float64)
    depthwise = in_per_g == 1 and boundary.groups == out_ch
    weight = val.detach().reshape(out_ch, kern).to(torch.float64) if depthwise else val.detach().clone()
    return out_ch, in_per_g * boundary.groups, kern, weight, bias_out, boundary.dilation, boundary.groups, not depthwise

def conv_row_rule(region, node, rows):
    boundary, axis = convolution_region(node), stream_axis(region, node)
    if boundary is None or axis is None or (kernel := _conv_kernel(region, boundary)) is None:
        return None
    out_ch, in_ch, taps, weight, bias, dilation, groups, conv_general = kernel
    if (resolved := _shift_base(region, boundary.source, boundary.axis, rows)) is None or resolved[3] is not None:
        return None
    base, offset, chain, _ = resolved
    base_axis = boundary.axis
    for hop in chain:
        if (base_axis := _axis_through(hop, base_axis, hop.meta['val'].ndim)) is None:
            return None
    others = [i for i, ext in enumerate(node.meta['val'].shape) if i != axis and isinstance(ext, int) and ext == out_ch]
    if len(others) != 1:
        return None
    hist = boundary.offsets[0]
    res = {'source': base, 'axis': base_axis, 'offset': offset + hist,
           'offsets': tuple(offset + hist - tap * dilation for tap in range(taps)),
           'weights': weight, 'bias': bias, 'channel_axis': others[0],
           'layout': boundary.layout + tuple(chain), 'conv': str(boundary.node.target), 'taps': taps}
    if conv_general:
        res.update(conv_general=True, groups=groups, dilation=dilation, in_channels=in_ch, out_channels=out_ch)
    return res

def step_constant_rule(region, node):
    val = node.meta.get('val')
    if node.op != 'call_function' or not isinstance(val, torch.Tensor) or not all(isinstance(e, int) for e in val.shape):
        return None
    name = str(node.target)
    if name not in _STEP_FILLS:
        block = _constant_block(region, node)
        return None if block is None else {'value': block.to(dtype=val.dtype, device=val.device), 'fill': None}
    fill = _STEP_FILLS[name]
    fill = (node.args[1] if len(node.args) > 1 else node.kwargs.get('fill_value')) if fill is None else fill
    return {'value': torch.full(tuple(val.shape), fill, dtype=val.dtype, device=val.device), 'fill': fill} if isinstance(fill, (int, float, bool)) else None

def prefix_count_rule(region, node, rows):
    if str(node.target) != 'aten.sum.dim_IntList' or len(node.args) < 2 or node.kwargs.get('keepdim', False):
        return None
    op, dims = node.args[0], node.args[1]
    if not (isinstance(op, Node) and op in rows and isinstance(dims, (list, tuple)) and op.meta['val'].dtype == torch.bool):
        return None
    axis, shape = stream_axis(region, op), tuple(node.meta['val'].shape)
    if (axis is None or len(dims) != 1 or type(dims[0]) is not int or dims[0] % op.meta['val'].ndim != axis
            or not shape or any(type(s) is not int for s in shape)):
        return None
    return {'source': op, 'axis': axis, 'dtype': node.meta['val'].dtype}

def source_row_rule(region, node, rows, available=()):
    if (axis := stream_axis(region, node)) is None:
        return None
    name = str(node.target)
    if name in PAD | {'aten.slice.Tensor', 'aten.cat.default'}:
        boundary = delay_region(node, source_bound=region.source_bound)
        if boundary is not None and boundary.source in rows and boundary.offset > 0:
            detail = {'source': boundary.source, 'axis': axis, 'offset': boundary.offset, 'layout': boundary.layout}
            if boundary.prefix is not None:
                detail.update(prefix=boundary.prefix, prefix_axis=boundary.axis)
            if boundary.fill != 0:
                val = boundary.source.meta['val']
                shape = [1 if i == boundary.axis else s for i, s in enumerate(val.shape)]
                if any(type(s) is not int for s in shape):
                    return None
                detail['fill'] = torch.full(shape, boundary.fill, dtype=val.dtype)
            return detail
        if name in PAD:
            return None
    if name == 'aten.cat.default':
        res = _shift_base(region, node, axis, rows)
        return None if res is None or res[3] is None or res[1] <= 0 or res[0] not in rows else {
            'source': res[0], 'axis': axis, 'offset': res[1], 'layout': res[2], 'fill': res[3]}
    if name != 'aten.slice.Tensor':
        return None
    args = node.args
    if (len(args) not in (4, 5) or args[1] % args[0].meta['val'].ndim != axis
            or node.kwargs or (len(args) == 5 and args[4] != 1)):
        return None
    if type(start := _static(args[2])) is not int or (res := _shift_base(region, args[0], axis, rows)) is None:
        return None
    base, pad_before, layout, lane = res
    offset = pad_before - start
    if base not in rows:
        if region.source_bound(base) and offset <= 0:
            return {'source': base, 'axis': axis, 'offset': offset, 'layout': layout}
        return {'source': base, 'axis': axis, 'offset': 0, 'layout': layout} if base in available and offset == 0 else None
    if offset < 0 or (lane is not None and _other_shape(lane.shape, axis) != _other_shape(base.meta['val'].shape, axis)):
        return None
    return {'source': base, 'axis': axis, 'offset': offset, 'layout': layout, **({'fill': lane} if lane is not None else {})}

def temporal_reduction(region, node):
    if stream_axis(region, node) is None:
        return False
    if folded_history_root(region, node) is not None:
        return True
    name, args = str(node.target), node.args
    if name in MATRIX:
        left, right = (v.meta.get('val') for v in args[:2])
        return (isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor)
                and left.ndim >= 1 and right.ndim >= 1 and max(left.ndim, right.ndim) >= 2
                and isinstance(left.shape[-1], torch.SymInt)
                and proved_extent(left.shape[-1].node.expr, region.symbol)
                and right.shape[-1 if right.ndim == 1 else -2] == left.shape[-1])
    if name in ('aten.sum.dim_IntList', 'aten.amax.default'):
        val = args[0].meta.get('val')
        return (isinstance(val, torch.Tensor) and val.ndim >= 2 and region.reduction_dims(node) == (val.ndim - 1,)
                and isinstance(val.shape[-1], torch.SymInt) and proved_extent(val.shape[-1].node.expr, region.symbol))
    return False

def summary_graph(region, output, available, examples, term_budget):
    seen, stack = set(), [output]
    while stack:
        cur = stack.pop()
        if cur in seen or cur in available:
            continue
        seen.add(cur)
        if cur.op == 'call_function':
            if (op := region.op_name(cur)) in _NEVER_FINITE_RANK_OPS:
                raise Unsupported(f'missing export operator semantics: {op}')
            stack.extend(cur.all_input_nodes)
    graph, env, frontier = Graph(), {}, []

    def visit(node):
        if node in env:
            return env[node]
        if node in available:
            frontier.append(node)
            res = algebra_core.canonical_placeholder(graph, node, stream_axis(region, node))
        elif node.op == 'call_function':
            res = graph.node_copy(node, visit)
        else:
            raise Unsupported(f'Summary retains unsupported source {node.name}')
        env[node] = res
        return res

    graph.output(algebra_core.canonical_output(graph, visit(output), output, stream_axis(region, output)))
    graph.lint()
    module, masks = normalize_causal_zero_masks(GraphModule(torch.nn.Module(), graph), region.input_meta.shape[0])
    if sum(1 for n in module.graph.nodes if n.op == 'placeholder') != len(frontier):
        raise Unsupported('Unexpected summary placeholder change')
    src_ex = tuple(examples[n].movedim(stream_axis(region, n), 0).to(torch.float64).clone(
        memory_format=torch.contiguous_format) for n in frontier)
    prog = algebra_core.synthesize(module, src_ex, term_budget=term_budget)
    return TransportProgram(prog), frontier, masks, module.code, getattr(module, '_coordinate_prefix_limit', None)

def measured_retention(rows):
    return '; '.join(f'{n}: {c} row(s), {s} B ({MEASURE_TEXT.get(m, m)})' for n, (m, c, s) in rows.items()) if rows else 'no frontier operand'

def _copy_state(state):
    if isinstance(state, dict):
        return {k: _copy_state(v) for k, v in state.items()}
    if isinstance(state, (tuple, list)):
        return type(state)(_copy_state(v) for v in state)
    return state

