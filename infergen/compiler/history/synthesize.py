"""History synthesis, RowEvaluation, translation invariance, and kernel abort."""
from collections import Counter
import math
import operator
import torch
from torch.fx import Node

from infergen.compiler.capture.algebra_core import Unsupported
from infergen.compiler.analysis.index_domains import (
    LIKE_FACTORIES, NORMALIZATION_OPERATORS, RESHAPE_OPERATORS,
    extent_expression, factory_fill, normalization_dimensions, proved_extent,
    pure_pointwise, reshape_mapping, template_error_obligation,
)
from infergen.compiler.capture.normalize import affine_index
from infergen.compiler.region import (
    FACTORY,
    MATRIX,
    PERMUTE,
    POINTWISE,
    RANGE,
    RegionProgram,
    SOFTMAX,
    crop,
    projection_selection,
)
from infergen.compiler.analysis.sparse_demand import cpu_precision_state
from infergen.compiler.analysis.stream_rules import FUSED_MATRIX, local_rule, stream_axis, stream_layout

from infergen.compiler.history.analysis import (
    _COPY_ALIAS,
    _NOT_OPS,
    _AND,
    _OR,
    _NEGATE_CMP,
    _ORDER_CMP_OPS,
    _ALL_CMP_OPS,
    EXCLUSION_RESHAPE,
    COORDINATE_TRANSCRIPTION,
    _LAYOUT_UNWRAP,
    _TRANSLATION_PASSTHROUGH,
    _BLOCK_EXCLUSION_BAR,
    _UNSET,
    _need,
    _tval,
    _preserves_last2,
    _is_const_factory,
    _leading_unsqueeze_operand,
    negative_infinity_literal,
    _future_exclusion_proof,
    transcription_operand,
    symbolic_shape,
    coordinate_value,
    _block_refusal,
    exclusion_of,
    softmax_mask,
    logsumexp_source,
    _kernel_under,
)
from infergen.compiler.history.frontier import (
    _hard_zero_scores,
    _static_nontemporal_axis,
    _has_symbolic_scalar,
    folded_history_root,
    _causal_mixture,
    _before_feature_broadcast,
    _check_gather_stability,
    _check_slice_stability,
    _check_cat_stability,
    _check_conv_stability,
    _check_index_put_stability,
    _history_subgraph_signature,
)

def _resolve_history_kernel(region, output, subpositions, certificates):
    """Identify the causal history reduction kernel, exclusion witness, and proof summary."""
    folded = folded_history_root(region, output)
    root, subpositions = folded if folded is not None else (output, subpositions)
    name, value, logsumexp, row_maximum = str(root.target), None, None, None
    if name in MATRIX:
        kernel, value = root.args[:2]
        _need(value.meta['val'].ndim >= 1 and stream_layout(region, value) == (max(0, value.meta['val'].ndim - 2), 1, subpositions),
              'History contraction requires a proved row stream as values')
    elif name == 'aten.sum.dim_IntList' and region.reduction_dims(output) == (output.args[0].meta['val'].ndim - 1,):
        logsumexp = logsumexp_source(output)
        kernel = logsumexp if logsumexp is not None else output.args[0]
    elif name in ('aten.amax.default', 'aten.max.dim') and region.reduction_dims(output) == (output.args[0].meta['val'].ndim - 1,):
        kernel, row_maximum = output.args[0], output
    else:
        raise Unsupported('History contraction has no causal reduction rule')
    shape, kernel_time = tuple(kernel.meta['val'].shape), region.input_meta.shape[0] * subpositions
    _need(len(shape) >= 2 and all(proved_extent(extent_expression(s), extent_expression(kernel_time)) for s in shape[-2:])
          and all(type(s) is int and s >= 1 for s in shape[:-2]),
          'History contraction needs static batches of square time-by-time kernels')
    _need(stream_axis(region, output) is not None, 'History contraction output must have one unchanged time axis')
    exclusion, block, mixture_leaves, finite_factors = None, None, set(), ()
    if logsumexp is not None or row_maximum is not None:
        source, exclusion = exclusion_of(region, kernel if row_maximum is not None else logsumexp, certificates,
                                         'Row reduction mask is not proved to exclude every future key')
        proof = ('stable logsumexp normalizer; future logits are at most a proven exclusion constant for every key > query; stable mask and score coordinates'
                 if row_maximum is None else
                 'key-axis row maximum; future logits are at most a proven exclusion constant, so appending a key cannot raise the maximum; stable mask and score coordinates')
        return name, value, subpositions, kernel, kernel_time, source, exclusion, block, mixture_leaves, finite_factors, proof
    wrapper, hard = kernel, None
    if (hard_where := _hard_zero_scores(region, wrapper)) is not None:
        kernel, hard, source, retained = hard_where, hard_where, hard_where, None
        proof = 'positional hard mask, verified zero on every entry beyond the diagonal, so future keys carry exactly zero weight rather than a small one; stable score coordinates'
    else:
        kernel, retained = _kernel_under(wrapper)
        if kernel is None:
            def certify_leaf(leaf):
                masked = leaf.args[0]
                if str(masked.target) not in ('aten.masked_fill.Scalar', 'aten.where.self'):
                    return False
                res = _future_exclusion_proof(masked, kernel_time)
                if res is None or res[2] != -math.inf:
                    return False
                certificates.append(res[0])
                return True
            if (mixture := _causal_mixture(wrapper, kernel_time, certify_leaf)) is not None:
                mixture_leaves, finite_factors = mixture
                kernel = hard = source = wrapper
                proof = 'causal softmax probabilities combined over fixed feature axes; query-only factors checked finite before commit; stable coordinates'
    _need(kernel is not None or hard is not None, 'History contraction needs an explicit causal triangular or softmax kernel')
    if hard is None:
        if str(kernel.target) in SOFTMAX:
            try:
                source, exclusion = softmax_mask(region, kernel, certificates, retained, time=kernel_time)
            except _block_refusal as refusal:
                if refusal.block is None:
                    raise
                _need(subpositions == 1, 'Subposition history requires a causal mask within each token')
                block, source, exclusion = refusal.block, kernel.args[0], (kernel.args[0], _BLOCK_EXCLUSION_BAR)
            proof = 'native key-axis softmax; future logits are at most a proven exclusion constant for every key > query; stable mask and score coordinates'
        elif str(kernel.target) == 'aten.tril.default':
            diag = kernel.args[1] if len(kernel.args) > 1 else kernel.kwargs.get('diagonal', 0)
            _need(type(diag) is int and diag <= 0, 'History contraction includes unproved future positions')
            source = kernel.args[0]
            proof = 'tril diagonal <= 0; stable operand coordinates; only fixed-feature contractions inside kernel'
        else:
            raise Unsupported('History contraction needs an explicit causal triangular or softmax kernel')
    return name, value, subpositions, kernel, kernel_time, source, exclusion, block, mixture_leaves, finite_factors, proof


_STABILITY_UNHANDLED = object()


def _check_norm_stability(region, node, args, recurse):
    src = args[0] if args else None
    norm_shape = args[1] if len(args) > 1 else None
    _need(isinstance(src, Node), 'History normalization needs a tensor operand')
    try:
        dims = normalization_dimensions(src.meta['val'].shape, norm_shape)
    except ValueError as err:
        raise Unsupported(f'History normalization needs fixed feature dimensions: {err}') from err
    _need(all(_static_nontemporal_axis(region, src, d) is not None and _static_nontemporal_axis(region, node, d) is not None for d in dims),
          'History normalization takes its statistics along a dynamic or temporal axis')
    recurse(src)
    return True


def _check_reduction_stability(region, node, args, recurse):
    operand = args[0] if args else None
    _need(isinstance(operand, Node), 'History reduction needs a tensor operand')
    if node.name in getattr(region, 'prefix_values', ()):
        return True
    try:
        dims = tuple(region.reduction_dims(node))
    except Exception as err:
        raise Unsupported(f'History reduction dimensions must be fixed: {err}') from err
    _need(bool(dims) and all(_static_nontemporal_axis(region, operand, d) is not None for d in dims),
          'History reduction folds a dynamic or temporal axis, so its old coordinates would move')
    recurse(operand)
    return True


def _check_slice_scatter_stability(args, recurse):
    _need(len(args) >= 5 and all(type(a) is int for a in args[2:5]), 'History slice_scatter bounds must be fixed integers')
    _need(-args[0].meta['val'].ndim <= args[2] < args[0].meta['val'].ndim, 'History slice_scatter axis must be a valid dimension')
    _need(args[3] >= 0, 'History slice_scatter start must be non-negative')
    _need(len(args) <= 5 or args[5] == 1, 'History slice_scatter step must be one')
    for operand in args[:2]:
        _need(isinstance(operand, Node), 'History slice_scatter operands must be tensors')
        recurse(operand)
    return False


def _check_repeat_stability(region, node, args, recurse):
    reps = args[1] if len(args) > 1 else node.kwargs.get('repeats')
    src = args[0]
    _need(isinstance(reps, (list, tuple)) and isinstance(src, Node), 'History repeat factors must be a fixed sequence')
    _need(all(type(f) is int and f >= 0 for f in reps), 'History repeat factors must be non-negative integers')
    _need(len(reps) >= src.meta['val'].ndim, 'History repeat factors must cover every source axis')
    off = len(reps) - src.meta['val'].ndim
    for axis, size in enumerate(src.meta['val'].shape):
        _need(not ((axis in region.axes(src) or type(size) is not int) and reps[axis + off] != 1),
              'History repeat tiles the growing axis, which duplicates an element across coordinates')
    recurse(src)
    return False


def _check_shape_or_select_stability(region, node, op, args, recurse):
    if op in MATRIX or op == 'aten.linear.default' or op in FUSED_MATRIX:
        left, right = args[1:3] if op in FUSED_MATRIX else args[:2]
        _need(left.meta['val'].ndim >= 2 and right.meta['val'].ndim >= 2, 'History kernel matrix operands require rank at least two')
        _need(not (isinstance(left.meta['val'].shape[-1], torch.SymInt) or isinstance(right.meta['val'].shape[-2], torch.SymInt)),
              'History kernel has a growing unmasked contraction')
        return False
    if op in RESHAPE_OPERATORS:
        try:
            reshape_mapping(symbolic_shape(args[0]), symbolic_shape(node), region.axes(args[0]), region.axes(node))
        except ValueError as err:
            raise Unsupported(f'History reshape {op} moves old coordinates: {err}') from err
        return False
    if op in PERMUTE or op == 'aten.unsqueeze.default':
        _need(not any(isinstance(a, Node) for a in args[1:]), 'History permutation coordinates must be fixed')
        return False
    if op == 'aten.cumsum.default':
        src = args[0]
        _need(isinstance(src, Node) and len(args) >= 2 and type(args[1]) is int and -src.meta['val'].ndim <= args[1] < src.meta['val'].ndim,
              'History cumsum needs a fixed axis and a tensor source')
        recurse(src)
        return True
    if op == 'aten.select.int':
        _need(type(args[2]) is int and args[2] >= 0, 'History select index must be a fixed non-negative integer')
        _need(type(args[1]) is int and -args[0].meta['val'].ndim <= args[1] < args[0].meta['val'].ndim, 'History select axis must be a fixed valid dimension')
        return False
    if op == 'aten.copy.default':
        _need(isinstance(args[1], Node) and tuple(node.meta['val'].shape) == tuple(args[1].meta['val'].shape), 'History copy source must have the destination shape')
        recurse(args[1])
        return False
    if op in ('aten.tril.default', 'aten.triu.default'):
        diag = args[1] if len(args) > 1 else node.kwargs.get('diagonal', 0)
        _need(type(diag) is int and node.meta['val'].ndim >= 2, 'History mask triangle coordinates must be fixed')
        return False
    return _STABILITY_UNHANDLED


def _check_factory_range_pad_stability(region, node, op, args, certificates, recurse):
    if op in FACTORY:
        fill = factory_fill(node)
        _need(not (isinstance(fill, Node) or _has_symbolic_scalar(fill)), 'History fill value must be fixed')
        if op in LIKE_FACTORIES and (obligation := template_error_obligation(args[0])) is not None:
            raise Unsupported(f'Like template has an unproved source error obligation: {obligation}')
        return True
    if op in RANGE:
        index = affine_index(node, region.input_meta.shape[0])
        _need(index is not None, 'History range requires proved integer affine coordinates')
        certificates.append(index.prefix_limit)
        return True
    if op == 'aten.pad.default':
        _need(region.pad_options(node).get('mode', 'constant') == 'constant', 'History padding must be constant')
        _need(all(l >= 0 and r >= 0 for l, r in region.pad_pairs(node)), 'History padding must not crop the operand')
        recurse(args[0])
        return True
    return _STABILITY_UNHANDLED


def _check_history_op_stability(region, node, op, args, available, mixture_leaves, certificates, recurse):
    """Validate old-coordinate stability for a single call_function node; returns True if recursion already handled."""
    if node in mixture_leaves or op in ('aten.squeeze.dims', 'aten.squeeze.dim', 'aten.squeeze.default', 'aten.expand.default'):
        recurse(args[0])
        return True
    if node.target is operator.getitem:
        recurse(region.tuple_projection(node)[0] if projection_selection(node) is not None else region.partition(node)[0])
        return True
    if (rule := local_rule(region, node, available)) is not None:
        for child in (args[:1] if rule['shape_arguments_only'] else node.all_input_nodes):
            recurse(child)
        return True
    if op in POINTWISE or pure_pointwise(node):
        _need(not (_has_symbolic_scalar(args) or _has_symbolic_scalar(node.kwargs)), f'History pointwise operator {op} depends on a symbolic length scalar')
        return False
    if op in COORDINATE_TRANSCRIPTION:
        _need((operand := transcription_operand(op, args)) is not None, f'History transcription {op} has a tensor-valued attribute that could move elements')
        recurse(operand)
        return True
    if op in NORMALIZATION_OPERATORS:
        return _check_norm_stability(region, node, args, recurse)
    if op in ('aten.sum.dim_IntList', 'aten.sum.default', 'aten.max.dim', 'aten.amax.default', 'aten.mean.dim', 'aten.linalg_vector_norm.default'):
        return _check_reduction_stability(region, node, args, recurse)
    if op in ('aten.gather.default', 'aten.index.Tensor'):
        _check_gather_stability(region, node, op, recurse)
        return True
    if op == 'aten.slice.Tensor':
        _check_slice_stability(region, node)
        return False
    if op == 'aten.slice_scatter.default':
        return _check_slice_scatter_stability(args, recurse)
    if op == 'aten.repeat.default':
        return _check_repeat_stability(region, node, args, recurse)
    if op == 'aten.sym_size.int':
        return True
    if op == 'aten.cat.default':
        _check_cat_stability(node, recurse)
        return False
    if op in ('aten.convolution.default', 'aten.conv1d.default'):
        _check_conv_stability(region, node, recurse)
        return True
    if op in ('aten.index_put.default', 'aten.index_put_.default'):
        _check_index_put_stability(region, node, recurse)
        return True
    if op == 'aten.embedding.default':
        return False
    if (handled := _check_shape_or_select_stability(region, node, op, args, recurse)) is not _STABILITY_UNHANDLED:
        return handled
    if (handled := _check_factory_range_pad_stability(region, node, op, args, certificates, recurse)) is not _STABILITY_UNHANDLED:
        return handled
    raise Unsupported(f'No old-coordinate stability rule for {op}')


def synthesize_history(region, output, available, finite_rejection):
    cache = getattr(region, '_history_cache', None)
    if cache is None:
        region._history_cache = cache = {}
    sig, nodes_by_id, node_to_id = _history_subgraph_signature(region, output, available)
    if sig is not None and (entry := cache.get(sig)) is not None:
        tmpl, f_ids, fmc_id, ff_ids, rf_ids, demand_by_pos, proof = entry
        frontier = tuple(nodes_by_id[i] for i in f_ids)
        fmc = None if fmc_id is None else nodes_by_id[fmc_id]
        ff = tuple((nodes_by_id[i], qax) for i, qax in ff_ids)
        rf = frozenset(nodes_by_id[i] for i in rf_ids)
        program = tmpl._clone_for_region(region, output, frontier, finite_rejection, fmc, ff, rf, demand_by_pos)
        return program, {'frontier': list(frontier), 'frontier_axes': program.frontier_axes, 'output_axis': program.output_axis, 'proof': proof}

    certificates = []
    name, value, subpositions, kernel, kernel_time, source, exclusion, block, mixture_leaves, finite_factors, proof = (
        _resolve_history_kernel(region, output, 1, certificates)
    )
    certificates = [cap // subpositions if cap != math.inf else cap for cap in certificates]
    frontier, seen, reconstructed_frontiers = [], set(), set()

    def positional(node):
        return coordinate_value(node, region.input_meta.shape[0]) or (subpositions > 1 and coordinate_value(node, kernel_time))

    def stable_coordinates(node):
        if node in seen:
            return
        seen.add(node)
        if node in getattr(region, 'constant_values', ()) or (str(node.target) in FACTORY and positional(node)):
            return
        if node in available:
            if stream_axis(region, node) is not None:
                if (compact := _before_feature_broadcast(region, node, available)) is not None:
                    reconstructed_frontiers.add(node)
                    stable_coordinates(compact)
                else:
                    frontier.append(node)
                return
            if stream_layout(region, node) is not None:
                for child in node.all_input_nodes:
                    stable_coordinates(child)
                return
        if region.source_bound(node) or positional(node) or not isinstance(node.meta.get('val'), torch.Tensor):
            return
        _need(node.op == 'call_function', f'Unproved history operand {node.name}')
        if not _check_history_op_stability(
            region, node, str(node.target), node.args, available, mixture_leaves, certificates, stable_coordinates,
        ):
            for child in node.all_input_nodes:
                stable_coordinates(child)

    stable_coordinates(source)
    if name in MATRIX:
        stable_coordinates(value)
    witness, threshold = exclusion if exclusion is not None else (None, None)
    future_mask_check = witness if block is not None or (str(kernel.target) in SOFTMAX and str(source.target) in ('aten.add.Tensor', 'aten.add.Scalar')) else None
    if future_mask_check is not None:
        proof += '; original mask operand re-checked on every new old-query/new-key column before retaining prior outputs'
    limit, frontier = min(certificates, default=math.inf), list(dict.fromkeys(frontier))
    from infergen.compiler.history.program import HistoryProgram
    program = HistoryProgram(region, output, tuple(frontier), finite_rejection, future_mask_check, threshold,
                             None if limit == math.inf else limit, block=block, subpositions=subpositions,
                             finite_factors=finite_factors, reconstructed_frontiers=reconstructed_frontiers)
    if (sig is not None and len(cache) < 256
            and all(f in node_to_id for f in program.frontier)
            and (program.future_mask_check is None or program.future_mask_check in node_to_id)
            and all(fn in node_to_id for fn, _ in program.finite_factors)
            and all(rn in node_to_id for rn in program.reconstructed_frontiers)):
        cache[sig] = (
            program,
            tuple(node_to_id[f] for f in program.frontier),
            None if program.future_mask_check is None else node_to_id[program.future_mask_check],
            tuple((node_to_id[fn], qax) for fn, qax in program.finite_factors),
            tuple(node_to_id[rn] for rn in program.reconstructed_frontiers),
            tuple(program.demand.get(f) for f in program.frontier),
            proof,
        )
    return program, {'frontier': frontier, 'frontier_axes': program.frontier_axes, 'output_axis': program.output_axis, 'proof': proof}

class RowEvaluation(RegionProgram):
    def __init__(self, region, histories, length, *, retained_origins=None, reconstructed_frontiers=(), record_reads=False):
        self.graph_module, self.parameters, self.inputs, self.axes_cache = region.graph_module, region.parameters, None, region.axes_cache
        self.input_name, self.input_meta, self.symbol = region.input_name, region.input_meta, region.symbol
        for attr in ('_shape_specs', '_op_names'):
            if getattr(region, attr, None) is None:
                setattr(region, attr, {})
            setattr(self, attr, getattr(region, attr))
        self.histories, self.length, self.retained_origins = histories, length, (retained_origins or {})
        self.reconstructed_frontiers, self.record_reads, self.old_length = reconstructed_frontiers, record_reads, 0
        self.read_extent, self.bound_inputs = {}, frozenset(histories)
        self.local, self.shape_cache, self.stats = {}, {}, Counter()
        self.caches, self.cache_validated, self.cache_validating = {}, set(), set()
        self.projection_requests, self.native_values, self.prefix_flat = {}, {}, None
        self.nodes = region.nodes
        self.value_bounds, self.finite_rows, self.old_finite_rows = {}, {}, {}
        self.stability, self.unchanged_memo, self.original_metadata = {}, {}, {}
        self.numerical_backend = getattr(region, 'numerical_backend', None) or cpu_precision_state()
        self.materialized, self.fallback_nodes = set(), set()

    def get(self, node, box):
        box, shape = tuple(box), self.shape(node)
        _need(len(box) == len(shape) and all(0 <= lo <= hi <= sz for (lo, hi), sz in zip(box, shape)),
              'History demand is outside the original tensor')
        if self.record_reads and node in self.histories and (axes := self.axes(node)):
            lo, hi = box[axes[0]]
            prev = self.read_extent.get(node)
            self.read_extent[node] = (lo, hi) if prev is None else (min(lo, prev[0]), max(hi, prev[1]))
        if node in self.retained_origins:
            axis, origin = self.retained_origins[node]
            if box[axis][0] < origin and all(lo < hi for lo, hi in box):
                raise Unsupported(f'{node.name}: history demand reads a row outside the retained suffix')
        key = node.name, box
        if key not in self.local:
            val = crop(self.histories[node], box) if node in self.histories else self.evaluate(node, box)
            self.local[key] = val.contiguous() if node not in self.histories and node in self.reconstructed_frontiers else val
        return self.local[key]

    def evaluate(self, node, box):
        name, args = self.op_name(node), node.args
        if name in ('aten.tril.default', 'aten.triu.default'):
            val = self.get(args[0], box)
            diag = args[1] if len(args) > 1 else node.kwargs.get('diagonal', 0)
            rows, cols = torch.arange(*box[-2], device=val.device), torch.arange(*box[-1], device=val.device)
            sel = (cols[None, :] <= rows[:, None] + diag) if name == 'aten.tril.default' else (cols[None, :] >= rows[:, None] + diag)
            return torch.where(sel, val, torch.zeros((), dtype=val.dtype, device=val.device))
        if name in MATRIX and (args[1].meta['val'].ndim == 1 or len(box) == 2):
            if args[1].meta['val'].ndim == 1:
                ext = self.shape(args[1])[0]
                a, b = self.get(args[0], box + ((0, ext),)), self.get(args[1], ((0, ext),))
            else:
                a = self.get(args[0], (box[0], (0, self.shape(args[0])[1])))
                b = self.get(args[1], ((0, self.shape(args[1])[0]), box[1]))
            result = node.target(a, b, **node.kwargs)
            self.require_finite(result, node)
            return result
        return super().evaluate(node, box)

def probe_operands(region, frontier, length):
    operands = {}
    for node in frontier:
        shape, axis, meta = region.shape(node, length), stream_axis(region, node), node.meta['val']
        if meta.dtype == torch.int64 and axis is not None:
            view = [1] * len(shape)
            view[axis] = length
            operands[node] = torch.arange(length, dtype=torch.int64, device=meta.device).reshape(view).expand(shape).clone()
        else:
            operands[node] = torch.zeros(shape, dtype=meta.dtype, device=meta.device)
    return operands

def _subposition_factor(size, time):
    if size == time:
        return 1
    if isinstance(size, torch.SymInt) and isinstance(time, torch.SymInt):
        ratio = size.node.expr / time.node.expr
        if ratio.is_Integer and int(ratio) >= 1:
            return int(ratio)
    return None

def _extract_softmax_neg_inf_cond(masked):
    if not isinstance(masked, Node) or len(masked.args) != 3:
        return None
    op, args = str(masked.target), masked.args
    spec = {
        'aten.masked_fill.Scalar': (args[1], ((args[2], True),)),
        'aten.where.self': (args[0], ((args[2], False), (args[1], True))),
        'aten.where.ScalarOther': (args[0], ((args[2], False),)),
        'aten.where.ScalarSelf': (args[0], ((args[1], True),)),
    }.get(op)
    if spec is None or not (isinstance(spec[0], Node) and spec[0].meta['val'].dtype == torch.bool):
        return None
    return next(((spec[0], flag) for val, flag in spec[1] if negative_infinity_literal(val)), None)

def _masked_condition(region, output):
    node = output
    while isinstance(node, Node) and str(node.target) in _LAYOUT_UNWRAP:
        node = node.args[0]
    if not isinstance(node, Node) or str(node.target) not in MATRIX:
        return None
    kernel = node.args[0]
    if (kval := _tval(kernel)) is None or _subposition_factor(kval.shape[-1], region.input_meta.shape[0]) is None:
        return None
    key_extent, key_axis, seen = kval.shape[-1], kval.ndim - 1, set()
    def _same_ext(x, y):
        return (x.node.expr if isinstance(x, torch.SymInt) else x) == (y.node.expr if isinstance(y, torch.SymInt) else y)
    while isinstance(kernel, Node) and id(kernel) not in seen:
        seen.add(id(kernel))
        op, val = str(kernel.target), _tval(kernel)
        if op in SOFTMAX:
            dim = (kernel.args[1] if len(kernel.args) > 1 else -1) % kernel.meta['val'].ndim
            return _extract_softmax_neg_inf_cond(kernel.args[0]) if dim == key_axis else None
        if val is None:
            return None
        if op in (*_COPY_ALIAS, 'aten._to_copy.default', 'aten.to.dtype', 'aten.expand.default'):
            if (sval := _tval(kernel.args[0])) is None:
                return None
            off = val.ndim - sval.ndim
            if key_axis < off or sval.shape[key_axis - off] != key_extent:
                return None
            key_axis, kernel = key_axis - off, kernel.args[0]
        elif op in PERMUTE:
            key_axis, kernel = region.permutation(kernel)[key_axis], kernel.args[0]
        elif op == 'aten.unsqueeze.default':
            axis = kernel.args[1] % val.ndim
            if axis == key_axis:
                return None
            key_axis, kernel = key_axis - int(key_axis > axis), kernel.args[0]
        elif op in (*EXCLUSION_RESHAPE, 'aten.squeeze.dim', 'aten.squeeze.default'):
            if (sval := _tval(kernel.args[0])) is None:
                return None
            v_axes, out_axes = [i for i, d in enumerate(sval.shape) if _same_ext(d, key_extent)], [i for i, d in enumerate(val.shape) if _same_ext(d, key_extent)]
            if len(v_axes) != len(out_axes) or key_axis not in out_axes:
                return None
            src_axis = v_axes[out_axes.index(key_axis)]
            if op in EXCLUSION_RESHAPE:
                s_suf, v_suf = sval.shape[src_axis + 1:], val.shape[key_axis + 1:]
                if any(type(d) is not int for d in (*s_suf, *v_suf)) or math.prod(s_suf) != math.prod(v_suf):
                    return None
            key_axis, kernel = src_axis, kernel.args[0]
        elif op == 'aten.mul.Tensor' and len(kernel.args) == 2:
            def has_key(x):
                if (xv := _tval(x)) is None or key_axis < (off := val.ndim - xv.ndim):
                    return False
                return _same_ext(xv.shape[key_axis - off], key_extent)
            a, b = kernel.args
            ha, hb = has_key(a), has_key(b)
            if ha == hb:
                return None
            src = a if ha else b
            key_axis, kernel = key_axis - (val.ndim - src.meta['val'].ndim), src
        elif op in ('aten.bmm.default', 'aten.matmul.default') and key_axis == val.ndim - 1:
            av, bv = _tval(kernel.args[0]), _tval(kernel.args[1])
            if av is None or bv is None or _same_ext(av.shape[-1], key_extent) or _same_ext(bv.shape[-2], key_extent) or not _same_ext(bv.shape[-1], key_extent):
                return None
            key_axis, kernel = bv.ndim - 1, kernel.args[1]
        else:
            return None
    return None

def _old_key_bound(node, expected, time):
    if not isinstance(node, Node):
        return None
    name, args = str(node.target), node.args
    if name in _NOT_OPS:
        return _old_key_bound(args[0], not expected, time)
    if name in _AND or name in _OR:
        bounds = [_old_key_bound(a, expected, time) for a in args]
        if expected == (name in _AND):
            return max(bounds) if all(b is not None for b in bounds) else None
        valid = [b for b in bounds if b is not None]
        return min(valid) if valid else None
    if name in EXCLUSION_RESHAPE or name == 'aten.expand.default':
        return _old_key_bound(args[0], expected, time) if _preserves_last2(node, args[0]) else None
    if (unsqueezed := _leading_unsqueeze_operand(node)) is not None:
        return _old_key_bound(unsqueezed, expected, time)
    if name not in _ORDER_CMP_OPS or len(args) != 2:
        return None
    left, right, shape = affine_index(args[0], time), affine_index(args[1], time), tuple(node.meta['val'].shape)
    domain = time.node.shape_env.bound_sympy(time.node.expr).upper if isinstance(time, torch.SymInt) else time
    if left is None or right is None or len(shape) < 2 or shape[-2:] != (time, time) or min(left.prefix_limit, right.prefix_limit) < domain:
        return None
    x, y = ((0,) * (len(shape) - len(v.coefficients)) + v.coefficients for v in (left, right))
    coeff = tuple(a - b for a, b in zip(x, y))
    if any(coeff[:-2]) or coeff[-2] != -coeff[-1] or not coeff[-2]:
        return None
    op = name.split('.')[1] if expected else _NEGATE_CMP[name.split('.')[1]]
    slope, constant = coeff[-2], left.offset - right.offset
    if op in ('lt', 'le'):
        slope, constant = -slope, -constant
    return max(1, -((constant - int(op in ('lt', 'gt'))) // slope)) if slope > 0 else None

def _translation_invariant(region, output, frontier, *, time=None):
    base_time = region.input_meta.shape[0]
    time = base_time if time is None else time
    domain = time.node.shape_env.bound_sympy(time.node.expr).upper if isinstance(time, torch.SymInt) else time
    memo = {node: True for node in frontier}

    def shift(value):
        idx = affine_index(value, time)
        if idx is None or idx.prefix_limit < domain:
            return None
        shape = tuple(value.meta['val'].shape) if isinstance(value, Node) else ()
        return sum(c for c, sz in zip(idx.coefficients, shape) if sz == time)

    def _single_stream(shape):
        dyn = [(i, d) for i, d in enumerate(shape) if not isinstance(d, int)]
        if len(dyn) != 1 or (fac := _subposition_factor(dyn[0][1], base_time)) is None:
            return None
        ax = dyn[0][0]
        if any(type(d) is not int for i, d in enumerate(shape) if i != ax):
            return None
        return ax, fac, math.prod(shape[:ax]), fac * math.prod(shape[ax + 1:])

    def _same_time_segments(s1, s2):
        idx1, idx2 = [i for i, d in enumerate(s1) if d == time], [i for i, d in enumerate(s2) if d == time]
        if (not idx1 or len(idx1) != len(idx2) or any(type(d) is not int for i, d in enumerate(s1) if i not in idx1)
                or any(type(d) is not int for i, d in enumerate(s2) if i not in idx2)):
            return False
        b1, b2 = [-1, *idx1, len(s1)], [-1, *idx2, len(s2)]
        return all(math.prod(s1[b1[k] + 1:b1[k + 1]]) == math.prod(s2[b2[k] + 1:b2[k + 1]]) for k in range(len(b1) - 1))

    def invariant(node):
        if isinstance(node, (tuple, list)):
            return all(invariant(v) for v in node)
        if isinstance(node, dict):
            return all(invariant(v) for v in node.values())
        if not isinstance(node, Node):
            return not isinstance(node, (torch.Tensor, torch.SymInt, torch.SymFloat, torch.SymBool))
        if node in memo:
            return memo[node]
        name, args, val, delta = str(node.target), node.args, _tval(node), shift(node)
        if val is not None and all(type(s) is int for s in val.shape) and region.source_bound(node):
            result = True
        elif name in EXCLUSION_RESHAPE | {'aten.expand.default'}:
            sv = _tval(args[0])
            if val is not None and sv is not None:
                p1, p2 = _single_stream(sv.shape), _single_stream(val.shape)
                if name == 'aten.expand.default':
                    ok = ((val.ndim >= 2 and sv.ndim >= 2 and tuple(val.shape[-2:]) == tuple(sv.shape[-2:]) == (time, time)
                           and all(type(s) is int for s in (*val.shape[:-2], *sv.shape[:-2])))
                          or (p1 is not None and p2 is not None and p1[1] == p2[1] and (len(sv.shape) - p1[0]) == (len(val.shape) - p2[0])))
                else:
                    ok = _same_time_segments(sv.shape, val.shape) or (p1 is not None and p2 is not None and p1[2:] == p2[2:])
                result = ok and invariant(args[0])
            else:
                result = False
        elif delta is not None:
            result = delta == 0
        elif name in _ALL_CMP_OPS and len(args) == 2:
            l, r = shift(args[0]), shift(args[1])
            result = (l is not None and l == r) or (invariant(args) and invariant(node.kwargs))
        elif name == 'aten.scalar_tensor.default' or _is_const_factory(node) or (
                name == 'aten.index.Tensor' and len(args) == 2 and _is_const_factory(args[0])):
            result = True
        elif name == 'aten.slice.Tensor' and tuple(args[2:]) in ((0, 9223372036854775807), (0, 9223372036854775807, 1)):
            result = invariant(args[0])
        elif name in _TRANSLATION_PASSTHROUGH:
            result = invariant(args) and invariant(node.kwargs)
        else:
            result = False
        memo[node] = result
        return result

    return invariant(output)

def mask_band(region, output, frontier, probes=(16, 32)):
    if (found := _masked_condition(region, output)) is None:
        return None
    cond, expected = found
    cshape = tuple(cond.meta['val'].shape)
    if len(cshape) < 2 or cshape[-2] != cshape[-1]:
        return None
    if (sub := _subposition_factor(cshape[-2], region.input_meta.shape[0])) is None:
        return None
    sub_time = cshape[-2]
    bound = _old_key_bound(cond, expected, sub_time)
    if bound is None or not _translation_invariant(region, output, frontier, time=sub_time):
        return None
    return bound if sub == 1 else 1 + (bound - 1 + sub - 1) // sub

def frontier_demand(region, output, frontier, future_mask_check, probes=(2, 3), block=1, subpositions=1, *, band=_UNSET):
    if band is _UNSET:
        band = mask_band(region, output, frontier)
    read = {}
    for length in probes:
        ev = RowEvaluation(region, probe_operands(region, frontier, length), length, record_reads=True)
        try:
            if future_mask_check is not None and length > block:
                box = list(ev.full(future_mask_check))
                edge, end = subpositions * (length - block), subpositions * length
                box[-2], box[-1] = (0, edge), (edge, end)
                ev.get(future_mask_check, tuple(box))
            box = list(ev.full(output))
            box[region.axes(output)[0]] = max(0, length - block), length
            ev.get(output, tuple(box))
        except Exception:
            return {node: ('prefix', 0) for node in frontier}
        for node, extent in ev.read_extent.items():
            read.setdefault(node, []).append((extent, length))
    return {
        node: (('newest', 1) if len(ps := read.get(node, [])) >= 2 and all(lo == sz - 1 and hi == sz for (lo, hi), sz in ps)
               else (('window', band) if ps and band is not None else ('prefix', 0)))
        for node in frontier
    }

def _lin_code(lin):
    k, b, c = lin
    parts = [*([] if not k else ['kept' if k == 1 else ('-kept' if k == -1 else f'{k}*kept')]),
             *([] if not b else ['block' if b == 1 else ('-block' if b == -1 else f'{b}*block')])]
    if c or not parts:
        parts.append(str(c))
    expr = parts[0]
    for p in parts[1:]:
        expr += f' - {p[1:]}' if p.startswith('-') else f' + {p}'
    return expr

def _lin_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def _lin_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

def _lin_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)

def _box_shape_str(box):
    ext = ', '.join(_lin_code(_lin_sub(hi, lo)) for lo, hi in box)
    return f'({ext},)' if len(box) == 1 else f'({ext})'

def _broadcast_dims(dims, box):
    sel = box[-len(dims):] if dims else ()
    return tuple((((0, 0, 0), (0, 0, 1)) if d == (0, 0, 1) else iv) for d, iv in zip(dims, sel))

def _query_row_box(sh, subpos=1):
    return tuple((((subpos, -subpos, 0), (subpos, 0, 0)) if i == len(sh) - 2 else ((0, 0, 0), d)) for i, d in enumerate(sh))

class _KernelAbort(Exception):
    pass

def _req(cond):
    if not cond:
        raise _KernelAbort()

