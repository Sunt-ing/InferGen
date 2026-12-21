import itertools, math
import torch
from infergen.compiler.analysis.index_domains import CONSTANT_FACTORIES, RESHAPE_OPERATORS, reshape_source_box
from infergen.compiler.analysis.ops import MATRIX, PERMUTE, is_tensor_node

_COPY = {'aten.alias.default', 'aten.detach.default', 'aten.clone.default'}
_UNIT_BOUND = {'aten.tanh.default', 'aten.sigmoid.default', 'aten.sin.default', 'aten.cos.default'}
_PRESERVE_BOUND = {'aten.neg.default', 'aten.abs.default', 'aten.relu.default'}
_ARITH_BINARY = {
    'aten.div.Tensor', 'aten.div.Scalar', 'aten.mul.Tensor', 'aten.mul.Scalar',
    'aten.add.Tensor', 'aten.add.Scalar', 'aten.sub.Tensor', 'aten.sub.Scalar',
}

def _cpu_float(tensor): return tensor.dtype in (torch.float32, torch.float64) and tensor.device.type == 'cpu'
def _up(value): return math.nextafter(value, math.inf)
def _safe_scale(bound, limit): return bound * 2 if math.isfinite(bound) and bound <= limit else None

def _runs(seq):
    start, n = 0, len(seq)
    while start < n:
        val, end = seq[start], start + 1
        while end < n and seq[end] == val:
            end += 1
        yield start, end, val
        start = end

def _bound(value):
    if not _cpu_float(value) or not bool(torch.isfinite(value).all()): return None
    return float(value.abs().max()) if value.numel() else 0.

def _bool_mask(program, condition, box, shape):
    if not is_tensor_node(condition): return None
    mask = torch.broadcast_to(program.get(condition, program.broadcast(condition, box)), shape)
    return mask if mask.dtype == torch.bool else None

def cpu_precision_state():
    state = dict(
        global_precision=torch.backends.fp32_precision, mkldnn_precision=torch.backends.mkldnn.fp32_precision,
        matmul_precision=torch.backends.mkldnn.matmul.fp32_precision, mkldnn_enabled=torch.backends.mkldnn.enabled,
        autocast_enabled=torch.is_autocast_enabled('cpu'), autocast_dtype=str(torch.get_autocast_dtype('cpu')),
    )
    if all(state[k] == 'none' for k in ('global_precision', 'mkldnn_precision', 'matmul_precision')):
        try: state['legacy_precision'] = torch.get_float32_matmul_precision()
        except RuntimeError: state['legacy_precision'] = 'unknown'
    return state

def fp32_ieee(state):
    return state is not None and not state['autocast_enabled'] and (
        state['matmul_precision'] == 'ieee' or state.get('legacy_precision') == 'highest')

def _dot_bound(left, right, length, dtype):
    if left is None or right is None or length * torch.finfo(dtype).eps > 1 / 8: return None
    return _safe_scale(_up(_up(left * right) * length), torch.finfo(dtype).max / 8)

def node_bound(program, node, box):
    axes, shape = program.axes(node), program.shape(node)
    eligible = (len(axes) == 1 and tuple(box) == program.full(node)
                and (node.op == 'placeholder' or node in program.materialized or str(node.target) == 'aten.linear.default'))
    entry = program.value_bounds.get(node.name) if eligible else None
    if entry is not None and entry['length'] == program.length and entry['shape'] == shape:
        program.stats['sparse_bound_certificate_hits'] += 1
        return entry['bound']
    source, prior = box, 0.
    if entry is not None and entry['length'] == program.old_length:
        axis, old, valid = axes[0], entry['shape'], program.stable(node)
        if (len(old) == len(shape) and all(a <= b for a, b in zip(old, valid))
                and all(old[i] == shape[i] for i in range(len(shape)) if i != axis)):
            source, prior = tuple((old[axis], shape[axis]) if i == axis else iv for i, iv in enumerate(box)), entry['bound']
            program.stats['sparse_bound_incremental_updates'] += 1
            program.stats['sparse_proof_reused_elements'] += math.prod(old)
    bound = arithmetic_bound(program, node, source)
    if bound is not None and eligible:
        bound = max(prior, bound)
        program.value_bounds[node.name] = dict(length=program.length, shape=shape, bound=bound)
    return bound

def arithmetic_bound(program, node, box):
    meta = node.meta['val']
    if not _cpu_float(meta): return None
    dtype = meta.dtype
    if dtype == torch.float32 and not fp32_ieee(program.numerical_backend):
        program.stats['sparse_precision_fallbacks'] += 1
        return None
    if node.op == 'placeholder' or node in program.bound_inputs or str(node.target) in CONSTANT_FACTORIES:
        value = program.get(node, box)
        program.stats['sparse_proof_elements'] += value.numel()
        return _bound(value)
    name, args, limit = str(node.target), node.args, torch.finfo(dtype).max / 8
    if name in PERMUTE:
        perm = program.permutation(node)
        return node_bound(program, args[0], tuple(box[perm.index(j)] for j in range(len(box))))
    if name in RESHAPE_OPERATORS:
        source = reshape_source_box(program.shape(args[0]), program.shape(node), box)
        return 0. if source is None else node_bound(program, args[0], source)
    if name == 'aten.unsqueeze.default':
        ax = program.dim(args[1], len(box))
        return node_bound(program, args[0], box[:ax] + box[ax + 1:])
    if name == 'aten.expand.default':
        return node_bound(program, args[0], program.broadcast(args[0], box))
    if name == 'aten.slice.Tensor':
        ax, (start, _, step) = program.dim(args[1], len(box)), program.slice_spec(node, program.length)
        lo, hi = box[ax]
        span = (start + lo * step, start + lo * step if hi == lo else start + (hi - 1) * step + 1)
        return node_bound(program, args[0], box[:ax] + (span,) + box[ax + 1:])
    if name in _COPY:
        return node_bound(program, args[0], box)
    if name in _UNIT_BOUND | _PRESERVE_BOUND:
        bound = node_bound(program, args[0], box)
        return None if bound is None else (1. if name in _UNIT_BOUND else bound)
    if name in MATRIX:
        if node.kwargs: return None
        left, right = args[:2]
        ls, rs = program.shape(left), program.shape(right)
        if ls[-1] * torch.finfo(dtype).eps > 1 / 8: return None
        def batch(child):
            dims = program.shape(child)[:-2]
            return tuple((0, 1) if s == 1 else iv for s, iv in zip(dims, box[:-2][-len(dims):] if dims else ()))
        return _dot_bound(node_bound(program, left, batch(left) + (box[-2], (0, ls[-1]))),
                          node_bound(program, right, batch(right) + ((0, rs[-2]), box[-1])), ls[-1], dtype)
    if name == 'aten.linear.default':
        child, weight = args[:2]
        source, axes = list(program.full(child)), program.axes(node)
        source = (source[:axes[0]] + [box[axes[0]]] + source[axes[0] + 1:]) if axes else (list(box[:-1]) + [source[-1]])
        bound = _dot_bound(node_bound(program, child, tuple(source)), node_bound(program, weight, program.full(weight)),
                           program.shape(weight)[1], dtype)
        if bound is None or len(args) <= 2 or args[2] is None: return bound
        bias = node_bound(program, args[2], program.full(args[2]))
        return None if bias is None else _safe_scale(_up(bound + bias), limit)
    if name in _ARITH_BINARY:
        if len(args) != 2 or not is_tensor_node(args[0]) or node.kwargs: return None
        if is_tensor_node(args[1]):
            scalar = None if name.startswith('aten.div.') else node_bound(program, args[1], program.broadcast(args[1], box))
        else:
            raw = program.scalar(args[1])
            scalar = torch.tensor(raw, dtype=dtype).item() if isinstance(raw, (int, float)) and math.isfinite(raw) else None
            if scalar is not None and not math.isfinite(scalar): scalar = None
        if scalar is None: return None
        bound = node_bound(program, args[0], program.broadcast(args[0], box))
        if bound is None or (name.startswith('aten.div.') and scalar == 0): return None
        step = bound / abs(scalar) if name.startswith('aten.div.') else (
            bound * abs(scalar) if name.startswith('aten.mul.') else bound + abs(scalar))
        return _safe_scale(_up(step), limit)
    return None

def _check_branch(program, branch, box, fallback_stat, *, scalar_types, max_scalar=None):
    if is_tensor_node(branch):
        if node_bound(program, branch, program.broadcast(branch, box)) is None:
            program.stats[fallback_stat] += 1
            return False
        return True
    val = program.scalar(branch)
    return isinstance(val, scalar_types) and (max_scalar is None or (math.isfinite(val) and abs(val) <= max_scalar))

def where_region(program, node, box):
    meta = node.meta['val']
    if not _cpu_float(meta) or not box or any(lo == hi for lo, hi in box): return None
    condition, yes, no = node.args
    shape = tuple(hi - lo for lo, hi in box)
    mask = _bool_mask(program, condition, box, shape)
    if mask is None or bool(mask.all()): return None
    if not all(_check_branch(program, b, box, 'sparse_where_fallbacks', scalar_types=(bool, int, float)) for b in (yes, no)):
        return None
    branches, result = (no, yes), torch.empty(shape, dtype=meta.dtype, device=meta.device)
    for coord, row in zip(itertools.product(*(range(s) for s in shape[:-1])), mask.reshape(-1, shape[-1]).tolist()):
        prefix = tuple((i, i + 1) for i in coord)
        for start, end, selected in _runs(row):
            local = prefix + ((start, end),)
            req = tuple((origin[0] + lo, origin[0] + hi) for origin, (lo, hi) in zip(box, local))
            branch = branches[int(selected)]
            result[tuple(slice(lo, hi) for lo, hi in local)] = (
                program.get(branch, program.broadcast(branch, req)) if is_tensor_node(branch) else program.scalar(branch))
            program.stats['sparse_where_tiles'] += 1
            if is_tensor_node(branch):
                program.stats['sparse_where_branch_elements'] += math.prod(hi - lo for lo, hi in local)
    program.stats['sparse_where_elements'] += result.numel()
    return result

def sparse_matmul(program, node, box):
    left, right = node.args[:2]
    meta, dtype = node.meta['val'], node.meta['val'].dtype
    if (node.kwargs or len(box) != 2 or box[0][1] - box[0][0] != 1
            or len(program.shape(left)) != 2 or len(program.shape(right)) != 2 or not _cpu_float(meta)
            or str(left.target) != 'aten.softmax.int' or program.dim(left.args[1], 2) != 1
            or left.kwargs or (len(left.args) > 2 and left.args[2] is not None)
            or not str((masked := left.args[0]).target).startswith('aten.where.')):
        return None
    condition, yes, no = masked.args
    if not is_tensor_node(no) and program.scalar(no) == -math.inf: active, invert = yes, False
    elif not is_tensor_node(yes) and program.scalar(yes) == -math.inf: active, invert = no, True
    else: return None
    length = program.shape(left)[1]
    whole = (box[0], (0, length))
    mask = _bool_mask(program, condition, whole, (1, length))
    if mask is None: return None
    support = (~mask if invert else mask)[0].tolist()
    count, limit = sum(support), torch.finfo(dtype).max / 8
    if count in (0, length) or not _check_branch(program, active, whole, 'sparse_contraction_fallbacks', scalar_types=(int, float), max_scalar=limit):
        return None
    bound = node_bound(program, right, ((0, length), box[1]))
    if bound is None or bound * length > limit:
        program.stats['sparse_contraction_fallbacks'] += 1
        return None
    logits, operands = [], []
    for start, end, flag in _runs(support):
        if not flag: continue
        val = (program.get(active, program.broadcast(active, (box[0], (start, end)))) if is_tensor_node(active)
               else torch.full((1, end - start), program.scalar(active), dtype=dtype))
        logits.append(torch.broadcast_to(val.to(masked.meta['val'].dtype), (1, end - start)))
        operands.append(program.get(right, ((start, end), box[1])))
    weights = left.target(torch.cat(logits, dim=1) if len(logits) > 1 else logits[0], *left.args[1:], **left.kwargs)
    program.require_finite(weights, left)
    program.certify_softmax(left, whole)
    result = node.target(weights, torch.cat(operands, dim=0) if len(operands) > 1 else operands[0])
    program.require_finite(result, node)
    for k, v in (('reduction_input_elements', count), ('matmul_multiply_adds', result.numel() * count),
                 ('sparse_contraction_rows', 1), ('sparse_contraction_removed_elements', length - count)):
        program.stats[k] += v
    return result
