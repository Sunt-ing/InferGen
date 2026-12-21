import math

import torch

from infergen.compiler.analysis.index_domains import (
    CONSTANT_FACTORIES, RESHAPE_OPERATORS, SOFTMAX_OPERATORS, factory_fill, reshape_source_box,
)
from infergen.compiler.analysis.ops import MATRIX, PERMUTE, is_tensor_node

COPY = {'aten.clone.default', 'aten.alias.default', 'aten.detach.default',
        'aten._to_copy.default', 'aten.to.dtype', 'aten.type_as.default'}

def _overlap(program, node, box):
    return tuple((lo, min(hi, size)) for (lo, hi), size in zip(box, program.shape(node, program.old_length)))

def _empty(box):
    return any(hi <= lo for lo, hi in box)

def _stable_overlap(program, node, box):
    overlap = _overlap(program, node, box)
    return True if _empty(overlap) else program.unchanged(node) if not box else all(hi <= b for (_, hi), b in zip(overlap, program.stable(node)))

def _fixed_scalar(program, value):
    if is_tensor_node(value):
        if program.shape(value) or not program.unchanged(value):
            return None
        scalar = program.get(value, ()).item()
    else:
        try:
            before, after = program.scalar(value, program.old_length), program.scalar(value)
        except (ValueError, TypeError):
            return None
        scalar = after if before == after else None
    return scalar if isinstance(scalar, (int, float, bool)) else None

def _broadcast(program, child, parent, box):
    old, new = program.shape(child, program.old_length), program.shape(child)
    if not _empty(_overlap(program, parent, box)) and any((a == 1) != (b == 1) for a, b in zip(old, new)):
        return None
    return program.broadcast(child, box)

def _branch(program, child, parent, box, value):
    if not is_tensor_node(child):
        return _fixed_scalar(program, child) == value
    return (source := _broadcast(program, child, parent, box)) is not None and neutral(program, child, source, value)

def _selected(program, condition, parent, box, expected):
    source = _broadcast(program, condition, parent, box)
    if source is None or not _stable_overlap(program, condition, source):
        return False
    actual = program.get(condition, source)
    program.stats['support_condition_elements'] += actual.numel()
    return bool(torch.all(actual == expected))

def _hull(first, second):
    return first if second is None or _empty(second) else tuple((min(a, c), max(b, d)) for (a, b), (c, d) in zip(first, second))

def _neutral_mapped(program, node, child, box, value, map_box):
    source, overlap = map_box(program.length, box), _overlap(program, node, box)
    if not _empty(overlap):
        source = _hull(source, map_box(program.old_length, overlap))
    return not any(hi > size for (_, hi), size in zip(source, program.shape(child))) and neutral(program, child, source, value)

def neutral(program, node, box, value):
    box = tuple(box)
    if _empty(box):
        return True
    try:
        sample = torch.tensor(value, dtype=node.meta['val'].dtype)
        program.stats['support_dtype_elements'] += 1
        if sample.item() != value:
            return False
    except (RuntimeError, TypeError, ValueError, OverflowError):
        return False
    name, args = str(node.target), node.args
    if name.startswith('aten.where.'):
        return any(_branch(program, br, node, box, value) and _selected(program, args[0], node, box, exp)
                   for exp, br in ((True, args[1]), (False, args[2])))
    if name == 'aten.masked_fill.Scalar':
        return ((_fixed_scalar(program, args[2]) == value and _selected(program, args[1], node, box, True))
                or (_branch(program, args[0], node, box, value) and _selected(program, args[1], node, box, False)))
    if name in SOFTMAX_OPERATORS:
        return value == 0 and program.softmax_finite(node, box) and neutral(program, args[0], box, -math.inf)
    if name in PERMUTE:
        source = [None] * len(box)
        for i, j in enumerate(program.permutation(node)):
            source[j] = box[i]
        return neutral(program, args[0], tuple(source), value)
    if name == 'aten.unsqueeze.default':
        axis = program.dim(args[1], len(box))
        return neutral(program, args[0], box[:axis] + box[axis + 1:], value)
    if name == 'aten.expand.default':
        return _branch(program, args[0], node, box, value)
    if name in COPY:
        return (math.isfinite(value) or node.meta['val'].is_floating_point()) and neutral(program, args[0], box, value)
    if name in RESHAPE_OPERATORS:
        child = args[0]
        return _neutral_mapped(program, node, child, box, value,
                               lambda n, sel: reshape_source_box(program.shape(child, n), program.shape(node, n), sel))
    if name == 'aten.slice.Tensor':
        child, axis = args[0], program.dim(args[1], len(box))
        def _slice_box(n, sel):
            start, _, step = program.slice_spec(node, n)
            lo, hi = sel[axis]
            return sel[:axis] + ((start + lo * step, start + (hi - 1) * step + 1),) + sel[axis + 1:]
        return _neutral_mapped(program, node, child, box, value, _slice_box)
    if name in CONSTANT_FACTORIES:
        return _fixed_scalar(program, factory_fill(node)) == value
    if node.op == 'placeholder' and program.unchanged(node):
        actual = program.get(node, box)
        program.stats['support_constant_elements'] += actual.numel()
        return bool(torch.all(actual == value))
    if name in ('aten.neg.default', 'aten.abs.default'):
        return any(neutral(program, args[0], box, v) for v in ((0,) if value == 0 else (-value,) if name == 'aten.neg.default' else ()))
    if name.startswith(('aten.add.', 'aten.sub.', 'aten.mul.', 'aten.div.')) and node.kwargs.get('rounding_mode') is None:
        alpha = _fixed_scalar(program, node.kwargs.get('alpha', 1))
        if alpha is None or not math.isfinite(alpha):
            return False
        for index in (0, 1):
            child, other = args[index], args[1 - index]
            scalar = _fixed_scalar(program, other) if is_tensor_node(child) else None
            if scalar is None or not math.isfinite(scalar):
                continue
            other_val = program.get(other, ()) if is_tensor_node(other) else scalar
            shape, c_val = ((1,) if program.shape(child) else ()), child.meta['val']
            for cand in ((0, -math.inf) if c_val.is_floating_point() else (0,)):
                sample = torch.full(shape, cand, dtype=c_val.dtype, device=c_val.device)
                try:
                    res = node.target(*((sample, other_val) if index == 0 else (other_val, sample)), *args[2:], **node.kwargs)
                except (RuntimeError, TypeError, ValueError):
                    continue
                if bool(torch.all(res == value)) and _branch(program, child, node, box, cand):
                    return True
    return False

def contraction_stability(program, node):
    if program.old_length == 0:
        return None
    name, args = str(node.target), node.args
    old, shape = program.shape(node, program.old_length), program.shape(node)
    if name in SOFTMAX_OPERATORS:
        child, axis = args[0], program.dim(args[1], len(shape))
        queries = [i for i in program.axes(child) if i != axis]
        if axis not in program.axes(child) or len(queries) != 1 or old[axis] > shape[axis]:
            return None
        query, bound = queries[0], list(program.stable(child))
        cutoff = bound[axis]
        bound[query] = min(bound[query], old[query], shape[query], cutoff, program.certified_prefix(node))
        if bound[query] <= 0 or not neutral(
                program, child, tuple((cutoff, shape[axis]) if i == axis else (0, b) for i, b in enumerate(bound)), -math.inf):
            return None
        bound[axis] = min(old[axis], shape[axis])
        program.certify_softmax(node, tuple((0, shape[axis]) if i == axis else (0, b) for i, b in enumerate(bound)))
        program.stats['support_softmax_proofs'] += 1
        return tuple(min(b, a, z) for b, a, z in zip(bound, old, shape))
    if name not in MATRIX:
        return None
    left, right = args[:2]
    ls, rs = program.shape(left), program.shape(right)
    if (len(ls) < 2 or len(rs) < 2 or len(ls) - 1 not in program.axes(left) or len(rs) - 2 not in program.axes(right)
            or program.shape(left, program.old_length)[-1] > ls[-1] or program.shape(right, program.old_length)[-2] > rs[-2]
            or [i for i in program.axes(left) if i != len(ls) - 1] != [len(ls) - 2]):
        return None
    lb, rb = program.stable(left), program.stable(right)
    cutoff, bound = min(lb[-1], rb[-2]), [min(a, b) for a, b in zip(old, shape)]
    bound[-2], bound[-1] = min(bound[-2], lb[-2], cutoff), min(bound[-1], rb[-1])
    for dims, valid in ((ls, lb), (rs, rb)):
        for i, (d, b) in enumerate(zip(dims[:-2], valid[:-2]), len(shape) - len(dims)):
            bound[i] = min(bound[i], bound[i] if d == b == 1 else b)
    batch = lambda dims: tuple((0, 1 if d == 1 else b) for d, b in zip(dims[:-2], bound[:-2][-len(dims[:-2]):] if dims[:-2] else ()))
    if any(b <= 0 for b in bound) or not neutral(program, left, batch(ls) + ((0, bound[-2]), (cutoff, ls[-1])), 0):
        return None
    right_tail = program.get(right, batch(rs) + ((cutoff, rs[-2]), (0, bound[-1])))
    program.stats['support_finite_elements'] += right_tail.numel()
    if not bool(torch.isfinite(right_tail).all()):
        return None
    program.stats['support_matmul_proofs'] += 1
    return tuple(bound)
