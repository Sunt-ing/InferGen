import operator
import sympy

from infergen.compiler.analysis.index_domains import (
    NORMALIZATION_OPERATORS,
    RESHAPE_OPERATORS,
    extent_expression,
    factory_fill,
    normalization_dimensions,
    reshape_mapping,
)
from infergen.compiler.analysis.ops import (
    AXIS_SOFTMAX,
    FACTORY,
    MATRIX,
    PAD,
    RANGE,
    REDUCE,
    is_tensor_node as tensor,
    map_tree,
    projection_selection,
    range_arguments,
)


def stable_pointwise(prog, node, name, args, bound, rank, old_len):
    sh = prog.shape
    st = prog.stable
    sc = prog.scalar

    def intersect(child):
        nonlocal bound
        if tensor(child):
            co = sh(child, old_len)
            cn = sh(child)
            cb = st(child)
            if not cn and not prog.unchanged(child):
                bound = [0] * rank
            for ax, (bef, aft, valid) in enumerate(zip(co, cn, cb), rank - len(cn)):
                if bef != 1 or aft != 1:
                    bound[ax] = min(bound[ax], valid)
                elif valid == 0:
                    bound = [0] * rank
        elif sc(child, old_len) != sc(child):
            bound = [0] * rank
        return child

    map_tree((args[:1] if name == 'aten.expand.default' else args, node.kwargs), intersect)
    return bound


def stable_reshape(prog, node, child, bound, rank):
    after = prog.shape(child)
    valid = prog.stable(child)
    sa = prog.axes(child)
    ta = prog.axes(node)
    ss = tuple(map(extent_expression, child.meta['val'].shape))
    ts = tuple(map(extent_expression, node.meta['val'].shape))
    try:
        mapping = reshape_mapping(ss, ts, sa, ta)
        if (not after and not prog.unchanged(child)) or any(valid[i] != after[i] for i in range(len(after)) if i not in sa):
            raise ValueError
        for i, j in mapping.items():
            ratio = sympy.simplify(ts[j] / ss[i])
            if not ratio.is_Rational or ratio <= 0:
                raise ValueError
            bound[j] = int(sympy.floor(valid[i] * ratio))
    except ValueError:
        return [0] * rank
    return bound


def stable_cat(prog, args, bound, rank, old_len):
    sh = prog.shape
    st = prog.stable
    axis = prog._axis_arg(args, 1, rank)
    children = [c for c in args[0] if sh(c) != (0,)]
    bounds = [st(c) for c in children]
    for i in range(rank):
        if i != axis and bounds:
            bound[i] = min(b[i] for b in bounds)
    end = 0
    for c, b in zip(children, bounds):
        a = sh(c, old_len)[axis]
        z = sh(c)[axis]
        end += min(b[axis], a, z)
        if a != z or b[axis] != a:
            break
    bound[axis] = end
    return bound


def stable_matrix(prog, args, bound, rank, old_len):
    sh = prog.shape
    st = prog.stable
    a, b = args[:2]
    sa = sh(a)
    sb = sh(b)
    ba = st(a)
    bb = st(b)
    if ba[-1] != sa[-1] or bb[-2] != sb[-2] or sh(a, old_len)[-1] != sa[-1] or sh(b, old_len)[-2] != sb[-2]:
        return [0] * rank
    bound[-2] = ba[-2]
    bound[-1] = bb[-1]
    for sh0, bd0 in ((sa, ba), (sb, bb)):
        for i, (d, valid) in enumerate(zip(sh0[:-2], bd0[:-2]), rank - len(sh0)):
            bound[i] = min(bound[i], bound[i] if d == 1 and valid == 1 else valid)
    return bound


def stable_index_or_slice(prog, node, name, args, rank, old_len):
    sh = prog.shape
    st = prog.stable
    sc = prog.scalar
    if projection_selection(node) is not None:
        src, axis, count = prog.tuple_projection(node)
        bound = list(st(src))
        bound[axis] = count
        return bound
    if node.target is operator.getitem:
        child, axis, start, end, squeeze = prog.partition(node)
        bound = list(st(child))
        avail = max(0, min(bound[axis], end) - start)
        if squeeze:
            bound.pop(axis)
            if not avail:
                return [0] * rank
        else:
            bound[axis] = avail
        return bound
    if name == 'aten.select.int':
        so = sh(args[0], old_len)
        sn = sh(args[0])
        axis = prog.dim(args[1], len(sn))
        bef, cur = ((v + s[axis] if v < 0 else v) for v, s in ((sc(args[2], old_len), so), (sc(args[2]), sn)))
        bound = list(st(args[0]))
        if not (bef == cur and cur < bound.pop(axis)):
            return [0] * rank
        return bound
    if name == 'aten.slice.Tensor':
        bound = list(st(args[0]))
        axis = prog.dim(args[1], rank)
        prev = prog.slice_spec(node, old_len)
        start, _, step = prog.slice_spec(node, prog.length)
        bound[axis] = 0 if (prev[0], prev[2]) != (start, step) else max(0, (bound[axis] - start + step - 1) // step)
        return bound
    return None


def stable_aggregate_or_factory(prog, node, name, args, bound, old, new, rank, old_len):
    sh = prog.shape
    st = prog.stable
    sc = prog.scalar
    if name in NORMALIZATION_OPERATORS:
        dims = normalization_dimensions(args[0].meta['val'].shape, args[1])
        res = list(st(args[0]))
        if any(res[i] != sh(args[0])[i] for i in dims) or any(tensor(v) and not prog.unchanged(v) for v in args[2:]):
            return [0] * rank
        return res
    if name in PAD:
        cb = st(args[0])
        res = [min(old[i], new[i]) if a == b and cb[i] == b else cb[i] + p
               for i, (a, b, p) in enumerate(zip(sh(args[0], old_len), sh(args[0]), prog.padding(node)))]
        return res if prog.source_bound(prog.pad_fill(node)) else [0] * rank
    if name in REDUCE or name in AXIS_SOFTMAX:
        cs = sh(args[0])
        dims = prog.reduction_dims(node)
        cb = st(args[0])
        if any(cb[i] != cs[i] or sh(args[0], old_len)[i] != cs[i] for i in dims):
            return [0] * rank
        if name in AXIS_SOFTMAX:
            return list(cb)
        if prog.reduction_keepdim(node):
            return [1 if i in dims else b for i, b in enumerate(cb)]
        return [b for i, b in enumerate(cb) if i not in dims]
    if name in RANGE or name in FACTORY:
        params = range_arguments(node)[::2] if name in RANGE else (factory_fill(node),)
        return [0] * rank if any(sc(p, old_len) != sc(p) for p in params) else bound
    return None
