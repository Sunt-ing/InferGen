"""Forward capture normalization and affine causal-mask proofs."""
import ast
import contextlib
import copy
import inspect
import math
import textwrap
import types
from dataclasses import dataclass

import torch
from torch.fx import Node
from torch.overrides import TorchFunctionMode

_ATEN = torch.ops.aten


def sdpa_forward(query, key, value, attn_mask=None, dropout_p=0.0,
                 is_causal=False, *, scale=None, enable_gqa=False):
    if dropout_p != 0.0:
        raise ValueError("SDPA decomposition requires dropout_p=0; capture is eval-mode Forward")
    if enable_gqa:
        raise ValueError("SDPA decomposition does not yet support enable_gqa=True")
    if is_causal and attn_mask is not None:
        raise ValueError("Explicit attn_mask cannot be combined with is_causal=True")
    result_dtype = query.dtype
    if result_dtype in (torch.float16, torch.bfloat16):
        query, key, value = query.float(), key.float(), value.float()
    scores = torch.matmul(query, key.transpose(-2, -1)) * (query.shape[-1] ** -0.5 if scale is None else scale)
    if is_causal:
        qp, kp = torch.arange(query.shape[-2], device=query.device), torch.arange(key.shape[-2], device=key.device)
        scores = torch.where(qp[:, None] >= kp[None, :], scores, float("-inf"))
    elif attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = torch.where(attn_mask, scores, float("-inf"))
        elif attn_mask.is_floating_point():
            scores = scores + attn_mask.to(scores.dtype)
        else:
            raise ValueError("SDPA mask must be bool or floating point")
    return torch.matmul(_ATEN._safe_softmax.default(scores, -1, None), value).to(result_dtype)

_FULL_SLICE = ((0, 9223372036854775807), (0, 9223372036854775807, 1))
_AFFINE_ARITH = ('aten.neg.default', 'aten.add.Tensor', 'aten.add.Scalar',
                 'aten.sub.Tensor', 'aten.sub.Scalar', 'aten.mul.Tensor', 'aten.mul.Scalar')
_CMP_NEGATE = {'lt': 'ge', 'le': 'gt', 'gt': 'le', 'ge': 'lt', 'eq': 'ne', 'ne': 'eq'}

@contextlib.contextmanager
def unconditional_zero_padding(module):
    changed = []
    try:
        for child in module.modules():
            forward = child.forward
            try:
                tree = ast.parse(textwrap.dedent(inspect.getsource(forward)))
            except (OSError, TypeError, SyntaxError):
                continue
            ns = forward.__globals__
            class Rewrite(ast.NodeTransformer):
                count = 0
                def visit_If(self, node):
                    self.generic_visit(node)
                    if (isinstance(node.test, ast.Name) and not node.orelse and len(node.body) == 1
                            and isinstance(assign := node.body[0], ast.Assign) and len(assign.targets) == 1
                            and isinstance(call := assign.value, ast.Call) and isinstance(call.func, ast.Attribute)
                            and call.func.attr == 'pad' and isinstance(call.func.value, ast.Name)
                            and ns.get(call.func.value.id) is torch.nn.functional
                            and len(call.args) >= 2 and isinstance(call.args[1], ast.Tuple)
                            and len(call.args[1].elts) == 2):
                        lo, hi = call.args[1].elts
                        lhs = ast.dump(assign.targets[0], include_attributes=False).replace('Store()', 'Load()')
                        if (isinstance(lo, ast.Constant) and lo.value == 0 and isinstance(hi, ast.Name)
                                and hi.id == node.test.id and lhs == ast.dump(call.args[0], include_attributes=False)):
                            self.count += 1
                            return assign
                    return node
            rewrite = Rewrite()
            rewrite.visit(tree)
            if not rewrite.count:
                continue
            tree.body[0].decorator_list = []
            env = dict(ns)
            exec(compile(ast.fix_missing_locations(tree), inspect.getsourcefile(forward), 'exec'), env)
            changed.append((child, child.__dict__.get('forward')))
            child.forward = types.MethodType(env[forward.__name__], child)
        yield
    finally:
        for child, prev in changed:
            delattr(child, 'forward') if prev is None else setattr(child, 'forward', prev)

def integral_arange_arguments(args, kwargs):
    step = args[2] if len(args) > 2 else kwargs.get('step')
    if step is None or isinstance(step, int):
        return args, kwargs
    try:
        exact = int(step)
    except (TypeError, ValueError):
        return args, kwargs
    if exact != step or exact == 0:
        return args, kwargs
    return ((*args[:2], exact, *args[3:]), kwargs) if len(args) > 2 else (args, {**kwargs, 'step': exact})

class NormalizeForward(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.nn.functional.scaled_dot_product_attention:
            return sdpa_forward(*args, **kwargs)
        if func not in (torch.rms_norm, torch.nn.functional.rms_norm):
            return func(*args, **kwargs)
        x, shape = (args[0] if args else kwargs['input']), (args[1] if len(args) > 1 else kwargs['normalized_shape'])
        weight, eps = (args[2] if len(args) > 2 else kwargs.get('weight')), (args[3] if len(args) > 3 else kwargs.get('eps'))
        if (weight is not None or not isinstance(shape, (tuple, list)) or not shape or len(shape) > x.ndim
                or tuple(x.shape[-len(shape):]) != tuple(shape) or x.dtype not in (torch.bfloat16, torch.float32, torch.float64)):
            return func(*args, **kwargs)
        work = x.float() if x.dtype == torch.bfloat16 else x
        var = work.square().mean(tuple(range(-len(shape), 0)), keepdim=True)
        return (work * torch.rsqrt(var + (torch.finfo(x.dtype).eps if eps is None else eps))).to(x.dtype)

@contextlib.contextmanager
def _patch_torch(attr, wrap):
    orig = getattr(torch, attr)
    setattr(torch, attr, wrap(orig))
    try:
        yield
    finally:
        setattr(torch, attr, orig)

def integral_arange():
    def wrap(orig):
        def arange(*args, **kwargs):
            a, kw = integral_arange_arguments(args, kwargs)
            return orig(*a, **kw)
        allow = getattr(getattr(torch, '_dynamo', None), 'allow_in_graph', None)
        try:
            return allow(arange) if allow is not None else arange
        except Exception:
            return arange
    return _patch_torch('arange', wrap)

def disabled_autocast_regions():
    def wrap(orig):
        def autocast(device_type=None, dtype=None, enabled=True, cache_enabled=None, **kwargs):
            if not enabled:
                return contextlib.nullcontext()
            return orig(device_type=device_type, dtype=dtype, enabled=enabled,
                        **({} if cache_enabled is None else {'cache_enabled': cache_enabled}))
        return autocast
    return _patch_torch('autocast', wrap)

@dataclass(frozen=True)
class AffineIndex:
    offset: int
    coefficients: tuple[int, ...]
    prefix_limit: int | float = math.inf

def _i64_ok(v):
    return -(2**63) <= v < 2**63

def _align(coeffs, rank):
    return (0,) * (rank - len(coeffs)) + coeffs

def _bounded(index, shape, dtype, time):
    try:
        lim = torch.iinfo(dtype)
    except TypeError:
        return None
    low = high = index.offset
    lo_s = hi_s = 0
    for c, size in zip(index.coefficients, shape):
        if isinstance(size, torch.SymInt) and isinstance(time, torch.SymInt) and size.node.expr == time.node.expr:
            if c > 0:
                high, hi_s = high - c, hi_s + c
            else:
                low, lo_s = low - c, lo_s + c
        elif type(size) is int and size >= 1:
            low, high = low + min(0, c * (size - 1)), high + max(0, c * (size - 1))
        else:
            return None
    if low + lo_s < lim.min or high + hi_s > lim.max:
        return None
    cap = min(index.prefix_limit, (low - lim.min) // -lo_s if lo_s else math.inf,
              (lim.max - high) // hi_s if hi_s else math.inf)
    return AffineIndex(index.offset, index.coefficients, cap) if cap >= 1 else None

def _affine_range(node, shape, time, range_arguments):
    start, stop, step = range_arguments(node)
    stop = stop.meta.get('val') if isinstance(stop, Node) else stop
    if type(start) is not int or type(step) is not int or step == 0 or len(shape) != 1 or not (_i64_ok(start) and _i64_ok(step)):
        return None
    if isinstance(stop, torch.SymInt):
        if not isinstance(time, torch.SymInt) or stop.node.expr != start + step * time.node.expr or shape != (time,):
            return None
        lim = torch.iinfo(torch.int64)
        cap = (lim.max - start) // step if step > 0 else (start - lim.min) // -step
    elif type(stop) is int and type(shape[0]) is int and _i64_ok(stop):
        cap = math.inf
    else:
        return None
    return AffineIndex(start, (step,), cap)


def _affine_view_op(node, name, args, shape, time, permute_ops, permutation):
    src = affine_index(args[0], time)
    if src is None:
        return None
    coeffs = None
    if name == 'aten.unsqueeze.default' and type(args[1]) is int:
        ax = args[1] % len(shape)
        coeffs = src.coefficients[:ax] + (0,) + src.coefficients[ax:]
    elif name in permute_ops and not any(isinstance(a, Node) for a in args[1:]):
        order = permutation(node)
        coeffs = tuple(src.coefficients[i] for i in order)
    elif name == 'aten.repeat.default' and len(args) == 2 and isinstance(args[1], (list, tuple)):
        cand = _align(src.coefficients, len(args[1]))
        if all((type(s) is int and s == 1) or c == 0 for s, c in zip(args[1], cand)):
            coeffs = cand
    elif name == 'aten.expand.default':
        coeffs = _align(src.coefficients, len(shape))
    elif name in ('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default'):
        src_shape = tuple(args[0].meta['val'].shape)
        src_nz = [(i, s) for i, s in enumerate(src_shape) if not (type(s) is int and s == 1)]
        dst_nz = [(i, s) for i, s in enumerate(shape) if not (type(s) is int and s == 1)]
        if len(src_nz) == len(dst_nz) and all(str(a) == str(b) for (_, a), (_, b) in zip(src_nz, dst_nz)):
            mapped = [0] * len(shape)
            for (si, _), (di, _) in zip(src_nz, dst_nz):
                mapped[di] = src.coefficients[si]
            coeffs = tuple(mapped)
    elif name == 'aten.select.int' and len(args) >= 3 and type(args[1]) is int and type(args[2]) is int:
        src_shape = tuple(args[0].meta['val'].shape)
        ax = args[1] % len(src_shape)
        sz = src_shape[ax]
        if type(sz) is int and -sz <= args[2] < sz:
            idx = args[2] % sz
            return AffineIndex(src.offset + src.coefficients[ax] * idx,
                               src.coefficients[:ax] + src.coefficients[ax + 1:], src.prefix_limit)
    return AffineIndex(src.offset, coeffs, src.prefix_limit) if coeffs is not None else None


def _affine_arith_op(node, name, args, shape, dtype, time):
    left = affine_index(args[0], time)
    right = AffineIndex(-1, ()) if name == 'aten.neg.default' else affine_index(args[1], time)
    if left is None or right is None:
        return None
    left = AffineIndex(left.offset, _align(left.coefficients, len(shape)), left.prefix_limit)
    right = AffineIndex(right.offset, _align(right.coefficients, len(shape)), right.prefix_limit)
    cap = min(left.prefix_limit, right.prefix_limit)
    if name.startswith(('aten.mul.', 'aten.neg.')):
        if any(left.coefficients) and any(right.coefficients):
            return None
        return AffineIndex(
            left.offset * right.offset,
            tuple(a * right.offset + b * left.offset for a, b in zip(left.coefficients, right.coefficients)),
            cap,
        )
    alpha = node.kwargs.get('alpha', 1)
    if type(alpha) is not int:
        return None
    scaled = _bounded(
        AffineIndex(right.offset * alpha, tuple(c * alpha for c in right.coefficients), cap),
        shape,
        dtype,
        time,
    )
    if scaled is None:
        return None
    sign = -1 if name.startswith('aten.sub.') else 1
    return AffineIndex(
        left.offset + sign * scaled.offset,
        tuple(a + sign * b for a, b in zip(left.coefficients, scaled.coefficients)),
        scaled.prefix_limit,
    )


def _index_in_bounds(idx, ix_shape, tsize, time):
    if isinstance(tsize, torch.SymInt):
        if not isinstance(time, torch.SymInt) or tsize.node.expr != time.node.expr or idx.offset != 0:
            return False
        nz = [(c, s) for c, s in zip(idx.coefficients, ix_shape) if c != 0]
        return not nz or (len(nz) == 1 and nz[0][0] == 1 and isinstance(nz[0][1], torch.SymInt) and nz[0][1].node.expr == time.node.expr)
    if type(tsize) is not int or tsize < 1:
        return False
    low = high = idx.offset
    for c, s in zip(idx.coefficients, ix_shape):
        if c == 0:
            continue
        if type(s) is not int or s < 1:
            return False
        low, high = low + min(0, c * (s - 1)), high + max(0, c * (s - 1))
    return 0 <= low and high < tsize


def _affine_index_tensor(args, shape, time):
    if len(args) < 2 or not isinstance(args[0], Node) or not isinstance(args[1], (list, tuple)):
        return None
    table = affine_index(args[0], time)
    tshape = tuple(args[0].meta['val'].shape) if table is not None else ()
    if table is None or len(args[1]) != len(tshape) or any(not isinstance(ix, Node) for ix in args[1]):
        return None
    idxs = [affine_index(ix, time) for ix in args[1]]
    if any(ix is None for ix in idxs):
        return None
    if not all(_index_in_bounds(ix, tuple(node.meta['val'].shape), ts, time) for ix, node, ts in zip(idxs, args[1], tshape)):
        return None
    rank = len(shape)
    offset = table.offset + sum(c * ix.offset for c, ix in zip(table.coefficients, idxs))
    coeffs = [0] * rank
    for c, ix in zip(table.coefficients, idxs):
        if c != 0:
            for k, a in enumerate(_align(ix.coefficients, rank)):
                coeffs[k] += c * a
    return AffineIndex(offset, tuple(coeffs), min([table.prefix_limit, *(ix.prefix_limit for ix in idxs)]))


def affine_index(node, time):
    if type(node) is int:
        return AffineIndex(node, ()) if _i64_ok(node) else None
    val = node.meta.get('val') if isinstance(node, Node) else None
    if not isinstance(val, torch.Tensor) or val.dtype == torch.bool or val.is_floating_point() or val.is_complex():
        return None
    name = str(node.target)
    args = node.args
    shape = tuple(val.shape)
    from infergen.compiler.analysis.ops import PERMUTE, RANGE, permutation, range_arguments
    res = None
    if name in RANGE:
        res = _affine_range(node, shape, time, range_arguments)
    elif name == 'aten.scalar_tensor.default' and len(args) == 1 and type(args[0]) is int:
        res = AffineIndex(args[0], ())
    elif name == 'aten.slice.Tensor':
        res = affine_index(args[0], time) if tuple(args[2:]) in _FULL_SLICE else None
    elif name == 'aten.index.Tensor':
        res = _affine_index_tensor(args, shape, time)
    elif name in ('aten.unsqueeze.default', 'aten.repeat.default', 'aten.expand.default',
                  'aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default',
                  'aten.select.int') or name in PERMUTE:
        res = _affine_view_op(node, name, args, shape, time, PERMUTE, permutation)
    elif name in _AFFINE_ARITH:
        res = _affine_arith_op(node, name, args, shape, val.dtype, time)
    if res is None or len(res.coefficients) != len(shape):
        return None
    clamped = tuple(0 if type(s) is int and s == 1 else c for c, s in zip(res.coefficients, shape))
    return _bounded(AffineIndex(res.offset, clamped, res.prefix_limit), shape, val.dtype, time)

def comparison_proof(node, expected, time, future=True):
    parts = str(node.target).split('.') if isinstance(node, Node) and len(node.args) == 2 and not node.kwargs else ()
    if len(parts) != 3 or parts[0] != 'aten' or parts[1] not in _CMP_NEGATE:
        return None
    left, right, shape = affine_index(node.args[0], time), affine_index(node.args[1], time), tuple(node.meta['val'].shape)
    if left is None or right is None or len(shape) < 2 or shape[-2:] != (time, time):
        return None
    coeffs = tuple(x - y for x, y in zip(_align(left.coefficients, len(shape)), _align(right.coefficients, len(shape))))
    q, k = coeffs[-2:]
    slopes = (q + k, k) if future else (q + k, q)
    low = high = left.offset - right.offset + (k if future else 0)
    for c, size in zip(coeffs[:-2], shape[:-2]):
        if type(size) is not int or size < 1:
            return None
        low, high = low + min(0, c * (size - 1)), high + max(0, c * (size - 1))
    low, high = (-math.inf if any(c < 0 for c in slopes) else low), (math.inf if any(c > 0 for c in slopes) else high)
    truths = {'lt': high < 0, 'le': high <= 0, 'gt': low > 0, 'ge': low >= 0, 'eq': low == high == 0, 'ne': high < 0 or low > 0}
    return min(left.prefix_limit, right.prefix_limit) if truths[parts[1] if expected else _CMP_NEGATE[parts[1]]] else None

def normalize_causal_zero_masks(module, time):
    result, replaced, cap = copy.deepcopy(module), [], math.inf
    for node in list(result.graph.nodes):
        if str(node.target) not in ('aten.where.ScalarOther', 'aten.where.self'):
            continue
        cond, value, other = node.args
        meta = value.meta.get('val') if isinstance(value, Node) else None
        if (not isinstance(other, (float, int)) or other != 0 or not isinstance(cond, Node)
                or (isinstance(other, float) and math.copysign(1.0, other) < 0)
                or not isinstance(meta, torch.Tensor) or meta.ndim < 2 or tuple(meta.shape[-2:]) != (time, time)
                or any(type(s) is not int or s < 1 for s in meta.shape[:-2])):
            continue
        future, past = comparison_proof(cond, False, time), comparison_proof(cond, True, time, future=False)
        if future is None or past is None:
            continue
        cap = min(cap, future, past)
        node.target, node.args, node.kwargs = torch.ops.aten.tril.default, (value, 0), {}
        replaced.append(node.name)
    result._coordinate_prefix_limit = None if cap == math.inf else cap
    result.graph.eliminate_dead_code()
    result.graph.lint()
    result.recompile()
    return result, replaced
