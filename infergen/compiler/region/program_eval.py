"""RegionProgram evaluation, projection, softmax certification, and append delegate."""
from __future__ import annotations

from collections import Counter
import math
import operator
from typing import Any

import torch
from torch.fx import Node
from torch.utils._pytree import tree_flatten, tree_unflatten

from infergen.compiler.analysis.index_domains import (
    LIKE_FACTORIES,
    NORMALIZATION_OPERATORS,
    RESHAPE_OPERATORS,
    normalization_dimensions,
    reshape_source_box,
    reshape_values,
    template_error_obligation,
)
from infergen.compiler.analysis.ops import (
    AXIS_SOFTMAX,
    FACTORY,
    FUSED_MATRIX,
    MATRIX,
    PAD,
    PERMUTE,
    POINTWISE,
    RANGE,
    REDUCE,
    SOFTMAX,
    is_tensor_node as tensor,
    map_tree,
    projection_selection,
    range_arguments,
)
from infergen.compiler.analysis.sparse_demand import cpu_precision_state
from infergen.compiler.region.capture import (
    RegionError,
    FiniteDomainError,
    _box_shape,
    _broadcast_shape,
    _input_alias_signature,
    _pure_pointwise,
    _req,
    _same_mapping,
    _storage_bytes,
    _with_axis,
    binding,
    crop,
    numerical_policy,
    source_matches,
)


class RegionEvaluator:
    """Composed region evaluator, projection cache manager, and step-append executor for RegionProgram."""

    def __init__(self, program: Any) -> None:
        self.p = program

    def get(self, node: Node, box: tuple[tuple[int, int], ...]) -> torch.Tensor:
        p = self.p
        box, shape = tuple(box), p.shape(node)
        if len(box) != len(shape) or any(not 0 <= lo <= hi <= sz for (lo, hi), sz in zip(box, shape)):
            raise RegionError(f'{node.name}: requested rectangle outside the original tensor')
        if (p.op_name(node) == 'aten.linear.default' and p.axes(node)) or node in p.materialized:
            lo, hi = box[p.axes(node)[0]]
            if lo < hi:
                prev = p.projection_requests.get(node.name, (lo, hi))
                p.projection_requests[node.name] = min(lo, prev[0]), max(hi, prev[1])
        key = node.name, box
        if key in p.local:
            return p.local[key]
        p.stats['region_requests'] += 1
        if node in p.materialized:
            axis = p.axes(node)[0]

            def compute(start, end):
                val = p.evaluate(node, _with_axis(p.full(node), axis, (start, end)))
                p.stats['materialized_elements_computed'] += val.numel()
                return val

            res = p.memoized_region(node, box, compute)
        else:
            res = p.evaluate(node, box)
        p.local[key] = res
        return res

    def _eval_view_op(self, node: Node, name: str, box: tuple[tuple[int, int], ...], shape: tuple[int, ...]) -> torch.Tensor | None:
        p = self.p
        sh, get, sc, args = p.shape, p.get, p.scalar, node.args
        if name in PERMUTE:
            perm, src = p.permutation(node), [None] * len(box)
            for i, j in enumerate(perm):
                src[j] = box[i]
            return get(args[0], tuple(src)).permute(perm)
        if name == 'aten.unsqueeze.default':
            axis = p.dim(args[1], len(box))
            return get(args[0], box[:axis] + box[axis + 1:]).unsqueeze(axis)
        if name in ('aten.squeeze.dim', 'aten.squeeze.dims'):
            sh0 = sh(args[0])
            dropped = {p.dim(a, len(sh0)) for a in (args[1] if isinstance(args[1], (list, tuple)) else (args[1],))}
            it = iter(box)
            sbox = tuple((0, 1) if ax in dropped and sz == 1 else next(it, None) for ax, sz in enumerate(sh0))
            _req(None not in sbox and next(it, None) is None, 'Squeeze box does not fit the source rank')
            return get(args[0], sbox).squeeze(int(args[1]) if name == 'aten.squeeze.dim' else tuple(args[1]))
        if name == 'aten.stack.default':
            axis = p._axis_arg(args, 1, len(box))
            parts = [get(c, box[:axis] + box[axis + 1:]).to(node.meta['val'].dtype) for c in args[0][box[axis][0]:box[axis][1]]]
            return torch.stack(parts, dim=axis) if parts else p._empty_box(box, node)
        if name == 'aten.expand.default':
            return get(args[0], p.broadcast(args[0], box)).expand(_box_shape(box))
        if name == 'aten.repeat.default':
            sh0, reps = sh(args[0]), args[1] if len(args) > 1 else node.kwargs.get('repeats')
            _req(isinstance(reps, (list, tuple)) and len(reps) >= len(sh0) and all(type(f) is int and f >= 1 for f in reps),
                 'History repeat factors must be positive integers')
            return (get(args[0], box) if len(reps) == len(sh0) and all(f == 1 for f in reps)
                    else crop(node.target(get(args[0], p.full(args[0])), list(reps)), box))
        if name in RESHAPE_OPERATORS:
            sh0 = sh(args[0])
            if (sbox := reshape_source_box(sh0, shape, box)) is None:
                return p._empty_box(box, node)
            val = get(args[0], sbox)
            result = reshape_values(val, sh0, shape, box, sbox)
            p.stats['reshape_source_elements'] += val.numel()
            p.stats['reshape_output_elements'] += result.numel()
            return result
        if name == 'aten.slice.Tensor':
            axis, (start, _, step) = p.dim(args[1], len(box)), p.slice_spec(node, p.length)
            lo, hi = box[axis]
            iv = (start + lo * step, start + lo * step if hi == lo else start + (hi - 1) * step + 1)
            return get(args[0], _with_axis(box, axis, iv))[(slice(None),) * axis + (slice(None, None, step),)]
        if name in PAD:
            triples = [(min(sz, max(0, lo - pd)), min(sz, max(0, hi - pd)), pd - lo)
                       for (lo, hi), pd, sz in zip(box, p.padding(node), sh(args[0]))]
            src, dst = tuple((a, b) for a, b, _ in triples), tuple(slice(a + off, b + off) for a, b, off in triples)
            fill, meta = p.pad_fill(node), node.meta['val']
            result = torch.full(_box_shape(box), sc(fill) if isinstance(fill, Node) else fill, dtype=meta.dtype, device=meta.device)
            if all(b > a for a, b in src):
                result[dst] = get(args[0], src)
            p.stats['padding_output_elements'] += result.numel()
            return result
        if name == 'aten.cat.default':
            axis, offset, parts = p._axis_arg(args, 1, len(box)), 0, []
            for c in args[0]:
                if sh(c) == (0,):
                    continue
                sz = sh(c)[axis]
                lo, hi = max(box[axis][0], offset), min(box[axis][1], offset + sz)
                if hi > lo:
                    parts.append(get(c, _with_axis(box, axis, (lo - offset, hi - offset))).to(node.meta['val'].dtype))
                offset += sz
            return torch.cat(parts, dim=axis) if parts else p._empty_box(box, node)
        return None

    def _eval_reduce_and_index_op(self, node: Node, name: str, box: tuple[tuple[int, int], ...]) -> torch.Tensor | None:
        p = self.p
        sh, get, sc, args = p.shape, p.get, p.scalar, node.args
        kw = lambda d: map_tree(d, sc) if d else {}
        if name == 'aten.amax.default':
            raw = args[1] if len(args) > 1 else node.kwargs.get('dim', [])
            dims = [p.dim(a, len(box)) for a in (raw if isinstance(raw, (list, tuple)) else (raw,))]
            keepdim = bool(args[2]) if len(args) > 2 else bool(node.kwargs.get('keepdim', False))
            return node.target(get(args[0], tuple((0, sh(args[0])[i]) if i in dims else iv for i, iv in enumerate(box))), dims, keepdim)
        if name in REDUCE or name in AXIS_SOFTMAX:
            child, dims, keep = args[0], p.reduction_dims(node), p.reduction_keepdim(node)
            src = tuple((0, sz) if i in dims else box[i if keep else i - sum(d < i for d in dims)] for i, sz in enumerate(sh(child)))
            val = get(child, src)
            result = node.target(val, *map_tree(args[1:], sc), **kw(node.kwargs))
            if name in AXIS_SOFTMAX:
                p.require_finite(result, node)
                if name in SOFTMAX:
                    p.certify_softmax(node, src)
                result = crop(result, [(0, b - a) if i not in dims else box[i] for i, (a, b) in enumerate(box)])
            p.stats['reduction_input_elements'] += val.numel()
            return result
        if name in MATRIX or name in FUSED_MATRIX:
            from infergen.compiler.analysis.sparse_demand import sparse_matmul
            a, b = args[1:3] if name in FUSED_MATRIX else args[:2]
            if (result := sparse_matmul(p, node, box) if name in MATRIX else None) is not None:
                return result
            sa, sb = sh(a), sh(b)
            left = get(a, _broadcast_shape(sa[:-2], box[:-2]) + (box[-2], (0, sa[-1])))
            right = get(b, _broadcast_shape(sb[:-2], box[:-2]) + ((0, sb[-2]), box[-1]))
            result = (node.target(get(args[0], p.broadcast(args[0], box)), left, right, **kw(node.kwargs))
                      if name in FUSED_MATRIX else node.target(left, right, **kw(node.kwargs)))
            p.require_finite(result, node)
            p.stats['matmul_multiply_adds'] += math.prod(result.shape) * sa[-1]
            return result
        if name in RANGE:
            start, _, step = range_arguments(node)
            start, step = sc(start), sc(step)
            return torch.arange(start + box[0][0] * step, start + box[0][1] * step, step,
                                **{k: map_tree(v, sc) for k, v in node.kwargs.items() if k not in ('start', 'end', 'step')})
        if name == 'aten.cumsum.default':
            axis = p.dim(args[1], len(box))
            return node.target(get(args[0], _with_axis(box, axis, (0, sh(args[0])[axis]))),
                               axis, **kw(node.kwargs))[(slice(None),) * axis + (slice(*box[axis]),)]
        if name == 'aten.index.Tensor':
            table, indices = args[0], args[1]
            pos = [i for i, it in enumerate(indices) if it is not None]
            named = [indices[i] for i in pos]
            _req(bool(named), 'History index requires at least one index tensor')
            tshape = sh(table)
            contiguous = pos == list(range(pos[0], pos[-1] + 1))
            if contiguous:
                lead_none = pos[0]
                trailing = len(tshape) - lead_none - len(named)
                idx_rank = len(box) - lead_none - trailing
                _req(0 <= trailing and 0 <= idx_rank and lead_none <= len(box), 'History index box does not fit the table rank')
                idx_box = box[lead_none:lead_none + idx_rank]
                ops = [None] * lead_none
                for it in named:
                    _req(len(ishape := sh(it)) <= idx_rank, 'History index rank exceeds the result box')
                    ops.append(get(it, _broadcast_shape(ishape, idx_box)))
                ops.extend([None] * (len(indices) - lead_none - len(named)))
                t_box = tuple(box[:lead_none]) + tuple((0, sz) for sz in tshape[lead_none:lead_none + len(named)])
                if trailing:
                    t_box = t_box + tuple(box[len(box) - trailing:])
                return node.target(get(table, t_box), ops, **kw(node.kwargs))
            sliced_axes = [ax for ax in range(len(tshape)) if ax not in set(pos)]
            idx_rank = len(box) - len(sliced_axes)
            _req(idx_rank >= 0, 'History index box does not fit the table rank')
            idx_box, sliced_box = box[:idx_rank], box[idx_rank:]
            t_box_list = [(0, sz) for sz in tshape]
            for ax, iv in zip(sliced_axes, sliced_box):
                t_box_list[ax] = iv
            ops = []
            for it in indices:
                if it is None:
                    ops.append(None)
                else:
                    _req(len(ishape := sh(it)) <= idx_rank, 'History index rank exceeds the result box')
                    ops.append(get(it, _broadcast_shape(ishape, idx_box)))
            return node.target(get(table, tuple(t_box_list)), ops, **kw(node.kwargs))
        if name == 'aten.gather.default':
            _req(type(args[1]) is int, 'History gather axis must be a fixed integer')
            tshape, axis = sh(args[0]), args[1] % len(sh(args[0]))
            return node.target(get(args[0], _with_axis(box, axis, (0, tshape[axis]))), axis, get(args[2], box), *map_tree(args[3:], sc), **kw(node.kwargs))
        if name in LIKE_FACTORIES:
            if (ob := template_error_obligation(args[0], p.bound_inputs)) is not None:
                raise RegionError(f'Like template has an unproved source error obligation: {ob}')
            meta = args[0].meta['val']
            tmpl = torch.empty((), dtype=meta.dtype, device=meta.device, layout=meta.layout).expand(_box_shape(box))
            return node.target(tmpl, *map_tree(args[1:], sc), **kw(node.kwargs))
        if name in FACTORY:
            return node.target(list(_box_shape(box)), *map_tree(args[1:], sc), **kw(node.kwargs))
        return None

    def evaluate(self, node: Node, box: tuple[tuple[int, int], ...]) -> torch.Tensor:
        p = self.p
        sh, get, sc = p.shape, p.get, p.scalar
        kw = lambda d: map_tree(d, sc) if d else {}
        shape, name, args = sh(node), p.op_name(node), node.args
        sel = projection_selection(node) if node.target is operator.getitem else None
        if node in p.fallback_nodes:
            from infergen.compiler.analysis.index_domains import full_value
            p.stats['full_subgraph_fallback_requests'] += 1
            result = crop(full_value(p, node), box)
        elif node.op == 'placeholder':
            result = crop(p.inputs if node.name == p.input_name else p.parameters[node.name], box)
        elif sel is not None:
            group, index = sel
            src = p.tuple_projection(node)[0]
            grown = set(p.axes(src))
            rbox = tuple(box[i] if i in grown else iv for i, iv in enumerate(p.full(src)))
            result = crop(group.target(*(get(a, rbox) if isinstance(a, Node) else a for a in group.args), **kw(group.kwargs))[index], box)
        elif node.target is operator.getitem:
            child, axis, start, end, squeeze = p.partition(node)
            src = (*box[:axis], (start, end), *box[axis:]) if squeeze else _with_axis(box, axis, (start + box[axis][0], start + box[axis][1]))
            result = get(child, src).squeeze(axis) if squeeze else get(child, src)
        elif name == 'aten.scalar_tensor.default':
            result = node.target(*map_tree(args, sc), **kw(node.kwargs))
        elif name == 'aten.embedding.default':
            result = node.target(get(args[0], ((0, sh(args[0])[0]), box[-1])), get(args[1], box[:-1]), *args[2:], **kw(node.kwargs))
        elif name == 'aten.type_as.default':
            result = node.target(get(args[0], box), torch.empty((), dtype=args[1].meta['val'].dtype, device=args[1].meta['val'].device))
        elif name == 'aten.outer.default':
            result = node.target(get(args[0], (box[0],)), get(args[1], (box[1],)))
        elif name == 'aten.select.int':
            sh0 = sh(args[0])
            axis, idx = p.dim(args[1], len(sh0)), sc(args[2])
            _req(-sh0[axis] <= idx < sh0[axis], 'select index is outside the original tensor', IndexError)
            idx %= sh0[axis]
            result = get(args[0], (*box[:axis], (idx, idx + 1), *box[axis:])).squeeze(axis)
        elif name in NORMALIZATION_OPERATORS:
            dims = normalization_dimensions(args[0].meta['val'].shape, args[1])
            src = tuple((0, sh(args[0])[i]) if i in dims else iv for i, iv in enumerate(box))
            res_fn = lambda v: get(v, p.full(v)) if tensor(v) else sc(v)
            out = node.target(get(args[0], src), *map_tree(args[1:], res_fn), **map_tree(node.kwargs, res_fn))
            result = crop(out, tuple(box[i] if i in dims else (0, hi - lo) for i, (lo, hi) in enumerate(box)))
            p.stats['normalization_input_elements'] += math.prod(hi - lo for lo, hi in src)
        elif name == 'aten.linear.default':
            result = (p.projection(node, box) if p.axes(node) else
                      p.linear_value(node, box[:-1] + ((0, sh(args[0])[-1]),))[..., box[-1][0]:box[-1][1]])
        elif name in POINTWISE or _pure_pointwise(node):
            result = None
            if name.startswith('aten.where.'):
                from infergen.compiler.analysis.sparse_demand import where_region
                result = where_region(p, node, box)
            if result is None:
                res_fn = lambda n: get(n, p.broadcast(n, box)) if tensor(n) else sc(n)
                result = node.target(*map_tree(args, res_fn), **map_tree(node.kwargs, res_fn))
        elif (view_res := self._eval_view_op(node, name, box, shape)) is not None:
            result = view_res
        elif (red_res := self._eval_reduce_and_index_op(node, name, box)) is not None:
            result = red_res
        else:
            raise RegionError(f'Missing evaluation rule {name}')
        meta = node.meta['val']
        if tuple(result.shape) != _box_shape(box) or result.dtype != meta.dtype or result.device != meta.device or result.layout != meta.layout:
            raise RegionError(f'{node.name}: region shape or dtype differs from the original graph')
        return result

    def linear_value(self, node: Node, source: tuple[tuple[int, int], ...]) -> torch.Tensor:
        p = self.p
        x, w = p.get(node.args[0], source), p.get(node.args[1], p.full(node.args[1]))
        b = p.get(node.args[2], p.full(node.args[2])) if len(node.args) > 2 and node.args[2] is not None else None
        val = node.target(x, w, b)
        p.require_finite(val, node)
        rows = math.prod(val.shape[:-1])
        p.stats['projection_rows'] += rows
        p.stats['projection_multiply_adds'] += rows * w.numel()
        return val

    def projection(self, node: Node, box: tuple[tuple[int, int], ...]) -> torch.Tensor:
        p = self.p
        axis = p.axes(node)[0]
        return p.memoized_region(node, box, lambda s, e: p.linear_value(node, _with_axis(p.full(node.args[0]), axis, (s, e))))

    def memoized_region(self, node: Node, box: tuple[tuple[int, int], ...], compute: Any) -> torch.Tensor:
        p = self.p
        p.ensure_cache_valid(node)
        axis = p.axes(node)[0]
        lo, hi = box[axis]
        cache = p.caches.get(node.name)
        if cache is None or hi < cache['start'] or lo > cache['start'] + cache['value'].shape[axis]:
            cache = dict(axis=axis, start=lo, value=compute(lo, hi))
        else:
            start, val = cache['start'], cache['value']
            end = start + val.shape[axis]
            parts = ([compute(lo, start)] if lo < start else []) + [val] + ([compute(end, hi)] if hi > end else [])
            merged = torch.cat(parts, dim=axis) if len(parts) > 1 else val
            if len(parts) > 1:
                p.stats['cache_concat_output_elements'] += merged.numel()
            cache = dict(axis=axis, start=min(lo, start), value=merged)
        p.caches[node.name] = cache
        return crop(cache['value'], _with_axis(box, axis, (lo - cache['start'], hi - cache['start'])))

    def retire_projection_state(self) -> None:
        p = self.p
        retained = {}
        for name, cache in p.caches.items():
            axis, start, val = cache['axis'], cache['start'], cache['value']
            lo, hi = p.projection_requests.get(name, (start, start))
            lo, hi = max(lo, start), min(hi, start + val.shape[axis])
            mat = p.nodes[name] in p.materialized
            old_rows, rkey = (val.numel(), 'materialized_retired_elements') if mat else (math.prod(val.shape[:-1]), 'projection_retired_rows')
            if lo < hi:
                sel = val.narrow(axis, lo - start, hi - lo)
                if sel.untyped_storage().nbytes() != sel.numel() * sel.element_size():
                    sel = sel.clone(memory_format=torch.contiguous_format)
                    p.stats['materialized_retention_clone_elements' if mat else 'projection_retention_clone_elements'] += sel.numel()
                retained[name] = dict(axis=axis, start=lo, value=sel)
                p.stats[rkey] += old_rows - (sel.numel() if mat else math.prod(sel.shape[:-1]))
            else:
                p.stats[rkey] += old_rows
        p.caches, p.local = retained, {}
        p.stats['cache_storage_bytes'] = _storage_bytes(retained.values())
        for mat, key in ((False, 'projection_cache_storage_bytes'), (True, 'materialized_cache_storage_bytes')):
            p.stats[key] = _storage_bytes(c for n, c in retained.items() if (p.nodes[n] in p.materialized) == mat)
        p.value_bounds = {n: e for n, e in p.value_bounds.items() if e['length'] == p.length}
        p.stats['sparse_bound_entries'] = len(p.value_bounds)

    def require_finite(self, value: torch.Tensor, node: Node) -> None:
        p = self.p
        p.stats['finite_checked_elements'] += value.numel()
        if not bool(torch.isfinite(value).all()):
            raise FiniteDomainError(f'{node.name}: result is outside the finite inference domain')

    def softmax_query_axis(self, node: Node) -> int | None:
        p = self.p
        axis = p.dim(node.args[1], len(p.shape(node)))
        queries = [i for i in p.axes(node) if i != axis]
        return queries[0] if axis in p.axes(node) and len(queries) == 1 else None

    def certify_softmax(self, node: Node, box: tuple[tuple[int, int], ...]) -> None:
        p = self.p
        query = p.softmax_query_axis(node)
        if query is None or any(box[i] != (0, sz) for i, sz in enumerate(p.shape(node)) if i != query):
            return
        merged = []
        for lo, hi in sorted((*p.finite_rows.get(node.name, ()), box[query])):
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
            elif lo < hi:
                merged.append((lo, hi))
        p.finite_rows[node.name] = tuple(merged)

    def certified_prefix(self, node: Node) -> int:
        rows = self.p.old_finite_rows.get(node.name, ())
        return rows[0][1] if rows and rows[0][0] == 0 else 0

    def softmax_finite(self, node: Node, box: tuple[tuple[int, int], ...]) -> bool:
        p = self.p
        if (query := p.softmax_query_axis(node)) is None:
            return False
        p.stable(node)
        lo, hi = box[query]
        old_hi = min(hi, p.shape(node, p.old_length)[query])
        return all(end <= lo or any(a <= lo and end <= b for a, b in rows.get(node.name, ()))
                   for rows, end in ((p.finite_rows, hi), (p.old_finite_rows, old_hi)))

    def ensure_cache_valid(self, node: Node) -> None:
        p = self.p
        if node.name in p.cache_validated:
            return
        _req(node.name not in p.cache_validating, 'Recursive cache validity dependency')
        p.cache_validating.add(node.name)
        try:
            if (cache := p.caches.get(node.name)) is not None:
                bounds, axis = p.stable(node), cache['axis']
                valid = 0 if any(bounds[i] != p.shape(node)[i] for i in range(len(bounds)) if i != axis) else bounds[axis]
                if keep := max(0, min(cache['value'].shape[axis], valid - cache['start'])):
                    p.caches[node.name] = dict(cache, value=cache['value'].narrow(axis, 0, keep))
                else:
                    del p.caches[node.name]
            p.cache_validated.add(node.name)
        finally:
            p.cache_validating.remove(node.name)

    def clear_step_state(self) -> None:
        p = self.p
        p.local, p.stability, p.unchanged_memo, p.native_values = {}, {}, {}, {}
        p.cache_validated, p.cache_validating = set(), set()

    def reset(self) -> None:
        p = self.p
        p._clear_step_state()
        p.shape_cache, p.original_metadata, p.value_bounds = {}, {}, {}
        p.caches, p.projection_requests, p.finite_rows, p.old_finite_rows = {}, {}, {}, {}
        p.numerical_backend = p.execution_policy = p.inputs = p.prefix_flat = None
        p.length, p.epoch = 0, getattr(p, 'epoch', -1) + 1
        p._committed_transition, p._committed_state = dict(previous_prefix=0, stable_bounds={}), None
        p._committed_state = p.state_binding()

    def state_binding(self) -> Any:
        p = self.p
        return binding((p.epoch, p.length, p.inputs, p.prefix_flat, p.caches, p.value_bounds,
                        p.finite_rows, p.old_finite_rows, p.numerical_backend, p._committed_transition, p.execution_policy))

    def check_state(self) -> None:
        p = self.p
        _req(p.state_binding() == p._committed_state, 'Committed inference state changed outside append; reset before reuse')

    def state_manifest(self) -> dict[str, Any]:
        from infergen.ir import describe_state
        self.p.check_state()
        return describe_state(self.p)

    def _validate_append_inputs(self, flat: list[Any], spec: Any, numerical_backend: Any, execution_policy: Any) -> int:
        p = self.p
        _req(not (p.length and p.cpu_fp32_matmul and numerical_backend != p.numerical_backend), 'CPU FP32 numerical backend changed; call reset() before appending')
        _req(not (p.length and execution_policy != p.execution_policy), 'Numerical execution context changed while state was retained; reset or recapture before reuse')
        _req(spec == p.argument_spec, 'Append arguments must match the complete captured Forward tree')
        if p.captured is not None:
            _req(_input_alias_signature(flat) == p.captured.input_alias_signature, 'Forward chunk input aliases differ from the captured contract')
            _req(all(type(flat[c.user_index]) is c.python_type for c in p.captured.input_contracts), 'Forward chunk tensor types differ from the captured contract')
        chunk = flat[p.input_index]
        _req(isinstance(chunk, torch.Tensor) and chunk.ndim == p.input_meta.ndim, 'Input differs from the captured inference contract')
        count = chunk.shape[p.input_axis]
        _req(count >= 1, 'An append must contain at least one token')
        for idx, meta in p.argument_meta.items():
            val = flat[idx]
            axis = p.argument_axes[idx]
            _req(isinstance(val, torch.Tensor)
                 and (val.device, val.dtype, val.layout, val.requires_grad, val.ndim) == (meta.device, meta.dtype, meta.layout, meta.requires_grad, meta.ndim)
                 and all(val.shape[i] == (count if i == axis else int(meta.shape[i])) for i in range(val.ndim)), 'Forward chunk metadata differs from the captured contract')
        _req(p.length + count <= p.maximum, 'Prefix exceeds the captured domain')
        _req(all(pr._version == v for pr, v in p.frozen_parameters), 'Parameters changed after capture')
        _req(all(source_matches(pr, ident) for pr, ident in p.frozen_source_identity), 'Captured source storage or metadata changed after capture')
        _req(_same_mapping(dict(p.model.named_parameters()) | dict(p.model.named_buffers()), p.sources), 'Model parameters or buffers were replaced after capture')
        if p.captured is not None:
            _req(_same_mapping(p.captured.state, p.parameters), 'Dynamic captured state bindings changed after compilation')
            _req(_same_mapping(p.boundary_owner.state, p.boundary_state), 'Singleton captured state bindings changed after compilation')
        p.check_state()
        return count

    def _build_step_prefix(self, flat: list[Any], offset: int) -> list[Any]:
        p = self.p
        prefix = []
        aliases = {}
        for idx, val in enumerate(flat):
            if idx not in p.argument_axes:
                prefix.append(val)
                continue
            if id(val) not in aliases:
                axis = p.argument_axes[idx]
                part = (val if axis is None else val.narrow(axis, offset, 1)).clone(memory_format=torch.contiguous_format)
                p.stats['input_clone_elements'] += part.numel()
                if axis is not None and p.prefix_flat is not None:
                    part = torch.cat((p.prefix_flat[idx], part), dim=axis)
                    p.stats['input_concat_output_elements'] += part.numel()
                aliases[id(val)] = part
            prefix.append(aliases[id(val)])
        return prefix

    def _eval_step(self, flat: list[Any], offset: int) -> tuple[torch.Tensor, dict[str, Any]]:
        p = self.p
        p.old_length = p.length
        p.length = p.length + 1
        p.shape_cache = {k: v for k, v in p.shape_cache.items() if k[1] == p.old_length}
        p.original_metadata = {k: v for k, v in p.original_metadata.items() if k == p.old_length}
        p.stats = Counter()
        p.projection_requests = {}
        prefix = self._build_step_prefix(flat, offset)
        p.prefix_flat = prefix
        p.inputs = prefix[p.input_index]
        fargs, fkwargs = tree_unflatten(prefix, p.argument_spec)
        p._clear_step_state()
        p.old_finite_rows = p.finite_rows
        p.finite_rows = {}
        if p.length == 1:
            result = p.boundary(*fargs, **fkwargs)
            _req(isinstance(result, torch.Tensor) and tuple(result.shape) == p.shape(p.output, 1), 'Singleton branch has an incompatible output shape')
        else:
            if p.captured is None:
                p.ep._get_flat_args_with_check(fargs, fkwargs)
                if p.guard is not None:
                    p.guard(*prefix)
            else:
                bound = p.captured.bind_inputs(fargs, fkwargs)
                _req(all(bound[k] is v for k, v in p.parameters.items()), 'Captured state bindings changed after compilation')
            res_fn = lambda n: ((p.inputs if n.name == p.input_name else p.parameters[n.name]) if tensor(n) else p.scalar(n))
            for guard in p.metadata_guards:
                guard.target(*map_tree(guard.args, res_fn), **map_tree(guard.kwargs, res_fn))
            for name in tuple(p.caches):
                p.ensure_cache_valid(p.nodes[name])
            result = p.get(p.output, _with_axis(p.full(p.output), p.output_axis, (p.length - 1, p.length)))
        p.require_finite(result, p.output)
        p.retire_projection_state()
        record = dict(phase='boundary' if p.length == 1 else 'regions', prefix_length=p.length, full_forward_tokens=int(p.length == 1), **p.stats)
        return result, record

    @torch.inference_mode(False)
    @torch.no_grad()
    def append(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        p = self.p
        numerical_backend = cpu_precision_state()
        execution_policy = numerical_policy()
        flat, spec = tree_flatten((args, kwargs))
        count = self._validate_append_inputs(flat, spec, numerical_backend, execution_policy)
        saved = tuple(getattr(p, attr) for attr in p._STATE_ATTRS)
        if p.length == 0:
            p.numerical_backend = numerical_backend
            p.execution_policy = execution_policy
        p.caches = dict(p.caches)
        p.value_bounds = dict(p.value_bounds)
        outputs = []
        records = []
        try:
            for offset in range(count):
                result, record = self._eval_step(flat, offset)
                outputs.append(result)
                records.append(record)
            output = torch.cat(outputs, dim=p.output_axis)
            p.native_values = {}
            p._committed_transition = dict(previous_prefix=p.old_length, stable_bounds={n.name: b for n, b in p.stability.items()})
            p._committed_state = p.state_binding()
            return output, records
        except Exception:
            for attr, val in zip(p._STATE_ATTRS, saved):
                setattr(p, attr, val)
            p._clear_step_state()
            raise
