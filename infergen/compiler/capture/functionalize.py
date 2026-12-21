"""Pure-FX local functionalization for provably unaliased tensor mutations (Layer 1)."""
import torch
from torch.fx import Node

_NOOP_CAST_OPS = frozenset({'aten.to.dtype', 'aten.to.dtype_layout', 'aten.to.device', 'aten.type_as.default'})
_FX_FUNCTIONAL_INPLACE = {
    f'aten.{op}_.{sfx}': getattr(getattr(torch.ops.aten, op), sfx)
    for op in ('add', 'sub', 'mul', 'div') for sfx in ('Tensor', 'Scalar')
}
_FX_OWNED_PASS_THROUGH = frozenset({
    'aten.permute.default', 'aten.transpose.int', 'aten.t.default', 'aten.view.default',
    'aten.reshape.default', 'aten._unsafe_view.default', 'aten.unsqueeze.default',
    'aten.squeeze.dim', 'aten.squeeze.default', 'aten.alias.default', 'aten.detach.default',
    'aten.contiguous.default', *_NOOP_CAST_OPS, *_FX_FUNCTIONAL_INPLACE,
})
_FX_SCATTER_VIEW = frozenset({'aten.slice.Tensor', 'aten.select.int'})

def _is_mutable_op(target):
    return bool(getattr(getattr(target, '_schema', None), 'is_mutable', False))

def _is_noop_cast(node):
    return str(node.target) in _NOOP_CAST_OPS and all(getattr(node.args[0].meta['val'], a) == getattr(node.meta['val'], a) for a in ('dtype', 'device', 'layout'))

def _creates_fresh_storage(node):
    if node.op != 'call_function':
        return False
    name, src = str(node.target), (node.args[0].meta.get('val') if node.args and isinstance(node.args[0], Node) else None)
    if name in _NOOP_CAST_OPS:
        out = node.meta.get('val')
        return isinstance(src, torch.Tensor) and isinstance(out, torch.Tensor) and (src.dtype != out.dtype or src.device != out.device)
    if name == 'aten.contiguous.default':
        return isinstance(src, torch.Tensor) and not src.is_contiguous()
    schema = getattr(node.target, '_schema', None)
    return schema is not None and not any(ret.alias_info is not None for ret in schema.returns)

def _rewrite_lift_fresh(graph):
    changed = False
    for n in graph.nodes:
        if n.op == 'call_function' and str(n.target) == 'aten.lift_fresh_copy.default':
            n.target, changed = torch.ops.aten.clone.default, True
    return changed

def _compute_exclusivity(nodes):
    exclusive = {}
    for n in nodes:
        exclusive[n] = (
            _creates_fresh_storage(n)
            or (
                n.op == 'call_function'
                and str(n.target) in _FX_OWNED_PASS_THROUGH
                and bool(n.args)
                and isinstance(n.args[0], Node)
                and exclusive.get(n.args[0], False)
                and len(n.args[0].users) == 1
            )
        )
    return exclusive


def _scatter_base(arg, exclusive):
    if (arg.op == 'call_function' and str(arg.target) in _FX_SCATTER_VIEW and len(arg.users) == 1
            and isinstance(arg.args[0], Node) and exclusive.get(arg.args[0], False)):
        return arg.args[0]
    return None


def _plan_mutable_rewrites(mutables, order, exclusive):
    plan = []
    base_mutations = {}

    def add_view(kind, n, op, arg):
        base = _scatter_base(arg, exclusive)
        if base is None:
            return False
        plan.append((kind, n, op, (arg, base)))
        base_mutations.setdefault(base, []).append((order[n], arg, n))
        return True

    for n in mutables:
        name = str(n.target)
        if name == 'aten.detach_.default' and len(n.args) == 1 and not n.kwargs and isinstance(n.args[0], Node):
            plan.append(('detach', n, None, None))
        elif (name == 'aten.scatter_.value' and len(n.args) >= 1 and isinstance(n.args[0], Node)
              and str(n.args[0].target) in ('aten.amax.default', 'aten.new_full.default') and len(n.args[0].users) == 1):
            plan.append(('scatter', n, None, None))
        elif name in _FX_FUNCTIONAL_INPLACE and len(n.args) == 2 and isinstance(n.args[0], Node):
            if exclusive.get(n.args[0], False) and len(n.args[0].users) == 1:
                plan.append(('inplace_direct', n, _FX_FUNCTIONAL_INPLACE[name], None))
            elif not add_view('inplace_view', n, _FX_FUNCTIONAL_INPLACE[name], n.args[0]):
                return None
        elif (name == 'aten.copy_.default' and len(n.args) == 2 and not n.kwargs
              and isinstance(n.args[0], Node) and isinstance(n.args[1], Node)):
            if exclusive.get(n.args[0], False):
                plan.append(('copy_direct', n, None, n.args[0]))
                base_mutations.setdefault(n.args[0], []).append((order[n], None, n))
            elif not add_view('copy_view', n, None, n.args[0]):
                return None
        else:
            return None
    return plan, base_mutations


def _max_alias_use_order(root, order):
    best = order[root]
    stack = [root]
    seen = {root}
    while stack:
        for u in stack.pop().users:
            best = max(best, order[u])
            if u not in seen and not _creates_fresh_storage(u):
                seen.add(u)
                stack.append(u)
    return best


def _validate_alias_lifetimes(base_mutations, order):
    for base, mut_list in base_mutations.items():
        mut_views = {v for _, v, _ in mut_list if v is not None}
        mut_nodes = {m for _, _, m in mut_list}
        for user in base.users:
            if user not in mut_views and user not in mut_nodes and not _creates_fresh_storage(user):
                next_mut = min((o for o, _, _ in mut_list if o > order[user]), default=None)
                if next_mut is not None and _max_alias_use_order(user, order) > next_mut:
                    return False
    return True


def _emit_call(graph, target, args, kwargs=None, meta=None):
    created = graph.call_function(target, args, kwargs or {})
    if meta is not None:
        created.meta = dict(meta)
    return created


def _rebind_inputs(node, cur_version):
    for inp in node.all_input_nodes:
        if (latest := cur_version.get(inp)) is not None:
            node.replace_input_with(inp, latest)


def _cast_and_expand(graph, val, dst):
    dst_val = dst.meta.get('val')
    src_val = val.meta.get('val')
    if isinstance(dst_val, torch.Tensor) and isinstance(src_val, torch.Tensor):
        if src_val.dtype != dst_val.dtype:
            val = _emit_call(
                graph,
                torch.ops.aten._to_copy.default,
                (val,),
                {'dtype': dst_val.dtype},
                dict(val.meta, val=src_val.to(dtype=dst_val.dtype)),
            )
            src_val = val.meta['val']
        if tuple(map(str, src_val.shape)) != tuple(map(str, dst_val.shape)):
            val = _emit_call(graph, torch.ops.aten.expand_as.default, (val, dst), meta=dst.meta)
    return val


def _apply_view_mutation(graph, kind, node, func_op, view_node, base, cur_version):
    base_now = cur_version.get(base, base)
    rhs = cur_version.get(node.args[1], node.args[1]) if isinstance(node.args[1], Node) else node.args[1]
    scatter_op = (
        torch.ops.aten.slice_scatter.default
        if str(view_node.target) == 'aten.slice.Tensor'
        else torch.ops.aten.select_scatter.default
    )

    def view_of(target_base):
        return _emit_call(graph, view_node.target, (target_base, *view_node.args[1:]), dict(view_node.kwargs), view_node.meta)

    with graph.inserting_before(node):
        if kind == 'inplace_view':
            src_view = view_of(base_now) if base_now is not base else view_node
            val = _emit_call(graph, func_op, (src_view, rhs), dict(node.kwargs), node.meta)
        else:
            val = _cast_and_expand(graph, rhs, view_node)
        updated = _emit_call(graph, scatter_op, (base_now, val, *view_node.args[1:]), meta=base_now.meta)
        if kind == 'inplace_view':
            node.replace_all_uses_with(val)
        elif node.users:
            node.replace_all_uses_with(view_of(updated))
    graph.erase_node(node)
    cur_version[base] = updated


def _apply_functionalize_plan(graph, nodes, plan):
    cur_version = {}
    plan_by_node = {item[1]: item for item in plan}
    for n in nodes:
        if cur_version and n not in plan_by_node:
            skip_view = (
                n.op == 'call_function'
                and str(n.target) in _FX_SCATTER_VIEW
                and len(n.users) == 1
                and (sole := next(iter(n.users))) in plan_by_node
                and plan_by_node[sole][0] in ('inplace_view', 'copy_view')
            )
            if not skip_view:
                _rebind_inputs(n, cur_version)
        if (item := plan_by_node.get(n)) is None:
            continue
        kind, node, func_op, info = item
        if kind == 'detach':
            node.replace_all_uses_with(cur_version.get(node.args[0], node.args[0]))
            graph.erase_node(node)
        elif kind == 'scatter':
            node.target = torch.ops.aten.scatter.value
        elif kind == 'inplace_direct':
            node.target = func_op
            _rebind_inputs(node, cur_version)
        elif kind == 'copy_direct':
            base = info
            base_now = cur_version.get(base, base)
            rhs = cur_version.get(node.args[1], node.args[1])
            with graph.inserting_before(node):
                val = _cast_and_expand(graph, rhs, base_now)
                if val.op == 'placeholder':
                    val = _emit_call(graph, torch.ops.aten.clone.default, (val,), meta=base_now.meta)
            node.replace_all_uses_with(val)
            graph.erase_node(node)
            cur_version[base] = val
        else:
            view_node, base = info
            _apply_view_mutation(graph, kind, node, func_op, view_node, base, cur_version)


def fx_functionalize(ep, *, skip_node=None, recompile=True):
    """Pure-FX local functionalization for provably unaliased tensor mutations."""
    graph = ep.graph
    nodes = list(graph.nodes)
    mutables = [n for n in nodes if n.op == 'call_function' and _is_mutable_op(n.target) and (skip_node is None or not skip_node(n))]
    if not mutables:
        if _rewrite_lift_fresh(graph) and recompile:
            ep.graph_module.recompile()
        return True
    order = {n: i for i, n in enumerate(nodes)}
    exclusive = _compute_exclusivity(nodes)
    planned = _plan_mutable_rewrites(mutables, order, exclusive)
    if planned is None:
        return False
    plan, base_mutations = planned
    if not _validate_alias_lifetimes(base_mutations, order):
        return False
    _apply_functionalize_plan(graph, nodes, plan)
    _rewrite_lift_fresh(graph)
    graph.eliminate_dead_code()
    graph.lint()
    if recompile:
        ep.graph_module.recompile()
    return True
