"""Modular graph outlining, purity checking, and graph inlining."""

from collections import UserDict
from contextlib import contextmanager
import math
import operator
from types import MethodType

import torch
from torch import nn
from torch.fx import Node
from torch.utils._pytree import tree_flatten, tree_unflatten

from infergen.acceleration import structured_region as _sr
from infergen.compiler.capture.functionalize import _creates_fresh_storage

class _OutlineFallback(Exception):
    pass

_ACTIVE_OUTLINE = [None]
_OUTLINE_OPS = frozenset({'infergen.outline_in.default', 'infergen.outline_out.default', 'infergen.outline_call.default'})
_OUTLINE_SCALAR_TYPES = (bool, int, str, bytes, torch.dtype, torch.device, torch.layout, torch.memory_format)

@torch.library.custom_op('infergen::outline_in', mutates_args=())
def _outline_in(tid: int, idx: int, x: torch.Tensor) -> torch.Tensor:
    return x.clone()

@_outline_in.register_fake
def _outline_in_fake(tid: int, idx: int, x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)

@torch.library.custom_op('infergen::outline_out', mutates_args=())
def _outline_out(tid: int, idx: int, x: torch.Tensor) -> torch.Tensor:
    return x.clone()

@_outline_out.register_fake
def _outline_out_fake(tid: int, idx: int, x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)

@torch.library.custom_op('infergen::outline_call', mutates_args=())
def _outline_call(tid: int, call_id: int, xs: list[torch.Tensor]) -> list[torch.Tensor]:
    session = _ACTIVE_OUTLINE[0]
    return [torch.empty(sh, dtype=dt, device=dev) for sh, dt, dev in session['out_metas'][tid]]

@_outline_call.register_fake
def _outline_call_fake(tid: int, call_id: int, xs: list[torch.Tensor]) -> list[torch.Tensor]:
    session = _ACTIVE_OUTLINE[0]
    return [torch.empty(sh, dtype=dt, device=dev) for sh, dt, dev in session['out_metas'][tid]]

def _flatten_outline(obj, leaves, containers):
    t = type(obj)
    if t is tuple:
        return ('tuple', tuple(_flatten_outline(v, leaves, containers) for v in obj))
    if t is list:
        spec = ('list', tuple(_flatten_outline(v, leaves, containers) for v in obj))
        containers.append((obj, 'list', tuple(id(v) for v in obj)))
        return spec
    if t in (dict, UserDict):
        d = obj.data if t is UserDict else obj
        keys = tuple(d.keys())
        spec = ('userdict' if t is UserDict else 'dict', keys, tuple(_flatten_outline(d[k], leaves, containers) for k in keys))
        containers.append((d, 'dict', tuple((k, id(v)) for k, v in d.items())))
        return spec
    idx = len(leaves)
    leaves.append(obj)
    return ('leaf', idx)

def _unflatten_outline(spec, leaves, container_pairs=None, orig_containers=None, c_idx=None):
    if c_idx is None:
        c_idx = [0]
    kind = spec[0]
    if kind == 'leaf':
        return leaves[spec[1]]
    if kind == 'tuple':
        return tuple(_unflatten_outline(s, leaves, container_pairs, orig_containers, c_idx) for s in spec[1])
    if kind == 'list':
        res = [_unflatten_outline(s, leaves, container_pairs, orig_containers, c_idx) for s in spec[1]]
        if orig_containers is not None:
            orig_obj, _, _ = orig_containers[c_idx[0]]
            c_idx[0] += 1
            container_pairs.append((orig_obj, res, 'list', tuple(id(v) for v in res)))
        return res
    if kind in ('dict', 'userdict'):
        keys, subs = spec[1], spec[2]
        data = {k: _unflatten_outline(s, leaves, container_pairs, orig_containers, c_idx) for k, s in zip(keys, subs)}
        res = UserDict(data) if kind == 'userdict' else data
        if orig_containers is not None:
            orig_obj, _, _ = orig_containers[c_idx[0]]
            c_idx[0] += 1
            wrapped_dict = res.data if kind == 'userdict' else res
            container_pairs.append((orig_obj, wrapped_dict, 'dict', tuple((k, id(v)) for k, v in wrapped_dict.items())))
        return res
    raise _OutlineFallback(f'unknown outline container spec: {kind}')

def _sync_and_check_containers(container_pairs):
    mutated = False
    for orig_obj, wrapped_obj, kind, before in container_pairs:
        if kind == 'dict':
            after = tuple((k, id(v)) for k, v in wrapped_obj.items())
            if after != before:
                mutated = True
                before_map = dict(before)
                for k, v in wrapped_obj.items():
                    if k not in before_map or id(v) != before_map[k]:
                        orig_obj[k] = v
                for k in list(orig_obj.keys()):
                    if k not in wrapped_obj:
                        del orig_obj[k]
        else:
            after = tuple(id(v) for v in wrapped_obj)
            if after != before:
                mutated = True
                orig_obj[:] = wrapped_obj
    return mutated

def _parse_outline_inputs(args, kwargs):
    leaves, containers = [], []
    spec = _flatten_outline((args, kwargs), leaves, containers)
    unique_tensors, id_to_slot, sig_items = [], {}, []
    for leaf in leaves:
        if isinstance(leaf, torch.Tensor):
            lid = id(leaf)
            if lid not in id_to_slot:
                id_to_slot[lid] = len(unique_tensors)
                unique_tensors.append(leaf)
            sig_items.append(('T', id_to_slot[lid], tuple(str(d) for d in leaf.shape), leaf.dtype, leaf.device.type, leaf.layout))
        elif leaf is None or isinstance(leaf, _OUTLINE_SCALAR_TYPES):
            sig_items.append(('S', type(leaf), leaf))
        elif isinstance(leaf, float):
            sig_items.append(('F', math.isnan(leaf), 0.0 if math.isnan(leaf) else leaf))
        else:
            return None
    if not unique_tensors:
        return None
    return (spec, tuple(sig_items)), unique_tensors, leaves, id_to_slot, containers

def _select_outline_candidates(source, mixer_specs):
    mixer_paths = set(mixer_specs)
    def overlaps_mixer(path):
        return any(path == mp or path.startswith(mp + '.') or mp.startswith(path + '.') for mp in mixer_paths)
    by_key, modlist_children = {}, set()
    for p, m in source.named_modules():
        if isinstance(m, nn.ModuleList):
            for idx in range(len(m)):
                modlist_children.add(f'{p}.{idx}' if p else str(idx))
    candidates = []
    for path, mod in source.named_modules():
        if (not path or isinstance(mod, (nn.ModuleList, nn.ModuleDict)) or mod.training
                or 'forward' in mod.__dict__ or getattr(mod, '_forward_hooks', None) or getattr(mod, '_forward_pre_hooks', None)
                or overlaps_mixer(path)):
            continue
        if len(mod._modules) < 2 and sum(1 for _ in mod.modules()) < 3:
            continue
        if next(mod.parameters(), None) is None:
            continue
        key = _sr.structural_certify_key(mod, compare_buffer_values=True, hash_large_buffers=True)
        if key is None:
            continue
        by_key.setdefault(key, []).append(path)
        candidates.append((path, mod, key))
    selected, selected_prefixes = [], []
    for path, mod, key in candidates:
        if len(by_key[key]) < 2 and path not in modlist_children:
            continue
        if any(path.startswith(pref) for pref in selected_prefixes):
            continue
        selected.append((path, mod, key))
        selected_prefixes.append(path + '.')
    return selected

@contextmanager
def _modular_capture(source, mixer_specs):
    selected = _select_outline_candidates(source, mixer_specs)
    session = dict(templates={}, branched_templates={}, by_tid={}, calls=[], out_metas={}, depth=0)
    if not selected:
        yield session
        return
    saved, _MISSING = [], object()
    prev_session = _ACTIVE_OUTLINE[0]
    _ACTIVE_OUTLINE[0] = session
    try:
        for path, mod, struct_key in selected:
            orig_bound = mod.forward
            orig_attr = mod.__dict__.get('forward', _MISSING)
            def _make_wrapper(p, m, sk, ob):
                def wrapped(self, *args, **kwargs):
                    if session['depth'] > 0:
                        return ob(*args, **kwargs)
                    parsed = _parse_outline_inputs(args, kwargs)
                    if parsed is None:
                        return ob(*args, **kwargs)
                    (in_spec, sig_items), unique_tensors, leaves, id_to_slot, orig_containers = parsed
                    ukey = (sk, in_spec, sig_items)
                    bkey = (sk, getattr(m, 'layer_idx', None), in_spec, sig_items)
                    tmpl = session['templates'].get(ukey) or session['branched_templates'].get(bkey)
                    if tmpl is not None and not tmpl['disabled']:
                        cid = len(session['calls'])
                        session['calls'].append(dict(call_id=cid, tid=tmpl['tid'], path=p, mod=m))
                        out_tensors = _outline_call(tmpl['tid'], cid, unique_tensors)
                        out_leaves = [out_tensors[idx] if is_t else val for is_t, idx, val in tmpl['out_template']]
                        return tree_unflatten(out_leaves, tmpl['out_spec'])
                    tid = len(session['by_tid'])
                    wrapped_unique = [_outline_in(tid, u, t) for u, t in enumerate(unique_tensors)]
                    w_leaves = [wrapped_unique[id_to_slot[id(v)]] if isinstance(v, torch.Tensor) else v for v in leaves]
                    container_pairs = []
                    w_args, w_kwargs = _unflatten_outline(in_spec, w_leaves, container_pairs, orig_containers)
                    session['depth'] += 1
                    try:
                        with _sr.track_layer_idx(m) as trackers:
                            raw_out = ob(*w_args, **w_kwargs)
                    finally:
                        session['depth'] -= 1
                    branched = any(t.branched for t in trackers)
                    mutated = _sync_and_check_containers(container_pairs)
                    out_leaves, out_spec = tree_flatten(raw_out)
                    out_tensors, out_template, valid_out = [], [], True
                    for leaf in out_leaves:
                        if isinstance(leaf, torch.Tensor):
                            out_template.append((True, len(out_tensors), None))
                            out_tensors.append(leaf)
                        elif leaf is None or isinstance(leaf, _OUTLINE_SCALAR_TYPES) or isinstance(leaf, float):
                            out_template.append((False, -1, leaf))
                        else:
                            valid_out = False
                            break
                    if mutated or not valid_out or not out_tensors:
                        session['by_tid'][tid] = dict(tid=tid, path=p, mod=m, disabled=True)
                        return raw_out
                    wrapped_out_tensors = [_outline_out(tid, j, o) for j, o in enumerate(out_tensors)]
                    session['out_metas'][tid] = [(tuple(o.shape), o.dtype, o.device) for o in out_tensors]
                    tmpl_rec = dict(tid=tid, path=p, mod=m, branched=branched, layer_idx=getattr(m, 'layer_idx', None),
                                    out_spec=out_spec, out_template=out_template, n_in=len(unique_tensors), n_out=len(out_tensors), disabled=False)
                    session['by_tid'][tid] = tmpl_rec
                    if branched:
                        session['branched_templates'][bkey] = tmpl_rec
                    else:
                        session['templates'][ukey] = tmpl_rec
                    final_leaves = [wrapped_out_tensors[idx] if is_t else val for is_t, idx, val in out_template]
                    return tree_unflatten(final_leaves, out_spec)
                return wrapped
            saved.append((mod, orig_attr))
            mod.forward = MethodType(_make_wrapper(path, mod, struct_key, orig_bound), mod)
        yield session
    finally:
        _ACTIVE_OUTLINE[0] = prev_session
        for mod, orig_attr in reversed(saved):
            if orig_attr is _MISSING:
                mod.__dict__.pop('forward', None)
            else:
                mod.__dict__['forward'] = orig_attr

def _check_outlined_input_mutations(ep):
    outline_ins = {n for n in ep.graph.nodes if n.op == 'call_function' and str(n.target) == 'infergen.outline_in.default'}
    if not outline_ins:
        return
    for n in ep.graph.nodes:
        if n.op == 'call_function' and getattr(getattr(n.target, '_schema', None), 'is_mutable', False):
            if n.args and isinstance(n.args[0], Node):
                cur, seen = n.args[0], set()
                while isinstance(cur, Node) and id(cur) not in seen:
                    seen.add(id(cur))
                    if cur in outline_ins:
                        raise _OutlineFallback('template mutates outline input')
                    if cur.op == 'call_function' and cur.args and isinstance(cur.args[0], Node) and not _creates_fresh_storage(cur):
                        cur = cur.args[0]
                    else:
                        break

def _install_graph_attr(graph, target, tensor):
    owner, parts = graph, target.split('.')
    for part in parts[:-1]:
        if not hasattr(owner, part):
            owner.add_module(part, nn.Module())
        owner = getattr(owner, part)
    leaf = parts[-1]
    if isinstance(tensor, nn.Parameter):
        owner.register_parameter(leaf, tensor)
    else:
        owner.register_buffer(leaf, tensor)

def _resolve_module_tensor(mod, rel_path):
    cur = mod
    for part in rel_path.split('.'):
        cur = getattr(cur, part)
    return cur

def _index_outline_markers(graph):
    in_nodes = {}
    out_nodes = {}
    call_nodes = {}
    node_order = {}
    for i, n in enumerate(graph.graph.nodes):
        node_order[n] = i
        if n.op != 'call_function':
            continue
        op = str(n.target)
        if op == 'infergen.outline_in.default':
            in_nodes.setdefault(n.args[0], {})[n.args[1]] = n
        elif op == 'infergen.outline_out.default':
            out_nodes.setdefault(n.args[0], {})[n.args[1]] = n
        elif op == 'infergen.outline_call.default':
            call_nodes[n.args[1]] = n
    return in_nodes, out_nodes, call_nodes, node_order


def _collect_template_body(t_in_set, t_out_origins, t_out_values, node_order):
    min_in_ord = min((node_order[n] for n in t_in_set), default=0)
    max_out_ord = max(node_order[n] for n in t_out_values)
    body_set = set()
    ga_used = set()
    pending = list(t_out_origins)
    while pending:
        cur = pending.pop()
        if not isinstance(cur, Node) or cur in body_set or cur in t_in_set:
            continue
        if cur.op == 'get_attr':
            ga_used.add(cur)
            continue
        if cur.op == 'placeholder' or node_order[cur] < min_in_ord:
            continue
        if node_order[cur] > max_out_ord or (cur.op == 'call_function' and str(cur.target) in _OUTLINE_OPS):
            raise _OutlineFallback('non-local node in outline template')
        body_set.add(cur)
        pending.extend(cur.all_input_nodes)
    return sorted(body_set, key=node_order.__getitem__), ga_used


def _collect_template_local_attrs(ga_used, tmpl):
    t_prefix = tmpl['path'] + '.'
    local_attrs = []
    for ga in ga_used:
        tgt = str(ga.target)
        if not tgt.startswith(t_prefix) or tgt.split('.')[-1].startswith('lifted_tensor_'):
            continue
        rel = tgt[len(t_prefix):]
        try:
            tmpl_tensor = _resolve_module_tensor(tmpl['mod'], rel)
        except AttributeError:
            continue
        local_attrs.append((ga, rel, tmpl_tensor))
    return local_attrs


def _build_stack_remapper(t_path, t_prefix, c_path):
    stack_cache = {}

    def _remap_stack(orig_stack):
        sid = id(orig_stack)
        if sid in stack_cache:
            return stack_cache[sid]
        out_s = {}
        for k, (p, cls) in orig_stack.items():
            if p == t_path:
                out_s[k] = (c_path, cls)
            elif p.startswith(t_prefix):
                out_s[k] = (c_path + p[len(t_path):], cls)
            else:
                out_s[k] = (p, cls)
        stack_cache[sid] = out_s
        return out_s

    return _remap_stack


def _bind_call_local_attrs(graph, env, local_attrs, t_path, c_path, c_mod):
    for ga, rel, tmpl_tensor in local_attrs:
        if c_path == t_path:
            env[ga] = ga
            continue
        c_tensor = _resolve_module_tensor(c_mod, rel)
        if (not isinstance(c_tensor, torch.Tensor) or c_tensor.shape != tmpl_tensor.shape
                or c_tensor.dtype != tmpl_tensor.dtype or c_tensor.device != tmpl_tensor.device):
            raise _OutlineFallback('outline parameter mismatch')
        new_tgt = f'{c_path}.{rel}'
        _install_graph_attr(graph, new_tgt, c_tensor)
        new_ga = graph.graph.get_attr(new_tgt)
        new_ga.meta = dict(ga.meta)
        env[ga] = new_ga


def _inline_template_call(graph, tmpl, t_in, t_out_origins, template_body, local_attrs, ci, cnode):
    c_path = ci['path']
    c_mod = ci['mod']
    c_args = cnode.args[2]
    if len(c_args) != tmpl['n_in']:
        raise _OutlineFallback('outline call arity mismatch')
    t_path = tmpl['path']
    env = {node: c_args[u] for u, node in t_in.items()}
    remap_stack = _build_stack_remapper(t_path, t_path + '.', c_path)
    with graph.graph.inserting_before(cnode):
        _bind_call_local_attrs(graph, env, local_attrs, t_path, c_path, c_mod)
        for bn in template_body:
            cloned = graph.graph.node_copy(bn, lambda old: env.get(old, old))
            cloned.meta = dict(bn.meta)
            if 'nn_module_stack' in bn.meta:
                cloned.meta['nn_module_stack'] = remap_stack(bn.meta['nn_module_stack'])
            env[bn] = cloned
    for u in list(cnode.users):
        if u.op != 'call_function' or u.target is not operator.getitem or type(u.args[1]) is not int:
            raise _OutlineFallback('unexpected user of outline_call')
        u.replace_all_uses_with(env[t_out_origins[u.args[1]]])
        graph.graph.erase_node(u)
    graph.graph.erase_node(cnode)


def _inline_outlined_graph(graph, source, session):
    if not session['by_tid']:
        return
    in_nodes, out_nodes, call_nodes, node_order = _index_outline_markers(graph)
    calls_by_tid = {}
    for ci in session['calls']:
        if ci['call_id'] in call_nodes:
            calls_by_tid.setdefault(ci['tid'], []).append(ci)
    for tid, calls in calls_by_tid.items():
        tmpl = session['by_tid'][tid]
        t_in = in_nodes.get(tid, {})
        t_out = out_nodes.get(tid, {})
        if len(t_out) != tmpl['n_out'] or any(not (0 <= u < tmpl['n_in']) for u in t_in):
            raise _OutlineFallback('outline boundary count mismatch')
        t_out_origins = [t_out[j].args[2] for j in range(tmpl['n_out'])]
        template_body, ga_used = _collect_template_body(set(t_in.values()), t_out_origins, t_out.values(), node_order)
        local_attrs = _collect_template_local_attrs(ga_used, tmpl)
        for ci in calls:
            _inline_template_call(graph, tmpl, t_in, t_out_origins, template_body, local_attrs, ci, call_nodes[ci['call_id']])
    for node in list(graph.graph.nodes):
        if node.op == 'call_function' and str(node.target) in ('infergen.outline_in.default', 'infergen.outline_out.default'):
            node.replace_all_uses_with(node.args[2])
            graph.graph.erase_node(node)
    graph.meta['source_parameter_names'] = {
        str(node.target) for node in graph.graph.nodes if node.op == 'get_attr' and node.users}

