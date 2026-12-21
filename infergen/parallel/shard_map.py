from __future__ import annotations

import re
from dataclasses import dataclass
import torch
from torch.fx import map_arg
from infergen.compiler.program import layer_of

class SplitUnsupported(Exception):
    def __init__(self, node, reason):
        self.node, self.reason = node, reason
        super().__init__(f'{node}: {reason}')

@dataclass(frozen=True)
class ShardMap:
    shards: tuple[int, ...]
    owner_of: dict
    crossing: tuple = ()
    communication: str = 'not implemented'
    def plan_text(self):
        if not self.collectives:
            return 'planned: no all-reduce, not executed'
        names = ', '.join(edge['operand'] for edge in self.collectives)
        return f'planned: {len(self.collectives)} all-reduce ({names}), not executed'
    def owner(self, name):
        if name not in self.owner_of:
            raise SplitUnsupported(name, 'is not in the schedule closure')
        return self.owner_of[name]
    def operands_of(self, shard): return sorted(name for name, owner in self.owner_of.items() if owner == shard)
    def crossing_operands(self): return sorted(edge['operand'] for edge in self.crossing)
    def _edges(self, kind): return tuple({k: e[k] for k in ('operand', 'from', 'to', 'shape', 'dtype')} for e in self.crossing if e.get('kind') == kind)
    collectives = property(lambda self: self._edges('all-reduce'))
    broadcasts = property(lambda self: self._edges('broadcast'))

def closure(program):
    seen, order, stack = set(), [], [program.output]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op != 'output':
            order.append(node)
        map_arg((node.args, node.kwargs), lambda arg: stack.append(arg) if hasattr(arg, 'op') else None)
    return order

def _topological_positions(nodes):
    inside = {n.name: n for n in nodes}
    indegree = {n.name: sum(1 for src in n.all_input_nodes if src.name in inside) for n in nodes}
    ready, order = [n.name for n in nodes if indegree[n.name] == 0], {}
    while ready:
        name = ready.pop(0)
        order[name] = len(order)
        for user in inside[name].users:
            if user.name in indegree:
                indegree[user.name] -= 1
                if indegree[user.name] == 0:
                    ready.append(user.name)
    return order

_REDUCTION_ADD_OPS = frozenset({'aten.add.Tensor', 'aten.add.Scalar', 'aten.sum.default', 'aten.sum.dim_IntList'})

def _reduces(user, owners):
    target = str(getattr(user, 'target', ''))
    if target not in _REDUCTION_ADD_OPS:
        return False
    if target.startswith('aten.add.') and user.kwargs.get('alpha', 1) != 1:
        return False
    return len({owners[s.name] for s in user.all_input_nodes if s.name in owners}) > 1

EXPERT_PATH = re.compile(r'experts[._](\d+)')
EXPERT_TRANSPORT = 'per-expert mask and row copy (not a collective)'

def _stack_texts(node):
    stack = node.meta.get('nn_module_stack') or {}
    return [k for k in stack if isinstance(k, str)] + [v[0] for v in stack.values() if isinstance(v, (tuple, list)) and v and isinstance(v[0], str)]

def _node_layer(node):
    layer = layer_of(node.meta.get('nn_module_stack'))
    return layer_of([str(node.target)]) if layer is None and isinstance(getattr(node, 'target', None), str) else layer

def expert_of(node):
    for text in [str(getattr(node, 'target', '')), *_stack_texts(node)]:
        found = EXPERT_PATH.search(text)
        if found:
            return int(found.group(1))
    return None

def _assign_expert_owners(nodes, expert_to_shard):
    owners = {}
    expert_owned = set()
    for node in nodes:
        expert = expert_of(node)
        if expert is None:
            continue
        if expert not in expert_to_shard:
            raise SplitUnsupported(node.name, f'belongs to expert {expert}, which `expert_to_shard` does not place; an expert with no rank is a default nobody chose')
        owners[node.name] = expert_to_shard[expert]
        expert_owned.add(node.name)
    if not expert_owned:
        raise SplitUnsupported('program', 'declares `expert_to_shard` but the closure names no expert')
    return owners, expert_owned


def _assign_node_owners(nodes, names, owners, operand_to_shard, roles, shard_for):
    if operand_to_shard is not None:
        declared = dict(operand_to_shard)
        missing = sorted(names - set(declared))
        extra = sorted(set(declared) - names)
        if missing:
            raise SplitUnsupported(missing[0], f'has no shard in `operand_to_shard` ({len(missing)} node(s) unnamed); an operand-level map has to cover the closure, because a default here is a card nobody chose')
        if extra:
            raise SplitUnsupported(extra[0], 'is named in `operand_to_shard` but is not in the closure; it describes a tensor the graph does not have')
        return {name: declared[name] for name in names}, set(), []
    layers_seen = set()
    role_placed = []
    for node in nodes:
        if node.name in owners:
            continue
        layer = _node_layer(node)
        if layer is not None:
            layers_seen.add(layer)
            owners[node.name] = shard_for(layer)
            continue
        placed = roles.get(node.name)
        if placed is None:
            placed = next((s for text in _stack_texts(node) for p, s in roles.items() if p in text), None)
        if placed is None:
            raise SplitUnsupported(node.name, f'names no layer and no role covers it (stack: {list(node.meta.get("nn_module_stack") or {})})')
        owners[node.name] = placed
        role_placed.append(node)
    return owners, layers_seen, role_placed


def _validate_role_placement(nodes, names, owners, layers_seen, role_placed, shard_for):
    first_shard = shard_for(min(layers_seen))
    max_layer = max(layers_seen)
    last_shard = shard_for(max_layer)
    downstream = set()
    frontier = [n for n in nodes if _node_layer(n) == max_layer]
    while frontier:
        node = frontier.pop()
        if node.name not in downstream:
            downstream.add(node.name)
            frontier.extend(u for u in node.users if u.name in names)
    for node in role_placed:
        owner = owners[node.name]
        if node.name in downstream:
            if owner != last_shard:
                raise SplitUnsupported(node.name, f'is computed after layer {max_layer} but was assigned shard {owner}; the last stage owns that region ({last_shard})')
            continue
        readers = {owners[u.name] for u in node.users if u.name in owners}
        if not readers:
            raise SplitUnsupported(node.name, f'nothing in the closure reads it, so shard {owner} is a declaration with no graph behind it')
        if readers <= {first_shard} and owner != first_shard:
            raise SplitUnsupported(node.name, f'is read only by shard {first_shard} but was assigned shard {owner}; an operand owned by the stage that does not read it is a declaration, not a split')


def _collect_crossing_edges(nodes, names, owners, expert_owned):
    crossing = set()
    pos = _topological_positions(nodes)
    for node in nodes:
        val = node.meta.get('val')
        if not torch.is_tensor(val):
            continue
        src = owners[node.name]
        for user in node.users:
            if user.op == 'output':
                continue
            dst = owners.get(user.name)
            if dst is None:
                if user.name not in names:
                    continue
                raise SplitUnsupported(user.name, f'consumes {node.name} but has no shard')
            if dst != src:
                if node.name in expert_owned or user.name in expert_owned:
                    kind = 'expert-row'
                elif _reduces(user, owners):
                    kind = 'all-reduce'
                else:
                    kind = 'broadcast'
                crossing.add((node.name, src, dst, kind, tuple(int(d) for d in val.shape), str(val.dtype).replace('torch.', ''), pos[node.name]))
    return tuple(
        {'operand': n, 'from': s, 'to': t, 'kind': k, 'shape': sh, 'dtype': dt, **({'transport': EXPERT_TRANSPORT} if k == 'expert-row' else {})}
        for n, s, t, k, sh, dt, _ in sorted(crossing, key=lambda e: e[6])
    )


def build(program, layers_to_shards=None, roles=None, operand_to_shard=None, expert_to_shard=None):
    if sum(r is not None for r in (layers_to_shards, operand_to_shard, expert_to_shard)) != 1:
        raise SplitUnsupported('build', 'needs exactly one of `layers_to_shards` (a whole-layer split), `operand_to_shard` (a split inside a layer) and `expert_to_shard` (the expert axis); each route places every node it covers, and taking one would silently ignore the others')
    roles = dict(roles or {})
    lookup = layers_to_shards if callable(layers_to_shards) else (layers_to_shards or {}).__getitem__

    def shard_for(layer):
        try:
            return lookup(layer)
        except (KeyError, IndexError):
            raise SplitUnsupported(f'layer {layer}', 'has no shard assigned') from None

    nodes = closure(program)
    names = {n.name for n in nodes}
    owners, expert_owned = _assign_expert_owners(nodes, expert_to_shard) if expert_to_shard is not None else ({}, set())
    owners, layers_seen, role_placed = _assign_node_owners(nodes, names, owners, operand_to_shard, roles, shard_for)
    if layers_seen and hasattr(program, '_input_side'):
        _validate_role_placement(nodes, names, owners, layers_seen, role_placed, shard_for)
    edges = _collect_crossing_edges(nodes, names, owners, expert_owned)
    return ShardMap(shards=tuple(sorted(set(owners.values()))), owner_of=owners, crossing=edges)
