'A schedule split over two cards: every operand gets exactly one owner.'
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402

from infergen.parallel import shard_map
from infergen import planning
from infergen.compiler import program as state_program# noqa: E402

SEED = 13
TOKENS = 10
WIDTH = 8
LAYERS = 4

class Block(torch.nn.Module):
    def __init__(self, width, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.query = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.key = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.value = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)

    def forward(self, x):
        scores = (x @ self.query) @ (x @ self.key).transpose(0, 1) / (WIDTH ** 0.5)
        index = torch.arange(x.shape[0], device=x.device)
        causal = index.unsqueeze(0) <= index.unsqueeze(1)
        masked = torch.where(causal, scores,
                             torch.full((), torch.finfo(x.dtype).min, dtype=x.dtype))
        return x + torch.softmax(masked, -1) @ (x @ self.value)

class FourLayers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [Block(WIDTH, SEED + index) for index in range(LAYERS)])
        self.head = torch.nn.Parameter(torch.randn(WIDTH, WIDTH) / 2.8)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x @ self.head

def capture():
    generator = torch.Generator().manual_seed(SEED)
    tokens = torch.randn(TOKENS, WIDTH, generator=generator, dtype=torch.float64)
    model = FourLayers().to(torch.float64).eval()
    return planning.synthesize_forward(model, tokens.clone(), max_length=TOKENS,
                                          derived_only=True)

def role_only_nodes(program):
    return {node.name for node in shard_map.closure(program)
            if state_program.layer_of(node.meta.get('nn_module_stack')) is None
            and not (isinstance(getattr(node, 'target', None), str)
                     and state_program.layer_of([str(node.target)]) is not None)}

def unlabelled_nodes(program):
    return {node.name for node in shard_map.closure(program)
            if state_program.layer_of(node.meta.get('nn_module_stack')) is None}

def split_roles(program):
    roles = {name: 1 for name in unlabelled_nodes(program)}
    roles[program.region.input_name] = 0
    for name in unlabelled_nodes(program):
        if name.startswith('sym_'):
            roles[name] = 0
    return roles

def split_case(program):
    roles = split_roles(program)
    two = shard_map.build(program, {0: 0, 1: 0, 2: 1, 3: 1}, roles)
    owners = two.owner_of
    both = sorted(set(owners.values()))
    layers = sorted({layer for node in shard_map.closure(program)
                     for layer in [state_program.layer_of(node.meta.get('nn_module_stack'))]
                     if layer is not None})
    covered = set(owners) == {node.name for node in shard_map.closure(program)}
    checks = [
        ('every operand has exactly one owner', covered and set(owners) and True,
         {'operands': len(owners)}),
        ('both shards own work', both == [0, 1],
         {str(shard): len(two.operands_of(shard)) for shard in two.shards}),
        ('all four layers are assigned', layers == [0, 1, 2, 3], {'layers': layers}),
    ]
    got, expected = crossing_matches(program, two)
    checks.append(('the crossing edges are exactly the cut', got == expected,
                   {'crossing': sorted(got), 'expected': sorted(expected)}))
    checks.append(('no collective is claimed', two.communication == 'not implemented',
                   {'communication': two.communication}))
    return two, checks

def missing_layer_case(program):
    roles = {name: 1 for name in unlabelled_nodes(program)}
    try:
        shard_map.build(program, {0: 0, 1: 0, 2: 1}, roles)   # layer 3 missing
    except shard_map.SplitUnsupported as exc:
        return {'check': 'a layer with no shard is refused', 'passed': 'layer 3' in str(exc),
                'detail': str(exc)[:200]}
    return {'check': 'a layer with no shard is refused', 'passed': False,
            'detail': 'the build succeeded with one layer unmapped'}

def unplaced_node_case(program):
    for node in shard_map.closure(program):
        if state_program.layer_of(node.meta.get('nn_module_stack')) is None:
            try:
                shard_map.build(program, {0: 0, 1: 0, 2: 1, 3: 1})   # no roles: refused
            except shard_map.SplitUnsupported as exc:
                named = exc.node == node.name
                return {'check': 'a node with no layer and no role is refused',
                        'passed': named, 'detail': str(exc)[:220]}
            return {'check': 'a node with no layer and no role is refused', 'passed': False,
                    'detail': 'a node outside every layer was placed by a guess'}
    return {'check': 'a node with no layer and no role is refused', 'passed': None,
            'detail': 'this capture has no such node'}

def misassigned_reader_case(program):
    roles = split_roles(program)
    two = shard_map.build(program, {0: 0, 1: 0, 2: 1, 3: 1}, roles)
    placeable = role_only_nodes(program)
    for node in shard_map.closure(program):
        if node.name not in placeable or two.owner_of.get(node.name) != 0:
            continue
        readers = {two.owner_of[user.name] for user in node.users if user.name in two.owner_of}
        if readers and readers <= {0}:
            broken = dict(roles)
            broken[node.name] = 1
            try:
                shard_map.build(program, {0: 0, 1: 0, 2: 1, 3: 1}, broken)
            except shard_map.SplitUnsupported as exc:
                return {'check': 'an operand read only by the first shard is refused on the second',
                        'passed': exc.node == node.name, 'detail': str(exc)[:220]}
            return {'check': 'an operand read only by the first shard is refused on the second',
                    'passed': False,
                    'detail': f'{node.name} was accepted on shard 1 although only shard 0 reads it'}
    return {'check': 'an operand read only by the first shard is refused on the second',
            'passed': None, 'detail': 'this capture has no such operand'}

def misassigned_tail_case(program):
    roles = split_roles(program)
    two = shard_map.build(program, {0: 0, 1: 0, 2: 1, 3: 1}, roles)
    placeable = role_only_nodes(program)
    tail = [node for node in shard_map.closure(program)
            if node.name in placeable and node.name in roles
            and two.owner_of.get(node.name) == 1]
    for node in tail:
        broken = dict(roles)
        broken[node.name] = 0
        try:
            shard_map.build(program, {0: 0, 1: 0, 2: 1, 3: 1}, broken)
        except shard_map.SplitUnsupported as exc:
            return {'check': 'a node computed after the last layer is refused on the first',
                    'passed': exc.node == node.name, 'detail': str(exc)[:220]}
    return {'check': 'a node computed after the last layer is refused on the first',
            'passed': False if tail else None,
            'detail': f'{len(tail)} tail nodes were all accepted on shard 0' if tail
                      else 'this capture has no such node'}

def crossing_matches(program, two):
    owners = two.owner_of
    expected = set()
    for node in shard_map.closure(program):
        if not torch.is_tensor(node.meta.get('val')):
            continue
        for user in node.users:
            if user.op == 'output' or user.name not in owners:
                continue
            if owners[node.name] != owners[user.name]:
                expected.add((node.name, owners[node.name], owners[user.name]))
    got = {(edge['operand'], edge['from'], edge['to']) for edge in two.crossing}
    return got, expected

def real_split_case(checkpoint, shards):
    from pp_layer_owner import real_capture

    program = real_capture(checkpoint, tokens=8)
    layers = sorted({state_program.layer_of(node.meta.get('nn_module_stack'))
                     for node in shard_map.closure(program)
                     if state_program.layer_of(node.meta.get('nn_module_stack')) is not None})
    if len(layers) < shards:
        return {'check': 'real family splits across the shards', 'passed': False,
                'detail': {'layers': layers, 'shards': shards,
                           'why': 'fewer layers than shards'}}
    per = -(-len(layers) // shards)
    layer_to_shard = {layer: min(index // per, shards - 1)
                      for index, layer in enumerate(layers)}

    roles = {}
    for node in shard_map.closure(program):
        if state_program.layer_of(node.meta.get('nn_module_stack')) is not None:
            continue
        if isinstance(getattr(node, 'target', None), str) and \
                state_program.layer_of([str(node.target)]) is not None:
            continue
        roles[node.name] = 0 if program._input_side([node.name]) else shards - 1
    two = shard_map.build(program, layer_to_shard, roles)
    got, expected = crossing_matches(program, two)
    import hubenv
    return {'check': 'real family splits across the shards',
            'passed': got == expected,
            'detail': {'checkpoint': hubenv.checkpoint_label(checkpoint), 'shards': shards,
                       'layers': layers, 'layer_to_shard': layer_to_shard,
                       'operands': len(two.owner_of),
                       'crossing': sorted(got),
                       'expected': sorted(expected),
                       'per_shard': {str(shard): len(two.operands_of(shard))
                                     for shard in two.shards}}}

INTRALAYER_WIDTH = 8

class SplitLayer(torch.nn.Module):

    def __init__(self, width=INTRALAYER_WIDTH, seed=SEED):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        half = width // 2
        self.mix = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.attn_out_0 = torch.nn.Parameter(torch.randn(half, width, generator=generator) / 2.8)
        self.attn_out_1 = torch.nn.Parameter(torch.randn(half, width, generator=generator) / 2.8)
        self.mlp_up = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.mlp_down_0 = torch.nn.Parameter(torch.randn(half, width, generator=generator) / 2.8)
        self.mlp_down_1 = torch.nn.Parameter(torch.randn(half, width, generator=generator) / 2.8)

    def forward(self, x):
        half = x.shape[-1] // 2
        source = torch.tanh(x @ self.mix)
        p0 = source[:, :half] @ self.attn_out_0
        p1 = source[:, half:] @ self.attn_out_1
        attn = p0 + p1
        hidden = x + attn
        inner = torch.tanh(hidden @ self.mlp_up)
        q0 = inner[:, :half] @ self.mlp_down_0
        q1 = inner[:, half:] @ self.mlp_down_1
        mlp = q0 + q1
        return hidden + mlp

def intralayer_program():
    generator = torch.Generator().manual_seed(SEED)
    tokens = torch.randn(TOKENS, INTRALAYER_WIDTH, generator=generator, dtype=torch.float64)
    model = SplitLayer().to(torch.float64).eval()
    return planning.synthesize_forward(model, tokens.clone(), max_length=TOKENS,
                                          derived_only=True)

ATTENTION_REDUCE = 'matmul_2'
MLP_REDUCE = 'matmul_5'
HALF_BROADCASTS = ('slice_2', 'slice_4')

def _reaches(program, start, target):
    if start == target:
        return True
    frontier, seen = [start], set()
    while frontier:
        name = frontier.pop()
        if name in seen:
            continue
        seen.add(name)
        node = next((n for n in shard_map.closure(program) if n.name == name), None)
        if node is None:
            continue
        for user in node.users:
            if user.name == target:
                return True
            frontier.append(user.name)
    return False

def intralayer_case(program, swap=False, reverse_plan=False):
    by_name = {node.name: node for node in shard_map.closure(program)}
    names = sorted(by_name)
    remote = {ATTENTION_REDUCE, MLP_REDUCE, 'p_attn_out_1', 'p_mlp_down_1'}
    owner = {name: (1 if name in remote else 0) for name in names}
    if swap:
        owner[MLP_REDUCE] = 0            # the partial lands where its consumer is: no reduce
        owner['p_attn_out_0'] = 1        # a half on the wrong card: a crossing nobody reads
    two = shard_map.build(program, operand_to_shard=owner)
    crossing = sorted(edge['operand'] for edge in two.crossing)
    expected = sorted({ATTENTION_REDUCE, MLP_REDUCE, *HALF_BROADCASTS})
    missing = sorted(set(expected) - set(crossing))
    extra = sorted(set(crossing) - set(expected))

    collectives = list(two.collectives)
    if reverse_plan:
        collectives.reverse()
    shape_problems = []
    for entry in collectives:
        node = by_name.get(entry['operand'])
        value = None if node is None else node.meta.get('val')
        if value is None:
            shape_problems.append(f"{entry['operand']}: no captured value to size it")
            continue
        if tuple(int(d) for d in value.shape) != entry['shape']:
            shape_problems.append(f"{entry['operand']}: plan says {entry['shape']}, the "
                                  f"node carries {tuple(value.shape)}")
        want = str(value.dtype).replace('torch.', '')
        if want != entry['dtype']:
            shape_problems.append(f"{entry['operand']}: plan says {entry['dtype']!r}, the "
                                  f"node carries {want!r}")

    attn_node = by_name.get(ATTENTION_REDUCE)
    attn_consumers = [u.name for u in attn_node.users if u.name in by_name] if attn_node is not None else []
    attn_consumer = attn_consumers[0] if attn_consumers else None
    order_ok = False
    order_detail = {}
    if attn_consumer is not None and MLP_REDUCE in by_name:
        attn_first = _reaches(program, attn_consumer, MLP_REDUCE)
        rev_reaches = _reaches(program, MLP_REDUCE, attn_consumer)
        order = [entry['operand'] for entry in collectives]
        order_ok = (attn_first and not rev_reaches and order[:2] == [ATTENTION_REDUCE, MLP_REDUCE])
        order_detail = {'attention_consumer': attn_consumer,
                        'attention_consumer_reaches_mlp_reduce': attn_first,
                        'reverse_reaches': rev_reaches,
                        'plan_order': order,
                        'expected_order': [ATTENTION_REDUCE, MLP_REDUCE]}
        if not order_ok:
            misplaced = [entry['operand'] for position, entry in enumerate(collectives)
                         if position < 2 and entry['operand'] != [ATTENTION_REDUCE, MLP_REDUCE][position]]
            order_detail['misplaced'] = misplaced
    checks = [
        ('every operand has exactly one owner',
         set(two.owner_of) == set(names), {'operands': len(two.owner_of)}),
        ('both shards own operands',
         list(two.shards) == [0, 1],
         {str(shard): len(two.operands_of(shard)) for shard in two.shards}),
        ('the crossing is the two reduce sites and the two half broadcasts, by name',
         not missing and not extra,
         {'crossing': crossing, 'expected': expected, 'missing': missing, 'extra': extra}),
        ("the plan's all-reduce carry the tensor each one would move",
         not shape_problems and len(collectives) == 2,
         {'collectives': collectives, 'problems': shape_problems}),
        ("the two all-reduce are ordered by the graph, not by name",
         order_ok, order_detail),
        ("the plan text names both all-reduce operands",
         ATTENTION_REDUCE in two.plan_text() and MLP_REDUCE in two.plan_text(),
         {'communication': two.plan_text()}),
    ]
    return two, checks

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default=str(HERE / 'tp-shard-map.json'))
    parser.add_argument('--real', default=None,
                        help='a published checkpoint to split (e.g. openai-community/gpt2)')
    parser.add_argument('--shards', type=int, default=2)
    parser.add_argument('--mutate', default=None, choices=[None, 'drop-remote', 'reverse-plan'],
                        help='the defect the intra-layer cell exists to catch, applied on purpose')
    parser.add_argument('--intralayer', action='store_true',
                        help='split inside one layer (column + row parallel) and read the '
                             'crossing as the all-reduce sites')
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.intralayer:
        program = intralayer_program()
        two, checks = intralayer_case(program,
                                      reverse_plan=args.mutate == 'reverse-plan')
        _, swapped = intralayer_case(program, swap=True)
        checks = [{'check': name, 'passed': passed, 'detail': detail}
                  for name, passed, detail in checks]
        swapped = [{'check': name, 'passed': passed, 'detail': detail}
                   for name, passed, detail in swapped]
        by_name = {check['check']: check for check in swapped}
        crossing_check = by_name['the crossing is the two reduce sites and the two half '
                                 'broadcasts, by name']
        bites = (not crossing_check['passed']
                 and bool(crossing_check['detail']['missing'])
                 and bool(crossing_check['detail']['extra']))
        _, reversed_checks = intralayer_case(program, reverse_plan=True)
        plan_check = next(check for check in reversed_checks
                          if check[0].startswith('the two all-reduce are ordered'))
        order_bites = (not plan_check[1]
                       and bool(plan_check[2].get('misplaced')))
        bites = bites and order_bites
        failures = [check for check in checks if not check['passed']]
        record = {
            'checks_passed': len(checks) - len(failures), 'check_count': len(checks),
            'shards': list(two.shards), 'operands': len(two.owner_of),
            'crossing': [dict(edge) for edge in two.crossing],
            'collectives': [dict(entry) for entry in two.collectives],
            'broadcast_plan': [dict(entry) for entry in two.broadcasts],
            'communication': two.plan_text(),
            'reduce_sites': [ATTENTION_REDUCE, MLP_REDUCE],
            'broadcasts': list(HALF_BROADCASTS),
            'checks': checks,
            'mutation': {'how': 'two defects, each applied on its own: (a) the MLP half '
                                'moved to the card that consumes it (a reduce that no longer '
                                'exists) and an attention half moved to the other card (a '
                                'crossing nothing reads); (b) the ownership is right and the '
                                'plan lists the two reductions in the wrong order',
                         'bites': bites,
                         'crossing_bites': not crossing_check['passed'],
                         'order_bites': order_bites,
                         'order_misplaced': plan_check[2].get('misplaced'),
                         'checks': swapped},
            'scope': ('operand -> shard inside one layer: column-parallel halves and '
                      'row-parallel partials; the crossing names the two all-reduce sites, '
                      'no collective is written'),
        }
        Path(args.output).write_text(
            json.dumps(record, indent=1) + '\n')
        print(json.dumps({'checks_passed': record['checks_passed'],
                          'check_count': record['check_count'],
                          'crossing': [edge['operand'] for edge in two.crossing],
                          'mutation_bites': bites,
                          'failures': [c['check'] for c in failures]}))
        return 0 if not failures and bites else 1
    if args.real:
        import hubenv
        check = real_split_case(args.real, args.shards)
        record = {'checkpoint': hubenv.checkpoint_label(args.real), 'passed': 1 if check['passed'] else 0,
                  'case_count': 1, **check['detail']}
        out = Path(args.output).with_name('tp-shard-map-real.json')
        out.write_text(json.dumps(record, indent=1) + "\n")
        print(json.dumps(check['detail'], indent=1))
        return 0 if check['passed'] else 1
    program = capture()
    two, checks = split_case(program)
    checks = ([{'check': name, 'passed': passed, 'detail': detail}
               for name, passed, detail in checks]
              + [missing_layer_case(program), unplaced_node_case(program),
                 misassigned_reader_case(program), misassigned_tail_case(program)])
    failures = [check for check in checks if not check['passed']]
    record = {
        'checks_passed': len(checks) - len(failures), 'check_count': len(checks),
        'shards': list(two.shards),
        'operands': len(two.owner_of),
        'crossing': [dict(edge) for edge in two.crossing],
        'communication': two.communication,
        'checks': checks,
        'scope': ('operand -> shard only; no collective, no all-reduce, no sharded weight'),
    }
    Path(args.output).write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({'checks_passed': record['checks_passed'],
                      'check_count': record['check_count'],
                      'operands': record['operands'], 'crossing': len(record['crossing']),
                      'failures': [c['check'] for c in failures]}))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
