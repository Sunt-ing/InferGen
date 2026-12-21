'Verify independent per-sequence addressing when a block pool is shared across a ragged batch.'
import argparse
import json
import sys
from pathlib import Path

import torch

import numeric  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from infergen.runtime import paged as paged_state
from infergen.runtime import paged as batch_paging
from infergen import planning# noqa: E402
from plan_vs_manual import CASES  # noqa: E402

T = 96
CAPTURE = 9
BLOCK_ROWS = 16
ADDRESSING = (5, 19, 13)
SHAPE_GROUPS = {
    2: ((1, 3), (2, 2)),
    3: ((1, 2, 3), (2, 2, 2)),
}
SHAPE_BLOCK_ROWS = 2
EXTERNAL_BASE = 50

CASES_BY_NAME = {case[0]: case for case in CASES}
EXTERNAL_CASE = 'gpt2_kv'
CASE_NAMES = ('window_truncated', 'gpt2_kv')

def _within(left, right, episodes=1):
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    if not left.is_floating_point():
        return bool((left == right).all())
    scale = max(float(left.abs().max()) if left.numel() else 1.0, 1.0)
    bounds = numeric.bound(left.dtype, episodes, scale=scale)
    return numeric.compare(left, right, bounds['max_abs'], bounds['max_rel'])['ok']

def _changed(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        return True
    return bool((left != right).any())

def tokens(d):
    dtype = torch.float64
    return ((torch.linspace(.05, .95, T * d, dtype=dtype).reshape(T, d) - .5) * 1.4)

def sequence(factory, d, steps, x=None, seed=29, *, max_length=T):
    torch.manual_seed(seed)
    model = factory().to(torch.float64).eval()
    if x is None:
        x = tokens(d)
    program = planning.synthesize_forward(model, x[:CAPTURE].clone(),
                                             max_length=max_length, derived_only=True)
    with torch.no_grad():
        for step in range(steps):
            program.append(x[CAPTURE + step:CAPTURE + step + 1].contiguous(),
                           allow_unverified_numerics=True)
    return program

def members(factory, d):
    x = tokens(d)
    return {f's{index}': sequence(factory, d, steps, x)
            for index, steps in enumerate((13, 19))}

def query_start_loc_problems(batch):
    lengths = list(batch['seq_lens'])
    expected = [0]
    for length in lengths:
        expected.append(expected[-1] + length)
    found = []
    if list(batch['query_start_loc']) != expected:
        found.append(f'query_start_loc {batch["query_start_loc"]} is not the prefix '
                     f'sums of the lengths {lengths}, which is {expected}')
    return found

def bank_rows(program, operand):
    return torch.movedim(program.bank[operand], program.bank_axes[operand], 0)

def pool_shapes(pools):
    return {operand: list(pool.shape) for operand, pool in pools.items()}

def committed_shapes(batch):
    shapes = {}
    for seq in batch['sequences']:
        for entry in batch['tables'][seq]['operands']:
            operand = entry['operand']
            blocks, row_shape = shapes.get(operand, (0, tuple(entry['row_shape'])))
            shapes[operand] = (blocks + entry['blocks'], row_shape)
    return {operand: [blocks, batch['block_rows'], *row_shape]
            for operand, (blocks, row_shape) in shapes.items()}

def _check_batch_disjoint_and_coverage(name, batch):
    seen, collisions, disjoint = {}, [], True
    for seq in batch['sequences']:
        for entry in batch['tables'][seq]['operands']:
            for slot in entry['slots']:
                key = (entry['operand'], slot)
                if key in seen:
                    collisions.append({'operand': entry['operand'], 'slot': slot,
                                       'sequences': [seen[key], seq]})
                    disjoint = False
                seen[key] = seq
    pools = batch_paging.allocate_batch(batch)
    coverage, covers = {}, True
    for operand, blocks in batch['operand_blocks'].items():
        highest = max(slot for (op, slot) in seen if op == operand)
        coverage[operand] = {'declared_blocks': blocks,
                             'pool_blocks': int(pools[operand].shape[0]),
                             'highest_slot': highest}
        if int(pools[operand].shape[0]) != blocks or highest >= blocks:
            covers = False
    live, live_detail, live_ok = 0, {}, True
    for seq in batch['sequences']:
        for entry in batch['tables'][seq]['operands']:
            needed = max(1, -(-entry['rows'] // batch['block_rows']))
            listed = len(entry['slots'])
            contiguous = entry['slots'] == list(range(entry['block_base'],
                                                      entry['block_base'] + listed))
            rows_read = listed * batch['block_rows']
            live_detail[f'{seq}:{entry["operand"]}'] = {
                'rows': entry['rows'], 'blocks_needed': needed, 'slots_listed': listed,
                'rows_read': rows_read, 'capacity_blocks': entry['blocks_at_capacity'],
                'contiguous_from_base': contiguous}
            live += rows_read - entry['rows']
            if listed != needed or not contiguous:
                live_ok = False
    checks = [
        {'check': f'{name}:batch_disjoint_blocks', 'passed': disjoint,
         'detail': {'operand_blocks': dict(batch['operand_blocks']),
                    'listed_blocks': len(seen), 'collisions': collisions[:8]}},
        {'check': f'{name}:batch_pool_covers_block_ids', 'passed': covers,
         'detail': coverage},
        {'check': f'{name}:batch_slots_cover_live_rows', 'passed': live_ok,
         'detail': {'slack_rows': live, 'operands': live_detail}},
    ]
    return pools, checks


def _check_batch_shapes(name, batch_for):
    shape_detail, shape_ok, control_fired = {}, True, False
    for count, group in SHAPE_GROUPS.items():
        runs, from_committed = [], []
        for distribution in group:
            shape_batch, _ = batch_for(distribution, SHAPE_BLOCK_ROWS)
            shape = pool_shapes(batch_paging.allocate_batch(shape_batch))
            committed = committed_shapes(shape_batch)
            from_committed.append(committed)
            runs.append({'distribution': list(distribution),
                         'seq_lens': list(shape_batch['seq_lens']),
                         'query_start_loc': list(shape_batch['query_start_loc']),
                         'shape': shape, 'shape_if_sized_from_committed': committed})
        if any(run['shape'] != runs[0]['shape'] for run in runs):
            shape_ok = False
        if any(committed != from_committed[0] for committed in from_committed[1:]):
            control_fired = True
        shape_detail[str(count)] = {'runs': runs}
    shape_detail['block_rows'] = SHAPE_BLOCK_ROWS
    return {'check': f'{name}:batch_pool_shape_from_capacity',
            'passed': shape_ok and control_fired,
            'detail': shape_detail}


def _check_batch_round_trip(name, batch, seqs, pools):
    batch_paging.scatter_batch(seqs, batch, pools)
    read_back = batch_paging.gather_batch(seqs, batch, pools)
    exact, per_operand = True, {}
    for seq in batch['sequences']:
        for operand, rows in read_back[seq].items():
            expected = bank_rows(seqs[seq], operand)
            got = torch.movedim(rows, seqs[seq].bank_axes[operand], 0)
            same = _within(got, expected)
            per_operand[f'{seq}:{operand}'] = {'equal': same, 'rows': int(got.shape[0]),
                                               'bytes': int(got.numel() * got.element_size())}
            exact = exact and same
    undercounted = dict(batch, query_start_loc=list(batch['query_start_loc']))
    undercounted['query_start_loc'][-1] -= 1
    silent = True
    for seq in batch['sequences']:
        for operand, rows in batch_paging.gather_batch(
                seqs, undercounted, pools)[seq].items():
            silent = silent and not _changed(
                torch.movedim(rows, seqs[seq].bank_axes[operand], 0),
                bank_rows(seqs[seq], operand))
    gate = not query_start_loc_problems(batch) and bool(
        query_start_loc_problems(undercounted))
    names = list(batch['sequences'])
    differ, compared, differ_detail = True, False, {}
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            for operand in seqs[names[left]].bank:
                a = bank_rows(seqs[names[left]], operand)
                b = bank_rows(seqs[names[right]], operand)
                key = f'{names[left]}:{names[right]}:{operand}'
                if a.shape != b.shape:
                    differ_detail[key] = {'comparable': False,
                                          'shapes': [list(a.shape), list(b.shape)]}
                    continue
                same = not _changed(a, b)
                differ_detail[key] = {'comparable': True, 'equal': same}
                compared = compared or not same
                differ = differ and not same
    return [
        {'check': f'{name}:batch_round_trip', 'passed': exact, 'detail': per_operand},
        {'check': f'{name}:batch_query_start_loc_prefix_sums', 'passed': gate,
         'detail': {'query_start_loc': list(batch['query_start_loc']),
                    'seq_lens': list(batch['seq_lens']),
                    'undercounted': undercounted['query_start_loc'],
                    'control_fired': bool(query_start_loc_problems(undercounted)),
                    'silent_elsewhere': silent}},
        {'check': f'{name}:batch_sequences_differ',
         'passed': differ and compared,
         'detail': {'compared_differing_pair': compared, **differ_detail}},
    ]


def _check_naive_pool_collision(name, batch, seqs):
    per_sequence = {seq: paged_state.block_table(seqs[seq], BLOCK_ROWS)
                    for seq in batch['sequences']}
    naive = {}
    for seq, table in per_sequence.items():
        for entry in table['operands']:
            blocks = naive.get(entry['operand'], (0,))[0]
            naive[entry['operand']] = (blocks + entry['blocks'], entry)
    naive_pools = {operand: torch.zeros((blocks, BLOCK_ROWS) + tuple(entry['row_shape']),
                                        dtype=entry['dtype'], device=entry['device'])
                   for operand, (blocks, entry) in naive.items()}
    before = {seq: {operand: bank_rows(seqs[seq], operand).clone()
                    for operand in seqs[seq].bank}
              for seq in batch['sequences']}
    for seq, table in per_sequence.items():
        paged_state.scatter(seqs[seq], table, naive_pools)
    overwritten, naive_detail = False, {}
    for seq, table in per_sequence.items():
        rows = {}
        for entry in table['operands']:
            got = paged_state.gather(table, entry, naive_pools)
            got = torch.movedim(got, entry['axis'], 0)
            rows[entry['operand']] = _changed(got, before[seq][entry['operand']])
            overwritten = overwritten or rows[entry['operand']]
        naive_detail[seq] = rows
    return {'check': f'{name}:batch_naive_pool_collides', 'passed': overwritten,
            'detail': naive_detail}


def describe_case(name, factory, d):
    x = tokens(d)
    lengths = sorted(set(ADDRESSING).union(
        *(set(entry) for group in SHAPE_GROUPS.values() for entry in group)))
    programs = {length: sequence(factory, d, length, x) for length in lengths}

    def batch_for(distribution, block_rows):
        seqs = {f's{i}': programs[length] for i, length in enumerate(distribution)}
        return batch_paging.batch_block_table(seqs, block_rows), seqs

    batch, seqs = batch_for(ADDRESSING, BLOCK_ROWS)
    pools, checks = _check_batch_disjoint_and_coverage(name, batch)
    checks.append(_check_batch_shapes(name, batch_for))
    checks.extend(_check_batch_round_trip(name, batch, seqs, pools))
    checks.append(_check_naive_pool_collision(name, batch, seqs))
    return {'case': name, 'block_rows': BLOCK_ROWS,
            'shape_block_rows': SHAPE_BLOCK_ROWS, 'checks': checks}

def external_ids(whole):
    shared = 's1'
    alone = {shared: whole[shared]}
    owner = {name: {operand: EXTERNAL_BASE + 10 * index + offset
                    for offset, operand in enumerate(program.bank)}
             for index, (name, program) in enumerate(whole.items())}

    def batch(present, *, external):
        return batch_paging.batch_block_table(
            {name: whole[name] for name in present}, BLOCK_ROWS,
            blocks={name: dict(owner[name]) for name in present} if external else None)

    fixed, problems = {}, []
    for label, present in (('alone', [shared]), ('whole_batch', list(whole))):
        try:
            held = batch(present, external=True)['tables'][shared]['operands']
        except ValueError as exc:
            problems.append(f'{label}: {exc}')
            continue
        fixed[label] = {entry['operand']: {'slots': entry['slots'],
                                           'block_base': entry['block_base'],
                                           'rows': entry['rows'],
                                           'capacity_rows': entry['capacity_rows']}
                        for entry in held}
    stable = not problems and all(
        fixed['alone'][operand]['slots'] == fixed['whole_batch'][operand]['slots']
        and fixed['alone'][operand]['block_base'] == fixed['whole_batch'][operand]['block_base']
        for operand in fixed['alone'])
    handed_in = not problems and all(
        fixed['whole_batch'][operand]['slots']
        == list(range(owner[shared][operand],
                      owner[shared][operand] + len(fixed['whole_batch'][operand]['slots'])))
        for operand in fixed['whole_batch'])
    derived = {label: {entry['operand']: entry['slots']
                       for entry in batch(present, external=False)['tables'][shared]['operands']}
               for label, present in (('alone', [shared]), ('whole_batch', list(whole)))}
    derived_moved = any(derived['alone'][operand] != derived['whole_batch'][operand]
                        for operand in derived['alone'])
    external_batch = batch(list(whole), external=True)
    pools = batch_paging.allocate_batch(external_batch)
    batch_paging.scatter_batch(whole, external_batch, pools)
    read_back = batch_paging.gather_batch(whole, external_batch, pools)
    exact, per_operand = True, {}
    for name in whole:
        for operand, rows in read_back[name].items():
            same = _within(torch.movedim(rows, whole[name].bank_axes[operand], 0),
                               bank_rows(whole[name], operand))
            per_operand[f'{name}:{operand}'] = {'equal': same,
                                                'rows': int(rows.shape[whole[name].bank_axes[operand]])}
            exact = exact and same
    declared = dict(external_batch['operand_blocks'])
    reached = {operand: max((max(entry['slots']) + 1)
                            for name in whole
                            for entry in external_batch['tables'][name]['operands']
                            if entry['operand'] == operand)
               for operand in declared}
    covers = exact and all(declared[operand] >= reached[operand] for operand in declared)
    derived_blocks = batch_paging.batch_block_table(whole, BLOCK_ROWS)['operand_blocks']
    shortfall = {operand: reached[operand] - derived_blocks[operand]
                 for operand in declared}
    return {'check': 'external_ids_survive_membership',
            'passed': stable and handed_in and derived_moved and covers,
            'detail': {'case': 'gpt2_kv', 'external_base': EXTERNAL_BASE,
                       'stable_across_membership': stable, 'ids_reached_table': handed_in,
                       'derived_layout_moved': derived_moved,
                       'external_round_trip': exact, 'pool_covers_ids': covers,
                       'owner': {name: dict(ids) for name, ids in owner.items()},
                       'errors': problems, 'fixed': fixed, 'derived': derived,
                       'operand_blocks': declared, 'blocks_reached': reached,
                       'derived_blocks': derived_blocks, 'derived_shortfall': shortfall,
                       'per_operand_round_trip': per_operand}}

def external_lists(whole):
    table = batch_paging.batch_block_table(whole, BLOCK_ROWS)['tables']
    two_block = next((name for name in whole
                      if any(entry['blocks'] > 1 for entry in table[name]['operands'])), None)
    if two_block is None:
        return {'check': 'external_lists_keep_order', 'passed': False,
                'detail': {'case': EXTERNAL_CASE,
                           'reason': 'no operand spans two blocks at this width'}}
    wide = next(entry['operand'] for entry in table[two_block]['operands']
                if entry['blocks'] > 1)
    given = [EXTERNAL_BASE + 11, EXTERNAL_BASE + 3]
    ids = {name: {entry['operand']: (list(given)
                                     if name == two_block and entry['operand'] == wide
                                     else EXTERNAL_BASE + 10 * index + offset)
                  for offset, entry in enumerate(table[name]['operands'])}
           for index, name in enumerate(whole)}
    batch = batch_paging.batch_block_table(whole, BLOCK_ROWS, blocks=ids)
    slots = {entry['operand']: entry['slots']
             for entry in batch['tables'][two_block]['operands']}
    kept = slots.get(wide) == given
    pools = batch_paging.allocate_batch(batch)
    batch_paging.scatter_batch(whole, batch, pools)
    rows = bank_rows(whole[two_block], wide)
    block_rows = batch['block_rows']
    first, second = given
    placed = (_within(pools[wide][first][:block_rows], rows[:block_rows])
              and _within(pools[wide][second][:rows.shape[0] - block_rows],
                              rows[block_rows:]))
    single = EXTERNAL_BASE + 21
    as_list = batch_paging.batch_block_table(
        {'only': whole[two_block]}, BLOCK_ROWS,
        blocks={'only': {entry['operand']: [single + offset for offset in range(entry['blocks'])]
                         for entry in table[two_block]['operands']}})
    as_id = batch_paging.batch_block_table(
        {'only': whole[two_block]}, BLOCK_ROWS,
        blocks={'only': {entry['operand']: single for entry in table[two_block]['operands']}})
    same = ({entry['operand']: entry['slots'] for entry in as_list['tables']['only']['operands']}
            == {entry['operand']: entry['slots'] for entry in as_id['tables']['only']['operands']})
    return {'check': 'external_lists_keep_order',
            'passed': kept and placed and same,
            'detail': {'case': EXTERNAL_CASE, 'sequence': two_block, 'operand': wide,
                       'given': given, 'slots': slots.get(wide),
                       'order_kept': kept, 'rows_at_given_ids': placed,
                       'list_equals_first_id': same,
                       'block_rows': block_rows, 'rows': int(rows.shape[0]),
                       'operand_blocks': dict(batch['operand_blocks'])}}

def programs_refusals(whole, factory, d):
    narrow = sequence(factory, d, 13, max_length=T // 2)
    other = CASES_BY_NAME['mamba_recurrence'][:3]
    distinct = sequence(other[1], other[2], 13)

    def attempt(members):
        try:
            batch_paging.batch_block_table(members, BLOCK_ROWS)
        except Exception as exc:  # noqa: BLE001 - the type is the assertion
            return type(exc).__name__, str(exc)
        return None, None

    long_program = whole['s1']
    refused = (
        ('empty_batch', {}, 'at least one sequence'),
        ('length_domains', {'a': long_program, 'b': narrow},
         'captured with different length domains'),
        ('bank_slots', {'a': distinct, 'b': long_program},
         'expose different bank slots'),
    )
    checks = []
    for label, members_arg, marker in refused:
        kind, message = attempt(members_arg)
        checks.append({'check': f'programs_refusals:{label}',
                       'passed': kind == 'ValueError' and marker in message,
                       'detail': {'expected_marker': marker, 'exception': kind,
                                  'message': message,
                                  'max_lengths': [getattr(program, 'max_length', None)
                                                  for program in members_arg.values()],
                                  'operands': [sorted(getattr(program, 'bank', {}) or {})
                                               for program in members_arg.values()]}})
    return checks

def external_refusals(whole):
    plan = batch_paging.batch_block_table(whole, BLOCK_ROWS)['tables']
    starts = {name: {entry['operand']: EXTERNAL_BASE + 10 * index + offset
                     for offset, entry in enumerate(plan[name]['operands'])}
              for index, name in enumerate(whole)}
    widths = {name: {entry['operand']: entry['blocks']
                     for entry in plan[name]['operands']} for name in whole}
    wide = next((name for name in whole
                 if any(blocks > 1 for blocks in widths[name].values())), None)
    narrow = next((name for name in whole if name != wide), None)
    widest = (next((operand for operand, blocks in widths[wide].items() if blocks > 1), None)
              if wide else None)
    common = (next((operand for operand in widths[wide]
                    if widths[narrow].get(operand) == widths[wide][operand]), None)
              if wide and narrow else None)
    if not wide or widest is None or common is None:
        return [{'check': f'external_refusals:{label}', 'passed': False,
                 'detail': {'case': EXTERNAL_CASE, 'widths': widths,
                            'reason': 'case cannot build the malformed inputs'}}
                for label in ('sequence_set', 'unknown_operand', 'missing_operand',
                              'block_count', 'repeated_id', 'negative_id', 'shared_block')]

    def attempt(mutate):
        ids = {name: dict(start) for name, start in starts.items()}
        mutate(ids)
        try:
            batch_paging.batch_block_table(whole, BLOCK_ROWS, blocks=ids)
        except Exception as exc:  # noqa: BLE001 - the type is the assertion
            return type(exc).__name__, str(exc)
        return None, None

    def drop_sequence(ids):
        del ids[wide]

    def drop_operand(ids):
        del ids[wide][widest]

    def extra_operand(ids):
        ids[wide]['not_an_operand'] = EXTERNAL_BASE

    def short_count(ids):
        ids[wide][widest] = [starts[wide][widest]]

    def repeated(ids):
        ids[wide][widest] = [starts[wide][widest]] * widths[wide][widest]

    def negative(ids):
        ids[wide][widest] = -1

    def shared(ids):
        ids[wide][common] = starts[narrow][common]

    refused = (
        ('sequence_set', drop_sequence, 'the batch is'),
        ('unknown_operand', extra_operand, 'named operands the table does not have'),
        ('missing_operand', drop_operand, 'no block ids given for operand'),
        ('block_count', short_count, 'of rows'),
        ('repeated_id', repeated, 'repeats a block id'),
        ('negative_id', negative, 'negative block id'),
        ('shared_block', shared, 'is claimed by both'),
    )
    checks = []
    for label, mutate, marker in refused:
        kind, message = attempt(mutate)
        checks.append({'check': f'external_refusals:{label}',
                       'passed': kind == 'ValueError' and marker in message,
                       'detail': {'case': EXTERNAL_CASE, 'wide': wide, 'narrow': narrow,
                                  'widest_operand': widest, 'common_operand': common,
                                  'expected_marker': marker, 'exception': kind,
                                  'message': message}})
    return checks

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'paged-batch.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = []
    for name in CASE_NAMES:
        _, factory, d = CASES_BY_NAME[name][:3]
        cases.append(describe_case(name, factory, d))
    _, factory, d = CASES_BY_NAME[EXTERNAL_CASE][:3]
    whole = members(factory, d)
    suite = external_ids(whole)
    lists = external_lists(whole)
    programs_refused = programs_refusals(whole, factory, d)
    refusals = external_refusals(whole)
    checks = ([check for case in cases for check in case['checks']]
              + [suite, lists] + refusals + programs_refused)
    failures = [check for check in checks if not check['passed']]
    record = {'capture': CAPTURE, 'block_rows': BLOCK_ROWS,
              'addressing': list(ADDRESSING),
              'shape_groups': {str(count): [list(entry) for entry in group]
                               for count, group in SHAPE_GROUPS.items()},
              'case_count': len(cases),
              'passed': sum(1 for case in cases
                            if all(check['passed'] for check in case['checks'])),
              'check_count': len(checks), 'checks_passed': len(checks) - len(failures),
              'suite_checks': [suite], 'list_checks': [lists],
              'refusal_checks': refusals, 'programs_refusal_checks': programs_refused,
              'cases': cases,
              'failures': [check['check'] for check in failures]}
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    for case in cases:
        print(f'{case["case"]:20s} block_rows={case["block_rows"]} '
              f'shape_block_rows={case["shape_block_rows"]} '
              f'checks={len(case["checks"])} '
              f'passed={sum(1 for check in case["checks"] if check["passed"])}')
    print(f'{suite["check"]:20s} block_rows={BLOCK_ROWS} passed={int(suite["passed"])} '
          f'case={suite["detail"]["case"]}')
    print(f'{"external_refusals":20s} block_rows={BLOCK_ROWS} '
          f'passed={sum(1 for check in refusals if check["passed"])}/{len(refusals)}')
    for check in [lists] + programs_refused:
        print(f'{check["check"]:32s} passed={int(check["passed"])}')
    print(f'{"programs_refusals":20s} '
          f'passed={sum(1 for check in programs_refused if check["passed"])}'
          f'/{len(programs_refused)}')
    print(json.dumps({'passed': record['passed'], 'case_count': record['case_count'],
                      'checks_passed': record['checks_passed'],
                      'check_count': record['check_count'],
                      'failures': record['failures']}, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
