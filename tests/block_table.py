'Verify one-to-one correspondence between block-table addresses and retained states.'
import argparse
import json
import sys
from pathlib import Path

import torch

import numeric  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from infergen.compiler.analysis import cache_plan
from infergen.runtime import paged as paged_state
from infergen import planning# noqa: E402
from plan_vs_manual import CASES  # noqa: E402

T = 96
CAPTURE = 9
COMMITTED = 32
RING_COMMITTED = 40
RING_PARTIAL = 2
BLOCK_ROWS = (32, 16, 8)

def tokens(d):
    dtype = torch.float64
    return ((torch.linspace(.05, .95, T * d, dtype=dtype).reshape(T, d) - .5) * 1.4)

def trajectory(factory, d, lengths):
    torch.manual_seed(29)
    model = factory().to(torch.float64).eval()
    x = tokens(d)
    program = planning.synthesize_forward(model, x[:CAPTURE].clone(), max_length=T,
                                             derived_only=True)
    wanted = set(lengths)
    snaps = {0: program.snapshot()} if 0 in wanted else {}
    with torch.no_grad():
        for position in range(max(wanted)):
            program.append(x[position:position + 1].contiguous(),
                           allow_unverified_numerics=True)
            if position + 1 in wanted:
                snaps[position + 1] = program.snapshot()
    return program, snaps, x

def at(program, snaps, length):
    program.restore(snaps[length])
    return program

def swapped_bank(program):
    bank = {}
    for name, value in program.bank.items():
        axis = 0 if value.dim() == 1 else 1
        bank[name] = torch.flip(value, [axis]) if value.dim() else value
    return bank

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

def read_through(pool, table, bank):
    exact = True
    for entry in table['operands']:
        name = entry['operand']
        stacked = torch.cat([pool.pools[name][slot] for slot in entry['slots']], dim=0)
        got = torch.movedim(stacked.narrow(0, 0, entry['rows']), 0, entry['axis'])
        exact = exact and _within(got, bank[name])
    return exact

class _BankView:

    def __init__(self, bank):
        self.bank = bank

def _deep(table):
    return {entry['operand']: 2 * entry['blocks_at_capacity']
            for entry in table['operands']}

def pool_checks(name, program, table):
    checks = []
    if not table['operands']:
        empty = paged_state.BlockAllocator(table)
        detail = empty.snapshot()
        try:
            empty.acquire('first', table)
        except Exception as exc:  # noqa: BLE001 - the exception type is the assertion
            kind, message = type(exc).__name__, str(exc)
        else:
            kind, message = None, 'an empty pool served a request'
        served_nothing = kind is None and empty.page_table('first') == {}
        checks.append({'check': f'{name}:pool_disjoint_addressing',
                       'passed': served_nothing and detail['capacity'] == {}
                       and detail['pages'] == {},
                       'detail': {'capacity': detail['capacity'],
                                  'page_table': empty.page_table('first'),
                                  'exception': kind, 'message': message}})
        return checks
    bank, other = program.bank, swapped_bank(program)
    pool = paged_state.BlockAllocator(table, _deep(table))

    first = pool.acquire('first', table)
    second = pool.acquire('second', table)
    overlaps = {left['operand']: sorted(set(left['slots']) & set(right['slots']))
                for left, right in zip(first['operands'], second['operands'])}
    paged_state.scatter(program, first, pool.pools)
    paged_state.scatter(_BankView(other), second, pool.pools)
    own_first = read_through(pool, first, bank)
    own_second = read_through(pool, second, other)
    first_intact = read_through(pool, first, bank)
    checks.append({'check': f'{name}:pool_disjoint_addressing',
                   'passed': own_first and own_second and first_intact
                   and not any(overlaps.values()),
                   'detail': {'overlaps': overlaps, 'first': own_first,
                              'second': own_second, 'first_after_second': first_intact,
                              'capacity': pool.snapshot()['capacity']}})

    forked = {entry['operand']: entry['slots'][:1] for entry in first['operands']}
    pool.share('fork', forked)
    shared = {entry['operand']: pool.refcount(entry['operand'], entry['slots'][0])
              for entry in first['operands']}
    pool.reclaim('first')
    survivor = {entry['operand']: pool.refcount(entry['operand'], entry['slots'][0])
                for entry in first['operands']}
    free = pool.snapshot()['free']
    still_held = all(forked[entry['operand']][0] not in free[entry['operand']]
                     for entry in first['operands'])
    depth = table['block_rows']
    reads = all(_within(
        pool.pools[entry['operand']][forked[entry['operand']][0]][:min(depth, entry['rows'])],
        torch.movedim(bank[entry['operand']], entry['axis'], 0)[:min(depth, entry['rows'])])
        for entry in first['operands'])
    checks.append({'check': f'{name}:pool_fork_survives_reclaim',
                   'passed': all(count == 2 for count in shared.values())
                   and all(count == 1 for count in survivor.values()) and reads
                   and still_held and pool.page_table('first') == {},
                   'detail': {'shared_refcount': shared, 'after_reclaim': survivor,
                              'fork_reads_parent_rows': reads,
                              'fork_blocks_still_allocated': still_held,
                              'parent_page_table': pool.page_table('first'),
                              'fork_page_table': pool.page_table('fork')}})

    fresh = paged_state.BlockAllocator(table, _deep(table))
    spent = fresh.acquire('first', table)
    paged_state.scatter(program, spent, fresh.pools)
    given_back = fresh.reclaim('first')
    reused = fresh.acquire('second', table)
    from_freed = all(slot in given_back[entry['operand']] for entry in reused['operands']
                     for slot in entry['slots'])
    paged_state.scatter(_BankView(other), reused, fresh.pools)
    checks.append({'check': f'{name}:pool_reuse_after_reclaim',
                   'passed': bool(given_back) and from_freed
                   and read_through(fresh, reused, other),
                   'detail': {'freed': {k: sorted(v) for k, v in given_back.items()},
                              'reused': {entry['operand']: entry['slots']
                                         for entry in reused['operands']},
                              'from_freed': from_freed}})

    half = paged_state.BlockAllocator(table, _deep(table))
    taken = half.acquire('first', table)
    lead, unheld = taken['operands'][0], taken['operands'][-1]
    free_before = {entry['operand']: half.free_blocks(entry['operand'])
                   for entry in taken['operands']}
    try:
        half.share('fork', {lead['operand']: lead['slots'][:1],
                            unheld['operand']: [half.capacity(unheld['operand']) - 1]})
    except Exception as exc:  # noqa: BLE001 - the exception type is the assertion
        refusal = f'{type(exc).__name__}: {exc}'
    else:
        refusal = ''
    stranded = half.holders(lead['operand'], lead['slots'][0])
    free_after = {entry['operand']: half.free_blocks(entry['operand'])
                  for entry in taken['operands']}
    checks.append({'check': f'{name}:pool_share_refusal_leaves_nothing',
                   'passed': refusal.startswith('ValueError') and stranded == ('first',)
                   and half.page_table('fork') == {} and free_before == free_after,
                   'detail': {'refusal': refusal, 'holders': list(stranded),
                              'page_table': half.page_table('fork'),
                              'free_before': free_before, 'free_after': free_after}})

    once = paged_state.BlockAllocator(table, _deep(table))
    kept = once.acquire('first', table)
    last = kept['operands'][-1]
    free_at_start = {entry['operand']: once.free_blocks(entry['operand'])
                     for entry in kept['operands']}
    try:
        once.release('first', {last['operand']: [last['slots'][0], last['slots'][0]]})
    except Exception as exc:  # noqa: BLE001 - the exception type is the assertion
        doubled = f'{type(exc).__name__}: {exc}'
    else:
        doubled = ''
    free_at_end = {entry['operand']: once.free_blocks(entry['operand'])
                   for entry in kept['operands']}
    checks.append({'check': f'{name}:pool_repeated_release_leaves_nothing',
                   'passed': doubled.startswith('ValueError') and 'more than once' in doubled
                   and once.page_table('first').get(last['operand']) == last['slots']
                   and once.holders(last['operand'], last['slots'][0]) == ('first',)
                   and free_at_start == free_at_end,
                   'detail': {'refusal': doubled,
                              'page_table': once.page_table('first').get(last['operand']),
                              'holders': list(once.holders(last['operand'], last['slots'][0])),
                              'free_before': free_at_start, 'free_after': free_at_end}})

    tight = {entry['operand']: entry['blocks_at_capacity'] for entry in table['operands']}
    short_of = table['operands'][-1]
    tight[short_of['operand']] = short_of['blocks'] - 1
    booking = paged_state.BlockAllocator(table, tight)
    room_before = {operand: booking.free_blocks(operand) for operand in tight}
    try:
        booking.acquire('second', table)
    except Exception as exc:  # noqa: BLE001 - the exception type is the assertion
        short_refusal = f'{type(exc).__name__}: {exc}'
    else:
        short_refusal = ''
    room_after = {operand: booking.free_blocks(operand) for operand in tight}
    checks.append({'check': f'{name}:pool_refused_acquire_leaves_nothing',
                   'passed': short_refusal.startswith('ValueError')
                   and booking.page_table('second') == {} and room_before == room_after,
                   'detail': {'refusal': short_refusal,
                              'page_table': booking.page_table('second'),
                              'free_before': room_before, 'free_after': room_after,
                              'tight': tight}})
    return checks

def pool_refusals(name, program, table):
    operands = [entry['operand'] for entry in table['operands']]
    refused = (
        ('unknown_pool_operand', lambda: paged_state.BlockAllocator(table, {'nope': 1}),
         'names operands the pool does not have'),
        ('unknown_operand', lambda: paged_state.BlockAllocator(table).capacity('nope'),
         'does not have operand'),
    )
    if operands:
        wide = operands[0]
        frozen = {operand: 0 for operand in operands}
        narrower = paged_state.block_table(program, table['block_rows'] * 2)

        def fresh():
            pool = paged_state.BlockAllocator(table, _deep(table))
            return pool, pool.acquire('first', table)

        def reuse_same():
            pool, _first = fresh()
            pool.acquire('first', table)

        def share_middle():
            pool, first = fresh()
            entry = next(item for item in first['operands'] if item['blocks'] >= 2)
            pool.share('fork', {entry['operand']: [entry['slots'][1]]})

        def share_twice():
            pool, first = fresh()
            lead = {entry['operand']: entry['slots'][:1] for entry in first['operands']}
            pool.share('fork', lead)
            pool.share('fork', lead)

        def double_release():
            pool, first = fresh()
            held = {entry['operand']: entry['slots'] for entry in first['operands']}
            pool.release('first', held)
            pool.release('first', held)

        def share_idle():
            pool, _first = fresh()
            pool.share('fork', {wide: [pool.capacity(wide) - 1]})

        def out_of_range():
            pool, _first = fresh()
            pool.release('first', {wide: [pool.capacity(wide)]})

        refused += (
            ('block_width', lambda: fresh()[0].acquire('second', narrower),
             "does not match the pool's"),
            ('pool_full',
             lambda: paged_state.BlockAllocator(table, frozen).acquire('first', table),
             'free'),
            ('slot_out_of_range', out_of_range, 'outside the pool'),
            ('share_free_block', share_idle, 'have no holder'),
            ('share_twice', share_twice, 'cannot share a prefix'),
            ('acquire_twice', reuse_same, 'overwrite its page table'),
            ('double_release', double_release, 'does not hold block'),
        )
        if any(entry['blocks'] >= 2 for entry in table['operands']):
            refused += (('share_middle', share_middle, 'are not the leading'),)
    checks = []
    for label, run, marker in refused:
        try:
            run()
        except Exception as exc:  # noqa: BLE001 - the exception type is the assertion
            kind, message = type(exc).__name__, str(exc)
        else:
            kind, message = None, ''
        checks.append({'check': f'{name}:pool_refusals:{label}',
                       'passed': kind == 'ValueError' and marker in message,
                       'detail': {'expected_marker': marker, 'exception': kind,
                                  'message': message}})
    return checks

def _check_block_size_allocation(name, program, retention, block_rows):
    checks = []
    table = paged_state.block_table(program, block_rows)
    allocation = cache_plan.block_allocation(retention, block_rows)
    wanted = {entry['operand']: list(reversed(range(entry['blocks'])))
              for entry in table['operands']}
    identity = paged_state.round_trip(program, table)
    moved_table = paged_state.permute(table, wanted)
    moved_pools = paged_state.allocate(moved_table)
    paged_state.scatter(program, moved_table, moved_pools)
    permuted = {entry['operand']: paged_state.gather(moved_table, entry, moved_pools)
                for entry in moved_table['operands']}
    pools = paged_state.allocate(table, at_capacity=True)
    paged_state.scatter(program, table, pools)
    if not table['operands']:
        empty_ok = (identity == {} and permuted == {} and moved_pools == {} and pools == {}
                    and table['blocks'] == 0 and table['blocks_at_capacity'] == 0
                    and table['paged_allocated_bytes'] == 0 and table['padded_bytes'] == 0
                    and not table['blockable'])
        checks.append({'check': f'{name}:empty_table_invariants:{block_rows}',
                       'passed': empty_ok,
                       'detail': {'operands': 0, 'blocks': table['blocks'],
                                  'paged_allocated_bytes': table['paged_allocated_bytes'],
                                  'blockable': table['blockable']}})
    else:
        depth = table['block_rows']
        landed = all(
            _within(moved_pools[entry['operand']][wanted[entry['operand']][0]]
                        [:min(depth, entry['rows'])],
                        torch.movedim(program.bank[entry['operand']], entry['axis'], 0)
                        [:min(depth, entry['rows'])])
            for entry in table['operands'])
        for label, restored in (('identity', identity), ('permuted', permuted)):
            exact = all(_within(restored[entry['operand']], program.bank[entry['operand']])
                        for entry in table['operands'])
            checks.append({'check': f'{name}:{label}_round_trip:{block_rows}',
                           'passed': exact and (landed if label == 'permuted' else True),
                           'detail': {'operands': len(table['operands']),
                                      'exact': exact, 'landed_where_named': landed}
                           if label == 'permuted' or not exact
                           else len(table['operands'])})
        sized = all(pool.shape[0] == entry['blocks_at_capacity']
                    == -(-entry['capacity_rows'] // block_rows)
                    and pool.shape[1] == block_rows
                    for entry in table['operands'] for pool in [pools[entry['operand']]])
        checks.append({'check': f'{name}:capacity_pools:{block_rows}', 'passed': sized,
                       'detail': {entry['operand']: entry['blocks_at_capacity']
                                  for entry in table['operands']}})
        held = all(_within(paged_state.gather(table, entry, pools),
                           program.bank[entry['operand']])
                   for entry in table['operands'])
        checks.append({'check': f'{name}:capacity_scatter:{block_rows}', 'passed': held,
                       'detail': len(table['operands'])})
        stable = all(entry['blocks'] <= entry['blocks_at_capacity']
                     for entry in table['operands'])
        checks.append({'check': f'{name}:blocks_within_capacity:{block_rows}',
                       'passed': stable,
                       'detail': [(entry['operand'], entry['blocks'],
                                   entry['blocks_at_capacity']) for entry in table['operands']]})

    table_rows = sum(entry['rows'] for entry in table['operands'])
    blocked = allocation['blocked_bytes']
    if allocation['bytes'] is None:
        agree = (table_rows == 0 and allocation['plan_rows'] == 0
                 and blocked is None and table['paged_allocated_bytes'] == 0
                 and table['allocated_bytes'] == table['unblocked_bytes'])
        partition = allocation['unblocked_bytes'] == table['unblocked_bytes']
    else:
        agree = (allocation['bytes'] == table['allocated_bytes']
                 and allocation['plan_rows'] == table_rows
                 and blocked == table['paged_allocated_bytes'])
        partition = (allocation['bytes'] == blocked + allocation['unblocked_bytes']
                     and allocation['unblocked_bytes'] == table['unblocked_bytes'])
    padded = all(entry['padded_rows'] == entry['blocks'] * block_rows - entry['rows']
                 and entry['padded_bytes'] == entry['padded_rows'] * entry['row_bytes']
                 for entry in table['operands'])
    named = all(entry['dtype_name'] == str(entry['dtype']) for entry in table['operands'])
    checks.append({'check': f'{name}:bytes_agree:{block_rows}',
                   'passed': agree and partition and padded and named,
                   'detail': {'table': table['allocated_bytes'],
                              'plan': allocation['bytes'],
                              'table_rows': table_rows,
                              'plan_rows': allocation['plan_rows'],
                              'plan_blocked': blocked,
                              'table_blocked': table['paged_allocated_bytes'],
                              'plan_unblocked': allocation['unblocked_bytes'],
                              'table_unblocked': table['unblocked_bytes'],
                              'partition': partition, 'padded': padded}})
    summary = {'block_rows': block_rows, 'rows': table_rows, 'plan_rows': allocation['plan_rows'],
               'blocks': table['blocks'], 'blocks_at_capacity': table['blocks_at_capacity'],
               'resident_bytes': table['resident_bytes'], 'allocated_bytes': table['allocated_bytes'],
               'padded_bytes': table['padded_bytes'], 'unblocked_bytes': table['unblocked_bytes'],
               'equal_to_resident': table['allocated_bytes'] == table['resident_bytes'],
               'operands': [{key: entry[key] for key in
                             ('operand', 'kind', 'rows', 'row_bytes', 'capacity_rows',
                              'blocks', 'blocks_at_capacity', 'padded_bytes')}
                            for entry in table['operands']]}
    return table, summary, checks


def _check_ring_cursors(name, program, snaps, x, table):
    checks = []
    if not any(entry['kind'] == 'ring' for entry in table['operands']):
        return checks
    at(program, snaps, RING_COMMITTED)
    ring_table = paged_state.block_table(program, BLOCK_ROWS[0])
    ring_operands = [entry for entry in ring_table['operands'] if entry['kind'] == 'ring']
    ring_row = {}
    for index, entry in enumerate(ring_operands):
        operand, axis = entry['operand'], entry['axis']
        cursor, rows = entry.get('write_index'), entry['rows']
        capacity, full = entry['capacity_rows'], entry.get('full')
        record = {'rows': rows, 'capacity_rows': capacity, 'cursor': cursor, 'full': full}
        ring_row[operand] = record
        if cursor is None or full is None:
            record['error'] = 'a ring reported no cursor'
            continue
        if full:
            record['error'] = 'a ring reported a full cursor'
            continue
        record['cursor_is_next_row'] = cursor == rows if rows < capacity else cursor == capacity - 1
        record['window_is_full'] = rows == capacity
        before = program.bank[operand].clone()
        program.append(x[RING_COMMITTED + index:RING_COMMITTED + index + 1].contiguous(),
                       allow_unverified_numerics=True)
        after = program.bank[operand]
        record['rows_after'] = int(after.shape[axis])
        record['rows_unchanged'] = record['rows_after'] == rows
        record['survivors_moved'] = (_within(after.narrow(axis, 0, cursor),
                                             before.narrow(axis, 1, cursor)) if cursor else None)
        record['cursor_overwritten'] = _changed(
            after.narrow(axis, cursor, 1), before.narrow(axis, cursor, 1))
    ring_ok = bool(ring_row) and all(
        'error' not in record
        and record['cursor_is_next_row'] and record['window_is_full']
        and record['rows_unchanged'] and record['cursor_overwritten']
        and record['survivors_moved'] is (True if record['cursor'] else None)
        for record in ring_row.values())
    checks.append({'check': f'{name}:ring_cursor_overwrite', 'passed': ring_ok, 'detail': ring_row})

    filling = [entry['operand'] for entry in table['operands']
               if entry['kind'] == 'ring' and entry['capacity_rows'] > RING_PARTIAL]
    if filling:
        partial_row = {}
        for name_of_ring in filling:
            at(program, snaps, RING_PARTIAL)
            entry = next(item for item in
                         paged_state.block_table(program, BLOCK_ROWS[0])['operands']
                         if item['operand'] == name_of_ring)
            operand, axis, rows = entry['operand'], entry['axis'], entry['rows']
            cursor, capacity = entry.get('write_index'), entry['capacity_rows']
            record = {'rows': rows, 'capacity_rows': capacity, 'cursor': cursor,
                      'full': entry.get('full')}
            partial_row[operand] = record
            record['cursor_is_next_row'] = cursor == rows
            record['window_is_filling'] = rows < capacity
            before = program.bank[operand].clone()
            program.append(x[RING_PARTIAL:RING_PARTIAL + 1].contiguous(),
                           allow_unverified_numerics=True)
            after = program.bank[operand]
            record['rows_after'] = int(after.shape[axis])
            record['grew_by_one'] = record['rows_after'] == rows + 1
            record['written_rows_kept'] = _within(after.narrow(axis, 0, rows),
                                                  before.narrow(axis, 0, rows))
        partial_ok = bool(partial_row) and all(
            row['cursor_is_next_row'] and row['window_is_filling']
            and row['grew_by_one'] and row['written_rows_kept']
            and row['full'] is False
            for row in partial_row.values())
        checks.append({'check': f'{name}:ring_cursor_filling', 'passed': partial_ok,
                       'detail': partial_row})
    return checks


def _check_full_length_and_meta(name, program, snaps, table):
    checks = []
    if T - 1 in snaps:
        almost = paged_state.block_table(at(program, snaps, T - 1), BLOCK_ROWS[0])
        last_row, last_row_ok = {}, True
        for entry in almost['operands']:
            if entry['kind'] != 'append':
                continue
            block, offset = entry.get('write_block'), entry.get('write_offset')
            index = entry.get('write_index')
            agrees = (entry.get('full') is False and index == T - 1
                      and block is not None and offset is not None
                      and block * almost['block_rows'] + offset == T - 1)
            last_row[entry['operand']] = {'full': entry.get('full'), 'write_block': block,
                                          'write_offset': offset, 'write_index': index,
                                          'expected': T - 1, 'agrees': agrees}
            last_row_ok = last_row_ok and agrees
        if last_row:
            checks.append({'check': f'{name}:cursor_before_full', 'passed': last_row_ok,
                           'detail': last_row})

    full_program = at(program, snaps, T)
    try:
        full_table = paged_state.block_table(full_program, BLOCK_ROWS[0])
    except ValueError as exc:
        checks.append({'check': f'{name}:full_length_table', 'passed': False, 'detail': str(exc)})
        full_table = None
    else:
        checks.append({'check': f'{name}:full_length_table',
                       'passed': full_table['committed'] == T and full_table['block_rows'] == BLOCK_ROWS[0],
                       'detail': (full_table['committed'], full_table['block_rows'])})
    if full_table is not None:
        empty_ok = (not full_table['operands'] and not full_table['blockable']
                    and full_table['blocks'] == 0
                    and full_table['allocated_bytes'] == full_table['unblocked_bytes']
                    == full_table['resident_bytes'])
        cursors, cursor_ok = {}, True
        for entry in full_table['operands']:
            at_limit = entry['kind'] == 'append' and entry['rows'] == entry['capacity_rows']
            fields = (entry.get('write_block'), entry.get('write_offset'), entry.get('write_index'))
            agrees = entry.get('full') == at_limit and (
                all(field is None for field in fields) if at_limit
                else all(field is not None for field in fields))
            cursors[entry['operand']] = (entry['kind'], entry['rows'],
                                         entry['capacity_rows'], fields, entry.get('full'))
            cursor_ok = cursor_ok and agrees
        checks.append({'check': f'{name}:full_length_cursor',
                       'passed': cursor_ok if full_table['operands'] else empty_ok,
                       'detail': cursors})
        restored = paged_state.round_trip(full_program, full_table, at_capacity=True)
        exact = (all(_within(restored[entry['operand']], full_program.bank[entry['operand']])
                     for entry in full_table['operands'])
                 if full_table['operands'] else (empty_ok and restored == {}))
        checks.append({'check': f'{name}:full_length_round_trip', 'passed': exact,
                       'detail': {'operands': len(full_table['operands']),
                                  'restored': len(restored), 'empty_ok': empty_ok}})

    meta_table = dict(table, operands=[dict(entry, device=torch.device('meta'))
                                       for entry in table['operands']])
    meta_pools = paged_state.allocate(meta_table)
    if meta_table['operands']:
        placed = all(pool.device.type == 'meta' for pool in meta_pools.values())

        def empty_shape(entry):
            got = paged_state.gather(meta_table, dict(entry, rows=0), meta_pools)
            want = list(entry['row_shape'])
            want.insert(entry['axis'], 0)
            return got.device.type == 'meta' and tuple(got.shape) == tuple(want)

        empty_gather = all(empty_shape(entry) for entry in meta_table['operands'])
    else:
        placed = empty_gather = meta_pools == {}
    checks.append({'check': f'{name}:pool_device', 'passed': placed and empty_gather,
                   'detail': {'pool': sorted({pool.device.type for pool in meta_pools.values()}),
                              'operands': len(meta_table['operands']),
                              'empty_gather': empty_gather}})
    return checks


def _check_write_address(name, pool_victim):
    address, address_ok = {}, True
    for entry in pool_victim['operands']:
        cursor = entry.get('write_block'), entry.get('write_offset')
        index = entry.get('write_index')
        expected = (None if entry['full'] else
                    pool_victim['committed'] if entry['kind'] == 'append'
                    else min(pool_victim['committed'], entry['capacity_rows'] - 1))
        if expected is None:
            agrees = all(field is None for field in cursor) and index is None
        else:
            block, offset = cursor
            agrees = (index == expected and block is not None and offset is not None
                      and block * pool_victim['block_rows'] + offset == expected
                      and 0 <= offset < pool_victim['block_rows'])
        address[entry['operand']] = {'kind': entry['kind'], 'expected': expected,
                                     'write_block': cursor[0], 'write_offset': cursor[1],
                                     'write_index': index, 'agrees': agrees}
        address_ok = address_ok and agrees
    if not pool_victim['operands']:
        address_ok = pool_victim['blocks'] == 0 and pool_victim['paged_allocated_bytes'] == 0
        address = {'operands': 0, 'blocks': pool_victim['blocks'],
                   'paged_allocated_bytes': pool_victim['paged_allocated_bytes'],
                   'allocated_bytes': pool_victim['allocated_bytes']}
    return {'check': f'{name}:write_address', 'passed': address_ok, 'detail': address}


def describe_case(name, program, snaps, x):
    at(program, snaps, COMMITTED)
    retention = program.retention(COMMITTED)
    resident = sum(t.numel() * t.element_size() for t in program.retained_tensors())
    checks, entries = [], []
    table = None
    for block_rows in BLOCK_ROWS:
        table, summary, block_checks = _check_block_size_allocation(name, program, retention, block_rows)
        checks.extend(block_checks)
        entries.append(summary)
    checks.extend(_check_ring_cursors(name, program, snaps, x, table))
    checks.extend(_check_full_length_and_meta(name, program, snaps, table))
    checks.append({'check': f'{name}:plan_equals_resident',
                   'passed': resident == retention['retained_bytes'],
                   'detail': {'resident': resident, 'plan': retention['retained_bytes']}})
    at(program, snaps, COMMITTED)
    pool_victim = paged_state.block_table(program, BLOCK_ROWS[0])
    checks.append(_check_write_address(name, pool_victim))
    checks.extend(pool_checks(name, program, pool_victim))
    checks.extend(pool_refusals(name, program, pool_victim))
    return {'case': name, 'committed': COMMITTED, 'resident_bytes': resident,
            'allocations': entries, 'checks': checks}

def table_refusals(program, table):
    slots = {entry['operand']: list(range(entry['blocks'])) for entry in table['operands']}
    deep = [entry for entry in table['operands'] if entry['blocks'] >= 2]
    pools = paged_state.allocate(table)
    refused = [
        ('block_rows', lambda: paged_state.block_table(program, 0), 'must be positive'),
        ('committed',
         lambda: paged_state.block_table(program, BLOCK_ROWS[0], committed=program.position + 1),
         'describes the live state'),
        ('scatter_pool_set',
         lambda: paged_state.scatter(program, table, dict(pools, not_an_operand=torch.zeros(1))),
         'Pool set does not match'),
        ('permute_extra',
         lambda: paged_state.permute(table, dict(slots, not_an_operand=[0])),
         'named operands the table does not have'),
    ]
    if table['operands']:
        refused.insert(0, ('permute_missing', lambda: paged_state.permute(table, {}),
                           'No slot permutation given'))
    if deep:
        repeated = dict(slots)
        repeated[deep[0]['operand']] = [0] * deep[0]['blocks']
        refused.insert(0, ('permute_repeated', lambda: paged_state.permute(table, repeated),
                           'must permute exactly'))
    checks = []
    for label, run, marker in refused:
        try:
            run()
        except Exception as exc:  # noqa: BLE001 - the exception type is the assertion
            kind, message = type(exc).__name__, str(exc)
        else:
            kind, message = None, ''
        checks.append({'check': f'table_refusals:{label}',
                       'passed': kind == 'ValueError' and marker in message,
                       'detail': {'case': table['committed'], 'expected_marker': marker,
                                  'exception': kind, 'message': message}})
    return checks

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'block-table.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = []
    refusal_target = None
    for name, factory, d, _manual, _tolerance in CASES:
        program, snaps, x = trajectory(factory, d, {RING_PARTIAL, COMMITTED,
                                                    RING_COMMITTED, T - 1, T})
        cases.append(describe_case(name, program, snaps, x))
        if refusal_target is None and paged_state.block_table(
                program, BLOCK_ROWS[0])['operands']:
            refusal_target = len(cases) - 1, program
    if refusal_target is not None:
        index, program = refusal_target
        cases[index]['checks'].extend(
            table_refusals(program, paged_state.block_table(program, BLOCK_ROWS[0])))
    checks = [check for case in cases for check in case['checks']]
    failures = [check for check in checks if not check['passed']]
    record = {'committed': COMMITTED, 'block_rows': list(BLOCK_ROWS),
              'case_count': len(cases),
              'passed': sum(1 for case in cases
                            if all(check['passed'] for check in case['checks'])),
              'check_count': len(checks), 'checks_passed': len(checks) - len(failures),
              'cases': cases, 'failures': [check['check'] for check in failures]}
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    for case in cases:
        first = case['allocations'][0]
        print(f'{case["case"]:20s} resident={case["resident_bytes"]:6d}B '
              f'blocked={first["allocated_bytes"]:6d}B (+{first["padded_bytes"]:5d}B) '
              f'rows={first["rows"]:3d} blocks={first["blocks"]:2d}/'
              f'{first["blocks_at_capacity"]:2d} unblocked={first["unblocked_bytes"]:5d}B '
              f'equal={first["equal_to_resident"]}')
    print(json.dumps({'passed': record['passed'], 'case_count': record['case_count'],
                      'checks_passed': record['checks_passed'],
                      'check_count': record['check_count'],
                      'failures': record['failures']}, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
