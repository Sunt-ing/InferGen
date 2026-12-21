'The sequence state runtime: isolation, fork, rollback, reorder, release.'
import argparse
import json
import sys
from pathlib import Path

import state_digest  # noqa: E402  (change detector, not a criterion)
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE))

from infergen.runtime import sequences as runtime
from infergen import planning
from extended_suite import Gpt2Block
from fallback_families import MambaScan
from sliding_window import WindowAttn
from tolerance import FP64

torch.set_num_threads(1)

DTYPE = torch.float64
T = 64
CAPTURE = 9
FORK = 24
SPECULATE = 3

def inputs(d):
    torch.manual_seed(29)
    x = ((torch.linspace(.05, .95, T * d, dtype=DTYPE).reshape(T, d) - .5) * 1.4)
    y = ((torch.linspace(.95, .05, T * d, dtype=DTYPE).reshape(T, d) - .5) * 1.1)
    return x, y

def reference(model, x, upto):
    with torch.no_grad():
        return torch.cat([model(x[:t])[-1:] for t in range(1, upto + 1)], dim=0)

def fail(name, detail):
    raise AssertionError(f'{name}: {detail}')

def relative_error(actual, expected):
    scale = expected.abs().max().clamp(min=1.0)
    return float((actual - expected).abs().max() / scale)

def digest(program):
    return state_digest.of(program.retained_tensors())

def within(left, right, what):
    err = relative_error(left, right)
    if err > FP64.rtol:
        fail(what, f'0 {what}: differs by {err:.3g}, past the declared bound {FP64.rtol:.3g}')
        return False
    return True

def differs(left, right):
    return relative_error(left, right) > FP64.rtol

def match(name, what, actual, expected):
    err = relative_error(actual, expected)
    if err > FP64.rtol:
        fail(name, f'{what}: err {err:.2e} against the full-prefix reference')
    return err

def block_reads_equal(program, block_rows=8):
    from infergen.runtime import paged as paged_state

    table = paged_state.block_table(program, block_rows)
    pools = {entry['operand']: torch.zeros(
                 (max(entry['blocks'], 1), block_rows) + tuple(entry['row_shape']),
                 dtype=entry['dtype'], device=entry['device'])
             for entry in table['operands']}
    paged_state.scatter(program, table, pools)
    read = {'operands': 0, 'blocks': 0, 'rows': 0}
    for entry in table['operands']:
        back = paged_state.gather(table, entry, pools)
        if not within(back, program.bank[entry['operand']], 'gather'):
            return (False, entry['operand'], entry.get('kind'), entry['slots']), read
        read['operands'] += 1
        read['blocks'] += len(entry['slots'])
        read['rows'] += entry['rows']
    return (True, None, None, None), read

def check_pooled(name, program, stream, *, block_rows=8, attach_at=4):
    from infergen.runtime import paged as paged_state

    run = runtime.Sequences(program)
    run.create('left')
    for step in range(attach_at):
        run.step('left', stream[step:step + 1].contiguous(), allow_unverified_numerics=True)
    holder = run.open['left']
    table = paged_state.block_table(holder, block_rows)
    if not table['operands']:
        return {'pooled': [], 'cat': [], 'why': 'no bank operands at this length'}
    pool_table = {'block_rows': block_rows, 'operands': [
        {'operand': entry['operand'], 'blocks': 0, 'blocks_at_capacity': 64,
         'row_shape': tuple(entry['row_shape']), 'row_elements': 1, 'row_bytes': 8,
         'dtype': holder.bank[entry['operand']].dtype,
         'device': holder.bank[entry['operand']].device,
         'axis': entry['axis'], 'rows': 0} for entry in table['operands']]}
    allocator = paged_state.BlockAllocator(pool_table)
    attached = holder.attach_pool(allocator, block_rows, request='left')
    if not attached['pooled']:
        return {'pooled': [], 'cat': attached['cat'],
                'why': 'every slot slides, so nothing can be written by offset'}
    run.fork('left', 'right')
    before = run.shared_bytes()
    parent_digest = digest(run.open['left'])
    table_before = {operand: list(allocator.page_table('left')[operand])
                    for operand in attached['pooled']}
    pooled_out = run.step('right', stream[attach_at:attach_at + 1].contiguous(),
                          allow_unverified_numerics=True)
    after = run.shared_bytes()
    plain = runtime.Sequences(program)
    plain.create('plain')
    plain_out = None
    for step in range(attach_at + 1):
        plain_out = plain.step('plain', stream[step:step + 1].contiguous(),
                               allow_unverified_numerics=True)
    if not within(pooled_out, plain_out, 'pooled'):
        fail(name, 'the pooled bank changed the output: it is not the tensor path')
    block_bytes = {operand: allocator.pools[operand][0].numel()
                   * allocator.pools[operand][0].element_size()
                   for operand in attached['pooled']}
    written = sum(block_bytes.values())
    if before - after != written:
        fail(name, f'one step by the branch released {before - after} B of sharing; the '
                   f'operands it wrote cost {written} B in blocks ({block_bytes})')
    if digest(run.open['left']) != parent_digest:
        fail(name, 'the pooled branch wrote through to its parent')
    return {'pooled': attached['pooled'], 'cat': attached['cat'],
            'shared_before': before, 'shared_after': after,
            'block_bytes': block_bytes,
            'parent_table_unchanged': all(allocator.page_table('left')[operand]
                                          == table_before[operand]
                                          for operand in attached['pooled']),
            'copied': {operand: [slot for slot, (was, now) in
                                 enumerate(zip(table_before[operand],
                                               allocator.page_table('right')[operand]))
                                 if was != now] for operand in attached['pooled']}}

def check_pooled_recovery(program, x, expected):
    from infergen.runtime.paged import BlockAllocator, block_table
    parent = program.clone()
    parent.append(x[:4].contiguous(), allow_unverified_numerics=True)
    table = block_table(parent, 2)
    pool = BlockAllocator(table, blocks={e['operand']: e['blocks_at_capacity'] + 8
                                       for e in table['operands']})
    parent.attach_pool(pool, 2, 'parent')
    parent.append(x[4:5].contiguous(), allow_unverified_numerics=True)
    streams = runtime.Sequences(program)
    streams.open['parent'] = parent
    streams.fork('parent', 'child')
    for name in ('child', 'parent'):
        match(name, 'pooled fork append', streams.step(name, x[5:6].contiguous(),
              allow_unverified_numerics=True), expected[5:6])
    saved = parent.snapshot()
    parent.truncate(2)
    assert all(len(slots) == 1 for slots in pool.page_table('parent').values())
    parent.restore(saved)
    before = pool.snapshot()
    bad = x[6:8].clone()
    bad[1] = float('nan')
    try:
        streams.step('parent', bad, allow_unverified_numerics=True)
    except (ValueError, ArithmeticError):
        pass
    else:
        raise AssertionError('pooled append accepted a nonfinite chunk')
    assert parent.position == 6 and pool.snapshot() == before
    match('parent', 'pooled retry', streams.step('parent', x[6:7].contiguous(),
          allow_unverified_numerics=True), expected[6:7])
    occupied = {name: [slot for slot in range(pool.capacity(name))
                       if pool.refcount(name, slot) == 0] for name in parent._pool_slots}
    pool.claim('occupier', {name: slots for name, slots in occupied.items() if slots})
    before = pool.snapshot()
    banks = {name: value.clone() for name, value in parent.bank.items()}
    try:
        streams.step('parent', x[7:9].contiguous(), allow_unverified_numerics=True)
    except ValueError as error:
        assert 'insufficient free blocks' in str(error)
    else:
        raise AssertionError('exhausted pool accepted another block')
    assert parent.position == 7 and pool.snapshot() == before
    assert all(torch.equal(value, parent.bank[name]) for name, value in banks.items())
    pool.reclaim('occupier')
    match('parent', 'retry after exhaustion', streams.step('parent', x[7:9].contiguous(),
          allow_unverified_numerics=True), expected[7:9])
    detached = streams.release('child')
    assert not pool.page_table('child')
    match('child', 'released plan', detached.append(x[6:7].contiguous(),
          allow_unverified_numerics=True), expected[6:7])
    streams.release('parent')
    assert not pool.page_table('parent')

def _check_solo_and_block_reads(name, program, x, expected_x, row):
    one = runtime.Sequences(program)
    one.create('solo')
    pieces = [one.step('solo', x[t:t + 1].contiguous(), allow_unverified_numerics=True) for t in range(T)]
    solo = torch.cat(pieces)
    err = match(name, 'solo decode', solo, expected_x)
    row.update(solo_err=err, solo_bytes=one.state_bytes())

    block_read_failures = []
    probe = runtime.Sequences(program)
    probe.create('paged')
    for t in range(T):
        probe.step('paged', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
        (equal, operand, kind, slots), read = block_reads_equal(probe.open['paged'])
        if not equal:
            block_read_failures.append(dict(token=t, operand=operand, kind=kind,
                                            slots=list(slots)))
    if block_read_failures:
        first = block_read_failures[0]
        fail(name, f"block read != tensor read at token {first['token']}: "
                   f"{first['operand']} ({first['kind']}) reads blocks {first['slots']}")
    row.update(block_read_tokens=T, block_read_equal=True,
               block_read_operands=read['operands'], block_read_blocks=read['blocks'])


def _check_isolation_and_fork(name, model, program, x, y, expected_x, expected_xy, row):
    pool = runtime.Sequences(program)
    for tag in ('a', 'b', 'c'):
        pool.create(tag)
    interleaved = {'a': [], 'b': [], 'c': []}
    for t in range(T):
        for tag, stream in (('a', x), ('b', y), ('c', x)):
            interleaved[tag].append(pool.step(tag, stream[t:t + 1].contiguous(),
                                              allow_unverified_numerics=True))
    interleaved = {tag: torch.cat(parts) for tag, parts in interleaved.items()}

    separate = {}
    for tag, stream in (('a', x), ('b', y), ('c', x)):
        alone = runtime.Sequences(program)
        alone.create(tag)
        separate[tag] = torch.cat([alone.step(tag, stream[t:t + 1].contiguous(),
                                              allow_unverified_numerics=True) for t in range(T)])
    for tag in ('a', 'b', 'c'):
        if not within(interleaved[tag], separate[tag], f'isolation {tag}'):
            fail(name, f'isolation: sequence {tag} differs when interleaved')
    match(name, 'isolation stream a', interleaved['a'], expected_x)
    match(name, 'isolation stream b', interleaved['b'], reference(model, y, T))
    if not differs(interleaved['a'], interleaved['b']):
        fail(name, 'isolation: the two streams are identical, so the check proves nothing')
    row['isolation'] = True

    forks = runtime.Sequences(program)
    forks.create('left')
    for t in range(FORK):
        forks.step('left', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
    before = forks.state_bytes()
    forks.fork('left', 'right')
    forked = forks.state_bytes()
    shared_forked = forks.shared_bytes()
    if forked != before:
        fail(name, f'fork copied data: {before} -> {forked} bytes')
    if shared_forked != before:
        fail(name, f'fork does not share its prefix: shared {shared_forked} of {before}')
    left_before = digest(forks.open['left'])
    right = [forks.step('right', y[t:t + 1].contiguous(), allow_unverified_numerics=True)
             for t in range(FORK, T)]
    if digest(forks.open['left']) != left_before:
        fail(name, 'the fork wrote through to its parent: the parent digest moved')
    shared_after = forks.shared_bytes()
    if shared_after >= shared_forked:
        fail(name, f'divergence released no shared bytes: {shared_forked} -> {shared_after}')
    if forks.state_bytes() <= forked:
        fail(name, f'diverged branch added no state: {forked} -> {forks.state_bytes()}')
    produced = torch.cat([expected_xy[:FORK]] + right)
    match(name, 'fork branch', produced, expected_xy)
    row.update(parent_digest=left_before,
               fork_bytes_before=before, fork_bytes_after=forked,
               fork_shared_before=shared_forked, fork_shared_after=shared_after,
               fork_bytes_diverged=forks.state_bytes())


def _check_rollback_reorder_release(name, program, x, y, expected_x, row):
    rolls = runtime.Sequences(program)
    rolls.create('main')
    for t in range(FORK):
        rolls.step('main', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
    mark = rolls.mark('main')
    bytes_before = rolls.state_bytes()
    for t in range(FORK, FORK + SPECULATE):
        rolls.step('main', y[t:t + 1].contiguous(), allow_unverified_numerics=True)
    if rolls.open['main'].position != FORK + SPECULATE:
        fail(name, f'speculation did not advance: position {rolls.open["main"].position}')
    rolls.rollback('main', mark)
    if rolls.open['main'].position != FORK:
        fail(name, f'rollback did not rewind: position {rolls.open["main"].position} at {FORK}')
    if rolls.state_bytes() != bytes_before:
        fail(name, f'rollback did not return the state size: {bytes_before} vs {rolls.state_bytes()}')
    after = torch.cat([rolls.step('main', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
                       for t in range(FORK, T)])
    match(name, 'rollback tail', after, expected_x[FORK:])
    control = runtime.Sequences(program)
    control.create('main')
    for t in range(FORK):
        control.step('main', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
    never = torch.cat([control.step('main', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
                       for t in range(FORK, T)])
    if not within(after, never, 'rollback'):
        fail(name, 'rollback is not exact: outputs differ from a never-branched sequence')
    row.update(rollback_bytes=bytes_before)

    ordered = runtime.Sequences(program)
    for tag in ('p', 'q', 'r'):
        ordered.create(tag)
    for tag, count in (('p', 30), ('q', 12), ('r', 41)):
        for t in range(count):
            ordered.step(tag, x[t:t + 1].contiguous(), allow_unverified_numerics=True)
    size_before = ordered.state_bytes()
    per_sequence = {tag: ordered.open[tag].position for tag in ('p', 'q', 'r')}
    ordered.reorder(['r', 'p', 'q'])
    if ordered.state_bytes() != size_before:
        fail(name, 'reorder changed the retained bytes')
    if [ordered.open[tag].position for tag in ('r', 'p', 'q')] != [per_sequence[t] for t in ('r', 'p', 'q')]:
        fail(name, 'reorder changed a sequence position')
    tail = ordered.step('q', x[12:13].contiguous(), allow_unverified_numerics=True)
    match(name, 'reorder step', tail, expected_x[12:13])
    row['reorder'] = True

    freeing = runtime.Sequences(program)
    freeing.create('keep')
    freeing.create('drop')
    for t in range(20):
        freeing.step('keep', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
    for t in range(48):
        freeing.step('drop', y[t:t + 1].contiguous(), allow_unverified_numerics=True)
    both = freeing.state_bytes()
    freeing.release('drop')
    kept = freeing.state_bytes()
    if not both > kept > 0:
        fail(name, f'release did not return bytes: both={both} kept={kept}')
    if 'drop' in freeing:
        fail(name, 'released sequence is still open')
    try:
        freeing.step('drop', x[:1].contiguous(), allow_unverified_numerics=True)
    except runtime.UnknownSequence:
        pass
    else:
        fail(name, 'stepping a released sequence silently succeeded')
    match(name, 'release survivor', freeing.step('keep', x[20:21].contiguous(),
                                                 allow_unverified_numerics=True), expected_x[20:21])
    row.update(release_bytes_both=both, release_bytes_kept=kept)


def _check_chunked_reset_and_atomicity(name, program, x, expected_x, row):
    chunked = runtime.Sequences(program)
    chunked.create('whole')
    whole = torch.cat([chunked.step('whole', x[start:start + size].contiguous(),
                                    allow_unverified_numerics=True)
                       for start, size in ((0, 7), (7, 1), (8, 23), (31, T - 31))])
    match(name, 'chunked append', whole, expected_x)
    if chunked.open['whole'].position != T:
        fail(name, f'chunked append left position {chunked.open["whole"].position} instead of {T}')

    chunked.open['whole'].reset()
    if chunked.open['whole'].position != 0:
        fail(name, 'reset did not clear the position')
    replay = torch.cat([chunked.step('whole', x[t:t + 1].contiguous(),
                                     allow_unverified_numerics=True) for t in range(T)])
    match(name, 'replay after reset', replay, expected_x)

    atomic = runtime.Sequences(program)
    atomic.create('probe')
    for t in range(8):
        atomic.step('probe', x[t:t + 1].contiguous(), allow_unverified_numerics=True)
    position = atomic.open['probe'].position
    size = atomic.state_bytes()
    poisoned = x[8:11].contiguous().clone()
    poisoned[1] = float('nan')
    try:
        atomic.step('probe', poisoned, allow_unverified_numerics=True)
    except (ValueError, ArithmeticError):
        pass
    else:
        fail(name, 'a nonfinite chunk was accepted')
    if atomic.open['probe'].position != position or atomic.state_bytes() != size:
        fail(name, 'a refused append committed part of the chunk')
    match(name, 'step after refused append',
          atomic.step('probe', x[8:9].contiguous(), allow_unverified_numerics=True), expected_x[8:9])
    row.update(chunked_bytes=atomic.state_bytes())


def check_case(name, model, d):
    x, y = inputs(d)
    expected_x = reference(model, x, T)
    expected_xy = reference(model, torch.cat([x[:FORK], y[FORK:]]), T)
    program = planning.synthesize_forward(model, x[:CAPTURE].clone(), max_length=T, derived_only=True)
    row = dict(case=name, mode=program.describe().get('mode'), T=T, fork_at=FORK)
    _check_solo_and_block_reads(name, program, x, expected_x, row)
    row['pooled'] = check_pooled(name, program, x)
    _check_isolation_and_fork(name, model, program, x, y, expected_x, expected_xy, row)
    _check_rollback_reorder_release(name, program, x, y, expected_x, row)
    _check_chunked_reset_and_atomicity(name, program, x, expected_x, row)
    if program.retention(T)['truncatable'] and program.bank_axes:
        check_pooled_recovery(program, x, expected_x)
        row['pooled_recovery'] = 'passed'
    if name == 'gpt2_kv':
        if not row['pooled'].get('pooled') or not row['pooled'].get('parent_table_unchanged'):
            fail(name, f'expected pooled paged KV verification, got {row["pooled"]}')
        if row.get('pooled_recovery') != 'passed':
            fail(name, 'expected pooled recovery check to run and pass')
    row['status'] = 'passed'
    return row

CASES = [
    ('gpt2_kv', lambda: Gpt2Block(d=8, h=2, T=T), 8),
    ('mamba_recurrence', lambda: MambaScan(16, 8, 4), 16),
    ('window_truncated', lambda: WindowAttn(16, 4, 4), 16),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'sequence-runtime.json')
    args = parser.parse_args()
    rows = []
    for name, factory, d in CASES:
        torch.manual_seed(29)
        model = factory().to(DTYPE).eval()
        try:
            row = check_case(name, model, d)
        except Exception as error:
            row = dict(case=name, status='wrong', error=f'{type(error).__name__}: {error}'[:300])
            print(f'{name:20s} WRONG {row["error"][:110]}', flush=True)
        else:
            print(f'{name:20s} passed mode={row["mode"]:8s} '
                  f'fork {row["fork_bytes_before"]}B shared->{row["fork_shared_after"]}B '
                  f'release {row["release_bytes_both"]}->{row["release_bytes_kept"]}B', flush=True)
        rows.append(row)
    passed = sum(1 for row in rows if row.get('status') == 'passed')
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed, rows=rows), indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
