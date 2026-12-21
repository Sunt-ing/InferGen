'Cross-request prefix sharing: fork by reference, diverge on the first write.'
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import exact_claims  # noqa: E402  (exact for a named domain, not a bound)

from infergen.runtime import paged as paged_state  # noqa: E402

BLOCK_ROWS = 4
ROW = [0.5, -0.25]
CAPACITY = {'permute': 6, 'transpose': 6, 'permute_2': 6}

def table(capacity=4, blocks=3):
    return {
        'block_rows': BLOCK_ROWS,
        'operands': [{'operand': 'kv', 'blocks': blocks, 'blocks_at_capacity': capacity,
                      'row_shape': (2,), 'row_elements': 2, 'row_bytes': 8,
                      'dtype': torch.float32, 'device': torch.device('cpu'),
                      'axis': 0, 'rows': blocks}],
    }

def filled(allocator, request, operand='kv', base=0.0):
    allocator.acquire(request, table())
    for position in range(len(allocator.page_table(request)[operand])):
        rows = torch.tensor([[base + position, base + position]], dtype=torch.float32)
        for offset in range(BLOCK_ROWS):
            allocator.write(request, operand, position, rows, at=offset)
    return allocator

def case(name, fn):
    try:
        detail = fn()
        return {'case': name, 'passed': True, 'detail': detail}
    except AssertionError as error:
        return {'case': name, 'passed': False, 'detail': str(error)}

def expect(left, right, what):
    if left != right:
        raise AssertionError(f'{what}: {left!r} != {right!r}')

def build():
    allocator = paged_state.BlockAllocator(table(capacity=6))
    return filled(allocator, 'parent')

def case_fork_allocates_nothing():
    allocator = build()
    free = allocator.free_blocks('kv')
    parent = allocator.page_table('parent')['kv']
    before = allocator.request_fingerprint('parent')
    kept = allocator.fork('parent', 'child')
    expect(allocator.free_blocks('kv'), free, 'a fork takes no block')
    expect(allocator.page_table('child')['kv'], parent, "the child's table is the parent's")
    expect(kept, {'kv': parent}, 'the fork reports the prefix it adopted')
    expect([allocator.refcount('kv', slot) for slot in parent], [2, 2, 2],
           'every shared block now has two readers')
    expect(allocator.request_fingerprint('parent'), before, 'a fork does not touch the values')
    return {'blocks': parent, 'free': free}

def case_fork_keeps_a_prefix():
    allocator = build()
    digest_before = {slot: allocator.fingerprint('kv', slot)
                     for slot in allocator.page_table('parent')['kv']}
    allocator.fork('parent', 'child', keep={'kv': 1})
    expect(allocator.page_table('child')['kv'], allocator.page_table('parent')['kv'][:1],
           'the child keeps one block')
    refs = [allocator.refcount('kv', slot) for slot in allocator.page_table('parent')['kv']]
    expect(refs, [2, 1, 1], 'only the kept block is shared')
    for slot, digest in digest_before.items():
        if slot not in allocator.page_table('child')['kv']:
            continue
        expect(allocator.fingerprint('kv', slot), digest,
               f'block {slot} holds the same values after the fork')
    return {'child': allocator.page_table('child')['kv'], 'refcounts': refs}

def case_first_write_diverges():
    allocator = build()
    parent_before = allocator.request_fingerprint('parent')
    child_before = allocator.request_fingerprint('child')
    allocator.fork('parent', 'child')
    child_before = allocator.request_fingerprint('child')
    parent_blocks = dict(enumerate(allocator.page_table('parent')['kv']))
    parent_digests = {slot: allocator.fingerprint('kv', slot) for slot in parent_blocks.values()}
    old = allocator.page_table('child')['kv'][0]
    old_digest = allocator.fingerprint('kv', old)
    written = torch.tensor([[99.0, 98.0]], dtype=torch.float32)
    target = allocator.write('child', 'kv', 0, written, at=1)
    assert target != old, 'the write repointed the child to a new block'
    expect(allocator.page_table('parent')['kv'], list(parent_blocks.values()),
           "the parent's table is untouched")
    expect(allocator.request_fingerprint('parent'), parent_before,
           "the parent's values are untouched")
    expect(allocator.fingerprint('kv', old), old_digest, 'the original block was not written')
    expect(allocator.refcount('kv', old), 1, 'the child dropped its reference to the original')
    expect(allocator.refcount('kv', target), 1, 'the copy is private to the child')
    copy = allocator.pools['kv'][target]
    expect(copy[1].tolist(), [99.0, 98.0], 'the written row is in the copy')
    expect(copy[0].tolist(), allocator.pools['kv'][old][0].tolist(), 'row 0 came along')
    expect(copy[2].tolist(), allocator.pools['kv'][old][2].tolist(), 'row 2 came along')
    child_after = allocator.request_fingerprint('child')
    assert child_after != child_before, "the child's view changed"
    others = allocator.page_table('child')['kv'][1:]
    expect(others, list(parent_blocks.values())[1:], 'the rest of the prefix is still shared')
    for slot in others:
        expect(allocator.fingerprint('kv', slot), parent_digests[slot],
               f'block {slot} holds the same values for both requests')
    return {'original': old, 'copy': target, 'parent': parent_before, 'child': child_after}

def case_second_write_copies_nothing():
    allocator = build()
    allocator.fork('parent', 'child')
    first = allocator.write('child', 'kv', 0, torch.tensor([[1.0, 1.0]]), at=0)
    free_after_first = allocator.free_blocks('kv')
    again = torch.tensor([[2.0, 2.0]], dtype=torch.float32)
    second = allocator.write('child', 'kv', 0, again, at=2)
    expect(second, first, 'a private block is written where it lies')
    expect(allocator.free_blocks('kv'), free_after_first, 'no second copy was taken')
    expect(allocator.pools['kv'][first][2].tolist(), [2.0, 2.0], 'the second row landed')
    return {'block': first, 'free': free_after_first}

def case_parent_write_diverges_too():
    allocator = build()
    child_before = None
    allocator.fork('parent', 'child')
    child_before = allocator.request_fingerprint('child')
    child_blocks = allocator.page_table('child')['kv']
    old = allocator.page_table('parent')['kv'][1]
    target = allocator.write('parent', 'kv', 1, torch.tensor([[7.0, 7.0]]), at=0)
    assert target != old, 'the parent diverged from the shared block'
    expect(allocator.page_table('child')['kv'], child_blocks, "the child's table is untouched")
    expect(allocator.request_fingerprint('child'), child_before, "the child's values are untouched")
    expect(allocator.refcount('kv', old), 1, 'the child is now the only reader')
    return {'original': old, 'copy': target}

def case_unshared_write_is_in_place():
    allocator = paged_state.BlockAllocator(table(capacity=4))
    allocator.acquire('solo', table())
    slot = allocator.page_table('solo')['kv'][0]
    free = allocator.free_blocks('kv')
    target = allocator.write('solo', 'kv', 0, torch.tensor([[3.0, 4.0]]), at=0)
    expect(target, slot, 'an unshared block takes the write itself')
    expect(allocator.free_blocks('kv'), free, 'and costs no block')
    return {'block': slot}

def case_copy_without_a_block_refused():
    allocator = paged_state.BlockAllocator(table(capacity=4))
    allocator.acquire('parent', table())
    allocator.fork('parent', 'child_a')
    allocator.fork('parent', 'child_b')
    expect(allocator.free_blocks('kv'), 1, 'one block is left to pay for one divergence')
    allocator.write('child_a', 'kv', 0, torch.tensor([[5.0, 5.0]]), at=0)
    expect(allocator.free_blocks('kv'), 0, 'the only free block went to the first copy')
    before = allocator.request_fingerprint('child_b')
    table_before = allocator.page_table('child_b')['kv']
    try:
        allocator.write('child_b', 'kv', 0, torch.tensor([[6.0, 6.0]]), at=0)
    except ValueError as error:
        assert 'no free block' in str(error), f'the refusal should name the pool: {error}'
    else:
        raise AssertionError('a divergence with no free block must be refused')
    expect(allocator.request_fingerprint('child_b'), before, 'the refusal changed nothing')
    expect(allocator.page_table('child_b')['kv'], table_before, 'nor did it repoint anything')
    expect(allocator.refcount('kv', table_before[0]), 2, 'the reference was not dropped')
    return {'refused': 'no free block'}

def case_reclaim_keeps_the_shared_block():
    allocator = build()
    allocator.fork('parent', 'child')
    parent_before = allocator.request_fingerprint('parent')
    shared = allocator.page_table('child')['kv']
    freed = allocator.reclaim('child')
    expect(sorted(sum(freed.values(), [])), [], 'a reclaim of a fork frees no block')
    expect(allocator.page_table('child'), {}, 'the child reads nothing')
    expect([allocator.refcount('kv', slot) for slot in shared], [1, 1, 1],
           'the parent is the only reader again')
    expect(allocator.request_fingerprint('parent'), parent_before,
           "the reclaim left the parent's values alone")
    return {'shared': shared}

def case_write_past_the_block_refused():
    allocator = paged_state.BlockAllocator(table(capacity=4))
    allocator.acquire('solo', table())
    slot = allocator.page_table('solo')['kv'][0]
    allocator.write('solo', 'kv', 0, torch.tensor([[1.0, 1.0]]), at=0)
    digest = allocator.fingerprint('kv', slot)
    try:
        allocator.write('solo', 'kv', 0, torch.ones((BLOCK_ROWS, 2)), at=1)
    except ValueError as error:
        assert 'block' in str(error), f'the refusal should name the block: {error}'
    else:
        raise AssertionError('a write that spills into the next block must be refused')
    expect(allocator.fingerprint('kv', slot), digest, 'the refused write changed no value')
    return {'block_rows': BLOCK_ROWS}

class _Contraction:

    def __init__(self, front):
        self.demand = {front: ('prefix', 0)}

class _Program:

    def __init__(self, rows, generator, max_length):
        self.bank = {operand: torch.tensor(
            [[generator.uniform(-1.0, 1.0) for _ in range(2)] for _ in range(rows)],
            dtype=torch.float32).reshape(rows, 2) for operand in CAPACITY}
        self.bank_axes = {operand: 0 for operand in CAPACITY}
        self.position = rows
        self.max_length = max_length
        self.row_rings = {}
        self.states = {}
        self.frontier_consumers = {operand: [(operand, _Contraction(operand))]
                                   for operand in CAPACITY}

    def _bank_rows(self, name, limit):
        return limit

    def retained_tensors(self):
        yield from self.bank.values()

def batch_cases():
    import random
    from infergen.runtime import paged as batch_paging

    def build(forks, with_allocator=True):
        generator = random.Random(11)
        programs = {'a': _Program(1, generator, 8), 'b': _Program(1, generator, 8)}
        block_rows = 4
        shared = {'block_rows': block_rows,
                  'operands': [{'operand': operand, 'blocks': 1, 'blocks_at_capacity': 6,
                                'row_shape': (2,), 'row_elements': 2, 'row_bytes': 8,
                                'dtype': torch.float32, 'device': torch.device('cpu'),
                                'axis': 0, 'rows': 1} for operand in CAPACITY]}
        allocator = paged_state.BlockAllocator(shared) if with_allocator else None
        blocks = {'a': {operand: 0 for operand in CAPACITY}}
        batch = batch_paging.batch_block_table(
            programs, block_rows, blocks=blocks,
            allocator=allocator, forks={'b': ('a', None)} if forks else None)
        return allocator, batch

    def case_batch_fork_shares_the_prefix():
        allocator, batch = build(forks=True)
        parent = {name: [entry['slots'] for entry in batch['tables'][name]['operands']]
                  for name in ('a', 'b')}
        expect(parent['b'], parent['a'], "the child's ids are the parent's")
        expect(allocator.free_blocks('permute'), 5, 'a fork reserves nothing')
        expect([allocator.refcount('permute', slot) for slot in parent['a'][0]], [2],
               'the shared block has two readers')
        return parent

    def case_batch_write_copies_one_block():
        allocator, batch = build(forks=True)
        block = batch['tables']['a']['operands'][0]['slots'][0]
        digest = allocator.fingerprint('permute', block)
        target = allocator.write('b', 'permute', 0, torch.tensor([[4.0, 5.0]]), at=0)
        assert target != block, 'the write must land in a block of its own'
        expect(allocator.fingerprint('permute', block), digest,
               "the parent's block is byte-identical after the child wrote")
        expect(allocator.page_table('a')['permute'], [block], "the parent's table is untouched")
        expect(allocator.refcount('permute', block), 1, 'the child dropped the shared block')
        expect(allocator.pools['permute'][target][0].tolist(), [4.0, 5.0],
               'the copy holds the write')
        return {'shared': block, 'copy': target}

    def case_batch_fork_needs_a_pool():
        try:
            build(forks=True, with_allocator=False)
        except ValueError as error:
            assert 'allocator' in str(error), f'name the missing pool: {error}'
        else:
            raise AssertionError('a fork with no pool must be refused')
        return {'refused': 'allocator'}

    def case_aliasing_without_a_fork_is_refused():
        generator = random.Random(11)
        programs = {'a': _Program(1, generator, 8), 'b': _Program(1, generator, 8)}
        shared = {'block_rows': 4,
                  'operands': [{'operand': operand, 'blocks': 1, 'blocks_at_capacity': 6,
                                'row_shape': (2,), 'row_elements': 2, 'row_bytes': 8,
                                'dtype': torch.float32, 'device': torch.device('cpu'),
                                'axis': 0, 'rows': 1} for operand in CAPACITY]}
        allocator = paged_state.BlockAllocator(shared)
        blocks = {name: {operand: 0 for operand in CAPACITY} for name in ('a', 'b')}
        try:
            batch_paging.batch_block_table(programs, 4, blocks=blocks, allocator=allocator)
        except ValueError as error:
            assert 'claimed by both' in str(error), f'name the aliasing: {error}'
        else:
            raise AssertionError('two sequences on one block without a fork must be refused')
        return {'refused': 'claimed by both'}

    def case_claim_keeps_the_id_out_of_the_free_list():
        allocator, _batch = build(forks=True)
        target = allocator.write('b', 'permute', 0, torch.tensor([[1.0, 1.0]]), at=0)
        expect(target, 1, 'the copy took the lowest genuinely free block')
        expect(allocator.free_blocks('permute'), 4, 'exactly one block was consumed')
        expect(allocator.pools['permute'][target][0].tolist(), [1.0, 1.0],
               'the copy holds the write')
        expect(allocator.refcount('permute', target), 1,
               'the copy is private to the writer')
        return {'copy': target}

    return (
        ('batch_fork_shares_the_prefix', case_batch_fork_shares_the_prefix),
        ('batch_write_copies_one_block', case_batch_write_copies_one_block),
        ('batch_fork_needs_a_pool', case_batch_fork_needs_a_pool),
        ('aliasing_without_a_fork_is_refused', case_aliasing_without_a_fork_is_refused),
        ('claim_keeps_the_id_out_of_the_free_list', case_claim_keeps_the_id_out_of_the_free_list),
    )

def view_cases():
    def build():
        allocator = paged_state.BlockAllocator(table(capacity=8, blocks=4))
        allocator.acquire('parent', table(capacity=8, blocks=4))
        for position in range(4):
            for offset in range(BLOCK_ROWS):
                allocator.write('parent', 'kv', position,
                                torch.tensor([[float(position)] * 2]), at=offset)
        entry = {'operand': 'kv', 'slots': allocator.page_table('parent')['kv'],
                 'rows': 4 * BLOCK_ROWS, 'row_shape': (2,), 'axis': 0}
        return allocator, entry

    def case_contiguous_run_reads_as_a_view():
        allocator, entry = build()
        view, is_view = paged_state.bank_view(allocator.pools, entry)
        assert is_view, 'a contiguous run must read as a view, not a copy'
        expect(view.untyped_storage().data_ptr(),
               allocator.pools['kv'].untyped_storage().data_ptr(),
               'the view shares the pool storage')
        gathered = paged_state.gather(None, entry, allocator.pools)
        assert exact_claims.same_storage_view(view, gathered), 'view and gather disagree'
        return {'slots': entry['slots'], 'is_view': is_view}

    def case_copy_ends_the_view():
        allocator, entry = build()
        allocator.fork('parent', 'child', keep={'kv': 4})
        result = allocator.write('child', 'kv', 1, torch.tensor([[9.0, 9.0]]), at=0)
        after = dict(entry, slots=allocator.page_table('child')['kv'])
        assert [result] and after['slots'] != entry['slots'], 'the write must copy a block'
        tensor, is_view = paged_state.bank_view(allocator.pools, after)
        assert not is_view, ('a page table broken by a copy must be gathered, not viewed '
                             f'as a run: {after["slots"]}')
        gathered = paged_state.gather(None, after, allocator.pools)
        assert exact_claims.same_storage_view(tensor, gathered), \
            'gather path disagrees with itself'
        expect(tensor[BLOCK_ROWS].tolist(), [9.0, 9.0], 'the written row is in the copy')
        return {'slots': after['slots'], 'copy': result}

    return (
        ('contiguous_run_reads_as_a_view', case_contiguous_run_reads_as_a_view),
        ('copy_ends_the_view', case_copy_ends_the_view),
    )

CASES = (
    ('fork_allocates_nothing', case_fork_allocates_nothing),
    ('fork_keeps_a_prefix', case_fork_keeps_a_prefix),
    ('first_write_diverges', case_first_write_diverges),
    ('second_write_copies_nothing', case_second_write_copies_nothing),
    ('parent_write_diverges_too', case_parent_write_diverges_too),
    ('unshared_write_is_in_place', case_unshared_write_is_in_place),
    ('copy_without_a_block_refused', case_copy_without_a_block_refused),
    ('reclaim_keeps_the_shared_block', case_reclaim_keeps_the_shared_block),
    ('write_past_the_block_refused', case_write_past_the_block_refused),
) + batch_cases() + view_cases()

def acceptance():
    allocator = build()
    parent_before = allocator.page_table('parent')['kv']
    digests_before = {slot: allocator.fingerprint('kv', slot) for slot in parent_before}
    shared = allocator.fork('parent', 'child')['kv']
    allocator.write('child', 'kv', 0, torch.tensor([[99.0, 98.0]], dtype=torch.float32), at=1)
    parent_after = allocator.page_table('parent')['kv']
    child_after = allocator.page_table('child')['kv']
    repointed = [slot for slot, (was, now) in enumerate(zip(shared, child_after)) if was != now]
    original = shared[repointed[0]] if repointed else None
    copy = child_after[repointed[0]] if repointed else None
    facts = {
        'shared_blocks_after_fork': shared,
        'child_table_matches_parent_after_fork': list(shared) == list(parent_before),
        'slots_repointed': repointed,
        'parent_blocks_unchanged': parent_after == parent_before and all(
            allocator.fingerprint('kv', slot) == digests_before[slot] for slot in parent_before),
        'copy_holders': {'original': sorted(allocator.holders('kv', original)) if original is not None else [],
                         'copy': sorted(allocator.holders('kv', copy)) if copy is not None else []},
    }
    checks = [
        ("the fork shares the parent's blocks", facts["child_table_matches_parent_after_fork"]),
        ('one write repoints exactly one slot', len(repointed) == 1),
        ("the parent's blocks did not move", facts["parent_blocks_unchanged"]),
        ("the original is the parent's alone", facts["copy_holders"]["original"] == ["parent"]),
        ("the copy is the child's alone", facts["copy_holders"]["copy"] == ["child"]),
    ]
    broken = [name for name, held in checks if not held]
    report = {'proven': not broken, **facts}
    if broken:
        report['contradicted'] = broken[0]
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'prefix-fork-cow.json')
    parser.add_argument('--acceptance', action='store_true',
                        help='print the fork/copy claim as a reading and exit on it, instead '
                             'of writing the case artifact')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.acceptance:
        report = acceptance()
        if '--output' in sys.argv:
            Path(args.output).write_text(json.dumps({
                'case_count': 1, 'passed': 1 if report['proven'] else 0,
                'cases': [{'case': 'acceptance',
                           'status': 'passed' if report['proven'] else 'failed'}],
                'case_sources': {'acceptance': 'prefix_fork_cow.py'},
                'regenerable': True,
                'failures': [] if report['proven'] else [report.get('contradicted')],
                **report}, indent=1) + '\n')
        print(json.dumps(report, indent=1))
        return 0 if report['proven'] else 1
    cases = [case(name, fn) for name, fn in CASES]
    failed = [entry for entry in cases if not entry['passed']]
    record = {'cases': cases, 'case_count': len(cases), 'check_count': len(cases),
              'case_sources': {case['case']: 'literate' for case in cases}, 'regenerable': True,
              'checks_passed': len(cases) - len(failed),
              'passed': len(cases) - len(failed),
              'failures': [f"{entry['case']}: {entry['detail']}" for entry in failed][:3]}
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'case_count': record['case_count'],
                      'checks_passed': record['checks_passed'],
                      'passed': record['passed'], 'failures': record['failures']}, indent=2))
    return 0 if not failed else 1

if __name__ == '__main__':
    sys.exit(main())
