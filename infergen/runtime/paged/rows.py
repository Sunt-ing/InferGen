"""PagedRows, batch block tables, and Triton device property helpers."""
import itertools
import math

import torch

from infergen.state import gather


from infergen.runtime.paged.allocator import (
    _zeros_pool,
    block_table,
    scatter,
    page_plan,
)

class PagedRows:

    def __init__(self, row_shape, block_rows, dtype=None):
        self.row_shape, self.block_rows = tuple(int(s) for s in row_shape), int(block_rows)
        if self.block_rows < 1:
            raise ValueError(f'block_rows must be positive, got {block_rows}')
        self.row_elements, self.dtype, self.buffer = math.prod(self.row_shape), dtype, None
        self._block_elems = self.block_rows * self.row_elements

    def attach(self, buffer):
        if buffer.ndim != 1:
            raise ValueError(f'a page buffer is flat, got {buffer.ndim} dimension(s)')
        if buffer.numel() % self._block_elems:
            raise ValueError(f'page buffer of {buffer.numel()} element(s) is not a whole number of {self.block_rows}-row blocks of {self.row_elements} element(s)')
        if self.dtype is not None and buffer.dtype != self.dtype:
            raise ValueError(f'page buffer dtype {buffer.dtype} is not {self.dtype}')
        self.buffer = buffer
        return self

    def _require(self):
        if self.buffer is None:
            raise ValueError('no page buffer is attached')
        return self.buffer

    def _slice(self, slot, offset):
        if not 0 <= offset < self.block_rows:
            raise IndexError(f'row offset {offset} outside a block of {self.block_rows}')
        start = (slot * self.block_rows + offset) * self.row_elements
        return start, start + self.row_elements

    def write(self, slot, offset, row):
        row = row.reshape(-1)
        if tuple(row.shape) != (self.row_elements,):
            raise ValueError(f'row has {row.numel()} element(s), the operand holds {self.row_elements}')
        start, stop = self._slice(slot, offset)
        buf = self._require()
        with torch.no_grad():
            buf[start:stop] = row.to(buf.dtype)
        return self

    def read(self, slot, offset):
        start, stop = self._slice(slot, offset)
        return self._require()[start:stop].clone().reshape(self.row_shape)

    def blocks(self):
        return 0 if self.buffer is None else self.buffer.numel() // self._block_elems

def spec_for(entry):
    kind = entry['kind']
    if kind == 'append':
        spec, rows, reason = 'full_attention', entry['capacity_rows'], 'a growing prefix is what FullAttentionSpec sizes'
    elif kind == 'ring' and entry['capacity_rows'] <= 1:
        spec, rows, reason = 'transient', 1, 'a one-row operand is produced and read in the same step; it needs no page'
    elif kind == 'ring':
        spec, rows, reason = 'sliding_window', entry['capacity_rows'], f'a ring of {entry["capacity_rows"]} row(s) is a fixed band'
    else:
        spec, rows, reason = None, entry['rows'], f'unknown retention kind {kind!r}'
    return {'operand': entry['operand'], 'spec': spec, 'block_size': None, 'rows': rows, 'reason': reason}

def plan_specs(plan):
    operands = [spec_for(e) for e in plan['operands']]
    unsupported = [e for e in operands if e['spec'] is None]
    return {'committed': plan['committed'], 'block_size': plan['block_rows'], 'operands': operands,
            'unsupported': unsupported, 'inner_state_bytes': plan['unblocked_bytes'], 'fork_free': not unsupported}

def specs_for_program(program, block_rows=16, committed=None):
    return plan_specs(page_plan(program, block_rows=block_rows, committed=committed))

def _expand_slots(supply, want):
    return list(range(supply, supply + want)) if isinstance(supply, int) else list(supply)

def batch_block_table(programs, block_rows, *, blocks=None, allocator=None, forks=None):
    names = list(programs)
    if not names:
        raise ValueError('A batch needs at least one sequence')
    limits = {getattr(programs[n], 'max_length', None) for n in names}
    if len(limits) != 1:
        raise ValueError(f'Batch sequences were captured with different length domains: {sorted(map(str, limits))}')
    tables = {n: block_table(programs[n], block_rows) for n in names}
    operands = [e['operand'] for e in tables[names[0]]['operands']]
    for name in names[1:]:
        if [e['operand'] for e in tables[name]['operands']] != operands:
            raise ValueError(f'{name}: batch sequences expose different bank slots than {names[0]!r}')
    if forks and allocator is None:
        raise ValueError('a fork needs the pool that owns the ids it shares; pass `allocator=` so the write path can copy a shared block')
    if forks:
        taken = {n for n in names if n not in forks}
        for child, (parent, _keep) in forks.items():
            if child not in names:
                raise ValueError(f'forks names {child!r}, which is not in this batch')
            if parent not in taken:
                raise ValueError(f'{child}: forks {parent!r}, which must be a batch sequence that is not itself a fork')
            if blocks and child in blocks:
                raise ValueError(f'{child}: a fork borrows its prefix; it cannot also be given block ids of its own')
        blocks = _forked_blocks(tables, blocks, names, forks)
    given = _external_slots(tables, blocks, names, forks)
    base, entries = {op: 0 for op in operands}, {n: [] for n in names}
    for name in names:
        for entry in tables[name]['operands']:
            op = entry['operand']
            if given is None:
                first = base[op]
                slots, base[op] = list(range(first, first + entry['blocks'])), first + entry['blocks_at_capacity']
            else:
                slots = given[name][op]
                first = slots[0] if slots else 0
                base[op] = max(base[op], max(slots, default=-1) + 1)
            entries[name].append(dict(entry, slots=slots, block_base=first))
    if allocator is not None:
        for name in names:
            allocator.claim(name, {e['operand']: e['slots'] for e in entries[name]})
    committed = [int(programs[n].position) for n in names]
    return {
        'block_rows': block_rows, 'sequences': names,
        'tables': {n: {'block_rows': block_rows, 'operands': entries[n]} for n in names},
        'operand_blocks': dict(base), 'external_blocks': given is not None,
        'committed': dict(zip(names, committed)), 'seq_lens': committed,
        'query_start_loc': list(itertools.accumulate(committed, initial=0)),
    }

def _forked_blocks(tables, blocks, names, forks):
    if blocks is None:
        raise ValueError("a fork needs the parent's ids, so it needs `blocks=` for the parent as well")
    counts = {n: {e['operand']: e['blocks'] for e in tables[n]['operands']} for n in names}
    resolved = {n: {op: _expand_slots(s, counts[n][op]) for op, s in blocks[n].items()}
                for n in names if n in blocks}
    for child, (parent, keep) in forks.items():
        if (parent_ids := resolved.get(parent)) is None:
            raise ValueError(f'{child}: {parent!r} was not given block ids, so the fork has no ids to borrow; pass `blocks=` for the parent too')
        borrowed = {}
        for op, slots in parent_ids.items():
            want = counts[child][op]
            keep_count = want if keep is None else keep
            if not 1 <= keep_count <= min(want, len(slots)):
                raise ValueError(f'{child}:{op} keeps 1..{min(want, len(slots))} block(s) of {parent!r}, {keep_count} was asked for')
            borrowed[op] = slots[:keep_count]
        resolved[child] = borrowed
    return resolved

def _external_slots(tables, blocks, names, forks=None):
    if blocks is None:
        return None
    extra, missing = sorted(set(blocks) - set(names)), sorted(set(names) - set(blocks))
    if extra or missing:
        raise ValueError(f'External block ids cover {sorted(blocks)}, the batch is {names}: missing {missing}, unexpected {extra}')
    resolved, owner = {}, {}
    for name in names:
        per_operand, resolved[name] = blocks[name], {}
        for entry in tables[name]['operands']:
            op, want = entry['operand'], entry['blocks']
            if op not in per_operand:
                raise ValueError(f'{name}: no block ids given for operand {op!r}')
            slots = _expand_slots(per_operand[op], want)
            if len(slots) != want:
                raise ValueError(f'{name}:{op} holds {want} block(s) of rows, {len(slots)} id(s) given: {slots}')
            if len(set(slots)) != len(slots):
                raise ValueError(f'{name}:{op} repeats a block id: {slots}')
            for slot in slots:
                if slot < 0:
                    raise ValueError(f'{name}:{op} got a negative block id {slot}')
                holder = owner.get((op, slot))
                if holder is not None and holder != name and (forks or {}).get(name, (None, None))[0] != holder:
                    raise ValueError(f'{op} block {slot} is claimed by both {holder!r} and {name!r}')
                owner[(op, slot)] = name
            resolved[name][op] = slots
        extra_ops = sorted(set(per_operand) - {e['operand'] for e in tables[name]['operands']})
        if extra_ops:
            raise ValueError(f'{name}: block ids named operands the table does not have: {extra_ops}')
    return resolved

def allocate_batch(batch):
    pools = {}
    for name in batch['sequences']:
        for e in batch['tables'][name]['operands']:
            op = e['operand']
            if op not in pools:
                pools[op] = _zeros_pool(batch['operand_blocks'][op], batch['block_rows'], e)
    return pools

def scatter_batch(programs, batch, pools):
    for name in batch['sequences']:
        scatter(programs[name], batch['tables'][name], pools)
    return pools

def gather_batch(programs, batch, pools):
    return {name: {e['operand']: gather(batch['tables'][name], e, pools)
                   for e in batch['tables'][name]['operands']} for name in batch['sequences']}

from infergen.kernels.device import (
    _HAS_TRITON,
    device_sm_count as _device_sm_count,
    device_smem_optin as _device_smem_optin,
    tl as _tl,
    triton as _triton,
)


