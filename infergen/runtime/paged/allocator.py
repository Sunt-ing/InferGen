"""BlockAllocator, pool transactions, and block page planning."""
import bisect
import math

import torch

from infergen.state import gather, iter_tensors


def _zeros_pool(count, block_rows, entry):
    return torch.zeros((count, block_rows) + tuple(entry['row_shape']),
                       dtype=entry['dtype'], device=entry['device'])

def _row_geometry(tensor, axis):
    row_shape = tuple(int(s) for i, s in enumerate(tensor.shape) if i != axis)
    row_elements = math.prod(row_shape)
    return int(tensor.shape[axis]), row_shape, row_elements, row_elements * tensor.element_size()

def _capacity(program, name):
    limit = int(getattr(program, 'max_length', 0) or 0)
    if not limit:
        raise ValueError('Program reports no max_length, so a slot has no capacity')
    measures = {c.demand.get(f, ('prefix', 0))[0] for f, c in program.frontier_consumers[name]}
    if not measures:
        raise ValueError(f'Bank slot {name!r} has no history consumer to size it')
    capacity = program._bank_rows(name, limit)
    if 'prefix' in measures:
        if capacity != limit:
            raise ValueError(f'{name}: a prefix operand must hold {limit} row(s) at full length, the bank sizes it {capacity}')
        return capacity, 'append'
    if capacity > limit:
        raise ValueError(f'{name}: ring slot holds {capacity} row(s) at full length')
    return capacity, 'ring'

def block_table(program, block_rows=16, committed=None):
    if block_rows < 1:
        raise ValueError(f'block_rows must be positive, got {block_rows}')
    committed = program.position if committed is None else committed
    if committed != program.position:
        raise ValueError(f'Block table describes the live state at {program.position} committed tokens, not {committed}')
    entries = []
    for name, tensor in program.bank.items():
        axis = program.bank_axes[name]
        rows, row_shape, row_elements, row_bytes = _row_geometry(tensor, axis)
        capacity_rows, kind = _capacity(program, name)
        expected_rows = committed if kind == 'append' else min(capacity_rows, committed)
        if rows != expected_rows:
            desc = 'an append slot' if kind == 'append' else f'a ring of {capacity_rows}'
            raise ValueError(f'{name}: bank holds {rows} row(s), {desc} at {committed} committed tokens holds {expected_rows}')
        write_index = committed if kind == 'append' else min(committed, capacity_rows - 1)
        if write_index > capacity_rows:
            raise ValueError(f'{name}: write index {write_index} outside capacity {capacity_rows}')
        full = kind == 'append' and write_index == capacity_rows
        blocks_now = math.ceil(rows / block_rows) if rows else 0
        blocks_at_cap = math.ceil(capacity_rows / block_rows) if capacity_rows else 0
        padded_rows = blocks_now * block_rows - rows
        entries.append({
            'operand': name, 'axis': axis, 'row_shape': row_shape, 'row_elements': row_elements,
            'row_bytes': row_bytes, 'dtype': tensor.dtype, 'dtype_name': str(tensor.dtype), 'kind': kind,
            'rows': rows, 'capacity_rows': capacity_rows, 'block_rows': block_rows, 'blocks': blocks_now,
            'blocks_at_capacity': blocks_at_cap, 'slots': list(range(blocks_now)),
            'write_block': None if full else write_index // block_rows,
            'write_offset': None if full else write_index % block_rows,
            'write_index': None if full else write_index, 'full': full, 'device': tensor.device,
            'retained_bytes': rows * row_bytes, 'allocated_bytes': blocks_now * block_rows * row_bytes,
            'padded_rows': padded_rows, 'padded_bytes': padded_rows * row_bytes,
        })
    unblocked = (
        sum(t.numel() * t.element_size() for s in program.states.values() for t in iter_tensors(s))
        + sum(t.numel() * t.element_size() for ring in program.row_rings.values() for row in ring for t in iter_tensors(row))
    )
    paged_retained = sum(e['retained_bytes'] for e in entries)
    paged_allocated = sum(e['allocated_bytes'] for e in entries)
    resident = sum(t.numel() * t.element_size() for t in program.retained_tensors())
    if paged_retained + unblocked != resident:
        raise ValueError(f'Block table accounts {paged_retained + unblocked} B but the runtime holds {resident} B: the table and the state disagree')
    return {
        'committed': committed, 'block_rows': block_rows, 'operands': entries, 'unblocked_bytes': unblocked,
        'paged_retained_bytes': paged_retained, 'paged_allocated_bytes': paged_allocated,
        'padded_bytes': paged_allocated - paged_retained, 'resident_bytes': resident,
        'allocated_bytes': paged_allocated + unblocked, 'blocks': sum(e['blocks'] for e in entries),
        'blocks_at_capacity': sum(e['blocks_at_capacity'] for e in entries), 'blockable': bool(entries),
    }

def allocate(table, *, at_capacity=False):
    return {e['operand']: _zeros_pool(e['blocks_at_capacity'] if at_capacity else e['blocks'], table['block_rows'], e)
            for e in table['operands']}

def scatter(program, table, pools):
    if set(pools) != {e['operand'] for e in table['operands']}:
        raise ValueError('Pool set does not match the block table')
    br = table['block_rows']
    for entry in table['operands']:
        name = entry['operand']
        rows, pool = torch.movedim(program.bank[name], entry['axis'], 0), pools[name]
        for logical, physical in enumerate(entry['slots']):
            start = logical * br
            count = min(br, entry['rows'] - start)
            if count <= 0:
                break
            pool[physical, :count] = rows[start:start + count]
    return pools

def round_trip(program, table, *, slots=None, at_capacity=False):
    if slots is not None:
        table = permute(table, slots)
    pools = allocate(table, at_capacity=at_capacity)
    scatter(program, table, pools)
    return {e['operand']: gather(table, e, pools) for e in table['operands']}

def permute(table, slots):
    entries = []
    for entry in table['operands']:
        name = entry['operand']
        if name not in slots:
            raise ValueError(f'No slot permutation given for {name!r}')
        taken = list(slots[name])
        if sorted(taken) != list(range(entry['blocks'])):
            raise ValueError(f'{name}: slots must permute exactly {list(range(entry["blocks"]))}, got {taken}')
        entries.append(dict(entry, slots=taken))
    extra = sorted(set(slots) - {e['operand'] for e in table['operands']})
    if extra:
        raise ValueError(f'Slot permutations named operands the table does not have: {extra}')
    return dict(table, operands=entries)

class _PoolTransaction:
    __slots__ = ('_alloc', '_request', '_append_only', '_tx')

    def __init__(self, alloc, request, append_only):
        self._alloc = alloc
        self._request = request
        self._append_only = append_only
        self._tx = None

    def __enter__(self):
        alloc, req, append_only = self._alloc, self._request, self._append_only
        stack = alloc._transactions.setdefault(req, [])
        if append_only:
            tx = (True, {})
        else:
            pages = alloc.page_table(req)
            tx = (False, pages, {op: set(ids) for op, ids in pages.items()}, [])
        self._tx = tx
        stack.append(tx)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        alloc, req, append_only, tx = self._alloc, self._request, self._append_only, self._tx
        try:
            if exc_type is not None:
                if append_only:
                    for op, orig_slots in tx[1].items():
                        if (cur := list(alloc._pages[op].get(req, ()))):
                            alloc.release(req, {op: cur})
                        if orig_slots:
                            alloc.claim(req, {op: orig_slots})
                else:
                    alloc.reclaim(req)
                    if tx[1]:
                        alloc.claim(req, tx[1])
                    for name, slot, at, value in reversed(tx[3]):
                        alloc.pools[name][slot, at:at + value.shape[0]].copy_(value)
                        alloc._slot_versions[name][slot] += 1
                        alloc._set_pool_version(name, alloc.pools[name]._version)
                        alloc._bump_seq(req, name)
        finally:
            stack = alloc._transactions.get(req)
            if stack:
                stack.pop()
                if not stack:
                    del alloc._transactions[req]
        return False


class BlockAllocator:

    def __init__(self, table, blocks=None):
        self.block_rows = table['block_rows']
        operands = [e['operand'] for e in table['operands']]
        extra = sorted(set(blocks or ()) - set(operands))
        if extra:
            raise ValueError(f'blocks names operands the pool does not have: {extra}')
        blocks = blocks or {}
        self._capacity, self._free, self._refs, self.pools = {}, {}, {}, {}
        self._pages, self._transactions = {}, {}
        self._pool_versions, self._slot_versions, self._req_seq, self._page_seq = {}, {}, {}, {}
        self._req_total_seq, self._op_idx, self._pool_ver_list = {}, {}, []
        for idx, entry in enumerate(table['operands']):
            op, count = entry['operand'], blocks.get(entry['operand'], entry['blocks_at_capacity'])
            self._capacity[op], self._free[op], self._pages[op] = count, list(range(count)), {}
            self._refs[op], self._slot_versions[op] = [set() for _ in range(count)], [0] * count
            pool_t = _zeros_pool(count, self.block_rows, entry)
            self.pools[op] = pool_t
            ver = pool_t._version
            self._pool_versions[op] = ver
            self._op_idx[op] = idx
            self._pool_ver_list.append(ver)

    def _set_pool_version(self, operand, ver):
        self._pool_versions[operand] = ver
        self._pool_ver_list[self._op_idx[operand]] = ver

    def _bump_seq(self, request, operand, *, page_changed=False):
        key = (request, operand)
        self._req_seq[key] = self._req_seq.get(key, 0) + 1
        self._req_total_seq[request] = self._req_total_seq.get(request, 0) + 1
        if page_changed:
            self._page_seq[key] = self._page_seq.get(key, 0) + 1

    def _record_tx_page(self, request, operand):
        stack = self._transactions.get(request)
        if not stack:
            return
        cur = self._pages[operand].get(request)
        for tx in stack:
            if tx[0] and operand not in tx[1]:
                tx[1][operand] = list(cur) if cur else []

    def _check_pool_version(self, operand):
        if self.pools[operand]._version != self._pool_versions[operand]:
            raise ValueError('Pooled state was modified outside allocator writes')

    def capacity(self, operand):
        return self._capacity[self._operand(operand)]

    def free_blocks(self, operand):
        return len(self._free[self._operand(operand)])

    def _operand(self, operand):
        if operand not in self._capacity:
            raise ValueError(f'the pool does not have operand {operand!r}')
        return operand

    def _slot(self, operand, slot):
        if not 0 <= slot < self._capacity[operand]:
            raise ValueError(f'{operand} block {slot} is outside the pool of {self._capacity[operand]}')

    def _check_unheld(self, request, operand, tail):
        held = self._pages[operand].get(request)
        if held:
            raise ValueError(f'{request}:{operand} already holds {len(held)} block(s){tail}')

    def _check_slots(self, request, operand, raw_ids, unique_tail=None):
        self._operand(operand)
        ids = list(raw_ids)
        if unique_tail is not None and len(set(ids)) != len(ids):
            seen, repeated = set(), set()
            for s in ids:
                if s in seen:
                    repeated.add(s)
                else:
                    seen.add(s)
            raise ValueError(f'{request}:{operand} names block(s) {sorted(repeated)} more than once{unique_tail}')
        cap = self._capacity[operand]
        for slot in ids:
            if not 0 <= slot < cap:
                raise ValueError(f'{operand} block {slot} is outside the pool of {cap}')
        return ids

    def _take(self, operand, request, count):
        slots = self._free[operand][:count]
        del self._free[operand][:count]
        refs_op = self._refs[operand]
        for slot in slots:
            refs_op[slot].add(request)
        return slots

    def _bind_pages(self, request, operand, ids, *, remove_free=False):
        self._record_tx_page(request, operand)
        refs_op = self._refs[operand]
        if remove_free and ids:
            free = self._free[operand]
            to_remove = []
            for slot in ids:
                rs = refs_op[slot]
                if not rs:
                    to_remove.append(slot)
                rs.add(request)
            if to_remove and free:
                n_rem = len(to_remove)
                if (n_rem > 1 and to_remove[-1] - to_remove[0] == n_rem - 1
                        and all(to_remove[i] == to_remove[0] + i for i in range(1, n_rem))):
                    idx = bisect.bisect_left(free, to_remove[0])
                    if idx + n_rem <= len(free) and free[idx + n_rem - 1] == to_remove[-1]:
                        del free[idx:idx + n_rem]
                        to_remove = ()
                for slot in to_remove:
                    idx = bisect.bisect_left(free, slot)
                    if idx < len(free) and free[idx] == slot:
                        del free[idx]
        else:
            for slot in ids:
                refs_op[slot].add(request)
        self._pages[operand][request] = list(ids)
        self._bump_seq(request, operand, page_changed=True)

    def acquire(self, request, table):
        if table['block_rows'] != self.block_rows:
            raise ValueError(f"table block_rows {table['block_rows']} does not match the pool's {self.block_rows}")
        for entry in table['operands']:
            op = self._operand(entry['operand'])
            self._check_unheld(request, op, '; acquisition would overwrite its page table')
            free = len(self._free[op])
            if entry['blocks'] > free:
                raise ValueError(f'{request}: {op} needs {entry["blocks"]} block(s), the pool has {free} of {self._capacity[op]} free')
        entries = []
        for entry in table['operands']:
            op = entry['operand']
            self._record_tx_page(request, op)
            self._pages[op][request] = self._take(op, request, entry['blocks'])
            self._bump_seq(request, op, page_changed=True)
            entries.append(dict(entry, slots=list(self._pages[op][request])))
        return dict(table, operands=entries)

    def share(self, request, slots):
        checked = []
        for op, raw_ids in slots.items():
            ids = self._check_slots(request, op, raw_ids)
            self._check_unheld(request, op, ', so it cannot share a prefix')
            holders = {name for slot in ids for name in self._refs[op][slot]}
            if not holders:
                raise ValueError(f'{op} block(s) {ids} have no holder, so they cannot be shared by {request!r}')
            if not any(self._pages[op][name][:len(ids)] == ids for name in sorted(holders)):
                raise ValueError(f'{request}: {op} blocks {ids} are not the leading blocks of any holder, holders are {sorted(holders)}')
            checked.append((op, ids))
        for op, ids in checked:
            self._bind_pages(request, op, ids)
        return dict(checked)

    def free_run(self, operand, count):
        free = self._free[self._operand(operand)]
        if count <= 0:
            return []
        for i in range(len(free) - count + 1):
            if free[i + count - 1] - free[i] == count - 1:
                return free[i:i + count]
        return None

    def claim(self, request, slots):
        checked = []
        for op, raw_ids in slots.items():
            ids = self._check_slots(request, op, raw_ids, ', and a page table addresses a block once')
            if not ids:
                raise ValueError(f'{request}:{op} was claimed with no block')
            self._check_unheld(request, op, ', so it cannot claim more without a release')
            checked.append((op, ids))
        for op, ids in checked:
            self._bind_pages(request, op, ids, remove_free=True)
        return {op: list(ids) for op, ids in checked}

    def fork(self, parent, child, *, keep=None):
        pages = self.page_table(parent)
        if not pages:
            raise ValueError(f'{parent!r} holds no blocks, so there is no prefix to fork')
        wanted = dict(keep) if keep is not None else {op: len(ids) for op, ids in pages.items()}
        extra = sorted(set(wanted) - set(pages))
        if extra:
            raise ValueError(f'{parent!r} holds no blocks of {extra}, so they cannot be kept')
        slots = {}
        for op, count in wanted.items():
            ids = pages[op]
            if not 1 <= count <= len(ids):
                raise ValueError(f'{op}: a fork keeps 1..{len(ids)} block(s) of {parent!r}, {count} was asked for')
            slots[op] = ids[:count]
        if not slots:
            raise ValueError(f'the fork of {parent!r} would share no block')
        return self.share(child, slots)

    def _cow_slot(self, request, operand, pages, slot, old, refs_old, block, *, copy_old=True):
        if not self._free[operand]:
            raise ValueError(f'{request}:{operand} block {old} is read by {sorted(refs_old)} and the pool has no free block, so a copy-on-write cannot be placed')
        if self._transactions.get(request):
            self._record_tx_page(request, operand)
        target = self._take(operand, request, 1)[0]
        if copy_old:
            block[target].copy_(block[old])
        pages[slot] = target
        refs_old.discard(request)
        if not refs_old:
            bisect.insort(self._free[operand], old)
        return target

    def _write_partial_block(self, request, operand, pages, blk, start_off, src_rows, block, refs_op, vers, tx_stack, has_full_tx):
        old = pages[blk]
        refs_old = refs_op[old]
        diverged = len(refs_old) > 1
        if diverged:
            target = self._cow_slot(request, operand, pages, blk, old, refs_old, block)
        else:
            target = old
            if has_full_tx:
                self._tx_backup(tx_stack, operand, old, start_off, src_rows.shape[0], block)
        block[target, start_off:start_off + src_rows.shape[0]].copy_(src_rows)
        vers[target] += 1
        return diverged

    def _return_freed_slots(self, request, operand, slots):
        refs_op, free_op, newly_freed = self._refs[operand], self._free[operand], []
        for slot in slots:
            rs = refs_op[slot]
            rs.discard(request)
            if not rs:
                newly_freed.append(slot)
        if len(newly_freed) == 1:
            bisect.insort(free_op, newly_freed[0])
        elif newly_freed:
            free_op.extend(newly_freed)
            free_op.sort()
        return newly_freed

    @staticmethod
    def _tx_backup(tx_stack, operand, old, at, n_rows, block):
        for tx in tx_stack:
            if not tx[0] and old in tx[2].get(operand, ()):
                tx[3].append((operand, old, at, block[old, at:at + n_rows].clone()))

    def write(self, request, operand, slot, rows, *, at=0):
        self._operand(operand)
        pages = self._pages[operand].get(request)
        if not pages:
            raise ValueError(f'{request}:{operand} holds no block(s), so it has nothing at slot {slot} to write')
        if not 0 <= slot < len(pages):
            raise ValueError(f'{request}:{operand} addresses {len(pages)} block(s), slot {slot} is outside them')
        if not isinstance(rows, torch.Tensor):
            rows = torch.as_tensor(rows)
        block, n_rows = self.pools[operand], rows.shape[0]
        if at < 0 or self.block_rows - n_rows < at:
            raise ValueError(f'writing {n_rows} row(s) at {at} needs a block of at least {at + n_rows}, the pool holds {self.block_rows}')
        if rows.shape[1:] != block.shape[2:]:
            raise ValueError(f'{operand} rows are {tuple(block.shape[2:])}, the write carries {tuple(rows.shape[1:])}')
        self._check_pool_version(operand)
        old = pages[slot]
        refs_old = self._refs[operand][old]
        diverged = len(refs_old) > 1
        target = self._cow_slot(request, operand, pages, slot, old, refs_old, block) if diverged else old
        if not diverged and (tx_stack := self._transactions.get(request)):
            self._tx_backup(tx_stack, operand, old, at, n_rows, block)
        block[target, at:at + n_rows].copy_(rows)
        self._slot_versions[operand][target] += 1
        self._set_pool_version(operand, block._version)
        self._bump_seq(request, operand, page_changed=diverged)
        return target

    def write_one(self, request, operand, slot, row, at):
        """Fast single-row write taking `row` of shape `block.shape[2:]` (no leading row axis)."""
        pages, block = self._pages[operand][request], self.pools[operand]
        if block._version != self._pool_versions[operand]:
            raise ValueError('Pooled state was modified outside allocator writes')
        old = pages[slot]
        refs_old = self._refs[operand][old]
        diverged = len(refs_old) > 1
        target = self._cow_slot(request, operand, pages, slot, old, refs_old, block) if diverged else old
        if not diverged and (tx_stack := self._transactions.get(request)):
            self._tx_backup(tx_stack, operand, old, at, 1, block)
        block[target, at].copy_(row)
        self._slot_versions[operand][target] += 1
        ver = block._version
        self._pool_versions[operand] = ver
        self._pool_ver_list[self._op_idx[operand]] = ver
        key = (request, operand)
        self._req_seq[key] = self._req_seq.get(key, 0) + 1
        self._req_total_seq[request] = self._req_total_seq.get(request, 0) + 1
        if diverged:
            self._page_seq[key] = self._page_seq.get(key, 0) + 1
        return target

    def write_chunk(self, request, operand, start_row, moved_rows):
        """Write contiguous logical rows starting at `start_row`, grouping private contiguous blocks."""
        self._operand(operand)
        if not isinstance(moved_rows, torch.Tensor):
            moved_rows = torch.as_tensor(moved_rows)
        count = int(moved_rows.shape[0])
        if count <= 0:
            return
        if start_row < 0:
            raise ValueError(f'start_row must be nonnegative, got {start_row}')
        pages, br = self._pages[operand].get(request), self.block_rows
        start_blk, start_off = divmod(start_row, br)
        end_blk = (start_row + count + br - 1) // br
        if not pages or end_blk > len(pages):
            raise ValueError(f'{request}:{operand} addresses {len(pages) if pages else 0} block(s), write needs up to block {end_blk - 1}')
        block = self.pools[operand]
        if moved_rows.shape[1:] != block.shape[2:]:
            raise ValueError(f'{operand} rows are {tuple(block.shape[2:])}, the write carries {tuple(moved_rows.shape[1:])}')
        self._check_pool_version(operand)
        refs_op, vers = self._refs[operand], self._slot_versions[operand]
        tx_stack = self._transactions.get(request)
        has_full_tx = bool(tx_stack and any(not tx[0] for tx in tx_stack))
        pos, blk, any_diverged = 0, start_blk, False

        if start_off > 0:
            take = min(br - start_off, count)
            if self._write_partial_block(request, operand, pages, blk, start_off, moved_rows[:take], block, refs_op, vers, tx_stack, has_full_tx):
                any_diverged = True
            pos, blk = take, blk + 1

        while count - pos >= br:
            old = pages[blk]
            refs_old = refs_op[old]
            if len(refs_old) > 1:
                target = self._cow_slot(request, operand, pages, blk, old, refs_old, block, copy_old=False)
                any_diverged = True
                block[target].copy_(moved_rows[pos:pos + br])
                vers[target] += 1
                pos += br
                blk += 1
                continue
            s0, run_len = old, 1
            while pos + (run_len + 1) * br <= count:
                nxt = pages[blk + run_len]
                if nxt == s0 + run_len and len(refs_op[nxt]) == 1:
                    run_len += 1
                else:
                    break
            if has_full_tx:
                for i in range(run_len):
                    self._tx_backup(tx_stack, operand, s0 + i, 0, br, block)
            n_rows = run_len * br
            if run_len == 1:
                block[s0].copy_(moved_rows[pos:pos + br])
            else:
                block[s0:s0 + run_len].copy_(moved_rows[pos:pos + n_rows].unflatten(0, (run_len, br)))
            for s in range(s0, s0 + run_len):
                vers[s] += 1
            pos += n_rows
            blk += run_len

        if pos < count:
            if self._write_partial_block(request, operand, pages, blk, 0, moved_rows[pos:count], block, refs_op, vers, tx_stack, has_full_tx):
                any_diverged = True

        self._set_pool_version(operand, block._version)
        self._bump_seq(request, operand, page_changed=any_diverged)

    def write_contiguous_init(self, request, operand, moved_rows):
        """Bulk-write initial contiguous rows into a freshly claimed private contiguous run."""
        count = moved_rows.shape[0]
        if count <= 0:
            return
        self._operand(operand)
        self._check_pool_version(operand)
        pages, br = self._pages[operand].get(request), self.block_rows
        need_blocks = -(-count // br)
        if (not pages or len(pages) < need_blocks or pages[need_blocks - 1] - pages[0] != need_blocks - 1
                or any(pages[i] != pages[0] + i or len(self._refs[operand][pages[i]]) != 1 for i in range(need_blocks))):
            self.write_chunk(request, operand, 0, moved_rows)
            return
        block, s0 = self.pools[operand], pages[0]
        full, rem = divmod(count, br)
        if full:
            block[s0:s0 + full].copy_(moved_rows[:full * br].unflatten(0, (full, br)))
        if rem:
            block[s0 + full, :rem].copy_(moved_rows[full * br:])
        vers = self._slot_versions[operand]
        for i in range(need_blocks):
            vers[s0 + i] += 1
        self._set_pool_version(operand, block._version)
        self._bump_seq(request, operand)

    def fingerprint(self, operand, slot):
        self._operand(operand)
        self._slot(operand, slot)
        t = self.pools[operand][slot].detach().cpu().contiguous()
        return {'operand': operand, 'slot': int(slot), 'dtype': str(t.dtype),
                'shape': list(t.shape), 'values': t.reshape(-1).tolist()}

    def request_fingerprint(self, request):
        table = self.page_table(request)
        return {op: [self.fingerprint(op, s) for s in table[op]] for op in sorted(table)} if table else None

    def release(self, request, slots):
        checked = {}
        for op, raw_ids in slots.items():
            ids = self._check_slots(request, op, raw_ids, ' in one release')
            refs_op = self._refs[op]
            for slot in ids:
                if request not in refs_op[slot]:
                    raise ValueError(f'{request}:{op} does not hold block {slot}, holders are {sorted(refs_op[slot])}')
            checked[op] = ids
        freed = {}
        for op, ids in checked.items():
            self._record_tx_page(request, op)
            pages = self._pages[op][request]
            if len(ids) == len(pages):
                pages.clear()
            elif len(ids) == 1:
                pages.remove(ids[0])
            elif ids:
                id_set = set(ids)
                pages[:] = [s for s in pages if s not in id_set]
            freed[op] = self._return_freed_slots(request, op, ids)
            self._bump_seq(request, op, page_changed=True)
        return freed

    def _check_resize(self, request, operand, count):
        self._operand(operand)
        if type(count) is not int or count < 0:
            raise ValueError('Block counts must be nonnegative integers')
        if count - len(self._pages[operand].get(request, ())) > len(self._free[operand]):
            raise ValueError(f'{request}:{operand} has insufficient free blocks')

    def _apply_resize(self, request, operand, count):
        pages = self._pages[operand].setdefault(request, [])
        n = len(pages)
        if count < n:
            self._record_tx_page(request, operand)
            dropped = pages[count:]
            del pages[count:]
            self._return_freed_slots(request, operand, dropped)
            self._bump_seq(request, operand, page_changed=True)
        elif count > n:
            self._record_tx_page(request, operand)
            pages.extend(self._take(operand, request, count - n))
            self._bump_seq(request, operand, page_changed=True)
        return pages

    def resize_one(self, request, operand, count):
        self._check_resize(request, operand, count)
        return self._apply_resize(request, operand, count)

    def resize(self, request, counts):
        for op, count in counts.items():
            self._check_resize(request, op, count)
        for op, count in counts.items():
            self._apply_resize(request, op, count)
        return self.page_table(request)

    def transaction(self, request, *, append_only=False):
        return _PoolTransaction(self, request, append_only)

    def reclaim(self, request):
        return self.release(request, self.page_table(request))

    def page_table(self, request):
        return {op: list(pages[request]) for op, pages in self._pages.items() if request in pages and pages[request]}

    def holders(self, operand, slot):
        self._operand(operand)
        self._slot(operand, slot)
        return tuple(sorted(self._refs[operand][slot]))

    def refcount(self, operand, slot):
        return len(self.holders(operand, slot))

    def snapshot(self):
        return {
            'block_rows': self.block_rows, 'capacity': dict(self._capacity),
            'free': {op: list(ids) for op, ids in self._free.items()},
            'refcount': {op: [len(n) for n in blks] for op, blks in self._refs.items()},
            'pages': {op: {name: list(ids) for name, ids in pages.items()} for op, pages in self._pages.items()},
        }

    _paged_sdpa_fn = None
    def paged_sdpa(self, owner, q, k_name, v_name, seq_len, scale, window, h_kv, head_dim, v_head_dim):
        fn = type(self)._paged_sdpa_fn
        if fn is None:
            from infergen.runtime.paged.sdpa import paged_sdpa as fn
            type(self)._paged_sdpa_fn = staticmethod(fn)
        return fn(owner, q, k_name, v_name, seq_len, scale, window, h_kv, head_dim, v_head_dim)

_PLAN_ENTRY_KEYS = (
    'block_rows', 'operand', 'kind', 'rows', 'capacity_rows', 'row_bytes', 'row_shape',
    'blocks', 'blocks_at_capacity', 'slots', 'write_block', 'write_offset', 'write_index',
    'retained_bytes', 'allocated_bytes', 'padded_bytes',
)

def page_plan(program, block_rows=16, committed=None, per_kind=None):
    if block_rows < 1:
        raise ValueError(f'block_rows must be positive, got {block_rows}')
    table = block_table(program, block_rows=block_rows, committed=committed)
    sizes, tables = {}, {block_rows: table}
    if per_kind is not None:
        for entry in table['operands']:
            size = per_kind(entry['kind'], entry['capacity_rows'])
            if size < 1:
                raise ValueError(f'{entry["operand"]}: block size {size} is not positive')
            sizes[entry['operand']] = size
            if size not in tables:
                tables[size] = block_table(program, block_rows=size, committed=committed)
    chosen = {e['operand']: e for sz, tbl in tables.items()
              for e in tbl['operands'] if sizes.get(e['operand'], block_rows) == sz}
    operands = [
        {**{k: e[k] for k in _PLAN_ENTRY_KEYS},
         'placement': {'ranks': 1, 'blocks_per_rank': e['blocks_at_capacity']},
         'waste': e['padded_bytes'] / e['allocated_bytes'] if e['allocated_bytes'] else 0.0}
        for e in chosen.values()
    ]
    retained = sum(e['retained_bytes'] for e in operands)
    allocated = sum(e['allocated_bytes'] for e in operands)
    unblocked = table['unblocked_bytes']
    return {
        'committed': table['committed'], 'block_rows': block_rows, 'per_kind': bool(sizes),
        'operands': operands, 'unblocked_bytes': unblocked, 'retained_bytes': retained,
        'allocated_bytes': allocated, 'padded_bytes': allocated - retained,
        'resident_bytes': retained + unblocked, 'blocks': sum(e['blocks'] for e in operands),
        'blocks_at_capacity': sum(e['blocks_at_capacity'] for e in operands),
        'waste': (allocated - retained) / (allocated + unblocked) if allocated + unblocked else 0.0,
    }

def shared_stride_overlap(plan):
    operands = plan['operands']
    if not operands:
        return {'stride_bytes': 0, 'overlap_bytes': 0, 'narrowest': None}
    stride = max(e['row_bytes'] for e in operands)
    narrowest = min(operands, key=lambda e: e['row_bytes'])
    return {'stride_bytes': stride, 'overlap_bytes': sum(e['rows'] * (stride - e['row_bytes']) for e in operands),
            'narrowest': narrowest['operand'], 'narrowest_row_bytes': narrowest['row_bytes']}
