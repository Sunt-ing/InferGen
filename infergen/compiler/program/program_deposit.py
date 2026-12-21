"""Program bank deposits, KV capacity sizing, retention accounting, and describe delegate."""
from __future__ import annotations

import math
from typing import Any

import torch

from infergen import state as paged_state
from infergen.compiler.analysis.stream_rules import stream_axis
from infergen.compiler.program.banks import Unattributable, layer_of
from infergen.compiler.program.context import measured_retention
from infergen.ir import RetentionEntry, recoverability_from_truncations, state_rule

_CUDA_KV_BUCKETS = (2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768)


class ProgramDepositManager:
    """Composed history-bank deposit, capacity planning, and retention introspection delegate for Program."""

    def __init__(self, program: Any) -> None:
        self.p = program

    @staticmethod
    def compat_kv_buf(buf, ref, axis: int, min_len: int = 0) -> bool:
        return (buf is not None and buf.is_contiguous() and buf.shape[axis] >= min_len
                and buf.dtype == ref.dtype and buf.device == ref.device and buf.ndim == ref.ndim
                and all(buf.shape[d] == ref.shape[d] for d in range(buf.ndim) if d != axis))

    @staticmethod
    def cuda_kv_bucket(min_cap: int, rows: int, max_length: int | None) -> int:
        cap = next((b for b in _CUDA_KV_BUCKETS if b >= min_cap), None)
        if cap is None:
            cap = ((min_cap + 8191) // 8192) * 8192
        if max_length is not None and max_length >= rows:
            cap = min(cap, max_length)
        return max(cap, rows)

    def initial_kv_cap(self, wlim: int | None, *, kv_meta=None) -> int:
        p = self.p
        if wlim is not None:
            cap = max(wlim + 512, wlim * 2, 2048)
            if p.max_length is not None:
                cap = min(cap, max(p.max_length, wlim + 1, 2))
            return max(2, cap)
        cap = 2048
        if p.max_length is not None:
            if p.max_length <= 4096:
                cap = max(p.max_length, 2)
            else:
                want = min(p.max_length, 8192)
                if kv_meta and p.input_device.type == 'cuda':
                    try:
                        free_bytes, _ = torch.cuda.mem_get_info(p.input_device)
                        row_bytes = sum(math.prod(sh) * torch.empty((), dtype=dt).element_size() for sh, dt, _ in kv_meta)
                        budget = min(free_bytes // 5, 4 * (1 << 30))
                        if row_bytes > 0:
                            cap = max(2048, min(want, budget // row_bytes))
                    except Exception:
                        cap = 2048
        return max(2, cap)

    def bank_rows(self, name: str, length: int) -> int:
        return max((prog.retained_count(f, min(b, length) if (b := getattr(prog, 'band', None)) is not None else length)
                    for f, prog in self.p.frontier_consumers[name]), default=0)

    def pool_append_rows(self, name, chunk, axis, rows, count):
        p = self.p
        pool, req, geom = p._pool, p._pool_request, p._pool_slots[name]
        block_rows, written = geom['block_rows'], p._pool_written[name]
        new_written = written + count
        slots = pool._pages[name].get(req)
        if slots is None or new_written > len(slots) * block_rows:
            slots = pool.resize_one(req, name, -(-new_written // block_rows))
            geom['slots'] = slots
        if count == 1:
            block, offset = divmod(written, block_rows)
            row = chunk.select(axis, 0 if chunk.shape[axis] == 1 else chunk.shape[axis] - 1)
            pool.write_one(req, name, block, row, offset)
        else:
            if chunk.shape[axis] != count:
                chunk = chunk.narrow(axis, chunk.shape[axis] - count, count)
            pool.write_chunk(req, name, written, torch.movedim(chunk, axis, 0))
        if geom['slots'] is not slots:
            geom['slots'] = slots
        p._pool_written[name] = new_written
        keep = min(rows, new_written)
        geom['rows'], geom['start'] = keep, new_written - keep
        return geom

    def deposit_pool_write(self, name, chunk, axis, rows, count, bank) -> None:
        self.pool_append_rows(name, chunk, axis, rows, count)
        self.p._state_mgr.set_bank_lazy(bank, name, lazy=True)

    def deposit_pool_chunk(self, name, chunk, axis, rows, count):
        return paged_state.bank_view(self.p._pool.pools, self.pool_append_rows(name, chunk, axis, rows, count))[0]

    def deposit_prefix(self, name, bank, chunk, axis, new_length, count):
        p = self.p
        if p._pool is None and type(p)._rollback_on_failure is type(p)._ORIG_ROLLBACK:
            buf = p._bank_bufs.get(name) if p._bank_bufs is not None else None
            prev = bank.get(name) if buf is not None else None
            if (prev is not None and prev._base is buf and prev.shape[axis] + count == new_length
                    and buf.shape[axis] >= new_length and buf.dtype == chunk.dtype and buf.device == chunk.device):
                if chunk.shape[axis] != count:
                    chunk = chunk.narrow(axis, chunk.shape[axis] - count, count)
                buf.narrow(axis, new_length - count, count).copy_(chunk)
                bank[name] = out = buf.narrow(axis, 0, new_length)
                return out
            return self.deposit_growable(name, bank, chunk, axis, new_length, count)
        if p._pool is not None and name in (p._pool_slots or {}):
            return self.deposit_pool_chunk(name, chunk, axis, new_length, count)
        return self.deposit_growable(name, bank, chunk, axis, new_length, count)

    def deposit_window(self, name, bank, chunk, axis, limit, new_length, count):
        p = self.p
        keep = new_length if new_length <= limit + count - 1 else limit + count - 1
        if (p._pool is not None and name in (p._pool_slots or {})) or type(p)._rollback_on_failure is not type(p)._ORIG_ROLLBACK:
            return self.deposit_growable(name, bank, chunk, axis, keep, count)
        if chunk.shape[axis] != count:
            chunk = chunk.narrow(axis, chunk.shape[axis] - count, count)
        previous = bank.get(name)
        old_n = 0 if previous is None else previous.shape[axis]
        if old_n + count < keep:
            raise ValueError(f'bank slot holds {old_n} row(s) but {keep} are required')
        if p._bank_bufs is None:
            p._bank_bufs = {}
        reuse_buf = None
        if keep > count and previous is not None:
            buf = p._bank_bufs.get(name)
            if (buf is not None and previous._base is buf and buf.dtype == chunk.dtype
                    and buf.device == chunk.device and previous.stride() == buf.stride()
                    and (stride_ax := buf.stride(axis)) > 0):
                old_head = previous.storage_offset() // stride_ax
                old_end = old_head + old_n
                if old_end + count <= buf.shape[axis]:
                    buf.narrow(axis, old_end, count).copy_(chunk)
                    bank[name] = out = buf.narrow(axis, old_end + count - keep, keep)
                    return out
                if buf.shape[axis] >= max(2 * (limit + count), keep) and old_head >= keep:
                    reuse_buf = buf
        if reuse_buf is None and previous is None and chunk.is_cuda and p._bufs_owned:
            cand = p._bank_bufs.get(name)
            if self.compat_kv_buf(cand, chunk, axis, keep):
                reuse_buf = cand
        if reuse_buf is None:
            cap = max(2 * (limit + count), 2048 if chunk.is_cuda else 256)
            cap = min(cap, max(p.max_length, keep)) if p.max_length is not None and p.max_length >= keep else cap
            reuse_buf = torch.empty([cap if i == axis else s for i, s in enumerate(chunk.shape)], dtype=chunk.dtype, device=chunk.device)
            p._bank_bufs[name] = reuse_buf
            p._cuda_decode_graph = None
        if keep <= count:
            reuse_buf.narrow(axis, 0, keep).copy_(chunk if count == keep else chunk.narrow(axis, count - keep, keep))
        else:
            live = keep - count
            reuse_buf.narrow(axis, 0, live).copy_(previous.narrow(axis, old_n - live, live))
            reuse_buf.narrow(axis, live, count).copy_(chunk)
        bank[name] = out = reuse_buf.narrow(axis, 0, keep)
        return out

    def deposit_growable(self, name, bank, chunk, axis, rows, count):
        p = self.p
        previous = bank.get(name)
        if type(p)._rollback_on_failure is not type(p)._ORIG_ROLLBACK:
            bank[name] = out = self.bank_row(previous, chunk, axis, rows, count=count)
            return out
        if chunk.shape[axis] != count:
            chunk = chunk.narrow(axis, chunk.shape[axis] - count, count)
        old_n = 0 if previous is None else previous.shape[axis]
        if old_n + count < rows:
            raise ValueError(f'bank slot holds {old_n} row(s) but {rows} are required')
        if p._bank_bufs is None:
            p._bank_bufs = {}
        hint = getattr(p, '_prefill_target_len', None)
        target_rows = max(rows, self.bank_rows(name, hint)) if hint is not None and name in p.frontier_consumers else rows
        if rows <= count:
            src_slice = chunk.narrow(axis, count - rows, rows)
            need_cap = max(rows, target_rows)
            if chunk.is_cuda and p._pool is None and p._bufs_owned and previous is None:
                buf = p._bank_bufs.get(name)
                if self.compat_kv_buf(buf, src_slice, axis, need_cap):
                    out = buf.narrow(axis, 0, rows)
                    out.copy_(src_slice)
                else:
                    cap = self.cuda_kv_bucket(need_cap + 256, rows, p.max_length)
                    buf = torch.empty([cap if i == axis else s for i, s in enumerate(chunk.shape)], dtype=chunk.dtype, device=chunk.device)
                    buf.narrow(axis, 0, rows).copy_(src_slice)
                    p._bank_bufs[name] = buf
                    p._cuda_decode_graph = None
                    out = buf.narrow(axis, 0, rows)
            elif (chunk.is_cuda and p._pool is None and p._bufs_owned
                    and p.max_length is not None and target_rows >= 1024 and p.max_length >= target_rows):
                if p._cuda_decode_graph is not None:
                    p._cuda_decode_graph = None
                p._bank_bufs.pop(name, None)
                cap = self.cuda_kv_bucket(target_rows + 256, rows, p.max_length)
                if cap > rows:
                    buf = torch.empty([cap if i == axis else s for i, s in enumerate(chunk.shape)], dtype=chunk.dtype, device=chunk.device)
                    buf.narrow(axis, 0, rows).copy_(src_slice)
                    p._bank_bufs[name] = buf
                    out = buf.narrow(axis, 0, rows)
                else:
                    out = src_slice.clone(memory_format=torch.contiguous_format)
            else:
                if p._cuda_decode_graph is not None and name in p._bank_bufs:
                    p._cuda_decode_graph = None
                p._bank_bufs.pop(name, None)
                out = src_slice.clone(memory_format=torch.contiguous_format)
        elif rows == old_n + count:
            buf = p._bank_bufs.get(name)
            if (buf is not None and previous is not None and buf.shape[axis] >= rows
                    and buf.dtype == chunk.dtype and buf.device == chunk.device
                    and previous.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()):
                buf.narrow(axis, old_n, count).copy_(chunk)
            else:
                if p._cuda_decode_graph is not None:
                    p._cuda_decode_graph = None
                p._bank_bufs.pop(name, None)
                if chunk.is_cuda:
                    cap = self.cuda_kv_bucket(target_rows + 256, rows, p.max_length)
                else:
                    cap = (max(64, 1 << target_rows.bit_length()) if target_rows < 1024
                           else (target_rows + 256 if target_rows >= 8192 else target_rows + max(256, target_rows // 8)))
                    cap = min(cap, p.max_length) if p.max_length is not None and p.max_length >= rows else cap
                buf = torch.empty([cap if i == axis else s for i, s in enumerate(chunk.shape)], dtype=chunk.dtype, device=chunk.device)
                if old_n > 0:
                    buf.narrow(axis, 0, old_n).copy_(previous)
                    if p.bank.get(name) is previous:
                        p.bank[name] = buf.narrow(axis, 0, old_n)
                buf.narrow(axis, old_n, count).copy_(chunk)
                p._bank_bufs[name] = buf
            out = buf.narrow(axis, 0, rows)
        else:
            p._bank_bufs.pop(name, None)
            merged = torch.cat((previous, chunk), dim=axis) if previous is not None else chunk
            out = merged.narrow(axis, merged.shape[axis] - rows, rows).clone(memory_format=torch.contiguous_format)
        bank[name] = out
        return out

    def deposit_chunk(self, name, bank, chunk, axis, new_length, count):
        rows = self.bank_rows(name, new_length)
        if self.p._pool is not None and name in (self.p._pool_slots or {}):
            return self.deposit_pool_chunk(name, chunk, axis, rows, count)
        return self.deposit_growable(name, bank, chunk, axis, rows, count)

    def deposit(self, name, previous, row, axis, rows):
        if self.p._pool is None or name not in (self.p._pool_slots or {}):
            return self.deposit_growable(name, {name: previous} if previous is not None else {}, row, axis, rows, 1)
        return self.deposit_pool_chunk(name, row, axis, rows, 1)

    @staticmethod
    def bank_row(previous, row, axis, rows, count=1):
        if count == 1 and row.shape[axis] != 1:
            row = row.narrow(axis, row.shape[axis] - 1, 1)
        if previous is not None:
            row = torch.cat((previous, row), dim=axis)
        if row.shape[axis] < rows:
            raise ValueError(f'bank slot holds {previous.shape[axis] if previous is not None and count == 1 else row.shape[axis]} row(s) but {rows} are required')
        if row.shape[axis] > rows:
            row = row.narrow(axis, row.shape[axis] - rows, rows)
        return row.clone(memory_format=torch.contiguous_format)

    def layer_owners(self, committed=None):
        p = self.p
        plan = self.retention(committed)
        labelled = any(layer_of(n.meta.get('nn_module_stack')) is not None for n in p.region.nodes.values())
        owners = {}
        for item in plan['items']:
            names = [item['item']] + sorted(item.get('frontier_rows') or {})
            stacks = {n: p.region.nodes[n].meta.get('nn_module_stack') for n in names if n in p.region.nodes}
            found = sorted({ly for ly in (layer_of(s) for s in stacks.values()) if ly is not None})
            if len(found) == 1:
                owners[item['item']] = found[0]
            elif labelled and not found and self.input_side(names):
                owners[item['item']] = 'input'
            else:
                raise Unattributable(item['item'], found, {n: (list(s) if s else None) for n, s in stacks.items()})
        return owners

    def input_side(self, names) -> bool:
        p = self.p
        seen, stack = set(), list(names)
        while stack:
            name = stack.pop()
            if (node := p.region.nodes.get(name)) is None or name in seen:
                continue
            seen.add(name)
            if layer_of(node.meta.get('nn_module_stack')) is not None:
                return False
            stack.extend(a.name for a in node.all_input_nodes if a.name in p.region.nodes)
        return True

    def row_elements(self, node, axis: int) -> int:
        elem = 1
        for i, sz in enumerate(self.p.plan_shape(node)):
            if i != axis and not getattr(sz, 'free_symbols', None):
                elem *= int(sz)
        return elem

    @staticmethod
    def growing_frontiers(items: list[RetentionEntry]) -> list[str]:
        return sorted({n for it in items if it.get('frontier_rows')
                       for n, (m, _, _) in it['frontier_rows'].items() if m == 'prefix'})

    def _row_ring_retention_entries(self, readers: dict[str, list[str]]) -> list[RetentionEntry]:
        p = self.p
        entries: list[RetentionEntry] = []
        for base in p.row_rings:
            span = p.row_span[base]
            node = p.region.nodes[base]
            nbytes = span * self.row_elements(node, p.plan_axis(node)) * node.meta['val'].dtype.itemsize
            entries.append({
                'item': base, 'kind': 'row_ring', 'owner': 'this program', 'producer': f'row of {base} at each committed step',
                'consumers': readers.get(base, []), 'last_use': f'row consumed up to {span - 1} step(s) later',
                'retention': f'{span} row(s), evicted once unreachable', 'bounded': True, 'truncatable': False, 'truncation': 'none',
                'not_truncatable_because': 'rows are positioned from the newest row back, so the window of a shorter prefix is not a subset of the window held here',
                'retained_bytes': nbytes, 'demand_bound_bytes': nbytes, 'bytes': nbytes,
            })
        return entries

    def _bank_keeps_full_prefix(self, name: str) -> bool:
        return any(
            getattr(cprog, 'band', None) is None
            and cprog.demand.get(f, ('prefix', 0))[0] == 'prefix'
            for f, cprog in self.p.frontier_consumers.get(name, ())
        )

    def _collect_history_bank_charges(self, committed: int) -> dict[str, tuple[int, int, int, str]]:
        p = self.p
        bank_charge = {}
        bank_rank = {}
        for kind, node, prog, detail in p.schedule:
            if state_rule(kind).retention != 'history':
                continue
            band = getattr(prog, 'band', None)
            base = min(band, committed) if band is not None else committed
            demand = getattr(prog, 'demand', {})
            for front in detail['frontier']:
                cur_held = prog.retained_count(front, base)
                is_prefix = band is None and demand.get(front, ('prefix', 0))[0] == 'prefix'
                rank = (int(is_prefix), cur_held)
                prev_held = bank_charge[front.name][0] if front.name in bank_charge else 0
                held = max(cur_held, prev_held)
                if front.name not in bank_rank or rank >= bank_rank[front.name]:
                    bank_rank[front.name] = rank
                    owner = node.name
                else:
                    owner = bank_charge[front.name][3]
                bank_charge[front.name] = (held, self.row_elements(front, p.plan_axis(front)), front.meta['val'].dtype.itemsize, owner)
        return bank_charge

    def _schedule_retention_entry(self, kind, node, prog, detail, committed: int, bank_charge, readers) -> RetentionEntry | None:
        p = self.p
        ret = state_rule(kind).retention
        if ret in ('tensors', 'frontier'):
            tensors = list(paged_state.iter_tensors(prog.initialize()))
            size = sum(t.numel() * t.element_size() for t in tensors)
            return dict(
                item=node.name, kind=f'{kind}_state' if ret == 'tensors' else 'recurrence_state', owner='this program',
                producer=f'{kind} step at each committed token', consumers=readers.get(node.name, []),
                last_use='read and rewritten in the same step',
                retention='one buffer, reused in place' if len(tensors) == 1 else f'{len(tensors)} carried tensors, reused in place',
                bytes=2 * size, retained_bytes=size, demand_bound_bytes=size, bounded=True, truncatable=False,
                truncation='none', state_shapes=[list(t.shape) for t in tensors],
            )
        if ret in ('none', 'row_ring'):
            return None
        is_hist = ret == 'history'
        length = committed if is_hist else 1
        size = 0
        rows = {}
        if is_hist:
            demand = getattr(prog, 'demand', {})
            band = getattr(prog, 'band', None)
            demand_bound = 0
            base = min(band, length) if band is not None else length
            for front in detail['frontier']:
                measure, count = demand.get(front, ('prefix', length))
                banked, elem, itemsize, owner = bank_charge[front.name]
                if owner != node.name:
                    rows[front.name] = ('shared', prog.retained_count(front, base), 0)
                    continue
                rows[front.name] = (measure, banked, banked * elem * itemsize)
                size += banked * elem * itemsize
                demand_bound += (length if measure == 'prefix' else count) * elem * itemsize
        else:
            ax = stream_axis(p.region, node)
            elem = 1
            for i, d in enumerate(node.meta['val'].shape):
                if i != ax:
                    elem *= int(d)
            size = demand_bound = elem * node.meta['val'].dtype.itemsize
        has_prefix = any(m == 'prefix' for m, _, _ in rows.values())
        history_frontiers = [
            front for front in detail['frontier']
            if getattr(prog, 'demand', {}).get(front) != ('newest', 1)
        ] if is_hist else []
        can_truncate = (
            is_hist and bool(history_frontiers)
            and all(self._bank_keeps_full_prefix(front.name) for front in history_frontiers)
        )
        return {
            'item': node.name, 'kind': 'recurrence_state', 'owner': 'this program',
            'producer': f'{kind} step at each committed token', 'consumers': readers.get(node.name, []),
            'last_use': 'read and rewritten in the same step',
            'retention': ('one counter per non-token coordinate, never truncated' if kind == 'prefix_count'
                          else measured_retention(rows) if is_hist else 'one buffer, reused in place'),
            'frontier_rows': rows if is_hist else None,
            'frontier_consumers': {f.name: readers.get(f.name, []) for f in detail['frontier']} if is_hist else None,
            'bounded': not is_hist or not has_prefix,
            'truncatable': can_truncate and p.block is None,
            'truncation': 'none' if not can_truncate else ('block' if (p.block is not None or p.declared_block is not None) else 'exact'),
            'demand_bound_bytes': demand_bound, 'retained_bytes': size, 'bytes': size * 2,
        }

    def retention(self, committed=None):
        p = self.p
        readers = {n: [u.name for u in node.users] for n, node in p.region.nodes.items()}
        committed = (p.position or p.max_length or 1) if committed is None else committed
        plan: list[RetentionEntry] = self._row_ring_retention_entries(readers)
        bank_charge = self._collect_history_bank_charges(committed)
        for kind, node, prog, detail in p.schedule:
            entry = self._schedule_retention_entry(kind, node, prog, detail, committed, bank_charge, readers)
            if entry is not None:
                plan.append(entry)
        growing = self.growing_frontiers(plan)
        shared_count = sum(1 for it in plan if it.get('frontier_rows') for m, _, _ in it['frontier_rows'].values() if m == 'shared')
        growth = (f'linear in the committed length through {", ".join(growing)}: each keeps one retained row per committed token, '
                  'so state is O(length) for those operands only; measured window, newest-row and shared operands do not grow'
                  if growing else 'independent of committed length; every item is bounded per sequence')
        rec = recoverability_from_truncations({it['truncation'] for it in plan})
        return {
            'items': plan, 'committed': committed,
            'retained_bytes': sum(it['retained_bytes'] for it in plan),
            'demand_bound_bytes': sum(it['demand_bound_bytes'] for it in plan),
            'peak_bytes': sum(it['bytes'] for it in plan), 'bounded': all(it['bounded'] for it in plan),
            'recoverability': rec, 'truncatable': rec == 'truncatable', 'block_truncatable': rec == 'block_truncatable',
            'block': p.grain, 'block_source': p.block_source,
            'block_items': sorted(it['item'] for it in plan if it['truncation'] == 'block'),
            'truncation_cost': None if p.grain is None else {
                'kind': 'block', 'block': p.grain, 'recommit': 1,
                'detail': f'a cut inside a block costs one commit of {p.grain} rows at the block boundary below it, '
                          f'and that commit is the whole refinement a block needs (its denoising steps, for a canvas model)'},
            'length_bound_items': sorted(it['item'] for it in plan if it['truncation'] == 'none'),
            'shared_slots': shared_count, 'growth': growth,
        }

    def step_cost_text(self, committed: int) -> str:
        if growing := self.growing_frontiers(self.retention(committed)['items']):
            return (f'linear in the committed length through the retained histories {", ".join(growing)}: '
                    'one step reads the whole retained prefix of those operands; every other item is bounded per sequence')
        return 'bounded in the committed length: every retained operand was measured to read a fixed number of rows per step'

    def describe(self):
        p = self.p
        descriptions = []
        for kind, node, prog, detail in p.schedule:
            meta = node.meta['val']
            entry = {'node': node.name, 'kind': kind, 'expression': node.format_node(), 'output_dtype': str(meta.dtype)}
            if kind in ('recurrence', 'gated_delta'):
                entry['program'] = prog.describe()
            elif kind in ('summary', 'solve'):
                entry.update(program=prog.describe(), frontier=[n.name for n in detail['frontier']],
                             frontier_axes=detail['frontier_axes'], output_axis=detail['output_axis'],
                             extracted_source=detail['source'], arithmetic_dtype='torch.float64',
                             **({'normalized_masks': detail['masks'], 'boundary': 'cast original frontier values to float64; cast readout to original output dtype'}
                                if kind == 'summary' else
                                {'rhs_axis': detail['rhs_axis'], 'rhs': detail['rhs'].name, 'system_proof': detail['proof'],
                                 'boundary': 'float64 kernel features, RHS, solve and historical updates; cast readout to original output dtype'}))
            elif kind == 'history':
                entry.update(program=prog.describe(), prefix_stability_proof=detail['proof'], arithmetic_dtype=str(meta.dtype))
            elif kind == 'scan':
                d = detail if isinstance(detail, dict) else {}
                src = d.get('source', node.args[0])
                fold = d.get('fold') or ('prod' if str(node.target) == 'aten.cumprod.default' else 'sum')
                axis, offset = (d['axis'] if d.get('axis') is not None else stream_axis(p.region, node)), d.get('offset', 0)
                running = {'prod': 'prefix product', 'logsumexp': 'prefix log-sum-exp', 'max': 'prefix maximum', 'min': 'prefix minimum'}.get(fold, 'prefix sum')
                entry.update(
                    invariant=f'state equals {running} of {src.name} over axis {axis} under real arithmetic'
                              + (f'; the frame carries a {offset}-row head folded once at the first step, and the plan reads rows [-{offset}, T) with the head read-only' if offset else ''),
                    state_shape=[1 if i == axis else int(s) for i, s in enumerate(meta.shape)], head_rows=offset,
                    source_dtype=str(src.meta['val'].dtype),
                    accumulator_dtype='torch.float64' if meta.is_floating_point() else str(meta.dtype),
                    boundary='cast each input to the declared scan dtype before accumulation; floating sums use float64, integer sums retain the source output dtype')
            elif kind == 'step_scalar':
                entry.update(locality='step scalar', shape=list(detail['shape']),
                             invariant='one element for the current step: a cast or a view of a value the schedule already reads once per step')
            elif kind == 'prefix_count':
                entry.update(locality='prefix counter', source=detail['source'].name, source_axis=detail['axis'],
                             invariant='counts of true predicates per non-token coordinate, accumulated along the committed prefix',
                             retained=f'counter tensor of shape {tuple(meta.shape)}')
            elif kind == 'constant':
                entry.update(locality='step-independent fill', fill=detail.get('fill'), shape=list(meta.shape),
                             invariant='a fill: its value does not depend on the step')
            elif kind == 'source_row':
                base = {'source': detail['source'].name, 'source_axis': detail['axis'], 'layout': [str(ly.target) for ly in detail['layout']]}
                if detail.get('offsets'):
                    entry.update(**base, offsets=list(detail['offsets']), taps=detail['taps'], conv=detail['conv'],
                                 kernel=[[float(v) for v in r] for r in detail['weights'].tolist()], channel_axis=detail['channel_axis'],
                                 invariant=f"a depthwise causal convolution of {detail['taps']} taps over the bounded ring of its base, never the prefix")
                else:
                    entry.update(**base, offset=detail['offset'],
                                 invariant=f"row committed {detail['offset']} step(s) before the current one, read from the bounded ring of that base and never recomputed")
            elif kind == 'position':
                entry.update(invariant='current coordinate of arange equals start + step * committed prefix length',
                             start=detail['start'], step=detail['step'], coordinate_dtype=str(meta.dtype), prefix_limit=p.position_limit)
            elif kind == 'terminal_selection':
                entry.update(source=detail['source'].name, source_axis=detail['axis'],
                             remove_axis=detail['remove_axis'], law=detail['law'], lifetime=detail['lifetime'])
            elif kind == 'terminal_tail':
                entry.update(detail)
            elif kind == 'local':
                entry['locality'] = detail
            else:
                raise ValueError(f'unregistered schedule state rule: {kind}')
            descriptions.append(entry)
        described = {
            'schedule': descriptions, 'mode': 'derived', 'boundary': 'canonical',
            'input_shape': p.input_shape, 'input_dtype': str(p.input_dtype),
            'output_semantics': 'one complete last-position output per committed prefix' if p.region.terminal_output else 'one new row of a prefix-stable output stream',
            'length_domain': {'singleton': 1, 'dynamic_min': p.domain_min, 'dynamic_max': p.max_length},
            'position_metadata': {'committed_tokens': p.position, 'limit': p.position_limit},
            'captured_tensor_defaults': dict(p.source_defaults),
            'history_storage': 'generated operand histories plus derived states' if any(k == 'history' for k, *_ in p.schedule) else 'none; generated scan, moments and coordinate anchors only',
            'cost_per_step': self.step_cost_text(p.max_length or 2),
            'numerics': 'real-arithmetic identities; explicit unverified-numerics research mode, no universal floating-point guarantee',
            'scope': 'CPU or CUDA float32/float64/float16/bfloat16 (T,D) or int64 (T,) input; one sequence, original-dtype local operators and history contractions, float64 derived states',
        }
        if p.canvas_rows is not None:
            described['canvas'] = {'output': 'canvas', 'canvas_length': p.canvas_rows, 'advance': 'revise', 'append': 'refused'}
        return described
