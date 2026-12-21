"""Program state lifecycle, binding, snapshot, truncate, and revise delegate."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import sys
from typing import Any

import torch

from infergen import state as paged_state
from infergen.compiler.analysis.stream_rules import stream_axis
from infergen.compiler.program.banks import _LazyPoolBank, _apply_taps
from infergen.compiler.program.context import (
    _ORIG_BINDING,
    Unsupported,
    _copy_state,
)
from infergen.compiler.program.runner import (
    _EMPTY_FROZENSET,
    _encode_states,
    _match_bank_list,
    _match_row_rings,
    _match_states,
    _match_tensor_stamp,
    _match_view_stamp,
    _stamp_bank_list,
    _stamp_row_rings,
    _tensor_stamp,
)
from infergen.compiler.region import binding
from infergen.ir import ChangeSet, state_rule


def _sp_binding():
    mod = sys.modules.get('infergen.compiler.program')
    return mod.binding if mod is not None else binding


class ProgramStateManager:
    """Composed state lifecycle manager for Program (reset, clone, binding, snapshot, truncate, revise)."""

    def __init__(self, program: Any) -> None:
        self.p = program

    def clear_caches(self) -> None:
        p = self.p
        p._cuda_decoder.materialize_cg_fast()
        if p._bank_bufs:
            p._bank_bufs.clear()
        if p._dkv_bufs:
            p._dkv_bufs.clear()
        p._cuda_decode_graph = None
        p._bufs_owned = True
        if p._pool_bt_cache:
            p._pool_bt_cache.clear()

    @staticmethod
    def set_bank_lazy(bank, name, *, lazy: bool) -> None:
        if isinstance(bank, _LazyPoolBank):
            bank.mark_lazy(name) if lazy else bank.drop_key(name)
        else:
            bank.pop(name, None)

    def detach_bank(self) -> dict[str, torch.Tensor]:
        p = self.p
        out = {n: (v.clone() if n in p._pool_slots else v) for n, v in dict.items(p.bank)}
        if p._pool is not None:
            for n, g in p._pool_slots.items():
                if n not in out and g['rows'] > 0:
                    out[n] = paged_state.bank_view(p._pool.pools, g)[0].clone()
        return out

    def validate_input_tensor(self, tensor, *, exact_rows=None, msg: str = '') -> None:
        p = self.p
        paged_state.validate_chunk_input(tensor, p.input_shape, p.input_dtype, p.input_device, exact_rows=exact_rows, msg=msg)

    def row_at(self, detail, offset, get, position):
        p = self.p
        base = detail['source']
        if p.region.source_bound(base):
            index = position + offset
            if not 0 <= index < base.meta['val'].shape[detail['axis']]:
                return torch.zeros_like(get(base).narrow(detail['axis'], 0, 1))
            return get(base).narrow(detail['axis'], index, 1)
        if offset == 0:
            return get(base)
        ring = p.row_rings[base.name]
        if (index := len(ring) - offset) >= 0:
            return ring[index]
        if (prefix := detail.get('prefix')) is not None:
            val, ax = get(prefix), detail['prefix_axis']
            return val.narrow(ax, val.shape[ax] - offset + position, 1)
        ref = ring[0] if ring else get(base)
        return detail['fill'].to(device=ref.device, dtype=ref.dtype) if detail.get('fill') is not None else torch.zeros_like(ref)

    def tapped_row(self, node, get, position):
        p = self.p
        detail = p.row_reads[node]
        return _apply_taps(detail, lambda off: p._row_at(detail, off, get, position), (detail['axis'],), f' at {node.name}')

    def reset(self) -> None:
        p = self.p
        p._cg_fast = None
        if not hasattr(p, '_recovery_owner'):
            p._recovery_owner = object()
        with torch.inference_mode(False), torch.no_grad():
            p.states = {n.name: state_rule(k).initialize(prog) for k, n, prog, _ in p.schedule
                        if state_rule(k).initialization == 'program'}
        p._state_keys = tuple(p.states.keys())
        p.row_reads = {n: d for k, n, _, d in p.schedule if k == 'source_row' and isinstance(d, dict)}
        span = {}
        for d in p.row_reads.values():
            if not p.region.source_bound(d['source']):
                span[d['source'].name] = max(span.get(d['source'].name, 0), max(d.get('offsets') or (d['offset'],)) + 1)
        p.row_rings, p.row_span = {n: [] for n in span}, span
        p.bank, p.bank_axes, p.frontier_consumers = {}, {}, {}
        for k, _, prog, d in p.schedule:
            if k == 'history':
                for f, ax in zip(d['frontier'], prog.frontier_axes):
                    p.bank_axes.setdefault(f.name, ax)
                    p.frontier_consumers.setdefault(f.name, []).append((f, prog))
        p.started, p.position, p.policy, p._policy_stamp = False, 0, None, None
        keep_bufs = (p._pool is None and p._bufs_owned
                     and (bool(p._bank_bufs) or p._cuda_decode_graph is not None))
        p.epoch, p.open_block, p._pool_bt_cache = p.epoch + 1, None, {}
        if keep_bufs:
            if p._bank_bufs is None:
                p._bank_bufs = {}
            if p._cuda_decode_graph is not None:
                p._cuda_decode_graph['last_pos'][0] = -999
        else:
            p._bank_bufs, p._dkv_bufs, p._cuda_decode_graph, p._bufs_owned = {}, {}, None, True
        p._cuda_decode_hits = 0
        p._pool_written = {n: 0 for n in p._pool_slots}
        p._pool_meta = None
        if p._pool is not None:
            p._pool.reclaim(p._pool_request)
            p.bank = _LazyPoolBank(p)
        for g in p._pool_slots.values():
            g.update(rows=0, start=0, slots=[])
        p._state_binding = p._current_state_binding()

    def plan_axis(self, node):
        p = self.p
        if node not in p.plan_axes:
            p.plan_axes[node] = stream_axis(p.region, node)
        return p.plan_axes[node]

    def plan_shape(self, node):
        return self.p.plan_shapes.get(node) or tuple(node.meta['val'].shape)

    def clone(self, *, share_pool: bool = False, _skip_binding: bool = False):
        p = self.p
        p._cuda_decoder.materialize_cg_fast()
        has_live_views = bool(p.bank) or any(p.row_rings.values()) or p.started
        had_cg = p._cuda_decode_graph is not None
        if had_cg and has_live_views:
            p._cuda_decode_graph = None
        if has_live_views:
            p._bufs_owned = False
        other = object.__new__(type(p))
        other.__dict__.update(p.__dict__)
        other._attach_delegates()
        if has_live_views and p._bank_bufs:
            p._bank_bufs.clear()
        if has_live_views and p._dkv_bufs:
            p._dkv_bufs.clear()
        other._bank_bufs, other._dkv_bufs, other._pool_bt_cache, other._pool_meta = {}, {}, {}, None
        other._cuda_decode_graph, other._cuda_decode_hits, other._bufs_owned = None, 0, True
        other.states = {
            n: (paged_state.copy_tensor_state(s, detach=False) if (had_cg and has_live_views) else _copy_state(s))
            for n, s in p.states.items()
        }
        other.row_rings = {b: ([t.clone() for t in r] if had_cg else list(r)) for b, r in p.row_rings.items()}
        other._pool_slots = {n: dict(g, slots=list(g['slots'])) for n, g in (p._pool_slots or {}).items()}
        other._pool_written = dict(p._pool_written or {})
        other.open_block = None if p.open_block is None else {k: p.open_block[k] for k in ('start', 'rows', 'revisions')}
        if p._pool is not None and share_pool:
            other.bank = p.bank.copy(owner=other) if isinstance(p.bank, _LazyPoolBank) else _LazyPoolBank(other, p.bank)
            other._pool_key_set = p._pool_key_set if p._pool_key_set else frozenset(other._pool_slots)
        elif p._pool is not None:
            other.bank, other._pool, other._pool_request, other._pool_slots, other._pool_written = self.detach_bank(), None, None, {}, {}
            other._pool_key_set = _EMPTY_FROZENSET
        else:
            other.bank = dict(p.bank)
            other._pool_key_set = _EMPTY_FROZENSET
        if not _skip_binding:
            other._state_binding = other._current_state_binding()
        return other

    def release_pooled_views(self) -> None:
        p = self.p
        if p._pool is None:
            return
        for name in p._pool_slots:
            held = dict.get(p.bank, name)
            if held is not None and held.untyped_storage().data_ptr() != p._pool.pools[name].untyped_storage().data_ptr():
                self.set_bank_lazy(p.bank, name, lazy=True)
        p._state_binding = p._current_state_binding()

    def ensure_pooled_bank(self) -> None:
        p = self.p
        if p._pool is None:
            return
        if isinstance(p.bank, _LazyPoolBank):
            p.bank._materialize_all()
        for name, g in p._pool_slots.items():
            if not dict.__contains__(p.bank, name) and g['rows'] > 0:
                p.bank[name], _ = paged_state.bank_view(p._pool.pools, g)

    def get_pool_meta(self):
        p = self.p
        pool, slots, meta = p._pool, p._pool_slots, p._pool_meta
        if meta is not None and meta[0] is slots and meta[1] is pool and len(meta[2]) == len(slots):
            return meta[2]
        items = tuple((n, g, pool._pages[n], pool.pools[n], pool._op_idx[n]) for n, g in slots.items())
        p._pool_meta = (slots, pool, items)
        if len(p._pool_key_set) != len(slots) or not p._pool_key_set.issuperset(slots):
            p._pool_key_set = frozenset(slots)
        return items

    def current_state_binding(self):
        p = self.p
        p._cuda_decoder.materialize_cg_fast()
        _bind = _sp_binding()
        if _bind is not _ORIG_BINDING:
            _bind(None)
        pos = p.position
        st_items = _encode_states(p.states, pos, p._state_keys)
        rr_items = _stamp_row_rings(p.row_rings)
        ob = None if p.open_block is None else _ORIG_BINDING(p.open_block)
        if p._pool is not None:
            pool, req, bank = p._pool, p._pool_request, p.bank
            meta_items, ver_list = self.get_pool_meta(), pool._pool_ver_list
            pool_slots, pool_written = p._pool_slots, p._pool_written
            n_blk = -(-pos // pool.block_rows) if pos > 0 else 0
            expected_lazy = p._pool_key_set if pos > 0 else _EMPTY_FROZENSET
            all_uniform = isinstance(bank, _LazyPoolBank) and bank._lazy == expected_lazy
            for name, g, pages_dict, p_tensor, p_idx in meta_items:
                if p_tensor._version != ver_list[p_idx]:
                    raise ValueError('Pooled state was modified outside allocator writes')
                if all_uniform:
                    if pool_written.get(name, -1) != pos or g['rows'] != pos or g['start'] != 0:
                        all_uniform = False
                    elif pos == 0:
                        if g['slots'] or pages_dict.get(req):
                            all_uniform = False
                    else:
                        ps = pages_dict.get(req)
                        if g['slots'] is not ps or len(ps) != n_blk:
                            all_uniform = False
            if all_uniform:
                bk_items = tuple((n, _tensor_stamp(v)) for n, v in dict.items(bank))
                return ('_fast_pool_u', st_items, rr_items, ob, p.started, pos, p.policy,
                        req, pool._req_total_seq.get(req, 0), p._pool_key_set, bk_items)
            pool_items = []
            for name, g, pages_dict, _pt, _pi in meta_items:
                ps = pages_dict.get(req, ())
                pool_items.append((name, pool._req_seq.get((req, name), 0), pool._pool_versions[name],
                                   pool_written.get(name, 0), g['rows'], g['start'], len(ps), ps[-1] if ps else -1))
            lazy_set = bank._lazy if isinstance(bank, _LazyPoolBank) else _EMPTY_FROZENSET
            bk_items = tuple(
                (n, 'pool_view', (id(v), v.untyped_storage(), v.dtype, v.device, v.shape, v.stride(), v.storage_offset()))
                if n in pool_slots and v.untyped_storage() is pool.pools[n].untyped_storage()
                else (n, 'tensor', _tensor_stamp(v)) for n, v in dict.items(bank))
            return ('_fast_pool', st_items, rr_items, ob, p.started, pos,
                    p.policy, req, tuple(pool_items), frozenset(lazy_set), bk_items)
        return ('_fast_np', st_items, rr_items, ob, p.started, pos, _stamp_bank_list(p.bank.items()))

    @staticmethod
    def _match_materialized_lazy(bank, mat_from_lazy, mat_stamps, seq_of) -> bool:
        for name in mat_from_lazy:
            if not dict.__contains__(bank, name) or (st := mat_stamps.get(name)) is None or st[0] != seq_of(name):
                return False
            val = dict.__getitem__(bank, name)
            _, tid, ver, stor, dt, dev, sh, stride, off = st
            if not _match_view_stamp(val, (tid, stor, dt, dev, sh, stride, off)) or (ver is not None and val._version != ver):
                return False
        return True

    def _match_uniform_pool_binding(self, saved) -> bool:
        p = self.p
        _, st_items, rr_items, ob, s_started, s_pos, s_policy, s_req, s_tot_seq, s_pool_keys, bk_items = saved
        pool = p._pool
        if (s_started != p.started or s_pos != p.position or s_req != p._pool_request
                or s_policy != p.policy or bool(rr_items) != bool(p.row_rings)
                or (ob is None) != (p.open_block is None)
                or len(p._pool_slots) != len(s_pool_keys)
                or not _match_states(p.states, st_items)):
            return False
        if rr_items and not _match_row_rings(p.row_rings, rr_items):
            return False
        if ob is not None and _ORIG_BINDING(p.open_block) != ob:
            return False
        meta_items = self.get_pool_meta()
        if p._pool_key_set != s_pool_keys:
            return False
        ver_list, pool_slots, pool_written = pool._pool_ver_list, p._pool_slots, p._pool_written
        n_blk = -(-s_pos // pool.block_rows) if s_pos > 0 else 0
        for _n, _g, _pd, p_tensor, p_idx in meta_items:
            if p_tensor._version != ver_list[p_idx]:
                raise ValueError('Pooled state was modified outside allocator writes')
        if pool._req_total_seq.get(s_req, 0) != s_tot_seq:
            return False
        for name, g, pages_dict, _pt, _pi in meta_items:
            if pool_slots.get(name) is not g or pool_written.get(name, -1) != s_pos or g['rows'] != s_pos or g['start'] != 0:
                return False
            if s_pos == 0:
                if g['slots'] or pages_dict.get(s_req):
                    return False
            else:
                ps = pages_dict.get(s_req)
                if g['slots'] is not ps or len(ps) != n_blk:
                    return False
        bank = p.bank
        if not isinstance(bank, _LazyPoolBank):
            return False
        expected_lazy, cur_lazy = (s_pool_keys if s_pos > 0 else _EMPTY_FROZENSET), bank._lazy
        if cur_lazy == expected_lazy:
            return (dict.__len__(bank) == len(bk_items)
                    and all(dict.__contains__(bank, n) and _match_tensor_stamp(dict.__getitem__(bank, n), st) for n, st in bk_items))
        if not cur_lazy.issubset(expected_lazy):
            return False
        mat_from_lazy = expected_lazy - cur_lazy
        if not self._match_materialized_lazy(bank, mat_from_lazy, bank._mat_stamps, lambda n: pool._req_seq.get((s_req, n), 0)):
            return False
        return (dict.__len__(bank) - len(mat_from_lazy) == len(bk_items)
                and all(dict.__contains__(bank, n) and _match_tensor_stamp(dict.__getitem__(bank, n), st) for n, st in bk_items))

    def state_binding_matches(self) -> bool:
        p = self.p
        p._cuda_decoder.materialize_cg_fast()
        saved, _bind = p._state_binding, _sp_binding()
        if _bind is _ORIG_BINDING and p._pool is not None:
            if type(saved) is not tuple or len(saved) != 11:
                return False
            if saved[0] == '_fast_pool_u':
                return self._match_uniform_pool_binding(saved)
            if saved[0] != '_fast_pool':
                return False
            _, st_items, rr_items, ob, s_started, s_pos, s_policy, s_req, pool_items, s_lazy, bk_items = saved
            pool = p._pool
            if (s_started != p.started or s_pos != p.position or s_req != p._pool_request
                    or s_policy != p.policy or bool(rr_items) != bool(p.row_rings)
                    or (ob is None) != (p.open_block is None) or not _match_states(p.states, st_items)
                    or len(p._pool_slots) != len(pool_items)):
                return False
            if rr_items and not _match_row_rings(p.row_rings, rr_items):
                return False
            if ob is not None and _ORIG_BINDING(p.open_block) != ob:
                return False
            pool_seqs = {}
            for name, rseq, _pver, pwr, rows, start, n_slots, last_slot in pool_items:
                pool._check_pool_version(name)
                g, ps = p._pool_slots.get(name), pool._pages[name].get(s_req, ())
                if (g is None or p._pool_written.get(name, 0) != pwr or g['rows'] != rows or g['start'] != start
                        or pool._req_seq.get((s_req, name), 0) != rseq or len(ps) != n_slots
                        or (ps[-1] if ps else -1) != last_slot or (g['slots'] is not ps and g['slots'] != ps)):
                    return False
                pool_seqs[name] = rseq
            bank = p.bank
            cur_lazy, mat_stamps = (bank._lazy, bank._mat_stamps) if isinstance(bank, _LazyPoolBank) else (_EMPTY_FROZENSET, {})
            if not cur_lazy.issubset(s_lazy):
                return False
            mat_from_lazy = s_lazy - cur_lazy
            if not self._match_materialized_lazy(bank, mat_from_lazy, mat_stamps, pool_seqs.get):
                return False
            if dict.__len__(bank) - len(mat_from_lazy) != len(bk_items):
                return False
            for name, kind, stamp in bk_items:
                if not dict.__contains__(bank, name):
                    return False
                val = dict.__getitem__(bank, name)
                if not (_match_view_stamp(val, stamp) if kind == 'pool_view' else _match_tensor_stamp(val, stamp)):
                    return False
            return True
        if (_bind is _ORIG_BINDING and p._pool is None
                and p.open_block is None and type(saved) is tuple and len(saved) == 7 and saved[0] == '_fast_np'):
            _, st_items, rr_items, ob, s_started, s_pos, bk_items = saved
            return (ob is None and s_started == p.started and s_pos == p.position
                    and ((not rr_items and not p.row_rings) or _match_row_rings(p.row_rings, rr_items))
                    and _match_states(p.states, st_items)
                    and _match_bank_list(p.bank, bk_items))
        return p._current_state_binding() == saved

    @contextmanager
    def rollback_on_failure(self):
        p = self.p
        snapshot = p.snapshot(_for_rollback=True)
        try:
            with (nullcontext() if p._pool is None else p._pool.transaction(p._pool_request)):
                yield
        except BaseException:
            self.clear_caches()
            self.load_snapshot(snapshot)
            for name, g in p._pool_slots.items():
                if name in p.bank:
                    if g['rows'] > 0 and not isinstance(p.bank, _LazyPoolBank):
                        p.bank[name], _ = paged_state.bank_view(p._pool.pools, g)
                    else:
                        self.set_bank_lazy(p.bank, name, lazy=g['rows'] > 0)
            p._state_binding = p._current_state_binding()
            raise

    def snapshot(self, *, _for_rollback: bool = False) -> dict[str, Any]:
        p = self.p
        p._cuda_decoder.materialize_cg_fast()
        had_cg = False
        if not _for_rollback:
            p._bufs_owned = False
            if p._bank_bufs:
                p._bank_bufs.clear()
            if p._dkv_bufs:
                p._dkv_bufs.clear()
            if p._cuda_decode_graph is not None:
                p._cuda_decode_graph = None
                had_cg = True
        if _for_rollback:
            bank_snap = {n: (None if n in p._pool_slots else t) for n, t in dict.items(p.bank)}
            if isinstance(p.bank, _LazyPoolBank):
                bank_snap.update((n, None) for n in p.bank._lazy)
        else:
            bank_snap = self.detach_bank()
        return {
            'owner': p._recovery_owner, 'epoch': p.epoch,
            'position': p.position, 'started': p.started, 'policy': p.policy,
            'states': {n: (paged_state.copy_tensor_state(s, detach=False) if had_cg else _copy_state(s)) for n, s in p.states.items()},
            'bank': bank_snap,
            'pool_written': dict(p._pool_written),
            'pool_rows': {n: g['rows'] for n, g in p._pool_slots.items()} if _for_rollback else None,
            'row_rings': {b: ([t.clone() for t in r] if had_cg else list(r)) for b, r in p.row_rings.items()},
            'open_block': None if p.open_block is None else dict(p.open_block),
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        p = self.p
        if snapshot.get('owner') is not p._recovery_owner:
            raise ValueError('Snapshot belongs to another compiled plan')
        if snapshot['epoch'] != p.epoch:
            raise ValueError(f'Cannot restore a snapshot from epoch {snapshot["epoch"]} into a '
                             f'plan at epoch {p.epoch}: a reset discards the state that snapshot describes')
        with p._rollback_on_failure():
            self.clear_caches()
            self.load_snapshot(snapshot)
            self.restore_pool_rows()
            p._state_binding = p._current_state_binding()

    def load_snapshot(self, snapshot: dict[str, Any]) -> None:
        p = self.p
        p.states = {n: _copy_state(s) for n, s in snapshot['states'].items()}
        p.bank = _LazyPoolBank(p, snapshot['bank']) if p._pool is not None else dict(snapshot['bank'])
        p.row_rings = {b: list(r) for b, r in snapshot['row_rings'].items()}
        p.position, p.started, p.policy, p._policy_stamp = snapshot['position'], snapshot['started'], snapshot['policy'], None
        p.open_block = None if snapshot['open_block'] is None else dict(snapshot['open_block'])
        pages = {} if p._pool is None else p._pool.page_table(p._pool_request)
        saved_rows, p._pool_written = snapshot.get('pool_rows'), {}
        for name, g in p._pool_slots.items():
            count = (saved_rows[name] if saved_rows is not None and name in saved_rows
                     else (0 if (held := p.bank.get(name)) is None else int(held.shape[g['axis']])))
            written = snapshot['pool_written'].get(name, count)
            p._pool_written[name] = written
            g.update(rows=count, start=written - count, slots=pages.get(name, []))

    def restore_pool_rows(self) -> None:
        p = self.p
        if p._pool is None:
            return
        p._pool.resize(p._pool_request, {n: -(-p._pool_written[n] // g['block_rows']) for n, g in p._pool_slots.items()})
        for name, g in p._pool_slots.items():
            held, count = p.bank.get(name), p._pool_written.get(name, 0)
            if held is not None:
                rows = torch.movedim(held, g['axis'], 0)
                for idx in range(count):
                    blk, off = divmod(idx, g['block_rows'])
                    phys = p._pool.page_table(p._pool_request)[name][blk]
                    if not torch.equal(p._pool.pools[name][phys, off:off + 1], rows[idx:idx + 1]):
                        p._pool.write(p._pool_request, name, blk, rows[idx:idx + 1], at=off)
            g.update(rows=count, start=0, slots=p._pool.page_table(p._pool_request).get(name, []))
            if held is not None:
                p.bank[name], _ = paged_state.bank_view(p._pool.pools, g)

    def change_set(self) -> ChangeSet | None:
        p = self.p
        if p.open_block is None:
            return None
        grain, start = (p.canvas_rows if p.canvas_rows is not None else p.grain), p.open_block['start']
        return {'start': start, 'length': grain, 'end': start + grain, 'revisions': p.open_block['revisions']}

    def revision_report(self):
        p = self.p
        if p.open_block is None:
            raise ValueError('No open block: a revision report needs a revision in flight')
        if (grain := p.canvas_rows if p.canvas_rows is not None else p.grain) is None:
            raise ValueError('The plan commits no blocks, so it has no revision to report')
        width = 1
        for ext in p.input_shape[1:]:
            width *= int(ext)
        rev, r_nc, r_pol = p.open_block['revisions'], p.position + grain, grain
        saved = rev * (r_nc - r_pol)
        return {
            'change_set': p.change_set,
            'units': {'row': 'one token position through the source forward',
                      'element': 'one feature value of one row', 'step': 'one revision of the open block'},
            'width': width,
            'no_cache': {'rows_per_revision': r_nc, 'rows': rev * r_nc, 'elements': rev * r_nc * width, 'steps': rev},
            'policy': {'rows_per_revision': r_pol, 'rows': rev * r_pol, 'elements': rev * r_pol * width, 'steps': rev},
            'saved': {'rows': saved, 'elements': saved * width, 'equivalent_tokens': saved, 'equivalent_steps': rev},
        }

    def declare_block(self, grain: int):
        p = self.p
        if not isinstance(grain, int) or isinstance(grain, bool) or grain < 2:
            raise ValueError(f'a block grain is an integer of at least 2 tokens, not {grain!r}')
        if p.block is not None and p.block != grain:
            raise ValueError(f'this capture already commits blocks of {p.block} ({p.block_source}), so it cannot be declared as {grain}')
        if p.block is None:
            p.declared_block, p.block_source = grain, 'declared'
            p._recoverability_cache = None
        return p

    def declare_canvas(self, rows: int):
        p = self.p
        if not isinstance(rows, int) or isinstance(rows, bool) or rows < 2:
            raise ValueError(f'a canvas is an integer of at least 2 rows, not {rows!r}')
        if p.canvas_rows is not None and p.canvas_rows != rows:
            raise ValueError(f'this capture already answers a canvas of {p.canvas_rows} rows, so it cannot be declared as {rows}')
        p.declare_block(rows)
        p.canvas_rows = rows
        p._recoverability_cache = None
        return p

    def truncate_recoverability(self):
        p = self.p
        key, cache = (p.declared_block, p.canvas_rows), p._shared_rec_cache
        if cache is not None and (val := cache.get(key)) is not None:
            return val
        if p._recoverability_cache is not None and p._recoverability_cache[0] == key:
            return p._recoverability_cache[1]
        plan = p.retention(p.position)
        val = (plan['recoverability'], plan['block'], plan['truncatable'], tuple(plan['length_bound_items']))
        if cache is not None:
            cache[key] = val
        p._recoverability_cache = (key, val)
        return val

    def apply_truncate(self, length: int):
        p = self.p
        p._cuda_decoder.materialize_cg_fast()
        if p._bank_bufs:
            p._bank_bufs.clear()
        if p._dkv_bufs:
            p._dkv_bufs.clear()
        p._cuda_decode_graph = None
        p.open_block = None
        if length == p.position:
            p._state_binding = p._current_state_binding()
            return p
        pool = p._pool
        if pool is not None:
            req, bank, pool_slots = p._pool_request, _LazyPoolBank(p), p._pool_slots
            for name, tensor in dict.items(p.bank):
                if name not in pool_slots and p._deposit_mgr.bank_rows(name, length) >= length:
                    bank[name] = tensor.narrow(p.bank_axes[name], 0, length)
            written, lazy = p._pool_written, bank._lazy
            for name, g in pool_slots.items():
                written[name] = length
                pages = pool.resize_one(req, name, -(-length // g['block_rows']))
                g['rows'], g['start'], g['slots'] = length, 0, pages
                if length > 0:
                    lazy.add(name)
        else:
            bank = {name: tensor.narrow(p.bank_axes[name], 0, length)
                    for name, tensor in dict.items(p.bank) if p._deposit_mgr.bank_rows(name, length) >= length}
        p.states = {
            n: ({'length': min(s['length'], length)} if type(s) is dict and len(s) == 1 and 'length' in s
                else dict(s, length=min(s['length'], length)) if isinstance(s, dict) and 'length' in s else s)
            for n, s in p.states.items()}
        p.bank, p.position = bank, length
        if p.row_rings:
            p.row_rings = {b: (r[:max(0, length)][-p.row_span[b]:] if p.row_span[b] else r[:max(0, length)]) for b, r in p.row_rings.items()}
        p._state_binding = p._current_state_binding()
        return p

    def restore_pool_rollback(self, uniform_pool: bool, saved_pos: int, saved_written, saved_slots, *, copy_pages: bool = False) -> None:
        p = self.p
        pool, req = p._pool, p._pool_request
        if uniform_pool:
            for n, g in p._pool_slots.items():
                p._pool_written[n] = saved_pos
                g.update(rows=saved_pos, start=0, slots=pool._pages[n].get(req, []))
            return
        p._pool_written = saved_written
        for n, g in p._pool_slots.items():
            r, st = saved_slots[n]
            ps = pool._pages[n].get(req, () if copy_pages else [])
            g.update(rows=r, start=st, slots=list(ps) if copy_pages else ps)

    def truncate(self, length: int):
        p = self.p
        if not 0 <= length <= p.position:
            raise ValueError(f'Cannot truncate to {length} from {p.position} committed tokens')
        if length < p.domain_min:
            raise ValueError(f'Cannot truncate to {length}: this capture proves its source guards from T={p.domain_min}, so a shorter prefix is outside the plan')
        if (canvas := p.canvas_rows) is not None and length != p.position and length % canvas:
            below = length - length % canvas
            raise ValueError(f'a canvas plan cuts only at canvas boundaries: {canvas} rows per step, and {length} is not a multiple of it (the nearest are {below} and {below + canvas})')
        recoverability, block, truncatable, length_bound_items = self.truncate_recoverability()
        if recoverability == 'block_truncatable':
            if length % block:
                raise ValueError(
                    f'Cannot truncate to {length}: this plan commits whole blocks of {block} rows, so a shorter prefix is reachable only at a block boundary; '
                    f'reaching {length} means truncating to {length - length % block} and re-committing the block that holds it, '
                    f"which is one refinement of {block} rows (the block's denoising steps, for a canvas model)")
        elif not truncatable:
            raise ValueError('State is not truncatable: ' + ', '.join(length_bound_items)
                             + ' hold rows positioned from the newest row back (evicted old rows are not kept) or an accumulator whose increments are gone, so no shorter prefix can be produced from this state')
        if type(p)._rollback_on_failure is not type(p)._ORIG_ROLLBACK:
            with p._rollback_on_failure():
                return self.apply_truncate(length)
        is_pooled = p._pool is not None
        saved_open, saved_pos, saved_states, saved_bank, saved_rings = p.open_block, p.position, p.states, p.bank, p.row_rings
        uniform_pool = (is_pooled and type(p._state_binding) is tuple
                        and len(p._state_binding) == 11 and p._state_binding[0] == '_fast_pool_u')
        saved_written = None if (not is_pooled or uniform_pool) else dict(p._pool_written)
        saved_slots = None if (not is_pooled or uniform_pool) else {n: (g['rows'], g['start']) for n, g in p._pool_slots.items()}
        _cm_tx = p._pool.transaction(p._pool_request, append_only=True) if is_pooled else nullcontext()
        try:
            with _cm_tx:
                return self.apply_truncate(length)
        except BaseException:
            self.clear_caches()
            p.open_block, p.position, p.states, p.bank, p.row_rings = saved_open, saved_pos, saved_states, saved_bank, saved_rings
            if is_pooled:
                self.restore_pool_rollback(uniform_pool, saved_pos, saved_written, saved_slots)
            p._state_binding = p._current_state_binding()
            raise

    def retained_tensors(self):
        p = self.p
        for state in p.states.values():
            yield from paged_state.iter_tensors(state)
        yield from p.bank.values()
        for ring in p.row_rings.values():
            for row in ring:
                yield from paged_state.iter_tensors(row)

    def revise(self, values):
        p = self.p
        if (grain := p.canvas_rows if p.canvas_rows is not None else p.grain) is None:
            raise Unsupported('revise() is defined only for a plan whose state commits blocks, or for a canvas plan whose step is one canvas')
        if blocked := [it['item'] for it in p.retention()['items'] if it['truncation'] == 'none']:
            raise Unsupported(
                f'revise() needs state that can be cut back to the block boundary: {", ".join(blocked)} '
                'keep no row a shorter prefix produces, so the closed prefix cannot be re-derived for the block a revision replaces')
        if p.position % grain:
            raise ValueError(f'a revision replaces one whole block, and the committed position {p.position} is not a multiple of the block {grain}')
        if p.position + grain > p.position_limit:
            raise ValueError('The revised block would exceed the captured length domain')
        self.validate_input_tensor(values, exact_rows=grain,
                                   msg=f'Expected one block of {grain} raw rows with the captured shape, device and dtype and without grad')
        binding_before = p._current_state_binding()
        if binding_before != p._state_binding:
            raise ValueError('Generated state was modified outside append/revise/reset')
        snapshot = p.snapshot()
        with torch.inference_mode(False), torch.no_grad():
            if not torch.isfinite(values).all().item():
                raise ValueError('Nonfinite revision outside the research numerical domain')
            owned = values.detach().clone(memory_format=torch.contiguous_format)
            try:
                output = p.append(owned, allow_unverified_numerics=True, _from_revise=True)
            finally:
                p.restore(snapshot)
            if p._pool_slots:
                cur = (p.states, p.row_rings, p.open_block, p.started, p.policy, p.position)
                sav = tuple(snapshot[k] for k in ('states', 'row_rings', 'open_block', 'started', 'policy', 'position'))
                _bind = _sp_binding()
                unchanged = (_bind(cur) == _bind(sav) and p.bank.keys() == snapshot['bank'].keys()
                             and all(torch.equal(t, snapshot['bank'][n]) for n, t in p.bank.items()))
            else:
                unchanged = p._current_state_binding() == binding_before
            if not unchanged:
                raise ArithmeticError('revise() moved committed state')
            p.open_block = {'start': p.position, 'rows': owned, 'revisions': 1 if p.open_block is None else p.open_block['revisions'] + 1}
            p._state_binding = p._current_state_binding()
            return output
