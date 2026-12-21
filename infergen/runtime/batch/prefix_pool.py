"""On-GPU heterogeneous prefix snapshot pool (Active + Snapshot + COW) driven by Stage 2 contracts."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
import math
import time
from typing import Any

import torch

from infergen.runtime.batch.packed_control import current_cuda_stream_ptr, load_rust_runtime
from infergen.runtime.batch.suffix_prefill import compile_suffix_prefill

_SNAP_VRAM_FRACTION = 0.12
_DEFAULT_SNAPSHOT_STRIDE = 512
_MAX_SUFFIX_GRAPHS = 8


def derive_prefix_contract(engine: Any) -> dict[str, Any]:
    probe_len = min(engine.max_seq_len, max(int(engine._block_size), 2))
    retention = engine._inner.retention(committed=probe_len)
    kv_modes = tuple(engine._kv_modes)
    dkv_modes = tuple(engine._dkv_modes)
    paged_kv_indices = tuple(i for i, m in enumerate(kv_modes) if m == 'paged')
    dense_kv_indices = tuple(i for i, m in enumerate(kv_modes) if m == 'dense')
    ring_kv_indices = tuple(i for i, m in enumerate(kv_modes) if m == 'ring')

    stage2_rec = str(retention.get('recoverability', 'length_bound'))
    has_length_bound_pool = (
        stage2_rec == 'length_bound'
        or bool(engine._ring_specs)
        or bool(engine._gd_specs)
        or bool(engine._fixed_specs)
        or bool(ring_kv_indices)
        or any(m == 'ring' for m in dkv_modes)
    )
    has_non_truncatable = (stage2_rec != 'truncatable') or has_length_bound_pool
    joint_rec = 'length_bound' if has_length_bound_pool else stage2_rec
    return {
        'stage2_recoverability': stage2_rec,
        'stage2_truncatable': bool(retention.get('truncatable', False)),
        'length_bound_items': tuple(retention.get('length_bound_items', ())),
        'joint_recoverability': joint_rec,
        'paged_kv_indices': paged_kv_indices,
        'dense_kv_indices': dense_kv_indices,
        'ring_kv_indices': ring_kv_indices,
        'has_non_truncatable': has_non_truncatable,
        'requires_snapshot': bool(has_non_truncatable or dense_kv_indices),
        'block_size': int(engine._block_size),
    }


def _d2d_copy_tensor(dst: torch.Tensor, src: torch.Tensor, rt: Any | None, stream_ptr: int) -> None:
    if (rt is not None and dst.is_cuda and src.is_cuda
            and dst.is_contiguous() and src.is_contiguous()
            and dst.dtype == src.dtype and dst.numel() == src.numel()
            and rt.cuda_available()):
        nbytes = dst.numel() * dst.element_size()
        if nbytes > 0:
            rt.memcpy_d2d_async(int(dst.data_ptr()), int(src.data_ptr()), nbytes, stream_ptr)
            return
    dst.copy_(src)


def _choose_snapshot_capacity(
    engine: Any,
    dense_kv_indices: tuple[int, ...],
    ring_kv_indices: tuple[int, ...],
    requested: int | None,
) -> int:
    one_snap_bytes = sum(
        math.prod(p.shape[1:]) * p.element_size()
        for p in (
            *(engine._kv_pools[ki] for ki in dense_kv_indices),
            *(engine._kv_pools[ki] for ki in ring_kv_indices),
            *engine._ring_pools,
            *(p for tup in engine._gd_pools for p in tup),
            *(p for tup in engine._fixed_pools for p in tup),
        )
    )
    if requested is not None:
        val = int(requested)
        if val < 1:
            raise ValueError(f'prefix_snapshot_slots must be positive, got {val}')
        return val
    default_slots = min(64, max(8, int(engine.max_slots) * 2))
    if engine.device.type != 'cuda' or one_snap_bytes <= 0:
        return default_slots
    free_bytes, _ = torch.cuda.mem_get_info(engine.device)
    fit = max(2, int(free_bytes * _SNAP_VRAM_FRACTION) // one_snap_bytes)
    return min(default_slots, fit)


class HeterogeneousSnapshotPool:
    """On-GPU Active + Snapshot + COW state manager paired with RustHostScheduler's radix tree."""

    def __init__(
        self,
        engine: Any,
        *,
        num_snapshot_slots: int | None = None,
        snapshot_stride: int = _DEFAULT_SNAPSHOT_STRIDE,
    ) -> None:
        self.engine = engine
        self.rt = load_rust_runtime()
        self.contract = derive_prefix_contract(engine)
        self.block_size = int(self.contract['block_size'])
        self.requires_snapshot = bool(self.contract['requires_snapshot'])
        self.snapshot_stride = max(self.block_size, int(snapshot_stride))

        if engine._has_exotic_history or engine._dkv_specs or engine._rust_sched is None:
            raise ValueError('Heterogeneous prefix cache requires Rust scheduler and non-exotic state pools')
        if num_snapshot_slots is not None and int(num_snapshot_slots) < 1:
            raise ValueError(f'prefix_snapshot_slots must be positive, got {int(num_snapshot_slots)}')

        suffix_spec = compile_suffix_prefill(
            engine._inner, engine._parallel_linears,
            kv_modes=engine._kv_modes, block_size=self.block_size,
        )
        if suffix_spec is None:
            raise ValueError('Failed to compile suffix prefill runner for prefix caching')
        if (suffix_spec['kv_specs'] != engine._kv_specs
                or [(b, ax, sp) for b, ax, sp, _ in suffix_spec['ring_specs']]
                    != [(b, ax, sp) for b, ax, sp, _ in engine._ring_specs]
                or [(nm, n_st) for nm, _s, n_st in suffix_spec['gd_specs']]
                    != [(nm, n_st) for nm, _s, n_st in engine._gd_specs]
                or [(nm, fk, n_st) for nm, fk, n_st in suffix_spec['fixed_specs']]
                    != [(nm, fk, n_st) for nm, fk, n_st, _m in engine._fixed_specs]):
            raise ValueError('Suffix prefill state specs do not match engine state pools')
        self.suffix_fn = suffix_spec['fn']
        self._suffix_graphs: OrderedDict[tuple[int, int, int], tuple[Any, ...]] = OrderedDict()
        self._seen_suffix_keys: set[tuple[int, int, int]] = set()
        self._capture_suffix = True
        self._suffix_captures = self._suffix_replays = 0
        self._suffix_capture_seconds = 0.0

        self.dense_kv_indices: tuple[int, ...] = self.contract['dense_kv_indices']
        self.ring_kv_indices: tuple[int, ...] = self.contract['ring_kv_indices']
        self.num_snapshot_slots = (
            _choose_snapshot_capacity(engine, self.dense_kv_indices, self.ring_kv_indices, num_snapshot_slots)
            if self.requires_snapshot else 0
        )

        with torch.inference_mode(False), torch.no_grad():
            n_s = self.num_snapshot_slots
            self.snap_dense_kv = {
                ki: torch.empty((n_s, *engine._kv_pools[ki].shape[1:]), dtype=engine._kv_pools[ki].dtype, device=engine.device)
                for ki in self.dense_kv_indices
            }
            self.snap_ring_kv = {
                ki: torch.empty((n_s, *engine._kv_pools[ki].shape[1:]), dtype=engine._kv_pools[ki].dtype, device=engine.device)
                for ki in self.ring_kv_indices
            }
            self.snap_rings = [
                torch.empty((n_s, *p.shape[1:]), dtype=p.dtype, device=p.device)
                for p in engine._ring_pools
            ] if n_s > 0 else []
            self.snap_gds = [
                tuple(torch.empty((n_s, *p.shape[1:]), dtype=p.dtype, device=p.device) for p in tup)
                for tup in engine._gd_pools
            ] if n_s > 0 else []
            self.snap_fixed = [
                tuple(torch.empty((n_s, *p.shape[1:]), dtype=p.dtype, device=p.device) for p in tup)
                for tup in engine._fixed_pools
            ] if n_s > 0 else []

        engine._rust_sched.enable_prefix_cache(
            self.block_size, self.requires_snapshot, self.num_snapshot_slots,
        )

    def _iter_snapshot_pairs(self, active_slot: int, snap_slot: int, prefix_len: int):
        for ki, snap_pool in self.snap_dense_kv.items():
            faxis = self.engine._kv_specs[ki][1]
            yield (
                self.engine._kv_pools[ki][active_slot].narrow(faxis, 0, prefix_len),
                snap_pool[snap_slot].narrow(faxis, 0, prefix_len),
            )
        for ki, snap_pool in self.snap_ring_kv.items():
            yield self.engine._kv_pools[ki][active_slot], snap_pool[snap_slot]
        for active_pool, snap_pool in zip(self.engine._ring_pools, self.snap_rings):
            yield active_pool[active_slot], snap_pool[snap_slot]
        for active_tup, snap_tup in zip(self.engine._gd_pools, self.snap_gds):
            for ap, sp in zip(active_tup, snap_tup):
                yield ap[active_slot], sp[snap_slot]
        for active_tup, snap_tup in zip(self.engine._fixed_pools, self.snap_fixed):
            for ap, sp in zip(active_tup, snap_tup):
                yield ap[active_slot], sp[snap_slot]

    def capture_snapshot(self, owner_slot: int, snap_slot: int, prefix_len: int) -> None:
        sched = self.engine._rust_sched
        sched.assert_active_exclusive(owner_slot)
        sched.assert_snapshot_writable(snap_slot, owner_slot)
        dev = self.engine.device
        stream_ptr = current_cuda_stream_ptr(dev)
        with (torch.cuda.device(dev) if dev.type == 'cuda' else nullcontext()):
            for active_t, snap_t in self._iter_snapshot_pairs(owner_slot, snap_slot, prefix_len):
                _d2d_copy_tensor(snap_t, active_t, self.rt, stream_ptr)

    def restore_snapshot_cow(self, snap_slot: int, dst_active_slot: int, prefix_len: int) -> None:
        sched = self.engine._rust_sched
        try:
            sched.assert_active_exclusive(dst_active_slot)
            dev = self.engine.device
            stream_ptr = current_cuda_stream_ptr(dev)
            with (torch.cuda.device(dev) if dev.type == 'cuda' else nullcontext()):
                for active_t, snap_t in self._iter_snapshot_pairs(dst_active_slot, snap_slot, prefix_len):
                    _d2d_copy_tensor(active_t, snap_t, self.rt, stream_ptr)
        finally:
            sched.unpin_snapshot(snap_slot)

    def _run_single_suffix(self, key, x, args, pages):
        with torch.cuda.device(x.device):
            if key in self._suffix_graphs:
                self._suffix_graphs.move_to_end(key)
                graph, static_x, _, static_pages, outputs = self._suffix_graphs[key]
                static_x.copy_(x)
                if pages is not None:
                    static_pages[0].copy_(pages[0])
            elif self._capture_suffix and key in self._seen_suffix_keys:
                started = time.perf_counter()
                static_x = x.contiguous().clone()
                graph = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream(device=x.device)
                stream.wait_stream(torch.cuda.current_stream(x.device))
                torch.cuda.synchronize(x.device)
                try:
                    with torch.cuda.graph(graph, pool=self.engine._graph_pool, stream=stream):
                        outputs = self.suffix_fn(static_x, *args)
                except RuntimeError as error:
                    if 'captur' not in str(error).lower():
                        raise
                    self._suffix_capture_seconds += time.perf_counter() - started
                    self._capture_suffix = False
                    return self.suffix_fn(x, *args)
                self._suffix_capture_seconds += time.perf_counter() - started
                self._suffix_captures += 1
                if self.engine._graph_pool is None:
                    self.engine._graph_pool = graph.pool()
                if len(self._suffix_graphs) >= _MAX_SUFFIX_GRAPHS:
                    self._suffix_graphs.popitem(last=False)
                self._suffix_graphs[key] = (graph, static_x, args, pages, outputs)
            else:
                if len(self._seen_suffix_keys) < 256:
                    self._seen_suffix_keys.add(key)
                return self.suffix_fn(x, *args)
            graph.replay()
            self._suffix_replays += 1
            return outputs[0].clone(), outputs[1], outputs[2]

    def _run_packed_suffix_segments(self, segs: list[tuple[int, torch.Tensor, int]]) -> torch.Tensor:
        engine = self.engine
        sched = engine._rust_sched
        k_segs = len(segs)
        seg_lens = [int(seg_x.shape[0]) for _, seg_x, _ in segs]
        max_seg_len = max(seg_lens)
        start_positions = [int(sp) for _, _, sp in segs]
        slot_ids_list = [int(sid) for sid, _, _ in segs]
        seg_starts, cu_list, cursor = [], [0], 0
        for seg_l in seg_lens:
            seg_starts.append(cursor)
            cursor += seg_l
            cu_list.append(cursor)
        x_seg = segs[0][1] if k_segs == 1 else torch.cat([sx for _, sx, _ in segs], dim=0)
        if k_segs == 1:
            pos_seg = torch.arange(start_positions[0], start_positions[0] + seg_lens[0], dtype=torch.int64, device=engine.device)
        elif len(set(seg_lens)) == 1 and len(set(start_positions)) == 1:
            pos_seg = torch.arange(start_positions[0], start_positions[0] + seg_lens[0], dtype=torch.int64, device=engine.device).repeat(k_segs)
        else:
            pos_seg = torch.cat([
                torch.arange(sp, sp + sl, dtype=torch.int64, device=engine.device)
                for sp, sl in zip(start_positions, seg_lens)
            ], dim=0)
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=engine.device)
        start_pos_t = torch.tensor(start_positions, dtype=torch.int32, device=engine.device)
        slot_ids_t = torch.tensor(slot_ids_list, dtype=torch.int64, device=engine.device)
        last_indices = torch.tensor(
            [s + sl - 1 for s, sl in zip(seg_starts, seg_lens)],
            dtype=torch.int64, device=engine.device,
        )
        bt_gpu = pblks_by_seg = pblks_2d = bt_cpu_rows = None
        if engine._pager is not None:
            engine._pager.sync_to_gpu()
            bt_gpu = engine._pager.block_table_gpu
            if engine.device.type != 'cuda':
                bt_cpu_rows = [sched.block_table_row(sid) for sid in slot_ids_list]
            max_need_blks = max((sp + sl + self.block_size - 1) // self.block_size for sp, sl in zip(start_positions, seg_lens))
            if k_segs > 1 and len(set(seg_lens)) == 1 and len(set(start_positions)) == 1:
                pblks_2d = bt_gpu.index_select(0, slot_ids_t)[:, :max_need_blks].to(torch.int64)
            pblks_by_seg = [
                bt_gpu[sid, :(sp + sl + self.block_size - 1) // self.block_size].to(torch.int64)
                for sid, sp, sl in zip(slot_ids_list, start_positions, seg_lens)
            ]

        args = (
            pos_seg, seg_starts, seg_lens, cu_seqlens, max_seg_len,
            start_positions, start_pos_t, slot_ids_list, slot_ids_t, last_indices,
            bt_gpu, pblks_by_seg, pblks_2d, bt_cpu_rows,
            *engine._flat_state_pools,
        )
        if (engine.use_cudagraph and k_segs == 1 and start_positions[0] > 0
                and max_seg_len <= self.block_size):
            key = (slot_ids_list[0], start_positions[0], max_seg_len)
            last_hs, hist_ok, out_ok = self._run_single_suffix(key, x_seg, args, pblks_by_seg)
        else:
            last_hs, hist_ok, out_ok = self.suffix_fn(x_seg, *args)
        engine._assert_step_finite(hist_ok, out_ok, 'Nonfinite suffix prefill output')
        return last_hs

    def prefill_slot_with_prefix(
        self,
        slot_id: int,
        prompt_tensor: torch.Tensor,
        matched_len: int,
        snap_slot: int | None,
        savepoints: list[int],
    ) -> torch.Tensor:
        engine = self.engine
        sched = engine._rust_sched
        if matched_len > 0 and snap_slot is not None:
            self.restore_snapshot_cow(snap_slot, slot_id, matched_len)
        else:
            sched.assert_active_exclusive(slot_id)

        p_len = int(prompt_tensor.shape[0])
        if matched_len == 0 and p_len == 1 and engine._needs_singleton_for_l1:
            return engine._prefill_slot_hidden(slot_id, prompt_tensor)[0]
        savepoint_set = set(savepoints)
        targets = (list(savepoints) + [p_len]) if self.requires_snapshot else [p_len]
        ch = int(engine.prefill_chunk_size) if engine.prefill_chunk_size > 0 else 0
        seg_ends: list[int] = []
        prev = matched_len
        for target in targets:
            if target <= prev:
                continue
            if ch > 0 and (target - prev) > ch:
                seg_ends.extend(range(prev + ch, target, ch))
            seg_ends.append(target)
            prev = target

        cur = matched_len
        last_h = None
        for seg_end in seg_ends:
            if seg_end <= cur:
                continue
            last_h = self._run_packed_suffix_segments([(slot_id, prompt_tensor[cur:seg_end], cur)])
            if self.requires_snapshot and seg_end in savepoint_set:
                s_id = sched.acquire_snapshot_for_write(slot_id)
                if s_id is not None:
                    try:
                        self.capture_snapshot(slot_id, s_id, seg_end)
                    except BaseException:
                        sched.abort_snapshot_write(s_id, slot_id)
                        raise
                    sched.seal_prefix_savepoint(slot_id, seg_end, s_id)
            cur = seg_end

        if not self.requires_snapshot and savepoints:
            sched.seal_prefix_savepoint(slot_id, savepoints[-1], None)
        return last_h

    def _flush_packable_micro(
        self,
        micro: list[tuple[int, int, torch.Tensor, int, list[int]]],
        hidden_by_req: dict[int, torch.Tensor],
    ) -> None:
        sched = self.engine._rust_sched
        hs = self._run_packed_suffix_segments([(m[1], m[2], m[3]) for m in micro])
        for row_i, m in enumerate(micro):
            hidden_by_req[m[0]] = hs[row_i:row_i + 1]
            if not self.requires_snapshot and m[4]:
                sched.seal_prefix_savepoint(m[1], m[4][-1], None)

    def prefill_batch_with_prefix(
        self,
        items: list[tuple[int, int, torch.Tensor, int, int | None, list[int]]],
        max_packed_tokens: int = 4096,
    ) -> dict[int, torch.Tensor]:
        engine = self.engine
        sched = engine._rust_sched
        hidden_by_req: dict[int, torch.Tensor] = {}
        packable: list[tuple[int, int, torch.Tensor, int, list[int]]] = []
        chunked: list[tuple[int, int, torch.Tensor, int, int | None, list[int]]] = []
        pending_pins = {
            req_idx: snap_slot
            for req_idx, _sid, _pt, mlen, snap_slot, _sps in items
            if mlen > 0 and snap_slot is not None
        }

        try:
            for req_idx, slot_id, p_t, matched_len, snap_slot, savepoints in items:
                sched.assert_active_exclusive(slot_id)
                if matched_len == 0 and int(p_t.shape[0]) == 1 and engine._needs_singleton_for_l1:
                    hidden_by_req[req_idx] = engine._prefill_slot_hidden(slot_id, p_t)[0]
                    continue
                need_chunk = (
                    (self.requires_snapshot and bool(savepoints))
                    or (engine.prefill_chunk_size > 0 and (int(p_t.shape[0]) - matched_len) > engine.prefill_chunk_size)
                )
                if need_chunk:
                    chunked.append((req_idx, slot_id, p_t, matched_len, snap_slot, savepoints))
                else:
                    if matched_len > 0 and snap_slot is not None:
                        pending_pins.pop(req_idx, None)
                        self.restore_snapshot_cow(snap_slot, slot_id, matched_len)
                    packable.append((req_idx, slot_id, p_t[matched_len:], matched_len, savepoints))

            if packable:
                packable.sort(key=lambda it: (it[3], int(it[2].shape[0]), it[0]))
                micro: list[tuple[int, int, torch.Tensor, int, list[int]]] = []
                micro_toks = 0
                for item in packable:
                    sl = int(item[2].shape[0])
                    if micro and micro_toks + sl > max_packed_tokens:
                        self._flush_packable_micro(micro, hidden_by_req)
                        micro, micro_toks = [item], sl
                    else:
                        micro.append(item)
                        micro_toks += sl
                if micro:
                    self._flush_packable_micro(micro, hidden_by_req)

            for req_idx, slot_id, p_t, matched_len, snap_slot, savepoints in chunked:
                pending_pins.pop(req_idx, None)
                hidden_by_req[req_idx] = self.prefill_slot_with_prefix(
                    slot_id, p_t, matched_len, snap_slot, savepoints,
                )
        except BaseException:
            for s_id in pending_pins.values():
                sched.unpin_snapshot(s_id)
            raise
        return hidden_by_req

    def warmup_suffix(self, example_tensor: torch.Tensor) -> None:
        engine = self.engine
        if example_tensor.shape[0] < 2:
            return
        bs = min(self.block_size, max(1, int(example_tensor.shape[0]) // 2))
        ok0 = True
        ok1 = (engine.max_slots >= 2)
        if engine._pager is not None:
            engine._pager.reset_all()
            ok0 = engine._pager.ensure_blocks(0, int(example_tensor.shape[0]))
            ok1 = ok0 and (engine.max_slots >= 2) and engine._pager.ensure_blocks(1, int(example_tensor.shape[0]))
        if not ok0:
            if engine._pager is not None:
                self.reset()
                engine._pager.reset_all()
            return
        self._run_packed_suffix_segments([(0, example_tensor[:bs], 0)])
        if int(example_tensor.shape[0]) > bs:
            self._run_packed_suffix_segments([(0, example_tensor[bs:], bs)])
            if ok1:
                self._run_packed_suffix_segments([(1, example_tensor[:bs], 0)])
                self._run_packed_suffix_segments([
                    (0, example_tensor[bs:], bs),
                    (1, example_tensor[bs:], bs),
                ])
        if engine._pager is not None:
            self.reset()
            engine._pager.reset_all()

    def stats(self) -> dict[str, Any]:
        return dict(self.engine._rust_sched.prefix_cache_stats(),
                    suffix_captures=self._suffix_captures, suffix_replays=self._suffix_replays,
                    suffix_capture_seconds=self._suffix_capture_seconds)

    def reset(self) -> None:
        self._suffix_captures = self._suffix_replays = 0
        self._suffix_capture_seconds = 0.0
        self._suffix_graphs.clear()
        self._seen_suffix_keys.clear()
        self.engine._rust_sched.clear_prefix_cache(current_cuda_stream_ptr(self.engine.device))


def empty_prefix_stats() -> dict[str, Any]:
    return {
        'requests': 0, 'hits': 0, 'hit_rate': 0.0,
        'cached_prompt_tokens': 0, 'total_prompt_tokens': 0, 'token_hit_rate': 0.0,
        'savepoints_sealed': 0, 'cow_restores': 0,
        'evictions_blocks': 0, 'evictions_snapshots': 0,
        'suffix_captures': 0, 'suffix_replays': 0, 'suffix_capture_seconds': 0.0,
    }


def init_engine_prefix_pool(
    engine: Any,
    *,
    enable_prefix_cache: bool,
    prefix_snapshot_slots: int | None,
    prefix_snapshot_stride: int,
) -> HeterogeneousSnapshotPool | None:
    if not enable_prefix_cache:
        return None
    if engine.scheduler_backend != 'rust' or engine._rust_sched is None:
        raise ValueError('enable_prefix_cache=True requires the Rust scheduler backend')
    return HeterogeneousSnapshotPool(
        engine, num_snapshot_slots=prefix_snapshot_slots, snapshot_stride=prefix_snapshot_stride,
    )
