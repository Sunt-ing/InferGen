"""NativeBatchEngine continuous-batching scheduler and runner."""
from __future__ import annotations
from contextlib import nullcontext
import gc
import math

from typing import Any
import torch
from infergen.ir import BucketRunnerSpec

import infergen.kernels.custom_ops  # noqa: F401 - register infergen custom ops
from infergen.compiler.history import FiniteDomainError
from infergen.compiler.program import _peephole_fusions, _sync_parallel_linears, get_static_history_spec
from infergen.compiler.program.fusions import _collect_parallel_linears
from infergen.runtime.batch.eligibility import can_batch_program
from infergen.runtime.batch.gpu_stepper import run_generate_loop
from infergen.runtime.batch.helpers import _unwrap_program, _write_ring_slice
from infergen.runtime.batch.packed_control import (
    current_cuda_stream_ptr,
    extract_graph_exec_handle,
)
from infergen.runtime.batch.paged_pool import PAGED_BLOCK_SIZE, plan_kv_pools
from infergen.runtime.batch.prefill_codegen import _compile_packed_prefill
from infergen.runtime.batch.prefix_pool import (
    derive_prefix_contract,
    empty_prefix_stats,
    init_engine_prefix_pool,
)
from infergen.runtime.batch.rust_runtime import init_engine_scheduler
from infergen.runtime.batch.step_codegen import _compile_batch_step

_DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_LINEAR_FUSION_VRAM_FRACTION = 0.15
_LINEAR_FUSION_VRAM_CAP = 2 * (1024 ** 3)
_MAX_PACKED_PREFILL_TOKENS = 4096
_AUTO_COMPILE_MAX_SCHEDULE = 1500


class NativeBatchEngine:
    """Continuous-batching native engine over static-shape bucketed step graphs."""

    @staticmethod
    def _release_single_seq_buffers(prog):
        if getattr(prog, '_cuda_decode_graph', None) is not None:
            prog._cuda_decode_graph = None
        for attr in ('_bank_bufs', '_dkv_bufs', 'bank', 'states'):
            container = getattr(prog, attr, None)
            if container:
                container.clear()
        row_rings = getattr(prog, 'row_rings', None)
        if row_rings:
            for ring in row_rings.values():
                ring.clear()

    def __init__(
        self,
        program,
        head,
        *,
        max_batch_size=64,
        max_seq_len=2048,
        use_cudagraph=True,
        buckets=None,
        prefill_chunk_size=0,
        compile_max_bucket='auto',
        kv_layout='auto',
        block_size=PAGED_BLOCK_SIZE,
        scheduler='auto',
        enable_prefix_cache=False,
        prefix_snapshot_slots=None,
        prefix_snapshot_stride=512,
        gpu_memory_utilization=None,
        kv_cache_memory_bytes=None,
    ):
        if max_batch_size < 1:
            raise ValueError(f'max_batch_size must be at least 1, got {max_batch_size}')
        if max_seq_len < 1:
            raise ValueError(f'max_seq_len must be at least 1, got {max_seq_len}')
        if scheduler not in ('auto', 'rust', 'python'):
            raise ValueError(f"Unknown scheduler {scheduler!r}; expected 'auto', 'rust', or 'python'")
        inner = _unwrap_program(program)
        if not can_batch_program(inner):
            raise ValueError('Program is not supported by NativeBatchEngine')

        self._inner = inner
        self.head = head
        self.device = inner.input_device
        self._scheduler_req = scheduler
        self._rust_rt = None
        self._rust_sched = None
        self._packed_slab = None
        self.scheduler_backend = 'python'
        self.prefill_chunk_size = int(prefill_chunk_size)
        self.max_seq_len = min(int(max_seq_len), int(inner.position_limit))
        self.use_cudagraph = bool(use_cudagraph and self.device.type == 'cuda')
        self.compile_max_bucket = (
            (len(inner.schedule) <= _AUTO_COMPILE_MAX_SCHEDULE)
            if compile_max_bucket == 'auto' else bool(compile_max_bucket)
        )
        self._prefill_prog = inner.clone()
        if hasattr(self._prefill_prog, 'disable_cuda_decode_graph'):
            self._prefill_prog.disable_cuda_decode_graph()
        self._prefill_prog._bufs_owned = False
        self._release_single_seq_buffers(inner)
        self._graph_pool = None
        self._bucket_runners = {}

        probe_spec = _compile_batch_step(inner, 1, head=head, parallel_linears=({}, set()))
        if probe_spec is None:
            raise ValueError('Failed to compile batched step function for program')
        self._kv_specs = probe_spec['kv_specs']
        self._dkv_specs = probe_spec['derived_kv_specs']
        self._ring_specs = probe_spec['ring_specs']
        self._gd_specs = probe_spec['gd_specs']
        self._fixed_specs = probe_spec['fixed_specs']
        self._has_exotic_history = bool(probe_spec['has_exotic_history'])
        if self._has_exotic_history:
            self.use_cudagraph = False

        with self._dev_ctx():
            templates, fixed_slot_bytes, ring_one_slot, est_one_slot = self._probe_state_templates()
            self._init_parallel_linears(est_one_slot)
            self._release_single_seq_buffers(inner)
            self._release_single_seq_buffers(self._prefill_prog)
            if self.device.type == 'cuda':
                gc.collect()
            kv_plan = plan_kv_pools(
                inner, self._kv_specs, self._dkv_specs, templates[0], templates[1],
                fixed_slot_bytes=fixed_slot_bytes, ring_one_slot=ring_one_slot,
                max_batch_size=max_batch_size, max_seq_len=self.max_seq_len,
                device=self.device, kv_layout=kv_layout, block_size=block_size,
                prefer_paged=bool(enable_prefix_cache),
                use_cudagraph=self.use_cudagraph,
                gpu_memory_utilization=gpu_memory_utilization,
                kv_cache_memory_bytes=kv_cache_memory_bytes,
            )
            self._allocate_state_pools(kv_plan, *templates)
            self._init_packed_prefill_and_buckets(buckets)
            self._prefix_pool = init_engine_prefix_pool(
                self,
                enable_prefix_cache=bool(enable_prefix_cache),
                prefix_snapshot_slots=prefix_snapshot_slots,
                prefix_snapshot_stride=int(prefix_snapshot_stride),
            )
        self.prefix_cache_enabled = (self._prefix_pool is not None)

    def _probe_state_templates(self):
        """Run a tiny 2-token prefill probe to discover runtime state shapes, dtypes, and byte footprints."""
        inner = self._inner
        kv_t, dkv_t, ring_t, gd_t, fixed_t = [], [], [], [], []
        with torch.inference_mode(False), torch.no_grad():
            self._prefill_prog.reset()
            probe_len = min(2, self.max_seq_len)
            saved_max_len = self._prefill_prog.max_length
            self._prefill_prog.max_length = probe_len
            try:
                probe_tok = torch.zeros((probe_len, *inner.input_shape), dtype=inner.input_dtype, device=self.device)
                self._prefill_prog.append(probe_tok, allow_unverified_numerics=True)
                for fname, faxis, _wlim in self._kv_specs:
                    t = self._prefill_prog.bank[fname]
                    per_slot = list(t.shape)
                    per_slot[faxis] = self.max_seq_len
                    kv_t.append((tuple(per_slot), t.dtype, t.device))
                for _dkey, _ref_ki, _all_kis, subpos, _init_fn, bsh, dt, dev in self._dkv_specs:
                    dkv_ax = len(bsh) - 2
                    per_slot = [self.max_seq_len * subpos if i == dkv_ax else s for i, s in enumerate(bsh)]
                    dkv_t.append((tuple(per_slot), dt, dev, dkv_ax))
                for base_name, b_axis, span, _fill in self._ring_specs:
                    t = self._prefill_prog.row_rings[base_name][0]
                    per_slot = list(t.shape)
                    per_slot[b_axis] = span
                    ring_t.append((tuple(per_slot), t.dtype, t.device))
                for node_name, _sub, n_st in self._gd_specs:
                    st_tuple = self._prefill_prog.states[node_name]
                    if len(st_tuple) != n_st:
                        raise RuntimeError(f'State tuple length mismatch at {node_name}')
                    gd_t.append(tuple((tuple(st.shape[1:]), st.dtype, st.device) for st in st_tuple))
                for _nm, _fk, _nst, meta_tup in self._fixed_specs:
                    fixed_t.append(meta_tup)
            finally:
                self._prefill_prog.reset()
                self._prefill_prog.max_length = saved_max_len
                if self._prefill_prog._bank_bufs:
                    self._prefill_prog._bank_bufs.clear()
        fixed_slot_bytes = ring_one_slot = 0
        for per_slot, dt, _dev in ring_t:
            sz = math.prod(per_slot) * dt.itemsize
            fixed_slot_bytes += sz
            ring_one_slot += sz
        for st_list in gd_t:
            for per_slot, dt, _dev in st_list:
                fixed_slot_bytes += math.prod(per_slot) * dt.itemsize
        for st_list in fixed_t:
            for per_slot, dt, _dev in st_list:
                sz = math.prod(per_slot) * dt.itemsize
                fixed_slot_bytes += sz
                ring_one_slot += sz
        est_one_slot = (
            fixed_slot_bytes
            + sum(math.prod(sh) * dt.itemsize for sh, dt, _ in kv_t)
            + sum(math.prod(sh) * dt.itemsize for sh, dt, _, _ in dkv_t)
        )
        return (kv_t, dkv_t, ring_t, gd_t, fixed_t), fixed_slot_bytes, ring_one_slot, est_one_slot

    def _init_parallel_linears(self, est_one_slot):
        inner = self._inner
        peep_skip, peep_fused = _peephole_fusions(inner)
        cache_key = (frozenset(peep_skip), frozenset(peep_fused))
        cache_owner = inner if getattr(inner, '_parallel_linear_cache', None) is not None else self._prefill_prog
        existing_cache = getattr(cache_owner, '_parallel_linear_cache', None)
        if existing_cache is not None and existing_cache[0] == cache_key and existing_cache[1][0]:
            fused_lead, fused_skip = existing_cache[1]
            self._parallel_linear_sync = getattr(cache_owner, '_parallel_linear_sync', None)
            self.fused_linear_bytes = 0
        else:
            if self.device.type == 'cuda':
                self._release_single_seq_buffers(inner)
                self._release_single_seq_buffers(self._prefill_prog)
                gc.collect()
                torch.cuda.empty_cache()
                free_bytes, _total_bytes = torch.cuda.mem_get_info(self.device)
                headroom = max(0, free_bytes - est_one_slot - 2 * (1024 ** 3))
                linear_budget = min(int(free_bytes * _LINEAR_FUSION_VRAM_FRACTION), _LINEAR_FUSION_VRAM_CAP, headroom)
            else:
                linear_budget = None
            fused_lead, fused_skip, self.fused_linear_bytes, sync_entries = _collect_parallel_linears(
                inner, peep_skip, peep_fused, max_extra_bytes=linear_budget,
            )
            self._parallel_linear_sync = sync_entries
            if fused_lead and hasattr(inner, '_parallel_linear_cache'):
                inner._parallel_linear_cache = (cache_key, (fused_lead, fused_skip))
                inner._parallel_linear_sync = sync_entries
        self._parallel_linears = (fused_lead, fused_skip)

    def prefix_cache_contract(self) -> dict[str, Any]:
        return self._prefix_pool.contract if self._prefix_pool is not None else derive_prefix_contract(self)

    def prefix_cache_stats(self) -> dict[str, Any]:
        return self._prefix_pool.stats() if self._prefix_pool is not None else empty_prefix_stats()

    def reset_prefix_cache(self) -> None:
        if self._prefix_pool is not None:
            self._prefix_pool.reset()

    def _allocate_state_pools(self, kv_plan, kv_templates, dkv_templates, ring_templates, gd_templates, fixed_templates):
        self._kv_modes, self._kv_caps = kv_plan['kv_modes'], kv_plan['kv_caps']
        self._dkv_modes, self._dkv_caps = kv_plan['dkv_modes'], kv_plan['dkv_caps']
        self._use_paged, self._block_size = kv_plan['use_paged'], kv_plan['block_size']
        self.max_slots, self.bytes_per_slot = kv_plan['max_slots'], kv_plan['bytes_per_slot']
        init_engine_scheduler(self, kv_plan)
        with torch.inference_mode(False), torch.no_grad():
            self._kv_pools = []
            for (_fname, faxis, _wlim), (per_slot, dt, dev), km, cap in zip(
                self._kv_specs, kv_templates, self._kv_modes, self._kv_caps,
            ):
                sh = list(per_slot)
                sh[faxis] = cap
                dim0 = kv_plan['num_blocks'] if km == 'paged' else self.max_slots
                pool = torch.empty((dim0, *sh), dtype=dt, device=dev)
                pool[0].narrow(faxis, 0, 1).zero_()
                self._kv_pools.append(pool)
            self._dkv_pools = []
            for (_dkey, _ref_ki, _all_kis, subpos, _init_fn, _bsh, _dt, _dev), (per_slot, dt, dev, dkv_ax), cap in zip(
                self._dkv_specs, dkv_templates, self._dkv_caps,
            ):
                sh = list(per_slot)
                sh[dkv_ax] = cap
                pool = torch.empty((self.max_slots, *sh), dtype=dt, device=dev)
                pool[0].narrow(dkv_ax, 0, min(subpos, cap)).zero_()
                self._dkv_pools.append(pool)
            self._ring_pools = [
                torch.zeros((self.max_slots + 1, *per_slot), dtype=dt, device=dev)
                for per_slot, dt, dev in ring_templates
            ]
            self._gd_pools = [
                tuple(torch.zeros((self.max_slots, *per_slot), dtype=dt, device=dev)
                      for per_slot, dt, dev in st_list)
                for st_list in gd_templates
            ]
            self._fixed_pools = [
                tuple(torch.zeros((self.max_slots + 1, *per_slot), dtype=dt, device=dev)
                      for per_slot, dt, dev in st_list)
                for st_list in fixed_templates
            ]
        self._flat_state_pools = (
            *self._kv_pools, *self._dkv_pools, *self._ring_pools,
            *(pool for tup in self._gd_pools for pool in tup),
            *(pool for tup in self._fixed_pools for pool in tup),
        )
        self._step_extra_args = (
            (self._pager.block_table_gpu, *self._flat_state_pools)
            if self._use_paged else self._flat_state_pools
        )

    def _init_packed_prefill_and_buckets(self, buckets):
        inner = self._inner
        self._needs_singleton_for_l1 = inner._needs_singleton_step
        self._only_ol_histories = all(
            (spec := get_static_history_spec(sub)) is not None and spec[0] == 'sdpa'
            for kind, _n, sub, _d in inner.schedule if kind == 'history'
        )
        self._packed_prefill_fn = None
        packed_spec = (
            _compile_packed_prefill(
                inner, self.head, self._parallel_linears,
                kv_modes=self._kv_modes, dkv_modes=self._dkv_modes, block_size=self._block_size,
            ) if not self._fixed_specs else None
        )
        if (packed_spec is not None
                and packed_spec['kv_specs'] == self._kv_specs
                and [s[0] for s in packed_spec['derived_kv_specs']] == [s[0] for s in self._dkv_specs]
                and [(b, ax, sp) for b, ax, sp, _ in packed_spec['ring_specs']]
                    == [(b, ax, sp) for b, ax, sp, _ in self._ring_specs]
                and [(nm, n_st) for nm, _s, n_st in packed_spec['gd_specs']]
                    == [(nm, n_st) for nm, _s, n_st in self._gd_specs]):
            self._packed_prefill_fn = packed_spec['fn']
        if buckets is None:
            b_list = [b for b in _DEFAULT_BUCKETS if b <= self.max_slots]
        else:
            b_list = [int(b) for b in buckets if 1 <= int(b) <= self.max_slots]
        if self.max_slots not in b_list:
            b_list.append(self.max_slots)
        self.buckets = tuple(sorted(set(b_list)))

    def _select_bucket(self, n_active):
        for b in self.buckets:
            if b >= n_active:
                return b
        return self.buckets[-1]

    def _get_bucket_runner(self, bucket: int) -> BucketRunnerSpec:
        runner = self._bucket_runners.get(bucket)
        if runner is not None:
            return runner
        spec = _compile_batch_step(
            self._inner,
            bucket,
            head=self.head,
            parallel_linears=self._parallel_linears,
            kv_modes=self._kv_modes,
            dkv_modes=self._dkv_modes,
            block_size=self._block_size,
            use_bad_flag=(self.device.type == 'cuda'),
        )
        if spec is None:
            raise RuntimeError(f'Failed to compile batched step for bucket={bucket}')
        orig_step_fn = spec['fn']
        step_fn = orig_step_fn
        is_cuda = (self.device.type == 'cuda')
        packed_meta = (self._inner.input_dtype == torch.int64 and self._inner.input_shape == ())

        with torch.inference_mode(False), torch.no_grad():
            if packed_meta and self._packed_slab is not None:
                slab = self._packed_slab
                cpu_meta = None
                gpu_meta = slab.gpu_header_i64[:4, :bucket]
                static_x = slab.gpu_row(0, bucket)
                static_pos = slab.gpu_row(1, bucket)
                static_slots = slab.gpu_row(2, bucket)
                static_kvlens = slab.gpu_row(3, bucket)
            elif packed_meta:
                cpu_meta = torch.empty((4, bucket), dtype=torch.int64, pin_memory=is_cuda)
                gpu_meta = torch.empty((4, bucket), dtype=torch.int64, device=self.device)
                static_x = gpu_meta[0]
                static_pos = gpu_meta[1]
                static_slots = gpu_meta[2]
                static_kvlens = gpu_meta[3]
            else:
                cpu_meta = None
                gpu_meta = None
                static_x = torch.zeros((bucket, *self._inner.input_shape), dtype=self._inner.input_dtype, device=self.device)
                static_pos = torch.zeros(bucket, dtype=torch.int64, device=self.device)
                static_slots = torch.full((bucket,), -1, dtype=torch.int64, device=self.device)
                static_kvlens = torch.ones(bucket, dtype=torch.int64, device=self.device)

            def _capture_graph(fn):
                # Populate with inactive padded slots (-1) so capture NEVER mutates live slots.
                static_x.zero_()
                static_pos.zero_()
                static_slots.fill_(-1)
                static_kvlens.fill_(1)
                with torch.cuda.device(self.device):
                    stream = torch.cuda.Stream(device=self.device)
                    stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(stream):
                        for _ in range(2):
                            _ = fn(static_x, static_pos, static_slots, static_kvlens, *self._step_extra_args)
                    torch.cuda.current_stream(self.device).wait_stream(stream)
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._graph_pool, stream=stream):
                        out = fn(static_x, static_pos, static_slots, static_kvlens, *self._step_extra_args)
                    if self._graph_pool is None:
                        self._graph_pool = g.pool()
                    return g, out

            graph = None
            static_out = None
            compiled_active = False
            if self.use_cudagraph:
                top_buckets = (
                    (self.buckets[-1], self.buckets[-2])
                    if (len(self.buckets) >= 2 and self.buckets[-1] >= 128)
                    else (self.buckets[-1],)
                )
                if (self.compile_max_bucket
                        and bucket >= 32
                        and bucket in top_buckets
                        and not self._has_exotic_history
                        and not torch.are_deterministic_algorithms_enabled()):
                    try:
                        cand_fn = torch.compile(
                            orig_step_fn, dynamic=False, options={'triton.cudagraphs': False},
                        )
                        graph, static_out = _capture_graph(cand_fn)
                        step_fn = cand_fn
                        compiled_active = True
                    except Exception:
                        step_fn = orig_step_fn
                        graph = None
                        static_out = None
                if graph is None:
                    try:
                        graph, static_out = _capture_graph(orig_step_fn)
                    except Exception:
                        graph = None
                        static_out = None

        runner = {
            'bucket': bucket,
            'fn': step_fn,
            'compiled': compiled_active,
            'packed': packed_meta,
            'cpu_meta': cpu_meta,
            'gpu_meta': gpu_meta,
            'static_x': static_x,
            'static_pos': static_pos,
            'static_slots': static_slots,
            'static_kvlens': static_kvlens,
            'graph': graph,
            'graph_exec': extract_graph_exec_handle(graph),
            'static_out': static_out,
        }
        self._bucket_runners[bucket] = runner
        return runner

    def _to_input_tensor(self, seq):
        if isinstance(seq, torch.Tensor):
            return seq.to(device=self.device, dtype=self._inner.input_dtype)
        return torch.tensor(seq, dtype=self._inner.input_dtype, device=self.device)

    def _assert_step_finite(self, hist_ok, out_ok, msg='Nonfinite batched decode output'):
        if self.device.type == 'cuda':
            torch._assert_async(hist_ok, 'history contraction result is outside the finite inference domain')
            if out_ok is not hist_ok:
                torch._assert_async(out_ok, msg)
        else:
            if not bool(hist_ok.item()):
                raise FiniteDomainError('history contraction result is outside the finite inference domain')
            if out_ok is not hist_ok and not bool(out_ok.item()):
                raise ArithmeticError(msg)

    def _fill_runner_meta(self, runner, active):
        pad = runner['bucket'] - len(active)
        xs = [e[2] for e in active] + ([0] * pad)
        poss = [e[3] for e in active] + ([0] * pad)
        slots = [e[1] for e in active] + ([-1] * pad)
        kvlens = [e[3] + 1 for e in active] + ([1] * pad)
        if runner['packed']:
            cpu_meta = runner['cpu_meta']
            cpu_meta.copy_(torch.tensor((xs, poss, slots, kvlens), dtype=torch.int64))
            runner['gpu_meta'].copy_(cpu_meta, non_blocking=(self.device.type == 'cuda'))
        else:
            runner['static_x'].copy_(torch.tensor(xs, dtype=self._inner.input_dtype))
            runner['static_pos'].copy_(torch.tensor(poss, dtype=torch.int64))
            runner['static_slots'].copy_(torch.tensor(slots, dtype=torch.int64))
            runner['static_kvlens'].copy_(torch.tensor(kvlens, dtype=torch.int64))

    def _dev_ctx(self):
        return torch.cuda.device(self.device) if self.device.type == 'cuda' else nullcontext()

    def _run_bucket_graph(self, runner):
        with self._dev_ctx():
            graph = runner['graph']
            if graph is not None:
                g_exec = runner.get('graph_exec', 0)
                if g_exec and self._rust_rt is not None and self._rust_rt.cuda_graph_ffi_available():
                    self._rust_rt.graph_launch(g_exec, current_cuda_stream_ptr(self.device))
                else:
                    graph.replay()
                return runner['static_out'], True
            return runner['fn'](
                runner['static_x'], runner['static_pos'], runner['static_slots'], runner['static_kvlens'],
                *self._step_extra_args,
            ), False

    def _warmup_example_prompt(self, example_prompt: Any, eff_max: int) -> None:
        p_t = self._to_input_tensor(example_prompt)
        if p_t.shape[0] <= 0:
            return
        p_t = p_t[:self.max_seq_len]
        if self._pager is not None:
            if self._prefix_pool is not None:
                self._prefix_pool.reset()
            self._pager.reset_all()
            self._pager.ensure_blocks(0, int(p_t.shape[0]))
        can_pack = (
            self._packed_prefill_fn is not None
            and p_t.shape[0] <= _MAX_PACKED_PREFILL_TOKENS
            and not (self._needs_singleton_for_l1 and p_t.shape[0] == 1)
            and not (self.prefill_chunk_size and p_t.shape[0] > self.prefill_chunk_size)
        )
        if can_pack:
            self._prefill_slots_packed([(0, p_t)])
            if eff_max >= 2 and 2 * p_t.shape[0] <= _MAX_PACKED_PREFILL_TOKENS:
                if self._pager is None or self._pager.ensure_blocks(1, int(p_t.shape[0])):
                    self._prefill_slots_packed([(0, p_t), (1, p_t)])
        else:
            self._prefill_slot(0, p_t)
        if self._pager is not None:
            if self._prefix_pool is not None:
                self._prefix_pool.reset()
            self._pager.reset_all()
        if self._prefix_pool is not None and p_t.shape[0] >= 2:
            self._prefix_pool.warmup_suffix(p_t)

    def warmup(self, example_prompt: Any = None, max_batch_size: int | None = None, compile_max_bucket: bool | None = None) -> None:
        """Pre-warm prefill path and pre-capture CUDA graphs for buckets up to max_batch_size."""
        if compile_max_bucket is not None:
            want = bool(compile_max_bucket)
            if want and not self.compile_max_bucket:
                prev = self._bucket_runners.get(self.buckets[-1])
                if prev is not None and not prev.get('compiled'):
                    self._bucket_runners.pop(self.buckets[-1], None)
            self.compile_max_bucket = want
        eff_max = self.max_slots if max_batch_size is None else min(int(max_batch_size), self.max_slots)
        _sync_parallel_linears(self._parallel_linear_sync)
        with self._dev_ctx(), torch.inference_mode(False), torch.no_grad():
            if example_prompt is not None:
                self._warmup_example_prompt(example_prompt, eff_max)
            for b in self.buckets:
                if b <= eff_max or b == self._select_bucket(eff_max):
                    self._get_bucket_runner(b)
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)

    def _prefill_slot_hidden(self, slot_id, prompt_tensor):
        prompt_len = int(prompt_tensor.shape[0])
        if prompt_len < 1:
            raise ValueError('Prompt must contain at least one token')
        if prompt_len > self.max_seq_len:
            raise ValueError(f'Prompt length {prompt_len} exceeds max_seq_len {self.max_seq_len}')
        self._prefill_prog.reset()
        auto_chunk = 4096 if self._only_ol_histories else 2048
        eff_chunk = self.prefill_chunk_size or (auto_chunk if prompt_len > auto_chunk and self.device.type == 'cuda' else 0)
        if eff_chunk and prompt_len > eff_chunk:
            for block in prompt_tensor.split(eff_chunk):
                hidden = self._prefill_prog.append(block, allow_unverified_numerics=True)
        else:
            hidden = self._prefill_prog.append(prompt_tensor, allow_unverified_numerics=True)

        if self._pager is not None:
            alloc_fn = getattr(self._pager, 'ensure_exclusive_blocks', self._pager.ensure_blocks)
            if not alloc_fn(slot_id, prompt_len):
                raise RuntimeError(f'Insufficient paged KV blocks for slot {slot_id} length {prompt_len}')
            self._pager.sync_to_gpu()
        bank = self._prefill_prog.bank
        for (fname, faxis, _wlim), kv_pool, km, cap in zip(
            self._kv_specs, self._kv_pools, self._kv_modes, self._kv_caps,
        ):
            src = bank[fname]
            kept = int(src.shape[faxis])
            start = prompt_len - kept
            if km == 'dense':
                kv_pool[slot_id].narrow(faxis, start, kept).copy_(src)
            elif km == 'ring':
                _write_ring_slice(kv_pool[slot_id], src, faxis, start, cap)
            else:
                bs = self._block_size
                bt_row = (
                    self._rust_sched.block_table_row(slot_id)
                    if self._rust_sched is not None else self._pager.block_table_cpu[slot_id]
                )
                pos_cur = start
                src_off = 0
                while src_off < kept:
                    lb = pos_cur // bs
                    in_b = pos_cur % bs
                    cnt = min(bs - in_b, kept - src_off)
                    pb = bt_row[lb] if self._rust_sched is not None else int(bt_row[lb].item())
                    kv_pool[pb].narrow(faxis, in_b, cnt).copy_(src.narrow(faxis, src_off, cnt))
                    pos_cur += cnt
                    src_off += cnt

        for (_dkey, _ref_ki, all_kis, subpos, init_fn, bsh, _dt, _dev), dkv_pool, dm, dcap in zip(
            self._dkv_specs, self._dkv_pools, self._dkv_modes, self._dkv_caps,
        ):
            src_prevs = [bank[self._kv_specs[ki][0]] for ki in all_kis]
            kept = int(src_prevs[0].shape[self._kv_specs[all_kis[0]][1]])
            start = prompt_len - kept
            dkv_ax = len(bsh) - 2
            init_val = init_fn(*src_prevs)
            if dm == 'ring':
                _write_ring_slice(dkv_pool[slot_id], init_val, dkv_ax, start * subpos, dcap)
            else:
                dkv_pool[slot_id].narrow(dkv_ax, start * subpos, kept * subpos).copy_(init_val)

        for (base_name, b_axis, span, fill), ring_pool in zip(self._ring_specs, self._ring_pools):
            ring = self._prefill_prog.row_rings[base_name]
            have = len(ring)
            dst = ring_pool[slot_id]
            if have < span:
                need = span - have
                pad_view = dst.narrow(b_axis, 0, need)
                if fill is not None:
                    f_t = fill.to(device=dst.device, dtype=dst.dtype)
                    pad_view.copy_(f_t.expand_as(pad_view))
                else:
                    pad_view.zero_()
            if have > 0:
                take = min(have, span)
                src_ring = ring[-1] if take == 1 else torch.cat(ring[-take:], dim=b_axis)
                dst.narrow(b_axis, span - take, take).copy_(src_ring)

        states = self._prefill_prog.states
        for (node_name, _sub, _n_st), gd_pool_tuple in zip(self._gd_specs, self._gd_pools):
            st_tuple = states[node_name]
            for st, pool in zip(st_tuple, gd_pool_tuple):
                pool[slot_id].copy_(st[0])

        for (node_name, fkind, _n_st, _meta), fixed_pool_tuple in zip(self._fixed_specs, self._fixed_pools):
            sv = states[node_name]
            parts = sv if fkind == 'recurrence' else (sv,)
            for st, pool in zip(parts, fixed_pool_tuple):
                pool[slot_id].copy_(st)

        last_hidden = hidden[-1:].clone()
        self._release_single_seq_buffers(self._prefill_prog)
        return last_hidden, prompt_len

    def prefill_slots(self, prompts, slot_ids=None):
        """Prefill one or more prompts into slots and return (last_hiddens, prompt_lens)."""
        _sync_parallel_linears(self._parallel_linear_sync)
        if slot_ids is None:
            slot_ids = list(range(len(prompts)))
        hiddens, lens = [], []
        with self._dev_ctx(), torch.inference_mode(False), torch.no_grad():
            for sid, p in zip(slot_ids, prompts):
                last_h, p_len = self._prefill_slot_hidden(int(sid), self._to_input_tensor(p))
                hiddens.append(last_h)
                lens.append(p_len)
        return torch.cat(hiddens, dim=0), lens

    def step_slots(self, tokens, slot_ids, positions):
        """Run one static-shape bucketed decode step for active slots and return raw outputs (or tokens if head!=None)."""
        if self._parallel_linear_sync:
            _sync_parallel_linears(self._parallel_linear_sync)
        n_active = len(slot_ids)
        bucket = self._select_bucket(n_active)
        with self._dev_ctx(), torch.inference_mode(False), torch.no_grad():
            runner = self._get_bucket_runner(bucket)
            if self._rust_sched is not None and runner['packed']:
                stream_ptr = current_cuda_stream_ptr(self.device)
                is_cuda_tok = isinstance(tokens, torch.Tensor) and tokens.is_cuda
                tok_vals = [0] * n_active if is_cuda_tok else (
                    tokens.tolist() if isinstance(tokens, torch.Tensor) else [int(t) for t in tokens]
                )
                slot_vals = slot_ids.tolist() if isinstance(slot_ids, torch.Tensor) else [int(s) for s in slot_ids]
                pos_vals = positions.tolist() if isinstance(positions, torch.Tensor) else [int(p) for p in positions]
                g_exec = runner.get('graph_exec', 0) if (not is_cuda_tok and runner['graph'] is not None) else 0
                if g_exec and self._rust_rt.cuda_graph_ffi_available():
                    self._rust_sched.prepare_and_launch_single_step(
                        tok_vals, slot_vals, pos_vals, bucket, g_exec, stream_ptr,
                    )
                    out_t, hist_ok, out_ok = runner['static_out']
                    out_res = out_t[:n_active].clone()
                    self._assert_step_finite(hist_ok, out_ok)
                    return out_res
                self._rust_sched.prepare_single_step(tok_vals, slot_vals, pos_vals, bucket, stream_ptr)
                if is_cuda_tok:
                    runner['static_x'][:n_active].copy_(tokens.to(dtype=torch.int64))
            else:
                pad = bucket - n_active
                tok_t = self._to_input_tensor(tokens)
                if self._pager is not None:
                    for sid, pos in zip(slot_ids, positions):
                        if int(sid) >= 0 and not self._pager.ensure_blocks(int(sid), int(pos) + 1):
                            raise RuntimeError(f'Insufficient paged KV blocks for slot {sid} pos {pos}')
                    self._pager.sync_to_gpu()
                runner['static_x'][:n_active].copy_(tok_t)
                if pad > 0:
                    runner['static_x'][n_active:].zero_()
                poss = [int(p) for p in positions] + ([0] * pad)
                slots = [int(s) for s in slot_ids] + ([-1] * pad)
                kvlens = [int(p) + 1 for p in positions] + ([1] * pad)
                runner['static_pos'].copy_(torch.tensor(poss, dtype=torch.int64, device=self.device))
                runner['static_slots'].copy_(torch.tensor(slots, dtype=torch.int64, device=self.device))
                runner['static_kvlens'].copy_(torch.tensor(kvlens, dtype=torch.int64, device=self.device))
            (out_t, hist_ok, out_ok), used_graph = self._run_bucket_graph(runner)
            out_res = out_t[:n_active].clone() if used_graph else out_t[:n_active]
            self._assert_step_finite(hist_ok, out_ok)
        return out_res

    def _prefill_slot(self, slot_id, prompt_tensor):
        last_h, prompt_len = self._prefill_slot_hidden(slot_id, prompt_tensor)
        logits = last_h if self.head is None else self.head(last_h)
        first_tok = int(logits.argmax(dim=-1).item())
        return first_tok, prompt_len

    def _prefill_slots_packed(self, items):
        """Prefill K prompts in one packed forward pass directly into state pools."""
        k_segs = len(items)
        seg_lens = [int(p.shape[0]) for _, p in items]
        seg_starts = []
        cu_list = [0]
        cursor = 0
        for seg_l in seg_lens:
            seg_starts.append(cursor)
            cursor += seg_l
            cu_list.append(cursor)
        max_seqlen = max(seg_lens)
        slot_ids_list = [sid for sid, _ in items]
        x_packed = items[0][1] if k_segs == 1 else torch.cat([p for _, p in items], dim=0)
        if len(set(seg_lens)) == 1:
            pos_packed = torch.arange(seg_lens[0], dtype=torch.int64, device=self.device)
            if k_segs > 1:
                pos_packed = pos_packed.repeat(k_segs)
        else:
            pos_packed = torch.tensor(
                [idx for seg_l in seg_lens for idx in range(seg_l)],
                dtype=torch.int64,
                device=self.device,
            )
        cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
        last_indices = torch.tensor(
            [s + seg_l - 1 for s, seg_l in zip(seg_starts, seg_lens)],
            dtype=torch.int64,
            device=self.device,
        )
        slot_ids_t = torch.tensor(slot_ids_list, dtype=torch.int64, device=self.device)
        bt = None
        if self._pager is not None:
            self._pager.sync_to_gpu()
            bt = self._pager.block_table_gpu

        first_toks, hist_ok, out_ok = self._packed_prefill_fn(
            x_packed,
            pos_packed,
            seg_starts,
            seg_lens,
            cu_seqlens,
            max_seqlen,
            slot_ids_list,
            slot_ids_t,
            last_indices,
            bt,
            *self._flat_state_pools,
        )
        self._assert_step_finite(hist_ok, out_ok, 'Nonfinite packed prefill output')
        if self.head is None and first_toks.ndim > 1:
            first_toks = first_toks.argmax(dim=-1)
        return first_toks.tolist()

    def _step_bucket(self, bucket, active):
        runner = self._get_bucket_runner(bucket)
        if self._pager is not None:
            for e in active:
                if not self._pager.ensure_blocks(e[1], e[3] + 1):
                    return None
            self._pager.sync_to_gpu()
        self._fill_runner_meta(runner, active)
        (next_tok, hist_ok, out_ok), _ = self._run_bucket_graph(runner)
        self._assert_step_finite(hist_ok, out_ok)
        if self.head is None and next_tok.ndim > 1:
            next_tok = next_tok.argmax(dim=-1)
        return next_tok[:len(active)].tolist()

    def generate(self, prompts: list[list[int]], *, max_new_tokens: int, eos_ids: set[int] | tuple[int, ...] = (), stop_token_seqs: tuple[tuple[int, ...], ...] = (), max_batch_size: int | None = None, allow_unverified_numerics: bool = False) -> list[list[int]]:
        """Run greedy continuous-batching generation over prompts in original order."""
        with self._dev_ctx():
            return run_generate_loop(
                self,
                prompts,
                max_new_tokens=max_new_tokens,
                eos_ids=eos_ids,
                stop_token_seqs=stop_token_seqs,
                max_batch_size=max_batch_size,
                allow_unverified_numerics=allow_unverified_numerics,
                max_packed_prefill_tokens=_MAX_PACKED_PREFILL_TOKENS,
            )
