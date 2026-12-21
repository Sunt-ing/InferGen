"""Program core class composing state, deposit, CUDA decode, and append delegates."""
from __future__ import annotations

from contextlib import nullcontext

import torch

from infergen.compiler.analysis.stream_rules import stream_axis
from infergen.compiler.capture.feature_bridge import cached_unlifted_module
from infergen.compiler.program.banks import _plan_extent
from infergen.compiler.program.context import StepContext, Unsupported
from infergen.compiler.program.program_append import ProgramAppendExecutor
from infergen.compiler.program.program_cuda import ProgramCudaDecoder
from infergen.compiler.program.program_deposit import ProgramDepositManager, _CUDA_KV_BUCKETS
from infergen.compiler.program.program_state import ProgramStateManager
from infergen.compiler.program.runner import _EMPTY_FROZENSET
from infergen.ir import ChangeSet, SequenceProgram, state_rule


class Program(SequenceProgram):
    """Stateful incremental execution program backed by explicit composed delegates."""

    _CUDA_KV_BUCKETS = _CUDA_KV_BUCKETS
    _pool = _pool_request = _pool_bt_cache = _bank_bufs = _dkv_bufs = _policy_stamp = _fast_exec = _compiled_exec = None
    _recoverability_cache = _shared_rec_cache = _pool_meta = _state_keys = _parallel_linear_cache = _parallel_linear_sync = None
    _cuda_decode_box = _cuda_decode_graph = _cg_fast = _cg_pending = None
    _pool_slots, _pool_written, _pool_skipped, _fast_exec_checked = {}, {}, (), False
    _cuda_decode_enabled, _bufs_owned, _cuda_decode_hits = True, True, 0
    _pool_key_set = _EMPTY_FROZENSET

    def __init__(self, region, schedule, output, singleton, max_length=None, *, domain_min=2,
                 source_defaults, canvas_rows=None, prelude=0, unified=False, _warmup_x=None):
        self._attach_delegates()
        self.region, self.prelude, self.canvas_rows = region, int(prelude), canvas_rows
        self.max_length, self.domain_min, self.schedule, self.output = max_length, int(domain_min), schedule, output
        self._unified = bool(unified)
        self._needs_singleton_step = (
            not self._unified or any(k in ('summary', 'solve', 'recurrence') for k, *_ in schedule)
        )
        self._fast_functional_states = all(
            k in ('local', 'position', 'step_scalar', 'constant', 'history',
                  'scan', 'prefix_count', 'source_row', 'recurrence',
                  'gated_delta', 'summary', 'solve') for k, *_ in schedule)
        for kind, *_ in schedule:
            state_rule(kind).bind(StepContext)
        self.input_shape = tuple(region.input_meta.shape[1:])
        self.input_dtype, self.input_device = region.input_meta.dtype, region.input_meta.device
        self.source_defaults, self.epoch = source_defaults, 0
        self.plan_shapes = {n: tuple(_plan_extent(d) for d in v.shape)
                            for _, n, _, _ in schedule if isinstance(v := n.meta.get('val'), torch.Tensor)}
        self.plan_axes = {n: stream_axis(self.region, n) for n in self.plan_shapes}
        self.block_contractions = [(n, p, d) for k, n, p, d in schedule if k == 'history' and p.block]
        self.block = self.block_contractions[0][1].block if self.block_contractions else None
        self.block_source, self.declared_block = (None if self.block is None else 'graph'), None
        self._shared_rec_cache = {}
        if self.block is not None and (any(k not in ('local', 'position', 'constant', 'history') for k, *_ in schedule)
                                       or any(prog.block != self.block for k, _, prog, _ in schedule if k == 'history')):
            raise Unsupported("All stateful operations must be history contractions of the same block width")
        limits = [d['limit'] for k, _, _, d in schedule if k == 'position'] + [
            lim for _, _, p, d in schedule
            for lim in (getattr(p, 'prefix_limit', None), d.get('prefix_limit') if isinstance(d, dict) else None)
            if lim is not None] + ([max_length + self.prelude] if max_length is not None else [])
        self.position_limit = min(limits, default=2**53)
        self._cuda_decode_box = [None, None]
        self._cuda_decode_enabled = True
        self._bufs_owned = True
        self.reset()
        fast_fn, _ = self._append_exec.get_fast_executor()
        if isinstance(singleton, torch.export.ExportedProgram):
            self._singleton_ep = singleton
            self._singleton_fn = (self._make_singleton_fn(singleton)
                                  if (self._needs_singleton_step or fast_fn is None or self.block is not None) else None)
        else:
            self._singleton_ep, self._singleton_fn = None, singleton
        if self.input_device.type == 'cuda' and self.block is None and not self.region.terminal_output:
            with torch.cuda.device(self.input_device):
                self._cuda_decoder.init_cuda_decode(_warmup_x)

    def _attach_delegates(self) -> None:
        self._state_mgr = ProgramStateManager(self)
        self._deposit_mgr = ProgramDepositManager(self)
        self._cuda_decoder = ProgramCudaDecoder(self)
        self._append_exec = ProgramAppendExecutor(self)

    def _make_singleton_fn(self, ep):
        if not self._unified:
            return cached_unlifted_module(ep)
        mod = ep.module(check_guards=False)
        for key in [k for k, fn in mod._forward_pre_hooks.items()
                    if getattr(fn, '__name__', '') == '_check_input_constraints_pre_hook']:
            del mod._forward_pre_hooks[key]

        def _run_t1(x1):
            self._state_mgr.validate_input_tensor(x1, exact_rows=1, msg='Expected singleton (T=1) input tensor matching captured metadata')
            return mod(x1)

        return _run_t1

    @property
    def singleton(self):
        if self._singleton_fn is None and self._singleton_ep is not None:
            self._singleton_fn = self._make_singleton_fn(self._singleton_ep)
        return self._singleton_fn

    @singleton.setter
    def singleton(self, value):
        self._singleton_fn, self._singleton_ep = value, None

    def to(self, device=None, dtype=None):
        if isinstance(device, torch.dtype) and dtype is None:
            device, dtype = None, device
        target_device = self.input_device if device is None else torch.device(device)
        target_dtype = dtype
        same_device = (target_device == self.input_device)
        same_dtype = (target_dtype is None or (self.input_dtype.is_floating_point and target_dtype == self.input_dtype)
                      or (not self.input_dtype.is_floating_point and all(
                          not p.is_floating_point() or p.dtype == target_dtype for p in self.region.model.parameters())))
        if same_device and same_dtype:
            return self
        if self.position > 0:
            raise ValueError('Move a Program with .to() before committing tokens (call reset() first)')
        synth_args = getattr(self, '_synth_args', None)
        if synth_args is None:
            raise ValueError('Program has no stored synthesis arguments for device migration')
        from infergen.compiler.program.synthesize import synthesize_stream
        self.region.model.to(device=target_device, dtype=target_dtype)
        ex = synth_args['example']
        ex_dtype = target_dtype if (target_dtype is not None and ex.is_floating_point()) else ex.dtype
        moved_ex = ex.to(device=target_device, dtype=ex_dtype).contiguous()
        moved = synthesize_stream(
            self.region.model, moved_ex, synth_args['term_budget'],
            max_length=synth_args['max_length'], native=synth_args['native'],
            external_libraries=synth_args['external_libraries'], causal_masks=synth_args['causal_masks'],
            prefix_inputs=synth_args['prefix_inputs'], boundaries=synth_args['boundaries'],
        )
        if self.declared_block is not None:
            moved.declare_block(self.declared_block)
        if self.canvas_rows is not None:
            moved.declare_canvas(self.canvas_rows)
        self.__dict__.clear()
        self.__dict__.update(moved.__dict__)
        self._attach_delegates()
        return self

    # --- Public state lifecycle facade ---
    def reset(self): return self._state_mgr.reset()
    def plan_axis(self, node): return self._state_mgr.plan_axis(node)
    def plan_shape(self, node): return self._state_mgr.plan_shape(node)
    def clone(self, *, share_pool=False, _skip_binding=False): return self._state_mgr.clone(share_pool=share_pool, _skip_binding=_skip_binding)
    def release_pooled_views(self): return self._state_mgr.release_pooled_views()
    def snapshot(self, *, _for_rollback=False): return self._state_mgr.snapshot(_for_rollback=_for_rollback)
    def restore(self, snapshot): return self._state_mgr.restore(snapshot)
    @property
    def change_set(self) -> ChangeSet | None: return self._state_mgr.change_set()
    def revision_report(self): return self._state_mgr.revision_report()
    @property
    def grain(self): return self.block if self.block is not None else self.declared_block
    def declare_block(self, grain): return self._state_mgr.declare_block(grain)
    def declare_canvas(self, rows): return self._state_mgr.declare_canvas(rows)
    def truncate(self, length): return self._state_mgr.truncate(length)
    def retained_tensors(self): return self._state_mgr.retained_tensors()
    def revise(self, values): return self._state_mgr.revise(values)

    # --- Public retention & inspection facade ---
    def layer_owners(self, committed=None): return self._deposit_mgr.layer_owners(committed)
    def retention(self, committed=None): return self._deposit_mgr.retention(committed)
    def step_cost_text(self, committed): return self._deposit_mgr.step_cost_text(committed)
    def describe(self): return self._deposit_mgr.describe()

    # --- Public execution & CUDA decode facade ---
    def disable_cuda_decode_graph(self): return self._cuda_decoder.disable()
    def compile_executor(self, example=None, *, dynamic=True, backend='inductor', options=None):
        return self._append_exec.compile_executor(example=example, dynamic=dynamic, backend=backend, options=options)
    def append(self, tokens, *, allow_unverified_numerics=False, _from_revise=False, timings=None):
        with torch.cuda.device(self.input_device) if self.input_device.type == 'cuda' else nullcontext():
            return self._append_exec.append(tokens, allow_unverified_numerics=allow_unverified_numerics, _from_revise=_from_revise, timings=timings)
    def attach_pool(self, allocator, block_rows, request=None): return self._append_exec.attach_pool(allocator, block_rows, request=request)

    # --- External test, runtime & driver hooks ---
    def _row_at(self, detail, offset, get, position): return self._state_mgr.row_at(detail, offset, get, position)
    def _current_state_binding(self): return self._state_mgr.current_state_binding()
    def _rollback_on_failure(self): return self._state_mgr.rollback_on_failure()
    def _bank_rows(self, name, length): return self._deposit_mgr.bank_rows(name, length)
    def _input_side(self, names): return self._deposit_mgr.input_side(names)


Program._ORIG_ROW_AT = _ORIG_ROW_AT = Program._row_at
Program._ORIG_ROLLBACK = _ORIG_ROLLBACK = Program._rollback_on_failure
