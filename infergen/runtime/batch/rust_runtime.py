"""Rust-backed paged block proxy and zero-Python-bubble continuous-batching session."""
from __future__ import annotations

from typing import Any

import torch

from infergen.runtime.batch.packed_control import (
    PackedControlSlab,
    current_cuda_stream_ptr,
    load_rust_runtime,
    rust_runtime_error,
)
from infergen.runtime.batch.paged_pool import PagedBlockManager


class RustPagerProxy:
    """PagedBlockManager-compatible facade backed by RustHostScheduler + PackedControlSlab."""

    def __init__(
        self,
        sched: Any,
        slab: PackedControlSlab,
        max_slots: int,
        max_seq_len: int,
        num_blocks: int,
        block_size: int,
        device: torch.device,
    ) -> None:
        self._sched = sched
        self._slab = slab
        self.max_slots = int(max_slots)
        self.max_seq_len = int(max_seq_len)
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.max_blocks_per_seq = (self.max_seq_len + self.block_size - 1) // self.block_size
        self.device = device
        self.block_table_gpu = slab.block_table_gpu

    @property
    def block_table_cpu(self) -> torch.Tensor | None:
        if not self._slab.use_paged:
            return None
        bt = torch.zeros((self.max_slots, self.max_blocks_per_seq), dtype=torch.int32)
        for s in range(self.max_slots):
            row = self._sched.block_table_row(s)
            if row:
                bt[s, :len(row)] = torch.tensor(row, dtype=torch.int32)
        return bt

    @property
    def num_free(self) -> int:
        return int(self._sched.num_free_blocks)

    def blocks_needed(self, seq_len: int) -> int:
        return (int(seq_len) + self.block_size - 1) // self.block_size

    def slot_block_count(self, slot: int) -> int:
        return int(self._sched.slot_block_count(int(slot)))

    def reset_all(self) -> None:
        self._sched.reset_blocks_all(current_cuda_stream_ptr(self.device))

    def ensure_blocks(self, slot: int, target_seq_len: int) -> bool:
        return bool(self._sched.ensure_blocks(int(slot), int(target_seq_len)))

    def ensure_exclusive_blocks(self, slot: int, target_seq_len: int) -> bool:
        return bool(self._sched.ensure_exclusive_blocks(int(slot), int(target_seq_len)))

    def free_slot(self, slot: int) -> None:
        self._sched.free_slot_blocks(int(slot))

    def sync_to_gpu(self) -> None:
        self._sched.sync_block_table_only(current_cuda_stream_ptr(self.device))


def init_engine_scheduler(engine: Any, kv_plan: dict[str, Any]) -> None:
    packed_ok = (engine._inner.input_dtype == torch.int64 and engine._inner.input_shape == ())
    rt = load_rust_runtime() if engine._scheduler_req != 'python' else None
    cuda_ok = (engine.device.type != 'cuda') or (rt is not None and bool(rt.cuda_available()))
    if engine._scheduler_req == 'rust':
        if rt is None:
            detail = rust_runtime_error()
            msg = 'Rust runtime extension infergen.runtime._native_rt is not available'
            raise RuntimeError(f'{msg} ({detail})' if detail else msg)
        if not packed_ok:
            raise RuntimeError('Rust scheduler requires scalar int64 token inputs')
        if not cuda_ok:
            raise RuntimeError('Rust CUDA runtime FFI (libcudart) is not available')
    if rt is not None and packed_ok and cuda_ok and engine._scheduler_req in ('auto', 'rust'):
        engine._rust_rt = rt
        engine._rust_sched = rt.RustHostScheduler(
            engine.max_slots, engine.max_seq_len, engine._use_paged,
            int(kv_plan['num_blocks']), engine._block_size,
        )
        engine._packed_slab = PackedControlSlab(engine._rust_sched, engine.device)
        engine.scheduler_backend = 'rust'
        engine._pager = (
            RustPagerProxy(
                engine._rust_sched, engine._packed_slab, engine.max_slots,
                engine.max_seq_len, kv_plan['num_blocks'], engine._block_size, engine.device,
            )
            if engine._use_paged else None
        )
        return
    engine.scheduler_backend = 'python'
    engine._pager = (
        PagedBlockManager(engine.max_slots, engine.max_seq_len, kv_plan['num_blocks'], engine._block_size, engine.device)
        if engine._use_paged else None
    )


def prep_prompt(engine: Any, p: Any) -> tuple[torch.Tensor, int]:
    if isinstance(p, torch.Tensor):
        if p.requires_grad:
            raise ValueError('Prompt tensor must not require grad')
        p_t = p.to(device=engine.device, dtype=engine._inner.input_dtype)
    else:
        p_t = torch.tensor(p, dtype=engine._inner.input_dtype, device=engine.device)
    if (p_t.ndim != len(engine._inner.input_shape) + 1
            or tuple(p_t.shape[1:]) != engine._inner.input_shape):
        raise ValueError('Prompt tensor shape does not match captured input metadata')
    if (p_t.is_floating_point() or p_t.is_complex()) and not torch.isfinite(p_t).all().item():
        raise ValueError('Nonfinite input outside the research numerical domain')
    p_len = int(p_t.shape[0])
    if p_len < 1:
        raise ValueError('Prompt must contain at least one token')
    if p_len > engine.max_seq_len:
        raise ValueError(f'Prompt length {p_len} exceeds max_seq_len {engine.max_seq_len}')
    return p_t, p_len


def prefill_admitted_slots(
    engine: Any,
    items: list[tuple[int, int, torch.Tensor, int]],
    max_packed_prefill_tokens: int,
) -> dict[int, int]:
    first_tok_by_req: dict[int, int] = {}
    packable, individual = [], []
    single_cap = engine.max_seq_len if engine._only_ol_histories else max_packed_prefill_tokens
    for item in items:
        p_len = item[3]
        can_pack = (
            engine._packed_prefill_fn is not None
            and p_len <= single_cap
            and not (engine._needs_singleton_for_l1 and p_len == 1)
            and not (engine.prefill_chunk_size and p_len > engine.prefill_chunk_size)
        )
        (packable if can_pack else individual).append(item)

    if packable:
        packable.sort(key=lambda it: (it[3], it[0]))
        micro, micro_toks = [], 0
        for item in packable:
            p_len = item[3]
            if micro and micro_toks + p_len > max_packed_prefill_tokens:
                toks = engine._prefill_slots_packed([(it[1], it[2]) for it in micro])
                for it, tok in zip(micro, toks):
                    first_tok_by_req[it[0]] = tok
                micro, micro_toks = [item], p_len
            else:
                micro.append(item)
                micro_toks += p_len
        if micro:
            toks = engine._prefill_slots_packed([(it[1], it[2]) for it in micro])
            for it, tok in zip(micro, toks):
                first_tok_by_req[it[0]] = tok

    if individual:
        last_hs = [engine._prefill_slot_hidden(sid, p_t)[0] for _, sid, p_t, _ in individual]
        cat_h = last_hs[0] if len(last_hs) == 1 else torch.cat(last_hs, dim=0)
        logits = cat_h if engine.head is None else engine.head(cat_h)
        toks = logits.argmax(dim=-1).reshape(len(individual)).tolist()
        for item, tok in zip(individual, toks):
            first_tok_by_req[item[0]] = tok
    return first_tok_by_req


class RustGenerateSession:
    """Continuous-batching generation session driven by RustHostScheduler."""

    def __init__(
        self,
        engine: Any,
        prompts: list[Any],
        *,
        max_new: int,
        eos_set: set[int],
        eos_ids_t: torch.Tensor,
        stop_token_seqs: tuple[tuple[int, ...], ...],
        eff_max_batch: int,
        max_packed_prefill_tokens: int,
    ) -> None:
        self.engine = engine
        self.sched = engine._rust_sched
        self.slab = engine._packed_slab
        self.rt = load_rust_runtime()
        self.max_new = int(max_new)
        self.eos_ids_t = eos_ids_t
        self.stop_token_seqs = tuple(tuple(int(t) for t in s) for s in stop_token_seqs if s)
        self.max_packed_prefill_tokens = int(max_packed_prefill_tokens)
        self._prefix_pool = getattr(engine, '_prefix_pool', None)
        self._prompt_tensors: dict[int, torch.Tensor] = {}
        self._retry_tensors: dict[int, torch.Tensor] = {}

        prompt_lens = []
        prompt_tokens: list[list[int]] = []
        for idx, p in enumerate(prompts):
            p_t, p_len = prep_prompt(engine, p)
            self._prompt_tensors[idx] = p_t
            prompt_lens.append(p_len)
            if self._prefix_pool is not None:
                prompt_tokens.append(
                    [int(v) for v in p.tolist()] if isinstance(p, torch.Tensor) else [int(v) for v in p]
                )
        self.sched.reset_session(
            prompt_lens,
            self.max_new,
            sorted(eos_set),
            [list(s) for s in self.stop_token_seqs],
            eff_max_batch,
            current_cuda_stream_ptr(engine.device),
        )
        if self._prefix_pool is not None:
            self.sched.set_session_tokens(prompt_tokens)

    def _prefill_admitted(self, admitted: list[tuple[int, int, int, bool]]) -> dict[int, int]:
        items = [
            (req_idx, slot_id, self._retry_tensors.pop(req_idx) if is_retry else self._prompt_tensors[req_idx], p_len)
            for req_idx, slot_id, p_len, is_retry in admitted
        ]
        return prefill_admitted_slots(self.engine, items, self.max_packed_prefill_tokens)

    def _prefill_admitted_prefix(
        self,
        admitted: list[tuple[int, int, int, bool, int, int | None, list[int]]],
    ) -> dict[int, int]:
        items = []
        req_order = []
        for req_idx, slot_id, _p_len, is_retry, matched_len, snap_slot, savepoints in admitted:
            p_t = self._retry_tensors.pop(req_idx) if is_retry else self._prompt_tensors[req_idx]
            items.append((req_idx, slot_id, p_t, matched_len, snap_slot, savepoints))
            req_order.append(req_idx)
        hidden_by_req = self._prefix_pool.prefill_batch_with_prefix(
            items, max_packed_tokens=self.max_packed_prefill_tokens,
        )
        last_hs = [hidden_by_req[r] for r in req_order]
        cat_h = last_hs[0] if len(last_hs) == 1 else torch.cat(last_hs, dim=0)
        logits = cat_h if self.engine.head is None else self.engine.head(cat_h)
        toks = logits.argmax(dim=-1).reshape(len(req_order)).tolist()
        return dict(zip(req_order, toks))

    def _admit_pending(self) -> None:
        while True:
            if self._prefix_pool is not None:
                admitted = self.sched.admit_batch_with_prefix(self._prefix_pool.snapshot_stride)
                if not admitted:
                    break
                first_tok_by_req = self._prefill_admitted_prefix(admitted)
            else:
                admitted = self.sched.admit_batch()
                if not admitted:
                    break
                first_tok_by_req = self._prefill_admitted(admitted)
            req_ids = [a[0] for a in admitted]
            slot_ids = [a[1] for a in admitted]
            first_toks = [int(first_tok_by_req[r]) for r in req_ids]
            self.sched.on_prefill_tokens(req_ids, slot_ids, first_toks)

    def _preempt_one(self) -> None:
        req_idx, _slot_id, prior_gen = self.sched.preempt_one()
        orig_p = self._prompt_tensors[req_idx]
        gen_t = torch.tensor(prior_gen, dtype=orig_p.dtype, device=orig_p.device)
        self._retry_tensors[req_idx] = torch.cat((orig_p, gen_t), dim=0)

    def _run_cuda_chunk(self, runner: dict[str, Any], k_steps: int, stream_ptr: int) -> tuple[bool, bool]:
        bucket = int(runner['bucket'])
        self.slab.ensure_chunk_buffers(runner, k_steps)
        gpu_out, cpu_out = runner['gpu_out_buf'], runner['cpu_out_buf']
        graph = runner['graph']
        step_exec = int(runner.get('graph_exec', 0))
        use_ffi_launch = (step_exec != 0 and self.rt.cuda_graph_ffi_available())
        static_x, static_pos = runner['static_x'], runner['static_pos']
        static_slots, static_kvlens = runner['static_slots'], runner['static_kvlens']
        gpu_rem = runner['gpu_step_rem']
        next_tok, hist_ok, out_ok = runner['static_out']
        with torch.cuda.device(self.engine.device):
            for step_k in range(k_steps):
                if use_ffi_launch:
                    self.rt.graph_launch(step_exec, stream_ptr)
                else:
                    graph.replay()
                torch._assert_async(hist_ok, 'history contraction result is outside the finite inference domain')
                if out_ok is not hist_ok:
                    torch._assert_async(out_ok, 'Nonfinite batched decode output')
                next_tok_1d = next_tok.argmax(dim=-1) if next_tok.ndim > 1 else next_tok
                torch.ops.infergen.native_gpu_decode_advance(
                    next_tok_1d, static_x, static_pos, static_slots, static_kvlens,
                    gpu_rem, gpu_out, self.eos_ids_t, step_k,
                )
            self.rt.memcpy_d2h_async(int(cpu_out.data_ptr()), int(gpu_out.data_ptr()), k_steps * bucket * 8, stream_ptr)
            self.rt.stream_synchronize(stream_ptr)
        return tuple(self.sched.consume_chunk_host_ptr(cpu_out, k_steps, bucket))

    def run(self) -> list[list[int]]:
        try:
            self._admit_pending()
            resident_bucket: int | None = None
            resident_valid = False
            is_cuda = (self.engine.device.type == 'cuda')

            while self.sched.n_active > 0:
                n_active = int(self.sched.n_active)
                bucket = self.engine._select_bucket(n_active)
                runner = self.engine._get_bucket_runner(bucket)
                if bucket != resident_bucket:
                    resident_bucket = bucket
                    resident_valid = False
                use_cuda_chunk = (
                    is_cuda and runner['graph'] is not None and runner['packed'] and not self.stop_token_seqs
                )
                stream_ptr = current_cuda_stream_ptr(self.engine.device)
                eff_resident = resident_valid if use_cuda_chunk else False
                k_steps, need_preempt, _did_h2d, _h2d_bytes, _ = self.sched.prepare_decode_chunk(
                    bucket, eff_resident, use_cuda_chunk, stream_ptr,
                )
                if need_preempt:
                    self._preempt_one()
                    resident_valid = False
                    continue

                if use_cuda_chunk:
                    freed, next_res = self._run_cuda_chunk(runner, k_steps, stream_ptr)
                    resident_valid = next_res and not freed
                else:
                    (next_tok, hist_ok, out_ok), _ = self.engine._run_bucket_graph(runner)
                    self.engine._assert_step_finite(hist_ok, out_ok)
                    if next_tok.ndim > 1:
                        next_tok = next_tok.argmax(dim=-1)
                    freed = bool(self.sched.consume_single_step_tokens(next_tok[:n_active].tolist()))
                    resident_valid = False

                if freed and self.sched.has_pending:
                    self._admit_pending()
                if self.sched.n_active == 0 and self.sched.has_pending:
                    resident_valid = False
                    self._admit_pending()
            return self.sched.results()
        except BaseException:
            self.sched.abort_session(current_cuda_stream_ptr(self.engine.device))
            raise
