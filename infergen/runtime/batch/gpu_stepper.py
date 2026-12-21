"""Zero-sync GPU-resident multi-step decode runner and generate loop for NativeBatchEngine."""
from collections import deque
from contextlib import nullcontext
import torch

from infergen.compiler.region import numerical_policy
from infergen.compiler.program import _sync_parallel_linears
from infergen.runtime.batch.rust_runtime import RustGenerateSession, prefill_admitted_slots, prep_prompt


def _matches_stop_seq(gen, stop_seqs):
    if not stop_seqs:
        return False
    n = len(gen)
    for seq in stop_seqs:
        m = len(seq)
        if m and n >= m and gen[-m:] == seq:
            return True
    return False


def _choose_chunk_steps(n_active, bucket, has_eos, has_pending, max_safe_steps):
    if max_safe_steps <= 1:
        return 1
    if not has_eos:
        return min(32, max_safe_steps)
    if has_pending:
        # Admit newly freed slots promptly while still amortizing host sync & H2D transfer.
        target = 4 if n_active >= 8 else 2
    else:
        target = 16 if n_active >= 16 else (8 if n_active >= 4 else 4)
    return min(target, max_safe_steps)


def run_gpu_decode_chunk(
    engine,
    runner,
    active,
    *,
    max_new,
    eos_set,
    eos_ids_t,
    has_pending,
    resident_valid,
):
    """Execute K consecutive CUDAGraph decode steps on GPU with 1 host sync.

    Returns (tokens_by_lane, k_steps, next_resident_valid) where tokens_by_lane[j]
    is the exact list of generated tokens (up to EOS / max_new) for active[j].
    """
    bucket = runner['bucket']
    n_active = len(active)
    pad = bucket - n_active
    min_rem_new = min(max_new - len(e[4]) for e in active)
    min_rem_seq = min(engine.max_seq_len - e[3] for e in active)
    max_safe = min(min_rem_new, min_rem_seq)
    k_steps = _choose_chunk_steps(n_active, bucket, bool(eos_set), has_pending, max_safe)

    pager = engine._pager
    if pager is not None:
        # Ensure paged blocks cover the entire K-step chunk before launching GPU replays.
        while k_steps > 1:
            need_extra = 0
            for e in active:
                target_len = e[3] + k_steps
                need_blks = pager.blocks_needed(target_len)
                need_extra += max(0, need_blks - pager.slot_block_count(e[1]))
            if need_extra <= pager.num_free:
                break
            k_steps = max(1, k_steps // 2)
        for e in active:
            if not pager.ensure_blocks(e[1], e[3] + k_steps):
                return None, 0, False
        pager.sync_to_gpu()

    # Allocate/grow per-runner GPU stepper scratch buffers once.
    buf_cap = runner.get('gpu_out_cap', 0)
    if buf_cap < k_steps:
        new_cap = max(32, k_steps)
        runner['gpu_out_buf'] = torch.empty((new_cap, bucket), dtype=torch.int64, device=engine.device)
        runner['cpu_out_buf'] = torch.empty((new_cap, bucket), dtype=torch.int64, pin_memory=True)
        runner['gpu_step_rem'] = torch.empty(bucket, dtype=torch.int64, device=engine.device)
        runner['cpu_step_rem'] = torch.empty(bucket, dtype=torch.int64, pin_memory=True)
        runner['gpu_out_cap'] = new_cap

    gpu_out = runner['gpu_out_buf']
    cpu_out = runner['cpu_out_buf']
    gpu_rem = runner['gpu_step_rem']
    cpu_rem = runner['cpu_step_rem']

    if not resident_valid:
        engine._fill_runner_meta(runner, active)
        rems = [min(max_new - len(e[4]), engine.max_seq_len - e[3]) for e in active] + ([0] * pad)
        cpu_rem.copy_(torch.tensor(rems, dtype=torch.int64))
        gpu_rem.copy_(cpu_rem, non_blocking=True)

    graph = runner['graph']
    static_x = runner['static_x']
    static_pos = runner['static_pos']
    static_slots = runner['static_slots']
    static_kvlens = runner['static_kvlens']

    for step_k in range(k_steps):
        graph.replay()
        next_tok, hist_ok, out_ok = runner['static_out']
        torch._assert_async(hist_ok, 'history contraction result is outside the finite inference domain')
        if out_ok is not hist_ok:
            torch._assert_async(out_ok, 'Nonfinite batched decode output')
        next_tok_1d = next_tok.argmax(dim=-1) if next_tok.ndim > 1 else next_tok
        torch.ops.infergen.native_gpu_decode_advance(
            next_tok_1d, static_x, static_pos, static_slots, static_kvlens,
            gpu_rem, gpu_out, eos_ids_t, step_k,
        )

    # One single D2H copy + sync for all K steps.
    cpu_view = cpu_out[:k_steps, :n_active]
    cpu_view.copy_(gpu_out[:k_steps, :n_active], non_blocking=True)
    torch.cuda.current_stream(engine.device).synchronize()
    rows = cpu_view.tolist()

    tokens_by_lane = [[] for _ in range(n_active)]
    any_done = False
    for step_k in range(k_steps):
        row = rows[step_k]
        for j in range(n_active):
            tok = row[j]
            if tok >= 0:
                tokens_by_lane[j].append(tok)
            else:
                any_done = True
    # Also check whether the final step completed any lane (rem hit 0 or EOS).
    if not any_done:
        for j, e in enumerate(active):
            if len(e[4]) + len(tokens_by_lane[j]) >= max_new:
                any_done = True
                break
            if eos_set and tokens_by_lane[j] and tokens_by_lane[j][-1] in eos_set:
                any_done = True
                break
    # Resident GPU state stays exact for the next chunk iff no lane finished!
    return tokens_by_lane, k_steps, (not any_done)


class _BatchGenerateSession:
    """Stateful scheduler for one NativeBatchEngine.generate() invocation."""

    def __init__(self, engine, prompts, max_new, eos_set, eos_ids_t, stop_seqs, eff_max_batch, max_packed_prefill_tokens):
        self.engine = engine
        self.prompts = prompts
        self.max_new = max_new
        self.eos_set = eos_set
        self.eos_ids_t = eos_ids_t
        self.stop_seqs = [list(s) for s in stop_seqs if s]
        self.max_packed_prefill_tokens = max_packed_prefill_tokens
        self.pager = engine._pager
        if self.pager is not None:
            self.pager.reset_all()
        self.results = [None] * len(prompts)
        self.free_slots = list(range(eff_max_batch - 1, -1, -1))
        self.pending_idx = 0
        self.retry_queue = deque()
        self.prompt_cache = {}
        self.active = []
        self.growth_reserve_frac = 0.50

    def _prep_prompt(self, p):
        return prep_prompt(self.engine, p)

    def _est_growth(self, cur_len, gen_len, cur_blks):
        rem_t = min(self.max_new - gen_len, self.engine.max_seq_len - cur_len)
        if rem_t <= 0:
            return 0
        return max(0, self.pager.blocks_needed(cur_len + rem_t) - cur_blks)

    def _prefill_admitted(self, admitted):
        items = [(r, s, pt, pl) for r, s, pt, pl, _ in admitted]
        return prefill_admitted_slots(self.engine, items, self.max_packed_prefill_tokens)

    def _admit_pending(self):
        pager = self.pager
        while self.free_slots and (self.retry_queue or self.pending_idx < len(self.prompts)):
            active_growth = (
                sum(self._est_growth(e[3], len(e[4]), pager.slot_block_count(e[1])) for e in self.active)
                if pager is not None else 0
            )
            admitted = []
            while self.free_slots and (self.retry_queue or self.pending_idx < len(self.prompts)):
                if self.retry_queue:
                    req_idx, p_t, prior_gen = self.retry_queue[0]
                    p_len, is_retry = int(p_t.shape[0]), True
                else:
                    req_idx = self.pending_idx
                    p_t, p_len = self._prep_prompt(self.prompts[req_idx])
                    prior_gen, is_retry = [], False
                if pager is not None:
                    need_blks = pager.blocks_needed(p_len)
                    if self.active or admitted:
                        cand_growth = self._est_growth(p_len, len(prior_gen), need_blks)
                        growth_res = int((active_growth + cand_growth) * self.growth_reserve_frac)
                        min_headroom = max(1, (len(self.active) + len(admitted)) // 8)
                        if need_blks + max(min_headroom, growth_res) > pager.num_free:
                            break
                    elif need_blks > pager.num_free:
                        raise ValueError(f'Prompt length {p_len} exceeds paged KV pool capacity')
                if is_retry:
                    self.retry_queue.popleft()
                else:
                    self.pending_idx += 1
                    if pager is not None:
                        self.prompt_cache[req_idx] = p_t
                slot_id = self.free_slots.pop()
                if pager is not None:
                    pager.ensure_blocks(slot_id, p_len)
                    active_growth += self._est_growth(p_len, len(prior_gen), pager.slot_block_count(slot_id))
                admitted.append((req_idx, slot_id, p_t, p_len, prior_gen))
            if not admitted:
                break
            first_tok_by_req = self._prefill_admitted(admitted)
            for req_idx, slot_id, _p_t, prompt_len, prior_gen in admitted:
                first_tok = first_tok_by_req[req_idx]
                gen = [*prior_gen, first_tok]
                if len(gen) >= self.max_new or first_tok in self.eos_set or _matches_stop_seq(gen, self.stop_seqs):
                    self.results[req_idx] = gen
                    self.free_slots.append(slot_id)
                    if pager is not None:
                        pager.free_slot(slot_id)
                        self.prompt_cache.pop(req_idx, None)
                else:
                    if prompt_len >= self.engine.max_seq_len:
                        raise ValueError(
                            f'Prompt length {prompt_len} reached max_seq_len {self.engine.max_seq_len} before decode'
                        )
                    self.active.append([req_idx, slot_id, first_tok, prompt_len, gen])

    def _preempt_one(self):
        if len(self.active) <= 1:
            raise ValueError('Paged KV pool exhausted while serving a single active sequence')
        self.growth_reserve_frac = min(1.0, self.growth_reserve_frac + 0.15)
        req_idx, slot_id, _cur_tok, _cur_pos, gen = self.active.pop()
        self.pager.free_slot(slot_id)
        self.free_slots.append(slot_id)
        orig_p = self.prompt_cache[req_idx]
        gen_t = torch.tensor(gen, dtype=orig_p.dtype, device=orig_p.device)
        self.retry_queue.appendleft((req_idx, torch.cat((orig_p, gen_t), dim=0), list(gen)))

    def _consume_lane_tokens(self, toks_by_lane):
        next_active = []
        freed = False
        for entry, lane_toks in zip(self.active, toks_by_lane):
            done = False
            for tok in lane_toks:
                entry[4].append(tok)
                if len(entry[4]) >= self.max_new or tok in self.eos_set or _matches_stop_seq(entry[4], self.stop_seqs):
                    self.results[entry[0]] = entry[4]
                    self.free_slots.append(entry[1])
                    if self.pager is not None:
                        self.pager.free_slot(entry[1])
                        self.prompt_cache.pop(entry[0], None)
                    freed, done = True, True
                    break
                next_pos = entry[3] + 1
                if next_pos >= self.engine.max_seq_len:
                    raise ValueError(
                        f'Sequence length {next_pos} exceeded max_seq_len {self.engine.max_seq_len}'
                    )
                entry[2], entry[3] = tok, next_pos
            if not done:
                next_active.append(entry)
        self.active = next_active
        return freed

    def run(self):
        self._admit_pending()
        resident_bucket = None
        resident_valid = False
        while self.active:
            bucket = self.engine._select_bucket(len(self.active))
            runner = self.engine._get_bucket_runner(bucket)
            if bucket != resident_bucket:
                resident_bucket = bucket
                resident_valid = False
            has_pending = bool(self.retry_queue) or self.pending_idx < len(self.prompts)
            if self.engine.device.type == 'cuda' and runner['graph'] is not None and runner['packed'] and not self.stop_seqs:
                toks_by_lane, _k_ran, next_resident = run_gpu_decode_chunk(
                    self.engine, runner, self.active,
                    max_new=self.max_new, eos_set=self.eos_set, eos_ids_t=self.eos_ids_t,
                    has_pending=has_pending, resident_valid=resident_valid,
                )
                if toks_by_lane is None:
                    self._preempt_one()
                    resident_valid = False
                    continue
                resident_valid = next_resident
                freed = self._consume_lane_tokens(toks_by_lane)
                if freed:
                    resident_valid = False
            else:
                new_toks = self.engine._step_bucket(bucket, self.active)
                if new_toks is None:
                    self._preempt_one()
                    continue
                freed = self._consume_lane_tokens(([t] for t in new_toks))
            if freed:
                if not self.retry_queue:
                    self.growth_reserve_frac = max(0.35, self.growth_reserve_frac - 0.01)
                if self.retry_queue or self.pending_idx < len(self.prompts):
                    self._admit_pending()
            if not self.active and (self.retry_queue or self.pending_idx < len(self.prompts)):
                resident_valid = False
                self._admit_pending()
        return self.results


def run_generate_loop(
    engine,
    prompts,
    *,
    max_new_tokens,
    eos_ids=(),
    stop_token_seqs=(),
    max_batch_size=None,
    allow_unverified_numerics=False,
    max_packed_prefill_tokens=4096,
):
    """Run greedy continuous-batching generation over prompts in original order."""
    if not allow_unverified_numerics:
        raise ArithmeticError('Unverified floating-point regrouping; research execution requires explicit opt-in')
    policy = numerical_policy()
    if policy['tensor_defaults'] != engine._inner.source_defaults:
        raise ValueError('Default tensor dtype/device changed since capture; synthesize the Forward again')
    if not prompts:
        return []
    max_new = int(max_new_tokens)
    if max_new <= 0:
        return [[] for _ in prompts]
    _sync_parallel_linears(engine._parallel_linear_sync)
    eos_set = set(eos_ids)
    eos_ids_t = torch.tensor(sorted(eos_set), dtype=torch.int64, device=engine.device)
    eff_max_batch = engine.max_slots if max_batch_size is None else min(int(max_batch_size), engine.max_slots)
    eff_max_batch = max(1, eff_max_batch)

    _cm_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    _cm_grad = torch.no_grad() if torch.is_grad_enabled() else nullcontext()
    with _cm_inf, _cm_grad:
        if getattr(engine, '_rust_sched', None) is not None and getattr(engine, 'scheduler_backend', 'python') == 'rust':
            results = RustGenerateSession(
                engine, prompts,
                max_new=max_new, eos_set=eos_set, eos_ids_t=eos_ids_t,
                stop_token_seqs=stop_token_seqs, eff_max_batch=eff_max_batch,
                max_packed_prefill_tokens=max_packed_prefill_tokens,
            ).run()
        else:
            results = _BatchGenerateSession(
                engine, prompts, max_new, eos_set, eos_ids_t, stop_token_seqs, eff_max_batch, max_packed_prefill_tokens,
            ).run()

    if policy != numerical_policy():
        raise ValueError('Numerical execution context changed during generate')
    return results
