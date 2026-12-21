#!/usr/bin/env python3
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from infergen.planning import synthesize_forward
from infergen.runtime.batch import NativeBatchEngine
from infergen.runtime.batch.gpu_stepper import _BatchGenerateSession, _matches_stop_seq
from infergen.runtime.batch.packed_control import PackedControlSlab, load_rust_runtime
from infergen.runtime.batch.paged_pool import PagedBlockManager


class _TinyAttnBlock(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.hdim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        t_len, dim = h.shape
        q, k, v = self.qkv(h).view(1, t_len, 3, self.heads, self.hdim).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ar = torch.arange(t_len, device=x.device)
        causal = ar[:, None] >= ar[None, :]
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hdim ** -0.5)
        probs = torch.softmax(scores.masked_fill(~causal, float('-inf')), dim=-1)
        y = torch.matmul(probs, v).transpose(1, 2).contiguous().reshape(t_len, dim)
        return x + self.out(y)


class _TinyConvBlock(nn.Module):
    def __init__(self, dim: int, kernel: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel, groups=dim, padding=kernel - 1, bias=True)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[0]
        u = self.in_proj(self.norm(x)).transpose(0, 1).unsqueeze(0)
        y = self.conv(u)[:, :, :t_len].squeeze(0).transpose(0, 1)
        return x + self.out_proj(F.silu(y))


class _TinyHybridLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, heads: int = 2, with_conv: bool = True) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        layers: list[nn.Module] = []
        if with_conv:
            layers.append(_TinyConvBlock(dim, kernel=3))
        layers.append(_TinyAttnBlock(dim, heads))
        if not with_conv:
            layers.append(_TinyAttnBlock(dim, heads))
        self.blocks = nn.ModuleList(layers)
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


def _deterministic_token(req_idx: int, pos: int, prev_tok: int) -> int:
    return int((req_idx * 17 + pos * 7 + prev_tok * 3 + 5) % 41)


def test_python_fallback_without_extension() -> None:
    torch.manual_seed(0)
    model = _TinyHybridLM(vocab=32, dim=16, heads=2, with_conv=False).eval()
    example = torch.arange(1, 5, dtype=torch.long)
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=32)
    eng = NativeBatchEngine(
        plan, model.lm_head, max_batch_size=2, max_seq_len=32,
        use_cudagraph=False, scheduler='auto',
    )
    assert eng.scheduler_backend == 'python'
    out = eng.generate([[1, 2, 3]], max_new_tokens=3, allow_unverified_numerics=True)
    assert len(out) == 1 and len(out[0]) == 3
    try:
        NativeBatchEngine(plan, model.lm_head, max_batch_size=2, max_seq_len=32, scheduler='rust')
        raise AssertionError('expected RuntimeError when _native_rt is absent')
    except RuntimeError:
        pass
    try:
        NativeBatchEngine(plan, model.lm_head, max_batch_size=2, max_seq_len=32, scheduler='bogus')
        raise AssertionError('expected ValueError for invalid scheduler')
    except ValueError:
        pass


def test_lockstep_scheduler_preemption_and_metadata() -> None:
    rt = load_rust_runtime()
    assert rt is not None

    max_slots = 4
    max_seq_len = 64
    block_size = 8
    num_blocks = 6
    max_new = 10
    eos_set = {39}
    stop_seqs = ((12, 13),)
    prompt_lens = [8, 8, 8, 8, 7, 8, 6]
    prompts = [list(range(1, 1 + pl)) for pl in prompt_lens]

    py_pager = PagedBlockManager(max_slots, max_seq_len, num_blocks, block_size, torch.device('cpu'))

    class _DummyInner:
        input_dtype = torch.int64
        input_shape = ()

    class _DummyEngine:
        device = torch.device('cpu')
        _inner = _DummyInner()
        _pager = py_pager

        def __init__(self) -> None:
            self.max_seq_len = max_seq_len
            self.max_slots = max_slots
            self.buckets = (1, 2, 4)

        def _select_bucket(self, n_act: int) -> int:
            for b in self.buckets:
                if b >= n_act:
                    return b
            return self.buckets[-1]

    py_eng = _DummyEngine()
    py_sess = _BatchGenerateSession(
        py_eng, prompts, max_new, eos_set,
        torch.tensor(sorted(eos_set), dtype=torch.int64),
        stop_seqs, max_slots, 4096,
    )

    rust_sched = rt.RustHostScheduler(max_slots, max_seq_len, True, num_blocks, block_size)
    slab = PackedControlSlab(rust_sched, torch.device('cpu'))
    rust_sched.reset_session(prompt_lens, max_new, sorted(eos_set), [list(s) for s in stop_seqs], max_slots, 0)

    def _lockstep_prefill(admitted):
        rust_adm = rust_sched.admit_batch()
        py_adm = [(r, s, pl, bool(prior_gen)) for r, s, _pt, pl, prior_gen in admitted]
        assert py_adm == rust_adm, f'admission mismatch: py={py_adm} rust={rust_adm}'
        req_ids, slot_ids, first_toks = [], [], []
        first_by_req = {}
        for r_idx, sid, _pt, p_len, prior_gen in admitted:
            tok = _deterministic_token(r_idx, p_len, len(prior_gen))
            req_ids.append(r_idx)
            slot_ids.append(sid)
            first_toks.append(tok)
            first_by_req[r_idx] = tok
        rust_sched.on_prefill_tokens(req_ids, slot_ids, first_toks)
        return first_by_req

    py_sess._prefill_admitted = _lockstep_prefill

    def _admit_lockstep() -> None:
        py_sess._admit_pending()
        assert rust_sched.admit_batch() == [], 'rust admitted extra requests after python stopped'

    _admit_lockstep()
    preemptions = 0
    steps = 0
    while py_sess.active or rust_sched.n_active > 0:
        assert len(py_sess.active) == rust_sched.n_active
        py_snap = [(e[0], e[1], e[2], e[3], len(e[4])) for e in py_sess.active]
        assert py_snap == rust_sched.active_snapshot(), f'step {steps}: active mismatch'
        assert py_pager.num_free == rust_sched.num_free_blocks, f'step {steps}: free block mismatch'
        assert math.isclose(py_sess.growth_reserve_frac, rust_sched.growth_reserve_frac, abs_tol=1e-12)

        bucket = py_eng._select_bucket(len(py_sess.active))
        k_steps, need_preempt, _did_h2d, _bytes, n_act = rust_sched.prepare_decode_chunk(bucket, False, False, 0)
        py_ok = all(py_pager.ensure_blocks(e[1], e[3] + 1) for e in py_sess.active)
        assert (not py_ok) == need_preempt, f'step {steps}: preemption trigger mismatch'

        if need_preempt:
            preemptions += 1
            py_sess._preempt_one()
            r_pre, s_pre, g_pre = rust_sched.preempt_one()
            py_retry_r, _py_retry_t, py_retry_g = py_sess.retry_queue[0]
            assert (r_pre, g_pre) == (py_retry_r, py_retry_g)
            assert s_pre == py_sess.free_slots[-1]
            continue

        assert k_steps == 1 and n_act == len(py_sess.active)
        assert slab.header_rows == 5
        pad = bucket - len(py_sess.active)
        exp_x = [e[2] for e in py_sess.active] + [0] * pad
        exp_pos = [e[3] for e in py_sess.active] + [0] * pad
        exp_slots = [e[1] for e in py_sess.active] + [-1] * pad
        exp_kvlens = [e[3] + 1 for e in py_sess.active] + [1] * pad
        exp_rem = [min(max_new - len(e[4]), max_seq_len - e[3]) for e in py_sess.active] + [0] * pad

        assert slab.host_row(0, bucket).tolist() == exp_x
        assert slab.host_row(1, bucket).tolist() == exp_pos
        assert slab.host_row(2, bucket).tolist() == exp_slots
        assert slab.host_row(3, bucket).tolist() == exp_kvlens
        assert slab.host_row(4, bucket).tolist() == exp_rem
        for e in py_sess.active:
            sid = e[1]
            n_b = py_pager.slot_block_count(sid)
            assert rust_sched.block_table_row(sid) == py_pager.block_table_cpu[sid, :n_b].tolist()
            assert slab.block_table_cpu[sid, :n_b].tolist() == py_pager.block_table_cpu[sid, :n_b].tolist()

        next_toks = [_deterministic_token(e[0], e[3], e[2]) for e in py_sess.active]
        py_freed = py_sess._consume_lane_tokens(([t] for t in next_toks))
        rust_freed = rust_sched.consume_single_step_tokens(next_toks)
        assert py_freed == rust_freed
        if py_freed:
            if not py_sess.retry_queue:
                py_sess.growth_reserve_frac = max(0.35, py_sess.growth_reserve_frac - 0.01)
            if py_sess.retry_queue or py_sess.pending_idx < len(prompts):
                _admit_lockstep()
        if not py_sess.active and (py_sess.retry_queue or py_sess.pending_idx < len(prompts)):
            _admit_lockstep()
        steps += 1

    assert preemptions >= 1, 'test must exercise at least one paged preemption'
    assert py_sess.results == rust_sched.results(), 'final generated tokens diverged'


def _greedy_reference(
    model: nn.Module,
    head: nn.Module,
    prompts: list[list[int]],
    max_new: int,
    eos_ids: tuple[int, ...] = (),
    stop_seqs: tuple[tuple[int, ...], ...] = (),
) -> list[list[int]]:
    eos = set(eos_ids)
    stops = [list(s) for s in stop_seqs if s]
    out: list[list[int]] = []
    with torch.no_grad():
        for prompt in prompts:
            seq = list(prompt)
            gen: list[int] = []
            for _ in range(max_new):
                h = model(torch.tensor(seq, dtype=torch.long))
                tok = int(head(h[-1]).argmax(dim=-1).item())
                gen.append(tok)
                seq.append(tok)
                if tok in eos or _matches_stop_seq(gen, stops):
                    break
            out.append(gen)
    return out


def test_engine_python_vs_rust_bit_exact() -> None:
    import infergen.runtime.batch.engine as eng_mod
    from infergen.runtime.batch.rust_runtime import RustGenerateSession

    torch.manual_seed(7)
    prompts = [
        [1, 2, 3, 4, 5],
        [6, 7, 8, 9, 10, 11, 12, 13, 14],
        [15, 16, 17],
        [18, 19, 20, 21, 22, 23, 24],
        [25, 26, 27, 28, 29, 30],
        [31, 32, 33, 34],
    ]
    for with_conv in (False, True):
        model = _TinyHybridLM(vocab=64, dim=32, heads=2, with_conv=with_conv).eval()
        example = torch.arange(1, 9, dtype=torch.long)
        with torch.no_grad():
            plan = synthesize_forward(model, example, max_length=64)
        expected = _greedy_reference(model, model.lm_head, prompts, 10, eos_ids=(63,))
        if not with_conv:
            try:
                NativeBatchEngine(plan, model.lm_head, max_batch_size=2, max_seq_len=64, scheduler='bogus')
                raise AssertionError('expected ValueError for invalid scheduler')
            except ValueError:
                pass

        for kv_layout in ('dense', 'paged'):
            eng_py = NativeBatchEngine(
                plan, model.lm_head, max_batch_size=4, max_seq_len=64,
                use_cudagraph=False, kv_layout=kv_layout, block_size=8, scheduler='python',
            )
            eng_rs = NativeBatchEngine(
                plan, model.lm_head, max_batch_size=4, max_seq_len=64,
                use_cudagraph=False, kv_layout=kv_layout, block_size=8, scheduler='rust',
            )
            assert eng_py.scheduler_backend == 'python'
            assert eng_rs.scheduler_backend == 'rust'

            out_py = eng_py.generate(
                prompts, max_new_tokens=10, eos_ids=(63,), max_batch_size=3, allow_unverified_numerics=True,
            )
            out_rs = eng_rs.generate(
                prompts, max_new_tokens=10, eos_ids=(63,), max_batch_size=3, allow_unverified_numerics=True,
            )
            assert out_py == expected, f'python vs ground truth mismatch (conv={with_conv}, kv={kv_layout})'
            assert out_rs == expected, f'rust vs ground truth mismatch (conv={with_conv}, kv={kv_layout})'

            stop_seq = (expected[0][2], expected[0][3])
            expected_s = _greedy_reference(model, model.lm_head, prompts[:3], 10, stop_seqs=(stop_seq,))
            out_py_s = eng_py.generate(
                prompts[:3], max_new_tokens=10, stop_token_seqs=(stop_seq,),
                max_batch_size=3, allow_unverified_numerics=True,
            )
            out_rs_s = eng_rs.generate(
                prompts[:3], max_new_tokens=10, stop_token_seqs=(stop_seq,),
                max_batch_size=3, allow_unverified_numerics=True,
            )
            assert out_py_s == expected_s and out_rs_s == expected_s
            assert out_rs_s[0] == expected[0][:4]

            if eng_py._pager is not None:
                eng_py._pager.reset_all()
                eng_rs._pager.reset_all()
            h_py, lens_py = eng_py.prefill_slots(prompts[:3], slot_ids=[0, 1, 2])
            h_rs, lens_rs = eng_rs.prefill_slots(prompts[:3], slot_ids=[0, 1, 2])
            assert lens_py == lens_rs
            assert torch.equal(h_py, h_rs)
            cur_toks = model.lm_head(h_py).argmax(dim=-1).tolist()
            cur_pos = list(lens_py)
            for step_i in range(4):
                sids = torch.tensor([0, 1, 2], dtype=torch.int64) if step_i == 0 else [0, 1, 2]
                poss = torch.tensor(cur_pos, dtype=torch.int64) if step_i == 0 else cur_pos
                t_py = eng_py.step_slots(cur_toks, sids, poss)
                t_rs = eng_rs.step_slots(cur_toks, sids, poss)
                assert torch.equal(t_py, t_rs)
                cur_toks = t_py.tolist()
                cur_pos = [p + 1 for p in cur_pos]

        orig_plan_kv = eng_mod.plan_kv_pools

        def _tight_plan_kv(*args, **kwargs):
            res = orig_plan_kv(*args, **kwargs)
            res['num_blocks'] = 8
            return res

        eng_mod.plan_kv_pools = _tight_plan_kv
        try:
            tight_py = NativeBatchEngine(
                plan, model.lm_head, max_batch_size=4, max_seq_len=64,
                use_cudagraph=False, kv_layout='paged', block_size=8, scheduler='python',
            )
            tight_rs = NativeBatchEngine(
                plan, model.lm_head, max_batch_size=4, max_seq_len=64,
                use_cudagraph=False, kv_layout='paged', block_size=8, scheduler='rust',
            )
        finally:
            eng_mod.plan_kv_pools = orig_plan_kv

        tight_prompts = [list(range(1 + r, 1 + r + 8)) for r in range(6)]
        tight_exp = _greedy_reference(model, model.lm_head, tight_prompts, 10)
        py_preempts, rs_preempts = 0, 0
        orig_py_preempt = _BatchGenerateSession._preempt_one
        orig_rs_preempt = RustGenerateSession._preempt_one

        def _count_py(self):
            nonlocal py_preempts
            py_preempts += 1
            return orig_py_preempt(self)

        def _count_rs(self):
            nonlocal rs_preempts
            rs_preempts += 1
            return orig_rs_preempt(self)

        _BatchGenerateSession._preempt_one = _count_py
        RustGenerateSession._preempt_one = _count_rs
        try:
            res_py = tight_py.generate(tight_prompts, max_new_tokens=10, allow_unverified_numerics=True)
            res_rs = tight_rs.generate(tight_prompts, max_new_tokens=10, allow_unverified_numerics=True)
        finally:
            _BatchGenerateSession._preempt_one = orig_py_preempt
            RustGenerateSession._preempt_one = orig_rs_preempt

        assert py_preempts >= 1 and rs_preempts >= 1, f'expected real preemption: py={py_preempts} rs={rs_preempts}'
        assert py_preempts == rs_preempts, f'preemption count diverged: py={py_preempts} rs={rs_preempts}'
        assert res_py == tight_exp and res_rs == tight_exp


RUST_FALLBACK = test_python_fallback_without_extension


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
