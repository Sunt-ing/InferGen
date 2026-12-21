#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from test_rust_scheduler_lockstep import _TinyAttnBlock, _TinyConvBlock, _greedy_reference

from infergen.planning import synthesize_forward
from infergen.runtime.batch import NativeBatchEngine


class _RunningScanLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim, bias=False)
        self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        carry = torch.cumsum(self.in_proj(h) * 0.05, dim=0)
        gate = torch.sigmoid(self.gate_proj(h))
        return x + self.out_proj(carry * gate)


class _SlidingWindowAttnLayer(nn.Module):
    def __init__(self, dim: int, heads: int, window: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.hdim = dim // heads
        self.window = window
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        t_len, dim = h.shape
        q, k, v = self.qkv(h).view(1, t_len, 3, self.heads, self.hdim).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ar = torch.arange(t_len, device=x.device)
        diff = ar[:, None] - ar[None, :]
        mask = (diff >= 0) & (diff < self.window)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.hdim ** -0.5)
        probs = torch.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1)
        y = torch.matmul(probs, v).transpose(1, 2).contiguous().reshape(t_len, dim)
        return x + self.out(y)


class _HeadMixWindowLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, heads: int = 2, window: int = 8) -> None:
        super().__init__()
        self.heads = heads
        self.hdim = dim // heads
        self.window = window
        self.emb = nn.Embedding(vocab, dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.w1 = nn.Linear(dim, heads, bias=False)
        self.w2 = nn.Linear(dim, heads, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        t_len = tokens.shape[0]
        x = self.emb(tokens).unsqueeze(0)
        q, k, v = self.qkv(x).view(1, t_len, 3, self.heads, self.hdim).unbind(2)
        q_t = q.squeeze(0).transpose(0, 1)
        k_t = k.squeeze(0).transpose(0, 1)
        v_t = v.squeeze(0).transpose(0, 1)
        ar = torch.arange(t_len, device=tokens.device)
        mask = (ar[:, None] - ar[None, :] >= 0) & (ar[:, None] - ar[None, :] < self.window)
        scores = torch.bmm(q_t, k_t.transpose(-2, -1)) * (self.hdim ** -0.5)
        probs = torch.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1)
        a1 = self.w1(x).squeeze(0).unsqueeze(1)
        a2 = self.w2(x).squeeze(0).unsqueeze(2).unsqueeze(3)
        mixed = torch.bmm(a1, probs.permute(1, 0, 2))
        weights = (a2 * mixed.unsqueeze(1)).permute(1, 0, 3, 2).reshape(self.heads, t_len, t_len)
        y = torch.bmm(weights, v_t).transpose(0, 1).reshape(t_len, self.heads * self.hdim)
        return self.out(y)


class _SlidingWindowHybridLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, heads: int = 2, window: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.conv = _TinyConvBlock(dim, kernel=4)
        self.swa = _SlidingWindowAttnLayer(dim, heads, window=window)
        self.full_attn = _TinyAttnBlock(dim, heads)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.full_attn(self.swa(self.conv(self.emb(tokens)))))


class _PureAttnLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, heads: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.l0 = _TinyAttnBlock(dim, heads)
        self.l1 = _TinyAttnBlock(dim, heads)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.norm(self.l1(self.l0(self.emb(tokens))))


class _HybridConvScanAttnLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 32, heads: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.conv_block = _TinyConvBlock(dim, kernel=4)
        self.scan_block = _RunningScanLayer(dim)
        self.attn_block = _TinyAttnBlock(dim, heads)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.emb(tokens)
        h = self.conv_block(h)
        h = self.scan_block(h)
        h = self.attn_block(h)
        return self.norm(h)


class _OpaqueWidget991(nn.Module):
    def __init__(self, src: _HybridConvScanAttnLM) -> None:
        super().__init__()
        self.tok_tbl = src.emb
        self.m_a = src.conv_block
        self.m_b = src.scan_block
        self.m_c = src.attn_block
        self.fin = src.norm
        self.proj = src.head

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fin(self.m_c(self.m_b(self.m_a(self.tok_tbl(z)))))


def _check_logits_parity(
    eng_off: NativeBatchEngine,
    eng_on: NativeBatchEngine,
    prompts: list[list[int]],
    head: nn.Module,
    *,
    tol: float = 1e-4,
) -> None:
    eng_on.reset_prefix_cache()
    pool = eng_on._prefix_pool
    sched = eng_on._rust_sched
    for p in prompts:
        if eng_off._pager is not None:
            eng_off._pager.reset_all()
        h_off, _ = eng_off.prefill_slots([p], slot_ids=[0])
        logits_off = head(h_off)

        p_t = torch.tensor(p, dtype=torch.long, device=eng_on.device)
        sched.reset_session([len(p)], 2, [], [], eng_on.max_slots, 0)
        sched.set_session_tokens([p])
        adm = sched.admit_batch_with_prefix(pool.snapshot_stride)
        assert len(adm) == 1
        _r, sid, _pl, _ir, matched_len, snap_slot, savepoints = adm[0]
        h_on = pool.prefill_slot_with_prefix(sid, p_t, matched_len, snap_slot, savepoints)
        logits_on = head(h_on)
        sched.on_prefill_tokens([0], [sid], [int(logits_on.argmax(dim=-1).item())])
        sched.free_slot_blocks(sid)

        max_err = float((logits_off - logits_on).abs().max().item())
        assert max_err <= tol, f'prefill logit mismatch: max_err={max_err} > {tol} (matched_len={matched_len})'


def test_prefix_cache_requires_rust_extension() -> None:
    torch.manual_seed(0)
    model = _PureAttnLM(vocab=32, dim=16, heads=2).eval()
    example = torch.arange(1, 5, dtype=torch.long)
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=32)
    try:
        NativeBatchEngine(
            plan, model.head, max_batch_size=2, max_seq_len=32,
            use_cudagraph=False, scheduler='auto', enable_prefix_cache=True,
        )
        raise AssertionError('expected ValueError when enable_prefix_cache=True without _native_rt')
    except ValueError:
        pass


def test_pure_attention_zero_copy_prefix_and_branching() -> None:
    torch.manual_seed(11)
    model = _PureAttnLM(vocab=64, dim=32, heads=2).eval()
    example = torch.arange(1, 9, dtype=torch.long)
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=96)

    eng_off = NativeBatchEngine(
        plan, model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    try:
        NativeBatchEngine(
            plan, model.head, max_batch_size=2, max_seq_len=96,
            use_cudagraph=False, kv_layout='auto', block_size=8,
            scheduler='rust', enable_prefix_cache=True, prefix_snapshot_slots=0,
        )
        raise AssertionError('expected ValueError for prefix_snapshot_slots=0 on pure attention')
    except ValueError:
        pass
    eng_on = NativeBatchEngine(
        plan, model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='auto', block_size=8,
        scheduler='rust', enable_prefix_cache=True,
    )
    contract = eng_on.prefix_cache_contract()
    assert contract['stage2_recoverability'] == 'truncatable'
    assert contract['joint_recoverability'] == 'truncatable'
    assert contract['paged_kv_indices'] and not contract['dense_kv_indices']
    assert not contract['requires_snapshot']

    root = [1 + (i % 25) for i in range(24)]
    br_a = [30 + (i % 10) for i in range(16)]
    br_b = [45 + (i % 10) for i in range(16)]
    prompts = [
        root + br_a + [5, 6, 7],
        root + br_a + [8, 9, 10, 11],
        root + br_b + [12, 13, 14],
        root + br_b + [15, 16, 17, 18],
        root[:12] + [60, 61, 62, 63, 1],
        root + br_a[:8] + [20, 21, 22],
    ]
    with torch.no_grad():
        _check_logits_parity(eng_off, eng_on, prompts, model.head)
        st_seq = eng_on.prefix_cache_stats()
        assert st_seq['hits'] >= 5 and st_seq['token_hit_rate'] > 0.5, f'unexpected stats: {st_seq}'

        eng_on.reset_prefix_cache()
        expected = _greedy_reference(model, model.head, prompts, 8)
        out_off = eng_off.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        out_on = eng_on.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        assert out_off == expected and out_on == expected, (
            f'batched token mismatch:\nexp={expected}\noff={out_off}\non={out_on}'
        )
        st_bat = eng_on.prefix_cache_stats()
        assert st_bat['hits'] >= 4 and st_bat['token_hit_rate'] > 0.45, f'unexpected batch stats: {st_bat}'

        eng_dense_off = NativeBatchEngine(
            plan, model.head, max_batch_size=4, max_seq_len=96,
            use_cudagraph=False, kv_layout='dense', block_size=8,
            scheduler='rust', enable_prefix_cache=False,
        )
        eng_dense_on = NativeBatchEngine(
            plan, model.head, max_batch_size=4, max_seq_len=96,
            use_cudagraph=False, kv_layout='dense', block_size=8,
            scheduler='rust', enable_prefix_cache=True,
            prefix_snapshot_slots=2, prefix_snapshot_stride=16,
        )
        dc = eng_dense_on.prefix_cache_contract()
        assert dc['joint_recoverability'] == 'truncatable'
        assert dc['requires_snapshot'] and dc['dense_kv_indices']
        _check_logits_parity(eng_dense_off, eng_dense_on, prompts[:4], model.head)
        eng_dense_on.reset_prefix_cache()
        assert (
            eng_dense_off.generate(prompts, max_new_tokens=6, allow_unverified_numerics=True)
            == eng_dense_on.generate(prompts, max_new_tokens=6, allow_unverified_numerics=True)
        )
        st_dense = eng_dense_on.prefix_cache_stats()
        assert st_dense['hits'] >= 3 and st_dense['cow_restores'] >= 3 and st_dense['evictions_snapshots'] >= 1


def test_heterogeneous_hybrid_snapshot_cow_eviction_and_chunking() -> None:
    torch.manual_seed(23)
    model = _HybridConvScanAttnLM(vocab=64, dim=32, heads=2).eval()
    example = torch.arange(1, 9, dtype=torch.long)
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=96)

    eng_off = NativeBatchEngine(
        plan, model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    eng_on = NativeBatchEngine(
        plan, model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=True,
        prefix_snapshot_slots=3, prefix_snapshot_stride=16,
    )
    contract = eng_on.prefix_cache_contract()
    assert contract['stage2_recoverability'] == 'length_bound'
    assert contract['length_bound_items']
    assert contract['joint_recoverability'] == 'length_bound'
    assert contract['requires_snapshot']
    assert contract['has_non_truncatable']

    root = [2 + (i % 20) for i in range(32)]
    br_a = [25 + (i % 10) for i in range(16)]
    br_b = [40 + (i % 10) for i in range(16)]
    prompts = [
        root + br_a + [3, 4, 5],
        root + br_a + [6, 7, 8, 9],
        root + br_b + [10, 11, 12],
        root + br_b + [13, 14, 15, 16],
        root[:24] + [55, 56, 57, 58, 59],
        [50 + (i % 12) for i in range(35)],
        [50 + (i % 12) for i in range(32)] + [1, 2, 3],
    ]
    with torch.no_grad():
        _check_logits_parity(eng_off, eng_on, prompts, model.head)
        st = eng_on.prefix_cache_stats()
        assert st['hits'] >= 4, f'expected hybrid hits: {st}'
        assert st['cow_restores'] >= 4, f'expected COW restores: {st}'
        assert st['evictions_snapshots'] >= 1, f'expected LRU snapshot evictions: {st}'

        eng_on.reset_prefix_cache()
        expected = _greedy_reference(model, model.head, prompts, 8)
        out_off = eng_off.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        out_on = eng_on.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        assert out_off == expected and out_on == expected, (
            f'hybrid batched mismatch:\nexp={expected}\noff={out_off}\non={out_on}'
        )

        eng_chunked = NativeBatchEngine(
            plan, model.head, max_batch_size=4, max_seq_len=96,
            use_cudagraph=False, kv_layout='paged', block_size=8,
            prefill_chunk_size=16, scheduler='rust', enable_prefix_cache=True,
            prefix_snapshot_slots=4, prefix_snapshot_stride=32,
        )
        max_seen_seg = 0
        orig_run = eng_chunked._prefix_pool._run_packed_suffix_segments

        def _track_seg(segs):
            nonlocal max_seen_seg
            for _sid, sx, _sp in segs:
                max_seen_seg = max(max_seen_seg, int(sx.shape[0]))
            return orig_run(segs)

        eng_chunked._prefix_pool._run_packed_suffix_segments = _track_seg
        out_chunked = eng_chunked.generate(prompts[:4], max_new_tokens=6, allow_unverified_numerics=True)
        assert max_seen_seg <= 16, f'prefill_chunk_size=16 exceeded: max_seen_seg={max_seen_seg}'
        assert out_chunked == [r[:6] for r in out_off[:4]]

        eng_stride = NativeBatchEngine(
            plan, model.head, max_batch_size=4, max_seq_len=96,
            use_cudagraph=False, kv_layout='paged', block_size=8,
            scheduler='rust', enable_prefix_cache=True,
            prefix_snapshot_slots=8, prefix_snapshot_stride=16,
        )
        uniq_a = [1 + (i % 13) for i in range(40)]
        uniq_b = [20 + (i % 13) for i in range(40)]
        _ = eng_stride.generate([uniq_a, uniq_b], max_new_tokens=2, allow_unverified_numerics=True)
        assert eng_stride._rust_sched.peek_prefix_len(uniq_b[:16] + [55, 56, 57]) == 16


def test_snapshot_and_active_refcount_invariants() -> None:
    torch.manual_seed(31)
    model = _HybridConvScanAttnLM(vocab=64, dim=32, heads=2).eval()
    example = torch.arange(1, 9, dtype=torch.long)
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=64)
    eng = NativeBatchEngine(
        plan, model.head, max_batch_size=2, max_seq_len=64,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=True,
        prefix_snapshot_slots=2, prefix_snapshot_stride=8,
    )
    sched = eng._rust_sched
    p = list(range(1, 18))
    sched.reset_session([len(p)], 2, [], [], 2, 0)
    sched.set_session_tokens([p])
    adm = sched.admit_batch_with_prefix(8)
    sid = adm[0][1]
    unused_sid = 1 - sid

    try:
        sched.assert_active_exclusive(unused_sid)
        raise AssertionError('expected invariant failure for active refcount == 0')
    except RuntimeError as exc:
        assert 'refcount == 1' in str(exc)

    sched.assert_active_exclusive(sid)
    sched.acquire_active_ref(sid)
    try:
        sched.assert_active_exclusive(sid)
        raise AssertionError('expected invariant failure for active refcount == 2')
    except RuntimeError as exc:
        assert 'refcount == 1' in str(exc)
    sched.release_active_ref(sid)

    snap = sched.acquire_snapshot_for_write(sid)
    assert snap is not None
    eng._prefix_pool.capture_snapshot(sid, snap, 8)
    sched.seal_prefix_savepoint(sid, 8, snap)
    try:
        eng._prefix_pool.capture_snapshot(sid, snap, 8)
        raise AssertionError('expected invariant failure mutating sealed snapshot')
    except RuntimeError as exc:
        assert 'sealed and read-only' in str(exc)

    sched.on_prefill_tokens([0], [sid], [1])
    sched.free_slot_blocks(sid)
    sched.reset_session([len(p)], 2, [], [], 2, 0)
    sched.set_session_tokens([p])
    adm2 = sched.admit_batch_with_prefix(8)
    sid2, mlen2, snap2 = adm2[0][1], adm2[0][4], adm2[0][5]
    assert mlen2 == 8 and snap2 == snap
    sched.acquire_active_ref(sid2)
    try:
        eng._prefix_pool.restore_snapshot_cow(snap2, sid2, mlen2)
        raise AssertionError('expected invariant failure restoring into shared active slot')
    except RuntimeError as exc:
        assert 'refcount == 1' in str(exc)
    sched.release_active_ref(sid2)
    sched.free_slot_blocks(sid2)
    eng.reset_prefix_cache()

    total_blocks = eng._pager.num_blocks
    assert eng._pager.num_free == total_blocks
    p_base = [1 + (i % 19) for i in range(20)]
    p_hit_overflow = p_base[:16] + [50 + (i % 10) for i in range(48)]
    out_ref = eng.generate([p_base], max_new_tokens=4, allow_unverified_numerics=True)
    try:
        eng.generate([p_hit_overflow], max_new_tokens=4, allow_unverified_numerics=True)
        raise AssertionError('expected ValueError when prompt reaches max_seq_len before decode')
    except ValueError:
        pass
    eng.prefill_slots([[63 - (i % 17) for i in range(20)]], slot_ids=[0])
    out_after = eng.generate([p_base], max_new_tokens=4, allow_unverified_numerics=True)
    assert out_after == out_ref, 'prefill_slots after aborted generate corrupted cached prefix blocks'
    try:
        eng.generate([p_hit_overflow], max_new_tokens=4, allow_unverified_numerics=True)
        raise AssertionError('expected ValueError on second overflow generate')
    except ValueError:
        pass
    eng.reset_prefix_cache()
    assert eng._pager.num_free == total_blocks, f'block leak after abort + reset_prefix_cache: {eng._pager.num_free} != {total_blocks}'


def test_fail_closed_declared_block_and_subblock_chunking() -> None:
    torch.manual_seed(83)
    model = _PureAttnLM(vocab=64, dim=32, heads=2).eval()
    example = torch.arange(1, 9, dtype=torch.long)
    with torch.no_grad():
        plan_blk = synthesize_forward(model, example, max_length=64)
        plan_blk.declare_block(16)
    eng_blk_off = NativeBatchEngine(
        plan_blk, model.head, max_batch_size=2, max_seq_len=64,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    bc = eng_blk_off.prefix_cache_contract()
    assert bc['stage2_recoverability'] == 'block_truncatable'
    assert bc['joint_recoverability'] == 'block_truncatable'
    assert bc['has_non_truncatable'] and bc['requires_snapshot']
    try:
        NativeBatchEngine(
            plan_blk, model.head, max_batch_size=2, max_seq_len=64,
            use_cudagraph=False, kv_layout='paged', block_size=8,
            scheduler='rust', enable_prefix_cache=True,
        )
        raise AssertionError('expected ValueError for declare_block with enable_prefix_cache=True')
    except ValueError:
        pass

    hmodel = _HybridConvScanAttnLM(vocab=64, dim=32, heads=2).eval()
    with torch.no_grad():
        hplan = synthesize_forward(hmodel, example, max_length=64)
    eng_off = NativeBatchEngine(
        hplan, hmodel.head, max_batch_size=4, max_seq_len=64,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    eng_sub = NativeBatchEngine(
        hplan, hmodel.head, max_batch_size=4, max_seq_len=64,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        prefill_chunk_size=4, scheduler='rust', enable_prefix_cache=True,
        prefix_snapshot_slots=4, prefix_snapshot_stride=16,
    )
    max_seg = 0
    orig_run = eng_sub._prefix_pool._run_packed_suffix_segments

    def _track(segs):
        nonlocal max_seg
        for _sid, sx, _sp in segs:
            max_seg = max(max_seg, int(sx.shape[0]))
        return orig_run(segs)

    eng_sub._prefix_pool._run_packed_suffix_segments = _track
    prompts = [[7], [2 + (i % 17) for i in range(20)], [2 + (i % 17) for i in range(16)] + [50, 51, 52]]
    with torch.no_grad():
        out_off = eng_off.generate(prompts, max_new_tokens=4, allow_unverified_numerics=True)
        out_sub = eng_sub.generate(prompts, max_new_tokens=4, allow_unverified_numerics=True)
    assert max_seg <= 4, f'prefill_chunk_size=4 exceeded: max_seg={max_seg}'
    assert out_off == out_sub


def test_anonymous_rename_hybrid_equivalence() -> None:
    torch.manual_seed(47)
    orig = _HybridConvScanAttnLM(vocab=64, dim=32, heads=2).eval()
    anon = _OpaqueWidget991(orig).eval()
    example = torch.arange(1, 9, dtype=torch.long)

    with torch.no_grad():
        plan_orig = synthesize_forward(orig, example, max_length=80)
        plan_anon = synthesize_forward(anon, example, max_length=80)

    eng_orig_off = NativeBatchEngine(
        plan_orig, orig.head, max_batch_size=4, max_seq_len=80,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    eng_anon_on = NativeBatchEngine(
        plan_anon, anon.proj, max_batch_size=4, max_seq_len=80,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=True,
        prefix_snapshot_slots=4, prefix_snapshot_stride=16,
    )
    c_orig = eng_orig_off.prefix_cache_contract()
    c_anon = eng_anon_on.prefix_cache_contract()
    assert c_orig['stage2_recoverability'] == c_anon['stage2_recoverability'] == 'length_bound'
    assert c_orig['joint_recoverability'] == c_anon['joint_recoverability'] == 'length_bound'
    assert c_orig['requires_snapshot'] == c_anon['requires_snapshot'] is True
    assert len(c_orig['paged_kv_indices']) == len(c_anon['paged_kv_indices']) == 2

    root = [4 + (i % 19) for i in range(32)]
    prompts = [
        root + [10, 11, 12, 13],
        root + [14, 15, 16, 17, 18],
        root + [19, 20, 21],
        root[:16] + [40, 41, 42, 43, 44],
    ]
    with torch.no_grad():
        _check_logits_parity(eng_orig_off, eng_anon_on, prompts, orig.head)
        eng_anon_on.reset_prefix_cache()
        expected = _greedy_reference(orig, orig.head, prompts, 8)
        out_orig = eng_orig_off.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        out_anon = eng_anon_on.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        assert out_orig == expected and out_anon == expected
        st = eng_anon_on.prefix_cache_stats()
        assert st['hits'] >= 3 and st['cow_restores'] >= 3, f'anonymous model must auto-hit cache: {st}'


def test_sliding_window_ring_kv_and_non_sdpa_prefix_equivalence() -> None:
    torch.manual_seed(61)
    model = _SlidingWindowHybridLM(vocab=64, dim=32, heads=2, window=8).eval()
    example = torch.arange(1, 13, dtype=torch.long)
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=96)

    eng_off = NativeBatchEngine(
        plan, model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    eng_on = NativeBatchEngine(
        plan, model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=True,
        prefix_snapshot_slots=4, prefix_snapshot_stride=16,
    )
    c = eng_on.prefix_cache_contract()
    assert c['stage2_recoverability'] == 'length_bound'
    assert c['ring_kv_indices'] and c['paged_kv_indices'], f'expected both ring and paged KV: {c}'
    assert c['requires_snapshot'] is True

    root = [3 + (i % 21) for i in range(24)]
    prompts = [
        root + [11 + i for i in range(14)],
        root + [25 + i for i in range(12)],
        root + [11 + i for i in range(8)] + [40 + i for i in range(10)],
    ]
    with torch.no_grad():
        _check_logits_parity(eng_off, eng_on, prompts, model.head, tol=1e-4)
        eng_on.reset_prefix_cache()
        expected = _greedy_reference(model, model.head, prompts, 6)
        out_off = eng_off.generate(prompts, max_new_tokens=6, allow_unverified_numerics=True)
        out_on = eng_on.generate(prompts, max_new_tokens=6, allow_unverified_numerics=True)
        assert out_off == expected and out_on == expected, (
            f'ring-KV prefix mismatch:\nexp={expected}\noff={out_off}\non={out_on}'
        )
        assert eng_on.prefix_cache_stats()['hits'] >= 2

    torch.manual_seed(67)
    hm_model = _HeadMixWindowLM(vocab=64, dim=32, heads=2, window=8).eval()
    with torch.no_grad():
        hm_plan = synthesize_forward(hm_model, example, max_length=96)
    hm_off = NativeBatchEngine(
        hm_plan, hm_model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    hm_on = NativeBatchEngine(
        hm_plan, hm_model.head, max_batch_size=4, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=True,
        prefix_snapshot_slots=4, prefix_snapshot_stride=16,
    )
    hm_prompts = [
        root + [11 + i for i in range(14)],
        root[:16] + [21 + i for i in range(5)],
        root[:16] + [31 + i for i in range(12)],
    ]
    with torch.no_grad():
        _check_logits_parity(hm_off, hm_on, hm_prompts, hm_model.head, tol=1e-4)
        hm_on.reset_prefix_cache()
        assert (
            hm_off.generate(hm_prompts, max_new_tokens=6, allow_unverified_numerics=True)
            == hm_on.generate(hm_prompts, max_new_tokens=6, allow_unverified_numerics=True)
        )


def test_true_preemption_and_grouped_branch_peeling() -> None:
    import infergen.runtime.batch.engine as eng_mod
    from infergen.runtime.batch.rust_runtime import RustGenerateSession

    torch.manual_seed(73)
    model = _HybridConvScanAttnLM(vocab=64, dim=32, heads=2).eval()
    example = torch.arange(1, 9, dtype=torch.long)
    with torch.no_grad():
        plan = synthesize_forward(model, example, max_length=96)

    eng_off = NativeBatchEngine(
        plan, model.head, max_batch_size=8, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=False,
    )
    eng_on = NativeBatchEngine(
        plan, model.head, max_batch_size=8, max_seq_len=96,
        use_cudagraph=False, kv_layout='paged', block_size=8,
        scheduler='rust', enable_prefix_cache=True,
        prefix_snapshot_slots=6, prefix_snapshot_stride=16,
    )
    root = [5 + (i % 17) for i in range(24)]
    br_a = [23 + (i % 9) for i in range(16)]
    br_b = [35 + (i % 9) for i in range(16)]
    grouped = (
        [root + br_a + [1 + i, 2 + i, 3 + i] for i in range(4)]
        + [root + br_b + [10 + i, 11 + i, 12 + i] for i in range(4)]
    )
    with torch.no_grad():
        out_off = eng_off.generate(grouped, max_new_tokens=6, allow_unverified_numerics=True)
        out_on = eng_on.generate(grouped, max_new_tokens=6, allow_unverified_numerics=True)
        assert out_off == out_on
        st_grp = eng_on.prefix_cache_stats()
        assert st_grp['hits'] >= 7 and st_grp['token_hit_rate'] > 0.70, f'grouped branch missed: {st_grp}'

    orig_plan_kv = eng_mod.plan_kv_pools

    def _tight_plan_kv(*args, **kwargs):
        res = orig_plan_kv(*args, **kwargs)
        res['num_blocks'] = 10
        return res

    eng_mod.plan_kv_pools = _tight_plan_kv
    try:
        eng_tight_off = NativeBatchEngine(
            plan, model.head, max_batch_size=4, max_seq_len=96,
            use_cudagraph=False, kv_layout='paged', block_size=8,
            scheduler='rust', enable_prefix_cache=False,
        )
        eng_tight_on = NativeBatchEngine(
            plan, model.head, max_batch_size=4, max_seq_len=96,
            use_cudagraph=False, kv_layout='paged', block_size=8,
            scheduler='rust', enable_prefix_cache=True,
            prefix_snapshot_slots=2, prefix_snapshot_stride=8,
        )
    finally:
        eng_mod.plan_kv_pools = orig_plan_kv

    def _one_slot_plan_kv(*args, **kwargs):
        res = orig_plan_kv(*args, **kwargs)
        res['num_blocks'] = 1
        return res

    eng_mod.plan_kv_pools = _one_slot_plan_kv
    try:
        eng_one_blk = NativeBatchEngine(
            plan, model.head, max_batch_size=2, max_seq_len=64,
            use_cudagraph=False, kv_layout='paged', block_size=8,
            scheduler='rust', enable_prefix_cache=True,
            prefix_snapshot_slots=2, prefix_snapshot_stride=8,
        )
    finally:
        eng_mod.plan_kv_pools = orig_plan_kv
    eng_one_blk.warmup(example)
    assert eng_one_blk._pager.num_blocks == 1 and eng_one_blk._pager.num_free == 1
    assert eng_one_blk.generate([[1, 2, 3]], max_new_tokens=2, allow_unverified_numerics=True) == _greedy_reference(
        model, model.head, [[1, 2, 3]], 2,
    )
    try:
        eng_one_blk.generate([list(range(1, 12))], max_new_tokens=2, allow_unverified_numerics=True)
        raise AssertionError('expected ValueError when prompt exceeds 1-block paged pool capacity')
    except ValueError:
        pass

    preempt_count = 0
    orig_preempt = RustGenerateSession._preempt_one

    def _counting_preempt(self):
        nonlocal preempt_count
        preempt_count += 1
        return orig_preempt(self)

    tight_prompts = [
        [2 + (i % 15) for i in range(16)] + [40 + r, 41 + r, 42 + r, 43 + r, 44 + r, 45 + r, 46 + r, 47 + r]
        for r in range(6)
    ] + [
        [30 + ((i + r * 5) % 20) for i in range(20)]
        for r in range(4)
    ]
    RustGenerateSession._preempt_one = _counting_preempt
    try:
        with torch.no_grad():
            res_off = eng_tight_off.generate(tight_prompts, max_new_tokens=10, allow_unverified_numerics=True)
            preempt_count = 0
            res_on = eng_tight_on.generate(tight_prompts, max_new_tokens=10, allow_unverified_numerics=True)
    finally:
        RustGenerateSession._preempt_one = orig_preempt

    assert res_off == res_on, 'tight preemption ON vs OFF mismatch'
    st_tight = eng_tight_on.prefix_cache_stats()
    assert preempt_count >= 1, f'expected real preemption under 10-block cap, got {preempt_count}'
    assert st_tight['evictions_blocks'] >= 1, f'expected LRU paged block evictions: {st_tight}'
    assert st_tight['evictions_snapshots'] >= 1, f'expected LRU snapshot evictions: {st_tight}'


RUST_FALLBACK = test_prefix_cache_requires_rust_extension


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
