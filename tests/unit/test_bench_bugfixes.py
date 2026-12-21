#!/usr/bin/env python3
"""CPU unit tests covering batch ring/uncompiled history, decomp guards, RowEvaluation, deep DAGs, and scaled scans."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from infergen import planning
from infergen.runtime.batch import NativeBatchEngine


class _ExoticRingWindowModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, heads: int = 2, window: int = 8) -> None:
        super().__init__()
        self.heads, self.hdim, self.window = heads, dim // heads, window
        self.emb = nn.Embedding(vocab, dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.mix1 = nn.Linear(dim, heads, bias=False)
        self.mix2 = nn.Linear(dim, heads, bias=False)
        self.out = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        t_len = tokens.shape[0]
        x = self.emb(tokens)
        q, k, v = self.qkv(x).view(t_len, 3, self.heads, self.hdim).unbind(1)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        ar = torch.arange(t_len, device=tokens.device)
        diff = ar[:, None] - ar[None, :]
        mask = (diff >= 0) & (diff < self.window)
        scores = torch.bmm(q, k.transpose(-2, -1)) * (self.hdim ** -0.5)
        probs = torch.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1)
        a1 = self.mix1(x).unsqueeze(1)
        a2 = self.mix2(x).unsqueeze(2).unsqueeze(3)
        mixed = torch.bmm(a1, probs.permute(1, 0, 2))
        weights = (a2 * mixed.unsqueeze(1)).permute(1, 0, 3, 2).reshape(self.heads, t_len, t_len)
        y = torch.bmm(weights, v).transpose(0, 1).reshape(t_len, self.heads * self.hdim)
        return self.out(y)


class _UncompiledHistoryLinearModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.lin = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        s = torch.cumsum(x * 0.01, dim=0)
        shifted = F.pad(s[:-1], (0, 0, 1, 0))
        q = self.lin(s + shifted)
        k = self.lin(s)
        scores = torch.matmul(q, k.transpose(-1, -2))
        t_len = tokens.shape[0]
        mask = torch.triu(torch.ones(t_len, t_len, dtype=torch.bool, device=tokens.device), diagonal=1)
        w = torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
        return self.head(torch.matmul(w, s))


class _DecompEdgeCasesModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 8) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        scaled_cat = 0.5 * torch.cat((x[:, :4], x[:, 4:]), dim=1)
        c = torch.cat((scaled_cat[:, :4], scaled_cat[:, 4:]), dim=-1)
        scores = torch.matmul(c, c.transpose(-1, -2))
        t_len = tokens.shape[0]
        mask = torch.triu(torch.ones(t_len, t_len, dtype=torch.bool, device=tokens.device), diagonal=1)
        w = torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
        return torch.matmul(w, scaled_cat)


class _DeepNonLeafHistoryModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 8, depth: int = 350) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.depth = depth

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        t_len = tokens.shape[0]
        h = x
        for _ in range(self.depth):
            h = h.view(t_len, 2, 4).reshape(t_len, 8)
        scores = torch.matmul(h, h.transpose(-1, -2))
        mask = torch.triu(torch.ones(t_len, t_len, dtype=torch.bool, device=tokens.device), diagonal=1)
        w = torch.softmax(scores.masked_fill(mask, float('-inf')), dim=-1)
        return torch.matmul(w, h)


class _ScaledOscillatoryScanModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, heads: int = 2, dk: int = 4, dv: int = 4) -> None:
        super().__init__()
        self.heads, self.dk, self.dv = heads, dk, dv
        self.emb = nn.Embedding(vocab, dim)
        self.pr = nn.Linear(dim, heads * dk)
        self.pw = nn.Linear(dim, heads * dk)
        self.pu_r = nn.Linear(dim, heads * dk * dv, bias=False)
        self.pu_i = nn.Linear(dim, heads * dk * dv, bias=False)
        self.pa2 = nn.Linear(dim, heads * dk)
        self.pu2 = nn.Linear(dim, heads * dk * dv, bias=False)
        self.out = nn.Linear(heads * dk * dv, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        t_len, h, dk, dv = tokens.shape[0], self.heads, self.dk, self.dv
        x = self.emb(tokens)
        r = 0.79 + 0.04 * torch.sigmoid(self.pr(x)).view(t_len, h, dk)
        omega = 0.1 * torch.tanh(self.pw(x)).view(t_len, h, dk)
        rad4 = torch.cumprod(r, dim=0)[:, :, :, None]
        phi = torch.cumsum(omega, dim=0)
        cp, sp = torch.cos(phi)[:, :, :, None], torch.sin(phi)[:, :, :, None]
        ur = self.pu_r(x).view(t_len, h, dk, dv) * 0.1
        ui = self.pu_i(x).view(t_len, h, dk, dv) * 0.1
        cr = torch.cumsum((ur * cp + ui * sp) / rad4, dim=0)
        ci = torch.cumsum((ui * cp - ur * sp) / rad4, dim=0)
        zr = rad4 * (cr * cp - ci * sp)
        zi = rad4 * (cr * sp + ci * cp)
        a2 = 0.79 + 0.04 * torch.sigmoid(self.pa2(x)).view(t_len, h, dk)
        p2 = torch.cumprod(a2, dim=0)[:, :, :, None]
        u2 = self.pu2(x).view(t_len, h, dk, dv) * 0.1
        s2 = p2 * torch.cumsum(u2 / p2, dim=0)
        return self.out((zr + zi + s2).reshape(t_len, h * dk * dv))


def _greedy_seq(prog, prompt: list[int], steps: int) -> list[int]:
    p = prog.clone()
    p.reset()
    h = p.append(torch.tensor(prompt, dtype=torch.long), allow_unverified_numerics=True)
    toks = []
    for _ in range(steps):
        nxt = int(h[-1].argmax(dim=-1).item())
        toks.append(nxt)
        h = p.append(torch.tensor([nxt], dtype=torch.long), allow_unverified_numerics=True)
    return toks


def test_batched_ring_and_uncompiled_history() -> None:
    torch.manual_seed(11)
    ring_m = _ExoticRingWindowModel().eval()
    ring_prog = planning.synthesize_forward(ring_m, torch.arange(16) % 32, max_length=128, derived_only=True)
    prompts = [list(range(24)), [(i * 3 + 1) % 32 for i in range(28)]]
    ref_ring = [_greedy_seq(ring_prog, pr, 6) for pr in prompts]
    ring_eng = NativeBatchEngine(
        ring_prog, head=lambda h: h, max_batch_size=4, max_seq_len=128, use_cudagraph=False, buckets=(1, 2, 4),
    )
    gen_ring = ring_eng.generate(prompts, max_new_tokens=6, eos_ids=(), allow_unverified_numerics=True)
    assert 'ring' in ring_eng._kv_modes
    assert gen_ring == ref_ring

    unc_m = _UncompiledHistoryLinearModel().eval()
    unc_prog = planning.synthesize_forward(unc_m, torch.arange(12) % 32, max_length=64, derived_only=True)
    ref_unc = [_greedy_seq(unc_prog, pr[:14], 4) for pr in prompts]
    unc_eng = NativeBatchEngine(
        unc_prog, head=lambda h: h, max_batch_size=4, max_seq_len=64, use_cudagraph=False, buckets=(1, 2),
    )
    gen_unc = unc_eng.generate([pr[:14] for pr in prompts], max_new_tokens=4, eos_ids=(), allow_unverified_numerics=True)
    assert gen_unc == ref_unc


def test_decomp_tensor_example_and_scalar_cat_mul() -> None:
    torch.manual_seed(12)
    model = _DecompEdgeCasesModel().eval()
    tok = torch.randint(0, 32, (16,))
    prog = planning.synthesize_forward(model, tok, max_length=64, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out = prog.append(tok, allow_unverified_numerics=True)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_row_evaluation_projection_cache_init() -> None:
    torch.manual_seed(13)
    model = _UncompiledHistoryLinearModel().eval()
    tok = torch.randint(0, 32, (16,))
    prog = planning.synthesize_forward(model, tok, max_length=64, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out0 = prog.append(tok[:8], allow_unverified_numerics=True)
    step_outs = [prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(8, 16)]
    out = torch.cat([out0, *step_outs], dim=0)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_deep_graph_history_signature_no_recursion_error() -> None:
    torch.manual_seed(14)
    model = _DeepNonLeafHistoryModel(depth=350).eval()
    tok = torch.randint(0, 32, (12,))
    prog = planning.synthesize_forward(model, tok, max_length=32, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out = prog.append(tok, allow_unverified_numerics=True)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)


def test_scaled_cumsum_affine_scan_no_underflow() -> None:
    torch.manual_seed(15)
    model = _ScaledOscillatoryScanModel().eval()
    prog = planning.synthesize_forward(model, torch.arange(16) % 32, max_length=700, derived_only=True)
    rec_modes = [getattr(s, '_affine_mode', None) for k, _, s, _ in prog.schedule if k == 'recurrence']
    cumprod_left = [n.name for k, n, _, _ in prog.schedule if k == 'scan' and 'cumprod' in str(n.target)]
    assert rec_modes == ['elementwise', 'elementwise', 'elementwise']
    assert not cumprod_left

    tok64 = torch.randint(0, 32, (64,))
    with torch.no_grad():
        ref64 = model(tok64)
    out64 = prog.append(tok64, allow_unverified_numerics=True)
    assert torch.allclose(out64, ref64, atol=1e-5, rtol=1e-5)

    tok600 = torch.randint(0, 32, (600,))
    prog.reset()
    out_chunk = prog.append(tok600, allow_unverified_numerics=True)
    assert bool(torch.isfinite(out_chunk).all())
    prog2 = prog.clone()
    prog2.reset()
    prog2.append(tok600[:592], allow_unverified_numerics=True)
    tail = torch.cat([prog2.append(tok600[i:i + 1], allow_unverified_numerics=True) for i in range(592, 600)], dim=0)
    assert torch.allclose(tail, out_chunk[-8:], atol=1e-5, rtol=1e-5)


class _AttnAndChainedScanConvModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.c1 = nn.Conv1d(dim, dim, kernel_size=3, padding=2, groups=dim)
        self.r1 = nn.Linear(dim, dim)
        self.u1 = nn.Linear(dim, dim)
        self.c2 = nn.Conv1d(dim, dim, kernel_size=3, padding=4, dilation=2, groups=dim)
        self.r2 = nn.Linear(dim, dim)
        self.u2 = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        t_len = x.shape[0]
        idx = torch.arange(t_len, device=x.device)
        sc = (self.q(x) @ self.k(x).T) * (x.shape[-1] ** -0.5)
        sc = sc.masked_fill(idx[:, None] < idx[None, :], float('-inf'))
        x = x + torch.softmax(sc, dim=-1) @ self.v(x)
        c1 = self.c1(x.transpose(0, 1).unsqueeze(0))[..., :t_len].squeeze(0).transpose(0, 1)
        r1 = 0.85 + 0.1 * torch.sigmoid(self.r1(c1))
        p1 = torch.cumprod(r1, dim=0)
        x = x + p1 * torch.cumsum(self.u1(c1) / p1, dim=0)
        c2 = self.c2(x.transpose(0, 1).unsqueeze(0))[..., :t_len].squeeze(0).transpose(0, 1)
        r2 = 0.85 + 0.1 * torch.sigmoid(self.r2(c2))
        p2 = torch.cumprod(r2, dim=0)
        return self.head(x + p2 * torch.cumsum(self.u2(c2) / p2, dim=0))


class _UnifiedTriangularScanModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, rank: int = 2, rhs_dim: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.q = nn.Linear(dim, rank, bias=False)
        self.k = nn.Linear(dim, rank, bias=False)
        self.a = nn.Linear(dim, 1, bias=False)
        self.b = nn.Linear(dim, 1, bias=False)
        self.rhs = nn.Linear(dim, rhs_dim, bias=False)
        self.out_tri = nn.Linear(rhs_dim, dim, bias=False)
        self.r = nn.Linear(dim, dim)
        self.u = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        t_len = x.shape[0]
        q = self.q(x).to(torch.float64)
        k = self.k(x).to(torch.float64)
        a = 4.0 * torch.tanh(self.a(x).to(torch.float64))
        b = 4.0 * torch.tanh(self.b(x).to(torch.float64))
        rhs = self.rhs(x).to(torch.float64)
        kern = torch.exp((a - b.T) * 0.15) * (q @ k.T) * 0.03
        mat = torch.eye(t_len, dtype=torch.float64, device=x.device) + torch.tril(kern, diagonal=-1)
        y_tri = torch.linalg.solve_triangular(mat, rhs, upper=False)
        r = 0.85 + 0.1 * torch.sigmoid(self.r(x).float())
        p = torch.cumprod(r, dim=0)
        s = (p * torch.cumsum(self.u(x).float() / p, dim=0)).to(x.dtype)
        return self.head(x + self.out_tri(y_tri.to(x.dtype)) + s)


def test_conv_downstream_of_history_and_scan_op() -> None:
    torch.manual_seed(16)
    model = _AttnAndChainedScanConvModel().eval()
    tok = torch.randint(0, 32, (24,))
    prog = planning.synthesize_forward(model, tok[:16], max_length=64, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out0 = prog.append(tok[:10], allow_unverified_numerics=True)
    tail = torch.cat([prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(10, 24)], dim=0)
    assert torch.allclose(torch.cat([out0, tail], dim=0), ref, atol=1e-5, rtol=1e-5)


def test_unified_singleton_and_frontier_retention_bytes() -> None:
    torch.manual_seed(17)
    model = _UnifiedTriangularScanModel().eval()
    tok = torch.randint(0, 32, (28,))
    prog = planning.synthesize_forward(model, tok[:16], max_length=64, derived_only=True)
    assert prog._unified and prog._needs_singleton_step
    with torch.no_grad():
        ref = model(tok)
    out_full = prog.append(tok, allow_unverified_numerics=True)
    assert torch.allclose(out_full, ref, atol=1e-5, rtol=1e-5)

    ret = prog.retention(32)
    actual_bytes = sum(t.numel() * t.element_size() for t in prog.retained_tensors())
    solve_items = [it for it in ret['items'] if 'solve_triangular' in it['item']]
    assert len(solve_items) == 1
    assert solve_items[0]['retained_bytes'] == (2 * 4 + 1) * 8
    assert ret['retained_bytes'] == actual_bytes


class _NonLeadingRelBiasAttnModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 24, heads: int = 4, buckets: int = 12) -> None:
        super().__init__()
        self.heads, self.hdim, self.buckets = heads, dim // heads, buckets
        self.emb = nn.Embedding(vocab, dim)
        self.pq = nn.Linear(dim, dim, bias=False)
        self.pk = nn.Linear(dim, dim, bias=False)
        self.pv = nn.Linear(dim, dim, bias=False)
        self.rel = nn.Parameter(torch.randn(heads, buckets) * 0.2)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        t_len = x.shape[0]
        q = self.pq(x).view(t_len, self.heads, self.hdim).transpose(0, 1)
        k = self.pk(x).view(t_len, self.heads, self.hdim).transpose(0, 1)
        v = self.pv(x).view(t_len, self.heads, self.hdim).transpose(0, 1)
        idx = torch.arange(t_len, device=x.device)
        diff = idx[:, None] - idx[None, :]
        mask = (diff >= 0) & (diff < 16)
        bias = self.rel[:, diff.clamp(0, self.buckets - 1)]
        sc = (q @ k.transpose(-2, -1)) * (self.hdim ** -0.5) + bias
        y = (torch.softmax(sc.masked_fill(~mask, float('-inf')), dim=-1) @ v).transpose(0, 1).reshape(t_len, self.heads * self.hdim)
        return self.head(x + 0.3 * y)


class _LogSpaceScaledScanModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pg = nn.Linear(dim, dim)
        self.pu = nn.Linear(dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        g = -0.4 - 0.25 * torch.sigmoid(self.pg(x).float())
        c = torch.cumsum(g, dim=0)
        y = torch.exp(c) * torch.cumsum(self.pu(x).float() * torch.exp(-c), dim=0)
        return self.head(x + 0.3 * y.to(x.dtype))


class _GroupedDilatedConvModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, mid: int = 24, groups: int = 4) -> None:
        super().__init__()
        self.groups = groups
        self.emb = nn.Embedding(vocab, dim)
        self.w = nn.Parameter(torch.randn(mid, dim // groups, 4) * 0.2)
        self.b = nn.Parameter(torch.randn(mid) * 0.05)
        self.c_full = nn.Conv1d(mid, dim, kernel_size=3, padding=4, dilation=2, groups=1)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        t_len = x.shape[0]
        xp = F.pad(x.transpose(0, 1).unsqueeze(0), (6, 0))
        h = F.silu(F.conv1d(xp, self.w, self.b, dilation=2, groups=self.groups))
        y = self.c_full(h)[..., :t_len].squeeze(0).transpose(0, 1)
        return self.head(x + 0.3 * y)


class _AssociativePrefixAndMultiOutLoopModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16, state_dim: int = 8) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.emb = nn.Embedding(vocab, dim)
        self.p0 = nn.Linear(dim, dim)
        self.pg = nn.Linear(dim, state_dim)
        self.pu = nn.Linear(dim, state_dim, bias=False)
        self.po = nn.Linear(2 * state_dim, dim, bias=False)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        t_len = x.shape[0]
        u = self.p0(x) * 0.4
        mx = torch.cummax(u, dim=0).values
        mn = torch.cummin(u, dim=0).values
        lse = torch.logcumsumexp(u, dim=0)
        x = x + 0.2 * torch.tanh(mx - mn) + 0.2 * torch.tanh(lse)
        g = 0.7 + 0.2 * torch.sigmoid(self.pg(x))
        v = 0.3 * torch.tanh(self.pu(x))
        h1 = torch.zeros(self.state_dim, dtype=x.dtype, device=x.device)
        h2 = torch.zeros(self.state_dim, dtype=x.dtype, device=x.device)
        y1s, y2s = [], []
        for i in range(t_len):
            h1 = g[i] * h1 + (1.0 - g[i]) * v[i]
            h2 = 0.8 * h2 + 0.2 * torch.tanh(h1)
            y1s.append(h1)
            y2s.append(h2)
        y = torch.cat([torch.stack(y1s, dim=0), torch.stack(y2s, dim=0)], dim=-1)
        return self.head(x + 0.3 * self.po(y))


class _ShiftedHeadAssociativeScanModel(nn.Module):
    def __init__(self, vocab: int = 32, dim: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.b0 = nn.Parameter(torch.randn(2, dim) * 0.4)
        self.p0 = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        u = torch.cat([self.b0, self.p0(x) * 0.3], dim=0)
        s = torch.cumsum(u, dim=0)[2:]
        lse = torch.logcumsumexp(u, dim=0)[2:]
        mx = torch.cummax(u, dim=0).values[2:]
        return self.head(x + 0.2 * torch.tanh(s) + 0.2 * torch.tanh(lse) + 0.2 * torch.tanh(mx))


def test_non_leading_history_table_index() -> None:
    torch.manual_seed(18)
    model = _NonLeadingRelBiasAttnModel().eval()
    tok = torch.randint(0, 32, (32,))
    prog = planning.synthesize_forward(model, tok[:16], max_length=64, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out0 = prog.append(tok[:12], allow_unverified_numerics=True)
    tail = torch.cat([prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(12, 32)], dim=0)
    assert torch.allclose(torch.cat([out0, tail], dim=0), ref, atol=1e-5, rtol=1e-5)


def test_log_space_scaled_scan_no_underflow() -> None:
    torch.manual_seed(19)
    model = _LogSpaceScaledScanModel().eval()
    prog = planning.synthesize_forward(model, torch.arange(16) % 32, max_length=700, derived_only=True)
    rec_modes = [getattr(s, '_affine_mode', None) for k, _, s, _ in prog.schedule if k == 'recurrence']
    assert rec_modes == ['elementwise']
    tok64 = torch.randint(0, 32, (64,))
    with torch.no_grad():
        ref64 = model(tok64)
    assert torch.allclose(prog.append(tok64, allow_unverified_numerics=True), ref64, atol=1e-5, rtol=1e-5)
    tok600 = torch.randint(0, 32, (600,))
    prog.reset()
    out600 = prog.append(tok600, allow_unverified_numerics=True)
    assert bool(torch.isfinite(out600).all())
    p2 = prog.clone()
    p2.reset()
    p2.append(tok600[:592], allow_unverified_numerics=True)
    tail = torch.cat([p2.append(tok600[i:i + 1], allow_unverified_numerics=True) for i in range(592, 600)], dim=0)
    assert torch.allclose(tail, out600[-8:], atol=1e-5, rtol=1e-5)


def test_grouped_and_full_causal_conv1d_with_batching() -> None:
    torch.manual_seed(20)
    model = _GroupedDilatedConvModel().eval()
    tok = torch.randint(0, 32, (40,))
    prog = planning.synthesize_forward(model, tok[:16], max_length=128, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out = torch.cat([
        prog.append(tok[:10], allow_unverified_numerics=True),
        prog.append(tok[10:28], allow_unverified_numerics=True),
        *[prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(28, 40)],
    ], dim=0)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    prompts = [tok[:14].tolist(), tok[8:26].tolist()]
    ref_gen = [_greedy_seq(prog, pr, 5) for pr in prompts]
    eng = NativeBatchEngine(prog, head=lambda h: h, max_batch_size=4, max_seq_len=128, use_cudagraph=False, buckets=(1, 2))
    assert eng.generate(prompts, max_new_tokens=5, eos_ids=(), allow_unverified_numerics=True) == ref_gen


def test_associative_prefix_scans_and_multi_output_loop() -> None:
    torch.manual_seed(21)
    model = _AssociativePrefixAndMultiOutLoopModel().eval()
    tok = torch.randint(0, 32, (40,))
    prog = planning.synthesize_forward(model, tok[:16], max_length=128, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out = torch.cat([
        prog.append(tok[:12], allow_unverified_numerics=True),
        prog.append(tok[12:30], allow_unverified_numerics=True),
        *[prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(30, 40)],
    ], dim=0)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5)
    prompts = [tok[:12].tolist(), tok[6:22].tolist()]
    ref_gen = [_greedy_seq(prog, pr, 5) for pr in prompts]
    eng = NativeBatchEngine(prog, head=lambda h: h, max_batch_size=4, max_seq_len=128, use_cudagraph=False, buckets=(1, 2))
    assert eng.generate(prompts, max_new_tokens=5, eos_ids=(), allow_unverified_numerics=True) == ref_gen


def test_shifted_head_associative_scan_chunked_prefill() -> None:
    torch.manual_seed(22)
    model = _ShiftedHeadAssociativeScanModel().eval()
    tok = torch.randint(0, 32, (40,))
    prog = planning.synthesize_forward(model, tok[:16], max_length=64, derived_only=True)
    with torch.no_grad():
        ref = model(tok)
    out_chunk = torch.cat([
        prog.append(tok[:12], allow_unverified_numerics=True),
        prog.append(tok[12:30], allow_unverified_numerics=True),
        *[prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(30, 40)],
    ], dim=0)
    assert torch.allclose(out_chunk, ref, atol=1e-5, rtol=1e-5)
    prog.reset()
    out_step = torch.cat([prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(40)], dim=0)
    assert torch.allclose(out_step, ref, atol=1e-5, rtol=1e-5)


class _MixedPositionAndPreludeScanModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(32, 16)
        self.head_pad = nn.Parameter(torch.randn(2, 16) * 0.25)
        self.p0 = nn.Linear(16, 16)
        self.out = nn.Linear(16, 16, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.emb(tokens)
        t = x.shape[0]
        pos = torch.arange(t, device=x.device, dtype=torch.float32).unsqueeze(-1)
        x = x + 0.1 * torch.cos(torch.log1p(pos) * 0.7)
        u = torch.cat([self.head_pad, self.p0(x) * 0.25], dim=0)
        s = torch.cumsum(u, dim=0)[2:]
        return self.out(x + 0.3 * torch.tanh(s))


def test_position_node_uses_local_prelude_not_program_prelude() -> None:
    torch.manual_seed(23)
    model = _MixedPositionAndPreludeScanModel().eval()
    tok = torch.randint(0, 32, (40,))
    prog = planning.synthesize_forward(model, tok[:16], max_length=64, derived_only=True)
    assert prog.prelude == 2
    with torch.no_grad():
        ref = model(tok)
    out_bulk = prog.append(tok, allow_unverified_numerics=True)
    assert torch.allclose(out_bulk, ref, atol=1e-5, rtol=1e-5)
    prog.reset()
    out_chunk = torch.cat([
        prog.append(tok[:11], allow_unverified_numerics=True),
        prog.append(tok[11:27], allow_unverified_numerics=True),
        *[prog.append(tok[i:i + 1], allow_unverified_numerics=True) for i in range(27, 40)],
    ], dim=0)
    assert torch.allclose(out_chunk, ref, atol=1e-5, rtol=1e-5)


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
