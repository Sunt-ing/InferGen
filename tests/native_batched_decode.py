"""Regression checks for generalized static decode (derived KV, subpositions, static window) and NativeBatchEngine."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from infergen.compiler.program.fusions import _peephole_fusions  # noqa: E402
from infergen.planning import synthesize_forward  # noqa: E402
from infergen.runtime.batch import NativeBatchEngine  # noqa: E402


class Subpos2ValueResidModel(nn.Module):
    """Paired subpositions=2 windowed attention with trailing permute/reshape and additive value residual."""

    def __init__(self, vocab=64, d=48, heads=6, win=16):
        super().__init__()
        self.d, self.heads, self.hd, self.win = d, heads, d // heads, win
        self.embed = nn.Embedding(vocab, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.vres = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tokens):
        T = tokens.shape[0]
        x = self.embed(tokens).unsqueeze(0)  # (1, T, d)
        q, k, v = self.qkv(x).view(1, T, 3, self.heads, self.hd).unbind(2)
        vr = self.vres(x)
        h2 = self.heads // 2
        q2 = q.reshape(1, 2 * T, h2, self.hd).transpose(1, 2)
        k2 = k.reshape(1, 2 * T, h2, self.hd).transpose(1, 2)
        v2 = (v.reshape(1, 2 * T, h2, self.hd) + vr.reshape(1, 2 * T, h2, self.hd)).transpose(1, 2)
        ar = torch.arange(2 * T, device=tokens.device)
        m = (ar[:, None] >= ar[None, :]) & ((ar[:, None] - ar[None, :]) <= self.win)
        scores = torch.matmul(q2, k2.transpose(-2, -1)) * (self.hd ** -0.5)
        probs = torch.softmax(scores.masked_fill(~m, float('-inf')), dim=-1)
        y = torch.matmul(probs, v2).transpose(1, 2).contiguous().reshape(1, T, self.d)
        return self.out(y).squeeze(0)


class Shift1KeyModel(nn.Module):
    """Causal attention whose keys concatenate current half with lag-1 shifted half."""

    def __init__(self, vocab=64, d=48, heads=3, win=24):
        super().__init__()
        self.d, self.heads, self.hd, self.win = d, heads, d // heads, win
        self.embed = nn.Embedding(vocab, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tokens):
        T = tokens.shape[0]
        x = self.embed(tokens).unsqueeze(0)
        q, k, v = self.qkv(x).view(1, T, 3, self.heads, self.hd).unbind(2)
        half = self.hd // 2
        k_shift = torch.cat((k[:, :1, :, half:], k[:, :-1, :, half:]), dim=1)
        k_mix = torch.cat((k[:, :, :, :half], k_shift), dim=-1)
        q_t = q.transpose(1, 2).reshape(self.heads, T, self.hd)
        k_t = k_mix.transpose(1, 2).reshape(self.heads, T, self.hd)
        v_t = v.transpose(1, 2).reshape(self.heads, T, self.hd)
        ar = torch.arange(T, device=tokens.device)
        m = (ar[:, None] >= ar[None, :]) & ((ar[:, None] - ar[None, :]) <= self.win)
        sc = torch.bmm(q_t, k_t.transpose(-2, -1)) * (self.hd ** -0.5)
        probs = torch.softmax(sc.masked_fill(~m, float('-inf')), dim=-1)
        y = torch.bmm(probs, v_t).transpose(0, 1).reshape(T, self.d)
        return self.out(y)


class HeadMixWindowModel(nn.Module):
    """Non-SDPA bounded-window head-mixed attention with lag-1 shifted keys (static_window)."""

    def __init__(self, vocab=64, d=48, heads=3, win=16):
        super().__init__()
        self.d, self.heads, self.hd, self.win = d, heads, d // heads, win
        self.embed = nn.Embedding(vocab, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.w1 = nn.Linear(d, heads, bias=False)
        self.w2 = nn.Linear(d, heads, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tokens):
        T = tokens.shape[0]
        x = self.embed(tokens).unsqueeze(0)
        q, k, v = self.qkv(x).view(1, T, 3, self.heads, self.hd).unbind(2)
        half = self.hd // 2
        k_shift = torch.cat((k[:, :1, :, half:], k[:, :-1, :, half:]), dim=1)
        k_mix = torch.cat((k[:, :, :, :half], k_shift), dim=-1)
        q_t = q.squeeze(0).transpose(0, 1)      # (H, T, hd)
        k_t = k_mix.squeeze(0).transpose(0, 1)  # (H, T, hd)
        v_t = v.squeeze(0).transpose(0, 1)      # (H, T, hd)
        ar = torch.arange(T, device=tokens.device)
        m = (ar[:, None] - ar[None, :] >= 0) & (ar[:, None] - ar[None, :] < self.win)
        sc = torch.bmm(q_t, k_t.transpose(-2, -1)) * (self.hd ** -0.5)
        probs = torch.softmax(sc.masked_fill(~m, float('-inf')), dim=-1)  # (H, T, T)
        a1 = self.w1(x).squeeze(0).unsqueeze(1)                           # (T, 1, H)
        a2 = self.w2(x).squeeze(0).unsqueeze(2).unsqueeze(3)              # (T, H, 1, 1)
        mixed = torch.bmm(a1, probs.permute(1, 0, 2))                     # (T, 1, T)
        weights = (a2 * mixed.unsqueeze(1)).permute(1, 0, 3, 2).reshape(self.heads, T, T)
        y = torch.bmm(weights, v_t).transpose(0, 1).reshape(T, self.d)
        return self.out(y)


class HybridConvSlidingGQAModel(nn.Module):
    """ShortConv ring + Sliding Window + GQA + SwiGLU."""

    def __init__(self, vocab=64, d=48, hq=4, hkv=2, win=10):
        super().__init__()
        self.hq, self.hkv, self.hd, self.win = hq, hkv, d // hq, win
        self.embed = nn.Embedding(vocab, d)
        self.conv = nn.Conv1d(d, d, kernel_size=3, groups=d, bias=True)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, hkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, hkv * self.hd, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.g_proj = nn.Linear(d, d * 2, bias=False)
        self.u_proj = nn.Linear(d, d * 2, bias=False)
        self.d_proj = nn.Linear(d * 2, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tokens):
        T = tokens.shape[0]
        x = self.embed(tokens).unsqueeze(0)
        x = x + self.conv(F.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2)
        q = self.q_proj(x).view(1, T, self.hq, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(1, T, self.hkv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(1, T, self.hkv, self.hd).transpose(1, 2)
        ke = k.unsqueeze(2).expand(1, self.hkv, self.hq // self.hkv, T, self.hd).reshape(1, self.hq, T, self.hd)
        ve = v.unsqueeze(2).expand(1, self.hkv, self.hq // self.hkv, T, self.hd).reshape(1, self.hq, T, self.hd)
        ar = torch.arange(T, device=tokens.device)
        m = (ar[:, None] >= ar[None, :]) & ((ar[:, None] - ar[None, :]) < self.win)
        sc = torch.matmul(q, ke.transpose(-2, -1)) * (self.hd ** -0.5)
        out = torch.matmul(torch.softmax(sc.masked_fill(~m, float('-inf')), dim=-1), ve)
        x = x + self.o_proj(out.transpose(1, 2).reshape(1, T, -1))
        x = x + self.d_proj(F.silu(self.g_proj(x)) * self.u_proj(x))
        return x.squeeze(0)


class BoundRoPETokenShiftModel(nn.Module):
    """Precomputed source_bound RoPE table + token-shift ring + attention."""

    def __init__(self, vocab=64, d=48, heads=4, max_pos=128):
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.embed = nn.Embedding(vocab, d)
        self.register_buffer('cos_tbl', torch.randn(max_pos, self.hd) * 0.5 + 1.0)
        self.register_buffer('sin_tbl', torch.randn(max_pos, self.hd) * 0.5)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tokens):
        T = tokens.shape[0]
        x = self.embed(tokens)
        prev = F.pad(x[:-1], (0, 0, 1, 0))
        x = (x + 0.25 * prev).unsqueeze(0)
        q, k, v = self.qkv(x).view(1, T, 3, self.heads, self.hd).unbind(2)
        c = self.cos_tbl[:T].view(1, T, 1, self.hd)
        s = self.sin_tbl[:T].view(1, T, 1, self.hd)
        q = q * c + q.flip(-1) * s
        k = k * c + k.flip(-1) * s
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ar = torch.arange(T, device=tokens.device)
        m = ar[:, None] >= ar[None, :]
        sc = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
        y = torch.matmul(torch.softmax(sc.masked_fill(~m, float('-inf')), dim=-1), v)
        return self.out(y.transpose(1, 2).reshape(1, T, self.d)).squeeze(0)


class ScanAttentionHybridModel(nn.Module):
    """Cumulative scan state + causal attention hybrid."""

    def __init__(self, vocab=64, d=48, heads=4):
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.embed = nn.Embedding(vocab, d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, tokens):
        T = tokens.shape[0]
        x = self.embed(tokens)
        x = x + 0.05 * torch.cumsum(x, dim=0)
        q, k, v = self.qkv(x.unsqueeze(0)).view(1, T, 3, self.heads, self.hd).unbind(2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        ar = torch.arange(T, device=tokens.device)
        m = ar[:, None] >= ar[None, :]
        sc = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5)
        y = torch.matmul(torch.softmax(sc.masked_fill(~m, float('-inf')), dim=-1), v)
        return self.out(y.transpose(1, 2).reshape(1, T, self.d)).squeeze(0)


def _check_batched_parity(model, *, expected_spec_kind=None, max_err=1e-4):
    torch.manual_seed(17)
    m = model.eval()
    p = synthesize_forward(m, torch.randint(0, 64, (8,)), max_length=128)
    if expected_spec_kind is not None:
        h_specs = [
            getattr(sub, '_static_decode_spec', (None,))[0]
            for kind, _n, sub, _d in p.schedule if kind == 'history'
        ]
        assert expected_spec_kind in h_specs, f'Expected {expected_spec_kind} in {h_specs}'
    eng = NativeBatchEngine(p, head=None, max_batch_size=3, max_seq_len=64, buckets=[1, 2, 3], use_cudagraph=False)
    assert not eng._has_exotic_history, 'Expected static-shape batched history (no exotic fallback)'
    prompts = [torch.randint(0, 64, (5,)), torch.randint(0, 64, (11,)), torch.randint(0, 64, (7,))]
    decs = [torch.randint(0, 64, (6,)) for _ in range(3)]
    with torch.no_grad():
        refs = [m(torch.cat([pr, dc])) for pr, dc in zip(prompts, decs)]
        last_hs, lens = eng.prefill_slots(prompts, [0, 1, 2])
        got_h = [[last_hs[s:s + 1]] for s in range(3)]
        positions = list(lens)
        for step in range(6):
            toks = torch.tensor([int(decs[s][step]) for s in range(3)], dtype=torch.long)
            hb = eng.step_slots(toks, [0, 1, 2], positions)
            for s in range(3):
                got_h[s].append(hb[s:s + 1])
                positions[s] += 1
        err = max(
            float((torch.cat(got_h[s], dim=0) - refs[s][len(prompts[s]) - 1:]).abs().max())
            for s in range(3)
        )
    assert err <= max_err, f'max_abs={err:.3e} > {max_err:.3e}'
    return {'max_abs': err}


def _check_continuous_batch():
    torch.manual_seed(23)
    m = HybridConvSlidingGQAModel().eval()
    p = synthesize_forward(m, torch.randint(0, 64, (8,)), max_length=128)
    eng = NativeBatchEngine(p, m.head, max_batch_size=4, max_seq_len=64, buckets=[1, 2, 4], use_cudagraph=False)
    assert not eng._has_exotic_history, 'Expected static-shape batched history (no exotic fallback)'
    prompts = [torch.randint(0, 64, (n,)) for n in (4, 9, 13, 3, 10, 6)]
    with torch.no_grad():
        got_all = eng.generate(prompts, max_new_tokens=9, allow_unverified_numerics=True)
        for i, (pr, got) in enumerate(zip(prompts, got_all)):
            seq = pr.clone()
            exp = []
            for _ in range(9):
                nt = int(m.head(m(seq)[-1:]).argmax(-1).item())
                exp.append(nt)
                seq = torch.cat([seq, torch.tensor([nt])])
            assert got == exp, f'req {i}: got={got} exp={exp}'
    return {'requests': len(prompts), 'exact_match': True}


class ResidualRmsRopeSwiGLUModel(nn.Module):
    """Residual + RMSNorm + half-split RoPE + GQA + SwiGLU block (triggers add_rms_norm, rope_half, swiglu)."""

    def __init__(self, vocab=64, d=48, hq=4, hkv=2, max_pos=128):
        super().__init__()
        self.d, self.hq, self.hkv, self.hd = d, hq, hkv, d // hq
        self.embed = nn.Embedding(vocab, d)
        self.w_n1 = nn.Parameter(torch.ones(d))
        self.w_n2 = nn.Parameter(torch.ones(d))
        self.w_nf = nn.Parameter(torch.ones(d))
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, hkv * self.hd, bias=False)
        self.v_proj = nn.Linear(d, hkv * self.hd, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.g_proj = nn.Linear(d, d * 2, bias=False)
        self.u_proj = nn.Linear(d, d * 2, bias=False)
        self.d_proj = nn.Linear(d * 2, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)
        pos = torch.arange(max_pos, dtype=torch.float32)[:, None]
        inv = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2, dtype=torch.float32) / self.hd))
        ang = torch.cat((pos * inv, pos * inv), dim=-1)
        self.register_buffer('cos_buf', torch.cos(ang))
        self.register_buffer('sin_buf', torch.sin(ang))

    @staticmethod
    def _rms(x, w, eps=1e-6):
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w

    @staticmethod
    def _rope(x, cos, sin):
        h = x.shape[-1] // 2
        rot = torch.cat((-x[..., h:], x[..., :h]), dim=-1)
        return (x * cos) + (rot * sin)

    def forward(self, tokens):
        T = tokens.shape[0]
        x = self.embed(tokens).unsqueeze(0)
        h = self._rms(x, self.w_n1)
        q = self.q_proj(h).view(1, T, self.hq, self.hd).transpose(1, 2)
        k = self.k_proj(h).view(1, T, self.hkv, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(1, T, self.hkv, self.hd).transpose(1, 2)
        c = self.cos_buf[:T].view(1, 1, T, self.hd)
        s = self.sin_buf[:T].view(1, 1, T, self.hd)
        q = self._rope(q, c, s)
        k = self._rope(k, c, s)
        ke = k.unsqueeze(2).expand(1, self.hkv, self.hq // self.hkv, T, self.hd).reshape(1, self.hq, T, self.hd)
        ve = v.unsqueeze(2).expand(1, self.hkv, self.hq // self.hkv, T, self.hd).reshape(1, self.hq, T, self.hd)
        ar = torch.arange(T, device=tokens.device)
        m = ar[:, None] >= ar[None, :]
        sc = torch.matmul(q, ke.transpose(-2, -1)) * (self.hd ** -0.5)
        out = torch.matmul(torch.softmax(sc.masked_fill(~m, float('-inf')), dim=-1), ve)
        x = x + self.o_proj(out.transpose(1, 2).reshape(1, T, -1))
        h2 = self._rms(x, self.w_n2)
        x = x + self.d_proj(F.silu(self.g_proj(h2)) * self.u_proj(h2))
        return self._rms(x, self.w_nf).squeeze(0)


class _OpaqueRenamedNet(nn.Module):
    """Anonymous-rename counterpart verifying IR-only fusion without class/attr name dependence."""

    def __init__(self, src: ResidualRmsRopeSwiGLUModel):
        super().__init__()
        self.a0, self.a1, self.a2, self.a3 = src.d, src.hq, src.hkv, src.hd
        self.m_e = src.embed
        self.p_1, self.p_2, self.p_3 = src.w_n1, src.w_n2, src.w_nf
        self.l_a, self.l_b, self.l_c, self.l_d = src.q_proj, src.k_proj, src.v_proj, src.o_proj
        self.l_e, self.l_f, self.l_g = src.g_proj, src.u_proj, src.d_proj
        self.l_h = src.head
        self.register_buffer('t_x', src.cos_buf)
        self.register_buffer('t_y', src.sin_buf)

    def forward(self, z):
        n = z.shape[0]
        u = self.m_e(z).unsqueeze(0)
        r = u * torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + 1e-6) * self.p_1
        f1 = self.l_a(r).view(1, n, self.a1, self.a3).transpose(1, 2)
        f2 = self.l_b(r).view(1, n, self.a2, self.a3).transpose(1, 2)
        f3 = self.l_c(r).view(1, n, self.a2, self.a3).transpose(1, 2)
        c = self.t_x[:n].view(1, 1, n, self.a3)
        s = self.t_y[:n].view(1, 1, n, self.a3)
        hh = self.a3 // 2
        f1 = (f1 * c) + (torch.cat((-f1[..., hh:], f1[..., :hh]), dim=-1) * s)
        f2 = (f2 * c) + (torch.cat((-f2[..., hh:], f2[..., :hh]), dim=-1) * s)
        e2 = f2.unsqueeze(2).expand(1, self.a2, self.a1 // self.a2, n, self.a3).reshape(1, self.a1, n, self.a3)
        e3 = f3.unsqueeze(2).expand(1, self.a2, self.a1 // self.a2, n, self.a3).reshape(1, self.a1, n, self.a3)
        idx = torch.arange(n, device=z.device)
        msk = idx[:, None] >= idx[None, :]
        sc = torch.matmul(f1, e2.transpose(-2, -1)) * (self.a3 ** -0.5)
        y = torch.matmul(torch.softmax(sc.masked_fill(~msk, float('-inf')), dim=-1), e3)
        u = u + self.l_d(y.transpose(1, 2).reshape(1, n, -1))
        r2 = u * torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + 1e-6) * self.p_2
        u = u + self.l_g(F.silu(self.l_e(r2)) * self.l_f(r2))
        return (u * torch.rsqrt((u * u).mean(dim=-1, keepdim=True) + 1e-6) * self.p_3).squeeze(0)


def _check_peephole_and_anonymous_rename():
    torch.manual_seed(31)
    m = ResidualRmsRopeSwiGLUModel().eval()
    anon = _OpaqueRenamedNet(m).eval()
    ex = torch.randint(0, 64, (8,))
    p1 = synthesize_forward(m, ex, max_length=128)
    p2 = synthesize_forward(anon, ex, max_length=128)
    for tag, prog in (('orig', p1), ('anon', p2)):
        _skip, fused = _peephole_fusions(prog)
        kinds = {v[0] for v in fused.values()}
        assert 'add_rms_norm' in kinds, f'{tag}: expected add_rms_norm in {kinds}'
        assert 'rope_half' in kinds, f'{tag}: expected rope_half in {kinds}'
        assert 'swiglu' in kinds, f'{tag}: expected swiglu in {kinds}'
    prompts = [torch.randint(0, 64, (n,)) for n in (5, 11, 7, 13)]
    eng1 = NativeBatchEngine(p1, m.head, max_batch_size=4, max_seq_len=64, buckets=[1, 2, 4], use_cudagraph=False)
    eng2 = NativeBatchEngine(p2, anon.l_h, max_batch_size=4, max_seq_len=64, buckets=[1, 2, 4], use_cudagraph=False)
    with torch.no_grad():
        g1 = eng1.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        g2 = eng2.generate(prompts, max_new_tokens=8, allow_unverified_numerics=True)
        assert g1 == g2, f'orig vs anon mismatch: {g1} != {g2}'
        for i, (pr, got) in enumerate(zip(prompts, g1)):
            seq = pr.clone()
            exp = []
            for _ in range(8):
                nt = int(m.head(m(seq)[-1:]).argmax(-1).item())
                exp.append(nt)
                seq = torch.cat([seq, torch.tensor([nt])])
            assert got == exp, f'req {i}: got={got} exp={exp}'
    return {'orig_anon_match': True, 'fusions': ['add_rms_norm', 'rope_half', 'swiglu']}


def _check_paged_kv_and_preemption():
    import infergen.runtime.batch.engine as eng_mod
    from infergen.runtime.batch.gpu_stepper import _BatchGenerateSession
    from infergen.runtime.batch.packed_control import load_rust_runtime
    from infergen.runtime.batch.rust_runtime import RustGenerateSession

    torch.manual_seed(41)
    m = ResidualRmsRopeSwiGLUModel().eval()
    p = synthesize_forward(m, torch.randint(0, 64, (8,)), max_length=128)
    prompts = [torch.randint(0, 64, (n,)) for n in (5, 19, 33, 12, 24, 9)]
    with torch.no_grad():
        expected = []
        for pr in prompts:
            seq, exp = pr.clone(), []
            for _ in range(20):
                nt = int(m.head(m(seq)[-1:]).argmax(-1).item())
                exp.append(nt)
                seq = torch.cat([seq, torch.tensor([nt])])
            expected.append(exp)

        orig_plan_kv = eng_mod.plan_kv_pools
        schedulers = ['python', 'rust'] if load_rust_runtime() is not None else ['python']
        preempt_counts = {}
        for sched_name in schedulers:
            eng_full = NativeBatchEngine(
                p, m.head, max_batch_size=4, max_seq_len=96, buckets=[1, 2, 4],
                use_cudagraph=False, kv_layout='paged', block_size=16, scheduler=sched_name,
            )
            assert eng_full._use_paged and eng_full._pager is not None
            assert all(km == 'paged' for km in eng_full._kv_modes)
            got_all = eng_full.generate(prompts, max_new_tokens=20, allow_unverified_numerics=True)
            assert got_all == expected, f'{sched_name} full-pool mismatch'

            def _tight_plan(*args, **kwargs):
                res = orig_plan_kv(*args, **kwargs)
                res['num_blocks'] = 8
                return res

            eng_mod.plan_kv_pools = _tight_plan
            try:
                eng_tight = NativeBatchEngine(
                    p, m.head, max_batch_size=4, max_seq_len=96, buckets=[1, 2, 4],
                    use_cudagraph=False, kv_layout='paged', block_size=16, scheduler=sched_name,
                )
            finally:
                eng_mod.plan_kv_pools = orig_plan_kv
            assert eng_tight._pager.num_free == 8, f'expected 8 free blocks, got {eng_tight._pager.num_free}'
            count = 0
            sess_cls = RustGenerateSession if sched_name == 'rust' else _BatchGenerateSession
            orig_preempt = sess_cls._preempt_one
            def _count_preempt(self):
                nonlocal count
                count += 1
                return orig_preempt(self)
            sess_cls._preempt_one = _count_preempt
            try:
                got_preempt = eng_tight.generate(prompts, max_new_tokens=20, allow_unverified_numerics=True)
            finally:
                sess_cls._preempt_one = orig_preempt
            assert count >= 1, f'{sched_name}: expected >=1 real preemption under 8-block cap, got {count}'
            assert got_preempt == expected, f'{sched_name}: preempted paged generation diverged from reference'
            preempt_counts[sched_name] = count
    return {'requests': len(prompts), 'preemptions': preempt_counts, 'preempt_exact': True}


def _check_ring_window_wraparound():
    torch.manual_seed(53)
    m = HybridConvSlidingGQAModel(win=8).eval()
    p = synthesize_forward(m, torch.randint(0, 64, (10,)), max_length=128)
    eng = NativeBatchEngine(p, m.head, max_batch_size=3, max_seq_len=64, buckets=[1, 2, 3], use_cudagraph=False)
    assert 'ring' in eng._kv_modes, f'Expected ring KV mode for bounded window, got {eng._kv_modes}'
    for km, pool, (_fn, faxis, wlim) in zip(eng._kv_modes, eng._kv_pools, eng._kv_specs):
        if km == 'ring':
            assert pool.shape[1 + faxis] == wlim, f'Expected ring cap {wlim}, got {pool.shape[1 + faxis]}'
    prompts = [torch.randint(0, 64, (n,)) for n in (3, 13, 19, 7)]
    with torch.no_grad():
        got_all = eng.generate(prompts, max_new_tokens=22, allow_unverified_numerics=True)
        for i, (pr, got) in enumerate(zip(prompts, got_all)):
            seq = pr.clone()
            exp = []
            for _ in range(22):
                nt = int(m.head(m(seq)[-1:]).argmax(-1).item())
                exp.append(nt)
                seq = torch.cat([seq, torch.tensor([nt])])
            assert got == exp, f'ring wrap req {i}: got={got} exp={exp}'
    return {'ring_modes': list(eng._kv_modes), 'exact_match': True}


def _check_vectorized_static_window():
    torch.manual_seed(61)
    m = HeadMixWindowModel(win=12).eval()
    p = synthesize_forward(m, torch.randint(0, 64, (8,)), max_length=128)
    h_subs = [sub for kind, _n, sub, _d in p.schedule if kind == 'history']
    assert h_subs, 'Expected history sub'
    bkern = h_subs[0]._get_fast_batched_decode_kernel()
    assert bkern.__code__.co_filename == '<infergen_vec_batched_static_window_kernel>', (
        f'Expected vectorized static_window kernel, got {bkern.__code__.co_filename}'
    )
    eng = NativeBatchEngine(p, head=None, max_batch_size=6, max_seq_len=64, buckets=[1, 4, 6], use_cudagraph=False)
    prompts = [torch.randint(0, 64, (n,)) for n in (3, 15, 7, 20, 1)]
    decs = [torch.randint(0, 64, (6,)) for _ in range(5)]
    with torch.no_grad():
        refs = [m(torch.cat([pr, dc])) for pr, dc in zip(prompts, decs)]
        last_hs, lens = eng.prefill_slots(prompts, [0, 1, 2, 3, 4])
        got_h = [[last_hs[s:s + 1]] for s in range(5)]
        positions = list(lens)
        for step in range(6):
            toks = torch.tensor([int(decs[s][step]) for s in range(5)], dtype=torch.long)
            hb = eng.step_slots(toks, [0, 1, 2, 3, 4], positions)
            for s in range(5):
                got_h[s].append(hb[s:s + 1])
                positions[s] += 1
        err = max(
            float((torch.cat(got_h[s], dim=0) - refs[s][len(prompts[s]) - 1:]).abs().max())
            for s in range(5)
        )
    assert err <= 1e-4, f'vectorized static_window max_abs={err:.3e}'
    return {'vectorized': True, 'max_abs': err}


def _check_eos_early_stop_paged():
    torch.manual_seed(71)
    m = ResidualRmsRopeSwiGLUModel().eval()
    p = synthesize_forward(m, torch.randint(0, 64, (8,)), max_length=128)
    eng = NativeBatchEngine(
        p, m.head, max_batch_size=3, max_seq_len=64, buckets=[1, 2, 3],
        use_cudagraph=False, kv_layout='paged', block_size=16,
    )
    prompts = [torch.randint(0, 64, (n,)) for n in (6, 17, 10, 21)]
    with torch.no_grad():
        ref_full = []
        for pr in prompts:
            seq, exp = pr.clone(), []
            for _ in range(10):
                nt = int(m.head(m(seq)[-1:]).argmax(-1).item())
                exp.append(nt)
                seq = torch.cat([seq, torch.tensor([nt])])
            ref_full.append(exp)
        full = eng.generate(prompts, max_new_tokens=10, allow_unverified_numerics=True)
        assert full == ref_full, 'EOS baseline full decode diverged from reference model'
        eos_tok = full[0][3]
        got_eos = eng.generate(prompts, max_new_tokens=10, eos_ids={eos_tok}, allow_unverified_numerics=True)
        for full_seq, eos_seq in zip(ref_full, got_eos):
            exp_seq = full_seq[:full_seq.index(eos_tok) + 1] if eos_tok in full_seq else full_seq
            assert eos_seq == exp_seq, f'EOS mismatch: {eos_seq} != {exp_seq}'
    return {'eos_token': eos_tok, 'exact_match': True}


class _AnonExtNormGeGLUModel(nn.Module):
    def __init__(self, vocab=64, d=32, mlp=64):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.alpha = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.p1 = nn.Linear(d, mlp, bias=False)
        self.p2 = nn.Linear(d, mlp, bias=False)
        self.p3 = nn.Linear(mlp, d, bias=False)
        self.q1 = nn.Linear(d, mlp, bias=False)
        self.q2 = nn.Linear(d, mlp, bias=False)
        self.q3 = nn.Linear(mlp, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok(ids)
        xf = x.float()
        n1 = (xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5) * self.alpha.float()).type_as(x)
        r = x + n1
        rf = r.float()
        n2 = (rf * torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.beta.float())).type_as(r)
        g, u = self.p1(n2), self.p2(n2)
        gelu_d = 0.5 * g * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (g + 0.044715 * torch.pow(g, 3.0))))
        y = r + self.p3(gelu_d * u)
        g2, u2 = self.q1(y), self.q2(y)
        return y + self.q3(F.gelu(g2, approximate='tanh') * u2)


class _RenamedZebraModule(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.t_embed = src.tok
        self.scale_a = src.alpha
        self.scale_b = src.beta
        self.wa, self.wb, self.wc = src.p1, src.p2, src.p3
        self.wd, self.we, self.wf = src.q1, src.q2, src.q3
        self.out_head = src.head

    def forward(self, z):
        h = self.t_embed(z)
        hf = h.float()
        n1 = (hf * torch.pow(hf.pow(2).mean(-1, keepdim=True) + 1e-6, -0.5) * self.scale_a.float()).type_as(h)
        s = h + n1
        sf = s.float()
        n2 = (sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.scale_b.float())).type_as(s)
        a, b = self.wa(n2), self.wb(n2)
        act = 0.5 * a * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (a + 0.044715 * torch.pow(a, 3.0))))
        y = s + self.wc(act * b)
        c, d = self.wd(y), self.we(y)
        return y + self.wf(F.gelu(c, approximate='tanh') * d)


def _check_ext_rms_geglu_and_anonymous_rename():
    from infergen.compiler.program.fusions import _peephole_fusions
    torch.manual_seed(81)
    m_bf = _AnonExtNormGeGLUModel().to(torch.bfloat16).eval()
    m_ren = _RenamedZebraModule(m_bf).eval()
    sample = torch.randint(0, 64, (8,))
    p1 = synthesize_forward(m_bf, sample, max_length=64)
    p2 = synthesize_forward(m_ren, sample, max_length=64)
    _, f1 = _peephole_fusions(p1)
    _, f2 = _peephole_fusions(p2)
    k1 = sorted(v[0] for v in f1.values())
    k2 = sorted(v[0] for v in f2.values())
    assert k1 == ['add_rms_norm_ext', 'geglu', 'geglu', 'rms_norm_ext'], f'Unexpected fusions: {k1}'
    assert k1 == k2, f'Anonymous rename changed fusions: {k1} != {k2}'
    inp = torch.randint(0, 64, (12,))
    with torch.no_grad():
        ref_bf = m_bf(inp)
        p1.reset()
        got_bf1 = p1.append(inp, allow_unverified_numerics=True)
        p2.reset()
        got_bf2 = p2.append(inp, allow_unverified_numerics=True)
    assert torch.equal(got_bf1, got_bf2), 'Renamed bfloat16 plan output diverged from original'
    bf_err = float((ref_bf.float() - got_bf1.float()).abs().max())
    assert bf_err <= 2e-2, f'BF16 ext norm+geglu max_abs={bf_err:.3e}'
    torch.manual_seed(82)
    m_fp = _AnonExtNormGeGLUModel().eval()
    pf = synthesize_forward(m_fp, sample, max_length=64)
    with torch.no_grad():
        ref = m_fp(inp)
        pf.reset()
        got = pf.append(inp, allow_unverified_numerics=True)
    err = float((ref - got).abs().max())
    assert err <= 1e-5, f'FP32 ext norm+geglu max_abs={err:.3e}'
    return {'bf16_fusions': k1, 'bf16_max_abs': bf_err, 'fp32_max_abs': err}


def _check_fast_codegen_multi_lhs_pruning():
    from infergen.compiler.program.fast_codegen import _compile_fast_executor
    torch.manual_seed(83)
    m = ResidualRmsRopeSwiGLUModel().eval()
    p = synthesize_forward(m, torch.randint(0, 64, (8,)), max_length=64)
    fn, _ = _compile_fast_executor(p)
    assert fn is not None and fn._fused_counts.get('add_rms_norm', 0) >= 1
    # Verify dead-var pruning generated DELETE_FAST opcodes for multi-LHS variables.
    import dis
    del_vars = [ins.argval for ins in dis.get_instructions(fn) if ins.opname == 'DELETE_FAST']
    assert len(del_vars) >= 4, f'Expected pruned SSA vars, got {del_vars}'
    inp = torch.randint(0, 64, (11,))
    with torch.no_grad():
        ref = m(inp)
        p.reset()
        out_p = p.append(inp[:7], allow_unverified_numerics=True)
        out_d = p.append(inp[7:], allow_unverified_numerics=True)
        got = torch.cat([out_p, out_d], dim=0)
    err = float((ref - got).abs().max())
    assert err <= 1e-4, f'B=1 pruned exec max_abs={err:.3e}'
    return {'deleted_vars': len(del_vars), 'max_abs': err}


class _TransposedKeyMHAModel(nn.Module):
    def __init__(self, vocab=64, d=32, heads=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)
        self.heads = heads
        self.hd = d // heads

    def forward(self, ids):
        x = self.emb(ids)
        t, d = x.shape
        q = self.q(x).view(1, t, self.heads, self.hd).transpose(1, 2)
        kt = self.k(x).view(1, t, self.heads, self.hd).permute(0, 2, 3, 1)
        v = self.v(x).view(1, t, self.heads, self.hd).transpose(1, 2)
        scores = torch.matmul(q, kt) * (self.hd ** -0.5)
        idx = torch.arange(t, device=x.device)
        cm = idx[:, None] >= idx[None, :]
        probs = torch.softmax(scores.masked_fill(~cm, float('-inf')), dim=-1)
        y = torch.matmul(probs, v).transpose(1, 2).contiguous().view(t, d)
        return x + self.o(y)


def _check_direct_sdpa_k_trans_packed():
    from infergen.runtime.batch.varlen_helpers import _detect_equal_len_sdpa
    torch.manual_seed(84)
    m = _TransposedKeyMHAModel().eval()
    p = synthesize_forward(m, torch.randint(0, 64, (8,)), max_length=64)
    h_subs = [sub for kind, _n, sub, _d in p.schedule if kind == 'history']
    assert len(h_subs) == 1
    spec = _detect_equal_len_sdpa(h_subs[0])
    assert spec is not None and spec[6] is True, f'Expected k_trans=True direct SDPA spec, got {spec}'
    eng = NativeBatchEngine(p, head=None, max_batch_size=4, max_seq_len=64, buckets=[1, 2, 4], use_cudagraph=False)
    prompts = [torch.randint(0, 64, (n,)) for n in (7, 7, 11, 5)]
    decs = [torch.randint(0, 64, (4,)) for _ in range(4)]
    with torch.no_grad():
        refs = [m(torch.cat([pr, dc])) for pr, dc in zip(prompts, decs)]
        last_hs, lens = eng.prefill_slots(prompts, [0, 1, 2, 3])
        got_h = [[last_hs[s:s + 1]] for s in range(4)]
        pos = list(lens)
        for st in range(4):
            toks = torch.tensor([int(decs[s][st]) for s in range(4)], dtype=torch.long)
            hb = eng.step_slots(toks, [0, 1, 2, 3], pos)
            for s in range(4):
                got_h[s].append(hb[s:s + 1])
                pos[s] += 1
        err = max(float((torch.cat(got_h[s], dim=0) - refs[s][len(prompts[s]) - 1:]).abs().max()) for s in range(4))
    assert err <= 1e-4, f'k_trans packed SDPA max_abs={err:.3e}'
    return {'k_trans': True, 'max_abs': err}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE / 'native-batched-decode.json')
    args = parser.parse_args()
    cases = [
        ('subpos2_derived_kv_static_decode', lambda: _check_batched_parity(Subpos2ValueResidModel(), expected_spec_kind='sdpa_derived')),
        ('shift1_derived_kv_static_decode', lambda: _check_batched_parity(Shift1KeyModel(), expected_spec_kind='sdpa_derived')),
        ('bounded_window_head_mix_static_decode', lambda: _check_batched_parity(HeadMixWindowModel(), expected_spec_kind='static_window')),
        ('hybrid_conv_sliding_gqa_continuous_batch', _check_continuous_batch),
        ('bound_source_row_rope_batched', lambda: _check_batched_parity(BoundRoPETokenShiftModel(), expected_spec_kind='sdpa')),
        ('scan_fixed_state_batched', lambda: _check_batched_parity(ScanAttentionHybridModel(), expected_spec_kind='sdpa')),
        ('peephole_add_rms_rope_anonymous_rename', _check_peephole_and_anonymous_rename),
        ('paged_kv_varlen_and_preemption', _check_paged_kv_and_preemption),
        ('ring_window_kv_wraparound', _check_ring_window_wraparound),
        ('vectorized_static_window_batched', _check_vectorized_static_window),
        ('paged_kv_eos_early_stop', _check_eos_early_stop_paged),
        ('extended_rms_geglu_and_anonymous_rename', _check_ext_rms_geglu_and_anonymous_rename),
        ('fast_codegen_multi_lhs_dead_var_pruning', _check_fast_codegen_multi_lhs_pruning),
        ('direct_sdpa_k_trans_and_q_transform_packed', _check_direct_sdpa_k_trans_packed),
    ]
    rows, failures = [], []
    for name, fn in cases:
        try:
            info = fn()
            rows.append({'case': name, 'passed': True, **info})
        except Exception as exc:
            rows.append({'case': name, 'passed': False, 'error': f'{type(exc).__name__}: {exc}'})
            failures.append(f'{name}: {type(exc).__name__}: {exc}')
    payload = {'passed': len(cases) - len(failures), 'case_count': len(cases), 'rows': rows, 'failures': failures}
    if args.output is not None:
        args.output.write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(payload, indent=1))
    return 0 if not failures else 1


if __name__ == '__main__':
    raise SystemExit(main())
