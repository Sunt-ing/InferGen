'Phase 4: Edge cases and wild combinations.'
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE))

from infergen import planning
from tolerance import for_case

def split_heads(t, h):
    T, D = t.shape
    return t.view(T, h, D // h).permute(1, 0, 2)

def merge_heads(t):
    h, T, Dh = t.shape
    return t.permute(1, 0, 2).reshape(T, h * Dh)

def causal_mask(T, dtype, device):
    i = torch.arange(T, device=device)
    return i[:, None] >= i[None, :]

def rope(t, theta):
    h, T, Dh = t.shape
    half = Dh // 2
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    freq = theta ** (-torch.arange(half, dtype=t.dtype, device=t.device) / half)
    ang = pos[:, None] * freq[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi = t[..., :half], t[..., half:]
    return torch.cat([lo * cos - hi * sin, lo * sin + hi * cos], dim=-1)

def alibi_bias(T, h, device):
    slopes = torch.pow(2, torch.linspace(-8 / h, -1, h, device=device))
    pos = torch.arange(T, device=device)
    rel = pos[:, None] - pos[None, :]
    return slopes[:, None, None] * rel

class RmsNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.w

def mish(x):
    return x * torch.tanh(F.softplus(x))

class IrregularGqa(nn.Module):

    def __init__(self, d, hq, hkv):
        super().__init__()
        assert d % hq == 0, f'd={d} not divisible by hq={hq}'
        self.hq, self.hkv = hq, hkv
        self.dh = d // hq
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.q = nn.Linear(d, hq * self.dh)
        self.k = nn.Linear(d, hkv * self.dh)
        self.v = nn.Linear(d, hkv * self.dh)
        self.o = nn.Linear(hq * self.dh, d)
        self.gate, self.up, self.down = nn.Linear(d, int(d * 4)), nn.Linear(d, int(d * 4)), nn.Linear(int(d * 4), d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q = split_heads(self.q(n), self.hq)
        k = split_heads(self.k(n), self.hkv)
        v = split_heads(self.v(n), self.hkv)
        rep = self.hq // self.hkv
        extra = self.hq % self.hkv
        if extra:
            k = torch.cat([k.repeat_interleave(rep, 0), k[:extra]], dim=0)
            v = torch.cat([v.repeat_interleave(rep, 0), v[:extra]], dim=0)
        else:
            k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        s = q @ k.transpose(-2, -1) / self.dh ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.o(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class MixedPos(nn.Module):
    def __init__(self, d=18, h=3, T=17):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        q, k = rope(q, 10000.0), rope(k, 10000.0)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class HeteroBlock1(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class HeteroBlock2(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        q, k = rope(q, 10000.0), rope(k, 10000.0)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class Hetero(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.b1 = HeteroBlock1(d, h)
        self.b2 = HeteroBlock2(d, h)

    def forward(self, x):
        return torch.cumsum(self.b2(self.b1(x)), 0)

class NonStdInter(nn.Module):
    def __init__(self, d=13, h=3, ratio=3.7):
        super().__init__()
        self.h = h
        inter = int(d * ratio)
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, inter), nn.Linear(d, inter), nn.Linear(inter, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.down(mish(self.gate(n)) * self.up(n))

class PrimeDim(nn.Module):
    def __init__(self, d=19, h=5):
        super().__init__()
        assert d % h == 0 or h == 1
        self.h = h if d % h == 0 else 1
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        if self.h == 1:
            q, k, v = self.qkv(n).chunk(3, dim=-1)
            s = q @ k.transpose(-2, -1) / D ** 0.5
            s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
            a = torch.softmax(s, dim=-1) @ v
        else:
            q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
            s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
            s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
            a = merge_heads(torch.softmax(s, dim=-1) @ v)
        x = x + self.proj(a)
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

CASES = [
    ('irregular_7q3kv', lambda: IrregularGqa(21, 7, 3), 21),
    ('irregular_11q5kv', lambda: IrregularGqa(22, 11, 5), 22),
    ('irregular_13q7kv', lambda: IrregularGqa(39, 13, 7), 39),
    ('mixed_pos', lambda: MixedPos(), 18),
    ('hetero', lambda: Hetero(12, 3), 12),
    ('nonstd_inter_3p7', lambda: NonStdInter(d=12, h=3, ratio=3.7), 12),
    ('nonstd_inter_9p2', lambda: NonStdInter(d=15, h=3, ratio=9.2), 15),
    ('prime_d20_h5', lambda: PrimeDim(20, 5), 20),
    ('prime_d13_h1', lambda: PrimeDim(13, 1), 13),
]

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(name, factory, d, dtype_name='float64'):
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(47)
    model = factory().to(dtype).eval()
    row = dict(case=name, dtype=str(dtype), d=d)
    T = 17
    x = ((torch.linspace(.05, .95, T * d, dtype=dtype).reshape(T, d) - .5) * 1.4)
    atol, rtol = for_case(dtype)
    try:
        with torch.no_grad():
            expected = reference(model, x, T)
        program = planning.synthesize_forward(model, x[:9].clone(), max_length=T, derived_only=True)
        errs = []
        for chunk in (1, 5, 8):
            program.reset()
            pieces = [program.append(x[t:t + chunk].contiguous(),
                                     allow_unverified_numerics=True)
                      for t in range(0, T, chunk)]
            actual = torch.cat(pieces)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            errs.append(float((actual - expected).abs().max()))
        row.update(status='passed', max_error=max(errs))
    except Exception as error:
        row.update(status='rejected_or_failed', error_type=type(error).__name__,
                   error=str(error)[:300])
    detail = (f'max_err={row["max_error"]:.2e}' if row['status'] == 'passed'
              else row.get('error', '')[:70])
    print(f'{name:20s} {dtype_name:8s} {row["status"]:20s} {detail}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'edge-cases.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [run(name, factory, d) for name, factory, d in CASES]
    passed = sum(r['status'] == 'passed' for r in rows)
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed, rows=rows),
                                      indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
