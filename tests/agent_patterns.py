'Additional multi-branch and composite causal attention patterns.'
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
from tolerance import FP64

def split_heads(t, h):
    T, D = t.shape
    return t.view(T, h, D // h).permute(1, 0, 2)

def merge_heads(t):
    h, T, Dh = t.shape
    return t.permute(1, 0, 2).reshape(T, h * Dh)

def causal_mask(T, dtype, device):
    i = torch.arange(T, device=device)
    return i[:, None] >= i[None, :]

def rope(t, theta=1e4):
    h, T, Dh = t.shape
    half = Dh // 2
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    freq = theta ** (-torch.arange(half, dtype=t.dtype, device=t.device) / half)
    ang = pos[:, None] * freq[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi = t[..., :half], t[..., half:]
    return torch.cat([lo * cos - hi * sin, lo * sin + hi * cos], dim=-1)

class RmsNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.w

class GatedAttnBlock(nn.Module):

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate = nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        a = self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        x = x + a * torch.sigmoid(self.gate(n))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

class AsymQkBlock(nn.Module):

    def __init__(self, d, h, dk):
        super().__init__()
        self.h, self.dk = h, dk
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.q = nn.Linear(d, h * dk)
        self.k = nn.Linear(d, h * dk)
        self.v = nn.Linear(d, d)
        self.proj = nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q = split_heads(self.q(n), self.h)
        k = split_heads(self.k(n), self.h)
        v = split_heads(self.v(n), self.h)
        s = q @ k.transpose(-2, -1) / self.dk ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

class ScaledResidual(nn.Module):

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.s1 = nn.Parameter(torch.full((d,), 0.7))
        self.s2 = nn.Parameter(torch.full((d,), 1.3))

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.s1 * self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.s2 * self.out(F.silu(self.fc(n)))

class DoubleNorm(nn.Module):

    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln0, self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = self.ln0(x)
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

class PerLayerHetero(nn.Module):

    def __init__(self, d=12):
        super().__init__()
        self.l1 = GatedAttnBlock(d, 3)
        self.l2 = AsymQkBlock(d, 4, 3)
        self.l3 = ScaledResidual(d, 2)

    def forward(self, x):
        return torch.cumsum(self.l3(self.l2(self.l1(x))), dim=0)

class RopeInOneLayerOnly(nn.Module):

    def __init__(self, d=12, h=3):
        super().__init__()
        self.h = h
        self.ln1, self.ln2, self.ln3, self.ln4 = (RmsNorm(d),) * 4
        self.qkv1, self.p1 = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.qkv2, self.p2 = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def attn(self, x, qkv, proj, use_rope):
        T, D = x.shape
        q, k, v = [split_heads(t, self.h) for t in qkv(x).chunk(3, dim=-1)]
        if use_rope:
            q, k = rope(q), rope(k)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        return proj(merge_heads(torch.softmax(s, dim=-1) @ v))

    def forward(self, x):
        x = x + self.attn(self.ln1(x), self.qkv1, self.p1, True)
        x = x + self.out(F.silu(self.fc(self.ln2(x))))
        x = x + self.attn(self.ln3(x), self.qkv2, self.p2, False)
        x = x + self.out(F.silu(self.fc(self.ln4(x))))
        return torch.cumsum(x, dim=0)

CASES = [
    ('gated_attn', lambda: GatedAttnBlock(12, 3), 12),
    ('asym_qk', lambda: AsymQkBlock(12, 4, 3), 12),
    ('scaled_residual', lambda: ScaledResidual(12, 3), 12),
    ('double_norm', lambda: DoubleNorm(12, 3), 12),
    ('per_layer_hetero', lambda: PerLayerHetero(12), 12),
    ('rope_one_layer', lambda: RopeInOneLayerOnly(12, 3), 12),
]

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(name, factory, d):
    torch.manual_seed(53)
    model = factory().to(torch.float64).eval()
    row = dict(case=name, d=d)
    T = 17
    x = ((torch.linspace(.05, .95, T * d, dtype=torch.float64).reshape(T, d) - .5) * 1.4)
    try:
        with torch.no_grad():
            expected = reference(model, x, T)
        program = planning.synthesize_forward(model, x[:9].clone(), max_length=T, derived_only=True)
        desc = program.describe()
        row['kinds'] = sorted({e['kind'] for e in desc['schedule']})
        errs = []
        for chunk in (1, 5, 8):
            program.reset()
            pieces = [program.append(x[t:t + chunk].contiguous(),
                                     allow_unverified_numerics=True)
                      for t in range(0, T, chunk)]
            actual = torch.cat(pieces)
            torch.testing.assert_close(actual, expected, atol=FP64.atol, rtol=FP64.rtol)
            errs.append(float((actual - expected).abs().max()))
        row.update(status='passed', max_error=max(errs))
    except Exception as error:
        row.update(status='rejected_or_failed', error_type=type(error).__name__,
                   error=str(error)[:300])
    detail = (f'max_err={row["max_error"]:.2e}' if row['status'] == 'passed'
              else row.get('error', '')[:70])
    print(f'{name:20s} {row["status"]:20s} {detail}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'agent-patterns.json')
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
