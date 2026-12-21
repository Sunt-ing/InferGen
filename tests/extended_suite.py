'Extended architecture coverage: transformer family variants.'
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
from tolerance import for_case  # noqa: E402

def split_heads(t, h):
    T, D = t.shape
    return t.view(T, h, D // h).permute(1, 0, 2)

def merge_heads(t):
    h, T, Dh = t.shape
    return t.permute(1, 0, 2).reshape(T, h * Dh)

def qkv_heads(proj, h):
    T, D = proj.shape
    q, k, v = proj.chunk(3, dim=-1)
    return split_heads(q, h), split_heads(k, h), split_heads(v, h)

def causal_mask(T, dtype, device):
    i = torch.arange(T, device=device)
    return i[:, None] >= i[None, :]

def rope(t, theta, offset=0):
    h, T, Dh = t.shape
    half = Dh // 2
    pos = torch.arange(offset, offset + T, dtype=t.dtype, device=t.device)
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

def attend(q, k, v, h, D, T, mask_fn=None):
    s = q @ k.transpose(-2, -1) / (D // h) ** 0.5
    if mask_fn is not None:
        s = mask_fn(s, T)
    else:
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
    return torch.softmax(s, dim=-1) @ v

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.w

def gelu_approx(x):
    return 0.5 * x * (1 + torch.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))

class Gpt2Block(nn.Module):

    def __init__(self, d=8, h=2, T=17):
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
        q, k, v = qkv_heads(self.qkv(n), self.h)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.ln2(x)
        return x + self.out(gelu_approx(self.fc(n)))

class LlamaBlock(nn.Module):

    def __init__(self, d=8, h=2, theta=10000.0):
        super().__init__()
        self.h, self.theta = h, theta
        self.ln1, self.ln2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        q, k = rope(q, self.theta), rope(k, self.theta)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.ln2(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class PostNormBlock(nn.Module):

    def __init__(self, d=8, h=2, T=17):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        q, k, v = qkv_heads(self.qkv(x), self.h)
        x = self.ln1(x + self.proj(merge_heads(attend(q, k, v, self.h, D, T))))
        x = self.ln2(x + self.out(F.gelu(self.fc(x))))
        return x

class AliBiBlock(nn.Module):

    def __init__(self, d=8, h=2):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        bias = alibi_bias(T, self.h, x.device)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5 + bias
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class ParallelBlock(nn.Module):

    def __init__(self, d=8, h=2, T=17):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        attn = self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        mlp = self.out(F.gelu(self.fc(n)))
        return x + attn + mlp

class QkNormBlock(nn.Module):

    def __init__(self, d=8, h=2, T=17):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.q_norm = RMSNorm(d // h)
        self.k_norm = RMSNorm(d // h)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        q = self.q_norm(q.permute(1, 0, 2)).permute(1, 0, 2)
        k = self.k_norm(k.permute(1, 0, 2)).permute(1, 0, 2)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class MqaBlock(nn.Module):

    def __init__(self, d=8, hq=4, T=17):
        super().__init__()
        self.hq = hq
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * (d // hq))
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln(x)
        q = split_heads(self.q(n), self.hq)
        kv = self.kv(n)
        k, v = [t[:, None].expand(-1, self.hq, -1) for t in kv.chunk(2, dim=-1)]
        k, v = k.permute(1, 0, 2), v.permute(1, 0, 2)
        s = q @ k.transpose(-2, -1) / (D // self.hq) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        return torch.cumsum(x, 0)

CASES = {
    'gpt2_1': lambda: Gpt2Block(),
    'gpt2_2': lambda: nn.Sequential(Gpt2Block(), Gpt2Block()),
    'llama_1': lambda: LlamaBlock(),
    'llama_2': lambda: nn.Sequential(LlamaBlock(), LlamaBlock()),
    'postnorm': lambda: PostNormBlock(),
    'alibi': lambda: AliBiBlock(),
    'parallel': lambda: ParallelBlock(),
    'qknorm': lambda: QkNormBlock(),
    'mqa': lambda: MqaBlock(),
}

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(kind, dtype, T=17, capture=9):
    torch.manual_seed(13)
    model = CASES[kind]().to(dtype).eval()
    row = dict(case=kind, dtype=str(dtype))
    x = ((torch.linspace(.05, .95, T * 8, dtype=dtype).reshape(T, 8) - .5) * 1.4)
    try:
        with torch.no_grad():
            expected = reference(model, x, T)
        program = planning.synthesize_forward(model, x[:capture].clone(), max_length=T, derived_only=True)
        desc = program.describe()
        row['laws'] = sorted({e['locality']['law'] for e in desc['schedule']
                              if isinstance(e.get('locality'), dict)})
        row['kinds'] = sorted({e['kind'] for e in desc['schedule']})
        errs = []
        _tol = for_case(dtype)
        for chunk in (1, 5, 8):
            program.reset()
            pieces = [program.append(x[t:t + chunk].contiguous(),
                                     allow_unverified_numerics=True)
                      for t in range(0, T, chunk)]
            actual = torch.cat(pieces)
            torch.testing.assert_close(actual, expected,
                                       atol=_tol.atol, rtol=_tol.rtol)
            errs.append(float((actual - expected).abs().max()))
        row.update(status='passed', max_error=max(errs))
    except Exception as error:
        row.update(status='rejected_or_failed', error_type=type(error).__name__,
                   error=str(error)[:400])
    print(f'{kind:12s} {str(dtype):15s} {row["status"]:20s} {row.get("error","")[:110]}',
          flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'extended-coverage.json')
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--dtype', default='float64')
    args = parser.parse_args()
    torch.set_num_threads(1)
    kinds = args.cases or list(CASES)
    dtype = getattr(torch, args.dtype)
    rows = [run(kind, dtype) for kind in kinds]
    passed = sum(r['status'] == 'passed' for r in rows)
    payload = dict(case_count=len(rows), passed=passed, dtype=args.dtype, rows=rows)
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
