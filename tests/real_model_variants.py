'Phase 6: real-model logits-affecting variants.'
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

def rope_plain(t, theta):
    h, T, Dh = t.shape
    half = Dh // 2
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    freq = theta ** (-torch.arange(half, dtype=t.dtype, device=t.device) / half)
    ang = pos[:, None] * freq[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi = t[..., :half], t[..., half:]
    return torch.cat([lo * cos - hi * sin, lo * sin + hi * cos], dim=-1)

def rope_llama3(t, theta, factor, low, high, old_theta):
    h, T, Dh = t.shape
    half = Dh // 2
    idx = torch.arange(half, dtype=t.dtype, device=t.device)
    freq = theta ** (-idx / half)
    wave = half / (old_theta ** (-idx / half) * 2 * torch.pi)
    smooth = torch.clamp((wave - low) / (high - low), 0, 1)
    scaled = freq / factor * smooth + freq * (1 - smooth)
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    ang = pos[:, None] * scaled[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi_ = t[..., :half], t[..., half:]
    return torch.cat([lo * cos - hi_ * sin, lo * sin + hi_ * cos], dim=-1)

def rope_ntk(t, theta, factor):
    return rope_plain(t, theta * factor ** (t.shape[-1] / (t.shape[-1] - 2)))

def rope_yarn(t, theta, factor, beta_fast, beta_slow):
    h, T, Dh = t.shape
    half = Dh // 2
    idx = torch.arange(half, dtype=t.dtype, device=t.device)
    freq = theta ** (-idx / half)
    ramp = torch.clamp((idx - beta_slow) / (beta_fast - beta_slow), 0, 1)
    mixed = freq * factor * ramp + freq * (1 - ramp)
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    ang = pos[:, None] * mixed[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi_ = t[..., :half], t[..., half:]
    return torch.cat([lo * cos - hi_ * sin, lo * sin + hi_ * cos], dim=-1) * 0.707945

class RmsNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.w

class RopeVariant(nn.Module):

    def __init__(self, d=16, h=4, variant='plain'):
        super().__init__()
        self.h, self.variant = h, variant
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def apply_rope(self, x):
        v = self.variant
        if v == 'plain':
            return rope_plain(x, 1e4)
        if v == 'llama3':
            return rope_llama3(x, 5e5, 8.0, 1.0, 4.0, 1e4)
        if v == 'ntk':
            return rope_ntk(x, 1e4, 4.0)
        if v == 'yarn':
            return rope_yarn(x, 1e4, 4.0, 32.0, 1.0)
        raise AssertionError(v)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        q, k = self.apply_rope(q), self.apply_rope(k)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

class Softcap(nn.Module):

    def __init__(self, d=16, h=4, attn_cap=50.0, final_cap=30.0):
        super().__init__()
        self.h, self.attn_cap, self.final_cap = h, attn_cap, final_cap
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = self.attn_cap * torch.tanh(s / self.attn_cap)
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        y = x + self.out(F.silu(self.fc(n)))
        y = self.final_cap * torch.tanh(y / self.final_cap)
        return torch.cumsum(y, dim=0)

class AttentionSinks(nn.Module):

    def __init__(self, d=16, h=4):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.sink = nn.Parameter(torch.randn(h) * 0.1)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        sink = self.sink[:, None, None].expand(self.h, T, 1)
        probs = torch.softmax(torch.cat([s, sink], dim=-1), dim=-1)[..., :-1]
        x = x + self.proj(merge_heads(probs @ v))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

class KvSharing(nn.Module):

    def __init__(self, d=16, h=4):
        super().__init__()
        self.h = h
        self.la, self.lb = RmsNorm(d), RmsNorm(d)
        self.q1 = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.p1 = nn.Linear(d, d)
        self.lc = RmsNorm(d)
        self.q2 = nn.Linear(d, d)
        self.p2 = nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.la(x)
        k, v = [split_heads(t, self.h) for t in self.kv(n).chunk(2, dim=-1)]
        q1 = split_heads(self.q1(n), self.h)
        s = q1 @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.p1(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.lc(self.lb(x))
        q2 = split_heads(self.q2(n), self.h)
        s = q2 @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.p2(merge_heads(torch.softmax(s, dim=-1) @ v))
        return x + self.out(F.silu(self.fc(self.lb(x))))

class MultiTokenPredict(nn.Module):

    def __init__(self, d=16, h=4):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.head1 = nn.Linear(d, d)
        self.head2 = nn.Linear(d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return torch.cumsum((self.head1(n) + self.head2(n)) / 2, dim=0)

class QwenPartialBias(nn.Module):

    def __init__(self, d=16, h=4):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d, bias=False)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.out = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

CASES = [
    ('rope_plain', lambda: RopeVariant(16, 4, 'plain'), 16),
    ('rope_llama3', lambda: RopeVariant(16, 4, 'llama3'), 16),
    ('rope_ntk', lambda: RopeVariant(16, 4, 'ntk'), 16),
    ('rope_yarn', lambda: RopeVariant(16, 4, 'yarn'), 16),
    ('softcap_gemma2', lambda: Softcap(), 16),
    ('attn_sinks', lambda: AttentionSinks(), 16),
    ('kv_sharing', lambda: KvSharing(), 16),
    ('mtp_head', lambda: MultiTokenPredict(), 16),
    ('qwen_partial_bias', lambda: QwenPartialBias(), 16),
]

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(name, factory, d, dtype_name='float64'):
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(59)
    model = factory().to(dtype).eval()
    row = dict(case=name, d=d, dtype=str(dtype))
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
    print(f'{name:16s} {row["status"]:20s} {detail}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'real-model-variants.json')
    parser.add_argument('--cases', nargs='*', default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    selected = [c for c in CASES if not args.cases or c[0] in args.cases]
    rows = [run(name, factory, d) for name, factory, d in selected]
    passed = sum(r['status'] == 'passed' for r in rows)
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed, rows=rows),
                                      indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
