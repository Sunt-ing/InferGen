'Coverage suite for standard autoregressive LM structures.'
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SOURCE = Path(__file__).resolve().parent.parent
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

def rope(t, theta):
    h, T, Dh = t.shape
    half = Dh // 2
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    freq = theta ** (-torch.arange(half, dtype=t.dtype, device=t.device) / half)
    ang = pos[:, None] * freq[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi = t[..., :half], t[..., half:]
    return torch.cat([lo * cos - hi * sin, lo * sin + hi * cos], dim=-1)

def attend(q, k, v, h, D, T, mode='manual'):
    if mode == 'sdpa':
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    s = q @ k.transpose(-2, -1) / (D // h) ** 0.5
    s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
    return torch.softmax(s, dim=-1) @ v

class GptBlock(nn.Module):

    def __init__(self, d=8, h=2, T=17, mode='manual'):
        super().__init__()
        self.h, self.mode = h, mode
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T, self.mode)))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class Stack(nn.Module):
    def __init__(self, layers, d=8, h=2, T=17, mode='manual'):
        super().__init__()
        self.blocks = nn.ModuleList([GptBlock(d, h, T, mode) for _ in range(layers)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return torch.cumsum(x, dim=0)

class RopeStack(nn.Module):

    def __init__(self, d=8, h=2, theta=10000.0):
        super().__init__()
        self.h, self.theta = h, theta
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        q, k = rope(q, self.theta), rope(k, self.theta)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.ln2(x)
        return torch.cumsum(x + self.out(F.gelu(self.fc(n))), dim=0)

class Gqa(nn.Module):

    def __init__(self, d=8, hq=4, hkv=2, T=17):
        super().__init__()
        self.hq, self.hkv = hq, hkv
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * (d // hq) * hkv)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln(x)
        q = split_heads(self.q(n), self.hq)
        k, v = [split_heads(t, self.hkv) for t in self.kv(n).chunk(2, dim=-1)]
        rep = self.hq // self.hkv
        k, v = k.repeat_interleave(rep, dim=0), v.repeat_interleave(rep, dim=0)
        s = q @ k.transpose(-2, -1) / (D // self.hq) ** 0.5
        s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        return torch.cumsum(x, dim=0)

class TiedToken(nn.Module):

    def __init__(self, vocab=32, d=8, h=2, T=17):
        super().__init__()
        self.h, self.vocab = h, vocab
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, tok):
        T = tok.shape[0]
        x = self.emb(tok) + self.pos[:T]
        n = self.ln(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, x.shape[1], T)))
        return x @ self.emb.weight.transpose(0, 1)

class RmsNorm(nn.Module):
    def __init__(self, d=8, h=2, T=17, eps=1e-6):
        super().__init__()
        self.h, self.eps = h, eps
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.w1, self.w2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def norm(self, x, w):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * w

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.norm(x, self.w1)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.norm(x, self.w2)
        return torch.cumsum(x + self.out(F.gelu(self.fc(n))), dim=0)

class SwiGlu(nn.Module):
    def __init__(self, d=8, h=2, T=17):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        g = F.silu(self.gate(n)) * self.up(n)
        return torch.cumsum(x + self.down(g), dim=0)

class AdditiveMask(nn.Module):

    def __init__(self, d=8, h=2, T=17):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.register_buffer('bias', torch.where(causal_mask(T, torch.float32, 'cpu'),
                                                 torch.zeros(T, T),
                                                 torch.full((T, T), float('-inf'))))

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5 + self.bias[:T, :T]
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        return torch.cumsum(x, dim=0)

class SharedBlocks(nn.Module):

    def __init__(self, d=8, h=2, T=17, repeats=3):
        super().__init__()
        self.block = GptBlock(d, h, T, 'manual')
        self.repeats = repeats

    def forward(self, x):
        for _ in range(self.repeats):
            x = self.block(x)
        return x[-1:]

class TerminalTail(nn.Module):

    def __init__(self, d=8, h=2, T=17, repeats=2):
        super().__init__()
        self.block = GptBlock(d, h, T, 'manual')
        self.repeats = repeats
        self.scale = nn.Parameter(torch.linspace(.5, 1.5, d))

    def forward(self, x):
        for _ in range(self.repeats):
            x = self.block(x)
        return torch.softmax(x[-1:], dim=-1) * self.scale

CASES = {
    'gpt1': lambda: GptBlock(),
    'gpt1_sdpa': lambda: GptBlock(mode='sdpa'),
    'gpt1_h4': lambda: GptBlock(h=4),
    'gpt2': lambda: Stack(2),
    'gpt4': lambda: Stack(4),
    'gpt8': lambda: Stack(8),
    'rope': lambda: RopeStack(),
    'gqa': lambda: Gqa(),
    'rmsnorm': lambda: RmsNorm(),
    'swiglu': lambda: SwiGlu(),
    'addmask': lambda: AdditiveMask(),
    'tied_token': lambda: TiedToken(),
    'shared3': lambda: SharedBlocks(),
    'shared2_tail': lambda: TerminalTail(),
}
TOKEN_CASES = {'tied_token'}
TERMINAL_CASES = {'shared3', 'shared2_tail'}
REPLAY_CASES = {'addmask'}

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(kind, dtype, T=17, capture=9):
    torch.manual_seed(11)
    model = CASES[kind]().to(dtype).eval()
    row = dict(case=kind, dtype=str(dtype),
               domain='token' if kind in TOKEN_CASES else 'feature',
               output='terminal' if kind in TERMINAL_CASES else 'stream')
    if kind in TOKEN_CASES:
        x = torch.randint(0, 32, (T,), generator=torch.Generator().manual_seed(5))
    else:
        x = ((torch.linspace(.05, .95, T * 8, dtype=dtype).reshape(T, 8) - .5) * 1.4)
    try:
        with torch.no_grad():
            expected = reference(model, x, T)
        expect_replay = kind in REPLAY_CASES
        program = planning.synthesize_forward(
            model, x[:capture].clone(), max_length=T, derived_only=not expect_replay,
        )
        mode = program.describe().get('mode', 'derived')
        expected_mode = 'replay' if expect_replay else 'derived'
        if mode != expected_mode:
            raise AssertionError(f'{kind} synthesized as {mode}, expected {expected_mode}')
        row['mode'] = mode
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
    parser.add_argument('--output', type=Path, default=HERE / 'coverage.json')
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
