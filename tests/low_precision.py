'Low-precision inputs: float16 and bfloat16.'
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
    n, d = t.shape
    return t.view(n, h, d // h).permute(1, 0, 2)

def merge_heads(t):
    h, n, dh = t.shape
    return t.permute(1, 0, 2).reshape(n, h * dh)

def rope(t, theta=1e4):
    h, n, dh = t.shape
    half = dh // 2
    pos = torch.arange(n, dtype=t.dtype, device=t.device)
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

class Llamaish(nn.Module):

    def __init__(self, d=16, h=4):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        q, k = rope(q), rope(k)
        i = torch.arange(T, device=x.device)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return torch.cumsum(x + self.down(F.silu(self.gate(n)) * self.up(n)), dim=0)

CASES = [
    ('fp16_llamaish', Llamaish, torch.float16),
    ('bf16_llamaish', Llamaish, torch.bfloat16),
    ('fp16_stacked', lambda: nn.Sequential(Llamaish(), Llamaish()), torch.float16),
    ('bf16_stacked', lambda: nn.Sequential(Llamaish(), Llamaish()), torch.bfloat16),
]

T = 17

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(name, factory, dtype):
    torch.manual_seed(97)
    model = factory().to(dtype).eval()
    row = dict(case=name, dtype=str(dtype))
    base = ((torch.linspace(.05, .95, T * 16, dtype=torch.float32).reshape(T, 16) - .5) * 1.4)
    x = base.to(dtype)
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
            _tol = for_case(dtype)
            eps = _tol.atol
            torch.testing.assert_close(actual, expected,
                                       atol=_tol.atol, rtol=_tol.rtol)
            errs.append(float((actual.float() - expected.float()).abs().max()))
        row.update(status='passed', max_error=max(errs), tolerance=eps,
                   exact_within_tolerance=max(errs) <= eps)
    except Exception as error:
        row.update(status='rejected_or_failed', error_type=type(error).__name__,
                   error=str(error)[:300])
    detail = (f'max_err={row["max_error"]:.2e}' if row['status'] == 'passed'
              else row.get('error', '')[:70])
    print(f'{name:18s} {str(dtype):16s} {row["status"]:20s} {detail}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'low-precision.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [run(name, factory, dtype) for name, factory, dtype in CASES]
    passed = sum(r['status'] == 'passed' for r in rows)
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed, rows=rows),
                                      indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
