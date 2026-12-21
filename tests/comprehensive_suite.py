'Comprehensive architecture coverage matrix.'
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
    q, k, v = proj.chunk(3, dim=-1)
    return split_heads(q, h), split_heads(k, h), split_heads(v, h)

def causal_mask(T, dtype, device):
    i = torch.arange(T, device=device)
    return i[:, None] >= i[None, :]

def rope_full(t, theta):
    h, T, Dh = t.shape
    half = Dh // 2
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    freq = theta ** (-torch.arange(half, dtype=t.dtype, device=t.device) / half)
    ang = pos[:, None] * freq[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi = t[..., :half], t[..., half:]
    return torch.cat([lo * cos - hi * sin, lo * sin + hi * cos], dim=-1)

def rope_partial(t, theta, frac=0.5):
    h, T, Dh = t.shape
    rot_dim = int(Dh * frac)
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    if rot_dim % 2 == 1:
        rot_dim -= 1
        t_pass = torch.cat([t[..., rot_dim:rot_dim+1], t_pass], dim=-1)
        t_rot = t[..., :rot_dim]
    half = rot_dim // 2
    pos = torch.arange(T, dtype=t.dtype, device=t.device)
    freq = theta ** (-torch.arange(half, dtype=t.dtype, device=t.device) / half)
    ang = pos[:, None] * freq[None, :]
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    lo, hi = t_rot[..., :half], t_rot[..., half:]
    rot = torch.cat([lo * cos - hi * sin, lo * sin + hi * cos], dim=-1)
    return torch.cat([rot, t_pass], dim=-1)

def alibi_bias(T, h, device):
    slopes = torch.pow(2, torch.linspace(-8 / h, -1, h, device=device))
    pos = torch.arange(T, device=device)
    rel = pos[:, None] - pos[None, :]
    return slopes[:, None, None] * rel

def attend(q, k, v, h, D, T, bias=None):
    s = q @ k.transpose(-2, -1) / (D // h) ** 0.5
    if bias is not None:
        s = s + bias
    s = s.masked_fill(~causal_mask(T, s.dtype, s.device), float('-inf'))
    return torch.softmax(s, dim=-1) @ v

class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.w

def gelu_approx(x):
    return 0.5 * x * (1 + torch.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))

def relu_squared(x):
    return F.relu(x) ** 2

def make_block(arch, d=8, h=2, T=17, **kw):
    if arch == 'gpt2_standard':
        return Gpt2Standard(d, h, T)
    elif arch == 'llama_standard':
        return LlamaStandard(d, h)
    elif arch == 'llama_gqa':
        return LlamaGqa(d, hq=4, hkv=2)
    elif arch == 'phi_partial_rope':
        return PhiPartialRope(d, h)
    elif arch == 'gemma_qknorm':
        return GemmaQkNorm(d, h, T)
    elif arch == 'falcon_parallel':
        return FalconParallel(d, h, T)
    elif arch == 'mpt_alibi':
        return MptAlibi(d, h)
    elif arch == 'neox_parallel':
        return NeoxParallel(d, h, T)
    elif arch == 'bloom_alibi':
        return BloomAlibi(d, h)
    elif arch == 'opt_standard':
        return OptStandard(d, h, T)
    elif arch == 'qwen_rope':
        return QwenRope(d, h)
    elif arch == 'mistral_gqa':
        return MistralGqa(d, hq=4, hkv=2)
    else:
        raise ValueError(f'Unknown arch: {arch}')

class Gpt2Standard(nn.Module):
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

class LlamaStandard(nn.Module):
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
        q, k = rope_full(q, self.theta), rope_full(k, self.theta)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.ln2(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class LlamaGqa(nn.Module):
    def __init__(self, d=8, hq=4, hkv=2, theta=10000.0):
        super().__init__()
        self.hq, self.hkv, self.theta = hq, hkv, theta
        self.ln1, self.ln2 = RMSNorm(d), RMSNorm(d)
        self.q, self.kv = nn.Linear(d, d), nn.Linear(d, 2 * (d // hq) * hkv)
        self.proj = nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q = split_heads(self.q(n), self.hq)
        k, v = [split_heads(t, self.hkv) for t in self.kv(n).chunk(2, dim=-1)]
        q, k = rope_full(q, self.theta), rope_full(k, self.theta)
        rep = self.hq // self.hkv
        k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        x = x + self.proj(merge_heads(attend(q, k, v, self.hq, D, T)))
        n = self.ln2(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class PhiPartialRope(nn.Module):
    def __init__(self, d=8, h=2, theta=10000.0, rot_frac=0.5):
        super().__init__()
        self.h, self.theta, self.rot_frac = h, theta, rot_frac
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        q, k = rope_partial(q, self.theta, self.rot_frac), rope_partial(k, self.theta, self.rot_frac)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class GemmaQkNorm(nn.Module):
    def __init__(self, d=8, h=2, T=17):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln1, self.ln2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.q_norm, self.k_norm = RMSNorm(d // h), RMSNorm(d // h)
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

class FalconParallel(nn.Module):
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

class MptAlibi(nn.Module):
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
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T, bias)))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class NeoxParallel(nn.Module):
    def __init__(self, d=8, h=2, T=17, theta=10000.0):
        super().__init__()
        self.h, self.theta = h, theta
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        q, k = rope_full(q, self.theta), rope_full(k, self.theta)
        attn = self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        mlp = self.out(F.gelu(self.fc(n)))
        return x + attn + mlp

class BloomAlibi(nn.Module):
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
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T, bias)))
        n = self.ln2(x)
        return x + self.out(F.gelu(self.fc(n)))

class OptStandard(nn.Module):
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
        return x + self.out(relu_squared(self.fc(n)))

class QwenRope(nn.Module):
    def __init__(self, d=8, h=2, theta=10000.0):
        super().__init__()
        self.h, self.theta = h, theta
        self.ln1, self.ln2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        q, k = rope_full(q, self.theta), rope_full(k, self.theta)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

class MistralGqa(nn.Module):
    def __init__(self, d=8, hq=4, hkv=2, theta=10000.0):
        super().__init__()
        self.hq, self.hkv, self.theta = hq, hkv, theta
        self.ln1, self.ln2 = RMSNorm(d), RMSNorm(d)
        self.q, self.kv = nn.Linear(d, d), nn.Linear(d, 2 * (d // hq) * hkv)
        self.proj = nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q = split_heads(self.q(n), self.hq)
        k, v = [split_heads(t, self.hkv) for t in self.kv(n).chunk(2, dim=-1)]
        q, k = rope_full(q, self.theta), rope_full(k, self.theta)
        rep = self.hq // self.hkv
        k, v = k.repeat_interleave(rep, 0), v.repeat_interleave(rep, 0)
        x = x + self.proj(merge_heads(attend(q, k, v, self.hq, D, T)))
        n = self.ln2(x)
        return x + self.out(F.silu(self.fc(n)))

SINGLE_BLOCK_ARCHS = [
    'gpt2_standard', 'llama_standard', 'llama_gqa', 'phi_partial_rope',
    'gemma_qknorm', 'falcon_parallel', 'mpt_alibi', 'neox_parallel',
    'bloom_alibi', 'opt_standard', 'qwen_rope', 'mistral_gqa',
]

STACK_CONFIGS = [
    ('gpt2_2L', 'gpt2_standard', 2),
    ('gpt2_4L', 'gpt2_standard', 4),
    ('llama_2L', 'llama_standard', 2),
    ('llama_4L', 'llama_standard', 4),
    ('mistral_2L', 'mistral_gqa', 2),
]

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(case_id, dtype, T=17, capture=9):
    if case_id in SINGLE_BLOCK_ARCHS:
        arch, layers = case_id, 1
    else:
        for name, base, n in STACK_CONFIGS:
            if name == case_id:
                arch, layers = base, n
                break
        else:
            raise ValueError(f'Unknown case: {case_id}')

    torch.manual_seed(17)
    if layers == 1:
        model = make_block(arch).to(dtype).eval()
    else:
        model = nn.Sequential(*[make_block(arch) for _ in range(layers)]).to(dtype).eval()

    row = dict(case=case_id, arch=arch, layers=layers, dtype=str(dtype))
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

    print(f'{case_id:20s} {layers}L {str(dtype):15s} {row["status"]:20s} '
          f'{row.get("error","")[:80]}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'comprehensive-coverage.json')
    parser.add_argument('--cases', nargs='*', default=None)
    parser.add_argument('--dtype', default='float64')
    args = parser.parse_args()
    torch.set_num_threads(1)

    all_cases = SINGLE_BLOCK_ARCHS + [name for name, _, _ in STACK_CONFIGS]
    cases = args.cases or all_cases
    dtype = getattr(torch, args.dtype)

    rows = [run(c, dtype) for c in cases]
    passed = sum(r['status'] == 'passed' for r in rows)

    payload = dict(
        case_count=len(rows),
        passed=passed,
        dtype=args.dtype,
        architecture_families=len(set(r['arch'] for r in rows)),
        rows=rows
    )
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed,
                          families=payload['architecture_families'])))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
