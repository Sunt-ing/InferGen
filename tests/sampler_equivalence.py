'Sampler equivalence: incremental decode must be indistinguishable from the'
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
from tolerance import FP64  # noqa: E402

VOCAB, D, H, T = 32, 16, 2, 24
CAPTURE = 9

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

class ToyLM(nn.Module):

    def __init__(self, vocab=VOCAB, d=D, h=H, T=T):
        super().__init__()
        self.h = h
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, tok):
        n = tok.shape[0]
        x = self.emb(tok) + self.pos[:n]
        a = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(a).chunk(3, dim=-1)]
        q, k = rope(q), rope(k)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        i = torch.arange(n, device=tok.device)
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        a = self.ln2(x)
        return (x + self.out(F.gelu(self.fc(a)))) @ self.emb.weight.transpose(0, 1)

def apply_penalty(logits, history, penalty):
    if penalty == 1.0 or not history:
        return logits
    out = logits.clone()
    seen = torch.tensor(sorted(set(history)), device=logits.device)
    vals = out[seen]
    out[seen] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return out

def sample(logits, mode, gen, history, temperature=1.0, top_k=0, top_p=1.0,
           min_p=0.0, penalty=1.0):
    logits = apply_penalty(logits, history, penalty)
    if mode == 'greedy':
        return int(torch.argmax(logits))
    z = logits / max(temperature, 1e-6)
    if top_k > 0:
        kth = torch.topk(z, min(top_k, z.numel())).values[-1]
        z = torch.where(z < kth, torch.full_like(z, float('-inf')), z)
    probs = torch.softmax(z, dim=-1)
    if min_p > 0:
        probs = torch.where(probs < min_p * probs.max(), torch.zeros_like(probs), probs)
        probs = probs / probs.sum()
    if top_p < 1.0:
        sorted_p, idx = torch.sort(probs, descending=True)
        cutoff = torch.cumsum(sorted_p, dim=-1) - sorted_p > top_p
        sorted_p = torch.where(cutoff, torch.zeros_like(sorted_p), sorted_p)
        probs = torch.zeros_like(probs).scatter_(0, idx, sorted_p)
        probs = probs / probs.sum()
    return int(torch.multinomial(probs, 1, generator=gen))

def incremental_logits(program, token, cache):
    row = program.append(torch.tensor([token], dtype=torch.int64),
                         allow_unverified_numerics=True)
    cache.append(token)
    return row[-1]

def reference_logits(model, tokens):
    with torch.no_grad():
        return model(torch.tensor(tokens, dtype=torch.int64))[-1]

def decode(mode, steps, sampler, seed):
    torch.manual_seed(71)
    model = ToyLM().to(torch.float64).eval()
    prompt = [3, 7, 11, 5, 2, 9, 13, 4, 8]
    program = planning.synthesize_forward(
        model, torch.tensor(prompt[:CAPTURE], dtype=torch.int64), max_length=T,
        derived_only=True)
    with torch.no_grad():
        primed = program.append(torch.tensor(prompt[:CAPTURE], dtype=torch.int64),
                                allow_unverified_numerics=True)
    inc_cache = prompt[:CAPTURE]
    ref_tokens = prompt[:]
    gen_inc = torch.Generator().manual_seed(seed)
    gen_ref = torch.Generator().manual_seed(seed)
    inc_out, ref_out = [], []
    for _ in range(steps):
        lr = reference_logits(model, ref_tokens)
        if not torch.allclose(primed[-1], lr, atol=FP64.atol, rtol=FP64.rtol):
            return dict(diverge_at='logits', step=len(inc_out),
                        inc=primed[-1][:4].tolist(), ref=lr[:4].tolist())
        ti = sample(primed[-1], mode, gen_inc, inc_out, **sampler)
        tr = sample(lr, mode, gen_ref, ref_out, **sampler)
        if ti != tr:
            return dict(diverge_at='sample', step=len(inc_out), inc=ti, ref=tr)
        inc_out.append(ti)
        ref_out.append(tr)
        ref_tokens.append(tr)
        primed = program.append(torch.tensor([ti], dtype=torch.int64),
                                allow_unverified_numerics=True)
        inc_cache.append(ti)
    return dict(diverge_at=None, tokens=inc_out)

SAMPLERS = [
    ('greedy', dict(mode='greedy')),
    ('temperature_0.7', dict(mode='categorical', temperature=0.7)),
    ('temperature_1.3', dict(mode='categorical', temperature=1.3)),
    ('top_k_5', dict(mode='categorical', top_k=5)),
    ('top_p_0.9', dict(mode='categorical', top_p=0.9)),
    ('min_p_0.05', dict(mode='categorical', min_p=0.05)),
    ('penalty_1.3', dict(mode='categorical', penalty=1.3)),
    ('combined', dict(mode='categorical', temperature=0.8, top_k=10, top_p=0.95,
                      min_p=0.02, penalty=1.15)),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'sampler-equivalence.json')
    parser.add_argument('--steps', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for name, spec in SAMPLERS:
        mode = spec.pop('mode')
        result = decode(mode, args.steps, spec, seed=101)
        ok = result['diverge_at'] is None
        rows.append(dict(case=name, status='passed' if ok else 'failed', **result))
        print(f'{name:18s} {"passed" if ok else "FAILED"} '
              f'{result.get("tokens", result.get("diverge_at"))}'.replace(
                  '[', '[')[:100], flush=True)
    passed = sum(r['status'] == 'passed' for r in rows)
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed, rows=rows),
                                      indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
