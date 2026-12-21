"""Reduced-scale NanoGPT topology fixture for compiler mechanism checks.

Transcribed from the 11-layer topology in KellerJordan/modded-nanogpt
(track_1_short/model/gpt.py at commit 4ea6b937337a4889b8cfe3f38a93d120048d8f71)
and scaled down to plain PyTorch at test scale (dim=16, 24,435 parameters);
no trained checkpoint weights are loaded.

Upstream MIT License notice:
Copyright (c) 2024 Keller Jordan

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

NUM_LAYERS = 11
NO_ATTN_LAYERS = (4, 6, 7, 9)
NO_MLP_LAYERS = (7,)
ATTN_LAYERS = tuple(index for index in range(NUM_LAYERS) if index not in NO_ATTN_LAYERS)
LONG_WINDOW_LAYERS = (3, 10)
WIDE_QK_LAYERS = LONG_WINDOW_LAYERS
HALF_V_LAYERS = (1, 8)
VALUE_EMBED_LAYERS = (1, 2, 8, 10)
VALUE_EMBED_GATE_LAYERS = (1, 2, 8)
CACHE_LAYERS = (3, 7)
SKIP_SOURCE, SKIP_TARGET = 3, 6
XSA_LAYERS = (1, 3)
X0_INJECT_LAYERS = (0, 1, 2, 4, 5, 7)
BIGRAM_INJECT_LAYERS = (0, 1, 4, 5, 9)
POST_GATE_LAYER = 4
PARALLEL_MLP_LAYER = 8
MUDD_GROUPS = 4

DIM, HEADS, TOKENS, VOCAB = 16, 2, 96, 97
SHORT_WINDOW, LONG_WINDOW = 16, 64
NARROW_QK, WIDE_QK = 8, 16
FULL_V, HALF_V = 8, 4

def qk_width(layer):
    return WIDE_QK if layer in WIDE_QK_LAYERS else NARROW_QK

def v_width(layer):
    return HALF_V if layer in HALF_V_LAYERS else FULL_V

class Attention(nn.Module):

    def __init__(self, dim, layer):
        super().__init__()
        self.layer = layer
        self.qk = qk_width(layer)
        self.v = v_width(layer)
        self.window = LONG_WINDOW if layer in LONG_WINDOW_LAYERS else SHORT_WINDOW
        self.offset = 3 if layer in LONG_WINDOW_LAYERS else 0
        self.q = nn.Linear(dim, HEADS * self.qk, bias=False)
        self.k = nn.Linear(dim, HEADS * self.qk, bias=False)
        self.v_proj = nn.Linear(dim, HEADS * self.v, bias=False)
        self.o = nn.Linear(HEADS * self.v, dim, bias=False)
        self.rope = nn.Parameter(torch.randn(self.qk // 2) * 0.02)
        self.value_gate = nn.Parameter(torch.zeros(HEADS)) if layer in VALUE_EMBED_GATE_LAYERS else None
        self.xsa = nn.Parameter(torch.full((HEADS,), 0.1)) if layer in XSA_LAYERS else None
        self.gate = nn.Parameter(torch.zeros(HEADS))

    def forward(self, x, value_embed=None):
        length = x.shape[0]
        q = self.q(self_norm(x)).view(length, HEADS, self.qk)
        k = self.k(self_norm(x)).view(length, HEADS, self.qk)
        v = self.v_proj(self_norm(x)).view(length, HEADS, self.v)
        positions = torch.arange(length, dtype=x.dtype).unsqueeze(1)
        angle = positions / (10000.0 ** (torch.arange(self.qk // 2, dtype=x.dtype) / (self.qk // 2)))
        angle = angle * (1.0 + self.rope)
        cos, sin = angle.cos(), angle.sin()
        q = torch.cat([q[..., :self.qk // 2] * cos.unsqueeze(1) - q[..., self.qk // 2:] * sin.unsqueeze(1),
                       q[..., self.qk // 2:] * cos.unsqueeze(1) + q[..., :self.qk // 2] * sin.unsqueeze(1)], dim=-1)
        k = torch.cat([k[..., :self.qk // 2] * cos.unsqueeze(1) - k[..., self.qk // 2:] * sin.unsqueeze(1),
                       k[..., self.qk // 2:] * cos.unsqueeze(1) + k[..., :self.qk // 2] * sin.unsqueeze(1)], dim=-1)
        if value_embed is not None:
            injected = value_embed[:length, :HEADS * self.v].view(length, HEADS, self.v)
            gate = self.value_gate if self.value_gate is not None else torch.ones(HEADS, dtype=x.dtype)
            v = v + injected * torch.sigmoid(gate).view(1, HEADS, 1)
        index = torch.arange(length, device=x.device)
        allowed = ((index[:, None] >= index[None, :])
                   & (index[:, None] - index[None, :] < self.window - self.offset))
        qh, kh, vh = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.qk)
        scores = scores.masked_fill(~allowed, float('-inf'))
        out = (torch.softmax(scores, dim=-1) @ vh).transpose(0, 1)
        if self.xsa is not None:
            out = out - torch.sigmoid(self.xsa).view(1, HEADS, 1) * v
        head_gate = torch.sigmoid(self.gate)
        return (out.reshape(length, HEADS, self.v) * head_gate.view(1, HEADS, 1)).reshape(length, HEADS * self.v) @ self.o.weight.t()

def self_norm(x):
    return F.rms_norm(x, (x.shape[-1],))

class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.up = nn.Linear(dim, 2 * dim, bias=False)
        self.down = nn.Linear(2 * dim, dim, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))

class Block(nn.Module):

    def __init__(self, dim, layer):
        super().__init__()
        self.layer = layer
        self.attn = Attention(dim, layer) if layer in ATTN_LAYERS else None
        self.mlp = None if layer in NO_MLP_LAYERS else MLP(dim)
        self.parallel_mlp = MLP(dim) if layer == PARALLEL_MLP_LAYER else None
        self.resid = nn.Parameter(torch.ones(()))

    def forward(self, x, cache, value_embed=None):
        if self.attn is not None:
            x = x + self.attn(x, value_embed)
        if self.mlp is not None:
            x = x + self.mlp(x)
        if self.parallel_mlp is not None:
            x = x + self.parallel_mlp(x)
        if self.layer in CACHE_LAYERS:
            cache[self.layer] = x
        if self.layer == SKIP_TARGET:
            x = x + cache[SKIP_SOURCE]
        return x * self.resid

class ModdedNanoGPT(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.bigram = nn.Embedding(VOCAB, DIM)
        self.value_embed = nn.Embedding(VOCAB, HEADS * FULL_V) if VALUE_EMBED_LAYERS else None
        self.blocks = nn.ModuleList(Block(DIM, layer) for layer in range(NUM_LAYERS))
        self.pre_gate = nn.Linear(DIM, 2 * NUM_LAYERS, bias=True)
        self.post_gate = nn.Linear(DIM, 2 * NUM_LAYERS, bias=True)
        self.mudd_delta = nn.Parameter(torch.zeros(MUDD_GROUPS, DIM // MUDD_GROUPS))
        self.softcap = 15.0

    def forward(self, tokens):
        x0 = self_norm(self.embed(tokens))
        bigram = self.bigram(tokens)
        x = x0 + bigram
        cache = {}
        pre = torch.sigmoid(self.pre_gate(x0)) * 2.0
        post = torch.sigmoid(self.post_gate(x0)) * 2.0
        value_embed = self.value_embed(tokens) if self.value_embed is not None else None
        for layer, block in enumerate(self.blocks):
            gate = post if layer >= POST_GATE_LAYER else pre
            if layer in X0_INJECT_LAYERS:
                x = x + x0 * gate[:, 2 * layer].unsqueeze(-1)
            if layer in BIGRAM_INJECT_LAYERS:
                x = x + bigram * gate[:, 2 * layer + 1].unsqueeze(-1)
            x = block(x, cache, value_embed)
        mixed = x + cache[SKIP_SOURCE] * 0.5 + cache[7] * 0.5
        length = mixed.shape[0]
        groups = mixed.view(length, MUDD_GROUPS, DIM // MUDD_GROUPS)
        scaled = groups * torch.sigmoid(self.mudd_delta).view(1, MUDD_GROUPS, DIM // MUDD_GROUPS)
        mixed = mixed + scaled.reshape(length, DIM)
        logits = self.embed.weight @ self_norm(mixed).transpose(0, 1)
        return self.softcap * torch.tanh(logits.transpose(0, 1) / self.softcap)

def build():
    torch.manual_seed(37)
    model = ModdedNanoGPT().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.mul_(1.0)
    return model

class Driver(nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens):
        return self.model(tokens)

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', type=Path, default=HERE / 'modded-nanogpt-plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)

    model = build()
    driver = Driver(model).eval()
    tokens = torch.arange(TOKENS, dtype=torch.int64) % VOCAB
    with torch.no_grad():
        reference = driver(tokens)
    record = {'model': 'modded-nanogpt topology at test scale',
              'evidence_scope': {'kind': 'handwritten-reduced-mechanism-fixture',
                                 'trained_checkpoint_loaded': False,
                                 'automatic_full_model_support': False,
                                 'model_rewritten_for_compiler': True},
              'topology': {'layers': NUM_LAYERS, 'dim': DIM, 'tokens': TOKENS, 'vocab': VOCAB,
                           'no_attn': list(NO_ATTN_LAYERS), 'no_mlp': list(NO_MLP_LAYERS),
                           'long_window': list(LONG_WINDOW_LAYERS),
                           'wide_qk': list(WIDE_QK_LAYERS), 'half_v': list(HALF_V_LAYERS),
                           'value_embed': list(VALUE_EMBED_LAYERS),
                           'cache': list(CACHE_LAYERS), 'xsa': list(XSA_LAYERS)},
              'params': sum(p.numel() for p in model.parameters()),
              'forward_shape': list(reference.shape),
              'finite': bool(torch.isfinite(reference).all())}

    from infergen import planning
    numeric_ok = False
    try:
        program = planning.synthesize_forward(driver, tokens.clone(), max_length=TOKENS,
                                              derived_only=True)
    except Exception as error:
        record.update(verdict='refused', stage='synthesize',
                      blocker=f'{type(error).__name__}: {error}'[:400])
    else:
        described = program.describe()
        record.update(verdict='derived', mode=described.get('mode'),
                      retention=program.retention() if hasattr(program, 'retention') else None)
        program.reset()
        with torch.no_grad():
            actual = torch.cat([program.append(tokens[t:t + 16].contiguous(),
                                               allow_unverified_numerics=True)
                                for t in range(0, TOKENS, 16)])
        program.reset()
        with torch.no_grad():
            stepwise = torch.cat([program.append(tokens[t:t + 1].contiguous(),
                                                 allow_unverified_numerics=True)
                                  for t in range(TOKENS)])
        stepwise_err = float((stepwise - reference).abs().max())
        record['stepwise_max_abs'] = stepwise_err
        schedule = described.get('schedule') or []
        record['schedule_kinds'] = sorted({entry['kind'] for entry in schedule})
        retention = program.retention() if hasattr(program, 'retention') else None
        if isinstance(retention, dict):
            kinds = {}
            for entry in retention.get('items') or []:
                label = entry.get('kind') if isinstance(entry, dict) else None
                kinds[label] = kinds.get(label, 0) + 1
            record['retention'] = {
                'items': len(retention.get('items') or []),
                'kinds': kinds,
                'bounded': retention.get('bounded'),
                'truncatable': retention.get('truncatable'),
                'block_truncatable': retention.get('block_truncatable'),
                'block': retention.get('block'),
                'block_source': retention.get('block_source'),
                'growth': retention.get('growth'),
                'length_bound_items': len(retention.get('length_bound_items') or []),
                'shared_slots': retention.get('shared_slots')}
        scale = reference.abs().max().clamp(min=1.0)
        chunk_err = float((actual - reference).abs().max())
        record['max_abs'] = chunk_err
        record['max_rel_error'] = chunk_err / float(scale)
        numeric_ok = (
            bool(torch.isfinite(actual).all()) and bool(torch.isfinite(stepwise).all())
            and chunk_err <= 1e-4 and stepwise_err <= 1e-4
        )
        record['numeric_ok'] = numeric_ok
    ok = record['verdict'] == 'derived' and numeric_ok
    record['case_count'] = 1
    record['passed'] = 1 if ok else 0
    args.output.write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({key: record[key] for key in ('verdict', 'stage', 'params')
                      if key in record} | {'max_rel_error': record.get('max_rel_error'), 'numeric_ok': numeric_ok}))
    return 0 if ok else 1

if __name__ == '__main__':
    raise SystemExit(main())
