'Derived cache plan versus a hand-written incremental decode.'
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE))

from infergen.compiler.analysis import cache_plan
from infergen import planning
from extended_suite import Gpt2Block, merge_heads, qkv_heads, split_heads
from fallback_families import MambaScan, Moe
from linear_kda import LinearKda
from sliding_window import WindowAttn, merge_heads as window_merge, split_heads as window_split
from yoco import Yoco, YocoShared, merge_heads as yoco_merge, split_heads as yoco_split
from shared_prefix import Gpt2SharedPrefix
from tolerance import FP64  # noqa: E402

BLOCK_ROWS = (16, 8)

REPEATS = 5

FP64_TOL = FP64.rtol

def softmax_last(scores):
    return torch.softmax(scores, dim=-1)

class Counters:

    def __init__(self):
        self.computed = 0
        self.read = 0

    def push(self, tensor, reads=()):
        self.computed += tensor.numel()
        for cache in reads:
            self.read += sum(part.numel() for part in cache)
        return tensor

class Gpt2Manual:

    def __init__(self, model):
        self.m = model
        self.k, self.v = [], []

    def step(self, row, position):
        counter = Counters()
        m = self.m
        x = row + m.pos[position:position + 1]
        n = m.ln1(x)
        q, k, v = [counter.push(t) for t in qkv_heads(m.qkv(n), m.h)]
        self.k.append(k)
        self.v.append(v)
        keys, values = torch.cat(self.k, dim=1), torch.cat(self.v, dim=1)
        scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (x.shape[-1] // m.h) ** 0.5
        out = counter.push(softmax_last(scores) @ values, (values,))
        x = x + m.proj(merge_heads(out))
        n = m.ln2(x)
        from extended_suite import gelu_approx
        computed = counter.push(x + m.out(gelu_approx(m.fc(n))))
        return computed, counter

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

class Gpt2SharedPrefixManual:

    def __init__(self, model):
        self.m = model
        self.k, self.v = [], []
        self.pk, self.pv = [], []

    def step(self, row, position):
        counter = Counters()
        m = self.m
        x = row + m.pos[position:position + 1]
        n = m.ln1(x)
        q, k, v = [counter.push(t) for t in qkv_heads(m.qkv(n), m.h)]
        self.k.append(k)
        self.v.append(v)
        keys, values = torch.cat(self.k, dim=1), torch.cat(self.v, dim=1)
        scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (x.shape[-1] // m.h) ** 0.5
        out = counter.push(softmax_last(scores) @ values, (values,))
        x = x + m.proj(merge_heads(out))
        pk, pv = [split_heads(t, m.h) for t in m.prefix_kv(m.ln_prefix(n)).chunk(2, dim=-1)]
        self.pk.append(pk)
        self.pv.append(pv)
        pkeys, pvalues = torch.cat(self.pk, dim=1), torch.cat(self.pv, dim=1)
        for query, proj in zip(m.cross_q, m.cross_proj):
            cq = counter.push(split_heads(query(n), m.h))
            cs = counter.push(cq @ pkeys.transpose(-2, -1), (pkeys, pvalues)) / (x.shape[-1] // m.h) ** 0.5
            x = x + proj(merge_heads(counter.push(softmax_last(cs) @ pvalues, (pvalues,))))
        n = m.ln2(x)
        from extended_suite import gelu_approx
        computed = counter.push(x + m.out(gelu_approx(m.fc(n))))
        return computed, counter

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v + self.pk + self.pv)

class YocoManual:

    def __init__(self, model):
        self.m = model
        self.self_k = [[] for _ in model.self_layers]
        self.self_v = [[] for _ in model.self_layers]
        self.y_history = []
        self.cross_k = [[] for _ in model.cross_layers]
        self.cross_v = [[] for _ in model.cross_layers]
        self.total = None

    def step(self, row, position):
        counter = Counters()
        y = row
        for index, layer in enumerate(self.m.self_layers):
            n = layer.ln1(y)
            q, k, v = [counter.push(t) for t in
                       (yoco_split(part, layer.h) for part in layer.qkv(n).chunk(3, dim=-1))]
            self.self_k[index].append(k)
            self.self_v[index].append(v)
            keys = torch.cat(self.self_k[index], dim=1)
            values = torch.cat(self.self_v[index], dim=1)
            scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (y.shape[-1] // layer.h) ** 0.5
            y = y + layer.proj(yoco_merge(counter.push(softmax_last(scores) @ values, (values,))))
            n = layer.ln2(y)
            y = y + layer.down(F.silu(layer.gate(n)) * layer.up(n))
        self.y_history.append(y)
        x = row
        for index, layer in enumerate(self.m.cross_layers):
            nq = layer.ln_q(x)
            nkv = layer.ln_kv(y)
            q = yoco_split(layer.q(nq), layer.h)
            k, v = [yoco_split(t, layer.h) for t in layer.kv(nkv).chunk(2, dim=-1)]
            self.cross_k[index].append(k)
            self.cross_v[index].append(v)
            keys = torch.cat(self.cross_k[index], dim=1)
            values = torch.cat(self.cross_v[index], dim=1)
            scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (x.shape[-1] // layer.h) ** 0.5
            x = x + layer.proj(yoco_merge(counter.push(softmax_last(scores) @ values, (values,))))
            n = layer.ln_mlp(x)
            x = x + layer.down(F.silu(layer.gate(n)) * layer.up(n))
        self.total = x if self.total is None else self.total + x
        return counter.push(self.total.clone()), counter

    def nbytes(self):
        parts = [t for group in (self.self_k, self.self_v, self.cross_k, self.cross_v)
                 for lane in group for t in lane]
        parts += self.y_history
        if self.total is not None:
            parts.append(self.total)
        return sum(t.numel() * t.element_size() for t in parts)

class YocoSharedManual:

    def __init__(self, model):
        self.m = model
        self.self_k = [[] for _ in model.self_layers]
        self.self_v = [[] for _ in model.self_layers]
        self.k, self.v = [], []
        self.total = None

    def step(self, row, position):
        counter = Counters()
        m = self.m
        y = row
        for index, layer in enumerate(m.self_layers):
            n = layer.ln1(y)
            q, k, v = [counter.push(t) for t in
                       (yoco_split(part, layer.h) for part in layer.qkv(n).chunk(3, dim=-1))]
            self.self_k[index].append(k)
            self.self_v[index].append(v)
            keys = torch.cat(self.self_k[index], dim=1)
            values = torch.cat(self.self_v[index], dim=1)
            scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (y.shape[-1] // layer.h) ** 0.5
            y = y + layer.proj(yoco_merge(counter.push(softmax_last(scores) @ values, (values,))))
            n = layer.ln2(y)
            y = y + layer.down(F.silu(layer.gate(n)) * layer.up(n))
        k, v = [counter.push(t) for t in
                (yoco_split(part, m.h) for part in m.kv(m.ln_kv(y)).chunk(2, dim=-1))]
        self.k.append(k)
        self.v.append(v)
        keys, values = torch.cat(self.k, dim=1), torch.cat(self.v, dim=1)
        x = row
        for layer in m.cross_layers:
            q = yoco_split(layer.q(layer.ln_q(x)), layer.h)
            scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (x.shape[-1] // layer.h) ** 0.5
            x = x + layer.proj(yoco_merge(counter.push(softmax_last(scores) @ values, (values,))))
            n = layer.ln_mlp(x)
            x = x + layer.down(F.silu(layer.gate(n)) * layer.up(n))
        self.total = x if self.total is None else self.total + x
        return counter.push(self.total.clone()), counter

    def nbytes(self):
        parts = [t for group in (self.self_k, self.self_v) for lane in group for t in lane]
        parts += self.k + self.v
        if self.total is not None:
            parts.append(self.total)
        return sum(t.numel() * t.element_size() for t in parts)

class WindowManual:

    def __init__(self, model):
        self.m = model
        self.k, self.v = [], []
        self.total = None

    def step(self, row, position):
        counter = Counters()
        m = self.m
        n = m.ln1(row)
        q, k, v = [counter.push(t) for t in
                   (window_split(part, m.h) for part in m.qkv(n).chunk(3, dim=-1))]
        self.k.append(k)
        self.v.append(v)
        del self.k[:-m.w], self.v[:-m.w]
        keys = torch.cat(self.k, dim=1)
        values = torch.cat(self.v, dim=1)
        scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (row.shape[-1] // m.h) ** 0.5
        x = row + m.proj(window_merge(counter.push(softmax_last(scores) @ values, (values,))))
        n = m.ln2(x)
        out = x + m.out(F.gelu(m.fc(n)))
        self.total = out if self.total is None else self.total + out
        return counter.push(self.total.clone()), counter

    def nbytes(self):
        parts = self.k + self.v + ([self.total] if self.total is not None else [])
        return sum(t.numel() * t.element_size() for t in parts)

class MambaManual:

    def __init__(self, model):
        self.m = model
        self.u_rows = []
        self.cum = None
        self.weighted = None
        self.total = None

    def step(self, row, position):
        counter = Counters()
        m = self.m
        u, gate = [counter.push(t) for t in m.in_proj(row).chunk(2, dim=-1)]
        self.u_rows.append(u)
        del self.u_rows[:-m.k]
        conv = None
        for lag in range(m.k):
            index = len(self.u_rows) - 1 - lag
            source = self.u_rows[index] if index >= 0 else torch.zeros_like(u)
            weight = m.conv_w[:, m.k - 1 - lag:m.k - lag].t()
            term = counter.push(source * weight, (source,))
            conv = term if conv is None else counter.push(conv + term)
        u = F.silu(conv)
        proj = m.x_proj(u)
        dt = F.softplus(m.dt_proj(proj[:, :1]))
        B = proj[:, 1:1 + m.n]
        C = proj[:, 1 + m.n:1 + 2 * m.n]
        A = -torch.exp(m.A_log)
        decay = counter.push(dt[:, :, None] * A[None])
        self.cum = decay if self.cum is None else counter.push(self.cum + decay, (self.cum,))
        dBu = counter.push((dt[:, :, None] * B[:, None, :]) * u[:, :, None])
        term = counter.push(torch.exp(-self.cum) * dBu, (self.cum,))
        self.weighted = term if self.weighted is None else counter.push(self.weighted + term, (self.weighted,))
        h = counter.push(torch.exp(self.cum) * self.weighted, (self.cum, self.weighted))
        y = counter.push((h * C[:, None, :]).sum(-1), (h,)) + m.D * u
        out = row + m.out_proj(counter.push(y * F.silu(gate)))
        self.total = out if self.total is None else counter.push(self.total + out, (self.total,))
        return counter.push(self.total.clone()), counter

    def nbytes(self):
        state = 0
        for tensor in (self.cum, self.weighted, self.total):
            if tensor is not None:
                state += tensor.numel() * tensor.element_size()
        state += sum(t.numel() * t.element_size() for t in self.u_rows)
        return state

class LinearKdaManual:

    def __init__(self, model):
        self.m = model
        self.S = None
        self.total = None

    def step(self, row, position):
        counter = Counters()
        m = self.m
        q, k = [counter.push(t) for t in m.qk(row).chunk(2, dim=-1)]
        v = counter.push(m.v(row))
        a = counter.push(m.decay(row))
        outer = counter.push(k[:, :, None] * v[:, None, :])
        self.S = (outer if self.S is None
                  else counter.push(a[:, :, None] * self.S + outer, (self.S,)))
        o = counter.push((q[:, :, None] * self.S).sum(dim=1), (self.S,))
        out = row + m.out(counter.push(o))
        self.total = out if self.total is None else counter.push(self.total + out, (self.total,))
        return counter.push(self.total.clone()), counter

    def nbytes(self):
        state = 0
        for tensor in (self.S, self.total):
            if tensor is not None:
                state += tensor.numel() * tensor.element_size()
        return state

class Mamba2Inplace(nn.Module):

    def __init__(self, d=16, dstate=8, dconv=4):
        super().__init__()
        self.d, self.n, self.k = d, dstate, dconv
        self.in_proj = nn.Linear(d, 2 * d)
        self.conv_w = nn.Parameter(torch.randn(d, dconv) * 0.1)
        self.x_proj = nn.Linear(d, 2 * dstate + 1)
        self.dt_proj = nn.Linear(1, d)
        self.A_log = nn.Parameter(torch.randn(d, dstate) * 0.1 - 1.0)
        self.D = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Linear(d, d)

    def forward(self, x):
        Tn, d = x.shape
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        pad = F.pad(u.t(), (self.k - 1, 0))
        conv = pad[:, 0:Tn] * self.conv_w[:, 0:1]
        for j in range(1, self.k):
            conv = conv + pad[:, j:j + Tn] * self.conv_w[:, j:j + 1]
        u = F.silu(conv.t())
        proj = self.x_proj(u)
        dt = F.softplus(self.dt_proj(proj[:, :1]))
        B = proj[:, 1:1 + self.n]
        C = proj[:, 1 + self.n:1 + 2 * self.n]
        A = -torch.exp(self.A_log)
        cum = torch.cumsum(dt[:, :, None] * A[None], dim=0)
        scale = torch.exp(cum)
        dBu = (dt[:, :, None] * B[:, None, :]) * u[:, :, None]
        w = torch.cumsum(dBu / scale, dim=0)
        y = (scale * w * C[:, None, :]).sum(-1) + self.D * u
        return torch.cumsum(x + self.out_proj(y * F.silu(gate)), dim=0)

class Mamba2InplaceManual:

    def __init__(self, model):
        self.m = model
        self.u_rows = []
        self.scale = None
        self.w = None
        self.total = None

    def step(self, row, position):
        counter = Counters()
        m = self.m
        u, gate = [counter.push(t) for t in m.in_proj(row).chunk(2, dim=-1)]
        self.u_rows.append(u)
        del self.u_rows[:-m.k]
        conv = None
        for lag in range(m.k):
            index = len(self.u_rows) - 1 - lag
            source = self.u_rows[index] if index >= 0 else torch.zeros_like(u)
            weight = m.conv_w[:, m.k - 1 - lag:m.k - lag].t()
            term = counter.push(source * weight, (source,))
            conv = term if conv is None else counter.push(conv + term)
        u = F.silu(conv)
        proj = m.x_proj(u)
        dt = F.softplus(m.dt_proj(proj[:, :1]))
        B = proj[:, 1:1 + m.n]
        C = proj[:, 1 + m.n:1 + 2 * m.n]
        A = -torch.exp(m.A_log)
        step_scale = torch.exp(dt[:, :, None] * A[None])
        self.scale = step_scale if self.scale is None else counter.push(self.scale * step_scale, (self.scale,))
        add = counter.push((dt[:, :, None] * B[:, None, :]) * u[:, :, None] / self.scale)
        self.w = add if self.w is None else counter.push(self.w + add, (self.w,))
        h = counter.push(self.scale * self.w, (self.scale, self.w))
        y = counter.push((h * C[:, None, :]).sum(-1), (h,)) + m.D * u
        out = row + m.out_proj(counter.push(y * F.silu(gate)))
        self.total = out if self.total is None else counter.push(self.total + out, (self.total,))
        return counter.push(self.total.clone()), counter

    def nbytes(self):
        state = 0
        for tensor in (self.scale, self.w, self.total):
            if tensor is not None:
                state += tensor.numel() * tensor.element_size()
        state += sum(t.numel() * t.element_size() for t in self.u_rows)
        return state

LONG_T = 256

class MoeManual:

    def __init__(self, model):
        self.m = model
        self.k, self.v = [], []
        self.total = None

    def step(self, row, position):
        counter = Counters()
        m = self.m
        n = m.ln(row)
        q, k, v = [counter.push(t) for t in
                   (split_heads(part, m.h) for part in m.qkv(n).chunk(3, dim=-1))]
        self.k.append(k)
        self.v.append(v)
        keys = torch.cat(self.k, dim=1)
        values = torch.cat(self.v, dim=1)
        scores = counter.push(q @ keys.transpose(-2, -1), (keys, values)) / (row.shape[-1] // m.h) ** 0.5
        x = row + m.proj(merge_heads(counter.push(softmax_last(scores) @ values, (values,))))
        choice = torch.argmax(m.router(n), dim=-1)
        mixed = counter.push((choice == torch.arange(m.e).unsqueeze(0)).to(n.dtype).transpose(0, 1)
                             .unsqueeze(-1) * torch.stack([e(n) for e in m.experts])
                             ).sum(dim=0)
        out = x + mixed
        self.total = out if self.total is None else self.total + out
        return counter.push(self.total.clone()), counter

    def nbytes(self):
        parts = self.k + self.v + ([self.total] if self.total is not None else [])
        return sum(t.numel() * t.element_size() for t in parts)

CASES = [
    ('gpt2_kv', lambda: Gpt2Block(d=8, h=2, T=96), 8, Gpt2Manual, FP64_TOL),
    ('gpt2_shared_prefix', lambda: Gpt2SharedPrefix(d=8, h=2, T=96), 8,
     Gpt2SharedPrefixManual, FP64_TOL),
    ('yoco_perlayer_kv', lambda: Yoco(16, 4, 2, 2), 16, YocoManual, FP64_TOL),
    ('yoco_shared_kv', lambda: YocoShared(16, 4, 2, 2), 16, YocoSharedManual, FP64_TOL),
    ('mamba_recurrence', lambda: MambaScan(16, 8, 4), 16, MambaManual, FP64_TOL),
    ('mamba2_inplace', lambda: Mamba2Inplace(16, 8, 4), 16, Mamba2InplaceManual, FP64_TOL),
    ('window_truncated', lambda: WindowAttn(16, 4, 4), 16, WindowManual, FP64_TOL),
    ('linear_kda_inplace', lambda: LinearKda(16, 8), 16, LinearKdaManual, FP64_TOL),
    ('moe_routing', lambda: Moe(d=16, h=4, experts=4), 16, MoeManual, FP64_TOL),
]

class BlockDiffusion(nn.Module):

    def __init__(self, d=8, block=4, steps=3):
        super().__init__()
        self.block, self.steps = block, steps
        self.embed = nn.Embedding(97, d)
        self.mix = nn.Linear(d, d, bias=False)
        self.read = nn.Linear(d, d, bias=False)
        self.register_buffer('excluded', torch.tensor(torch.finfo(torch.float32).min))

    def forward(self, tokens):
        hidden = self.embed(tokens)
        ids = torch.arange(tokens.shape[0], device=tokens.device) // self.block
        same = ids.unsqueeze(1) == ids.unsqueeze(0)
        previous = ids.unsqueeze(1) == ids.unsqueeze(0) + 1
        first = ids.unsqueeze(1) == 0
        weights = torch.softmax(torch.where(previous | (first & same), 0., self.excluded), -1)
        state = hidden + (weights @ hidden) * (~first)
        for _ in range(self.steps):
            state = state + 0.1 * torch.tanh(state @ self.mix.weight.T)
        return self.read(state)

    def reshape_reference(self, tokens):
        hidden = self.embed(tokens)
        blocks = hidden.unflatten(0, (-1, self.block))
        carry = torch.cat([torch.zeros_like(blocks[:1, 0]), blocks.mean(1)[:-1]], dim=0)
        state = blocks + carry[:, None, :]
        for _ in range(self.steps):
            state = state + 0.1 * torch.tanh(state @ self.mix.weight.T)
        return self.read(state.flatten(0, 1).reshape(hidden.shape[0], -1))

class BlockDiffusionManual:

    def __init__(self, model):
        self.m = model
        self.carry = torch.zeros(model.mix.weight.shape[0], dtype=model.mix.weight.dtype)

    def step_block(self, rows, block_index):
        counter = Counters()
        state = rows + self.carry
        for _ in range(self.m.steps):
            projected = counter.push(state @ self.m.mix.weight.T)
            state = counter.push(state + 0.1 * torch.tanh(projected))
        out = counter.push(self.m.read(state))
        self.carry = rows.mean(0)
        return out, counter

    def nbytes(self):
        width = self.carry.numel()
        return (self.m.block + 1) * width * self.carry.element_size()

BLOCK_CASES = [
    ('diffusion_block', lambda: BlockDiffusion(8, 4, 3), 8, BlockDiffusionManual, FP64_TOL),
]

def _mean(*values):
    return sum(values) / len(values)

def reference(model, x, upto):
    return torch.cat([model(x[:t])[-1:] for t in range(1, upto + 1)], dim=0)

def timed(manual_class, model, x, upto, repeats=REPEATS):
    runs, observed = [], None
    for _ in range(repeats):
        step = manual_class(model).step
        started, steps = time.perf_counter(), 0
        computed = read = 0
        for position in range(upto):
            _, counter = step(x[position:position + 1], position)
            computed += counter.computed
            read += counter.read
            observed = counter
            steps += 1
        runs.append((time.perf_counter() - started) / steps * 1e3)
    runs.sort()
    median = runs[repeats // 2]
    return dict(ms=median, spread=(runs[-1] - runs[0]) / median if median else None,
                computed=computed, read=read,
                final_computed=observed.computed, final_read=observed.read)

def program_timed(program, x, upto, repeats=REPEATS):
    runs = []
    for _ in range(repeats):
        program.reset()
        started = time.perf_counter()
        for position in range(upto):
            program.append(x[position:position + 1].contiguous(),
                           allow_unverified_numerics=True)
        runs.append((time.perf_counter() - started) / upto * 1e3)
    runs.sort()
    median = runs[repeats // 2]
    return dict(ms=median, spread=(runs[-1] - runs[0]) / median if median else None)

def copy_share(program, x, upto, repeats=REPEATS):
    real = torch.cat
    shares, copies = [], []
    try:
        for _ in range(repeats):
            spent = [0.0]

            def counted(*args, **kwargs):
                started = time.perf_counter()
                result = real(*args, **kwargs)
                spent[0] += time.perf_counter() - started
                return result

            torch.cat = counted
            try:
                program.reset()
                started = time.perf_counter()
                for position in range(upto):
                    program.append(x[position:position + 1].contiguous(),
                                   allow_unverified_numerics=True)
                total = time.perf_counter() - started
            finally:
                torch.cat = real
            copies.append(spent[0] / upto * 1e3)
            shares.append(100 * spent[0] / total if total else 0.0)
    finally:
        torch.cat = real
    shares.sort()
    copies.sort()
    median = shares[repeats // 2]
    return dict(share=median, copy_ms=copies[repeats // 2],
                spread=(shares[-1] - shares[0]) / median if median else None)

def weight_reach(program, model):
    depths = {}
    for _, node, _, _ in program.schedule:
        stack = [(node, 0)]
        while stack:
            current, depth = stack.pop()
            if getattr(current, 'op', '') == 'placeholder':
                target = str(current.target)
                if target != 'x' and depth < depths.get(target, 1 << 30):
                    depths[target] = depth
            stack.extend((child, depth + 1) for child in current.all_input_nodes)
    direct = sorted(name for name, depth in depths.items() if depth == 1)
    indirect = sorted((name, depth) for name, depth in depths.items() if depth > 1)
    expected = sum(1 for _ in model.named_parameters())
    return dict(params=expected, direct=len(direct), deep=len(depths),
                indirect=indirect)

def run(name, factory, d, manual_class, tolerance, T=96, capture=9, short=16):
    torch.manual_seed(29)
    dtype = torch.float64
    model = factory().to(dtype).eval()
    x = ((torch.linspace(.05, .95, T * d, dtype=dtype).reshape(T, d) - .5) * 1.4)
    row = dict(case=name, T=T)
    with torch.no_grad():
        expected = reference(model, x, T)
    try:
        program = planning.synthesize_forward(model, x[:capture].clone(), max_length=T, derived_only=True)
    except Exception as error:
        row.update(status='refused', error=f'{type(error).__name__}: {error}'[:200])
        print(f'{name:20s} REFUSED {row["error"][:70]}', flush=True)
        return row
    desc = program.describe()
    row['mode'] = desc.get('mode')
    plan = cache_plan.derive(program)
    row['retained_kinds'] = sorted({item['kind'] for item in plan['retained']})
    row['shared_slots'] = plan['shared_slots']
    row['recomputed'] = plan['recomputed_outputs']
    try:
        manual = manual_class(model)
        with torch.no_grad():
            pieces = [manual.step(x[t:t + 1], t)[0] for t in range(T)]
        actual_manual = torch.cat(pieces)
        program.reset()
        with torch.no_grad():
            pieces = [program.append(x[t:t + 1].contiguous(), allow_unverified_numerics=True)
                      for t in range(T)]
        actual_program = torch.cat(pieces)
        scale = expected.abs().max().clamp(min=1.0)
        err_program = float((actual_program - expected).abs().max() / scale)
        err_manual = float((actual_manual - expected).abs().max() / scale)
        err_cross = float((actual_program - actual_manual).abs().max() / scale)
        assert max(err_program, err_manual, err_cross) <= tolerance, \
            (f'{name}: program={err_program:.2e} manual={err_manual:.2e} '
             f'cross={err_cross:.2e} > tol={tolerance:.1e}')
        row.update(correct=True, err_program=err_program, err_manual=err_manual,
                   err_cross=err_cross, tolerance=tolerance)
    except Exception as error:
        row.update(status='wrong', error=f'{type(error).__name__}: {error}'[:200])
        print(f'{name:20s} WRONG {row["error"][:80]}', flush=True)
        return row
    with torch.no_grad():
        timed(manual_class, model, x, short)
        program_timed(program, x, short)
        long_first = timed(manual_class, model, x, T)
        long_program_first = program_timed(program, x, T)
        short_first = timed(manual_class, model, x, short)
        short_program_first = program_timed(program, x, short)
        long = timed(manual_class, model, x, T)
        long_program = program_timed(program, x, T)
        short_run = timed(manual_class, model, x, short)
        short_program = program_timed(program, x, short)
        copy = copy_share(program, x, T)
    reach = weight_reach(program, model)
    assert reach['deep'] == reach['params'], \
        f'{name}: step consumes {reach["deep"]} weights, model has {reach["params"]}'
    short_plan = cache_plan.derive(program, short)
    row.update(
        plan_retained_bytes=plan['retained_state_bytes'],
        plan_peak_bytes=plan['peak_state_bytes'],
        plan_commit_transient_bytes=plan['commit_transient_bytes'],
        commit_transient_rule=('functional update: the previous generation and the '
                               'candidate coexist for one commit, so each item is '
                               'charged 2 x its retained size'),
        commit_transient_measured=False,
        manual_peak_bytes=manual.nbytes(),
        state_ratio=round(plan['retained_state_bytes'] / manual.nbytes(), 4) if manual.nbytes() else None,
        peak_ratio=round(plan['peak_state_bytes'] / manual.nbytes(), 4) if manual.nbytes() else None,
        plan_per_step_work=plan['per_step_work'],
        block_alloc=[cache_plan.block_allocation(program.retention(T), block_rows)
                     for block_rows in BLOCK_ROWS],
        short=short,
        block_rows=list(BLOCK_ROWS),
        repeats=REPEATS,
        plan_per_step_fused_arithmetic=plan['per_step_fused_arithmetic'],
        plan_per_step_movement=plan['per_step_movement'],
        plan_per_step_bookkeeping=plan['per_step_bookkeeping'],
        manual_per_step_computed=long['computed'] // T,
        plan_per_step_reads=plan['per_step_reads'],
        plan_per_step_state_reads=plan['per_step_state_reads'],
        plan_state_reads_short=short_plan['per_step_state_reads'],
        plan_state_reads_growth=round(plan['per_step_state_reads']
                                      / short_plan['per_step_state_reads'], 3)
        if short_plan['per_step_state_reads'] else None,
        manual_per_step_reads=long['read'] // T,
        manual_final_step_computed=long['final_computed'],
        manual_final_step_reads=long['final_read'],
        state_reads_at_final=round(plan['per_step_state_reads'] / long['final_read'], 4)
        if long['final_read'] else None,
        arithmetic_at_final=round(plan['per_step_work'] / long['final_computed'], 4),
        fused_at_final=round(plan['per_step_fused_arithmetic'] / long['final_computed'], 4),
        counter_basis='hand decoder counts its own fused pushes; plan counts every graph node',
        program_ms_short=round(short_program['ms'], 3),
        program_ms_long=round(long_program['ms'], 3),
        manual_growth=round(_mean(long['ms'], long_first['ms'])
                            / _mean(short_run['ms'], short_first['ms']), 3),
        manual_ms_short=round(short_run['ms'], 3), manual_ms_long=round(long['ms'], 3),
        program_growth=round(_mean(long_program['ms'], long_program_first['ms'])
                             / _mean(short_program['ms'], short_program_first['ms']), 3),
        program_spread=round(long_program['spread'], 4) if long_program['spread'] else None,
        manual_spread=round(long['spread'], 4) if long['spread'] else None,
        copy_ms=round(copy['copy_ms'], 4),
        copy_share=round(copy['share'] / 100, 6),
        copy_spread=round(copy['spread'], 4) if copy['spread'] else None,
        weight_params=reach['params'],
        weight_direct=reach['direct'],
        weight_deep=reach['deep'],
        weight_indirect=[dict(name=name, depth=depth)
                         for name, depth in reach['indirect']],
        status='passed')
    print(f'{name:20s} passed mode={row["mode"]:8s} err={max(row["err_program"], row["err_manual"]):.1e} '
          f'state_ratio={row["state_ratio"]} peak_ratio={row["peak_ratio"]} '
          f'arith {row["plan_per_step_work"]} (fused {row["plan_per_step_fused_arithmetic"]}) '
          f'vs {row["manual_final_step_computed"]} at final prefix '
          f'reads {row["plan_per_step_reads"]}/{row["manual_per_step_reads"]} '
          f'{row["program_ms_long"]}ms vs {row["manual_ms_long"]}ms '
          f'copy {row["copy_ms"]}ms = {row["copy_share"]*100:.1f}% '
          f'weights {row["weight_direct"]}/{row["weight_deep"]} of {row["weight_params"]}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'cache-plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [run(name, factory, d, manual, tolerance)
            for name, factory, d, manual, tolerance in CASES]
    LONG = ('gpt2_kv', 'mamba_recurrence')
    LONG_MODELS = {'gpt2_kv': lambda length: Gpt2Block(d=8, h=2, T=length),
                   'mamba_recurrence': None}
    for name, factory, d, manual, tolerance in CASES:
        if name not in LONG:
            continue
        long_factory = LONG_MODELS.get(name)
        model = (lambda: long_factory(LONG_T)) if long_factory else factory
        rows.append(run(name, model, d, manual, tolerance, T=LONG_T))
    passed = sum(row['status'] == 'passed' for row in rows)
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed, rows=rows), indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
