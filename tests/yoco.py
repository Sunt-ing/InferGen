'YOCO: self-decoder produces K/V, cross-decoder consumes them.'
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
from tolerance import for_case

D, H = 16, 4

def split_heads(t, h):
    n, d = t.shape
    return t.view(n, h, d // h).permute(1, 0, 2)

def merge_heads(t):
    h, n, dh = t.shape
    return t.permute(1, 0, 2).reshape(n, h * dh)

class RmsNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.w = eps, nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps) * self.w

class SelfDecoderLayer(nn.Module):

    def __init__(self, d=D, h=H):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = RmsNorm(d), RmsNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, d = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        i = torch.arange(T, device=x.device)
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class CrossDecoderLayer(nn.Module):

    def __init__(self, d=D, h=H):
        super().__init__()
        self.h = h
        self.ln_q, self.ln_kv, self.ln_mlp = RmsNorm(d), RmsNorm(d), RmsNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, source):
        T, d = x.shape
        nq = self.ln_q(x)
        nkv = self.ln_kv(source)
        q = split_heads(self.q(nq), self.h)
        k, v = [split_heads(t, self.h) for t in self.kv(nkv).chunk(2, dim=-1)]
        i = torch.arange(T, device=x.device)
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln_mlp(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class Yoco(nn.Module):

    def __init__(self, d=D, h=H, self_layers=2, cross_layers=2):
        super().__init__()
        self.self_layers = nn.ModuleList([SelfDecoderLayer(d, h) for _ in range(self_layers)])
        self.cross_layers = nn.ModuleList([CrossDecoderLayer(d, h) for _ in range(cross_layers)])

    def forward(self, x):
        y = x
        for layer in self.self_layers:
            y = layer(y)
        for layer in self.cross_layers:
            x = layer(x, y)
        return torch.cumsum(x, dim=0)

class SharedCrossLayer(nn.Module):

    def __init__(self, d=D, h=H):
        super().__init__()
        self.h = h
        self.ln_q, self.ln_mlp = RmsNorm(d), RmsNorm(d)
        self.q, self.proj = nn.Linear(d, d), nn.Linear(d, d)
        self.gate, self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x, k, v):
        T, d = x.shape
        q = split_heads(self.q(self.ln_q(x)), self.h)
        i = torch.arange(T, device=x.device)
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln_mlp(x)
        return x + self.down(F.silu(self.gate(n)) * self.up(n))

class YocoShared(nn.Module):

    def __init__(self, d=D, h=H, self_layers=2, cross_layers=2):
        super().__init__()
        self.h = h
        self.self_layers = nn.ModuleList([SelfDecoderLayer(d, h) for _ in range(self_layers)])
        self.cross_layers = nn.ModuleList([SharedCrossLayer(d, h) for _ in range(cross_layers)])
        self.ln_kv, self.kv = RmsNorm(d), nn.Linear(d, 2 * d)

    def forward(self, x):
        y = x
        for layer in self.self_layers:
            y = layer(y)
        k, v = [split_heads(t, self.h) for t in self.kv(self.ln_kv(y)).chunk(2, dim=-1)]
        for layer in self.cross_layers:
            x = layer(x, k, v)
        return torch.cumsum(x, dim=0)

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def work_ratio(program, x, T, chunk=1, repeats=5):
    def sweep(upto):
        program.reset()
        steps = max(1, upto // chunk)
        started = time.perf_counter()
        position = 0
        for _ in range(steps):
            program.append(x[position:position + chunk].contiguous(),
                           allow_unverified_numerics=True)
            position += chunk
        return (time.perf_counter() - started) / steps

    def measure(upto):
        sweep(upto)  # discarded warm-up: setup and allocation, not a step
        runs = sorted(sweep(upto) for _ in range(repeats))
        median = runs[repeats // 2]
        return dict(ms=median, spread=(runs[-1] - runs[0]) / median if median else None)

    short = min(6, T)
    short_first = measure(short)
    long_run = measure(T)
    short_run = measure(short)
    long_first = measure(T)
    short_mean = (short_first['ms'] + short_run['ms']) / 2
    long_mean = (long_run['ms'] + long_first['ms']) / 2
    return dict(short_step_ms=round(short_mean * 1e3, 3),
                long_step_ms=round(long_mean * 1e3, 3),
                growth_ratio=round(long_mean / short_mean, 3) if short_mean else None,
                spread=round(long_run['spread'], 4) if long_run['spread'] else None)

def shared_operands(program, T):
    program.reset()
    x = _x(T)
    with torch.no_grad():
        for position in range(T):
            program.append(x[position:position + 1].contiguous(),
                           allow_unverified_numerics=True)
    plan = cache_plan.derive(program, T)
    tensors = list(program.retained_tensors())
    resident = sum(t.numel() * t.element_size() for t in tensors)
    slots = sorted(f'{item["item"]}<-{operand}'
                   for item in plan['retained']
                   for operand, row in (item.get('frontier_rows') or {}).items()
                   if row[0] == 'shared')
    return dict(retained_state_bytes=plan['retained_state_bytes'],
                resident_bytes=resident,
                retained_equals_resident=plan['retained_state_bytes'] == resident,
                retained_tensors=len(tensors),
                unique_storages=len({t.untyped_storage().data_ptr() for t in tensors}),
                shared_slots=slots)

def _x(T, d=D):
    return ((torch.linspace(.05, .95, T * d, dtype=torch.float64).reshape(T, d) - .5) * 1.4)

def run(name, factory, shared, dtype=torch.float64, T=17, capture=9):
    torch.manual_seed(173)
    model = factory().to(dtype).eval()
    row = dict(case=name, dtype=str(dtype), T=T)
    x = ((torch.linspace(.05, .95, T * D, dtype=dtype).reshape(T, D) - .5) * 1.4)
    atol, rtol = for_case(dtype)
    with torch.no_grad():
        expected = reference(model, x, T)
    try:
        program = planning.synthesize_forward(model, x[:capture].clone(), max_length=T)
    except Exception as error:
        row.update(status='refused', mode=None,
                   error=f'{type(error).__name__}: {error}'[:240])
        print(f'{name:22s} REFUSED {row["error"][:80]}', flush=True)
        return row
    desc = program.describe()
    row['mode'] = desc.get('mode', 'derived')
    row['kinds'] = sorted({e['kind'] for e in desc.get('schedule', [])})
    try:
        errs = []
        for chunk in (1, 5, 8):
            program.reset()
            pieces = [program.append(x[t:t + chunk].contiguous(),
                                     allow_unverified_numerics=True)
                      for t in range(0, T, chunk)]
            actual = torch.cat(pieces)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            errs.append(float((actual - expected).abs().max()))
        row.update(correct=True, max_error=max(errs), actual=errs)
    except Exception as error:
        row.update(status='wrong', error=f'{type(error).__name__}: {error}'[:240])
        print(f'{name:22s} WRONG ({row["mode"]})', flush=True)
        return row
    row.update(work=work_ratio(program, x, T))
    row['incremental'] = row['mode'] == 'derived'
    short = cache_plan.derive(program, min(6, T))
    long = cache_plan.derive(program, T)
    sharing = shared_operands(program, T)
    row['per_step_work'] = long['per_step_work']
    row['per_step_state_reads_short'] = short['per_step_state_reads']
    row['work_constant'] = long['per_step_work'] == short['per_step_work']
    work = row['work']
    row.update(sharing)
    row['shared_expected'] = shared
    row['sharing_ok'] = (len(row['shared_slots']) == shared
                         and sharing['retained_equals_resident']
                         and sharing['unique_storages'] == sharing['retained_tensors'])
    row['status'] = ('passed' if row['incremental'] and row['sharing_ok']
                     else 'unbounded')
    print(f'{name:22s} {row["status"]:15s} mode={row["mode"]:9s} '
          f'max_err={max(errs):.1e} work={long["per_step_work"]} '
          f'slots={sharing["retained_tensors"]}/{sharing["unique_storages"]} '
          f'shared={len(row["shared_slots"])}/{shared} '
          f'state={long["retained_state_bytes"]}B growth={work["growth_ratio"]}x'
          f'±{100 * (work["spread"] or 0):.1f}%', flush=True)
    return row

CASES = [
    ('yoco_1x1', lambda: Yoco(D, H, 1, 1), 0),
    ('yoco_2x2', lambda: Yoco(D, H, 2, 2), 0),
    ('yoco_2x1', lambda: Yoco(D, H, 2, 1), 0),
    ('yoco_tied_kv', lambda: Yoco(D, H, 3, 1), 0),
    ('yoco_2x4', lambda: Yoco(D, H, 2, 4), 0),
    ('yoco_shared_2x2', lambda: YocoShared(D, H, 2, 2), 1),
    ('yoco_shared_2x4', lambda: YocoShared(D, H, 2, 4), 3),
]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'yoco.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [run(name, factory, shared) for name, factory, shared in CASES]
    incremental = sum(1 for r in rows if r.get('incremental'))
    sharing = sum(1 for r in rows if r.get('sharing_ok'))
    constant = sum(1 for r in rows if r.get('work_constant'))
    payload = dict(case_count=len(rows), passed=sum(r['status'] == 'passed' for r in rows),
                   incremental=incremental, sharing=sharing, work_constant=constant,
                   correct=sum(bool(r.get('correct')) for r in rows), rows=rows)
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print(json.dumps({k: payload[k] for k in
                      ('case_count', 'correct', 'incremental', 'sharing', 'work_constant')}))
    return 0 if incremental == len(rows) and sharing == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
