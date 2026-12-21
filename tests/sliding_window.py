'Check causal history values and the window retained by each contraction.'
import argparse
import json
import re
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
from infergen.compiler.capture.algebra_core import Unsupported
from infergen.compiler.history import HistoryProgram

def split_heads(t, h):
    n, d = t.shape
    return t.view(n, h, d // h).permute(1, 0, 2)

def merge_heads(t):
    h, n, dh = t.shape
    return t.permute(1, 0, 2).reshape(n, h * dh)

class WindowAttn(nn.Module):

    def __init__(self, d=16, h=4, w=4):
        super().__init__()
        self.h, self.w = h, w
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        n = self.ln1(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        i = torch.arange(T, device=x.device)
        allowed = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < self.w)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~allowed, float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        n = self.ln2(x)
        return torch.cumsum(x + self.out(F.gelu(self.fc(n))), dim=0)

class LocalThenGlobal(nn.Module):

    def __init__(self, d=16, h=4, w=4):
        super().__init__()
        self.h, self.w = h, w
        self.n1a, self.n1b = nn.LayerNorm(d), nn.LayerNorm(d)
        self.n2a, self.n2b = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv1, self.p1 = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.qkv2, self.p2 = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def attn(self, x, norm, qkv, proj, window):
        T, D = x.shape
        n = norm(x)
        q, k, v = [split_heads(t, self.h) for t in qkv(n).chunk(3, dim=-1)]
        i = torch.arange(T, device=x.device)
        allowed = i[:, None] >= i[None, :]
        if window:
            allowed = allowed & (i[:, None] - i[None, :] < self.w)
        s = q @ k.transpose(-2, -1) / (D // self.h) ** 0.5
        s = s.masked_fill(~allowed, float('-inf'))
        return proj(merge_heads(torch.softmax(s, dim=-1) @ v))

    def forward(self, x):
        x = x + self.attn(x, self.n1a, self.qkv1, self.p1, True)
        x = x + self.out(F.gelu(self.fc(self.n1b(x))))
        x = x + self.attn(x, self.n2a, self.qkv2, self.p2, False)
        return torch.cumsum(x + self.out(F.gelu(self.fc(self.n2b(x)))), dim=0)

class PositionBiasedWindow(nn.Module):
    def forward(self, x):
        t = x.shape[0]
        i = torch.arange(t, device=x.device)
        q = x.view(t, 2, 4).permute(1, 0, 2)
        scores = q @ q.transpose(-1, -2)
        scores = scores + torch.sin((i[:, None] + i[None, :]) * 0.5) * 0.5
        mask = (i[:, None] < i[None, :]) | ((i[:, None] - i[None, :]) >= 4)
        return (scores.masked_fill(mask, float('-inf')).softmax(-1) @ q).permute(1, 0, 2).reshape(t, 8)

class WrappedWindow(nn.Module):
    def __init__(self, wrapper, absolute_bias=False):
        super().__init__()
        self.wrapper, self.absolute_bias, self.w = wrapper, absolute_bias, 4
        self.qkv = nn.Linear(16, 48, bias=False)
        self.scale = nn.Parameter(torch.full((4, 1, 1), 0.5))
        self.register_buffer('slopes', torch.tensor([0.5, 0.25, 0.125, 0.0625]).view(4, 1, 1))

    def forward(self, x):
        t = x.shape[0]
        q, k, v = [split_heads(a, 4) for a in self.qkv(x).chunk(3, -1)]
        i = torch.arange(t, device=x.device)
        scores = q @ k.transpose(-2, -1) / 2
        if self.wrapper == 'alibi':
            scores = scores + self.slopes * (i[None, :] - i[:, None]).to(q.dtype)
        elif self.wrapper == 'scale':
            scores = scores * self.scale
        if self.absolute_bias:
            scores = scores + torch.sin((i[:, None] + i[None, :]) * 0.5) * 0.5
        if self.wrapper == 'unsqueeze_expand':
            allowed = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < self.w)
            mask = (~allowed).unsqueeze(0).expand(4, t, t)
        else:
            mask = (i[None, :] > i[:, None]) | (i[:, None] - i[None, :] >= self.w)
            if self.wrapper == 'view':
                mask = mask.view(1, t, t)
            elif self.wrapper == 'expand':
                mask = mask.expand(4, t, t)
        return merge_heads(scores.masked_fill(mask, float('-inf')).softmax(-1) @ v)

class HistoryAxisAttention(nn.Module):

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.qkv = nn.Linear(16, 48, bias=False)

    def forward(self, x):
        t = x.shape[0]
        q, k, v = [split_heads(a, 4) for a in self.qkv(x).chunk(3, -1)]
        i = torch.arange(t, device=x.device)
        scores = q @ k.transpose(-2, -1) / 2
        if self.kind == 'score_mean':
            scores = scores * (1 + 0.5 * scores.mean(-1, keepdim=True).tanh())
        elif self.kind == 'coordinate_sum':
            scores = scores + torch.sin(i.to(q.dtype).sum() * 0.05
                                       * (i[:, None] - i[None, :]).to(q.dtype))
        elif self.kind == 'negative_time_gather':
            v = torch.gather(v, -2, (t - 1 - i).view(1, t, 1).expand(4, t, 4))
        elif self.kind == 'score_gather':
            scores = scores + torch.gather(scores, 2,
                (t - 1 - i).view(1, 1, t).expand(4, t, t))
        elif self.kind == 'temporal_layer_norm':
            scores = F.layer_norm(scores, (t,))
        elif self.kind == 'prefix_count_scores':
            cnt = (x[:, :1] > -10).sum(dim=0).to(q.dtype)
            scores = scores * (1.0 + 0.2 * cnt)
        elif self.kind == 'static_gather_length_index':
            idx = torch.full((4, t, 4), t % 4, dtype=torch.long, device=x.device)
            v = torch.gather(v, -1, idx)
        elif self.kind == 'int_length_scores':
            scores = scores * (1.0 + 0.1 * t)
        elif self.kind == 'trailing_unsqueeze_mask':
            bad = (torch.arange(4, device=x.device)[:, None] < i[None, :]).unsqueeze(-1).expand(4, t, t)
            scores = scores.masked_fill(bad, float('-inf'))
            return torch.cumsum(merge_heads(scores.softmax(-1) @ v), dim=0)
        elif self.kind == 'numeric_bool_anti':
            keep = (i[None, :] > i[:, None]).float().bool() | (i[None, :] == i[:, None])
            scores = torch.where(keep, scores, float('-inf'))
            return torch.cumsum(merge_heads(scores.softmax(-1) @ v), dim=0)
        elif self.kind == 'feature_mean':
            q = q * (1 + 0.5 * q.mean(-1, keepdim=True).tanh())
            scores = q @ k.transpose(-2, -1) / 2
        elif self.kind == 'feature_gather':
            v = torch.gather(v, -1, torch.arange(4, device=x.device)
                             .view(1, 1, 4).expand(4, t, 4))
        elif self.kind == 'static_layer_norm':
            q = F.layer_norm(q, (4,))
            scores = q @ k.transpose(-2, -1) / 2
        scores = scores.masked_fill(i[None, :] > i[:, None], float('-inf'))
        return torch.cumsum(merge_heads(scores.softmax(-1) @ v), dim=0)

class StreamAxisLeak(nn.Module):

    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        if self.kind == 'prefix_count_local_cumsum':
            cnt = (x[:, :1] > -10).sum(dim=0).to(x.dtype)
            return (x * cnt).cumsum(dim=0)
        if self.kind == 'global_mean_leak':
            return x + x.mean(dim=0, keepdim=True)
        if self.kind == 'first_row_leak':
            return x + x[0:1]
        raise ValueError(self.kind)

class DelayedRows(nn.Module):
    def forward(self, x):
        return F.pad(x, (0, 0, 1, -1))

class FilledDelayedRows(nn.Module):
    def forward(self, x):
        return F.pad(x, (0, 0, 2, 0), value=2.)[:x.shape[0]]

def rejection_case(kind, factory=None):
    torch.manual_seed(0)
    model = (factory() if factory is not None else HistoryAxisAttention(kind)).double().eval()
    x = torch.randn(10, 16, dtype=torch.float64)
    try:
        planning.synthesize_forward(model, x[:6].clone(), max_length=10, derived_only=True)
    except Unsupported as error:
        return dict(case=kind, status='passed', rejected=True,
                    reason=re.sub(r' at 0x[0-9a-fA-F]+', '', str(error)))
    return dict(case=kind, status='failed', rejected=False)

class DelayedScores(nn.Module):
    def __init__(self, mix_current):
        super().__init__()
        self.q, self.k, self.v = (nn.Linear(4, 4, bias=False) for _ in range(3))
        self.mix_current = mix_current

    def forward(self, x):
        scores = self.q(x) @ self.k(x).T
        previous = F.pad(scores, (0, 0, 1, 0))[:x.shape[0], :]
        scores = scores + 0.5 * previous if self.mix_current else previous
        positions = torch.arange(x.shape[0], device=x.device)
        scores = scores.masked_fill(positions[:, None] < positions[None, :], float('-inf'))
        return scores.softmax(-1) @ self.v(x)

CASES = [
    ('lagged_scores', lambda: DelayedScores(False), 4),
    ('two_row_scores', lambda: DelayedScores(True), 4),
    ('delayed_rows', DelayedRows, 16),
    ('filled_delayed_rows', FilledDelayedRows, 16),
    ('feature_mean', lambda: HistoryAxisAttention('feature_mean'), 16),
    ('feature_gather', lambda: HistoryAxisAttention('feature_gather'), 16),
    ('static_layer_norm', lambda: HistoryAxisAttention('static_layer_norm'), 16),
    ('window_2', lambda: WindowAttn(16, 4, 2), 16),
    ('window_4', lambda: WindowAttn(16, 4, 4), 16),
    ('window_absolute_bias', PositionBiasedWindow, 8),
    ('window_8', lambda: WindowAttn(16, 4, 8), 16),
    ('window_ge_T', lambda: WindowAttn(16, 4, 64), 16),
    ('local_then_global', lambda: LocalThenGlobal(16, 4, 4), 16),
]

CASES.extend((f'window_{wrapper}_{bias}', lambda w=wrapper, b=bias: WrappedWindow(w, b), 16)
             for wrapper in ('view', 'expand', 'unsqueeze_expand', 'alibi', 'scale') for bias in (False, True))

def reference(model, x, T):
    return torch.cat([model(x[:t])[-1:] for t in range(1, T + 1)], dim=0)

def run(name, factory, d, dtype_name='float64'):
    dtype = getattr(torch, dtype_name)
    torch.manual_seed(83)
    model = factory().to(dtype).eval()
    row = dict(case=name, d=d)
    T = 17
    x = ((torch.linspace(.05, .95, T * d, dtype=dtype).reshape(T, d) - .5) * 1.4)
    atol, rtol = for_case(dtype)
    try:
        with torch.no_grad():
            expected = reference(model, x, T)
        program = planning.synthesize_forward(model, x[:9].clone(), max_length=T, derived_only=True)
        desc = program.describe()
        row['kinds'] = sorted({e['kind'] for e in desc['schedule']})
        row['history_storage'] = desc['history_storage']
        bands = [item.band for entry in program.schedule for item in entry
                 if isinstance(item, HistoryProgram)]
        row['contraction_bands'] = bands
        if name.startswith('window_'):
            expected_band = (None if name == 'window_absolute_bias'
                             or getattr(model, 'absolute_bias', False) else model.w)
            assert bands and all(band == expected_band for band in bands), bands
        errs = []
        for chunk in (1, 5, 8):
            program.reset()
            pieces = [program.append(x[t:t + chunk].contiguous(),
                                     allow_unverified_numerics=True)
                      for t in range(0, T, chunk)]
            actual = torch.cat(pieces)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
            errs.append(float((actual - expected).abs().max()))
        row.update(status='passed', max_error=max(errs),
                   state_scaling='per-contraction bands; other operator state reported separately')
    except Exception as error:
        row.update(status='rejected_or_failed', error_type=type(error).__name__,
                   error=str(error)[:300])
    detail = (f'max_err={row["max_error"]:.2e}' if row['status'] == 'passed'
              else row.get('error', '')[:70])
    print(f'{name:20s} {row["status"]:20s} {detail}', flush=True)
    return row

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'sliding-window.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = [run(name, factory, d) for name, factory, d in CASES]
    rows.extend(rejection_case(kind) for kind in (
        'score_mean', 'coordinate_sum', 'negative_time_gather', 'score_gather',
        'temporal_layer_norm', 'prefix_count_scores',
        'static_gather_length_index', 'int_length_scores',
        'trailing_unsqueeze_mask', 'numeric_bool_anti'))
    rows.extend(rejection_case(kind, lambda k=kind: StreamAxisLeak(k)) for kind in (
        'prefix_count_local_cumsum', 'global_mean_leak', 'first_row_leak'))
    passed = sum(r['status'] == 'passed' for r in rows)
    args.output.write_text(json.dumps(dict(case_count=len(rows), passed=passed, rows=rows),
                                      indent=2) + '\n')
    print(json.dumps(dict(cases=len(rows), passed=passed)))
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    sys.exit(main())
