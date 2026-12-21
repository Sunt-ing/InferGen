"""Synthetic model fixtures for fallback_families.py."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch._higher_order_ops import scan as scan_op
except ImportError:
    scan_op = None

T = 17
CAPTURE = 9
D = 16
H = 4


def split_heads(t, h):
    n, d = t.shape
    return t.view(n, h, d // h).permute(1, 0, 2)


def merge_heads(t):
    h, n, dh = t.shape
    return t.permute(1, 0, 2).reshape(n, h * dh)


class Moe(nn.Module):
    def __init__(self, d=D, h=H, experts=4):
        super().__init__()
        self.h, self.e = h, experts
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.router = nn.Linear(d, experts)
        self.experts = nn.ModuleList([nn.Linear(d, d) for _ in range(experts)])

    def forward(self, x):
        Tn, d = x.shape
        n = self.ln(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        i = torch.arange(Tn, device=x.device)
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        x = x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v))
        choice = torch.argmax(self.router(n), dim=-1)
        mixed = torch.zeros_like(n)
        for e in range(self.e):
            mixed = mixed + (choice == e).to(n.dtype).unsqueeze(-1) * self.experts[e](n)
        return torch.cumsum(x + mixed, dim=0)


class GatherMoe(nn.Module):
    def __init__(self, d=D, experts=4, k=2):
        super().__init__()
        self.k = k
        self.ln = nn.LayerNorm(d)
        self.router = nn.Linear(d, experts, bias=False)
        self.w_up = nn.Parameter(torch.randn(experts, d, 2 * d) * 0.05)
        self.w_down = nn.Parameter(torch.randn(experts, 2 * d, d) * 0.05)

    def forward(self, x):
        n = self.ln(x)
        weight, index = torch.topk(self.router(n), self.k, dim=-1)
        gate = torch.softmax(weight, dim=-1)
        up = torch.einsum('td,tkde->tke', n, self.w_up[index])
        down = torch.einsum('tke,tked->tkd', F.gelu(up), self.w_down[index])
        return torch.cumsum(x + (down * gate.unsqueeze(-1)).sum(dim=1), dim=0)


class SelectiveSsm(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * d)
        self.dt = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.randn(d) * 0.02)
        self.out = nn.Linear(d, d)

    def forward(self, x):
        Tn, d = x.shape
        n = self.ln(x)
        u, gate = self.in_proj(n).chunk(2, dim=-1)
        delta = torch.sigmoid(self.dt(n))
        state = torch.zeros(d, dtype=x.dtype, device=x.device)
        rows = []
        for t in range(Tn):
            decay = torch.exp(-delta[t].squeeze(-1) * torch.exp(self.a))
            state = decay * state + (1 - decay) * u[t]
            rows.append(state * torch.sigmoid(gate[t]))
        return torch.cumsum(x + self.out(torch.stack(rows)), dim=0)


class WindowTruncated(nn.Module):
    def __init__(self, d=D, h=H, w=4):
        super().__init__()
        self.h, self.w = h, w
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        Tn, d = x.shape
        n = self.ln(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        i = torch.arange(Tn, device=x.device)
        band = (i[:, None] >= i[None, :]) & (i[:, None] - i[None, :] < self.w)
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(~band, float('-inf'))
        return torch.cumsum(x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v)), dim=0)


class QuantizedPath(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        w = torch.randn(4 * d, d) * 0.1
        self.register_buffer('w_int', (w * 64).to(torch.int8))
        self.register_buffer('scale', torch.tensor(1 / 64.0))
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        n = self.ln(x)
        w = self.w_int.to(n.dtype) * self.scale
        proj = torch.tanh(n @ w.transpose(0, 1))[:, :n.shape[1]]
        return torch.cumsum(x + proj, dim=0)


class DynamicTopk(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1)

    def forward(self, x):
        Tn, d = x.shape
        n = self.ln(x)
        idx = torch.topk(self.score(n).squeeze(-1), k=min(3, Tn)).indices
        pooled = n[idx].sum(dim=0).unsqueeze(0).expand(Tn, d) * 0.1
        return torch.cumsum(x + pooled, dim=0)


class GrowingAxisTopk(nn.Module):
    def __init__(self, d=D):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1)

    def forward(self, x):
        n = self.ln(x)
        best = torch.topk(self.score(n).squeeze(-1), k=1, dim=0).values
        return torch.cumsum(x + best, dim=0)


class BufferSlice(nn.Module):
    def __init__(self, d=D, limit=T):
        super().__init__()
        i = torch.arange(limit)
        self.register_buffer('mask', (i[:, None] >= i[None, :]).to(torch.float64))
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        n = x.shape[0]
        gate = self.mask[n - 1, n - 1]
        return torch.cumsum(self.ln(x) * gate, dim=0)


class BatchedAttn(nn.Module):
    def __init__(self, d=D, h=H):
        super().__init__()
        self.h = h
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        B, Tn, d = x.shape
        n = self.ln(x)
        qkv = self.qkv(n).view(B, Tn, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        i = torch.arange(Tn, device=x.device)
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        a = (torch.softmax(s, dim=-1) @ v).permute(0, 2, 1, 3).reshape(B, Tn, d)
        return torch.cumsum(x + self.proj(a), dim=1)


class TwoInput(nn.Module):
    def forward(self, x, y):
        return torch.cumsum(torch.tanh(x * y), dim=0)


class BatchedTwoInput(nn.Module):
    def forward(self, x, y):
        return torch.cumsum(torch.tanh(x * y), dim=1)


class MambaCore(nn.Module):
    def __init__(self, d=D, dstate=8, dconv=4):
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
        h = torch.zeros(d, self.n, dtype=x.dtype, device=x.device)
        rows = []
        for t in range(Tn):
            h = torch.exp(dt[t][:, None] * A) * h + (dt[t][:, None] * B[t][None, :]) * u[t][:, None]
            rows.append((h * C[t][None, :]).sum(-1) + self.D * u[t])
        return torch.cumsum(x + self.out_proj(torch.stack(rows) * F.silu(gate)), dim=0)


class HybridAttnSsm(nn.Module):
    def __init__(self, d=D, h=H):
        super().__init__()
        self.h = h
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ssm = MambaCore(d)

    def attn(self, x, norm):
        Tn, d = x.shape
        n = norm(x)
        q, k, v = [t.view(Tn, self.h, d // self.h).permute(1, 0, 2)
                   for t in self.qkv(n).chunk(3, dim=-1)]
        i = torch.arange(Tn, device=x.device)
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5
        s = s.masked_fill(~(i[:, None] >= i[None, :]), float('-inf'))
        return self.proj((torch.softmax(s, dim=-1) @ v).permute(1, 0, 2).reshape(Tn, d))

    def forward(self, x):
        x = x + self.attn(x, self.ln1)
        x = self.ssm(self.ln2(x))
        x = x + self.attn(x, self.ln3)
        return torch.cumsum(x, dim=0)


class BioAdditiveMask(nn.Module):
    def __init__(self, d=D, h=H, limit=T):
        super().__init__()
        self.h = h
        i = torch.arange(limit)
        self.register_buffer('bias', torch.where(i[:, None] >= i[None, :],
                                                 torch.zeros(limit, limit, dtype=torch.float64),
                                                 torch.full((limit, limit), float('-inf'),
                                                            dtype=torch.float64)))
        self.ln = nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        Tn, d = x.shape
        n = self.ln(x)
        q, k, v = [split_heads(t, self.h) for t in self.qkv(n).chunk(3, dim=-1)]
        s = q @ k.transpose(-2, -1) / (d // self.h) ** 0.5 + self.bias[:Tn, :Tn]
        return torch.cumsum(x + self.proj(merge_heads(torch.softmax(s, dim=-1) @ v)), dim=0)


class LengthBranch(nn.Module):
    def forward(self, x):
        length = x.shape[0]
        if length > 4:
            return torch.cumsum(x, dim=0) * 0.5
        return torch.cumsum(x, dim=0)


class LibraryTimeLoop(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(D, D, dtype=torch.float64))
        self.g = nn.Parameter(torch.randn(D, dtype=torch.float64))

    def forward(self, x):
        rows = []
        for t in range(x.shape[0]):
            rows.append(torch.tanh(x[t] @ self.w) * self.g + x[t])
        return torch.stack(rows, dim=0)


class GrowingAxisMax(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(D, D, dtype=torch.float64))

    def forward(self, x):
        scores = x @ self.w
        return x + torch.max(scores, dim=0, keepdim=True).values


class ChunkPaddedScan(nn.Module):
    def __init__(self, d=D, chunk=8):
        super().__init__()
        self.chunk = chunk
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        length, width = x.shape
        chunk = self.chunk
        pad = (chunk - length % chunk) % chunk
        body = x
        if pad > 0:
            body = F.pad(x, (0, 0, 0, pad))
        blocks = body.reshape(-1, chunk, width)
        scanned = torch.cumsum(self.proj(blocks), dim=1).reshape(-1, width)
        return scanned[:length]


class PaddedWindowScan(nn.Module):
    def __init__(self, d=D, k=2):
        super().__init__()
        self.k = k
        self.w = nn.Parameter(torch.randn(d, k, dtype=torch.float64) * 0.1)

    def forward(self, x):
        length, _ = x.shape
        padded = F.pad(x, (0, 0, self.k - 1, 0))
        acc = x * self.w[:, 0:1].t()
        for j in range(1, self.k):
            acc = acc + padded[j:j + length] * self.w[:, j:j + 1].t()
        return torch.cumsum(torch.sigmoid(acc), 0) * 0.5 + x


class DisabledAutocastRegion(nn.Module):
    WIDTH = 8

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(self.WIDTH, self.WIDTH) / 3.0)

    def forward(self, tokens):
        x = torch.nn.functional.one_hot(tokens, self.WIDTH).float() @ self.weight
        with torch.autocast(device_type='cpu', enabled=False):
            y = torch.tanh(x)
        return y


class MambaScanHop(nn.Module):
    def __init__(self, d=D, dstate=8, dconv=4):
        super().__init__()
        self.d, self.n, self.k = d, dstate, dconv
        self.in_proj = nn.Linear(d, 2 * d)
        self.conv_w = nn.Parameter(torch.randn(d, dconv) * 0.1)
        self.x_proj = nn.Linear(d, 2 * dstate + 1)
        self.dt_proj = nn.Linear(1, d)
        self.A_log = nn.Parameter(torch.randn(d, dstate) * 0.1 - 1.0)
        self.D = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Linear(d, d)

    def _step(self, h, xs, A):
        dt, B, C, u = xs
        nxt = torch.exp(dt[:, None] * A) * h + (dt[:, None] * B[None, :]) * u[:, None]
        y = (nxt * C[None, :]).sum(-1) + self.D * u
        return nxt, y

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
        init = torch.zeros(d, self.n, dtype=x.dtype, device=x.device)
        _, y = scan_op(lambda h, xs: self._step(h, xs, A), init, (dt, B, C, u), dim=0)
        return torch.cumsum(x + self.out_proj(y * F.silu(gate)), dim=0)


class MambaScan(nn.Module):
    def __init__(self, d=D, dstate=8, dconv=4):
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
        dBu = (dt[:, :, None] * B[:, None, :]) * u[:, :, None]
        h = torch.exp(cum) * torch.cumsum(torch.exp(-cum) * dBu, dim=0)
        y = (h * C[:, None, :]).sum(-1) + self.D * u
        return torch.cumsum(x + self.out_proj(y * F.silu(gate)), dim=0)
