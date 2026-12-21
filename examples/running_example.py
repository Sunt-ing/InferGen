#!/usr/bin/env python3
"""Paper Section 4.2 Running Example (arXiv:2612.18018, Figure 2).

Demonstrates automatic state derivation, producer-level KV sharing, retention
accounting, and joint prefix recoverability across three model variants:
  1. Full running example (window attention + full attention + value cumsum):
     shared KV operands + bounded cumsum carry -> recoverability='length_bound'
     (truncate rejected; exact recovery via snapshot() + restore()).
  2. Drop full attention (window attention + value cumsum):
     constant O(w) KV retention independent of sequence length T.
  3. Drop value cumsum (window attention + full attention sharing K^T, V):
     joint recoverability restores to 'truncatable' (truncate() succeeds).
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from infergen.planning import synthesize_forward


class RunningExampleModel(nn.Module):
    def __init__(
        self,
        dim: int = 16,
        heads: int = 4,
        window: int = 4,
        *,
        use_full: bool = True,
        use_cumsum: bool = True,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.window = window
        self.use_full = use_full
        self.use_cumsum = use_cumsum
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def _window_attn(self, q: torch.Tensor, kt: torch.Tensor, v: torch.Tensor, length: int) -> torch.Tensor:
        pos = torch.arange(length, device=q.device)
        diff = pos[:, None] - pos[None, :]
        mask = (diff >= 0) & (diff < self.window)
        scores = (q @ kt) / math.sqrt(self.head_dim)
        return F.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1) @ v

    def _full_attn(self, q: torch.Tensor, kt: torch.Tensor, v: torch.Tensor, length: int) -> torch.Tensor:
        pos = torch.arange(length, device=q.device)
        mask = pos[None, :] <= pos[:, None]
        scores = (q @ kt) / math.sqrt(self.head_dim)
        return F.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1) @ v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length, dim = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(length, self.heads, self.head_dim).transpose(0, 1)
        k = k.view(length, self.heads, self.head_dim).transpose(0, 1)
        v = v.view(length, self.heads, self.head_dim).transpose(0, 1)
        kt = k.transpose(-2, -1)
        y = self._window_attn(q, kt, v, length)
        if self.use_full:
            y = y + self._full_attn(q, kt, v, length)
        if self.use_cumsum:
            y = y + torch.cumsum(v, dim=-2) * 0.05
        return self.out(y.transpose(0, 1).reshape(length, dim))


def _check_variant(label: str, *, use_full: bool, use_cumsum: bool) -> None:
    torch.manual_seed(0)
    model = RunningExampleModel(use_full=use_full, use_cumsum=use_cumsum).eval()
    example = torch.randn(8, 16)
    stream = torch.randn(12, 16)

    prog = synthesize_forward(model, example, max_length=24, derived_only=True)
    ret8 = prog.retention(8)
    ret20 = prog.retention(20)

    prog.reset()
    out_prefill = prog.append(stream[:4], allow_unverified_numerics=True)
    snap4 = prog.snapshot()
    out_mid = prog.append(stream[4:10], allow_unverified_numerics=True)
    with torch.no_grad():
        ref10 = model(stream[:10])
    err_inc = float((torch.cat([out_prefill, out_mid], dim=0) - ref10).abs().max())
    assert err_inc < 1e-5, f'{label}: incremental error {err_inc}'

    if ret20['recoverability'] == 'truncatable':
        prog.truncate(6)
        out_resumed = prog.append(stream[6:9], allow_unverified_numerics=True)
        with torch.no_grad():
            ref9 = model(stream[:9])[6:9]
        err_rec = float((out_resumed - ref9).abs().max())
        assert err_rec < 1e-5, f'{label}: truncate error {err_rec}'
        recovery = f'truncate(6) OK (err={err_rec:.2e})'
    else:
        rejected = False
        try:
            prog.truncate(6)
        except ValueError:
            rejected = True
        assert rejected, f'{label}: expected truncate() to be rejected'
        prog.restore(snap4)
        out_resumed = prog.append(stream[4:7], allow_unverified_numerics=True)
        with torch.no_grad():
            ref7 = model(stream[:7])[4:7]
        err_rec = float((out_resumed - ref7).abs().max())
        assert err_rec < 1e-5, f'{label}: snapshot restore error {err_rec}'
        recovery = f'truncate rejected; restore(4)+append OK (err={err_rec:.2e})'

    print(
        f'[{label}] recoverability={ret20["recoverability"]} '
        f'bounded={ret20["bounded"]} bytes@T=8:{ret8["retained_bytes"]}B '
        f'bytes@T=20:{ret20["retained_bytes"]}B shared_slots={ret20["shared_slots"]} '
        f'inc_err={err_inc:.2e} | {recovery}'
    )


def main() -> None:
    _check_variant('A+B+C (window + full + cumsum)', use_full=True, use_cumsum=True)
    _check_variant('A+C   (window + cumsum, O(w)) ', use_full=False, use_cumsum=True)
    _check_variant('A+B   (window + full, no carry)', use_full=True, use_cumsum=False)


if __name__ == '__main__':
    main()
