# EXEMPT-REASON: the `gpt2_shared_prefix` model, imported by `plan_vs_manual.CASES` and by the suites that read that list
import torch
import torch.nn as nn

from extended_suite import (attend, causal_mask, gelu_approx, merge_heads,
                            qkv_heads, split_heads)

class Gpt2SharedPrefix(nn.Module):

    def __init__(self, d=8, h=2, T=96, cross_layers=2):
        super().__init__()
        self.h = h
        self.pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ln_prefix = nn.LayerNorm(d)
        self.prefix_kv = nn.Linear(d, 2 * d)
        self.cross_q = nn.ModuleList([nn.Linear(d, d) for _ in range(cross_layers)])
        self.cross_proj = nn.ModuleList([nn.Linear(d, d) for _ in range(cross_layers)])
        self.fc, self.out = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        T, D = x.shape
        x = x + self.pos[:T]
        n = self.ln1(x)
        q, k, v = qkv_heads(self.qkv(n), self.h)
        x = x + self.proj(merge_heads(attend(q, k, v, self.h, D, T)))
        prefix = self.prefix_kv(self.ln_prefix(n))
        pk, pv = [split_heads(t, self.h) for t in prefix.chunk(2, dim=-1)]
        for query, proj in zip(self.cross_q, self.cross_proj):
            cq = split_heads(query(n), self.h)
            x = x + proj(merge_heads(attend(cq, pk, pv, self.h, D, T)))
        n = self.ln2(x)
        return x + self.out(gelu_approx(self.fc(n)))

__all__ = ['Gpt2SharedPrefix', 'causal_mask']
