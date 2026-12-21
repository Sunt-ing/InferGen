# EXEMPT-REASON: synthetic model module for one `plan_vs_manual.py` case, imported by that suite: it writes no artifact and has no entry point of its own, and its only verdict is the case row the s
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

D = 16
DV = 8
DAMPING = 0.02

class LinearKda(nn.Module):

    def __init__(self, d=D, dv=DV):
        super().__init__()
        self.d, self.dv, self.damping = d, dv, DAMPING
        self.qk = nn.Linear(d, 2 * d)
        self.v = nn.Linear(d, dv)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(dv, d)

    def decay(self, x):
        return 1.0 - self.damping * torch.sigmoid(self.gate(x))

    def forward(self, x):
        q, k = self.qk(x).chunk(2, dim=-1)
        v = self.v(x)
        a = self.decay(x)
        P = torch.cumprod(a, dim=0)
        S = P[:, :, None] * torch.cumsum(k[:, :, None] * v[:, None, :] / P[:, :, None], dim=0)
        o = (q[:, :, None] * S).sum(dim=1)
        return torch.cumsum(x + self.out(o), dim=0)
