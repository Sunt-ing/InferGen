#!/usr/bin/env python3
"""CPU unit tests for Program explicit composition and state lifecycle."""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import nn
from torch.nn import functional as F

from infergen.compiler.program import Program, synthesize_stream


class _TinyCausalAttn(nn.Module):
    """Minimal pure-PyTorch causal self-attention block for fast CPU synthesis."""

    def __init__(self, width: int = 8, heads: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(t, self.heads, self.head_dim).transpose(0, 1)
        k = k.view(t, self.heads, self.head_dim).transpose(0, 1)
        v = v.view(t, self.heads, self.head_dim).transpose(0, 1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        pos = torch.arange(t, device=x.device)
        mask = pos[:, None] >= pos[None, :]
        scores = scores.masked_fill(~mask, float('-inf'))
        attn = torch.matmul(F.softmax(scores, dim=-1), v)
        return self.out(attn.transpose(0, 1).reshape(t, d))


def _build_program() -> tuple[_TinyCausalAttn, Program, torch.Tensor]:
    torch.manual_seed(7)
    model = _TinyCausalAttn(width=8, heads=2).eval()
    seq = torch.randn(10, 8)
    prog = synthesize_stream(model, seq[:4], max_length=16)
    return model, prog, seq


def test_composition_delegates_and_no_mixins() -> None:
    _, prog, _ = _build_program()
    for cls in type(prog).__mro__:
        assert 'Mixin' not in cls.__name__, f'unexpected Mixin base on Program: {cls}'
    for attr in ('_state_mgr', '_deposit_mgr', '_cuda_decoder', '_append_exec'):
        delegate = getattr(prog, attr, None)
        assert delegate is not None, f'missing composed delegate: {attr}'
        assert delegate.p is prog
    allowed_private_methods = {
        '_attach_delegates',
        '_make_singleton_fn',
        '_row_at',
        '_current_state_binding',
        '_rollback_on_failure',
        '_bank_rows',
        '_input_side',
    }
    actual_private_methods = {
        name for name, obj in vars(Program).items()
        if name.startswith('_') and not name.startswith('__') and callable(obj)
        and name not in ('_ORIG_ROW_AT', '_ORIG_ROLLBACK')
    }
    assert actual_private_methods <= allowed_private_methods, (
        f'unexpected private forwarding methods on Program: {sorted(actual_private_methods - allowed_private_methods)}'
    )


def test_clone_isolation_and_state_lifecycle() -> None:
    model, prog, seq = _build_program()
    with torch.no_grad():
        ref = model(seq)
    # Prefill 4 tokens, then clone and diverge
    out0 = prog.append(seq[:4], allow_unverified_numerics=True)
    assert torch.allclose(out0, ref[:4], atol=1e-5, rtol=1e-5)

    cloned = prog.clone()
    for attr in ('_state_mgr', '_deposit_mgr', '_cuda_decoder', '_append_exec'):
        assert getattr(cloned, attr) is not getattr(prog, attr)
        assert getattr(cloned, attr).p is cloned

    # Advance clone with different tokens; original must remain unaffected
    alt_tok = torch.randn(2, 8)
    _ = cloned.append(alt_tok, allow_unverified_numerics=True)
    assert cloned.position == 6 and prog.position == 4

    snap = prog.snapshot()
    out_next = prog.append(seq[4:7], allow_unverified_numerics=True)
    assert torch.allclose(out_next, ref[4:7], atol=1e-5, rtol=1e-5)
    assert prog.position == 7

    # Truncate back to 5 and verify next step matches reference
    prog.truncate(5)
    assert prog.position == 5
    out_after_trunc = prog.append(seq[5:7], allow_unverified_numerics=True)
    assert torch.allclose(out_after_trunc, ref[5:7], atol=1e-5, rtol=1e-5)

    # Restore snapshot at position 4 and replay
    prog.restore(snap)
    assert prog.position == 4
    out_after_restore = prog.append(seq[4:6], allow_unverified_numerics=True)
    assert torch.allclose(out_after_restore, ref[4:6], atol=1e-5, rtol=1e-5)

    # Reset and describe / retention metadata sanity
    prog.reset()
    assert prog.position == 0
    ret = prog.retention(16)
    desc = prog.describe()
    assert isinstance(ret, dict) and 'truncatable' in ret
    assert isinstance(desc, dict) and 'schedule' in desc and desc['mode'] == 'derived'


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == '__main__':
    raise SystemExit(main())
