"""Fast CPU unit tests for shared-KV recoverability, singleton normalization, and backend lowering fixes."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import types

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch import nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from infergen.backends import vllm as vllm_backend  # noqa: E402
from infergen.backends.transformers.hidden_stream import _Attention  # noqa: E402
from infergen.compiler.program.synthesize import _export_real_singleton  # noqa: E402
from infergen.planning import synthesize_forward  # noqa: E402


class _SharedKVRunningExample(nn.Module):
    def __init__(self, dim: int = 16, heads: int = 4, window: int = 4, *, use_cumsum: bool = False, full_first: bool = False):
        super().__init__()
        self.heads, self.head_dim, self.window = heads, dim // heads, window
        self.use_cumsum, self.full_first = use_cumsum, full_first
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def _window_attn(self, q, kt, v, length):
        pos = torch.arange(length, device=q.device)
        diff = pos[:, None] - pos[None, :]
        mask = (diff >= 0) & (diff < self.window)
        scores = (q @ kt) / math.sqrt(self.head_dim)
        return F.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1) @ v

    def _full_attn(self, q, kt, v, length):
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
        first, second = (
            (self._full_attn(q, kt, v, length), self._window_attn(q, kt, v, length))
            if self.full_first
            else (self._window_attn(q, kt, v, length), self._full_attn(q, kt, v, length))
        )
        y = first + second
        if self.use_cumsum:
            y = y + torch.cumsum(v, dim=-2) * 0.05
        return self.out(y.transpose(0, 1).reshape(length, dim))


def test_shared_kv_consumer_preserves_truncatable_recoverability():
    torch.manual_seed(0)
    x_ex = torch.randn(8, 16)
    x_full = torch.randn(12, 16)

    for full_first in (False, True):
        model = _SharedKVRunningExample(use_cumsum=False, full_first=full_first).eval()
        prog = synthesize_forward(model, x_ex, max_length=24, derived_only=True)
        ret = prog.retention(20)
        assert ret['recoverability'] == 'truncatable'
        assert ret['length_bound_items'] == []
        assert not ret['bounded']
        prog.reset()
        prog.append(x_full[:10], allow_unverified_numerics=True)
        prog.truncate(6)
        out = prog.append(x_full[6:9], allow_unverified_numerics=True)
        with torch.no_grad():
            ref = model(x_full[:9])[6:9]
        err = float((out - ref).abs().max())
        assert err < 1e-5

    carried = _SharedKVRunningExample(use_cumsum=True).eval()
    cprog = synthesize_forward(carried, x_ex, max_length=24, derived_only=True)
    cret = cprog.retention(20)
    assert cret['recoverability'] == 'length_bound'
    cprog.reset()
    cprog.append(x_full[:10], allow_unverified_numerics=True)
    rejected = False
    try:
        cprog.truncate(6)
    except ValueError:
        rejected = True
    assert rejected


def test_transformers_attention_wrapper_threads_shared_kv_states():
    class _ProducerAttn(nn.Module):
        def forward(self, hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None, shared_kv_states=None):
            shared_kv_states[0] = (hidden_states + 1.0, hidden_states + 2.0)
            return (hidden_states * 2.0,)

    class _ConsumerAttn(nn.Module):
        def forward(self, hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None, shared_kv_states=None):
            k, v = shared_kv_states[0]
            return (hidden_states + k + v,)

    prod = _Attention(_ProducerAttn(), outputs=('key', 'value', 'output'))
    cons = _Attention(_ConsumerAttn(), outputs=('output',))
    shared_dict: dict = {}
    ctx = (None, None, None, None, shared_dict)
    x = torch.ones(1, 3, 4)
    k_none, v_none, out_p = prod(x, ctx)
    (out_c,) = cons(out_p, ctx, k_none, v_none)
    assert k_none is None and v_none is None
    assert torch.equal(out_p, x * 2.0)
    assert torch.equal(out_c, x * 2.0 + (x + 1.0) + (x + 2.0))


def test_export_real_singleton_normalizes_aten_diff():
    class _DiffPosModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(32, 8)

        def forward(self, tokens):
            pos = torch.arange(tokens.shape[0], device=tokens.device)
            d = torch.diff(pos, prepend=pos[:1] - 1, dim=0)
            return self.emb(tokens) + d.to(torch.float32).unsqueeze(-1)

    model = _DiffPosModel().eval()
    ex = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    real = _export_real_singleton(model, ex, ex[:1].clone())
    targets = {str(n.target) for n in real.graph.nodes if n.op == 'call_function'}
    assert 'aten.diff.default' not in targets


def test_vllm_emit_generic_history_and_2d_attention_fail_closed():
    torch.manual_seed(0)
    ex = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)

    class _TinyHistoryLM(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16, heads: int = 2):
            super().__init__()
            self.heads = heads
            self.emb = nn.Embedding(vocab, dim)
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.out = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, tokens):
            x = self.emb(tokens)
            length, dim = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(length, self.heads, dim // self.heads).transpose(0, 1)
            k = k.view(length, self.heads, dim // self.heads).transpose(0, 1)
            v = v.view(length, self.heads, dim // self.heads).transpose(0, 1)
            mask = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(dim // self.heads)
            y = (F.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1) @ v).transpose(0, 1).reshape(length, dim)
            return self.lm_head(x + self.out(y))

    with tempfile.TemporaryDirectory() as td:
        emitted = vllm_backend.emit(
            td, _TinyHistoryLM().eval(), ex, architecture='TinyHistEmit', max_length=16, allow_unverified_numerics=True,
        )
        assert emitted is not None and emitted.is_file()

    class _Rank2StdAttn(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16, heads: int = 2):
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.attn = nn.Module()
            self.attn.head_dim = dim // heads
            self.attn.q_proj = nn.Linear(dim, dim, bias=False)
            self.attn.k_proj = nn.Linear(dim, dim, bias=False)
            self.attn.v_proj = nn.Linear(dim, dim, bias=False)
            self.attn.o_proj = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, tokens):
            x = self.emb(tokens)
            length, dim = x.shape
            q = self.attn.q_proj(x).view(length, 2, dim // 2).transpose(0, 1)
            k = self.attn.k_proj(x).view(length, 2, dim // 2).transpose(0, 1)
            v = self.attn.v_proj(x).view(length, 2, dim // 2).transpose(0, 1)
            mask = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(dim // 2)
            out = (F.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1) @ v).transpose(0, 1).reshape(length, dim)
            return self.lm_head(x + self.attn.o_proj(out))

    err_msg = ''
    try:
        with tempfile.TemporaryDirectory() as td:
            vllm_backend.emit(td, _Rank2StdAttn().eval(), ex, architecture='Rank2Fail', max_length=16)
    except ValueError as exc:
        err_msg = str(exc)
    assert 'rank-3' in err_msg


def test_vllm_emit_auto_wraps_batched_config_causal_lm():
    torch.manual_seed(0)

    class _BatchedStub(nn.Module):
        def __init__(self, vocab: int = 32, dim: int = 16, heads: int = 2):
            super().__init__()
            self.heads = heads
            self.config = types.SimpleNamespace(max_position_embeddings=16, rope_theta=10000.0)
            self.emb = nn.Embedding(vocab, dim)
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.out = nn.Linear(dim, dim, bias=False)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return self.lm_head

        def forward(self, input_ids, use_cache: bool = False, output_hidden_states: bool = False):
            x = self.emb(input_ids).squeeze(0)
            length, dim = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(length, self.heads, dim // self.heads).transpose(0, 1)
            k = k.view(length, self.heads, dim // self.heads).transpose(0, 1)
            v = v.view(length, self.heads, dim // self.heads).transpose(0, 1)
            mask = torch.arange(length)[None, :] <= torch.arange(length)[:, None]
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(dim // self.heads)
            y = (F.softmax(scores.masked_fill(~mask, float('-inf')), dim=-1) @ v).transpose(0, 1).reshape(length, dim)
            hidden = (x + self.out(y)).unsqueeze(0)
            return types.SimpleNamespace(logits=self.lm_head(hidden), hidden_states=(hidden,) if output_hidden_states else None)

    ex = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    with tempfile.TemporaryDirectory() as td:
        emitted = vllm_backend.emit(
            td, _BatchedStub().eval(), ex, architecture='BatchedStubEmit', max_length=16, allow_unverified_numerics=True,
        )
        assert emitted is not None and emitted.is_file()
