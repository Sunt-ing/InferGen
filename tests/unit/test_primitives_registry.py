#!/usr/bin/env python3
"""Fast CPU unit tests for the vertical-slice primitive registry and layer DAG.

Verifies:
  1. Registry registration of core structural primitives (gated_delta, key_decay, lightning_attention).
  2. Anonymous-rename invariance: changing module class and attribute names does not affect structural
     matching or fail-closed semantic certification (Constitution Red Line 2).
  3. Fail-closed safety: semantic mismatch refuses certification; unrelated modules return None.
  4. Forward-only layer DAG invariant (checks/layer_deps.py -> 0 violations).
"""
from __future__ import annotations

import copy
import importlib.util
import inspect
import sys
from pathlib import Path
from types import FunctionType

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.primitives import REGISTRY, DeltaPlan, SourceStep, candidate, certify, specification
from infergen.acceleration.primitives.gated_delta_core import reference_kernels
from checks.layer_deps import check_layer_deps

_depthwise_conv1d = F.conv1d


def _make_synthetic_linear_decay_block(cls_name: str, *, poison: bool = False) -> nn.Module:
    heads, dim = 2, 4
    hidden = heads * dim

    class _RMSNorm(nn.Module):
        def __init__(self, width: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width))
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.float()
            norm = norm * torch.rsqrt(norm.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            return self.weight * norm.to(x.dtype)

    class _Base(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.field_4 = heads
            self.field_5 = dim
            self.field_0 = nn.Linear(hidden, 3 * hidden, bias=False)
            self.field_8 = _RMSNorm(hidden)
            self.field_2 = nn.Linear(hidden, hidden, bias=False)
            self.field_1 = nn.Linear(hidden, hidden, bias=False)
            self.register_buffer("field_3", torch.tensor([0.1, 0.2], dtype=torch.float32).view(heads, 1, 1))
            self._poison = poison

        def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None):
            b, t, _ = hidden_states.shape
            qkv = F.silu(self.field_0(hidden_states)).reshape(b, t, self.field_4, 3 * self.field_5)
            q, k, v = [val.transpose(1, 2)[:, :, 0:1] for val in torch.split(qkv, self.field_5, dim=3)]
            state = past_key_values.get_linear_cache(0)
            state = torch.exp(-self.field_3) * state + torch.matmul(k.transpose(-1, -2), v)
            past_key_values.set_linear_cache(0, state)
            out = torch.cat([torch.matmul(q, state)], dim=-2).transpose(1, 2).reshape(b, t, self.field_4 * self.field_5)
            out = self.field_2(F.sigmoid(self.field_1(hidden_states)) * self.field_8(out))
            if self._poison:
                out = out * 2.0
            return out, None

    cls = type(cls_name, (_Base,), {})
    return cls().eval()


def _make_synthetic_gated_delta_block(
    *,
    hidden: int = 32,
    num_k_heads: int = 2,
    num_v_heads: int = 4,
    head_k_dim: int = 8,
    head_v_dim: int = 8,
    allow_neg_eigval: bool = False,
) -> nn.Module:
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    conv_dim = 2 * key_dim + value_dim

    class _GatedNorm(nn.Module):
        def __init__(self, width: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width))
            self.variance_epsilon = eps
            self.activation = "silu"

        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            dt = x.dtype
            y = x.float()
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
            y = self.weight * y.to(dt)
            return (y * F.silu(z.float())).to(dt)

    class _DeltaBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden
            self.key_dim = key_dim
            self.value_dim = value_dim
            self.head_k_dim = head_k_dim
            self.head_v_dim = head_v_dim
            self.ratio = num_v_heads // num_k_heads
            self.allow_neg = allow_neg_eigval
            self.in_proj_qkv = nn.Linear(hidden, conv_dim, bias=False)
            self.in_proj_z = nn.Linear(hidden, value_dim, bias=False)
            self.in_proj_b = nn.Linear(hidden, num_v_heads, bias=False)
            self.in_proj_a = nn.Linear(hidden, num_v_heads, bias=False)
            self.out_proj = nn.Linear(value_dim, hidden, bias=False)
            self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, bias=False)
            self.norm = _GatedNorm(head_v_dim)
            self.A_log = nn.Parameter(torch.zeros(num_v_heads))
            self.dt_bias = nn.Parameter(torch.zeros(num_v_heads))

        def forward(self, hidden_states, cache_params=None, **kwargs):
            batch, length, _ = hidden_states.shape
            mixed = self.in_proj_qkv(hidden_states)
            z = self.in_proj_z(hidden_states).reshape(batch, length, -1, self.head_v_dim)
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)
            if cache_params is not None:
                conv = cache_params.get_conv_state()
            else:
                conv = torch.zeros(batch, self.conv1d.weight.shape[0], self.conv1d.kernel_size[0] - 1,
                                   dtype=self.conv1d.weight.dtype, device=hidden_states.device)
            joined = torch.cat([conv, mixed.transpose(1, 2)], dim=-1).to(self.conv1d.weight.dtype)
            if cache_params is not None:
                conv.copy_(joined[:, :, -conv.shape[-1]:])
                cache_params.conv = conv
            mixed = F.silu(
                _depthwise_conv1d(joined, self.conv1d.weight.squeeze(1).unsqueeze(1), None, padding=0, groups=joined.shape[1])[:, :, -length:]
            ).to(hidden_states.dtype).transpose(1, 2)
            q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.reshape(batch, length, -1, self.head_k_dim)
            k = k.reshape(batch, length, -1, self.head_k_dim)
            v = v.reshape(batch, length, -1, self.head_v_dim)
            beta = b.sigmoid() * 2.0 if self.allow_neg else b.sigmoid()
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
            if self.ratio > 1:
                q = q.repeat_interleave(self.ratio, dim=2)
                k = k.repeat_interleave(self.ratio, dim=2)
            q, k, v, beta, g = [t.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format) for t in (q, k, v, beta, g)]
            q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / (q.shape[-1] ** 0.5)
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            if cache_params is not None:
                state = cache_params.get_recurrent_state().to(v)
            else:
                state = torch.zeros(batch, q.shape[1], self.head_k_dim, self.head_v_dim,
                                    dtype=v.dtype, device=v.device)
            output = torch.zeros_like(v)
            for idx in range(length):
                qt, kt, vt = q[:, :, idx], k[:, :, idx], v[:, :, idx]
                state = state * g[:, :, idx].exp()[..., None, None]
                delta = (vt - (state * kt.unsqueeze(-1)).sum(dim=-2)) * beta[:, :, idx].unsqueeze(-1)
                state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                output[:, :, idx] = (state * qt.unsqueeze(-1)).sum(dim=-2)
            if cache_params is not None:
                cache_params.update_recurrent_state(state)
            out = output.transpose(1, 2).contiguous().to(hidden_states.dtype)
            out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
            return self.out_proj(out.reshape(batch, length, -1))

    return _DeltaBlock().eval()


def _make_synthetic_key_decay_block(*, hidden: int = 32, heads: int = 4, dim: int = 8) -> nn.Module:
    v_dim = heads * dim
    conv_dim = 3 * v_dim

    class _ForgetGate(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.f_a_proj = nn.Linear(hidden, dim, bias=False)
            self.f_b_proj = nn.Linear(dim, v_dim, bias=False)
            self.A_log = nn.Parameter(torch.zeros(1, 1, heads, 1))
            self.dt_bias = nn.Parameter(torch.zeros(v_dim))

        def forward(self, x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
            g = (self.f_b_proj(self.f_a_proj(x)).float() + self.dt_bias.float().view(1, 1, -1)).view(shape)
            return -torch.exp(self.A_log.float()) * torch.where(g > 20.0, g, torch.log(1.0 + torch.exp(g)))

    class _Norm(nn.Module):
        def __init__(self, width: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(width))
            self.variance_epsilon = eps
            self.activation = "sigmoid"

        def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            dt = x.dtype
            y = x.float()
            y = self.weight.float() * (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))
            return (y * torch.sigmoid(z.float())).to(dt)

    class _KeyDecayBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_size = hidden
            self.num_heads = heads
            self.head_dim = dim
            self.value_dim = v_dim
            self.q_proj = nn.Linear(hidden, v_dim, bias=False)
            self.k_proj = nn.Linear(hidden, v_dim, bias=False)
            self.v_proj = nn.Linear(hidden, v_dim, bias=False)
            self.b_proj = nn.Linear(hidden, heads, bias=False)
            self.o_proj = nn.Linear(v_dim, hidden, bias=False)
            self.g_a_proj = nn.Linear(hidden, dim, bias=False)
            self.g_b_proj = nn.Linear(dim, v_dim, bias=False)
            self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=4, groups=conv_dim, bias=False)
            self.forget_gate = _ForgetGate()
            self.o_norm = _Norm(dim)

        def forward(self, hidden_states, cache_params=None, **kwargs):
            b, t, _ = hidden_states.shape
            shape = (b, t, -1, self.head_dim)
            if cache_params is not None:
                conv = cache_params.get_conv_state()
            else:
                conv = torch.zeros(b, self.conv1d.weight.shape[0], self.conv1d.kernel_size[0] - 1,
                                   dtype=self.conv1d.weight.dtype, device=hidden_states.device)
            qkv = torch.cat([self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)], dim=-1)
            joined = torch.cat([conv, qkv.transpose(1, 2)], dim=-1).to(self.conv1d.weight.dtype)
            if cache_params is not None:
                conv.copy_(joined[:, :, -conv.shape[-1]:])
                cache_params.conv = conv
            mixed = F.silu(
                _depthwise_conv1d(joined, self.conv1d.weight.squeeze(1).unsqueeze(1), None, padding=0, groups=joined.shape[1])[:, :, -t:]
            ).to(hidden_states.dtype).transpose(1, 2)
            q, k, v = [val.view(shape) for val in torch.split(mixed, [self.value_dim] * 3, dim=-1)]
            g = self.forget_gate(hidden_states, shape)
            q, k, v, g, beta = [val.to(torch.float32) for val in (q, k, v, g, torch.sigmoid(self.b_proj(hidden_states)))]
            q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (1 / (q.shape[-1] ** 0.5))
            k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            if cache_params is not None:
                state = cache_params.get_recurrent_state().to(v)
            else:
                state = torch.zeros(b, k.shape[2], self.head_dim, self.head_dim,
                                    dtype=v.dtype, device=v.device)
            output = torch.zeros(b, t, k.shape[2], v.shape[-1], dtype=v.dtype, device=v.device)
            for idx in range(t):
                qt, kt, vt = q[:, idx], k[:, idx], v[:, idx]
                state = state * g[:, idx][..., None].exp()
                delta = (vt - (state * kt[..., None]).sum(dim=-2)) * beta[:, idx][..., None]
                state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                output[:, idx] = (state * qt.unsqueeze(-1)).sum(dim=-2)
            if cache_params is not None:
                cache_params.update_recurrent_state(state.to(torch.float32))
            z = self.g_b_proj(self.g_a_proj(hidden_states)).view(shape)
            out = self.o_norm(output.to(hidden_states.dtype), z)
            return self.o_proj(out.reshape(b, t, -1))

    return _KeyDecayBlock().eval()


def _rename_block(source):
    block = copy.deepcopy(source)
    for layer in list(block.modules()):
        if type(layer) in (nn.Linear, nn.Conv1d):
            continue
        names = list(layer._modules) + list(layer._parameters) + list(layer._buffers)
        names.extend(k for k, v in vars(layer).items() if k != 'training' and type(v) in (int, bool, float, str))
        renamed = {name: f'attribute_{i}' for i, name in enumerate(names)}
        forward = inspect.unwrap(type(layer).forward)
        code = forward.__code__
        code = code.replace(co_names=tuple(renamed.get(name, name) for name in code.co_names))
        method = FunctionType(code, forward.__globals__, forward.__name__, forward.__defaults__, forward.__closure__)
        method.__kwdefaults__ = forward.__kwdefaults__
        layer.__class__ = type('Anonymous', (nn.Module,), {'forward': method})
        for name, new in reversed(list(renamed.items())):
            value = getattr(layer, name)
            buffer = name in layer._buffers
            delattr(layer, name)
            if buffer:
                layer.register_buffer(new, value)
            else:
                setattr(layer, new, value)
    return block


@torch.no_grad()
def _check_delta(source, expected, *, check_chunks=False):
    for param in source.parameters():
        param.normal_(0, 0.1)
    block = _rename_block(source.eval())
    spec, ok = REGISTRY.certify_module(block)
    assert spec.name == expected and ok is True
    plan = DeltaPlan(block, 2)
    assert type(plan.math) is spec.step_cls
    paths = specification(block)['weight_paths']
    assert set(paths.values()) == set(dict(block.named_parameters()))
    for role, path in paths.items():
        torch.testing.assert_close(block.get_parameter(path), source.get_parameter(role))
    state = tuple(torch.randn_like(t) for t in plan.initialize())
    with reference_kernels(source):
        if check_chunks:
            inputs = torch.randn(2, 9, source.hidden_size)
            prefix, cached = plan.step_chunk(plan.initialize(), inputs[:, :6])
            suffix, _ = plan.step_chunk(cached, inputs[:, 6:])
            torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), source(inputs))
        for _ in range(3):
            x = torch.randn(2, 1, source.hidden_size)
            y, *next_state = SourceStep(source)(x, *state)
            actual, state = plan.step(state, x)
            torch.testing.assert_close(actual, y)
            torch.testing.assert_close(state, tuple(next_state))

    class WrongState(type(block)):
        def forward(self, hidden_states, cache_params=None, **kwargs):
            result = super().forward(hidden_states, cache_params=cache_params, **kwargs)
            cache_params.recurrent = cache_params.recurrent + 1
            return result

    block.__class__ = WrongState
    assert REGISTRY.match_module(block) is spec
    try:
        certify(block)
    except ValueError as error:
        assert 'single-step arithmetic does not match' in str(error)
    else:
        raise AssertionError('changed recurrent state passed certification')


def test_registered_primitives() -> None:
    names = set(REGISTRY.registered_names())
    expected = {"gated_delta", "key_decay", "lightning_attention"}
    missing = expected - names
    assert not missing, f"missing expected primitives: {missing}"


def test_anonymous_rename_invariance_and_fail_closed() -> None:
    torch.manual_seed(0)
    mod_a = _make_synthetic_linear_decay_block("AnonymousOpAlpha_9182")
    mod_b = _rename_block(mod_a)

    spec_a = REGISTRY.match_module(mod_a)
    spec_b = REGISTRY.match_module(mod_b)
    assert spec_a is not None and spec_a.name == "lightning_attention"
    assert spec_b is not None and spec_b.name == "lightning_attention"

    cert_spec, _ = REGISTRY.certify_module(mod_a)
    assert cert_spec.name == "lightning_attention"
    assert candidate(mod_b) and certify(mod_b)
    from infergen.acceleration.primitives.lightning_attention import SourceStep as LinearSourceStep
    plan = DeltaPlan(mod_b, 2)
    state = plan.initialize()
    for _ in range(3):
        x = torch.randn(2, 1, 8)
        output, updated = LinearSourceStep(mod_a)(x, *state)
        actual, state = plan.step(state, x)
        torch.testing.assert_close(actual, output)
        torch.testing.assert_close(state[0], updated)

    poisoned = _make_synthetic_linear_decay_block("AnonymousPoisoned_4412", poison=True)
    assert REGISTRY.match_module(poisoned) is not None
    try:
        certify(poisoned)
    except ValueError as error:
        assert "state or output arithmetic differs" in str(error)
    else:
        raise AssertionError("poisoned module passed certification")

    _check_delta(_make_synthetic_gated_delta_block(hidden=32, num_k_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8), 'gated_delta', check_chunks=True)
    _check_delta(_make_synthetic_gated_delta_block(hidden=32, num_k_heads=2, num_v_heads=4, head_k_dim=16, head_v_dim=8, allow_neg_eigval=True), 'gated_delta', check_chunks=True)
    _check_delta(_make_synthetic_key_decay_block(hidden=32, heads=4, dim=8), 'key_decay', check_chunks=True)

    if importlib.util.find_spec('transformers.models.qwen3_5.modeling_qwen3_5') is not None:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5GatedDeltaNet

        scalar = Qwen3_5TextConfig(hidden_size=32, linear_num_key_heads=2, linear_num_value_heads=4,
                                   linear_key_head_dim=8, linear_value_head_dim=8)
        _check_delta(Qwen3_5GatedDeltaNet(scalar, 0), 'gated_delta', check_chunks=True)
    if importlib.util.find_spec('transformers.models.kimi_linear.modeling_kimi_linear') is not None:
        from transformers.models.kimi_linear.modeling_kimi_linear import KimiLinearConfig, KimiLinearDeltaAttention

        vector = KimiLinearConfig(hidden_size=32, linear_num_heads=4, linear_head_dim=8)
        _check_delta(KimiLinearDeltaAttention(vector, 0), 'key_decay', check_chunks=True)

    assert REGISTRY.match_module(nn.Linear(8, 8)) is None
    assert REGISTRY.certify_module(nn.Linear(8, 8)) is None


def test_layer_dag_clean() -> None:
    violations, edges = check_layer_deps()
    assert not violations, f"layer DAG violations found: {violations}"
    assert "kernels" not in edges, f"kernels layer must have 0 outgoing infergen imports, got {edges.get('kernels')}"


def main() -> int:
    from checks.run_checks import run_unit_tests
    return run_unit_tests(globals())


if __name__ == "__main__":
    raise SystemExit(main())
