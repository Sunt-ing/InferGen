# Portions (`expand_kv`, `_SparseIndexerRef`, `_SparseMLARef`) are adapted and
# modified from HuggingFace Transformers v5.22.2 (deepseek_v32, glm_moe_dsa,
# hy_v4, axk2), Copyright 2025-2026 HuggingFace / Tencent HunYuan / SK Telecom,
# licensed under Apache-2.0 (see LICENSE).
"""Standard, sparse MLA, routed, differential, and shared-KV attention specs."""
import copy
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.structured_region import reference as _reference, signature as _signature
from infergen.compiler.capture.contract import export_forward

from infergen.acceleration.specs.core_specs import (
    _require,
    _copy,
    _make_mod,
    _attr_path,
    _all_type,
    _norm_eps,
    _is_finite,
    _linear_alias,
    _is_plain_linear,
    _sig_linear,
    _sig_rms_norm,
    _sig_rotary_neox,
    _sig_repeat_heads,
    _check_shared_mlp,
    _rotate_half,
    _rotary_neox,
    _rotary_interleaved,
    _apply_act,
    _seg_route,
    _seg_linear,
    repeat_heads,
    NormMath,
    UnitNormMath,
    MLPMath,
    linear_binding,
)

class AttentionMath(nn.Module):
    def __init__(self, source, qk_norm, rope_neox, scale=None, softcap=None, eager=False, norm_after=False,
                 centered=False, output_norm=False, key_multiplier=None, rope_repeat=False, rotary_dim=None,
                 norm_post_rope=False, explicit_heads=False, norm_names=('q_norm', 'k_norm'), output_gate=False,
                 layout=None, explicit_contiguous=False, sink=False, rope_chunk=False, no_rope=False,
                 position_scaling=None, permuted_heads=False):
        super().__init__()
        qw = linear_binding(source.q_proj)[1].weight
        outs = [n for n, c in source.named_children() if isinstance(c, nn.Linear)
                and n not in ('q_proj', 'k_proj', 'v_proj', 'gate_proj', 'g_proj') and c.weight.shape == (qw.shape[1], qw.shape[0])]
        self.output = 'o_proj' if hasattr(source, 'o_proj') else ('out_proj' if hasattr(source, 'out_proj') else (outs[0] if len(outs) == 1 else None))
        _require(self.output is not None, 'attention output projection has no unique linear weight binding')
        _copy(self, source, 'q_proj', 'k_proj', 'v_proj', self.output)
        self.q_width, self.kv_width = qw.shape[0] // (2 if output_gate == 'packed_query' else 1), linear_binding(source.k_proj)[1].weight.shape[0]
        self.layout, self.permuted_heads, self.norm_names, self.output_gate, self.explicit_contiguous = (
            layout, permuted_heads, norm_names, output_gate, explicit_contiguous)
        self.sinks, self.sink_kind, self.rope_chunk, self.no_rope, self.position_scaling = (
            (source.sinks if sink else None), sink, rope_chunk, no_rope, position_scaling)
        self.scale_attn, self.gate_bias, self.gate_per_head = (
            getattr(source, 'scale_attn', None), getattr(source, 'gate_bias', None), getattr(source, 'gate_per_head', False))
        if output_gate == 'softplus':
            self.g_proj = source.g_proj
        elif output_gate and output_gate != 'packed_query':
            self.gate_proj = source.gate_proj
        for name in norm_names:
            setattr(self, name, NormMath(getattr(source, name), centered) if qk_norm else nn.Identity())
        self.attn_sub_norm = NormMath(source.attn_sub_norm, False) if output_norm else nn.Identity()
        self.explicit_heads, self.norm_after, self.norm_post_rope, self.key_multiplier, self.rope_repeat, self.rope_neox, self.dim = (
            explicit_heads, norm_after, norm_post_rope, key_multiplier, rope_repeat, rope_neox, source.head_dim)
        kv_heads, vw = self.kv_width // self.dim, linear_binding(source.v_proj)[1].weight.shape[0]
        _require(kv_heads and not vw % kv_heads, 'value projection must contain one complete vector per KV head')
        self.value_dim, self.value_scale = vw // kv_heads, getattr(source, 'v_scale', None)
        self.rotary_dim, self.scale = (self.dim if rotary_dim is None else rotary_dim), (self.dim ** -.5 if scale is None else scale)
        self.softcap, self.eager, self.groups, self.dynamic_bias = softcap, eager, self.q_width // self.kv_width, hasattr(source, 'dt_proj') and hasattr(source, 'A')
        if self.dynamic_bias:
            _copy(self, source, 'dt_proj', 'A', 'keep_window_size')

    def normalize(self, x, index):
        return getattr(self, self.norm_names[index])(x)

    def rotate(self, x):
        return _rotate_half(x, self.rotary_dim, inverse=self.rope_neox == 'inverse') if self.rope_neox else torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).flatten(-2)

    def _forward_layout(self, x, cos, sin, mask):
        b, t, width = x.shape
        h = self.q_width // self.dim
        d = self.dim
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        if self.layout in ('query_bmm', 'query_bmm_clamp', 'query_sdpa'):
            q = (q * self.scale).view(b, -1 if self.layout == 'query_sdpa' else t, h, d).transpose(1, 2)
            kv_t, kv_h = (t, -1) if self.layout == 'query_bmm_clamp' else (-1, h)
            k = k.view(b, kv_t, kv_h, d).transpose(1, 2)
            v = v.view(b, kv_t, kv_h, d).transpose(1, 2)
            if self.layout == 'query_sdpa':
                y = F.scaled_dot_product_attention(q, k, v, cos, scale=1.0).transpose(1, 2).reshape(b, t, -1).contiguous()
            else:
                q = q.reshape(b * h, -1, d)
                k = k.reshape(b * h, -1, d)
                v = v.reshape(b * h, -1, d)
                scores = torch.bmm(q, k.transpose(1, 2)).view(b, h, t, t) + cos
                if self.layout == 'query_bmm_clamp':
                    scores = torch.max(scores, torch.full((), torch.finfo(scores.dtype).min, device=scores.device))
                weights = F.softmax(scores.view(b * h, t, t), dim=-1)
                if self.layout == 'query_bmm_clamp':
                    weights = weights.view(b, h, t, t).view(b * h, t, t)
                y = torch.bmm(weights, v).view(b, h, t, d).transpose(1, 2).reshape(b, t, width)
            return getattr(self, self.output)(y)
        q, k, v = (a.view(b, t, h, d) for a in (q, k, v))
        move = (lambda a: a.permute(0, 2, 1, 3)) if self.permuted_heads else (lambda a: a.transpose(1, 2))
        v = move(v)
        if self.layout == 'rotary_before_heads':
            q = _rotary_interleaved(q, cos, sin, self.rotary_dim)
            k = _rotary_interleaved(k, cos, sin, self.rotary_dim)
        q = move(q)
        k = move(k)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2))
        if self.layout == 'rotary_before_heads':
            scores = scores / self.scale_attn + mask
        else:
            scores = torch.where(cos, scores, torch.tensor(torch.finfo(scores.dtype).min, dtype=scores.dtype, device=scores.device)) + sin
        y = move(torch.matmul(F.softmax(scores, dim=-1).to(v.dtype), v)).contiguous().view(b, t, h * d)
        return getattr(self, self.output)(y)

    def _apply_rotary_and_position(self, q, k, cos, sin, mask, positions):
        if self.no_rope:
            mask = cos
        else:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        if self.rope_repeat:
            cos = cos[..., :self.rotary_dim // 2].repeat_interleave(2, dim=-1)
            sin = sin[..., :self.rotary_dim // 2].repeat_interleave(2, dim=-1)
        if self.rotary_dim != self.dim:
            q, q_pass = q[..., :self.rotary_dim], q[..., self.rotary_dim:]
            k, k_pass = k[..., :self.rotary_dim], k[..., self.rotary_dim:]
        if not self.no_rope:
            if self.rope_chunk:
                rot = lambda a: (lambda f, s: torch.cat((f * cos - s * sin, s * cos + f * sin), dim=-1))(*a.chunk(2, dim=-1))
                q, k = rot(q), rot(k)
            else:
                q = q * cos + self.rotate(q) * sin
                k = k * cos + self.rotate(k) * sin
        if self.rotary_dim != self.dim:
            q = torch.cat((q, q_pass), -1)
            k = torch.cat((k, k_pass), -1)
        if self.norm_post_rope:
            q = self.normalize(q, 0)
            k = self.normalize(k, 1)
        if self.position_scaling is not None:
            ps = self.position_scaling
            q = q * (1 + ps['beta'] * torch.log(1 + torch.floor(positions / ps['original'])))[:, None, :, None].to(q.dtype)
        return q, k, mask

    def _apply_dynamic_bias(self, x, v, mask):
        dt = self.dt_proj(v.transpose(1, 2).reshape(v.shape[0], v.shape[-2], -1))
        bias = torch.exp(self.A * F.softplus(dt)).transpose(-1, -2)[:, :, None, :].expand(-1, -1, x.shape[1], -1)
        minimum = torch.finfo(x.dtype).min
        if mask.dtype == torch.bool:
            mask = torch.where(mask, torch.full((), 0.0, device=mask.device, dtype=x.dtype), minimum)
        bias = bias.masked_fill(mask[:, :, :, :bias.shape[-1]] != 0, minimum)
        if bias.shape[-1] > self.keep_window_size:
            active = torch.zeros_like(bias, dtype=x.dtype, device=bias.device).scatter(
                -1, bias.topk(self.keep_window_size, dim=-1, largest=True, sorted=False).indices, 1.0,
            )
            bias = bias.masked_fill(active == 0.0, minimum)
        return repeat_heads(bias, self.groups) if self.groups != 1 and self.dt_proj.out_features == self.kv_width // self.dim else bias

    def _attend(self, q, k, v, mask):
        if not self.eager:
            return F.scaled_dot_product_attention(q, k, v, mask, scale=self.scale)
        scores = torch.matmul(q, k.transpose(2, 3)) * self.scale
        if self.softcap is not None:
            scores = torch.tanh(scores / self.softcap) * self.softcap
        scores = scores + mask
        if self.sinks is not None and self.sink_kind != 'lse':
            sinks = self.sinks.reshape(1, -1, 1, 1)
            sink_col = sinks.expand(*scores.shape[:-1], 1) if self.sink_kind == 'plain' else sinks.expand(q.shape[0], -1, q.shape[-2], -1)
            scores = torch.cat([scores, sink_col], dim=-1)
            if self.sink_kind == 'stabilized':
                scores = scores - scores.max(dim=-1, keepdim=True).values
            sm_kwargs = {} if self.sink_kind == 'plain' else {'dtype': scores.dtype}
            weights = F.softmax(scores, dim=-1, **sm_kwargs)[..., :-1].to(v.dtype)
            return torch.matmul(weights, v)
        sink_scale = None
        if self.sink_kind == 'lse':
            sink_scale = (torch.logsumexp(scores, dim=-1) - self.sinks.view(1, -1, 1)).to(torch.float32).sigmoid()
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(weights, v)
        return out * sink_scale.unsqueeze(-1).to(out.dtype) if sink_scale is not None else out

    def _apply_output_gate(self, x, x_input, input_shape, gate):
        x = x.transpose(1, 2)
        if self.output_gate is True:
            if self.gate_bias is not None:
                gate = self.gate_proj(x_input).view_as(x) + self.gate_bias[None, None, :, None]
            x = torch.sigmoid(gate) * x
        if self.explicit_contiguous:
            x = torch.ops.aten.contiguous.default(x)
        if gate is not None or self.output_gate == 'flat':
            x = x.reshape(*input_shape, -1).contiguous()
        else:
            x = x.contiguous().reshape(*input_shape, -1)
        if self.output_gate == 'flat':
            x = x * torch.sigmoid(self.gate_proj(x_input))
        elif self.output_gate == 'packed_query':
            x = x * torch.sigmoid(gate)
        elif self.output_gate == 'softplus':
            gate = F.softplus(self.g_proj(x_input).float()).to(x.dtype)
            x = (x.view(*input_shape, -1, self.dim) * gate.unsqueeze(-1)).view(*input_shape, -1) if self.gate_per_head else x * gate
        return getattr(self, self.output)(self.attn_sub_norm(x))

    def forward(self, x, cos, sin=None, mask=None, positions=None):
        if self.layout is not None:
            return self._forward_layout(x, cos, sin, mask)
        x_input = x
        input_shape = x.shape[:-1]
        shape = (*input_shape, -1, self.dim)
        q_shape = (*input_shape, self.q_width // self.dim, self.dim) if self.explicit_heads else shape
        kv_shape = (*input_shape, self.kv_width // self.dim, self.dim) if self.explicit_heads else shape
        gate = self.gate_proj(x).view(shape) if self.output_gate is True and self.gate_bias is None else None
        q = self.q_proj(x)
        k = self.k_proj(x)
        if self.output_gate == 'packed_query':
            q, gate = torch.chunk(q.view(*input_shape, -1, self.dim * 2), 2, dim=-1)
            gate = gate.reshape(*input_shape, -1)
        if self.norm_after == 'projection':
            q = self.normalize(q, 0).view(q_shape).transpose(1, 2)
            k = self.normalize(k, 1).view(kv_shape).transpose(1, 2)
        elif self.norm_post_rope:
            q = q.view(q_shape).transpose(1, 2)
            k = k.view(kv_shape).transpose(1, 2)
        elif self.norm_after:
            q = self.normalize(q.view(q_shape).transpose(1, 2), 0)
            k = self.normalize(k.view(kv_shape).transpose(1, 2), 1)
        else:
            q = self.normalize(q.view(q_shape), 0).transpose(1, 2)
            k = self.normalize(k.view(kv_shape), 1).transpose(1, 2)
        if self.key_multiplier is not None:
            k = k * self.key_multiplier
        v_shape = kv_shape if self.value_dim == self.dim else (
            (*input_shape, self.kv_width // self.dim, self.value_dim) if self.explicit_heads else (*input_shape, -1, self.value_dim)
        )
        v = self.v_proj(x).view(v_shape).transpose(1, 2)
        if self.value_scale is not None:
            v = v * self.value_scale
        q, k, mask = self._apply_rotary_and_position(q, k, cos, sin, mask, positions)
        if self.dynamic_bias:
            mask = self._apply_dynamic_bias(x, v, mask)
        k = repeat_heads(k, self.groups)
        v = repeat_heads(v, self.groups)
        out = self._attend(q, k, v, mask)
        return self._apply_output_gate(out, x_input, input_shape, gate)

class RotatedValueAttentionMath(nn.Module):
    def __init__(self, source, rotary_dim):
        super().__init__()
        _copy(self, source, 'q_a_proj', 'q_b_proj', 'kv_proj', 'o_b_proj')
        self.q_a_norm, self.q_b_norm, self.kv_norm = NormMath(source.q_a_norm, False), UnitNormMath(_norm_eps(source.q_b_norm)), NormMath(source.kv_norm, False)
        self.o_a_proj = _make_mod(weight=source.o_a_proj.weight)
        self.groups, self.dim, self.rotary_dim = source.o_a_proj.n_groups, source.head_dim, rotary_dim
        self.heads, self.scale, self.sinks = source.q_b_proj.out_features // self.dim, source.scaling, source.sinks
        width, rank = self.q_a_proj.in_features, self.q_a_proj.out_features
        _require(min(self.dim, self.groups, self.heads) > 0 and 0 < rotary_dim <= self.dim and not rotary_dim % 2
                 and self.q_b_proj.in_features == rank and self.q_b_proj.out_features == self.heads * self.dim
                 and self.kv_proj.weight.shape == (self.dim, width) and self.q_a_norm.weight.shape == (rank,)
                 and self.kv_norm.weight.shape == (self.dim,) and getattr(source.q_b_norm, 'weight', None) is None
                 and not self.heads * self.dim % self.groups and not self.o_b_proj.in_features % self.groups
                 and self.o_a_proj.weight.shape == (self.o_b_proj.in_features, self.heads * self.dim // self.groups)
                 and self.o_b_proj.out_features == width and self.sinks.shape == (self.heads,)
                 and all(getattr(source, n).bias is None for n in ('q_a_proj', 'q_b_proj', 'kv_proj', 'o_a_proj', 'o_b_proj'))
                 and all(_is_finite(v, True) for v in (self.scale, self.q_a_norm.eps, self.q_b_norm.eps, self.kv_norm.eps)),
                 'rotated shared values require bias-free low-rank projections, complete head groups and positive RMS epsilon')
    def rotary(self, x, cos, sin):
        cos, sin = cos.repeat_interleave(2, dim=-1).unsqueeze(1), sin.repeat_interleave(2, dim=-1).unsqueeze(1)
        nope, rope = x[..., :-self.rotary_dim], x[..., -self.rotary_dim:]
        return torch.cat([nope, (rope.float() * cos + torch.stack((-rope[..., 1::2], rope[..., 0::2]), dim=-1).flatten(-2).float() * sin).to(x.dtype)], dim=-1)
    def project_output(self, output, input_shape):
        grouped = output.reshape(*input_shape, self.groups, -1)
        w = grouped.shape[-1]
        grouped = torch.bmm(grouped.reshape(-1, self.groups, w).transpose(0, 1), self.o_a_proj.weight.view(self.groups, -1, w).transpose(1, 2)).transpose(0, 1)
        return self.o_b_proj(grouped.reshape(*input_shape, self.groups, -1).flatten(2))
    def forward(self, x, cos, sin, mask):
        shape = (*x.shape[:-1], -1, self.dim)
        q = self.rotary(self.q_b_norm(self.q_b_proj(self.q_a_norm(self.q_a_proj(x))).view(shape).transpose(1, 2)), cos, sin)
        kv = self.rotary(self.kv_norm(self.kv_proj(x)).view(shape).transpose(1, 2), cos, sin)
        key, value = repeat_heads(kv, self.heads, force=True), repeat_heads(kv, self.heads, force=True)
        combined = torch.cat([torch.matmul(q, key.transpose(2, 3)) * self.scale + mask,
                              self.sinks.reshape(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[-2], -1)], dim=-1)
        output = torch.matmul(F.softmax(combined, dim=-1, dtype=combined.dtype)[..., :-1].to(value.dtype), value).transpose(1, 2).contiguous()
        return self.project_output(self.rotary(output.transpose(1, 2), cos, -sin).transpose(1, 2), x.shape[:-1])

class DenseMLPMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.c_fc, self.c_proj = source.c_fc, source.c_proj
    def forward(self, x):
        return self.c_proj(_apply_act(self.c_fc(x), 'gelu_new'))

class _SpecConfig(SimpleNamespace):
    def to_dict(self):
        return copy.deepcopy(vars(self))

def _as_config(cfg):
    return _SpecConfig(**copy.deepcopy(cfg)) if isinstance(cfg, dict) else copy.deepcopy(cfg)

class _RefRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6, *, centered=False):
        super().__init__()
        self.centered = centered
        self.eps = self.variance_epsilon = eps
        self.weight = nn.Parameter((torch.zeros if centered else torch.ones)(hidden_size))
    def forward(self, hidden_states):
        normed = hidden_states.to(torch.float32)
        normed = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.centered:
            return (normed * (1.0 + self.weight.float())).type_as(hidden_states)
        return self.weight * normed.to(hidden_states.dtype)

def _yarn_apply_mscale(rope_parameters, scaling):
    if rope_parameters and rope_parameters.get('rope_type', 'default') != 'default':
        mscale_all_dim = rope_parameters.get('mscale_all_dim', 0)
        factor = rope_parameters['factor']
        if mscale_all_dim and factor > 1:
            mscale = 0.1 * mscale_all_dim * math.log(factor) + 1.0
            scaling = scaling * mscale * mscale
    return scaling

def _rope_half(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return _rotary_neox(q, cos, sin), _rotary_neox(k, cos, sin)

def _rope_partial(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    rd = cos.shape[-1]
    return _rotary_neox(q, cos, sin, rd), _rotary_neox(k, cos, sin, rd)

def _rope_interleave(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos[..., :cos.shape[-1] // 2].unsqueeze(unsqueeze_dim), sin[..., :sin.shape[-1] // 2].unsqueeze(unsqueeze_dim)
    rot = lambda v: torch.cat([v[..., 0::2] * cos - v[..., 1::2] * sin, v[..., 1::2] * cos + v[..., 0::2] * sin], dim=-1)
    return rot(q), rot(k)

def _rope_complex(xq, xk, freqs_cis, unsqueeze_dim=1):
    freqs = freqs_cis.unsqueeze(unsqueeze_dim)
    if freqs.device != xq.device:
        freqs = freqs.to(xq.device)
    rot = lambda t: torch.view_as_real(torch.view_as_complex(t.float().reshape(*t.shape[:-1], -1, 2)) * freqs).flatten(3).type_as(t)
    return rot(xq), rot(xk)

def _sdpa_ref(query, key, value, mask, scaling, kv_groups):
    if kv_groups > 1:
        key, value = repeat_heads(key, kv_groups), repeat_heads(value, kv_groups)
    is_causal = query.shape[2] > 1 and mask is None
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, dropout_p=0.0, scale=scaling, is_causal=is_causal).transpose(1, 2).contiguous()

class _MLABaseRef(nn.Module):
    def __init__(self, config, *, norm_eps=None):
        super().__init__()
        self.config = config
        self.hidden_size, self.num_heads = config.hidden_size, config.num_attention_heads
        self.q_lora_rank, self.kv_lora_rank = config.q_lora_rank, config.kv_lora_rank
        self.qk_nope_head_dim, self.qk_rope_head_dim = config.qk_nope_head_dim, config.qk_rope_head_dim
        self.v_head_dim, self.qk_head_dim = config.v_head_dim, config.qk_nope_head_dim + config.qk_rope_head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        bias = getattr(config, 'attention_bias', False)
        eps = getattr(config, 'rms_norm_eps', 1e-6) if norm_eps is None else norm_eps
        self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=bias)
        self.kv_a_layernorm = _RefRMSNorm(self.kv_lora_rank, eps=eps)
        self.kv_b_proj = nn.Linear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=bias)
        self.scaling = _yarn_apply_mscale(config.rope_parameters, self.qk_head_dim ** (-0.5))

    def _project_kv_latent(self, hidden_states, b, t, *, kv_scale=None):
        kv_nope, k_rot = torch.split(self.kv_a_proj_with_mqa(hidden_states), [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_nope = self.kv_a_layernorm(kv_nope)
        if kv_scale is not None:
            kv_nope = kv_nope * kv_scale
        return kv_nope.view(b, 1, t, self.kv_lora_rank), k_rot.view(b, 1, t, self.qk_rope_head_dim)

    def expand_kv(self, kv_nope, k_rot):
        b, _, t, _ = kv_nope.shape
        kv_nope = self.kv_b_proj(kv_nope).view(b, t, -1, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, value_states = torch.split(kv_nope, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.expand(-1, k_nope.shape[1], -1, -1)
        key_states = kv_nope.new_empty(*kv_nope.shape[:-1], self.qk_nope_head_dim + self.qk_rope_head_dim)
        key_states[..., :self.qk_nope_head_dim].copy_(k_nope)
        key_states[..., self.qk_nope_head_dim:].copy_(k_rot)
        return key_states, value_states

class _SparseIndexerRef(nn.Module):
    def __init__(self, config, *, interleave=False, tail_rope=False):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.q_lora_rank = config.q_lora_rank
        self.interleave, self.tail_rope = interleave, tail_rope
        eps = getattr(config, 'indexer_norm_eps', getattr(config, 'rms_norm_eps', 1e-6)) if tail_rope else 1e-6
        self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=eps)
        self.weights_proj = nn.Linear(self.hidden_size, self.n_heads, bias=False)
        self.softmax_scale = self.head_dim ** -0.5

    @torch.no_grad()
    def forward(self, hidden_states, q_resid, position_embeddings, attention_mask, position_ids=None, past_key_values=None):
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings
        q = self.wq_b(q_resid).view(batch_size, seq_len, self.n_heads, self.head_dim)
        if self.tail_rope:
            q_pass, q_rot = torch.split(q, [self.head_dim - self.qk_rope_head_dim, self.qk_rope_head_dim], dim=-1)
            k = self.k_norm(self.wk(hidden_states).to(self.k_norm.weight.dtype)).to(hidden_states.dtype).unsqueeze(2)
            k_pass, k_rot = torch.split(k, [self.head_dim - self.qk_rope_head_dim, self.qk_rope_head_dim], dim=-1)
            q_rot, k_rot = _rope_half(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
            q = torch.cat([q_pass, q_rot], dim=-1)
            k = torch.cat([k_pass, k_rot], dim=-1).squeeze(2)
            scores = F.relu(torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)))
            weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads ** -0.5) * self.softmax_scale
        else:
            q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
            k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)
            k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)
            q_rot, k_rot = (_rope_interleave if self.interleave else _rope_half)(q_rot, k_rot, cos, sin, unsqueeze_dim=2)
            q = torch.cat([q_rot, q_pass], dim=-1)
            k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)
            scores = F.relu(torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1)) * self.softmax_scale)
            weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float() * (self.n_heads ** -0.5)
        index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)
        index_scores = index_scores.masked_fill(~attention_mask, float('-inf')) if attention_mask.dtype == torch.bool else index_scores + attention_mask
        topk = min(self.index_topk, index_scores.shape[-1])
        return index_scores.topk(topk, dim=-1).indices.to(torch.int32)

class _SparseMLARef(_MLABaseRef):
    def __init__(self, config, *, projection='normalized', sink=False):
        eps = getattr(config, 'rms_norm_eps', 1e-6)
        super().__init__(config, norm_eps=eps)
        self.projection, self.sink = projection, sink
        bias = getattr(config, 'attention_bias', False)
        self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=bias)
        self.q_a_layernorm = _RefRMSNorm(self.q_lora_rank, eps=eps)
        if projection == 'normalized_raw_q_gate':
            self.q_gate_proj = nn.Linear(2 * self.q_lora_rank, self.num_heads * (self.qk_head_dim + self.v_head_dim), bias=False)
        else:
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        interleave = projection == 'normalized' and not sink and getattr(config, 'indexer_rope_interleave', False)
        self.indexer = _SparseIndexerRef(config, interleave=interleave, tail_rope=sink)
        if sink:
            self.gate_proj = nn.Linear(self.hidden_size, self.num_heads * self.v_head_dim, bias=False)
            self.sinks = nn.Parameter(torch.full((self.num_heads,), 0.0))

    def forward(self, hidden_states, position_embeddings, attention_mask, position_ids=None):
        b, t = hidden_states.shape[:-1]
        if self.sink:
            gate_states = self.gate_proj(hidden_states).view(b, t, -1, self.v_head_dim)
        if self.projection == 'normalized_raw_q_gate':
            q_compressed = self.q_a_proj(hidden_states)
            q_resid = self.q_a_layernorm(q_compressed)
            qg = self.q_gate_proj(torch.cat([q_resid, q_compressed], dim=-1)).view(b, t, -1, self.qk_head_dim + self.v_head_dim)
            q_states, gate_states = torch.split(qg, [self.qk_head_dim, self.v_head_dim], dim=-1)
            q_states = q_states.transpose(1, 2)
            gate_states = gate_states.reshape(b, t, -1)
        else:
            q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
            q_states = self.q_b_proj(q_resid).view(b, t, -1, self.qk_head_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        k_pass, k_rot = self._project_kv_latent(hidden_states, b, t)
        cos, sin = position_embeddings
        q_rot, k_rot = (_rope_half if self.sink else _rope_interleave)(q_rot, k_rot, cos, sin)
        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(k_pass, k_rot)
        topk_indices = self.indexer(hidden_states, q_resid, position_embeddings, attention_mask[:, 0, :, :], position_ids)
        index_mask = topk_indices.new_ones((b, t, key_states.shape[2]), dtype=torch.bool).scatter(-1, topk_indices.long(), False).unsqueeze(1)
        if attention_mask.dtype == torch.bool:
            attention_mask = attention_mask & ~index_mask
        else:
            attention_mask = attention_mask.masked_fill(index_mask, torch.finfo(hidden_states.dtype).min)
        if self.sink:
            key_states = repeat_heads(key_states, self.num_key_value_groups)
            value_states = repeat_heads(value_states, self.num_key_value_groups)
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling + attention_mask
            sinks = self.sinks.reshape(1, -1, 1, 1).expand(query_states.shape[0], -1, query_states.shape[-2], -1)
            combined = torch.cat([attn_weights, sinks], dim=-1)
            combined = combined - combined.max(dim=-1, keepdim=True).values
            probs = F.softmax(combined, dim=-1, dtype=combined.dtype)[..., :-1].to(value_states.dtype)
            attn_output = torch.matmul(probs, value_states).transpose(1, 2).contiguous()
            attn_output = (attn_output * torch.sigmoid(gate_states)).reshape(b, t, -1).contiguous()
            return self.o_proj(attn_output)
        attn_output = _sdpa_ref(query_states, key_states, value_states, attention_mask, self.scaling, self.num_key_value_groups)
        attn_output = attn_output.reshape(b, t, -1).contiguous()
        if self.projection == 'normalized_raw_q_gate':
            attn_output = (attn_output * torch.sigmoid(gate_states.float())).to(attn_output.dtype)
        return self.o_proj(attn_output)

class SparseAttentionMath(nn.Module):
    def __init__(self, config, *, projection='normalized', sink=False):
        super().__init__()
        self.attention = _SparseMLARef(_as_config(config), projection=projection, sink=sink).eval()
    def forward(self, x, cos, sin, mask):
        return self.attention(x, (cos, sin), mask, position_ids=None)

class BucketAttentionMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        _copy(self, source, 'q_proj', 'k_proj', 'v_proj', 'o_proj')
        self.dim, self.q_width = source.head_dim, source.q_proj.out_features
    def forward(self, x, mask, bias):
        batch, length, _ = x.shape
        heads = self.q_width // self.dim
        q, k, v = (p(x).view(batch, length, heads, self.dim).permute(0, 2, 1, 3) for p in (self.q_proj, self.k_proj, self.v_proj))
        score = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dim) + bias
        score = torch.masked_fill(score, mask.view(batch, 1, length, length) == torch.tensor(False),
                                  torch.scalar_tensor(float('-inf'), device=score.device, dtype=score.dtype))
        score = torch.masked_fill(torch.softmax(score, dim=-1), mask.view(batch, 1, length, length) == torch.tensor(False),
                                  torch.scalar_tensor(0, device=score.device, dtype=score.dtype))
        return self.o_proj(torch.matmul(score, v).view(batch, heads, length, self.dim).permute(0, 2, 1, 3).contiguous().view(batch, length, self.q_width))

class PrefixAttention(AttentionMath):
    def __init__(self, spec):
        h_dim, kv_dim, w = spec['heads'] * spec['head_dim'], spec['kv_heads'] * spec['head_dim'], spec['width']
        source = _make_mod(head_dim=spec['head_dim'], **{n: nn.Linear(c, r, bias=n in spec['biases'])
                           for n, r, c in (('q_proj', h_dim, w), ('k_proj', kv_dim, w), ('v_proj', kv_dim, w), ('o_proj', w, h_dim))})
        super().__init__(source, False, True, spec['scale'], eager=spec.get('prefix_eager', False), no_rope=True)
        self.prefix_layout = spec['arithmetic_layout']
        _require(self.prefix_layout in ('learned_bucket', 'padding_causal'), 'uncertified full-prefix attention layout')
    def forward(self, x, coordinates, bias=None):
        unbatched = x.ndim == 2
        x = x.unsqueeze(0) if unbatched else x
        if self.prefix_layout == 'learned_bucket':
            output = BucketAttentionMath.forward(self, x, coordinates, bias)
        else:
            mask = torch.ones(1, 1, x.shape[-2], x.shape[-2], dtype=torch.bool, device=x.device).tril()
            output = super().forward(x, torch.where(mask, x.new_zeros(()), torch.finfo(x.dtype).min) if self.eager else mask)
        return output.squeeze(0) if unbatched else output

class ScalarDivide(nn.Module):
    def __init__(self, divisor):
        super().__init__()
        _require(_is_finite(divisor) and divisor != 0, 'output head divisor must be a finite nonzero scalar')
        self.divisor = divisor
    def forward(self, hidden):
        return hidden / self.divisor

def _has_mixer_core(module, a_ndim):
    return (isinstance(getattr(module, 'A_log', None), torch.Tensor) and module.A_log.ndim == a_ndim
            and isinstance(getattr(module, 'conv1d', None), nn.Conv1d)
            and isinstance(getattr(module, 'in_proj', None), nn.Linear) and isinstance(getattr(module, 'out_proj', None), nn.Linear))

def block_scan_candidate(module):
    return _has_mixer_core(module, 1) and isinstance(getattr(module, 'chunk_size', None), int)

def check_packed_causal_floor(q, k, dim, scale, floor):
    info = torch.finfo(q.dtype)
    bound = math.sqrt(min((-floor - 1024) / abs(scale) if scale else math.inf, info.max) / (4 * dim))
    _require(info.eps * (dim + 2) < 1 and bool((q.abs() <= bound).all() & (k.abs() <= bound).all()),
             f'finite causal floor {floor} requires |Q| and |K| <= {bound} before KV cache update')

def rotated_value_candidate(module):
    return (isinstance(getattr(module, 'head_dim', None), int) and _all_type(module, ('q_a_proj', 'q_b_proj', 'kv_proj', 'o_b_proj'), nn.Linear)
            and isinstance(_attr_path(module, 'o_a_proj', 'n_groups'), int))

def block_candidate(module):
    return hasattr(getattr(module, 'indexer', None), 'block_size') and all(hasattr(module, n) for n in ('q_proj', 'k_proj', 'v_proj', 'o_proj'))

def _has_3d_expert_linears(obj):
    return (type(_attr_path(obj, 'router', 'layer')) is nn.Linear
            and all(isinstance(_attr_path(obj, n, 'weight'), nn.Parameter) and getattr(obj, n).weight.ndim == 3 for n in ('input_linear', 'output_linear')))

def routed_attention_candidate(module):
    return type(getattr(module, 'kv_proj', None)) is nn.Linear and isinstance(getattr(module, 'head_dim', None), int) and _has_3d_expert_linears(getattr(module, 'experts', None))

class RoutedAttentionMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.experts, self.kv_proj, self.dim, self.top_k = source.experts, source.kv_proj, source.head_dim, source.experts.top_k
        self.width, self.kv_width, count = self.kv_proj.in_features, self.kv_proj.out_features // 2, self.experts.router.layer.out_features
        _require(self.kv_proj.bias is None and self.experts.router.layer.bias is None and type(self.top_k) is int and 0 < self.top_k <= count
                 and self.dim > 0 and not self.dim % 2 and self.kv_width > 0 and not self.kv_width % self.dim
                 and self.kv_proj.out_features == 2 * self.kv_width and self.experts.router.layer.in_features == self.width
                 and self.experts.input_linear.weight.shape == (count, self.kv_width, self.width)
                 and self.experts.output_linear.weight.shape == (count, self.width, self.kv_width) and self.experts.bias.shape == (self.width,),
                 'routed attention requires paired query/output experts and shared complete KV heads')
    def forward(self, x, cos, sin, mask):
        b, t, width = x.shape
        flat = x.reshape(-1, width)
        counts, order, tokens, weights = _seg_route(self.experts.router.layer, flat, self.top_k)
        proj = _seg_linear(flat[tokens], self.experts.input_linear.weight, counts)
        q = torch.zeros((b * t * self.top_k, self.kv_width), dtype=proj.dtype, device=proj.device).index_add(0, order, proj).view(b, t, self.top_k, -1)
        k, v = self.kv_proj(x).chunk(2, dim=-1)
        q, k, v = (val.view(*x.shape[:-1], -1, self.dim).transpose(1, 2) for val in (q, k, v))
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        q, k = _rotary_neox(q, cos, sin), _rotary_neox(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k.repeat(1, self.top_k, 1, 1), v.repeat(1, self.top_k, 1, 1),
                                           mask, scale=self.dim ** -.5).transpose(1, 2).view(b, t, self.top_k, -1)
        proj = _seg_linear(y.reshape(-1, self.kv_width)[order], self.experts.output_linear.weight, counts) * weights[:, None]
        return (torch.zeros((b * t, width), dtype=proj.dtype, device=proj.device).index_add(0, tokens, proj).view(b, t, width) + self.experts.bias).view(b, t, -1)

def routed_attention_signature(graph, output, tensors, prefix=''):
    boundary, region, pending = dict(zip(tensors, ('x', 'cos', 'sin', 'mask'))), set(), [output]
    while pending:
        node = pending.pop()
        if node not in region and node not in boundary and node.op != 'get_attr':
            region.add(node)
            pending.extend(node.all_input_nodes)
    for node in graph.graph.nodes:
        if node in region and str(node.target) == 'aten.item.default':
            boundary[node] = ('segment_size', _signature(node.args[0], boundary, prefix))
    return _signature(output, boundary, prefix)

def segmented_moe_candidate(module):
    return hasattr(module, 'activation') and _has_3d_expert_linears(module)

class SegmentedMoEMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        _copy(self, source, 'router', 'input_linear', 'output_linear', 'bias')
        self.top_k = self.router.top_k
        count, twice_i, width = self.input_linear.weight.shape
        _require(not twice_i % 2 and type(self.top_k) is int and 0 < self.top_k <= count
                 and self.router.layer.weight.shape == (count, width) and self.router.layer.bias is None
                 and self.output_linear.weight.shape == (count, width, twice_i // 2) and self.bias.shape == (width,),
                 'segmented MoE requires paired SiLU experts, a bias-free router and an output bias')
    def forward(self, x):
        b, t, width = x.shape
        flat = x.reshape(-1, width)
        counts, _, tokens, weights = _seg_route(self.router.layer, flat, self.top_k)
        gate, up = _seg_linear(flat[tokens], self.input_linear.weight, counts).chunk(2, dim=-1)
        proj = _seg_linear(F.silu(gate) * up, self.output_linear.weight, counts) * weights[:, None]
        return torch.zeros((b * t, width), dtype=proj.dtype, device=proj.device).index_add(0, tokens, proj).view(b, t, width) + self.bias

class IndexedMoEMath(nn.Module):
    def __init__(self, source, certificate):
        super().__init__()
        self.router, self.experts, self.separate = source.router, copy.copy(source.experts), certificate['kind'] == 'separate_glu'
        proj = self.router.layer if self.separate else self.router.classifier
        _require(type(proj) is nn.Linear and proj.weight.shape == (certificate['experts'], certificate['width']) and (not self.separate or proj.bias is None),
                 'indexed expert routing requires a complete linear projection without an applied bias')
        self.experts._region_separate_experts = self.separate
        self.top_k, self.normalize = (source.top_k, source.moe_normalize_expert_weights) if self.separate else (source.router.top_k, None)
    def forward(self, x):
        from infergen.acceleration.structured_region import _dense_experts
        shape = x.shape
        if self.separate:
            logits = self.router.layer(x.view(-1, shape[-1]))
            weights, ids = torch.topk(F.softmax(logits, dim=1, dtype=logits.dtype), self.top_k, dim=-1)
            weights = weights / torch.norm(weights, p=self.normalize, dim=-1, keepdim=True) if self.normalize is not None else weights
            return _dense_experts(self.experts, x, ids, weights)
        logits = F.linear(x.view(-1, self.router.hidden_dim).float(), self.router.classifier.weight.float())
        scores = logits.softmax(dim=-1)
        ids = torch.topk(scores.view(-1, self.router.n_routed_experts) + self.router.e_score_correction_bias.unsqueeze(0), k=self.top_k, dim=-1, sorted=False)[1]
        return _dense_experts(self.experts, x.view(-1, shape[-1]), ids, (scores.gather(1, ids) * self.router.routed_scaling_factor).to(logits.dtype)).view(*shape)

class InputWeightedMoEMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.router = _linear_alias(source.router.weight)
        self.experts = _make_mod(gate_up_proj=source.experts.gate_up_proj, down_proj=source.experts.down_proj)
        e, d, twice_i = self.experts.gate_up_proj.shape
        _require(self.router.weight.shape == (e, d) and not twice_i % 2 and self.experts.down_proj.shape == (e, twice_i // 2, d),
                 'input-weighted MoE requires [E,D,2I] / [E,I,D] weights')
        self.top_k = source.router.top_k
        _require(type(self.top_k) is int and 0 < self.top_k <= e, 'input-weighted MoE requires static top-k within expert count')
        _check_shared_mlp(source.shared_expert, d, 'input-weighted MoE shared sum requires bias-free [I,D] / [D,I] weights', exact=False)
        self.shared_expert = MLPMath(source.shared_expert, 'silu')
    def forward(self, x):
        e, d, _ = self.experts.gate_up_proj.shape
        x = x.reshape(-1, d)
        logits = self.router(x)
        selected, ids = torch.topk(logits, self.top_k, dim=1)
        scores = F.sigmoid(torch.full_like(logits, float('-inf')).scatter_(1, ids, selected).float()).to(logits.dtype)
        gate, up = torch.bmm((x.repeat(scores.shape[1], 1) * scores.transpose(0, 1).reshape(-1, 1)).view(e, -1, d), self.experts.gate_up_proj).chunk(2, dim=-1)
        routed = torch.bmm(up * F.silu(gate), self.experts.down_proj).view(-1, d)
        shared = self.shared_expert(x)
        shared.add_(routed.reshape(scores.shape[1], -1, routed.shape[-1]).sum(dim=0))
        return shared

class DifferentialAttentionMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        _copy(self, source, 'q_proj', 'k_proj', 'v_proj', 'o_proj', 'lambda_q1', 'lambda_k1', 'lambda_q2', 'lambda_k2', 'groupnorm')
        self.dim, self.scale, self.lambda_init, self.groups = source.head_dim, source.scaling, source.lambda_init, self.q_proj.out_features // self.k_proj.out_features
    def _project(self, x, cos, sin):
        q, k, v = (p(x).view(*x.shape[:-1], -1, self.dim).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        return _rotary_neox(q, cos, sin), _rotary_neox(k, cos, sin), v
    def _attend(self, x, q, k, v, mask):
        v1, v2 = (part.repeat(1, 2, 1, 1) for part in torch.chunk(v, 2, dim=1))
        k = repeat_heads(k, self.groups)
        a, b = (F.scaled_dot_product_attention(q, k, repeat_heads(vi, self.groups), mask, scale=self.scale).transpose(1, 2).contiguous() for vi in (v1, v2))
        a, b = torch.chunk(torch.cat([a, b], dim=-1), 2, dim=2)
        l1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1, dtype=torch.float32)).to(q.dtype)
        l2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1, dtype=torch.float32)).to(q.dtype)
        return self.o_proj(((1 - self.lambda_init) * self.groupnorm(a - (l1 - l2 + self.lambda_init) * b)).reshape(*x.shape[:-1], -1))
    def forward(self, x, cos, sin, mask):
        return self._attend(x, *self._project(x, cos, sin), mask)
    def step(self, x, cos, sin, state):
        _require(x.shape[-2] == 1, 'differential attention transition consumes exactly one token')
        q, k, v = self._project(x, cos, sin)
        k, v = (torch.cat((old, new), dim=2) for old, new in zip(state, (k, v))) if state is not None else (k, v)
        return self._attend(x, q, k, v, None), (k, v)

def certify_dynamic_bias_branches(source, native, max_length):
    from infergen.compiler.capture.feature_bridge import validate_purity
    class Source(nn.Module):
        def __init__(self):
            super().__init__()
            self.source = source
        def forward(self, x, cos, sin, mask):
            return self.source(x, (cos, sin), mask)[0]
    unprefix = lambda v: tuple(unprefix(i) for i in v) if isinstance(v, tuple) else (v.removeprefix('source.') if isinstance(v, str) else v)
    for length in sorted({1, min(2, max_length), min(source.keep_window_size, max_length), min(source.keep_window_size + 1, max_length)}):
        x = source.q_proj.weight.new_zeros(1, length, source.q_proj.in_features)
        cos, mask = x.new_zeros(1, length, source.head_dim), torch.ones(1, 1, length, length, dtype=torch.bool, device=x.device).tril()
        args = (x, cos, cos.clone(), torch.where(mask, 0.0, torch.finfo(x.dtype).min) if native.eager else mask)
        time = torch.export.Dim('bias_tokens', min=3, max=length) if length == min(source.keep_window_size, max_length) and length > 3 else None
        dynamics = ({1: time}, {1: time}, {1: time}, {2: time, 3: time}) if time is not None else None
        validate_purity(export_forward(Source(), args, dynamic_shapes=dynamics, strict=False))
        _require(unprefix(_reference(Source(), args, dynamics)) == _reference(native, args, dynamics), 'dynamic key bias shape branch does not match the runtime region')

class ComplexAttentionMath(nn.Module):
    def __init__(self, source, scale):
        super().__init__()
        _copy(self, source, 'q_proj', 'k_proj', 'v_proj', 'o_proj')
        self.dim, self.scale, self.groups = source.head_dim, scale, self.q_proj.out_features // self.k_proj.out_features
        self.qk_norm = UnitNormMath(_norm_eps(source.qk_norm)) if hasattr(source, 'qk_norm') else nn.Identity()
    def forward(self, x, phase, mask):
        shape = (*x.shape[:-1], -1, self.dim)
        q, k, v = self.q_proj(x).view(shape), self.k_proj(x).view(shape), self.v_proj(x).view(shape).transpose(1, 2)
        q, k = _rope_complex(q, k, phase, unsqueeze_dim=2)
        q, k = self.qk_norm(q).transpose(1, 2), self.qk_norm(k).transpose(1, 2)
        return self.o_proj(F.scaled_dot_product_attention(q, repeat_heads(k, self.groups), repeat_heads(v, self.groups),
                           mask, scale=self.scale).transpose(1, 2).reshape(*x.shape[:-1], -1).contiguous())

class SharedKVAttentionMath(nn.Module):
    def __init__(self, source, scale, eager, outputs=('output',), kv_heads=None):
        super().__init__()
        _copy(self, source, 'q_proj', 'k_proj', 'v_proj', 'o_proj', optional=True)
        self.q_norm, self.shared = NormMath(source.q_norm, False), not hasattr(source, 'k_proj')
        if not self.shared:
            self.k_norm, self.v_norm = NormMath(source.k_norm, False), UnitNormMath(_norm_eps(source.v_norm))
        self.dim, self.scale, self.eager, self.outputs = source.head_dim, scale, eager, outputs
        self.kv_heads = kv_heads if self.shared else source.k_proj.out_features // self.dim
        self.groups = source.q_proj.out_features // self.dim // self.kv_heads
    def rotary(self, x, cos, sin):
        return _rotary_neox(x, cos.unsqueeze(2), sin.unsqueeze(2))
    def forward(self, x, cos, sin, mask, key=None, value=None):
        shape = (*x.shape[:-1], -1, self.dim)
        q = self.rotary(self.q_norm(self.q_proj(x).view(shape)), cos, sin).transpose(1, 2)
        if self.shared:
            k, v = key.to(q.device), value.to(q.device)
        else:
            k = self.k_proj(x).view(shape)
            v = self.v_proj(x).view(shape) if self.v_proj is not None else k
            k, v = self.rotary(self.k_norm(k), cos, sin).transpose(1, 2), self.v_norm(v).transpose(1, 2)
        key, value, k, v = k, v, repeat_heads(k, self.groups), repeat_heads(v, self.groups)
        y = (F.softmax(q @ k.transpose(2, 3) * self.scale + mask, dim=-1, dtype=torch.float32).to(q.dtype) @ v if self.eager
             else F.scaled_dot_product_attention(q, k, v, mask, scale=self.scale))
        results = dict(output=self.o_proj(y.transpose(1, 2).reshape(*x.shape[:-1], -1).contiguous()), key=key, value=value)
        return tuple(results[name] for name in self.outputs)

def _fast_shared_kv_sigs(native, module, x_shape, x_dtype, cos_dtype):
    if native.eager or len(x_shape) != 3 or x_dtype != cos_dtype:
        return None
    req_projs = ('q_proj', 'o_proj') if native.shared else (('q_proj', 'k_proj', 'o_proj') + (('v_proj',) if module.v_proj is not None else ()))
    if not all(_is_plain_linear(getattr(module, n, None)) for n in req_projs):
        return None
    b, d, kv_h, groups = int(x_shape[0]), native.dim, native.kv_heads, native.groups
    h = kv_h * groups
    lin = lambda n, inp: _sig_linear(inp, n, getattr(module, n))
    cos_u, sin_u, half = ('aten.unsqueeze.default', ('cos', 2), ()), ('aten.unsqueeze.default', ('sin', 2), ()), d // 2
    rot = lambda t: _sig_rotary_neox(t, cos_u, sin_u, half)
    q_r = ('aten.reshape.default', (lin('q_proj', 'x'), (b, 'T', h, d)), ())
    q = ('aten.transpose.int', (rot(_sig_rms_norm(q_r, x_dtype, native.q_norm.eps, 'q_norm.weight')), 1, 2), ())
    if native.shared:
        key_out, val_out = 'key', 'value'
    else:
        k_r = ('aten.reshape.default', (lin('k_proj', 'x'), (b, 'T', kv_h, d)), ())
        v_r = ('aten.reshape.default', (lin('v_proj', 'x'), (b, 'T', kv_h, d)), ()) if module.v_proj is not None else k_r
        key_out = ('aten.transpose.int', (rot(_sig_rms_norm(k_r, x_dtype, native.k_norm.eps, 'k_norm.weight')), 1, 2), ())
        val_out = ('aten.transpose.int', (_sig_rms_norm(v_r, x_dtype, native.v_norm.eps), 1, 2), ())
    if groups != 1:
        k_sdpa = _sig_repeat_heads(key_out, b, kv_h, groups, h, d)
        v_sdpa = _sig_repeat_heads(val_out, b, kv_h, groups, h, d)
    else:
        k_sdpa, v_sdpa = key_out, val_out
    sdpa = ('aten.scaled_dot_product_attention.default', (q, k_sdpa, v_sdpa, 'mask'), (('scale', native.scale),))
    out = lin('o_proj', ('aten.reshape.default', (('aten.transpose.int', (sdpa, 1, 2), ()), (b, 'T', h * d)), ()))
    return (out, key_out, val_out)

