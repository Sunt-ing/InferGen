# Portions (`_BlockIndexerRef`, `_BlockAttentionRef`, `_SigmoidBiasRouterRef`,
# `_ClampedMoERef`) are adapted and modified from HuggingFace Transformers
# v5.22.2 (minimax_m3_vl/modeling_minimax_m3_vl.py), Copyright 2026 the MiniMax
# AI Team and HuggingFace Team, licensed under Apache-2.0 (see LICENSE).
"""Block-sparse attention, clamped/biased/ungated MoE, dense MLA, packed attention, and features."""
import math

import torch
from torch import nn
from torch.fx import Node
from torch.nn import functional as F

from infergen.acceleration.structured_region import reference as _reference

from infergen.acceleration.specs.core_specs import (
    _require,
    _copy,
    _first_attr,
    _is_finite,
    _check_unquantized_linears,
    _rotary_neox,
    _rotary_interleaved,
    _apply_act,
    _clamped_swiglu,
    _grouped_mm_forward,
    _group_mask,
    repeat_heads,
    linear_mlp_pair,
)
from infergen.acceleration.specs.attention_specs import (
    _SpecConfig,
    _as_config,
    _RefRMSNorm,
    _MLABaseRef,
    _rope_half,
    _rope_partial,
    _rope_interleave,
    _rope_complex,
    _sdpa_ref,
    check_packed_causal_floor,
    SharedKVAttentionMath,
    _fast_shared_kv_sigs,
)

class HeadPackedAttentionMath(nn.Module):
    def __init__(self, source, style, scale):
        super().__init__()
        self.projection = next(n for n in ('query_key_value', 'c_attn', 'qkv_proj', 'Wqkv') if hasattr(source, n))
        self.output = next(n for n in ('dense', 'c_proj', 'o_proj', 'out_proj') if hasattr(source, n))
        _copy(self, source, self.projection, self.output, 'q_layernorm', 'k_layernorm', optional=True)
        cfg = getattr(source, 'config', None)
        self.dim = _first_attr(source, 'head_dim', 'head_size')
        self.heads = _first_attr(source, 'num_heads', 'num_attention_heads', 'n_heads', default=getattr(cfg, 'num_attention_heads', None))
        self.kv_heads = 1 if style == 'contiguous_select' else _first_attr(source, 'num_key_value_heads', 'num_kv_heads', 'kv_heads', default=self.heads)
        self.rotary_dim = getattr(source, 'rotary_dim', None) or getattr(source, 'rotary_ndims', int(self.dim * getattr(cfg, 'partial_rotary_factor', 1.0)))
        self.style, self.scale, self.scale_attn, self.clip_qkv = style, scale, getattr(source, 'scale_attn', None), getattr(source, 'clip_qkv', None)
    def forward(self, x, cos, sin, mask=None):
        b, t, _, h, d, out = *x.shape, self.heads, self.dim, getattr(self, self.output)
        z = getattr(self, self.projection)(x)
        if self.style == 'contiguous_sizes':
            z = z.clamp(min=-self.clip_qkv, max=self.clip_qkv)
            q, k, v = (a.view(b, t, -1, d).transpose(1, 2) for a in z.split([h * d, self.kv_heads * d, self.kv_heads * d], dim=2))
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            q, k = _rotary_neox(q, cos, sin), _rotary_neox(k, cos, sin)
            return out(F.scaled_dot_product_attention(q, repeat_heads(k, h // self.kv_heads), repeat_heads(v, h // self.kv_heads), mask, scale=self.scale).transpose(1, 2).reshape(b, t, -1))
        if self.style == 'contiguous_alibi':
            z = z.clamp(min=-self.clip_qkv, max=self.clip_qkv) if self.clip_qkv else z
            q, k, v = (a.reshape(b, t, h, d).transpose(1, 2) for a in z.chunk(3, dim=2))
            scores = (torch.matmul(q, k.transpose(-1, -2)) * self.scale + cos).masked_fill(sin, torch.finfo(q.dtype).min)
            return out(torch.matmul(F.softmax(scores.float(), dim=-1).to(v.dtype), v).permute(0, 2, 1, 3).contiguous().view(b, t, -1))
        if self.style == 'partitioned_qvk':
            q, v, k = (a.reshape(a.shape[:-1] + (h // 4, d)).reshape(b, t, -1, d) for a in z.reshape(z.shape[:-1] + (4, -1)).split(h * d // 4, dim=-1))
            v = v.permute(0, 2, 1, 3)
            k, q = _rotary_interleaved(k, cos, sin, self.rotary_dim).permute(0, 2, 1, 3), _rotary_interleaved(q, cos, sin, self.rotary_dim).permute(0, 2, 1, 3)
            scores = (torch.matmul(q.float(), k.float().transpose(-1, -2)) + mask) / self.scale_attn
            return out(torch.matmul(F.softmax(scores, dim=-1).to(v.dtype), v).permute(0, 2, 1, 3).contiguous().view(b, t, h * d))
        if self.style == 'contiguous_slice':
            q, k, v = (a.view(b, t, -1, d).transpose(1, 2) for a in (z[..., :h * d], z[..., h * d:h * d + self.kv_heads * d], z[..., h * d + self.kv_heads * d:]))
        elif self.style == 'head_chunk':
            q, k, v = z.view(b, t, -1, 3 * d).transpose(1, 2).chunk(3, dim=-1)
        elif self.style == 'head_split':
            q, k, v = z.view(b, t, h, 3 * d).transpose(1, 2).split([d] * 3, dim=3)
        elif self.style == 'contiguous_split':
            q, k, v = z.unsqueeze(1).split((h * d, d, d), dim=3)
            q = q.view(b, t, -1, d).transpose(1, 2)
        else:
            if self.style == 'grouped_select':
                z = z.view(b, t, -1, h // self.kv_heads + 2, d)
                q, k, v = z[:, :, :, :-2], z[:, :, :, [-2]], z[:, :, :, [-1]]
                q, k, v = [a.flatten(2, 3) for a in (q, torch.broadcast_to(k, q.shape), torch.broadcast_to(v, q.shape))]
            elif self.style == 'contiguous_select':
                z = z.view(b, t, h + 2, d)
                q, k, v = z[..., :-2, :], z[..., [-2], :], z[..., [-1], :]
            else:
                z = z.view(b, t, h, 3, d)
                q, k, v = z[..., 0, :], z[..., 1, :], z[..., 2, :]
            q, k = (self.q_layernorm(q), self.k_layernorm(k)) if hasattr(self, 'q_layernorm') else (q, k)
            q, k, v = (a.transpose(1, 2) for a in (q, k, v))
            if self.style in ('grouped_select', 'contiguous_select', 'head_select_reshape'):
                kv = h if self.style == 'grouped_select' else self.kv_heads
                q, k, v = q.reshape(b, h, t, d), k.reshape(b, kv, t, d), v.reshape(b, kv, t, d)
        if self.style not in ('head_split', 'contiguous_split'):
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            rd = self.rotary_dim if (self.rotary_dim != d or self.style in ('head_chunk', 'head_select', 'contiguous_slice')) else None
            q, k = _rotary_neox(q, cos, sin, rd), _rotary_neox(k, cos, sin, rd)
        if self.style == 'contiguous_split' or (self.style == 'contiguous_slice' and h != self.kv_heads):
            k, v = repeat_heads(k, h // self.kv_heads, force=True), repeat_heads(v, h // self.kv_heads, force=True)
        if self.style in ('grouped_select', 'contiguous_select', 'head_select_reshape'):
            x = F.scaled_dot_product_attention(q, k, v, mask).view(b, h, t, d).permute(0, 2, 1, 3).reshape(b, t, h * d)
        else:
            x = F.scaled_dot_product_attention(q, k, v, mask, scale=self.scale).transpose(1, 2)
            x = (x if self.style == 'head_split' else x.contiguous()).reshape(b, t, -1)
            x = x.contiguous() if self.style in ('head_chunk', 'head_split', 'contiguous_split') else x
        return out(x)

class BmmPackedAttentionMath(HeadPackedAttentionMath):
    def __init__(self, source, style, scale):
        super().__init__(source, style, scale)
        if getattr(source, 'dense_bias', None) is not None:
            self.dense_bias = source.dense_bias
    def forward(self, x, cos, sin, mask=None):
        b, t, _, h, d, z = *x.shape, self.heads, self.dim, self.query_key_value(x)
        if self.style == 'head_alibi_bmm':
            z = z.view(b, t, h, 3, d)
            q, k, v = (z[..., i, :].transpose(1, 2).reshape(b * h, -1, d) for i in range(3))
            scores = cos.baddbmm(q, k.transpose(-1, -2), beta=1.0, alpha=self.scale).view(b, h, t, -1) + sin
            context = torch.bmm(F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype).view(b * h, t, -1), v).view(b, h, t, d).permute(0, 2, 1, 3).reshape(b, t, h * d)
        else:
            z = z.view(b, t, h, 3 * d)
            q, k, v = (s.permute(0, 2, 1, 3) for s in (z[..., :d], z[..., d:2 * d], z[..., 2 * d:]))
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            q, k = (_rotary_neox(a, cos, sin, self.rotary_dim).contiguous().view(b * h, t, d) for a in (q, k))
            scores = torch.baddbmm(torch.zeros(b * h, t, t, dtype=q.dtype, device=k.device), q, k.transpose(1, 2), beta=1.0, alpha=self.scale)
            context = torch.matmul(F.softmax(scores.view(b, h, t, -1) + mask, dim=-1).to(v.dtype), v).permute(0, 2, 1, 3).contiguous().view(b, t, h * d)
        result = self.dense(context)
        return result + self.dense_bias.expand_as(x) if hasattr(self, 'dense_bias') else result

class LinearMLPMath(nn.Module):
    def __init__(self, source, activation, names=None):
        super().__init__()
        pair = names or linear_mlp_pair(source)
        self.up_name = pair[0] if pair else next(n for n in ('c_fc', 'dense_h_to_4h', 'fc_in', 'up_proj') if hasattr(source, n))
        self.down_name = pair[1] if pair else next(n for n in ('c_proj', 'dense_4h_to_h', 'fc_out', 'down_proj') if hasattr(source, n))
        _copy(self, source, self.up_name, self.down_name)
        self.activation = activation
    def forward(self, x):
        return getattr(self, self.down_name)(_apply_act(getattr(self, self.up_name)(x), self.activation))

class _BlockIndexerRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim, self.num_heads = config.index_head_dim, config.index_n_heads
        self.block_size, self.topk_blocks, self.local_blocks = config.index_block_size, config.index_topk_blocks, config.index_local_blocks
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.q_norm = _RefRMSNorm(self.head_dim, eps=config.rms_norm_eps, centered=True)
        self.k_norm = _RefRMSNorm(self.head_dim, eps=config.rms_norm_eps, centered=True)

    def forward(self, hidden_states, position_embeddings, position_ids):
        batch, q_len, _ = hidden_states.shape
        idx_q = self.q_norm(self.q_proj(hidden_states).view(batch, q_len, -1, self.head_dim)).transpose(1, 2)
        idx_k = self.k_norm(self.k_proj(hidden_states).view(batch, q_len, 1, self.head_dim)).transpose(1, 2)
        cos, sin = position_embeddings
        idx_q, idx_k = _rope_partial(idx_q, idx_k, cos[..., :self.head_dim], sin[..., :self.head_dim])
        k_len = idx_k.shape[2]
        num_key_blocks = -(-k_len // self.block_size)
        pad = num_key_blocks * self.block_size - k_len
        scores = torch.matmul(idx_q.float(), idx_k.float().transpose(-1, -2))
        k_positions = torch.arange(k_len, device=idx_q.device)
        token_future = k_positions[None, None, None, :] > position_ids[:, None, :, None]
        scores = scores.masked_fill(token_future, float('-inf'))
        if pad:
            scores = F.pad(scores, (0, pad), value=float('-inf'))
        block_scores = scores.view(batch, self.num_heads, q_len, num_key_blocks, self.block_size).amax(dim=-1)
        q_block = position_ids // self.block_size
        if self.local_blocks > 0:
            local = torch.arange(self.local_blocks, device=idx_q.device)
            local_idx = (q_block[..., None] - local.view(1, 1, -1)).clamp(min=0).unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            block_scores.scatter_(-1, local_idx, float('inf'))
        topk = min(self.topk_blocks, num_key_blocks)
        topk_scores, topk_indices = block_scores.topk(topk, dim=-1)
        return topk_indices.masked_fill(topk_scores == float('-inf'), -1)

    def build_block_mask(self, block_indices, attention_mask, key_length, dtype, device, position_ids):
        batch, n_idx_heads, q_len, _ = block_indices.shape
        num_key_blocks = -(-key_length // self.block_size)
        safe = block_indices.masked_fill(block_indices < 0, num_key_blocks)
        bias = block_indices.new_full((batch, n_idx_heads, q_len, num_key_blocks + 1), float('-inf'), dtype=dtype)
        bias.scatter_(-1, safe, 0.0)
        bias = bias[..., :num_key_blocks]
        block_keep = (bias == 0.0).repeat_interleave(self.block_size, dim=-1)[..., :key_length]
        block_keep = block_keep.repeat_interleave(self.config.num_attention_heads // n_idx_heads, dim=1)
        if attention_mask is not None:
            padding_mask = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
            keep = block_keep & padding_mask
        else:
            k_positions = torch.arange(key_length, device=device)
            token_future = k_positions[None, None, None, :] > position_ids[:, None, :, None]
            keep = block_keep & ~token_future
        return torch.zeros(keep.shape, dtype=dtype, device=device).masked_fill(~keep, torch.finfo(dtype).min)

class _BlockAttentionRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = _RefRMSNorm(self.head_dim, eps=config.rms_norm_eps, centered=True)
        self.k_norm = _RefRMSNorm(self.head_dim, eps=config.rms_norm_eps, centered=True)
        self.indexer = _BlockIndexerRef(config)

    def forward(self, hidden_states, position_embeddings, attention_mask, position_ids=None):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = _rope_partial(query_states, key_states, cos, sin)
        if position_ids is None:
            position_ids = torch.arange(key_states.shape[2] - query_states.shape[2], key_states.shape[2], device=query_states.device)
        position_ids = (position_ids if position_ids.ndim > 1 else position_ids.unsqueeze(0)).expand(query_states.shape[0], -1)
        block_indices = self.indexer(hidden_states, position_embeddings, position_ids)
        attention_mask = self.indexer.build_block_mask(
            block_indices, attention_mask, key_states.shape[2], query_states.dtype, query_states.device, position_ids)
        attn_output = _sdpa_ref(query_states, key_states, value_states, attention_mask, self.scaling, self.num_key_value_groups)
        return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous())

class BlockAttentionMath(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention = _BlockAttentionRef(_as_config(config)).eval()
    def forward(self, x, cos, sin, positions, mask):
        return self.attention(x, (cos, sin), mask, position_ids=positions)

class _ClampedSharedMLPRef(nn.Module):
    def __init__(self, hidden_size, inter, swiglu_alpha, swiglu_limit):
        super().__init__()
        self.swiglu_alpha, self.swiglu_limit = swiglu_alpha, swiglu_limit
        self.gate_up_proj = nn.Linear(hidden_size, 2 * inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden_size, bias=False)
    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(_clamped_swiglu(gate, up, self.swiglu_alpha, self.swiglu_limit))

class _ClampedExpertsRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = config.num_local_experts, config.hidden_size, config.intermediate_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.swiglu_alpha, self.swiglu_limit = config.swiglu_alpha, config.swiglu_limit
        self.has_gate, self.has_bias, self.is_transposed, self.is_concatenated, self._is_expert_parallel = True, False, False, True, False
    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim=-1)
        return _clamped_swiglu(gate, up, self.swiglu_alpha, self.swiglu_limit)
    def forward(self, hidden_states, top_k_index, top_k_weights):
        return _grouped_mm_forward(self, hidden_states, top_k_index, top_k_weights)

class _SigmoidBiasRouterRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k, self.num_experts, self.hidden_dim = config.num_experts_per_tok, config.num_local_experts, config.hidden_size
        self.weight = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim))
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts))
    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states.to(self.weight.dtype), self.weight)
        routing_weights = F.sigmoid(router_logits.float())
        _, top_k_index = torch.topk(routing_weights + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False)
        top_k_weights = routing_weights.gather(1, top_k_index)
        top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
        return router_logits, top_k_weights, top_k_index

class _ClampedMoERef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate = _SigmoidBiasRouterRef(config)
        self.experts = _ClampedExpertsRef(config)
        self.routed_scaling_factor = config.routed_scaling_factor
        self.shared_experts = _ClampedSharedMLPRef(config.hidden_size, config.shared_intermediate_size, config.swiglu_alpha, config.swiglu_limit)
    def forward(self, hidden_states):
        b, t, d = hidden_states.shape
        flat = hidden_states.view(-1, d)
        shared_output = self.shared_experts(flat)
        _, routing_weights, selected_experts = self.gate(flat)
        routed = self.experts(flat, selected_experts, routing_weights) * self.routed_scaling_factor
        return (routed + shared_output).reshape(b, t, d)

class _BiasedRouterRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k, self.num_experts, self.hidden_dim = config.num_experts_per_tok, config.num_local_experts, config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))
        self.bias = nn.Parameter(torch.zeros(self.num_experts))
    def forward(self, hidden_states):
        router_logits = F.linear(hidden_states, self.weight, self.bias)
        top_val, indices = torch.topk(router_logits, self.top_k, dim=-1)
        return router_logits, F.softmax(top_val, dim=1, dtype=top_val.dtype), indices

class _BiasedClampedExpertsRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.intermediate_size, self.num_experts, self.hidden_size = config.intermediate_size, config.num_local_experts, config.hidden_size
        self.gate_up_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_size, 2 * self.intermediate_size))
        self.gate_up_proj_bias = nn.Parameter(torch.empty(self.num_experts, 2 * self.intermediate_size))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.intermediate_size, self.hidden_size))
        self.down_proj_bias = nn.Parameter(torch.empty(self.num_experts, self.hidden_size))
        self.alpha, self.limit = config.swiglu_alpha, config.swiglu_limit
        self.has_gate, self.has_bias, self.is_transposed, self.is_concatenated, self._is_expert_parallel = True, True, True, False, False
        self.has_post_expert_norm = False
    def _apply_gate(self, gate_up):
        return _clamped_swiglu(gate_up[..., ::2], gate_up[..., 1::2], self.alpha, self.limit, offset=1)
    def forward(self, hidden_states, router_indices, routing_weights):
        return _grouped_mm_forward(self, hidden_states, router_indices, routing_weights)

class _BiasedClampedMoERef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.router = _BiasedRouterRef(config)
        self.experts = _BiasedClampedExpertsRef(config)
    def forward(self, hidden_states):
        b, t, d = hidden_states.shape
        flat = hidden_states.reshape(-1, d)
        _, scores, indices = self.router(flat)
        return self.experts(flat, indices, scores).reshape(b, t, d), scores

class _GroupedSigmoidRouterRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k, self.num_experts, self.hidden_dim = config.num_experts_per_tok, config.n_routed_experts, config.hidden_size
        self.weight = nn.Parameter(torch.zeros(self.num_experts, self.hidden_dim))
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_group, self.topk_group, self.norm_topk_prob = config.n_group, config.topk_group, config.norm_topk_prob
        self.e_score_correction_bias = nn.Buffer(torch.zeros(self.num_experts))
    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        choice = scores + self.e_score_correction_bias
        group_scores = choice.view(-1, self.num_group, self.num_experts // self.num_group).topk(2, dim=-1)[0].sum(dim=-1)
        score_mask = _group_mask(group_scores, self.num_group, self.topk_group, self.num_experts)
        choice = choice.masked_fill(~score_mask.bool(), float('-inf'))
        topk_indices = torch.topk(choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights /= topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        return router_logits, topk_weights * self.routed_scaling_factor, topk_indices

class _UngatedExpertsRef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = config.n_routed_experts, config.hidden_size, config.moe_intermediate_size
        input_dim = config.moe_latent_size if getattr(config, 'moe_latent_size', None) is not None else config.hidden_size
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.intermediate_dim, input_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, input_dim, self.intermediate_dim))
        self.hidden_act = config.mlp_hidden_act
        self.has_gate, self.has_bias, self.is_transposed, self.is_concatenated, self._is_expert_parallel = False, False, False, True, False
    def act_fn(self, x):
        return _apply_act(x, self.hidden_act)
    def forward(self, hidden_states, top_k_index, top_k_weights):
        return _grouped_mm_forward(self, hidden_states, top_k_index, top_k_weights)

class _UngatedMLPRef(nn.Module):
    def __init__(self, config, intermediate_size):
        super().__init__()
        bias = getattr(config, 'mlp_bias', False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=bias)
        self.hidden_act = config.mlp_hidden_act
    def forward(self, x):
        return self.down_proj(_apply_act(self.up_proj(x), self.hidden_act))

class _UngatedMoERef(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.experts = _UngatedExpertsRef(config)
        self.gate = _GroupedSigmoidRouterRef(config)
        self.shared_experts = _UngatedMLPRef(config, config.moe_shared_expert_intermediate_size)
        if getattr(config, 'moe_latent_size', None) is not None:
            bias = getattr(config, 'mlp_bias', False)
            self.fc1_latent_proj = nn.Linear(config.hidden_size, config.moe_latent_size, bias=bias)
            self.fc2_latent_proj = nn.Linear(config.moe_latent_size, config.hidden_size, bias=bias)
        else:
            self.fc1_latent_proj, self.fc2_latent_proj = nn.Identity(), nn.Identity()
    def forward(self, hidden_states):
        residuals, orig_shape = hidden_states, hidden_states.shape
        _, topk_weights, topk_indices = self.gate(hidden_states)
        flat = self.fc1_latent_proj(hidden_states.view(-1, hidden_states.shape[-1]))
        routed = self.fc2_latent_proj(self.experts(flat, topk_indices, topk_weights)).view(*orig_shape)
        return routed + self.shared_experts(residuals)

class _GroupedMoEWrapper(nn.Module):
    _unwrap = False
    def __init__(self, block_cls, config):
        super().__init__()
        self.region = block_cls(_as_config(config)).eval()
    def forward(self, x):
        out = self.region(x)
        return out[0] if self._unwrap else out

class ClampedMoEMath(_GroupedMoEWrapper):
    def __init__(self, config):
        super().__init__(_ClampedMoERef, config)

class BiasedClampedMoEMath(_GroupedMoEWrapper):
    _unwrap = True
    def __init__(self, config):
        super().__init__(_BiasedClampedMoERef, config)

class UngatedMoEMath(_GroupedMoEWrapper):
    def __init__(self, config):
        super().__init__(_UngatedMoERef, config)

class _DenseMLARef(_MLABaseRef):
    def __init__(self, config, complex_rope=False):
        super().__init__(config)
        self.complex_rope = complex_rope
        self.rope_interleave = getattr(config, 'rope_interleave', True)
        self.latent_scales = getattr(config, 'mla_latent_scales', None)
        bias, eps = getattr(config, 'attention_bias', False), getattr(config, 'rms_norm_eps', 1e-6)
        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
            self.q_a_proj = self.q_a_layernorm = self.q_b_proj = None
        else:
            self.q_proj = None
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=bias)
            self.q_a_layernorm = _RefRMSNorm(self.q_lora_rank, eps=eps)
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask):
        b, t = hidden_states.shape[:-1]
        q_states = self.q_proj(hidden_states) if self.q_lora_rank is None else self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_states = q_states.view(b, t, -1, self.qk_head_dim).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if self.latent_scales is not None:
            q_pass, q_rot = q_pass * self.latent_scales[0], q_rot * self.latent_scales[0]
        kv_nope, k_rot = self._project_kv_latent(
            hidden_states, b, t, kv_scale=None if self.latent_scales is None else self.latent_scales[1],
        )
        if self.complex_rope:
            q_rot, k_rot = _rope_complex(q_rot, k_rot, position_embeddings)
        else:
            cos, sin = position_embeddings
            q_rot, k_rot = (_rope_interleave if (self.rope_interleave or self.latent_scales is not None) else _rope_half)(q_rot, k_rot, cos, sin)
        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(kv_nope, k_rot)
        attn_output = _sdpa_ref(query_states, key_states, value_states, attention_mask, self.scaling, self.num_key_value_groups)
        return self.o_proj(attn_output.reshape(b, t, -1).contiguous())

class DenseMLAMath(nn.Module):
    def __init__(self, config, complex_rope=False):
        super().__init__()
        cfg = _as_config(config)
        self.complex_rope, self.latent_scales = complex_rope, getattr(cfg, 'mla_latent_scales', None)
        self.attention = _DenseMLARef(cfg, complex_rope=complex_rope).eval()
    def forward(self, x, cos, sin, mask=None):
        return self.attention(x, cos, sin) if self.complex_rope else self.attention(x, (cos, sin), mask)

def _mla_base_kwargs(module, rope_theta, max_position, eps):
    kv, rank, q_a = module.kv_a_proj_with_mqa, module.kv_a_layernorm.weight.numel(), getattr(module, 'q_a_proj', None)
    return dict(hidden_size=kv.in_features, num_attention_heads=module.num_heads, num_key_value_heads=module.num_heads,
                q_lora_rank=q_a.out_features if q_a is not None else None, kv_lora_rank=rank, qk_nope_head_dim=module.qk_nope_head_dim,
                qk_rope_head_dim=kv.out_features - rank, v_head_dim=module.o_proj.in_features // module.num_heads,
                max_position_embeddings=max_position, rms_norm_eps=eps, rope_parameters={'rope_type': 'default', 'rope_theta': rope_theta})

def dense_mla_candidate(module, rope_theta, max_position):
    _check_unquantized_linears(module, 'dense MLA requires unquantized bias-free projections')
    q_a, eps = getattr(module, 'q_a_proj', None), module.kv_a_layernorm.variance_epsilon
    _require(q_a is None or module.q_a_layernorm.variance_epsilon == eps, 'dense MLA requires equal Q/KV RMS epsilon')
    config = _SpecConfig(**_mla_base_kwargs(module, rope_theta, max_position, eps), rope_interleave=getattr(module.config, 'rope_interleave', False))
    scales = [getattr(module, n, None) for n in ('mla_scale_q_lora', 'mla_scale_kv_lora')]
    if any(v is not None for v in scales):
        _require(q_a is not None and all(_is_finite(v, True) for v in scales), 'scaled MLA requires Q/KV low-rank projections and positive finite latent scales')
        config.mla_latent_scales, config.rope_interleave = scales, True
    return config

def sparse_candidate(module, rope_theta, max_position):
    index = module.indexer
    config = _SpecConfig(**_mla_base_kwargs(module, rope_theta, max_position, module.q_a_layernorm.variance_epsilon),
                         index_topk=index.index_topk, index_head_dim=index.wk.out_features,
                         index_n_heads=index.weights_proj.out_features, indexer_norm_eps=index.k_norm.eps)
    _check_unquantized_linears(module, 'sparse attention requires unquantized bias-free projections')
    _require(module.kv_a_layernorm.variance_epsilon == config.rms_norm_eps, 'sparse attention requires equal Q/KV RMS epsilon')
    return config

def attention_features(members, dim, module=None):
    sdpa = [n for n in members if str(n.target) == 'aten.scaled_dot_product_attention.default']
    if sdpa:
        values = [dim ** -.5 if n.kwargs.get('scale') is None else n.kwargs['scale'] for n in sdpa]
        _require(all(_is_finite(s) for s in values), 'unsupported attention logits: SDPA scale is not a finite static scalar')
        scales = set(values)
        _require(len(scales) == 1, 'unsupported attention logits: SDPA scales have no unique supported static expression')
        scale = scales.pop()
        _require(not (len(sdpa) > 1 and module is not None and hasattr(module, 'scaling')) or math.isclose(scale, module.scaling, rel_tol=1e-12, abs_tol=0.0),
                 'unsupported attention logits: SDPA scale disagrees with configured head scale')
        return scale, None, False
    caps, scales = set(), set()
    for node in members:
        t = str(node.target)
        if t == 'aten.tanh.default' and isinstance(node.args[0], Node) and str(node.args[0].target) == 'aten.div.Tensor' and _is_finite(node.args[0].args[1], True):
            caps.add(node.args[0].args[1])
        elif t == 'aten.mul.Tensor' and isinstance(node.args[0], Node) and str(node.args[0].target) == 'aten.matmul.default' and _is_finite(node.args[1]):
            scales.add(node.args[1])
    if not scales and not caps and module is not None:
        def q_scale(n):
            t = str(n.target) if isinstance(n, Node) else ''
            if t == 'aten.mul.Tensor' and _is_finite(n.args[1]):
                return q_scale(n.args[0]) * n.args[1]
            return q_scale(n.args[0]) if t in ('aten.view.default', 'aten.reshape.default', 'aten.transpose.int', 'aten.permute.default', 'aten.clone.default', 'aten.to.dtype') else 1.0
        def logits(n, factor=1.0):
            t = str(n.target) if isinstance(n, Node) else ''
            if t in ('aten.matmul.default', 'aten.bmm.default'):
                scales.add(factor * q_scale(n.args[0]))
            elif t == 'aten.mul.Tensor' and _is_finite(n.args[1]):
                logits(n.args[0], factor * n.args[1])
            elif t == 'aten.div.Tensor' and _is_finite(n.args[1]) and n.args[1] != 0:
                logits(n.args[0], factor / n.args[1])
            elif t in ('aten.add.Tensor', 'aten.where.self', 'aten.to.dtype', 'aten.view.default', 'aten.reshape.default', 'aten.clamp_min.default', 'aten.max.other'):
                for v in n.all_input_nodes:
                    logits(v, factor)
        for node in members:
            if str(node.target) in ('aten.softmax.int', 'aten._softmax.default'):
                logits(node.args[0])
        if len(scales) == 1:
            scale = next(iter(scales))
            expected = module.scaling if hasattr(module, 'scaling') else (1.0 / module.scale_attn if hasattr(module, 'scale_attn') else 1.0)
            _require(math.isclose(scale, expected, rel_tol=1e-12, abs_tol=0.0), f'unsupported attention logits: captured scale {scale} disagrees with configured head scale {expected}')
    _require(len(scales) == 1 and len(caps) <= 1, 'unsupported attention logits: scale/softcap has no unique supported static expression')
    return scales.pop(), next(iter(caps), None), True


def match_shared_attention(module, members, tensors, time, *, functionalize=False, fast_only=False):
    roles, shared = ('x', 'cos', 'sin', 'mask', 'key', 'value'), not hasattr(module, 'k_proj')
    tensors = [*tensors[:3], tensors[-1], *tensors[3:-1]] if shared else tensors
    _require(len(tensors) == (6 if shared else 4), 'shared attention requires hidden states, rotary coordinates, mask and optional K/V')
    inputs = tuple(torch.zeros(tuple(d.node.hint if isinstance(d, torch.SymInt) else d for d in n.meta['val'].shape), dtype=n.meta['val'].dtype) for n in tensors)
    dynamics = ({1: time}, {1: time}, {1: time}, {2: time, 3: time}) + (({2: time}, {2: time}) if shared else ())
    scale, softcap, eager = attention_features(members, module.head_dim, module)
    _require(softcap is None, 'shared attention softcap has no certified mapping')
    native = SharedKVAttentionMath(module, scale, eager, ('output', 'key', 'value'), int(inputs[4].shape[1]) if shared else None)
    if fast_only:
        fast = _fast_shared_kv_sigs(native, module, inputs[0].shape, inputs[0].dtype, inputs[1].dtype)
        return native, tensors, inputs, dynamics, fast
    return native, tensors, inputs, dynamics, _reference(native, inputs, dynamics, all_outputs=True, names=roles, functionalize=functionalize)

class PackedAttentionMath(nn.Module):
    def __init__(self, source, scale, dim=None):
        super().__init__()
        self.c_attn, self.c_proj, self.dim, self.split_size, self.scale = (
            source.c_attn, source.c_proj, (source.head_dim if dim is None else dim), source.split_size, scale)
    def forward(self, x, mask=None):
        q, k, v = (a.view(*x.shape[:-1], -1, self.dim).transpose(1, 2) for a in self.c_attn(x).split(self.split_size, dim=2))
        if getattr(self, 'floor', None) is not None:
            check_packed_causal_floor(q, k, self.dim, self.scale, self.floor)
        mask = torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device).tril() if mask is None else mask
        y = F.scaled_dot_product_attention(q, k, v, mask, scale=self.scale).transpose(1, 2)
        return self.c_proj(y.reshape(*y.shape[:-2], -1).contiguous())

class InternalPackedAttentionMath(PackedAttentionMath):
    def __init__(self, source, dim, floor):
        self.divisor = math.sqrt(dim) if source.scale else None
        super().__init__(source, 1.0 / self.divisor if self.divisor else 1.0, dim)
        self.register_buffer('bias', source.bias)
        self.heads, self.floor, self.engine_math = source.n_head, floor, False
    def forward(self, x):
        if self.engine_math:
            return super().forward(x)
        q, k, v = self.c_attn(x).split(self.split_size, dim=2)
        shape = (*x.shape[:-1], self.heads, self.dim)
        q, v = (a.view(shape).permute(0, 2, 1, 3) for a in (q, v))
        scores = q @ k.view(shape).permute(0, 2, 3, 1)
        scores = scores / self.divisor if self.divisor is not None else scores
        causal = self.bias[:, :, :scores.shape[-2], :scores.shape[-1]]
        y = ((scores * causal + self.floor * (1 - causal)).softmax(dim=-1) @ v).permute(0, 2, 1, 3).contiguous()
        return self.c_proj(y.view(*y.shape[:-2], y.shape[-2] * y.shape[-1]))

def certify_linear(module, time, tokens):
    if type(module) is nn.Linear:
        return
    _require(isinstance(module, nn.Linear), 'packed kernels require unquantized linear projections')
    expected = ('aten.matmul.default', ('x', ('aten.numpy_T.default', (('weight', 'weight'),), ())), ())
    expected = ('aten.add.Tensor', (expected, ('weight', 'bias')), ()) if module.bias is not None else expected
    _require(_reference(module, (torch.zeros(1, tokens, module.in_features),), ({1: time},)) == expected,
             'packed projection arithmetic is not linear matmul plus optional bias')

