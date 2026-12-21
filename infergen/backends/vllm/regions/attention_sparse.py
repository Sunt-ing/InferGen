# Portions (`_sequence_parallel_chunk`, `_UngatedMLP`, `_UngatedMoERegion`,
# `_make_indexer_cache`, `_SparseIndexer`) are adapted and modified from vLLM
# v0.32.0 (deepseek_v2.py, utils.py, nemotron_h.py), Copyright contributors to
# the vLLM project / DeepSeek-AI / HuggingFace / NVIDIA, Apache-2.0 (see LICENSE).
"""Standard, differential, named, MLA, sparse attention, and MixerKernel."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.specs import (
    SparseAttentionMath as _SparseAttentionMath,
    check_packed_causal_floor as _check_packed_causal_floor,
)

from infergen.backends.vllm.regions.core_regions import (
    launcher,
    _require_tp1,
    _check_local_tp,
    _make_rope,
    _make_qkv,
    DynamicBiasBackend,
    checked_attention,
    rope_fp16_steps_cached,
)

class Attention(nn.Module):
    def __init__(self, spec, cache_config, prefix):
        super().__init__()
        from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
        from vllm.model_executor.layers.linear import RowParallelLinear
        self.dim, self.finite_mask_floor = spec['head_dim'], spec.get('finite_mask_floor')
        self.scale = spec.get('scale', self.dim ** -.5)
        if self.finite_mask_floor is not None:
            from vllm.config import get_current_vllm_config
            cfg = get_current_vllm_config()
            if not cfg.model_config.enforce_eager or cfg.compilation_config.mode != 0 or (cache_config is not None and cache_config.cache_dtype != 'auto'):
                raise ValueError('finite causal masks require eager execution without compilation and unquantized KV cache')
        self.value_dim = spec.get('value_head_dim', self.dim)
        self.value_scale, self.clip_qkv = spec.get('value_scale'), spec.get('clip_qkv')
        biases = spec.get('biases', [])
        self.qkv = _make_qkv(spec, prefix, dim=self.dim, value_dim=self.value_dim, biases=biases)
        tp = self.qkv.tp_size
        self.q_size, self.kv_size, self.v_size = self.qkv.num_heads * self.dim, self.qkv.num_kv_heads * self.dim, self.qkv.num_kv_heads * self.value_dim
        self.qk_norm, self.qk_l2_eps, self.gate_kind = spec['qk_norm'], spec.get('qk_l2_eps'), spec.get('output_gate')
        self.gate_per_head = spec.get('gate_per_head', False)
        _check_local_tp(self.gate_kind, tp, 'attention output gating currently requires tensor parallel size 1')
        gate_bias_n = {'packed_query': 'q_proj', 'softplus': 'g_proj'}.get(self.gate_kind, 'gate_proj')
        self.output_gate = nn.Linear(spec['width'], spec['heads'] * (1 if self.gate_per_head else self.dim), bias=gate_bias_n in biases) if self.gate_kind else None
        self.gate_bias = nn.Parameter(torch.zeros(spec['heads'])) if spec.get('gate_bias') else None
        self.norm_post_rope, self.norm_projection = spec.get('norm_post_rope', False), spec.get('norm_projection', False)
        if self.qk_norm:
            if self.norm_projection and spec['kv_heads'] < tp:
                raise ValueError('projection-wide Q/K normalization requires unreplicated KV heads')
            norm = nn.LayerNorm if spec.get('qk_layer_norm') else (GemmaRMSNorm if spec.get('qk_centered') else RMSNorm)
            widths = (spec['heads'] * self.dim, spec['kv_heads'] * self.dim) if self.norm_projection else (self.dim, self.dim)
            aff = spec.get('qk_affine', (True, True))
            self.q_norm = norm(widths[0], eps=spec['eps'], **({} if aff[0] else {'has_weight': False}))
            self.k_norm = norm(widths[1], eps=spec['eps'], **({} if aff[1] else {'has_weight': False}))
        self.key_multiplier, self.query_multiplier = spec.get('key_multiplier'), spec.get('query_multiplier')
        _check_local_tp(spec.get('output_norm_eps') is not None, tp, 'attention output RMSNorm requires tensor parallel size 1')
        self.attn_sub_norm = RMSNorm(spec['heads'] * self.dim, eps=spec['output_norm_eps']) if spec.get('output_norm_eps') is not None else nn.Identity()
        self.rotary_dim = spec.get('rotary_dim', self.dim)
        self.rope = None if spec.get('no_rope') else _make_rope(self.dim, spec, neox=spec['rope_neox'], extra_params={'partial_rotary_factor': self.rotary_dim / self.dim})
        self.inverse_rope, self.rope_fp16_steps = spec.get('inverse_rope', False), spec.get('rope_fp16_steps', False)
        self._rope_signature = self._rope_launch = None
        if self.rope_fp16_steps and self.rope is not None:
            cache = getattr(self.rope, 'cos_sin_cache', None)
            if isinstance(cache, torch.Tensor) and cache.is_cuda:
                try:
                    qkv_w = self.q_size + self.kv_size + self.v_size
                    qkv_d = torch.empty((1, qkv_w), dtype=self.qkv.weight.dtype, device=cache.device)
                    q_d, k_d, _ = qkv_d.split((self.q_size, self.kv_size, self.v_size), dim=-1)
                    pos_d = torch.zeros(1, dtype=torch.int64, device=cache.device)
                    c_d = self.rope._match_cos_sin_cache_dtype(q_d)
                    sig = (q_d.device, q_d.stride(), k_d.stride(), c_d.stride(), pos_d.stride(), pos_d.dtype)
                    self._rope_launch, self._rope_signature = launcher(q_d, k_d, c_d, pos_d, self.dim), sig
                except Exception:
                    pass
        self.position_scaling = spec.get('position_scaling')
        if spec['mask_kind'] not in ('full_causal', 'sliding_causal'):
            raise ValueError('the emitted vLLM attention requires a certified causal or sliding mask')
        slopes = spec.get('alibi_slopes')
        if slopes is not None:
            start = self.qkv.tp_rank * self.qkv.num_heads
            slopes = slopes[start:start + self.qkv.num_heads]
        _check_local_tp(spec.get('attention_sink'), tp, 'attention sinks currently require tensor parallel size 1')
        self.sinks = nn.Parameter(torch.empty(self.qkv.num_heads, dtype=torch.float32)) if spec.get('attention_sink') else None
        self.attn = checked_attention(
            self.qkv.num_heads, self.dim, self.scale, **({'head_size_v': self.value_dim} if self.value_dim != self.dim else {}),
            **self._attention_backend(spec), **({'sinks': self.sinks} if self.sinks is not None else {}),
            alibi_slopes=slopes, logits_soft_cap=spec.get('logits_soft_cap'), per_layer_sliding_window=spec.get('sliding_window'),
            num_kv_heads=self.qkv.num_kv_heads, cache_config=cache_config, prefix=prefix + '.attn')
        if spec.get('dynamic_key_bias'):
            dkb = spec['dynamic_key_bias']
            bh = dkb.get('heads', spec['kv_heads'])
            if bh not in (spec['heads'], spec['kv_heads']):
                raise ValueError('vLLM dynamic key bias requires one bias per query or KV head')
            _check_local_tp(True, tp, 'dynamic key bias requires all V heads on one rank (tensor parallel size 1)')
            self.attn.dt_proj, self.attn.A, self.attn.dynamic_keep = nn.Linear(self.kv_size, bh, bias=dkb['bias']), nn.Parameter(torch.empty(bh)), dkb['keep']
        self.out = RowParallelLinear(spec['heads'] * self.value_dim, spec.get('output_width', spec['width']), bias='o_proj' in biases, prefix=prefix + '.out')

    @staticmethod
    def _attention_backend(spec):
        if spec.get('dynamic_key_bias'): return dict(attn_backend=DynamicBiasBackend)
        vdim = spec.get('value_head_dim', spec['head_dim'])
        if vdim == spec['head_dim']: return {}
        from vllm.config import get_current_vllm_config
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        req = get_current_vllm_config().attention_config.backend
        if req is not None and req.name.endswith('_DIFFKV'):
            backend = req.get_class()
        else:
            backend = AttentionBackendEnum.FLASH_ATTN_DIFFKV.get_class()
            if not backend.is_supported_on_current_device(head_size=spec['head_dim'], head_size_v=vdim, has_sinks=spec.get('attention_sink', False)):
                backend = AttentionBackendEnum.TRITON_ATTN_DIFFKV.get_class()
        backend.set_head_size_v(vdim)
        return dict(attn_backend=backend)

    def _swap_rope_halves(self, value):
        s = value.view(-1, value.shape[-1] // self.dim, self.dim)
        first, second = s[..., :self.rotary_dim].chunk(2, dim=-1)
        return torch.cat((second, first, s[..., self.rotary_dim:]), dim=-1).flatten(-2)

    def _source_rope(self, positions, q, k):
        cache = self.rope._match_cos_sin_cache_dtype(q)
        if q.is_cuda and not torch.compiler.is_compiling():
            sig = (q.device, q.stride(), k.stride(), cache.stride(), positions.stride(), positions.dtype)
            if self._rope_signature != sig:
                self._rope_launch, self._rope_signature = launcher(q, k, cache, positions, self.dim), sig
            self._rope_launch(q, k, cache, positions)
        else:
            rope_fp16_steps_cached(q, k, cache, positions, self.dim)
        return q, k

    def _projection_qk_norm(self, q, k):
        if self.qkv.tp_size > 1:
            from vllm.distributed import tensor_model_parallel_all_gather
            q, k = tensor_model_parallel_all_gather(q.contiguous()), tensor_model_parallel_all_gather(k.contiguous())
        q, k = self.q_norm(q), self.k_norm(k)
        if self.qkv.tp_size > 1:
            q, k = q.chunk(self.qkv.tp_size, dim=-1)[self.qkv.tp_rank], k.chunk(self.qkv.tp_size, dim=-1)[self.qkv.tp_rank]
        return q, k

    def _norm_qk(self, q, k):
        return (self.q_norm(q.view(-1, self.q_size // self.dim, self.dim)).view(q.shape),
                self.k_norm(k.view(-1, self.kv_size // self.dim, self.dim)).view(k.shape))

    def forward(self, x, positions):
        shape = x.shape
        qkv, _ = self.qkv(x if len(shape) == 2 else x.reshape(-1, shape[-1]))
        if self.clip_qkv: qkv = qkv.clamp(min=-self.clip_qkv, max=self.clip_qkv)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.v_size), dim=-1)
        if self.value_scale is not None: v = v * self.value_scale
        if self.qk_norm and self.norm_projection: q, k = self._projection_qk_norm(q, k)
        elif self.qk_norm and not self.norm_post_rope: q, k = self._norm_qk(q, k)
        if self.key_multiplier is not None: k = k * self.key_multiplier
        if self.query_multiplier is not None: q = q * self.query_multiplier
        if self.rope is not None:
            if self.inverse_rope: q, k = self._swap_rope_halves(q), self._swap_rope_halves(k)
            q, k = self._source_rope(positions, q, k) if self.rope_fp16_steps and q.dtype == torch.float16 else self.rope(positions, q, k)
            if self.inverse_rope: q, k = self._swap_rope_halves(q), self._swap_rope_halves(k)
        if self.qk_l2_eps is not None:
            def _l2(val):
                s = val.view(-1, val.shape[-1] // self.dim, self.dim).float()
                return (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + self.qk_l2_eps)).to(val.dtype).view_as(val)
            q, k = _l2(q), _l2(k)
        if self.qk_norm and self.norm_post_rope: q, k = self._norm_qk(q, k)
        if self.position_scaling is not None:
            q = q * (1 + self.position_scaling['beta'] * torch.log(1 + torch.floor(positions / self.position_scaling['original'])))[:, None].to(q.dtype)
        if self.finite_mask_floor is not None: _check_packed_causal_floor(q, k, self.dim, self.scale, self.finite_mask_floor)
        attn = self.attn(q, k, v)
        if self.output_gate is not None:
            gate = self.output_gate(x.reshape(-1, shape[-1]))
            if self.gate_bias is not None:
                gate = (gate.view(-1, self.q_size // self.dim, self.dim) + self.gate_bias[None, :, None]).flatten(-2)
            gate = F.softplus(gate.float()).to(attn.dtype) if self.gate_kind == 'softplus' else torch.sigmoid(gate)
            attn = (attn.view(-1, self.q_size // self.dim, self.dim) * gate.unsqueeze(-1)).flatten(-2) if self.gate_per_head else attn * gate
        x = self.out(self.attn_sub_norm(attn))[0]
        return x if len(shape) == 2 else x.reshape(*shape[:-1], x.shape[-1])

class DifferentialAttention(Attention):
    def __init__(self, spec, cache_config, prefix):
        super().__init__(spec, cache_config, prefix)
        _check_local_tp(True, self.qkv.tp_size, 'differential head-pair attention currently requires tensor parallel size 1')
        self.second_attn = checked_attention(self.qkv.num_heads, self.dim, spec['scale'], num_kv_heads=self.qkv.num_kv_heads, cache_config=cache_config, prefix=prefix + '.second_attn')
        self.lambda_init, self.pair_norm_eps = spec['lambda_init'], spec['pair_norm_eps']
        for name in ('lambda_q1', 'lambda_k1', 'lambda_q2', 'lambda_k2'):
            setattr(self, name, nn.Parameter(torch.empty(self.dim)))

    def forward(self, x, positions):
        shape = x.shape
        q, k, v = self.qkv(x.reshape(-1, shape[-1]))[0].split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q, k = self.rope(positions, q, k)
        v1, v2 = (p.repeat(1, 2, 1) for p in v.view(-1, self.qkv.num_kv_heads, self.dim).chunk(2, dim=1))
        a = self.attn(q, k, v1.flatten(1)).view(-1, self.qkv.num_heads, self.dim)
        b = self.second_attn(q, k, v2.flatten(1)).view(-1, self.qkv.num_heads, self.dim)
        a, b = torch.cat((a, b), dim=-1).chunk(2, dim=1)
        l1 = (self.lambda_q1 * self.lambda_k1).sum(dtype=torch.float32).exp().to(q.dtype)
        l2 = (self.lambda_q2 * self.lambda_k2).sum(dtype=torch.float32).exp().to(q.dtype)
        y = (1 - self.lambda_init) * F.rms_norm(a - (l1 - l2 + self.lambda_init) * b, (2 * self.dim,), eps=self.pair_norm_eps)
        return self.out(y.reshape(-1, self.q_size))[0].reshape(shape)

class NamedAttention(nn.Module):
    def __init__(self, spec, cache_config, prefix, shared_target):
        super().__init__()
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.layers.linear import RowParallelLinear
        _require_tp1('named shared K/V attention currently requires tensor parallel size 1')
        self.spec, self.dim = spec, spec['head_dim']
        self.q_size, self.kv_size = spec['heads'] * self.dim, spec['kv_heads'] * self.dim
        self.fused_qkv = shared_target is None and 'k_proj' in spec['projections'] and 'v_proj' in spec['projections']
        if self.fused_qkv:
            self.qkv = _make_qkv(spec, prefix, dim=self.dim, biases=spec['biases'])
            self.o_proj = RowParallelLinear(self.q_size, spec['width'], bias='o_proj' in spec['biases'], prefix=prefix + '.o_proj')
        else:
            for name in spec['projections']:
                w = self.q_size if name in ('q_proj', 'o_proj') else self.kv_size
                in_w, out_w = (w, spec['width']) if name == 'o_proj' else (spec['width'], w)
                self.add_module(name, nn.Linear(in_w, out_w, bias=name in spec['biases']))
        self.q_norm = RMSNorm(self.dim, eps=spec['eps'])
        if shared_target is None:
            self.k_norm, self.v_norm = RMSNorm(self.dim, eps=spec['kv_eps']), RMSNorm(self.dim, eps=spec['value_eps'], has_weight=False)
        self.rope = _make_rope(self.dim, spec)
        self.attn = checked_attention(spec['heads'], self.dim, spec['scale'], num_kv_heads=spec['kv_heads'], cache_config=cache_config,
                                      per_layer_sliding_window=spec['sliding_window'], prefix=prefix + '.attn', kv_sharing_target_layer_name=shared_target)

    def forward(self, x, positions, key=None, value=None):
        shape, flat, h, kv_h = x.shape, x.reshape(-1, x.shape[-1]), self.spec['heads'], self.spec['kv_heads']
        if self.fused_qkv or self.spec['shared_kv_from'] is None:
            if self.fused_qkv:
                q, k, v = self.qkv(flat)[0].split((self.q_size, self.kv_size, self.kv_size), dim=-1)
                q, k, v = q.view(-1, h, self.dim), k.view(-1, kv_h, self.dim), v.view(-1, kv_h, self.dim)
            else:
                q, k = self.q_proj(flat).view(-1, h, self.dim), self.k_proj(flat).view(-1, kv_h, self.dim)
                v = self.v_proj(flat).view_as(k) if hasattr(self, 'v_proj') else k
            q, k, v = self.q_norm(q).flatten(1), self.k_norm(k).flatten(1), self.v_norm(v).flatten(1)
            q, k = self.rope(positions, q, k)
            key, value = k, v
        else:
            q = self.q_norm(self.q_proj(flat).view(-1, h, self.dim)).flatten(1)
            k = key if key.ndim == 2 else key.transpose(1, 2).reshape(flat.shape[0], -1)
            v = value if value.ndim == 2 else value.transpose(1, 2).reshape(flat.shape[0], -1)
            q, _ = self.rope(positions, q, None)
        out = self.o_proj(self.attn(q, k, v))
        results = dict(output=(out[0] if self.fused_qkv else out).reshape(shape), key=key, value=value)
        return tuple(results[name] for name in self.spec['outputs'])

def _sequence_parallel_chunk(x):
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    tp_size, tp_rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
    rem = x.size(0) % tp_size
    y = F.pad(x, (0, 0, 0, tp_size - rem)) if rem else x
    chunk = y.shape[0] // tp_size
    out = torch.narrow(y, 0, tp_rank * chunk, chunk)
    return out.clone() if y is x else out

class _UngatedMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, *, bias=False, reduce_results=True, is_sequence_parallel=False, prefix=''):
        super().__init__()
        from vllm.model_executor.layers.activation import ReLUSquaredActivation
        from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
        self.up_proj = ColumnParallelLinear(
            input_size=hidden_size, output_size=intermediate_size, bias=bias,
            disable_tp=is_sequence_parallel, prefix=f'{prefix}.up_proj')
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size, output_size=hidden_size, bias=bias,
            reduce_results=reduce_results, disable_tp=is_sequence_parallel, prefix=f'{prefix}.down_proj')
        self.act_fn = ReLUSquaredActivation()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.up_proj(x)[0]))[0]

class _UngatedMoERegion(nn.Module):
    def __init__(self, cfg, parallel_config, prefix=''):
        super().__init__()
        from vllm.distributed import get_ep_group, get_tensor_model_parallel_world_size
        from vllm.model_executor.layers.fused_moe import GateLinear, activation_without_mul
        try:
            from vllm.model_executor.layers.fused_moe import FusedMoE as _FusedMoE
            _use_factory = False
        except ImportError:
            from vllm.model_executor.layers.fused_moe import FusedMoEFactory as _FusedMoE
            _use_factory = True
        from vllm.model_executor.layers.linear import ReplicatedLinear
        self.tp_size = get_tensor_model_parallel_world_size()
        self.routed_scaling_factor = cfg['routed_scaling_factor']
        self.ep_group = get_ep_group().device_group
        self.ep_rank, self.ep_size = self.ep_group.rank(), self.ep_group.size()
        self.n_routed_experts, self.n_shared_experts = cfg['n_routed_experts'], cfg.get('n_shared_experts')
        self.use_latent_moe = cfg.get('moe_latent_size') is not None
        self.moe_hidden_size = cfg['moe_latent_size'] if self.use_latent_moe else cfg['hidden_size']
        self.is_sequence_parallel = parallel_config.use_sequence_parallel_moe
        self.gate = GateLinear(
            cfg['hidden_size'], self.n_routed_experts, out_dtype=torch.float32,
            force_fp32_compute=True, prefix=f'{prefix}.gate')
        self.gate.e_score_correction_bias = nn.Parameter(torch.empty(self.n_routed_experts, dtype=torch.float32))
        self.enable_eplb = parallel_config.enable_eplb
        self.n_redundant_experts = parallel_config.eplb_config.num_redundant_experts
        self.n_logical_experts = self.n_routed_experts
        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        self.n_local_physical_experts = self.n_physical_experts // self.ep_size
        self.physical_expert_start = self.ep_rank * self.n_local_physical_experts
        self.physical_expert_end = self.physical_expert_start + self.n_local_physical_experts
        if not self.n_shared_experts:
            self.shared_experts = None
        else:
            self.shared_experts = _UngatedMLP(
                cfg['hidden_size'], cfg['moe_shared_expert_intermediate_size'] * self.n_shared_experts,
                bias=cfg.get('mlp_bias', False), reduce_results=False,
                is_sequence_parallel=self.is_sequence_parallel, prefix=f'{prefix}.shared_experts')
        if self.use_latent_moe:
            bias = cfg.get('mlp_bias', False)
            self.fc1_latent_proj = ReplicatedLinear(
                input_size=cfg['hidden_size'], output_size=self.moe_hidden_size, bias=bias,
                disable_tp=self.is_sequence_parallel, prefix=f'{prefix}.fc1_latent_proj')
            self.fc2_latent_proj = ReplicatedLinear(
                input_size=self.moe_hidden_size, output_size=cfg['hidden_size'], bias=bias,
                disable_tp=self.is_sequence_parallel, prefix=f'{prefix}.fc2_latent_proj')
        else:
            self.fc1_latent_proj = self.fc2_latent_proj = None
        self.experts = _FusedMoE(
            shared_experts=self.shared_experts, num_experts=self.n_routed_experts, top_k=cfg['num_experts_per_tok'],
            hidden_size=self.moe_hidden_size, intermediate_size=cfg['moe_intermediate_size'],
            renormalize=cfg['norm_topk_prob'], use_grouped_topk=True,
            num_expert_group=cfg['n_group'], topk_group=cfg['topk_group'], prefix=f'{prefix}.experts',
            scoring_func='sigmoid', e_score_correction_bias=self.gate.e_score_correction_bias,
            activation=activation_without_mul(cfg['mlp_hidden_act']), enable_eplb=self.enable_eplb,
            num_redundant_experts=self.n_redundant_experts, is_sequence_parallel=self.is_sequence_parallel,
            routed_input_transform=self.fc1_latent_proj, routed_output_transform=self.fc2_latent_proj,
            routed_scaling_factor=self.routed_scaling_factor, apply_routed_scale_to_output=True,
            router_logits_dtype=self.gate.out_dtype,
            **({'ckpt_names': ('up_proj', 'down_proj', None)} if _use_factory else {}))

    def forward(self, hidden_states):
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        if self.is_sequence_parallel:
            hidden_states = _sequence_parallel_chunk(hidden_states)
        router_logits, _ = self.gate(hidden_states)
        out = self.experts(hidden_states=hidden_states, router_logits=router_logits)
        if self.is_sequence_parallel:
            from vllm.distributed import tensor_model_parallel_all_gather
            out = tensor_model_parallel_all_gather(out, 0)[:num_tokens]
        return out.view(num_tokens, hidden_dim)

class UngatedMoE(nn.Module):
    def __init__(self, spec, vllm_config, prefix):
        super().__init__()
        self.region = _UngatedMoERegion(spec['config'], parallel_config=vllm_config.parallel_config, prefix=prefix)

    def forward(self, x):
        return self.region(x.reshape(-1, x.shape[-1])).reshape(x.shape)

def _make_indexer_cache(head_dim, dtype, prefix, cache_config):
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    class SparseIndexerCache(nn.Module, AttentionLayerBase):
        def __init__(self):
            super().__init__()
            self.kv_cache = torch.tensor([])
            self.head_dim, self.prefix, self.cache_config, self.dtype = head_dim, prefix, cache_config, dtype
            ctx = get_current_vllm_config().compilation_config.static_forward_context
            if prefix in ctx:
                raise ValueError(f'Duplicate layer name: {prefix}')
            ctx[prefix] = self

        def get_kv_cache_spec(self, vllm_config):
            return MLAAttentionSpec(block_size=self.cache_config.block_size, num_kv_heads=1, head_size=self.head_dim, dtype=self.dtype)

        def forward(self):
            return None

        def get_attn_backend(self):
            return DeepseekV32IndexerBackend

    return SparseIndexerCache()

class _SparseIndexer(nn.Module):
    def __init__(self, vllm_config, cfg, hidden_size, q_lora_rank, cache_config, topk_indices_buffer, prefix='', is_inplace_rope=False):
        super().__init__()
        from vllm.model_executor.layers.layernorm import LayerNorm
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
        from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
        from vllm.platforms import current_platform
        from vllm.v1.attention.backends.mla.indexer import get_max_prefill_buffer_size
        self.vllm_config = vllm_config
        self.topk_tokens = cfg['index_topk']
        self.n_head, self.head_dim, self.rope_dim = cfg['index_n_heads'], cfg['index_head_dim'], cfg['qk_rope_head_dim']
        self.q_lora_rank = q_lora_rank
        self.wq_b = ReplicatedLinear(self.q_lora_rank, self.head_dim * self.n_head, bias=False, prefix=f'{prefix}.wq_b')
        self.wk_weights_proj = MergedColumnParallelLinear(
            hidden_size, [self.head_dim, self.n_head], bias=False, quant_config=None, disable_tp=True, prefix=f'{prefix}.wk_weights_proj')
        self.k_norm = LayerNorm(self.head_dim, eps=cfg.get('indexer_norm_eps', 1e-6))
        self.softmax_scale, self.scale_fmt, self.quant_block_size = self.head_dim ** -0.5, 'ue8m0', 128
        self.topk_indices_buffer = topk_indices_buffer
        self.k_cache = _make_indexer_cache(self.head_dim + self.head_dim // self.quant_block_size * 4, torch.uint8, f'{prefix}.k_cache', cache_config)
        self.max_model_len, self.prefix = vllm_config.model_config.max_model_len, prefix
        self.max_total_seq_len = get_max_prefill_buffer_size(vllm_config)
        self.indexer_op = SparseAttnIndexer(
            self.k_cache, self.quant_block_size, self.scale_fmt, self.topk_tokens,
            self.head_dim, self.max_model_len, self.max_total_seq_len, self.topk_indices_buffer)
        self.is_inplace_rope, self.n_head_scale = is_inplace_rope, self.n_head ** -0.5
        self.use_fused_indexer_q = (
            current_platform.is_cuda() and self.quant_block_size == self.head_dim
            and self.head_dim == 128 and self.rope_dim == 64 and self.scale_fmt is not None)

    def forward(self, hidden_states, qr, positions, rotary_emb):
        from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
        from vllm.model_executor.layers.sparse_attn_indexer import fused_indexer_q_rope_quant
        from vllm.platforms import current_platform
        q = self.wq_b(qr)[0].view(-1, self.n_head, self.head_dim)
        kw = self.wk_weights_proj(hidden_states)[0]
        k, weights = self.k_norm(kw[:, :self.head_dim]), kw[:, self.head_dim:]
        if current_platform.is_rocm() and self.is_inplace_rope:
            rotary_emb(positions, q[..., :self.rope_dim], k[..., :self.rope_dim].unsqueeze(1))
        elif self.use_fused_indexer_q and q.dtype == torch.bfloat16:
            k_pe, k_nope = torch.split(k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
            q_fp8, weights = fused_indexer_q_rope_quant(
                positions, q, rotary_emb.cos_sin_cache, weights,
                self.softmax_scale, self.n_head_scale, rotary_emb.is_neox_style)
            k_pe = k_pe.unsqueeze(1)
            _, k_pe = rotary_emb(positions, torch.empty_like(k_pe), k_pe)
            k = torch.cat([k_pe.reshape(-1, self.rope_dim), k_nope], dim=-1)
            return self.indexer_op(hidden_states, q_fp8, k, weights)
        else:
            q_pe, q_nope = torch.split(q, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
            k_pe, k_nope = torch.split(k, [self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
            q_pe, k_pe = rotary_emb(positions, q_pe, k_pe.unsqueeze(1))
            q = torch.cat([q_pe.reshape(-1, self.n_head, self.rope_dim), q_nope], dim=-1)
            k = torch.cat([k_pe.reshape(-1, self.rope_dim), k_nope], dim=-1)
        q_fp8, q_scale = per_token_group_quant_fp8(
            q.view(-1, self.head_dim), self.quant_block_size, column_major_scales=False, use_ue8m0=self.scale_fmt is not None)
        q_fp8 = q_fp8.view(-1, self.n_head, self.head_dim)
        weights = weights * q_scale.view(-1, self.n_head) * self.softmax_scale * self.n_head_scale
        return self.indexer_op(hidden_states, q_fp8, k, weights)

class _MLAAttention(nn.Module):
    def __init__(self, vllm_config, cfg, *, is_sparse, cache_config=None, prefix='', topk_indices_buffer=None):
        super().__init__()
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear, ReplicatedLinear, RowParallelLinear
        from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
        from vllm.model_executor.layers.rotary_embedding import get_rope
        self.hidden_size = cfg['hidden_size']
        self.qk_nope_head_dim, self.qk_rope_head_dim = cfg['qk_nope_head_dim'], cfg['qk_rope_head_dim']
        self.qk_head_dim, self.v_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim, cfg['v_head_dim']
        self.q_lora_rank, self.kv_lora_rank = cfg['q_lora_rank'], cfg['kv_lora_rank']
        self.num_heads = cfg['num_attention_heads']
        tp_size = get_tensor_model_parallel_world_size()
        assert self.num_heads % tp_size == 0
        self.num_local_heads = self.num_heads // tp_size
        self.scaling = self.qk_head_dim ** -0.5
        self.max_position_embeddings = cfg['max_position_embeddings']
        eps = cfg.get('rms_norm_eps', 1e-6)
        if self.q_lora_rank is not None:
            self.fused_qkv_a_proj = MergedColumnParallelLinear(
                self.hidden_size, [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                bias=False, disable_tp=True, prefix=f'{prefix}.fused_qkv_a_proj')
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=eps)
            self.q_b_proj = ColumnParallelLinear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False, prefix=f'{prefix}.q_b_proj')
        else:
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False, prefix=f'{prefix}.kv_a_proj_with_mqa')
            self.q_proj = ColumnParallelLinear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False, prefix=f'{prefix}.q_proj')
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=eps)
        self.kv_b_proj = ColumnParallelLinear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False, prefix=f'{prefix}.kv_b_proj')
        self.o_proj = RowParallelLinear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False, reduce_results=True, prefix=f'{prefix}.o_proj')
        rope_params = dict(cfg['rope_parameters'])
        self.rotary_emb = get_rope(self.qk_rope_head_dim, max_position=self.max_position_embeddings, rope_parameters=rope_params, is_neox_style=False)
        if rope_params.get('rope_type') == 'yarn' and rope_params.get('apply_yarn_scaling', True) and rope_params.get('mscale_all_dim'):
            factor = rope_params['factor']
            mscale = 1.0 if factor <= 1 else 0.1 * float(rope_params['mscale_all_dim']) * math.log(factor) + 1.0
            self.scaling = self.scaling * mscale * mscale
        self.is_sparse = is_sparse
        if is_sparse:
            self.indexer_rope_emb = get_rope(
                self.qk_rope_head_dim, max_position=self.max_position_embeddings,
                rope_parameters=rope_params, is_neox_style=not cfg.get('indexer_rope_interleave', False))
            self.indexer = _SparseIndexer(
                vllm_config, cfg, self.hidden_size, self.q_lora_rank, cache_config,
                topk_indices_buffer, f'{prefix}.indexer', is_inplace_rope=self.indexer_rope_emb.enabled())
        else:
            self.indexer_rope_emb = self.indexer = None
        mla_modules = MLAModules(
            kv_a_layernorm=self.kv_a_layernorm, kv_b_proj=self.kv_b_proj, rotary_emb=self.rotary_emb, o_proj=self.o_proj,
            fused_qkv_a_proj=self.fused_qkv_a_proj if self.q_lora_rank is not None else None,
            kv_a_proj_with_mqa=self.kv_a_proj_with_mqa if self.q_lora_rank is None else None,
            q_a_layernorm=self.q_a_layernorm if self.q_lora_rank is not None else None,
            q_b_proj=self.q_b_proj if self.q_lora_rank is not None else None,
            q_proj=self.q_proj if self.q_lora_rank is None else None,
            indexer=self.indexer, indexer_rotary_emb=self.indexer_rope_emb,
            is_sparse=is_sparse, topk_indices_buffer=topk_indices_buffer)
        self.mla_attn = MultiHeadLatentAttentionWrapper(
            self.hidden_size, self.num_local_heads, self.scaling, self.qk_nope_head_dim, self.qk_rope_head_dim,
            self.v_head_dim, self.q_lora_rank, self.kv_lora_rank, mla_modules, cache_config, None, prefix)

    def forward(self, positions, hidden_states, position_scaling=None):
        return self.mla_attn(positions, hidden_states, position_scaling)

class SparseAttention(nn.Module):
    def __init__(self, spec, vllm_config, prefix):
        super().__init__()
        if spec.get('attention_sink'):
            if vllm_config.parallel_config.tensor_parallel_size != 1:
                raise ValueError('complete-prefix sparse sink math requires tensor parallel size 1')
            self.sink_math = _SparseAttentionMath(spec['config'], sink=True)
            return
        if spec['kind'] == 'sparse_attention':
            from vllm.platforms import current_platform
            if current_platform.get_device_capability() == (12, 0):
                raise ValueError('sparse MLA on SM120 requires lossy fp8_ds_mla cache; source state equality at max_abs <= 1e-5 is not certified')
        cfg = spec['config']
        is_sparse = spec['kind'] != 'dense_mla'
        buf = torch.empty(vllm_config.scheduler_config.max_num_batched_tokens, cfg['index_topk'], dtype=torch.int32) if is_sparse else None
        self.attention = _MLAAttention(vllm_config, cfg, is_sparse=is_sparse, cache_config=vllm_config.cache_config, prefix=prefix, topk_indices_buffer=buf)
        self.fused_q_gate = spec.get('fused_q_gate', False)
        if self.fused_q_gate:
            from vllm.model_executor.layers.linear import ColumnParallelLinear
            if getattr(self.attention.mla_attn, 'dcp_q_replicate', False):
                raise ValueError('fused sparse Q/gate projection does not support DCP query replication')
            self.q_gate_proj = ColumnParallelLinear(
                2 * cfg['q_lora_rank'], cfg['num_attention_heads'] * (self.attention.qk_head_dim + cfg['v_head_dim']), bias=False, prefix=f'{prefix}.q_gate_proj')
            del self.attention.q_b_proj, self.attention.mla_attn.q_b_proj

    def forward(self, x, positions):
        if hasattr(self, 'sink_math'):
            length = x.shape[-2]
            if not torch.equal(positions, torch.arange(length, device=positions.device)):
                raise ValueError('sparse sink math requires the complete contiguous prefix')
            attn = self.sink_math.attention
            dim, theta = attn.qk_rope_head_dim, attn.config.rope_parameters['rope_theta']
            inv = 1.0 / theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim)
            angles = torch.cat((positions.float()[:, None] * inv,) * 2, -1)[None]
            mask = torch.zeros((1, 1, length, length), device=x.device, dtype=x.dtype).masked_fill(~(positions[None, :] <= positions[:, None]), torch.finfo(x.dtype).min)
            res = self.sink_math(x.unsqueeze(0) if x.ndim == 2 else x, angles.cos().to(x.dtype), angles.sin().to(x.dtype), mask)
            return res.squeeze(0) if x.ndim == 2 else res
        shape, flat = x.shape, x.reshape(-1, x.shape[-1])
        if self.fused_q_gate:
            a = self.attention
            q_raw, kv = a.fused_qkv_a_proj(flat)[0].split([a.q_lora_rank, a.kv_lora_rank + a.qk_rope_head_dim], dim=-1)
            q_resid = a.q_a_layernorm(q_raw)
            q, gate = self.q_gate_proj(torch.cat((q_resid, q_raw), dim=-1))[0].view(
                -1, a.num_local_heads, a.qk_head_dim + a.v_head_dim).split([a.qk_head_dim, a.v_head_dim], dim=-1)
            q, (latent, k_rot) = q.contiguous(), kv.split([a.kv_lora_rank, a.qk_rope_head_dim], dim=-1)
            latent = a.kv_a_layernorm(latent)
            q[..., a.qk_nope_head_dim:], k_rot = a.rotary_emb(positions, q[..., a.qk_nope_head_dim:], k_rot.unsqueeze(1))
            a.indexer(flat, q_resid, positions, a.indexer_rope_emb)
            core = a.mla_attn.mla_attn
            if hasattr(core.impl, 'record_logical_topk_ready'):
                core.impl.record_logical_topk_ready()
            res = core(q, latent, k_rot, output_shape=(flat.shape[0], a.num_local_heads * a.v_head_dim))
            res = a.o_proj((res * gate.reshape_as(res).float().sigmoid()).to(res.dtype))[0]
        else:
            res = self.attention(positions, flat, None)
        return res.reshape(shape)

def clamp_mixer_dt(projected, dt_bias, limits, *, inplace=False):
    bounds = [(-float('inf') if v == 0 else v if math.isinf(v) else v + math.log(-math.expm1(-v))) for v in limits]
    n = dt_bias.numel()
    lo, hi = bounds[0] - dt_bias, bounds[1] - dt_bias
    if inplace:
        projected[..., -n:].clamp_(min=lo, max=hi)
        return projected
    return torch.cat((projected[..., :-n], torch.clamp(projected[..., -n:], min=lo, max=hi)), dim=-1)

class MixerKernel(nn.Module):
    def __init__(self, spec, vllm_config, prefix):
        super().__init__()
        self.version, self.input_scale = spec['version'], spec.get('input_scale')
        lim = spec.get('dt_limit', (0., None))
        self.dt_limit = (lim[0], lim[1] if lim[1] is not None else float('inf'))
        if spec['conv_kernel'] not in (2, 3, 4):
            raise ValueError('vLLM convolution acceleration requires kernel width 2, 3 or 4')
        if getattr(vllm_config.cache_config, 'use_replayssm', False) or vllm_config.num_speculative_tokens:
            raise ValueError('ReplaySSM and speculative state advancement are not certified')
        kw = dict(hidden_size=spec['width'], ssm_state_size=spec['state_size'], conv_kernel_size=spec['conv_kernel'],
                  intermediate_size=spec['intermediate'], use_conv_bias=spec['use_conv_bias'], use_bias=spec['use_bias'],
                  activation=spec['activation'], rms_norm_eps=spec['rms_norm_eps'], use_rms_norm=spec['use_rms_norm'],
                  model_config=vllm_config.model_config, cache_config=vllm_config.cache_config, prefix=prefix)
        if self.version == 2:
            from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2, Mixer2RMSNormGated, _encode_layer_name
            self.mixer = MambaMixer2(**kw, n_groups=spec['n_groups'], num_heads=spec['num_heads'], head_dim=spec['head_dim'])
            self.mixer.norm = Mixer2RMSNormGated(spec['intermediate'], spec.get('norm_groups', 1), use_rms_norm=spec['use_rms_norm'], eps=spec['rms_norm_eps'])
            self._encoded_prefix = _encode_layer_name(self.mixer.prefix)
        else:
            from vllm.model_executor.layers.mamba.mamba_mixer import MambaMixer
            self.mixer, self._encoded_prefix = MambaMixer(**kw, time_step_rank=spec['time_step_rank'], rms_norm_has_weight=spec['rms_norm_has_weight']), None

    def forward(self, x):
        shape, x = x.shape, x.reshape(-1, x.shape[-1])
        if self.version == 2:
            if self.input_scale is not None: x = x * self.input_scale
            if self.dt_limit != (0., float('inf')):
                proj = clamp_mixer_dt(self.mixer.in_proj(x)[0], self.mixer.dt_bias, self.dt_limit, inplace=True)
                out = x.new_empty(x.shape[0], self.mixer.tped_intermediate_size)
                torch.ops.vllm.mamba_mixer2(proj, out, self._encoded_prefix)
                return self.mixer.out_proj(self.mixer.norm(out, proj[..., :self.mixer.tped_intermediate_size]))[0].reshape(shape)
            return self.mixer(x).reshape(shape)
        res = torch.empty_like(x)
        self.mixer(x, res)
        return res.reshape(shape)
