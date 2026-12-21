"""Rotary custom ops, MoE/MLP regions, and dynamic bias/routed attention."""
from contextlib import nullcontext
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F
import triton, triton.language as tl
from triton import knobs
from triton.runtime import driver

from infergen.acceleration.specs import (
    FUSED_ACTIVATIONS as _FUSED_ACTIVATIONS, MoEMath as _MoEMath,
    RotatedValueAttentionMath as _RotatedValueAttentionMath,
    biased_weights as _biased_weights,
    gaussian_sparse_gate as _gaussian_sparse_gate, group_limited_weights as _group_limited_weights,
)
from infergen.backends._fx_lower import dense_mlp_activation, tf32_enabled


try:
    from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl, FlashAttentionMetadataBuilder
except ImportError:
    FlashAttentionBackend = FlashAttentionImpl = FlashAttentionMetadataBuilder = object

_kernels = {}

@triton.jit
def _rotary(Q, K, Cache, Positions, QHeads: tl.constexpr, KHeads: tl.constexpr, D: tl.constexpr,
            QR: tl.constexpr, QC: tl.constexpr, KR: tl.constexpr, KC: tl.constexpr,
            CR: tl.constexpr, CC: tl.constexpr, PS: tl.constexpr, Group: tl.constexpr, Block: tl.constexpr):
    token, offsets, half = tl.program_id(0), tl.arange(0, Block), D // 2
    head, col = tl.program_id(1) * Group + offsets // half, offsets % half
    mask, is_q = (offsets < Group * half) & (head < QHeads + KHeads), head < QHeads
    val = tl.where(is_q, Q + token * QR + (head * D + col) * QC, K + token * KR + ((head - QHeads) * D + col) * KC)
    stride, pos = tl.where(is_q, QC, KC), tl.load(Positions + token * PS)
    cos = tl.load(Cache + pos * CR + col * CC, mask, other=0).to(tl.float32)
    sin = tl.load(Cache + pos * CR + (col + half) * CC, mask, other=0).to(tl.float32)
    first, second = tl.load(val, mask, other=0).to(tl.float32), tl.load(val + half * stride, mask, other=0).to(tl.float32)
    a, b = (first * cos).to(tl.float16).to(tl.float32), (-second * sin).to(tl.float16).to(tl.float32)
    c, d = (second * cos).to(tl.float16).to(tl.float32), (first * sin).to(tl.float16).to(tl.float32)
    tl.store(val, a + b, mask)
    tl.store(val + half * stride, c + d, mask)

def launcher(q, k, cache, positions, head_dim):
    q_heads, k_heads = q.shape[-1] // head_dim, k.shape[-1] // head_dim
    constants = (q_heads, k_heads, head_dim, *q.stride(), *k.stride(), *cache.stride(),
                 positions.stride(0), 8, triton.next_power_of_2(8 * (head_dim // 2)))
    key = (q.device.index, q.dtype, k.dtype, cache.dtype, positions.dtype, constants)
    if key in _kernels:
        return _kernels[key]
    kernel = _rotary.warmup(q, k, cache, positions, *constants, grid=(1, 1, 1), num_warps=4, enable_fp_fusion=False)
    kernel._init_handles()
    device, get_stream = q.device.index, driver.active.get_current_stream
    launch, function, packed = kernel.run, kernel.function, kernel.packed_metadata
    direct = (getattr(launch, 'global_scratch_size', None) == 0
              and getattr(launch, 'profile_scratch_size', None) == 0 and not getattr(launch, 'gsan_enabled', True))
    if direct:
        raw, coop, pdl, ann, sig = (launch.launch, launch.launch_cooperative_grid, launch.launch_pdl,
                                    launch.arg_annotations, launch.kernel_signature)
    groups = triton.cdiv(q_heads + k_heads, 8)

    def run(q, k, cache, positions):
        grid, stream = (q.shape[0], groups, 1), get_stream(device)
        enter = knobs.runtime.launch_enter_hook if getattr(knobs.runtime.launch_enter_hook, 'calls', True) else None
        leave = knobs.runtime.launch_exit_hook if getattr(knobs.runtime.launch_exit_hook, 'calls', True) else None
        meta = kernel.launch_metadata(grid, stream, q, k, cache, positions, *constants) if enter or leave else None
        if direct:
            raw(*grid, stream, function, coop, pdl, packed, meta, enter, leave, None, None, ann, sig, (q, k, cache, positions, *constants))
        else:
            launch(*grid, stream, function, packed, meta, enter, leave, q, k, cache, positions, *constants)

    _kernels[key] = run
    return run

def rotary(q, k, cache, positions, head_dim):
    launcher(q, k, cache, positions, head_dim)(q, k, cache, positions)

def _require_tp1(message):
    from vllm.distributed import get_tensor_model_parallel_world_size
    if get_tensor_model_parallel_world_size() != 1:
        raise ValueError(message)

def _require_fp32_ieee(message):
    if torch.get_default_dtype() == torch.float32 and knobs.language.fp32_default != 'ieee':
        raise ValueError(message)

def _frozen_param(*shape, dtype=None):
    return nn.Parameter(torch.empty(*shape, dtype=dtype), requires_grad=False)

def _check_local_tp(cond, tp_size, message):
    if cond and tp_size != 1:
        raise ValueError(message)

def _make_rope(dim, spec, *, neox=True, extra_params=None, default_type=True, use_spec_params=True):
    from vllm.model_executor.layers.rotary_embedding import get_rope
    params = {'rope_type': 'default'} if default_type else {}
    if use_spec_params:
        params.update(spec.get('rope_parameters', {}))
    params['rope_theta'] = spec['rope_theta']
    if extra_params:
        params.update(extra_params)
    return get_rope(dim, max_position=spec['max_position'], is_neox_style=neox, rope_parameters=params)

def _make_qkv(spec, prefix, *, dim, value_dim=None, biases=()):
    from vllm.model_executor.layers.linear import QKVParallelLinear
    qkv = QKVParallelLinear(
        spec['width'], dim, spec['heads'], spec['kv_heads'],
        **({'v_head_size': value_dim} if value_dim is not None and value_dim != dim else {}),
        bias=any(n in biases for n in ('q_proj', 'k_proj', 'v_proj')), prefix=prefix + '.qkv')
    if qkv.bias is not None:
        with torch.no_grad():
            qkv.bias.zero_()
    return qkv

def _shared_mlp(width, intermediate):
    return MLP(dict(width=width, intermediate=intermediate, hidden_act='silu', biases=[]), '')

def _dispatch_grouped_experts(flat, ids, weights, run_expert):
    output, k, flat_ids = flat.new_empty((*ids.shape, flat.shape[-1])), ids.shape[1], ids.reshape(-1)
    order = flat_ids.argsort()
    unique_experts, counts = torch.unique_consecutive(flat_ids[order], return_counts=True)
    offset = 0
    for expert, count in zip(unique_experts.tolist(), counts.tolist()):
        idx = order[offset:offset + count]
        offset += count
        rows, slots = idx // k, idx % k
        output[rows, slots] = run_expert(expert, flat[rows])
    return (output * weights[..., None]).sum(1)

def dynamic_prefix_forward(model, forward, input_ids, positions, **kwargs):
    from vllm.forward_context import get_forward_context, override_forward_context
    context = get_forward_context()
    if context.attn_metadata is None:
        return forward(input_ids, positions, **kwargs)
    layers = [m.attn for m in model.children() if isinstance(getattr(m, 'attn', None), nn.Module) and hasattr(m.attn, 'dynamic_keep')]
    first = layers[0]
    metadata = context.attn_metadata[first.layer_name]
    if metadata is None:
        return forward(input_ids, positions, **kwargs)
    slots, capacity = context.slot_mapping[first.layer_name].long(), first.kv_cache.shape[0] * first.kv_cache.shape[2]
    if not hasattr(model, '_token_pages') or model._token_pages.numel() != capacity:
        model.register_buffer('_token_pages', input_ids.new_empty(capacity), persistent=False)
    valid = slots >= 0
    model._token_pages[slots[valid]] = input_ids[:slots.numel()][valid]
    starts, lengths = metadata.query_start_loc.tolist(), metadata.seq_lens.tolist()
    if not any(n > min(l.dynamic_keep for l in layers) for n in lengths):
        return forward(input_ids, positions, **kwargs)
    if context.dp_metadata is not None:
        raise ValueError('dynamic prefix realignment requires data parallel size 1')
    block_size, results = first.kv_cache.shape[2], []
    for req, (n, begin, end) in enumerate(zip(lengths, starts, starts[1:])):
        if begin == end:
            continue
        p = torch.arange(n, device=input_ids.device)
        req_slots = lambda meta: meta.block_table[req, p // block_size].long() * block_size + p % block_size
        ids, new_meta, mappings = model._token_pages[req_slots(metadata)], dict(context.attn_metadata), dict(context.slot_mapping)
        for layer in layers:
            old, mapping = context.attn_metadata[layer.layer_name], req_slots(context.attn_metadata[layer.layer_name])
            new_meta[layer.layer_name] = replace(
                old, query_start_loc=old.query_start_loc.new_tensor([0, n]),
                seq_lens=old.seq_lens[req:req + 1], block_table=old.block_table[req:req + 1],
                num_actual_tokens=n, max_query_len=n, max_seq_len=n, slot_mapping=mapping)
            mappings[layer.layer_name] = mapping
        with override_forward_context(replace(context, attn_metadata=new_meta, slot_mapping=mappings)):
            results.append(forward(ids, p, **kwargs)[-(end - begin):])
    return torch.cat(results)

class DynamicBiasMetadataBuilder(FlashAttentionMetadataBuilder):
    def _get_scheduler_metadata(self, **kwargs): return None

class DynamicBiasBackend(FlashAttentionBackend):
    supported_dtypes = [torch.float32, torch.float16, torch.bfloat16]
    @staticmethod
    def get_impl_cls(): return DynamicBiasImpl
    @staticmethod
    def get_builder_cls(): return DynamicBiasMetadataBuilder

class DynamicBiasImpl(FlashAttentionImpl):
    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale=None, output_block_scale=None):
        if output_scale is not None or output_block_scale is not None:
            raise ValueError('dynamic key bias does not implement quantized output')
        if attn_metadata is None:
            return output.zero_()
        if self.kv_cache_dtype != 'auto':
            raise ValueError('dynamic key bias requires unquantized KV pages')
        starts, lengths, bs = attn_metadata.query_start_loc.tolist(), attn_metadata.seq_lens.tolist(), kv_cache.shape[2]
        groups, minimum = self.num_heads // self.num_kv_heads, torch.finfo(query.dtype).min
        for req, length in enumerate(lengths):
            begin, end = starts[req:req + 2]
            if begin == end:
                continue
            blocks = attn_metadata.block_table[req, :(length + bs - 1) // bs].long()
            k, v = kv_cache[blocks].transpose(1, 2).reshape(-1, self.num_kv_heads, 2 * self.head_size)[:length].split(self.head_size, dim=-1)
            dt = torch.exp(layer.A * F.softplus(layer.dt_proj(v.flatten(1))))
            qpos = torch.arange(length - (end - begin), length, device=query.device)
            causal = torch.arange(length, device=query.device)[None, :] <= qpos[:, None]
            bias = dt.T[:, None, :].expand(-1, end - begin, -1).masked_fill(~causal, minimum)
            if length > layer.dynamic_keep:
                active = torch.zeros_like(bias).scatter(-1, bias.topk(layer.dynamic_keep, dim=-1, largest=True, sorted=False).indices, 1.0)
                bias = bias.masked_fill(active == 0, minimum)
            if bias.shape[0] == self.num_kv_heads and groups != 1:
                bias = bias.repeat_interleave(groups, dim=0)
            if bias.dtype == query.dtype:
                q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (query[begin:end], k, v))
                res = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.unsqueeze(0), scale=self.scale, is_causal=False, enable_gqa=(groups != 1)).squeeze(0).transpose(0, 1)
            else:
                k, v = (a.transpose(0, 1).repeat_interleave(groups, dim=0) for a in (k, v))
                res = ((query[begin:end].transpose(0, 1) @ k.transpose(-1, -2) * self.scale + bias).softmax(-1, dtype=torch.float32).to(query.dtype) @ v).transpose(0, 1)
            output[begin:end].copy_(res.reshape_as(output[begin:end]))
        return output

def captured_softmax_topk(hidden_states, gating_output, topk, renormalize):
    weights, indices = torch.topk(torch.softmax(gating_output, dim=-1, dtype=torch.float32), topk, dim=-1)
    if renormalize:
        weights /= weights.sum(dim=-1, keepdim=True)
    return weights, indices

class ParallelMoE(nn.Module):
    _UNSUPPORTED = (
        'indexed_experts', 'router_math', 'group_limited', 'biased_selection',
        'input_weighted', 'softmax_before_topk', 'swiglu_limit', 'segmented_experts',
        'shared_mlp', 'shared_sum_intermediate', 'post_mlp_norm_eps',
    )

    @classmethod
    def _spec_supported(cls, spec):
        return (not any(spec.get(k) for k in cls._UNSUPPORTED)
                and spec.get('routing_rule') in (None, 'softmax_all_then_topk_renormalize')
                and spec.get('router_norm') is None and spec.get('route_scale', 1.0) == 1.0
                and spec.get('routed_experts', spec['experts']) == spec['experts']
                and spec.get('activation', 'silu') == 'silu')

    @classmethod
    def supports(cls, spec, vllm_config):
        return cls._spec_supported(spec) and vllm_config.quant_config is None and not vllm_config.parallel_config.enable_eplb

    def __init__(self, spec, vllm_config, prefix):
        super().__init__()
        if not self._spec_supported(spec):
            raise ValueError('parallel MoE requires the captured softmax/top-k SwiGLU graph without auxiliary experts')
        if vllm_config.quant_config is not None or vllm_config.parallel_config.enable_eplb:
            raise ValueError('parallel captured MoE requires unquantized experts without EPLB')
        _require_fp32_ieee('float32 MoE engine mapping requires TRITON_F32_DEFAULT=ieee')
        try:
            from vllm.model_executor.layers.fused_moe import FusedMoE as _FusedMoE
        except ImportError:
            from vllm.model_executor.layers.fused_moe import FusedMoEFactory as _FusedMoE
        from vllm.model_executor.layers.linear import ReplicatedLinear
        self.spec = spec
        self.gate = ReplicatedLinear(spec['width'], spec['experts'], bias=False, prefix=prefix + '.gate')
        # Use vLLM's fused C++ topk_softmax router on BF16/FP16; keep Python reference for FP32.
        custom_router = captured_softmax_topk if torch.get_default_dtype() == torch.float32 else None
        self.experts = _FusedMoE(
            num_experts=spec['experts'], top_k=spec['top_k'], hidden_size=spec['width'], intermediate_size=spec['intermediate'],
            renormalize=spec['normalize'] or spec.get('routing_rule') == 'softmax_all_then_topk_renormalize',
            quant_config=None, prefix=prefix + '.experts', reduce_results=True, scoring_func='softmax',
            custom_routing_function=custom_router)

    def weight_bindings(self):
        spec = self.spec
        gate = spec.get('router_weight') or ('router.weight' if spec.get('router_parameter') == 'router' else 'gate.weight')
        target, geom, tr = 'experts.routed_experts.', (spec['experts'], spec['intermediate'], spec['width']), bool(spec.get('transposed_experts'))
        parts = {gate: ('gate.weight', None), 'experts.gate_up_proj': (target + 'w13_weight', ('engine_expert', 'gate_up', tr, *geom)),
                 'experts.down_proj': (target + 'w2_weight', ('engine_expert', 'down', tr, *geom))}
        for e in range(spec['experts']):
            for src, sh in (('gate_proj', 'w1'), ('up_proj', 'w3'), ('down_proj', 'w2')):
                parts[f'experts.{e}.{src}.weight'] = (target + ('w2_weight' if sh == 'w2' else 'w13_weight'), ('engine_expert', sh, e, *geom))
        return parts

    def forward(self, x):
        shape, hidden = x.shape, x.reshape(-1, x.shape[-1])
        return self.experts(hidden_states=hidden, router_logits=self.gate(hidden)[0]).reshape(shape)

def load_engine_experts(parameter, value, target, shard):
    _, projection, option, experts, intermediate, width = shard
    loader, successful = parameter.weight_loader, set()
    def load(e, kind, t):
        if loader(parameter, t, target, kind, e, return_success=True):
            successful.add((e, kind))
    if projection in ('gate_up', 'down'):
        if option:
            value = value.transpose(-1, -2)
        expected = (experts, 2 * intermediate, width) if projection == 'gate_up' else (experts, width, intermediate)
        if tuple(value.shape) != expected:
            raise ValueError(f'captured expert bank requires {expected}, got {tuple(value.shape)}')
        for e, t in enumerate(value.unbind(0)):
            if projection == 'gate_up':
                g, u = t.chunk(2, dim=0)
                load(e, 'w1', g)
                load(e, 'w3', u)
            else:
                load(e, 'w2', t)
    else:
        expected = (width, intermediate) if projection == 'w2' else (intermediate, width)
        if tuple(value.shape) != expected or not 0 <= option < experts:
            raise ValueError('individual expert weight does not match the captured bank geometry')
        load(option, projection, value)
    return successful

class MoE(nn.Module):
    def __init__(self, spec):
        super().__init__()
        _require_tp1('certified MoE currently requires tensor_parallel_size=1')
        _require_fp32_ieee('float32 MoE engine mapping requires TRITON_F32_DEFAULT=ieee')
        w, e, inter = spec['width'], spec['experts'], spec['intermediate']
        self.gate = nn.Linear(w, e, bias=False)
        self.indexed_experts, self.routed_experts = spec.get('indexed_experts'), spec.get('routed_experts', e)
        self.gate_up, self.down = nn.Parameter(torch.empty(self.routed_experts, 2 * inter, w)), nn.Parameter(torch.empty(self.routed_experts, w, inter))
        self.router_norm, self.route_scale, self.swiglu_limit = spec.get('router_norm'), spec.get('route_scale', 1.0), spec.get('swiglu_limit')
        if self.swiglu_limit is not None:
            from vllm.model_executor.layers.activation import SiluAndMulWithClamp
            self.clamped_activation = SiluAndMulWithClamp(self.swiglu_limit, alpha=1.0, beta=0.0)
        if self.indexed_experts == 'packed_identity':
            self.correction_bias = _frozen_param(e, dtype=torch.float32)
        self.top_k, self.normalize = spec['top_k'], spec['normalize']
        self.bias = nn.Parameter(torch.empty(w)) if spec.get('segmented_experts') else None
        rule = spec.get('routing_rule')
        self.topk_softmax, self.softmax_all_then_topk_renormalize = (rule == 'topk_softmax_packed_silu', rule == 'softmax_all_then_topk_renormalize')
        self.group_limited, self.biased_selection = spec.get('group_limited'), spec.get('biased_selection', False)
        self.softmax_before_topk, self.input_weighted = spec.get('softmax_before_topk', False), spec.get('input_weighted', False)
        if self.biased_selection:
            self.e_score_correction_bias = _frozen_param(e, dtype=torch.float32)
        self.shared_experts = self.shared_expert = self.post_mlp_layernorm = self.router_rule = None
        shared_w = spec['shared_intermediate'] if spec.get('shared_mlp') else (spec['shared_sum_intermediate'] if 'shared_sum_intermediate' in spec else None)
        if rule == 'softmax_topk_sigmoid_shared_packed_silu':
            self.shared_expert, self.shared_expert_gate = _shared_mlp(w, spec['shared_intermediate']), nn.Linear(w, 1, bias=False)
        if 'post_mlp_norm_eps' in spec:
            from vllm.model_executor.layers.layernorm import RMSNorm
            self.post_mlp_layernorm = RMSNorm(w, eps=spec['post_mlp_norm_eps'])
        if self.group_limited:
            for k, v in self.group_limited.items(): setattr(self.gate, k, v)
            self.gate.top_k, self.gate.e_score_correction_bias = self.top_k, _frozen_param(e, dtype=torch.float32)
            shared_w = spec['shared_intermediate'] if spec['shared_intermediate'] is not None else shared_w
        if spec.get('router_math'):
            rm = spec['router_math']
            self.router_rule = rm['rule']
            if self.router_rule in ('sigmoid_external_bias_scale', 'sigmoid_external_bias_epsilon_scale'):
                self.expert_bias = _frozen_param(e, dtype=(torch.float32 if self.router_rule == 'sigmoid_external_bias_epsilon_scale' else None))
            for k, v in rm['attributes'].items(): setattr(self.gate, k, v)
            if rm['gate_bias']: self.gate.e_score_correction_bias = _frozen_param(e)
            if rm['statics_bias']:
                self.gate.moe_statics = nn.Module()
                self.gate.moe_statics.e_score_correction_bias = _frozen_param(1, e)
            self.shared_combination, self.fp32_combine, self.output_scale = rm['shared_combination'], rm['fp32_combine'], rm['output_scale']
            shared_w = spec['shared_intermediate'] if spec['shared_intermediate'] is not None else shared_w
        if shared_w is not None:
            self.shared_experts = _shared_mlp(w, shared_w)
        if self.swiglu_limit is None:
            from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts as _fe
            from vllm.model_executor.layers.fused_moe import get_config as _gc, override_config as _oc
            self._fused_experts, self._get_moe_config, self._override_moe_config = _fe, _gc, _oc

    def forward(self, x):
        shape, x = x.shape, x.reshape(-1, x.shape[-1])
        if self.indexed_experts == 'separate_glu':
            logits = self.gate(x)
            weights, ids = torch.topk(F.softmax(logits, dim=1, dtype=logits.dtype), self.top_k, dim=-1)
            if self.router_norm is not None: weights = weights / torch.norm(weights, p=self.router_norm, dim=-1, keepdim=True)
        elif self.indexed_experts == 'packed_identity':
            scores = F.linear(x.float(), self.gate.weight.float()).softmax(dim=-1)
            ids = torch.topk(scores + self.correction_bias.unsqueeze(0), self.top_k, dim=-1, sorted=False)[1]
            weights = (scores.gather(1, ids) * self.route_scale).to(x.dtype)
        elif self.input_weighted:
            selected, ids = torch.topk(self.gate(x), self.top_k, dim=1)
            weights = torch.sigmoid(selected.float()).to(x.dtype)
        elif self.router_rule is not None:
            weights, ids = _MoEMath.router_weights(self, x)
        elif self.softmax_all_then_topk_renormalize:
            weights, ids = torch.topk(torch.softmax(self.gate(x).float(), dim=-1), self.top_k, dim=-1)
            weights /= weights.sum(dim=-1, keepdim=True)
        elif self.softmax_before_topk:
            weights, ids = torch.topk(torch.softmax(self.gate(x), dim=-1, dtype=torch.float32), self.top_k, dim=-1)
            weights = weights.to(x.dtype)
        elif self.topk_softmax:
            selected, ids = torch.topk(self.gate(x).float(), self.top_k, dim=-1)
            weights = torch.softmax(selected, dim=-1).type_as(x)
        elif self.biased_selection:
            weights, ids = _biased_weights(self.gate, self.e_score_correction_bias, x, self.top_k)
        elif self.group_limited:
            weights, ids = _group_limited_weights(self.gate, x)
        else:
            weights, ids = captured_softmax_topk(x, self.gate(x), self.top_k, self.normalize)
        options, identity = ({'apply_router_weight_on_input': True} if self.input_weighted else {}), None
        if self.indexed_experts == 'packed_identity':
            routed = ids < self.routed_experts
            identity, weights, ids = x * (weights * ~routed).sum(-1, keepdim=True), weights * routed, ids.clamp_max(self.routed_experts - 1)
        if self.swiglu_limit is None:
            ctx = (self._override_moe_config(self._get_moe_config() or dict(
                BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=32, GROUP_SIZE_M=1, SPLIT_K=1, num_warps=4, num_stages=2))
                if x.dtype == torch.float32 else nullcontext())
            with ctx:
                result = self._fused_experts(x, self.gate_up, self.down, weights, ids.to(torch.int32), **options).reshape(shape)
        else:
            result = _dispatch_grouped_experts(
                x, ids, weights, lambda e, inp: F.linear(self.clamped_activation(F.linear(inp, self.gate_up[e])), self.down[e])
            ).to(x.dtype).reshape(shape)
        if identity is not None: result = result + identity.reshape(shape)
        if self.router_rule is not None:
            if self.output_scale is not None: result = result * self.output_scale
            if self.shared_experts is not None:
                shared = self.shared_experts(x).reshape(shape)
                result = (result.float() + shared.float()).to(x.dtype) if self.fp32_combine else result + shared
                if self.shared_combination == 'average': result = result / 2
            return result
        if self.shared_expert is not None:
            result = (result.reshape_as(x) + F.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)).reshape(shape)
        if self.shared_experts is not None: result = result + self.shared_experts(x.reshape(shape))
        if self.post_mlp_layernorm is not None: result = self.post_mlp_layernorm(result)
        if self.bias is not None: result = result + self.bias
        return result.reshape(-1, shape[-1]) if self.input_weighted else result

class MLP(nn.Module):
    def __init__(self, spec, prefix):
        super().__init__()
        from vllm.model_executor.layers.activation import get_act_and_mul_fn, get_act_fn
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear, RowParallelLinear
        g_n, u_n, d_n = spec.get('mlp_names', ('gate_proj', 'up_proj', 'down_proj'))
        biases = spec.get('biases', [])
        self.gate_up = MergedColumnParallelLinear(
            spec['width'], [spec['intermediate']] * 2,
            bias=any(n in biases for n in (g_n, u_n, 'gate_proj', 'up_proj')), prefix=prefix + '.gate_up')
        if self.gate_up.bias is not None:
            with torch.no_grad(): self.gate_up.bias.zero_()
        hidden_act = spec.get('hidden_act', 'silu')
        self.fused_activation = hidden_act in _FUSED_ACTIVATIONS or hidden_act == 'swiglu_clamp'
        if hidden_act == 'swiglu_clamp':
            from vllm.model_executor.layers.activation import SiluAndMulWithClamp
            self.act = SiluAndMulWithClamp(spec['limit'], alpha=spec['alpha'], beta=1.0)
        else:
            self.act = get_act_and_mul_fn(hidden_act) if self.fused_activation else get_act_fn(hidden_act)
        self.down = RowParallelLinear(spec['intermediate'], spec['width'], bias=any(n in biases for n in (d_n, 'down_proj')), prefix=prefix + '.down')
        self.gate_multiplier, self.down_multiplier = spec.get('gate_multiplier'), spec.get('down_multiplier')
        self.activation_sparsity, self.ffn_sub_norm = spec.get('activation_sparsity', 0.0), None
        if self.activation_sparsity:
            _require_tp1('Gaussian sparse gate currently requires tensor_parallel_size=1')
        if 'ffn_sub_norm_eps' in spec:
            _require_tp1('intermediate RMSNorm currently requires tensor_parallel_size=1')
            from vllm.model_executor.layers.layernorm import RMSNorm
            self.ffn_sub_norm = RMSNorm(spec['intermediate'], eps=spec['ffn_sub_norm_eps'])

    def forward(self, x):
        x, _ = self.gate_up(x)
        if self.gate_multiplier is not None:
            g, u = x.chunk(2, dim=-1)
            x = torch.cat((g * self.gate_multiplier, u), dim=-1)
        if self.activation_sparsity:
            g, u = x.chunk(2, dim=-1)
            prob = torch.full((), float(self.activation_sparsity), dtype=torch.float32, device=g.device)
            x = torch.cat((_gaussian_sparse_gate(g, self.activation_sparsity, probability=prob), u), dim=-1)
        if self.fused_activation:
            x = self.act(x)
        else:
            g, u = x.chunk(2, dim=-1)
            x = self.act(g) * u
        if self.ffn_sub_norm is not None: x = self.ffn_sub_norm(x)
        x = self.down(x)[0]
        return x * self.down_multiplier if self.down_multiplier is not None else x

class DenseMLP(nn.Module):
    def __init__(self, spec, prefix):
        super().__init__()
        from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
        self.activation = spec.get('linear_mlp', {}).get('activation')
        self._act_fn = dense_mlp_activation(self.activation)
        self.up = ColumnParallelLinear(spec['width'], spec['intermediate'], bias=spec.get('up_bias', True), prefix=prefix + '.up')
        self.down = RowParallelLinear(spec['intermediate'], spec['width'], bias=spec.get('down_bias', True), prefix=prefix + '.down')

    def forward(self, x):
        return self.down(self._act_fn(self.up(x)[0]))[0]

def checked_attention(*args, **kwargs):
    from vllm.model_executor.layers.attention import Attention as _VllmAttention
    attention = _VllmAttention(*args, **kwargs)
    if torch.get_default_dtype() == torch.float32:
        if attention.attn_backend.get_name().startswith('TRITON_ATTN'):
            _require_fp32_ieee('float32 Triton attention requires TRITON_F32_DEFAULT=ieee')
        if tf32_enabled():
            raise ValueError('float32 engine projections require TF32 disabled: NVIDIA_TF32_OVERRIDE=0 or torch.backends.cuda.matmul.allow_tf32=False')
    return attention

class RoutedAttention(nn.Module):
    def __init__(self, spec, cache_config, prefix):
        super().__init__()
        _require_tp1('routed attention requires tensor parallel size 1')
        self.top_k, self.dim, self.kv_heads = spec['top_k'], spec['head_dim'], spec['kv_heads']
        w, kv_w = spec['width'], self.kv_heads * self.dim
        self.router, self.kv_proj = nn.Linear(w, spec['experts'], bias=False), nn.Linear(w, 2 * kv_w, bias=False)
        self.query_weight, self.output_weight = nn.Parameter(torch.empty(spec['experts'], kv_w, w)), nn.Parameter(torch.empty(spec['experts'], w, kv_w))
        self.bias = nn.Parameter(torch.empty(w))
        self.rope = _make_rope(self.dim, spec, use_spec_params=False)
        self.attn = checked_attention(spec['heads'], self.dim, spec['scale'], num_kv_heads=self.kv_heads, cache_config=cache_config, prefix=prefix + '.attn')

    def forward(self, x, positions):
        flat = x.reshape(-1, x.shape[-1])
        selected, ids = self.router(flat).float().topk(self.top_k, dim=1)
        gates, ids = selected.softmax(dim=1).to(flat.dtype), ids.reshape(-1)
        q = torch.bmm(flat.repeat_interleave(self.top_k, dim=0).unsqueeze(1), self.query_weight[ids].transpose(1, 2)).squeeze(1)
        q = q.view(-1, self.top_k, self.kv_heads, self.dim).transpose(1, 2).reshape(flat.shape[0], -1)
        k, v = self.kv_proj(flat).chunk(2, dim=-1)
        q, k = self.rope(positions, q, k)
        y = self.attn(q, k, v).view(-1, self.kv_heads, self.top_k, self.dim).transpose(1, 2).reshape(-1, self.kv_heads * self.dim)
        y = torch.bmm(y.unsqueeze(1), self.output_weight[ids].transpose(1, 2)).squeeze(1)
        return (y.view(flat.shape[0], self.top_k, -1) * gates.unsqueeze(-1)).sum(1).view(x.shape) + self.bias

class RotatedValueAttention(nn.Module):
    def __init__(self, spec, cache_config, prefix):
        super().__init__()
        from vllm.model_executor.layers.layernorm import RMSNorm
        _require_tp1('rotated shared values with grouped output require tensor_parallel_size=1')
        self.dim, self.rotary_dim, self.groups, self.heads = spec['head_dim'], spec['rotary_dim'], spec['groups'], spec['heads']
        self.q_a_proj, self.q_a_norm = nn.Linear(spec['width'], spec['q_rank'], bias=False), RMSNorm(spec['q_rank'], eps=spec['q_eps'])
        self.q_b_proj, self.q_b_norm = nn.Linear(spec['q_rank'], self.heads * self.dim, bias=False), RMSNorm(self.dim, eps=spec['q_head_eps'], has_weight=False)
        self.kv_proj, self.kv_norm = nn.Linear(spec['width'], self.dim, bias=False), RMSNorm(self.dim, eps=spec['kv_eps'])
        self.o_a_proj = nn.Linear(self.heads * self.dim // self.groups, self.groups * spec['output_rank'], bias=False)
        self.o_b_proj = nn.Linear(self.groups * spec['output_rank'], spec['width'], bias=False)
        self.sinks = nn.Parameter(torch.empty(self.heads, dtype=torch.float32))
        self.rope = _make_rope(self.rotary_dim, spec, neox=False, extra_params={'partial_rotary_factor': 1.0}, default_type=False)
        self.attn = checked_attention(self.heads, self.dim, spec['scale'], num_kv_heads=1, sinks=self.sinks,
                                      cache_config=cache_config, per_layer_sliding_window=spec['sliding_window'], prefix=prefix + '.attn')

    def forward(self, x, positions):
        shape, flat = x.shape, x.reshape(-1, x.shape[-1])
        n, rd = flat.shape[0], self.rotary_dim
        q = self.q_b_norm(self.q_b_proj(self.q_a_norm(self.q_a_proj(flat))).view(-1, self.heads, self.dim))
        kv = self.kv_norm(self.kv_proj(flat)).view(-1, 1, self.dim)
        qt, kvt = self.rope(positions, q[..., -rd:].reshape(n, -1), kv[..., -rd:].reshape(n, -1))
        q, kv = torch.cat((q[..., :-rd], qt.view(n, self.heads, rd)), -1), torch.cat((kv[..., :-rd], kvt.view(n, 1, rd)), -1)
        out = self.attn(q.flatten(1), kv.flatten(1), kv.flatten(1)).view(-1, self.heads, self.dim)
        tail = out[..., -rd:].reshape(n, self.heads, -1, 2).flip(-1).flatten(-2)
        tail = self.rope(positions, tail.flatten(1), None)[0].view(n, self.heads, -1, 2).flip(-1).flatten(-2)
        return _RotatedValueAttentionMath.project_output(self, torch.cat((out[..., :-rd], tail), -1), (1, n)).reshape(shape)

@torch.library.custom_op('infergen::rope_fp16_steps', mutates_args=('q', 'k'))
def rope_fp16_steps(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int) -> None:
    for val in (q, k):
        s = val.view(-1, val.shape[-1] // head_dim, head_dim)
        first, second = s.chunk(2, dim=-1)
        val.copy_((s * cos + torch.cat((-second, first), dim=-1) * sin).view_as(val))

@rope_fp16_steps.register_fake
def rope_fp16_steps_fake(q, k, cos, sin, head_dim): return None

@torch.library.custom_op('infergen::rope_fp16_steps_cached', mutates_args=('q', 'k'))
def rope_fp16_steps_cached(q: torch.Tensor, k: torch.Tensor, cache: torch.Tensor, positions: torch.Tensor, head_dim: int) -> None:
    if q.is_cuda:
        rotary(q, k, cache, positions, head_dim)
    else:
        cos, sin = (torch.cat((a, a), -1).unsqueeze(1) for a in cache.index_select(0, positions.flatten()).chunk(2, dim=-1))
        rope_fp16_steps(q, k, cos, sin, head_dim)

@rope_fp16_steps_cached.register_fake
def rope_fp16_steps_cached_fake(q, k, cache, positions, head_dim): return None

