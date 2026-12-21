"""MoE wrappers, kernel builders, and emit_engine_region."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from infergen.acceleration.specs import FlattenAffineNorm as _FlattenAffineNorm, PrefixAttention as _PrefixAttention
from infergen.acceleration.structured_region import emit_region
from infergen.backends.vllm.attention_ops import BlockAttention
from infergen.backends.vllm.history_ops import CausalShortConv
from infergen.backends.vllm.short_conv_ops import HistoryAttention, _make_gated_short_conv
from infergen.kernels.moe_gemm import native_grouped_moe_mlp as _grouped_moe_mlp


def _init_local_experts(e, d, i, *, transposed=False, bias=False):
    experts = nn.Module()
    experts.gate_up_proj = nn.Parameter(torch.empty((e, d, 2 * i) if transposed else (e, 2 * i, d)))
    experts.down_proj = nn.Parameter(torch.empty((e, i, d) if transposed else (e, d, i)))
    if bias:
        experts.gate_up_proj_bias = nn.Parameter(torch.empty(e, 2 * i))
        experts.down_proj_bias = nn.Parameter(torch.empty(e, d))
    return experts


def _id_parts(names, prefix=''):
    return {name: (prefix + name, None) for name in names}


def _shared_mlp_parts(src_prefix, dst_prefix):
    return {
        f'{src_prefix}.{src}': (f'{dst_prefix}.{dst}', shard)
        for src, dst, shard in (
            ('gate_proj.weight', 'gate_up.weight', 0),
            ('up_proj.weight', 'gate_up.weight', 1),
            ('down_proj.weight', 'down.weight', None),
        )
    }


class BiasedClampedMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.model_executor.layers.activation import SwigluOAIAndMul
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError('biased clamped experts require tensor_parallel_size=1')
        e, d, i = config['num_local_experts'], config['hidden_size'], config['intermediate_size']
        self.top_k = config['num_experts_per_tok']
        self.router = nn.Linear(d, e, bias=True)
        self.experts = _init_local_experts(e, d, i, transposed=True, bias=True)
        self.activation = SwigluOAIAndMul(config['swiglu_alpha'], config['swiglu_limit'])

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        selected, ids = self.router(flat).topk(self.top_k, dim=-1)
        weights = selected.softmax(dim=-1)
        out = _grouped_moe_mlp(
            flat, ids, weights,
            self.experts.gate_up_proj, self.experts.down_proj, self.activation,
            bias1=self.experts.gate_up_proj_bias, bias2=self.experts.down_proj_bias,
            w1_transposed=True, w2_transposed=True,
        )
        return out.reshape_as(x)

class TokenRoutedMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        from vllm.distributed import get_tensor_model_parallel_world_size
        from vllm.model_executor.layers.activation import SiluAndMulWithClamp
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError('token-routed clamped experts require tensor_parallel_size=1')
        e, d, i = config['num_local_experts'], config['hidden_size'], config['intermediate_size']
        self.scale = config['routed_scaling_factor']
        self.gate = nn.Linear(d, e, bias=False)
        self.gate.tid2eid = nn.Parameter(torch.zeros(
            config['token_table_size'], config['num_experts_per_tok'], dtype=torch.int64), requires_grad=False)
        self.experts = _init_local_experts(e, d, i)
        self.shared_experts = nn.Module()
        shared = config['shared_intermediate_size']
        self.shared_experts.gate_proj = nn.Linear(d, shared, bias=False)
        self.shared_experts.up_proj = nn.Linear(d, shared, bias=False)
        self.shared_experts.down_proj = nn.Linear(shared, d, bias=False)
        self.activation = SiluAndMulWithClamp(config['swiglu_limit'], alpha=1.0, beta=0.0)

    def forward(self, x, input_ids):
        from infergen.acceleration.specs import TokenRoutedMoEMath as _TokenRoutedMoEMath
        flat = x.reshape(-1, x.shape[-1])
        weights, ids = _TokenRoutedMoEMath.router_weights(self, x, input_ids)
        routed = _grouped_moe_mlp(
            flat, ids, weights,
            self.experts.gate_up_proj, self.experts.down_proj, self.activation,
        ).reshape_as(x)
        shared = self.shared_experts
        hidden = self.activation(torch.cat((shared.gate_proj(x), shared.up_proj(x)), dim=-1))
        return routed + shared.down_proj(hidden)

class ClampedMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        from vllm.distributed import get_tensor_model_parallel_world_size
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError('clamped expert composition currently requires tensor_parallel_size=1')
        from vllm.model_executor.layers.activation import SiluAndMulWithClamp
        from infergen.backends.vllm.regions import MLP as _MLP
        self.config = config
        e, d, i = config['num_local_experts'], config['hidden_size'], config['intermediate_size']
        self.gate = nn.Linear(d, e, bias=False)
        self.gate.e_score_correction_bias = nn.Parameter(torch.zeros(e), requires_grad=False)
        self.experts = _init_local_experts(e, d, i)
        self.activation = SiluAndMulWithClamp(config['swiglu_limit'], alpha=config['swiglu_alpha'], beta=1.0)
        self.shared_experts = _MLP(dict(width=d, intermediate=config['shared_intermediate_size'],
            packed_mlp=True, hidden_act='swiglu_clamp', alpha=config['swiglu_alpha'],
            limit=config['swiglu_limit'], biases=[]), '')

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])
        weights = self.gate(flat).float().sigmoid()
        ids = (weights + self.gate.e_score_correction_bias).topk(
            self.config['num_experts_per_tok'], -1, sorted=False).indices
        weights = weights.gather(1, ids)
        weights = weights / weights.sum(-1, keepdim=True)
        routed = _grouped_moe_mlp(
            flat, ids, weights,
            self.experts.gate_up_proj, self.experts.down_proj, self.activation,
        ).reshape_as(x)
        return (routed * self.config['routed_scaling_factor']) + self.shared_experts(x)


class BuilderRegistry:
    """Declarative registry mapping lowered kernel kinds to vLLM module builders."""

    def __init__(self) -> None:
        self._builders: dict[str, object] = {}

    def register(self, *kinds: str):
        def decorator(fn):
            for kind in kinds:
                if kind in self._builders:
                    raise ValueError(f'duplicate vLLM kernel builder: {kind}')
                self._builders[kind] = fn
            return fn
        return decorator

    def kinds(self) -> tuple[str, ...]:
        return tuple(self._builders)

    def get(self, kind: str):
        return self._builders.get(kind)

    def as_dict(self) -> dict[str, object]:
        return dict(self._builders)

    def build(self, owner, item, config, kernel_prefix, prefix):
        kind = item['kind']
        builder = self._builders.get(kind)
        if builder is None:
            raise ValueError(f'unsupported vLLM kernel kind: {kind}')
        return builder(owner, item, config, kernel_prefix, prefix)


BUILDER_REGISTRY = BuilderRegistry()


@BUILDER_REGISTRY.register('recurrence')
def _build_recurrence(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.acceleration.recurrence import engine_scan
    module = engine_scan(item, vllm_config, kernel_prefix)
    parts = {}
    return module, parts

@BUILDER_REGISTRY.register('gated_delta')
def _build_gated_delta(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.acceleration.primitives import EngineDelta
    module = EngineDelta(item, vllm_config, kernel_prefix)
    paths = item.get('weight_paths', {})
    parts = {key: ('attention.' + key, None) for key in paths or item['weights']}
    if item.get('lightning'):
        parts['slope_rate'] = ('slope_rate', None)
    elif item.get('key_decay'):
        for source in ('dt_bias', 'A_log'):
            parts['forget_gate.' + source] = ('attention.' + source, None)
        if item.get('full_gate'):
            parts.update({source + '.weight': ('attention.in_proj_qkvgfab.weight', shard)
                          for shard, source in enumerate(('q_proj', 'k_proj', 'v_proj', 'g_proj',
                                                          'forget_gate.f_proj', 'b_proj'))})
            parts['conv1d.weight'] = ('attention.conv1d.weight', 'delta_fused_conv')
        elif hasattr(module.attention, 'in_proj_qkvgfab'):
            parts['forget_gate.f_b_proj.weight'] = ('attention.f_b_proj.weight', None)
            parts.update({source + '.weight': ('attention.in_proj_qkvgfab.weight', shard)
                          for shard, source in enumerate(('q_proj', 'k_proj', 'v_proj', 'b_proj'))})
            parts['forget_gate.f_a_proj.weight'] = ('attention.in_proj_qkvgfab.weight', 4)
            parts['conv1d.weight'] = ('attention.conv1d.weight', 'delta_fused_conv')
        else:
            for source in ('f_a_proj.weight', 'f_b_proj.weight'):
                parts['forget_gate.' + source] = ('attention.' + source, None)
            parts['conv1d.weight'] = ('attention.q_conv1d.weight', 'key_decay_conv')
    elif item.get('separate'):
        parts.update({source + '.weight': ('attention.in_proj_all.weight', ('gdn_shard', shard))
                      for shard, source in enumerate(('q_proj', 'k_proj', 'v_proj', 'g_proj', 'b_proj', 'a_proj'))})
        parts['conv1d.weight'] = ('attention.conv1d.weight', 'delta_fused_conv')
        parts.update({source + '_conv1d.weight': ('attention.conv1d.weight', shard)
                      for shard, source in enumerate(('q', 'k', 'v'))})
    elif not item['interleaved']:
        parts.update({source + '.weight': ('attention.in_proj_all.weight', ('gdn_shard', shard))
                      for source, shard in (
                          ('in_proj_qkv', (0, 1, 2)),
                          ('in_proj_z', 3),
                          ('in_proj_b', 4),
                          ('in_proj_a', 5))})
    else:
        cfg = item['config']
        num_k = cfg['linear_num_key_heads']
        ratio = cfg['linear_num_value_heads'] // num_k
        vg = ratio * cfg['linear_value_head_dim']
        parts['in_proj_qkvz.weight'] = (
            'attention.in_proj_all.weight',
            ('deinterleave_qkvz', num_k, cfg['linear_key_head_dim'], vg),
        )
        parts['in_proj_ba.weight'] = (
            'attention.in_proj_all.weight',
            ('deinterleave_ba', num_k, ratio),
        )
    return module, {paths.get(key, key): value for key, value in parts.items()}

@BUILDER_REGISTRY.register('routed_expert_bank', 'weighted_shared_expert_bank')
def _build_routed_expert_bank(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.acceleration.lowering import RoutedExpertBank, WeightedSharedExpertBank
    if vllm_config.parallel_config.tensor_parallel_size != 1:
        raise ValueError('certified expert banks require tensor_parallel_size=1')
    runtime = RoutedExpertBank if item['kind'] == 'routed_expert_bank' else WeightedSharedExpertBank
    module = runtime(item)
    parts = {weight: (weight, None) for weight in item['weights']}
    return module, parts

@BUILDER_REGISTRY.register('causal_short_conv')
def _build_causal_short_conv(self, item, vllm_config, kernel_prefix, prefix):
    module = CausalShortConv(item, vllm_config, kernel_prefix)
    parts = {weight: ('math.' + weight, None) for weight in item['weights']}
    return module, parts

@BUILDER_REGISTRY.register('gated_short_conv')
def _build_gated_short_conv(self, item, vllm_config, kernel_prefix, prefix):
    module = _make_gated_short_conv(item, vllm_config, kernel_prefix)
    parts = {
        item['in_weight']: ('in_proj.weight', 'packed_3'),
        item['conv_weight']: ('conv.weight', 'squeeze_dim1'),
        item['out_weight']: ('out_proj.weight', None),
    }
    if item.get('in_bias'):
        parts[item['in_bias']] = ('in_proj.bias', 'packed_3')
    if item.get('conv_bias'):
        parts[item['conv_bias']] = ('conv.bias', None)
    if item.get('out_bias'):
        parts[item['out_bias']] = ('out_proj.bias', None)
    return module, parts

@BUILDER_REGISTRY.register('mixer')
def _build_mixer(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import MixerKernel as _MixerKernel
    module = _MixerKernel(item, vllm_config, kernel_prefix)
    parts = {n: ('mixer.' + ('A' if n == 'A_log' else n), None)
             for n in item['weights']}
    return module, parts

@BUILDER_REGISTRY.register('routed_attention')
def _build_routed_attention(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import RoutedAttention as _RoutedAttention
    module = _RoutedAttention(item, vllm_config.cache_config, kernel_prefix)
    parts = {'experts.router.layer.weight': ('router.weight', None),
             'experts.input_linear.weight': ('query_weight', None),
             'experts.output_linear.weight': ('output_weight', None),
             'experts.bias': ('bias', None), 'kv_proj.weight': ('kv_proj.weight', None)}
    return module, parts

def _build_named_kv(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import NamedAttention as _NamedAttention
    producer = item['shared_kv_from']
    target = None if producer is None else f'{prefix}model.layers.{producer}.attn'
    module = _NamedAttention(item, vllm_config.cache_config, kernel_prefix, target)
    if module.fused_qkv:
        parts = {
            'q_proj.weight': ('qkv.weight', 'q'),
            'k_proj.weight': ('qkv.weight', 'k'),
            'v_proj.weight': ('qkv.weight', 'v'),
            'o_proj.weight': ('o_proj.weight', None),
        }
    else:
        parts = {name + '.weight': (name + '.weight', None) for name in item['projections']}
    parts['q_norm.weight'] = ('q_norm.weight', None)
    if producer is None:
        parts['k_norm.weight'] = ('k_norm.weight', None)
    return module, parts

@BUILDER_REGISTRY.register('block_sparse_attention')
def _build_block_sparse_attention(self, item, vllm_config, kernel_prefix, prefix):
    module = BlockAttention(item, vllm_config, kernel_prefix)
    parts = {key: (key, None) for key in (
        'q_proj.weight', 'k_proj.weight', 'v_proj.weight', 'o_proj.weight',
        'q_norm.weight', 'k_norm.weight', 'indexer.q_proj.weight',
        'indexer.k_proj.weight', 'indexer.q_norm.weight', 'indexer.k_norm.weight')}
    return module, parts

@BUILDER_REGISTRY.register('clamped_moe')
def _build_clamped_moe(self, item, vllm_config, kernel_prefix, prefix):
    module = ClampedMoE(item['config'])
    parts = {key: (key, None) for key in (
        'gate.weight', 'gate.e_score_correction_bias', 'experts.gate_up_proj', 'experts.down_proj')}
    parts['shared_experts.gate_up_proj.weight'] = ('shared_experts.gate_up.weight', 'packed_mlp')
    parts['shared_experts.down_proj.weight'] = ('shared_experts.down.weight', None)
    return module, parts

@BUILDER_REGISTRY.register('token_routed_moe')
def _build_token_routed_moe(self, item, vllm_config, kernel_prefix, prefix):
    if not vllm_config.model_config.enforce_eager:
        raise ValueError('token-routed clamped experts require enforce_eager=True')
    module = TokenRoutedMoE(item['config'])
    parts = {key: (key, None) for key in (
        'gate.weight', 'gate.tid2eid', 'experts.gate_up_proj', 'experts.down_proj',
        'shared_experts.gate_proj.weight', 'shared_experts.up_proj.weight',
        'shared_experts.down_proj.weight')}
    return module, parts

@BUILDER_REGISTRY.register('biased_clamped_moe')
def _build_biased_clamped_moe(self, item, vllm_config, kernel_prefix, prefix):
    if not vllm_config.model_config.enforce_eager:
        raise ValueError('biased clamped expert routing requires enforce_eager=True')
    module = BiasedClampedMoE(item['config'])
    parts = {key: (key, None) for key in (
        'router.weight', 'router.bias', 'experts.gate_up_proj',
        'experts.gate_up_proj_bias', 'experts.down_proj', 'experts.down_proj_bias')}
    return module, parts

def _build_rotated_shared_values(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import RotatedValueAttention as _RotatedValueAttention
    module = _RotatedValueAttention(item, vllm_config.cache_config, kernel_prefix)
    parts = {name: (name, None) for name in (
        'q_a_proj.weight', 'q_a_norm.weight', 'q_b_proj.weight', 'kv_proj.weight',
        'kv_norm.weight', 'o_a_proj.weight', 'o_b_proj.weight', 'sinks')}
    return module, parts

def _build_history_projection(self, item, vllm_config, kernel_prefix, prefix):
    module = HistoryAttention(item, vllm_config, kernel_prefix)
    parts = module.weight_bindings()
    return module, parts

def _build_attention(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import Attention as _Attention, DifferentialAttention as _DifferentialAttention
    module = (_DifferentialAttention if item.get('differential') else _Attention)(
        item, vllm_config.cache_config, kernel_prefix)
    if item.get('dynamic_key_bias') and not vllm_config.model_config.enforce_eager:
        raise ValueError('dynamic key bias page gathering requires enforce_eager=True')
    parts = {'q_proj.weight': ('qkv.weight', 'q'), 'k_proj.weight': ('qkv.weight', 'k'),
             'v_proj.weight': ('qkv.weight', 'v'), item.get('output_projection', 'o_proj') + '.weight': ('out.weight', None),
             **({item.get('norm_names', ('q_norm', 'k_norm'))[0] + '.weight': ('q_norm.weight', None),
                item.get('norm_names', ('q_norm', 'k_norm'))[1] + '.weight': ('k_norm.weight', None)}
                if item['qk_norm'] else {}),
             **({'attn_sub_norm.weight': ('attn_sub_norm.weight', None)}
                if item.get('output_norm_eps') is not None else {})}
    if item.get('differential'):
        parts.update({name: (name, None) for name in (
            'lambda_q1', 'lambda_k1', 'lambda_q2', 'lambda_k2')})
    if item.get('output_gate') == 'packed_query':
        parts['q_proj.weight'] = ('qkv.weight', ('packed_query_gate', item['head_dim']))
        if 'q_proj' in item.get('biases', []):
            parts['q_proj.bias'] = ('qkv.bias', ('packed_query_gate', item['head_dim']))
    elif item.get('output_gate'):
        parts[('g_proj' if item['output_gate'] == 'softplus' else 'gate_proj') + '.weight'] = ('output_gate.weight', None)
    if item.get('attention_sink'):
        parts['sinks'] = ('sinks', None)
    if item.get('gate_bias'):
        parts['gate_bias'] = ('gate_bias', None)
    if item.get('dynamic_key_bias'):
        parts.update({'A': ('attn.A', None), 'dt_proj.weight': ('attn.dt_proj.weight', None)})
        if item['dynamic_key_bias']['bias']:
            parts['dt_proj.bias'] = ('attn.dt_proj.bias', None)
    return module, parts

@BUILDER_REGISTRY.register('prefix_attention')
def _build_prefix_attention(self, item, vllm_config, kernel_prefix, prefix):
    module = _PrefixAttention(item)
    parts = {projection + '.weight': (projection + '.weight', None)
             for projection in ('q_proj', 'k_proj', 'v_proj', 'o_proj')}
    return module, parts

@BUILDER_REGISTRY.register('dense_mla')
def _build_dense_mla(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import SparseAttention as _SparseAttention
    module = _SparseAttention(item, vllm_config, kernel_prefix)
    config = item['config']
    if config.get('mla_latent_scales'):
        source = item['source'].removeprefix('inner.') + '.'
        for weight_name, scale in zip(('q_b_proj.weight', 'kv_b_proj.weight'), config['mla_latent_scales']):
            self.mla_projection_scales[source + weight_name] = scale
    if not config['rope_interleave']:
        source = item['source'].removeprefix('inner.') + '.'
        self.mla_rotary_weights[source + ('q_b_proj.weight' if config['q_lora_rank'] is not None else 'q_proj.weight')] = (
            config['num_attention_heads'], config['qk_nope_head_dim'], config['qk_rope_head_dim'])
        self.mla_rotary_weights[source + 'kv_a_proj_with_mqa.weight'] = (
            1, config['kv_lora_rank'], config['qk_rope_head_dim'])
    parts = {n: ('attention.' + n, None) for n in (
        'kv_a_layernorm.weight', 'kv_b_proj.weight', 'o_proj.weight')}
    if item['config']['q_lora_rank'] is not None:
        parts.update({n: ('attention.' + n, None) for n in (
            'q_a_layernorm.weight', 'q_b_proj.weight')})
        parts.update({
            'q_a_proj.weight': ('attention.fused_qkv_a_proj.weight', 0),
            'kv_a_proj_with_mqa.weight': ('attention.fused_qkv_a_proj.weight', 1)})
    else:
        parts.update({n: ('attention.' + n, None) for n in (
            'q_proj.weight', 'kv_a_proj_with_mqa.weight')})
    return module, parts

@BUILDER_REGISTRY.register('sparse_attention')
def _build_sparse_attention(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import SparseAttention as _SparseAttention
    module = _SparseAttention(item, vllm_config, kernel_prefix)
    if item.get('attention_sink'):
        parts = {n: ('sink_math.attention.' + n, None)
                 for n in module.sink_math.attention.state_dict()}
    else:
        parts = {n: ('attention.' + n, None) for n in (
            'q_a_layernorm.weight', 'q_b_proj.weight', 'kv_a_layernorm.weight',
            'kv_b_proj.weight', 'o_proj.weight', 'indexer.wq_b.weight',
            'indexer.k_norm.weight', 'indexer.k_norm.bias')}
        if item.get('fused_q_gate'):
            del parts['q_b_proj.weight']
            parts['q_gate_proj.weight'] = ('q_gate_proj.weight', None)
        parts.update({
            'q_a_proj.weight': ('attention.fused_qkv_a_proj.weight', 0),
            'kv_a_proj_with_mqa.weight': ('attention.fused_qkv_a_proj.weight', 1),
            'indexer.wk.weight': ('attention.indexer.wk_weights_proj.weight', 0),
            'indexer.weights_proj.weight': ('attention.indexer.wk_weights_proj.weight', 1)})
    return module, parts

@BUILDER_REGISTRY.register('dense_mlp')
def _build_dense_mlp(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import DenseMLP as _DenseMLP
    module = _DenseMLP(item, kernel_prefix)
    parts = {'c_fc.weight': ('up.weight', None), 'c_fc.bias': ('up.bias', None),
             'c_proj.weight': ('down.weight', None), 'c_proj.bias': ('down.bias', None)}
    return module, parts

@BUILDER_REGISTRY.register('ungated_moe')
def _build_ungated_moe(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import UngatedMoE as _UngatedMoE
    module = _UngatedMoE(item, vllm_config, kernel_prefix)
    parts = {name: ('region.' + name, None) for name in (
        'gate.weight', 'gate.e_score_correction_bias',
        'shared_experts.up_proj.weight', 'shared_experts.down_proj.weight')}
    parts.update({'experts.up_proj': ('region.experts.routed_experts.w13_weight', 'ungated_up'),
                  'experts.down_proj': ('region.experts.routed_experts.w2_weight', 'ungated_down')})
    return module, parts

@BUILDER_REGISTRY.register('moe')
def _build_moe(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import MoE as _MoE, ParallelMoE as _ParallelMoE
    parallel_moe = (vllm_config.parallel_config.tensor_parallel_size > 1
                    or vllm_config.parallel_config.enable_expert_parallel
                    or _ParallelMoE.supports(item, vllm_config))
    module = (_ParallelMoE(item, vllm_config, kernel_prefix) if parallel_moe
              else _MoE(item))
    parts = {'gate.weight': ('gate.weight', None),
             'experts.gate_up_proj': ('gate_up', None),
             'experts.down_proj': ('down', None)}
    if item.get('indexed_experts') == 'separate_glu':
        parts = {'router.layer.weight': ('gate.weight', None),
                 'experts.mlp.w1': ('gate_up', ('expert_glu', 0)),
                 'experts.mlp.v1': ('gate_up', ('expert_glu', 1)),
                 'experts.mlp.w2': ('down', 'expert_separate_down')}
    elif item.get('indexed_experts') == 'packed_identity':
        parts = {'router.classifier.weight': ('gate.weight', None),
                 'router.e_score_correction_bias': ('correction_bias', None),
                 'experts.gate_up_proj': ('gate_up', 'expert_routed_prefix'),
                 'experts.down_proj': ('down', None)}
    if item.get('transposed_experts'):
        parts['experts.gate_up_proj'] = ('gate_up', 'expert_transpose')
        parts['experts.down_proj'] = ('down', 'expert_transpose')
    if item.get('router_weight'):
        parts[item['router_weight']] = parts.pop('gate.weight')
    if item.get('segmented_experts'):
        parts['input_linear.weight'] = parts.pop('experts.gate_up_proj')
        parts['output_linear.weight'] = parts.pop('experts.down_proj')
        parts['bias'] = ('bias', None)
    if item.get('shared_mlp'):
        parts.update(_shared_mlp_parts(item['shared_mlp'], 'shared_experts'))
    if not item.get('router_weight') and (item.get('routing_rule') == 'topk_softmax_packed_silu'
            or item.get('router_parameter') == 'router'):
        parts['router.weight'] = parts.pop('gate.weight')
    if item.get('biased_selection'):
        parts['e_score_correction_bias'] = ('e_score_correction_bias', None)
    if 'post_mlp_norm_eps' in item:
        parts['post_mlp_layernorm.weight'] = ('post_mlp_layernorm.weight', None)
    if item.get('routing_rule') == 'softmax_topk_sigmoid_shared_packed_silu':
        parts['shared_expert_gate.weight'] = ('shared_expert_gate.weight', None)
        parts.update(_shared_mlp_parts('shared_expert', 'shared_expert'))
    if item.get('group_limited'):
        parts['gate.e_score_correction_bias'] = ('gate.e_score_correction_bias', None)
    if item.get('router_math'):
        if item['router_math']['rule'] in ('sigmoid_external_bias_scale', 'sigmoid_external_bias_epsilon_scale'):
            parts['expert_bias'] = ('expert_bias', None)
        if item['router_math']['gate_bias']:
            parts['gate.e_score_correction_bias'] = ('gate.e_score_correction_bias', None)
        if item['router_math']['statics_bias']:
            parts['gate.moe_statics.e_score_correction_bias'] = ('gate.moe_statics.e_score_correction_bias', None)
    if item.get('group_limited') or item.get('router_math') or 'shared_sum_intermediate' in item:
        if item.get('shared_intermediate', item.get('shared_sum_intermediate')) is not None:
            parts.update(_shared_mlp_parts('shared_experts', 'shared_experts'))
    if parallel_moe:
        parts = module.weight_bindings()
    elif (not item.get('transposed_experts') and not item.get('indexed_experts')
          and not item.get('segmented_experts')):
        for expert in range(item['experts']):
            for projection, target, part in (('gate_proj', 'gate_up', 0),
                                              ('up_proj', 'gate_up', 1),
                                              ('down_proj', 'down', 0)):
                parts[f'experts.{expert}.{projection}.weight'] = (
                    target, ('individual_expert', expert, part))
    return module, parts

@BUILDER_REGISTRY.register('mlp')
def _build_mlp(self, item, vllm_config, kernel_prefix, prefix):
    from infergen.backends.vllm.regions import MLP as _MLP
    module = _MLP(item, kernel_prefix)
    gate_name, up_name, down_name = item.get('mlp_names', ('gate_proj', 'up_proj', 'down_proj'))
    parts = {f'{gate_name}.weight': ('gate_up.weight', 0), f'{up_name}.weight': ('gate_up.weight', 1),
             f'{down_name}.weight': ('down.weight', None)}
    if item.get('packed_mlp'):
        up_name, down_name = item.get('packed_mlp_names', ('gate_up_proj', 'down_proj'))
        parts = {up_name + '.weight': ('gate_up.weight', 'packed_mlp'),
                 down_name + '.weight': ('down.weight', None)}
        if 'gate_proj' in item['biases']:
            parts[up_name + '.bias'] = ('gate_up.bias', 'packed_mlp')
        if 'down_proj' in item['biases']:
            parts[down_name + '.bias'] = ('down.bias', None)
    if 'ffn_sub_norm_eps' in item:
        parts['ffn_sub_norm.weight'] = ('ffn_sub_norm.weight', None)
    return module, parts

@BUILDER_REGISTRY.register('norm')
def _build_norm(self, item, vllm_config, kernel_prefix, prefix):
    from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
    if item.get('affine_width'):
        norm = (nn.LayerNorm(item['width'], eps=item['eps'], elementwise_affine=False)
                if item['layer_norm'] else RMSNorm(item['width'], eps=item['eps'], has_weight=False))
        module = _FlattenAffineNorm(norm, item)
    elif item.get('layer_norm'):
        module = nn.LayerNorm(item['width'], eps=item['eps'], bias=item['bias'])
    else:
        norm = GemmaRMSNorm if item.get('centered', False) else RMSNorm
        module = norm(item['width'], eps=item['eps'],
                      **({'has_weight': False} if not item.get('affine', True) else {}))
    parts = {'weight': ('weight', None)} if item.get('affine', True) else {}
    if item.get('layer_norm') and item.get('centered') and not item.get('affine_width'):
        parts['weight'] = ('weight', 'unit_offset')
    if item.get('bias'):
        parts['bias'] = ('bias', None)
    return module, parts

@BUILDER_REGISTRY.register('attention')
def _build_attention_region(self, item, vllm_config, kernel_prefix, prefix):
    if item.get('named_kv'):
        return _build_named_kv(self, item, vllm_config, kernel_prefix, prefix)
    if item.get('rotated_shared_values'):
        return _build_rotated_shared_values(self, item, vllm_config, kernel_prefix, prefix)
    if item.get('history_projection'):
        return _build_history_projection(self, item, vllm_config, kernel_prefix, prefix)
    return _build_attention(self, item, vllm_config, kernel_prefix, prefix)

KERNEL_BUILDERS = BUILDER_REGISTRY._builders
build_kernel = BUILDER_REGISTRY.build


def emit_engine_region(directory: str | Path, source: nn.Module, example: torch.Tensor, *, architecture: str, max_length: int) -> Path:
    if not architecture.isidentifier():
        raise ValueError('architecture must be a Python identifier')
    if example.ndim != 1 or example.dtype != torch.int64:
        raise ValueError('engine regions require a one-dimensional int64 token input')
    directory = Path(directory)
    path = emit_region(directory, source, (example,), dynamic_shapes=(
        {0: torch.export.Dim('tokens', min=1, max=max_length)},))
    with torch.no_grad():
        output = source(example)
    if output.ndim != 2 or output.shape[0] != example.numel():
        raise ValueError('engine region output must be token-aligned logits')
    embeddings = {}
    owners = [source] if callable(getattr(source, 'get_input_embeddings', None)) else source.modules()
    for owner in owners:
        getter = getattr(owner, 'get_input_embeddings', None)
        if not callable(getter):
            continue
        try:
            table = getter()
        except NotImplementedError:
            continue
        if isinstance(table, torch.nn.Embedding):
            embeddings[id(table.weight)] = table
    if len(embeddings) != 1:
        raise ValueError('engine region source must identify one input embedding through get_input_embeddings')
    embedding = next(iter(embeddings.values()))
    embedding_name = next(name for name, parameter in source.named_parameters(remove_duplicate=False)
                          if parameter is embedding.weight)
    spec = dict(max_length=max_length, output_width=output.shape[-1],
                embedding=embedding_name, padding_idx=embedding.padding_idx,
                kind='dynamic_region', state='engine-paged token IDs',
                historical_state='complete refresh at every scheduled boundary')
    contents = path.read_text() + (
        '\nfrom infergen.backends.vllm import RegionEngineModel\n'
        f'ENGINE_SPEC = {spec!r}\n'
        f'class {architecture}(RegionEngineModel):\n'
        '    def __init__(self, vllm_config, prefix=""):\n'
        '        super().__init__(StructuredRegion(), ENGINE_SPEC, vllm_config, prefix)\n')
    target = directory / 'infergen_vllm_model.py'
    target.write_text(contents)
    (directory / 'kernel-plan.json').write_text(json.dumps(spec, indent=2) + '\n')
    return target

