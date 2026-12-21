"""Engine wrappers, cache protocols, boundary planning, and LocalMoE."""
import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.primitives import lightning_attention as _la
from infergen.acceleration.primitives.engine_decay import _build_generic_key_decay_layer, _build_generic_linear_decay_layer
from infergen.acceleration.primitives.engine_delta import _build_generic_gated_delta_layer, _resolve_ssm_cache_dtype
from infergen.acceleration.primitives.gated_delta_core import (
    _CERTIFIED_MOE, _frozen_param, _mixer_candidate, _shallow_module_copy, _step_math, candidate,
)

class EngineDelta(nn.Module):
    def __init__(self, spec, vllm_config, prefix):
        super().__init__()
        from vllm.distributed import get_tensor_model_parallel_world_size
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError('certified gated delta mapping currently requires tensor parallel size 1')
        cfg, self.key_decay, self.lightning, self.separate = (
            spec['config'], spec.get('key_decay', False), spec.get('lightning', False), bool(spec.get('separate')))
        if self.lightning:
            self.attention = _build_generic_linear_decay_layer(cfg, spec, vllm_config, prefix)
            self.slope_rate = _frozen_param(torch.tensor(spec['slope_rate'], dtype=torch.float32))
            self.attention.slope_rate = self.attention.tp_slope = self.slope_rate
        elif self.key_decay:
            self.attention = _build_generic_key_decay_layer(cfg, spec, vllm_config, prefix)
        else:
            self.attention = _build_generic_gated_delta_layer(cfg, spec, vllm_config, prefix)
    def forward(self, x, positions):
        shape, flat = x.shape, x.reshape(-1, x.shape[-1])
        return self.attention(flat, positions).reshape(shape)

class DeltaCacheProtocol:
    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator as C
        cfg, mdt, cdt = cls.gated_delta_config, vllm_config.model_config.dtype, vllm_config.cache_config.mamba_cache_dtype
        if cfg.get('lightning'):
            return C.linear_attention_state_dtype(mdt, cdt)
        return C.kda_state_dtype(mdt, cdt) if cfg.get('key_decay') else C.gated_delta_net_state_dtype(mdt, cdt, _resolve_ssm_cache_dtype(vllm_config))
    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator as C
        cfg, tp = cls.gated_delta_config, vllm_config.parallel_config.tensor_parallel_size
        if cfg.get('lightning'):
            return C.linear_attention_state_shape(cfg['num_attention_heads'], tp, cfg['head_dim'])
        if cfg.get('key_decay'):
            return C.kda_state_shape(tp, cfg['linear_num_key_heads'], cfg['linear_key_head_dim'], conv_kernel_size=cfg['linear_conv_kernel_dim'])
        num_spec = vllm_config.speculative_config.num_speculative_tokens if vllm_config.speculative_config else 0
        return C.gated_delta_net_state_shape(tp, cfg['linear_num_key_heads'], cfg['linear_num_value_heads'],
                                             cfg['linear_key_head_dim'], cfg['linear_value_head_dim'], cfg['linear_conv_kernel_dim'], num_spec)
    @classmethod
    def get_mamba_state_copy_func(cls):
        from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator as C
        cfg = cls.gated_delta_config
        return (C.linear_attention_state_copy_func if cfg.get('lightning') else C.kda_state_copy_func if cfg.get('key_decay') else C.gated_delta_net_state_copy_func)()
    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types):
        return {kind: cls.get_mamba_state_copy_func() for kind in mamba_types}

class _RecurrentPlan:
    _kind = ''

    def step(self, state, x):
        y, *rest = self.math(x, *state)
        return y, tuple(rest)

    def step_chunk(self, state, x):
        y, *rest = self.math.step_chunk(x, *state)
        return y, tuple(rest)

    def step_static_b1(self, x, *state_bufs):
        if len(state_bufs) == 1 and isinstance(state_bufs[0], (tuple, list)):
            state_bufs = state_bufs[0]
        return self.math.step_static_b1(x, *state_bufs)

    def step_slot_batch(self, x, state_pools, slot_ids):
        return self.math.step_slot_batch(x, *state_pools, slot_ids)

    def step_varlen_packed(self, x, cu_seqlens, max_seqlen, slot_ids, state_pools):
        fn = getattr(self.math, 'step_varlen_packed', None)
        return None if fn is None else fn(x, cu_seqlens, max_seqlen, slot_ids, *state_pools)

    def describe(self):
        return dict(kind=self._kind, execution='torch', engine_required=False, state_shapes=[list(t.shape) for t in self.initialize()])


class DeltaPlan(_RecurrentPlan):
    _kind = 'gated_delta'

    def __init__(self, module, batch):
        self.linear, self.math, self.batch = _la.candidate(module), _step_math(module), batch

    def initialize(self):
        m = self.math.inner
        if self.linear:
            return (m.slope_rate.new_zeros(self.batch, m.heads, m.dim, m.dim),)
        w = m.conv1d.weight
        return (w.new_zeros(self.batch, m.conv_dim, m.conv_kernel_size),
                w.new_zeros(self.batch, m.num_v_heads, m.head_k_dim, m.head_v_dim, dtype=torch.float32))


class MixerPlan(_RecurrentPlan):
    _kind = 'mixer'

    def __init__(self, module, batch):
        from infergen.acceleration import specs as _ms
        self.block_scan = _ms.block_scan_candidate(module)
        self.math = _ms.BlockScanStep(module) if self.block_scan else _ms.SelectiveMixerStep(module)
        self.batch = batch

    def initialize(self):
        return self.math.initial_state(self.batch)

def plan_boundary(region, node, modules):
    from torch.fx import Node
    from infergen.acceleration.structured_region import moe_candidate as _moe_candidate
    if str(node.target) != 'aten.clone.default':
        return None
    if not (paths := [p for p, _ in node.meta.get('nn_module_stack', {}).values()
                      if p in modules and (candidate(modules[p]) or _mixer_candidate(modules[p]) or _moe_candidate(modules[p]))]):
        return None
    m, x = modules[paths[-1]], node.args[0]
    if not candidate(m) and not _mixer_candidate(m) and _moe_candidate(m):
        try:
            return moe_math(m), dict(source=x, kind='moe')
        except Exception:
            return None
    if _la.candidate(m):
        paths, _ = _la.certified_layout(m)
        expected_hidden = m.get_parameter(paths['qkv_proj.weight']).shape[1]
    elif candidate(m):
        from infergen.acceleration.primitives.delta_layout import delta_layout
        layout = delta_layout(m, keyed=False) or delta_layout(m, keyed=True)
        expected_hidden = layout.dimensions['hidden_size']
    else:
        expected_hidden = getattr(m, 'hidden_size', getattr(getattr(m, 'in_proj', None), 'in_features', None))
    if not isinstance(x, Node) or x.meta['val'].ndim != 3 or x.meta['val'].shape[1] != region.symbol or x.meta['val'].shape[-1] != expected_hidden:
        from infergen.compiler.capture.algebra_core import Unsupported
        raise Unsupported('certified recurrent boundary has uncertified batch/time/hidden coordinates')
    plan = MixerPlan(m, int(x.meta['val'].shape[0])) if _mixer_candidate(m) else DeltaPlan(m, int(x.meta['val'].shape[0]))
    return plan, dict(source=x, output_axis=1)

class LocalMoE(nn.Module):
    def __init__(self, math):
        super().__init__()
        self.math = _shallow_module_copy(math, detach_params=True)
    def forward(self, x):
        m, shape = self.math, x.shape
        flat = x.reshape(-1, shape[-1])
        weights, ids = torch.topk(F.linear(flat, m.gate.weight).float().softmax(-1), m.top_k, dim=-1)
        if m.normalize:
            weights = weights / weights.sum(-1, keepdim=True)
        weights = weights.to(x.dtype)
        from infergen.kernels import native_grouped_moe_swiglu
        y = native_grouped_moe_swiglu(
            flat, ids, weights, m.experts.gate_up_proj, m.experts.down_proj,
        )
        if m.shared_expert is not None:
            y = y + m.shared_expert(flat) * F.linear(flat, m.shared_expert_gate.weight).sigmoid()
        return y.reshape(shape)

def moe_math(module):
    from infergen.acceleration.specs import MoEMath as _MoEMath
    from infergen.acceleration.specs.core_specs import _tracked_certify
    from infergen.acceleration.structured_region import reference as _reference, structural_certify_key
    if not hasattr(module, 'gate'):
        raise ValueError('native local MoE requires full-softmax top-k routing')
    cache_key = structural_certify_key(module, extra=('local_moe',))
    def _verify_moe():
        w_exp = module.experts.gate_up_proj
        dyn = ({1: torch.export.Dim('moe_tokens', min=2, max=64)},)
        x = (torch.randn(2, 3, w_exp.shape[-1], device=w_exp.device, dtype=w_exp.dtype),)
        actual = _reference(module, x, dyn)
        for normalize in (True, False):
            math = _MoEMath(module, normalize)
            if math.biased_selection or math.group_limited or math.shared_experts is not None:
                raise ValueError('native local MoE has no certified routing mapping')
            if actual == _reference(math, x, dyn):
                return normalize
        raise ValueError('native local MoE arithmetic has no certified mapping')
    normalize = _tracked_certify(module, _CERTIFIED_MOE, cache_key, _verify_moe, store=True)
    math = _MoEMath(module, normalize)
    if math.biased_selection or math.group_limited or math.shared_experts is not None:
        raise ValueError('native local MoE has no certified routing mapping')
    return LocalMoE(math)
