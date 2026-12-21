"""Custom ops and generic engine layer builder for gated-delta recurrence."""
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

def _resolve_ssm_cache_dtype(vllm_config):
    return vllm_config.cache_config.mamba_ssm_cache_dtype

_LAZY_FC = {}

def _get_forward_context():
    if 'fc' not in _LAZY_FC:
        from vllm.forward_context import get_forward_context
        _LAZY_FC['fc'] = get_forward_context
    return _LAZY_FC['fc']()

@torch.library.custom_op('infergen::gated_delta_core', mutates_args=('core_attn_out',))
def _gated_delta_core_op(
    mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
    core_attn_out: torch.Tensor, layer_name: str,
) -> None:
    _get_forward_context().no_compile_layers[layer_name]._forward_core(mixed_qkv, b, a, core_attn_out)

@_gated_delta_core_op.register_fake
def _gated_delta_core_fake(mixed_qkv, b, a, core_attn_out, layer_name):
    return None

@torch.library.custom_op('infergen::key_decay_core', mutates_args=('core_attn_out',))
def _key_decay_core_op(
    q_or_qkv: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    g1: torch.Tensor, beta: torch.Tensor, core_attn_out: torch.Tensor, layer_name: str,
) -> None:
    _get_forward_context().no_compile_layers[layer_name]._forward_core(q_or_qkv, k, v, g1, beta, core_attn_out)

@_key_decay_core_op.register_fake
def _key_decay_core_fake(q_or_qkv, k, v, g1, beta, core_attn_out, layer_name):
    return None

@torch.library.custom_op('infergen::linear_decay_core', mutates_args=('output',))
def _linear_decay_core_op(
    hidden_states: torch.Tensor, output: torch.Tensor, positions: torch.Tensor, layer_name: str,
) -> None:
    _get_forward_context().no_compile_layers[layer_name]._forward_core(hidden_states, output, positions)

@_linear_decay_core_op.register_fake
def _linear_decay_core_fake(hidden_states, output, positions, layer_name):
    return None

def _copy_weight_loader(param, loaded_weight):
    param.data.copy_(loaded_weight)

def _make_conv1d_weight_loader(section_dims):
    def weight_loader(param, loaded_weight, loaded_shard_id=None):
        if loaded_weight.ndim == 2:
            loaded_weight = loaded_weight.unsqueeze(1)
        if loaded_shard_id is None:
            param.data.copy_(loaded_weight)
        else:
            offset = sum(section_dims[:loaded_shard_id])
            size = section_dims[loaded_shard_id]
            param.data[offset:offset + size].copy_(loaded_weight)
    return weight_loader

def _register_mamba_layer(layer, vllm_config, prefix, op_name):
    cc = vllm_config.compilation_config
    if prefix in cc.static_forward_context:
        raise ValueError(f'duplicate layer name: {prefix}')
    cc.static_forward_context[prefix] = layer
    splitting = getattr(cc, 'splitting_ops', None)
    if isinstance(splitting, list) and splitting and op_name not in splitting:
        splitting.append(op_name)


@lru_cache(maxsize=1)
def _common_mamba_vllm_ops():
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear, MergedColumnParallelLinear, ReplicatedLinear, RowParallelLinear,
    )
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator, MambaStateShapeCalculator, is_conv_state_dim_first,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
    from vllm.model_executor.utils import set_weight_attrs
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    return dict(
        ColumnParallelLinear=ColumnParallelLinear,
        MergedColumnParallelLinear=MergedColumnParallelLinear,
        ReplicatedLinear=ReplicatedLinear,
        RowParallelLinear=RowParallelLinear,
        MambaBase=MambaBase,
        MambaStateDtypeCalculator=MambaStateDtypeCalculator,
        MambaStateShapeCalculator=MambaStateShapeCalculator,
        is_conv_state_dim_first=is_conv_state_dim_first,
        causal_conv1d_fn=causal_conv1d_fn,
        causal_conv1d_update=causal_conv1d_update,
        set_weight_attrs=set_weight_attrs,
        MambaAttentionBackendEnum=MambaAttentionBackendEnum,
    )


@lru_cache(maxsize=1)
def _delta_vllm_ops():
    from vllm.model_executor.layers.layernorm import RMSNormGated
    try:
        from vllm.model_executor.layers.fla.ops import (
            chunk_gated_delta_rule, fused_post_conv_prep, fused_recurrent_gated_delta_rule,
            fused_recurrent_gated_delta_rule_packed_decode, fused_sigmoid_gating_delta_rule_update,
        )
        from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE
    except ModuleNotFoundError:
        from vllm.third_party.flash_linear_attention.ops import (
            chunk_gated_delta_rule, fused_post_conv_prep, fused_recurrent_gated_delta_rule,
            fused_recurrent_gated_delta_rule_packed_decode, fused_sigmoid_gating_delta_rule_update,
        )
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
    return SimpleNamespace(
        **_common_mamba_vllm_ops(),
        RMSNormGated=RMSNormGated,
        chunk_gated_delta_rule=chunk_gated_delta_rule,
        fused_post_conv_prep=fused_post_conv_prep,
        fused_recurrent_gated_delta_rule=fused_recurrent_gated_delta_rule,
        fused_recurrent_gated_delta_rule_packed_decode=fused_recurrent_gated_delta_rule_packed_decode,
        fused_sigmoid_gating_delta_rule_update=fused_sigmoid_gating_delta_rule_update,
        FLA_CHUNK_SIZE=FLA_CHUNK_SIZE,
    )


def _run_delta_conv(layer, mixed_qkv, conv_state, conv_w, md, ops):
    spec_masks = md.spec_sequence_masks
    non_spec_idx = md.non_spec_state_indices_tensor
    if spec_masks is not None:
        if md.num_prefills == 0 and md.num_decodes == 0:
            qkv_spec, qkv_ns = mixed_qkv, None
        else:
            qkv_spec = mixed_qkv.index_select(0, md.spec_token_indx)
            qkv_ns = mixed_qkv.index_select(0, md.non_spec_token_indx)
        qkv_spec = ops.causal_conv1d_update(
            qkv_spec, conv_state, conv_w, None, layer.activation,
            conv_state_indices=md.spec_state_indices_tensor[:, 0][:md.num_spec_decodes],
            num_accepted_tokens=md.num_accepted_tokens, query_start_loc=md.spec_query_start_loc,
            max_query_len=md.spec_state_indices_tensor.size(-1), validate_data=False,
        )
    else:
        qkv_spec, qkv_ns = None, mixed_qkv
    if md.num_prefills > 0:
        qkv_ns = ops.causal_conv1d_fn(
            qkv_ns.transpose(0, 1), conv_w, None, activation=layer.activation,
            conv_states=conv_state, has_initial_state=md.has_initial_state,
            cache_indices=non_spec_idx, query_start_loc=md.non_spec_query_start_loc, metadata=md,
        ).transpose(0, 1)
    elif md.num_decodes > 0:
        qkv_ns = ops.causal_conv1d_update(
            qkv_ns, conv_state, conv_w, None, layer.activation,
            conv_state_indices=non_spec_idx[:md.num_decodes], validate_data=False,
        )
    else:
        qkv_ns = None
    return qkv_spec, qkv_ns


def _run_delta_neg_eigval(layer, qkv_spec, qkv_ns, a, b, ssm_state, md, ops):
    spec_masks = md.spec_sequence_masks
    non_spec_idx = md.non_spec_state_indices_tensor
    non_spec_q_loc = md.non_spec_query_start_loc
    g_all, beta_all = layer._compute_gates(a, b)
    if spec_masks is not None:
        if md.num_prefills == 0 and md.num_decodes == 0:
            g_spec, beta_spec, g_ns, beta_ns = g_all, beta_all, None, None
        else:
            g_spec, beta_spec = g_all.index_select(1, md.spec_token_indx), beta_all.index_select(1, md.spec_token_indx)
            g_ns, beta_ns = g_all.index_select(1, md.non_spec_token_indx), beta_all.index_select(1, md.non_spec_token_indx)
    else:
        g_spec, beta_spec, g_ns, beta_ns = None, None, g_all, beta_all
    out_spec = None
    if spec_masks is not None:
        q_spec, k_spec, v_spec = layer._split_qkv(qkv_spec)
        out_spec, _ = ops.fused_recurrent_gated_delta_rule(
            q=q_spec, k=k_spec, v=v_spec, g=g_spec, beta=beta_spec,
            initial_state=ssm_state, inplace_final_state=True,
            cu_seqlens=md.spec_query_start_loc[:md.num_spec_decodes + 1],
            ssm_state_indices=md.spec_state_indices_tensor, num_accepted_tokens=md.num_accepted_tokens,
            use_qk_l2norm_in_kernel=True,
        )
    if md.num_prefills > 0:
        q_ns, k_ns, v_ns = layer._split_qkv(qkv_ns)
        init_st = ssm_state[non_spec_idx].contiguous()
        init_st[~md.has_initial_state, ...] = 0
        out_ns, last_st = ops.chunk_gated_delta_rule(
            q=q_ns, k=k_ns, v=v_ns, g=g_ns, beta=beta_ns,
            initial_state=init_st, output_final_state=True,
            cu_seqlens=non_spec_q_loc, use_qk_l2norm_in_kernel=True,
        )
        ssm_state[non_spec_idx] = last_st.to(ssm_state.dtype)
    elif md.num_decodes > 0:
        q_ns, k_ns, v_ns = layer._split_qkv(qkv_ns)
        out_ns, _ = ops.fused_recurrent_gated_delta_rule(
            q=q_ns, k=k_ns, v=v_ns, g=g_ns, beta=beta_ns,
            initial_state=ssm_state, inplace_final_state=True,
            cu_seqlens=non_spec_q_loc[:md.num_decodes + 1],
            ssm_state_indices=non_spec_idx, use_qk_l2norm_in_kernel=True,
        )
    else:
        out_ns = None
    return out_spec, out_ns


def _call_sigmoid_delta_update(layer, ops, qkv, a, b, ssm_state, cu_seqlens, state_indices, *, num_accepted_tokens=None):
    q, k, v = layer._split_qkv(qkv)
    extra = {'num_accepted_tokens': num_accepted_tokens} if num_accepted_tokens is not None else {}
    out, _ = ops.fused_sigmoid_gating_delta_rule_update(
        A_log=layer.A_log, a=a, b=b, dt_bias=layer.dt_bias,
        q=q, k=k, v=v, initial_state=ssm_state, inplace_final_state=True,
        cu_seqlens=cu_seqlens, ssm_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True, **extra,
    )
    return out


def _run_delta_sigmoid_gating(layer, qkv_spec, qkv_ns, a, b, ssm_state, md, ops):
    spec_masks = md.spec_sequence_masks
    non_spec_idx = md.non_spec_state_indices_tensor
    non_spec_q_loc = md.non_spec_query_start_loc
    split_ns = spec_masks is None and md.num_prefills > 0 and md.num_decodes > 0
    n_dec_tok = md.num_decode_tokens
    out_spec = None
    if spec_masks is not None:
        out_spec = _call_sigmoid_delta_update(
            layer, ops, qkv_spec, a, b, ssm_state,
            md.spec_query_start_loc[:md.num_spec_decodes + 1], md.spec_state_indices_tensor,
            num_accepted_tokens=md.num_accepted_tokens,
        )
    out_dec = None
    if split_ns:
        out_dec = _call_sigmoid_delta_update(
            layer, ops, qkv_ns[:n_dec_tok], a[:n_dec_tok], b[:n_dec_tok], ssm_state,
            non_spec_q_loc[:md.num_decodes + 1], non_spec_idx,
        )
    if md.num_prefills > 0:
        a_ns = a.index_select(0, md.non_spec_token_indx) if spec_masks is not None else a
        b_ns = b.index_select(0, md.non_spec_token_indx) if spec_masks is not None else b
        qkv_p = qkv_ns[n_dec_tok:] if split_ns else qkv_ns
        a_p, b_p = (a_ns[n_dec_tok:], b_ns[n_dec_tok:]) if split_ns else (a_ns, b_ns)
        q_p, k_p, v_p, g_p, beta_p = ops.fused_post_conv_prep(
            conv_output=qkv_p, a=a_p, b=b_p, A_log=layer.A_log, dt_bias=layer.dt_bias,
            num_k_heads=layer.local_num_k_heads, head_k_dim=layer.head_k_dim, head_v_dim=layer.head_v_dim,
            apply_l2norm=True, output_g_exp=False,
        )
        p_idx = md.prefill_state_indices if getattr(md, 'prefill_state_indices', None) is not None else non_spec_idx
        p_has = md.prefill_has_initial_state if getattr(md, 'prefill_has_initial_state', None) is not None else md.has_initial_state
        p_loc = md.prefill_query_start_loc if getattr(md, 'prefill_query_start_loc', None) is not None else non_spec_q_loc
        init_st = ssm_state[p_idx].contiguous()
        init_st[~p_has, ...] = 0
        out_ns, last_st = ops.chunk_gated_delta_rule(
            q=q_p.unsqueeze(0), k=k_p.unsqueeze(0), v=v_p.unsqueeze(0),
            g=g_p.unsqueeze(0), beta=beta_p.unsqueeze(0), initial_state=init_st,
            output_final_state=True, cu_seqlens=p_loc,
            chunk_indices=getattr(md, 'chunk_indices', None),
            chunk_offsets=getattr(md, 'chunk_offsets', None),
            use_qk_l2norm_in_kernel=False,
        )
        ssm_state[p_idx] = last_st.to(ssm_state.dtype)
        if split_ns:
            out_ns = torch.cat([out_dec, out_ns], dim=1)
    elif md.num_decodes > 0:
        out_ns = _call_sigmoid_delta_update(
            layer, ops, qkv_ns, a, b, ssm_state,
            non_spec_q_loc[:md.num_decodes + 1], non_spec_idx,
        )
    else:
        out_ns = None
    return out_spec, out_ns


def _init_gated_delta_modules(layer, cfg, vllm_config, prefix, ops):
    layer.in_proj_all = ops.MergedColumnParallelLinear(
        input_size=layer.hidden_size,
        output_sizes=[
            layer.key_dim, layer.key_dim, layer.value_dim, layer.value_dim,
            layer.num_v_heads, layer.num_v_heads,
        ],
        bias=False, quant_config=layer.quant_config, prefix=f'{prefix}.in_proj_all',
    )
    tp_size = layer.in_proj_all.tp_size
    assert layer.num_k_heads % tp_size == 0 and layer.num_v_heads % tp_size == 0
    layer.tp_size = tp_size
    layer.local_num_k_heads = layer.num_k_heads // tp_size
    layer.local_num_v_heads = layer.num_v_heads // tp_size
    layer.local_key_dim = layer.key_dim // tp_size
    layer.local_value_dim = layer.value_dim // tp_size
    layer.local_conv_dim = layer.conv_dim // tp_size
    layer.conv1d = ops.ColumnParallelLinear(
        input_size=layer.conv_kernel_size, output_size=layer.conv_dim,
        bias=False, prefix=f'{prefix}.conv1d',
    )
    layer.conv1d.weight.data = layer.conv1d.weight.data.unsqueeze(1)
    layer.conv1d.weight.weight_loader = _make_conv1d_weight_loader(
        [layer.local_key_dim, layer.local_key_dim, layer.local_value_dim]
    )
    layer.dt_bias = nn.Parameter(torch.ones(layer.num_v_heads))
    layer.A_log = nn.Parameter(torch.empty(layer.num_v_heads, dtype=torch.float32))
    ops.set_weight_attrs(layer.A_log, {'weight_loader': _copy_weight_loader})
    ops.set_weight_attrs(layer.dt_bias, {'weight_loader': _copy_weight_loader})
    gate_act = cfg.get('output_gate_type', 'silu')
    if gate_act == 'swish':
        gate_act = 'silu'
    if gate_act not in ('silu', 'sigmoid'):
        raise ValueError(f'unsupported output gate activation: {gate_act}')
    norm_layer = ops.RMSNormGated(
        layer.head_v_dim, eps=layer.layer_norm_epsilon, group_size=None,
        norm_before_gate=True, activation=gate_act,
    )
    proj_name = 'o_proj' if layer.separate else 'out_proj'
    out_proj_layer = ops.RowParallelLinear(
        layer.value_dim, layer.hidden_size, bias=False, input_is_parallel=True,
        quant_config=layer.quant_config, prefix=f'{prefix}.{proj_name}',
    )
    setattr(layer, 'o_norm' if layer.separate else 'norm', norm_layer)
    setattr(layer, proj_name, out_proj_layer)
    _register_mamba_layer(layer, vllm_config, prefix, 'infergen::gated_delta_core')


@lru_cache(maxsize=1)
def _get_gated_delta_cls():
    ops = _delta_vllm_ops()

    class GenericGatedDeltaLayer(nn.Module, ops.MambaBase):
        def __init__(self, cfg, spec, vllm_config, prefix):
            super().__init__()
            self._vllm_config = vllm_config
            self.prefix = prefix
            self.hidden_size = cfg['hidden_size']
            self.activation = cfg.get('hidden_act', 'silu')
            self.layer_norm_epsilon = cfg['rms_norm_eps']
            self.model_config = vllm_config.model_config
            self.cache_config = vllm_config.cache_config
            self.quant_config = vllm_config.quant_config
            self.num_spec = (vllm_config.speculative_config.num_speculative_tokens
                             if vllm_config.speculative_config else 0)
            self.num_k_heads = cfg['linear_num_key_heads']
            self.num_v_heads = cfg['linear_num_value_heads']
            self.head_k_dim = cfg['linear_key_head_dim']
            self.head_v_dim = cfg['linear_value_head_dim']
            self.conv_kernel_size = cfg['linear_conv_kernel_dim']
            self.key_dim = self.head_k_dim * self.num_k_heads
            self.value_dim = self.head_v_dim * self.num_v_heads
            self.conv_dim = self.key_dim * 2 + self.value_dim
            self.separate = bool(spec.get('separate'))
            self.interleaved = bool(spec.get('interleaved'))
            self.allow_neg_eigval = bool(cfg.get('linear_allow_neg_eigval', False))
            self._prefill_warmed_up = False
            _init_gated_delta_modules(self, cfg, vllm_config, prefix, ops)

        @property
        def mamba_type(self):
            return ops.MambaAttentionBackendEnum.GDN_ATTN

        def get_state_dtype(self):
            return ops.MambaStateDtypeCalculator.gated_delta_net_state_dtype(
                self.model_config.dtype, self.cache_config.mamba_cache_dtype,
                _resolve_ssm_cache_dtype(self._vllm_config),
            )

        def get_state_shape(self):
            return ops.MambaStateShapeCalculator.gated_delta_net_state_shape(
                1, self.num_k_heads, self.num_v_heads,
                self.head_k_dim, self.head_v_dim, self.conv_kernel_size, self.num_spec,
            )

        def _split_qkv(self, mixed_qkv):
            if mixed_qkv is None:
                return None, None, None
            n = mixed_qkv.shape[0]
            q, k, v = torch.split(mixed_qkv, [self.local_key_dim, self.local_key_dim, self.local_value_dim], dim=-1)
            return (q.contiguous().view(1, n, self.local_num_k_heads, self.head_k_dim),
                    k.contiguous().view(1, n, self.local_num_k_heads, self.head_k_dim),
                    v.contiguous().view(1, n, self.local_num_v_heads, self.head_v_dim))

        def _compute_gates(self, a, b):
            g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
            beta = b.float().sigmoid()
            if self.allow_neg_eigval:
                beta = beta * 2.0
            return g.unsqueeze(0), beta.unsqueeze(0)

        def _warmup_prefill_kernels(self, mixed_qkv):
            if self._prefill_warmed_up or not mixed_qkv.is_cuda or mixed_qkv.dtype == torch.float32:
                return
            self._prefill_warmed_up = True
            dev, dt = mixed_qkv.device, mixed_qkv.dtype
            _, state_dt = self.get_state_dtype()
            t_len = ops.FLA_CHUNK_SIZE
            try:
                q = torch.randn(1, t_len, self.local_num_k_heads, self.head_k_dim, device=dev, dtype=dt)
                k = torch.randn(1, t_len, self.local_num_k_heads, self.head_k_dim, device=dev, dtype=dt)
                v = torch.randn(1, t_len, self.local_num_v_heads, self.head_v_dim, device=dev, dtype=dt)
                g = -torch.rand(1, t_len, self.local_num_v_heads, device=dev, dtype=torch.float32)
                beta = torch.rand(1, t_len, self.local_num_v_heads, device=dev, dtype=torch.float32)
                st = torch.zeros(1, self.local_num_v_heads, self.head_v_dim, self.head_k_dim, device=dev, dtype=state_dt)
                cu = torch.tensor([0, t_len], device=dev, dtype=torch.int32)
                ops.chunk_gated_delta_rule(
                    q=q, k=k, v=v, g=g, beta=beta, initial_state=st,
                    output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True,
                )
            except Exception:
                pass

        def _forward_core(self, mixed_qkv, b, a, core_attn_out):
            attn_metadata = _get_forward_context().attn_metadata
            md = attn_metadata.get(self.prefix) if isinstance(attn_metadata, dict) else None
            if md is None:
                core_attn_out.zero_()
                self._warmup_prefill_kernels(mixed_qkv)
                return
            conv_state = self.kv_cache[0] if ops.is_conv_state_dim_first() else self.kv_cache[0].transpose(-1, -2)
            ssm_state = self.kv_cache[1]
            n_tok = md.num_actual_tokens
            if n_tok < core_attn_out.size(0):
                core_attn_out[n_tok:].zero_()
            mixed_qkv, b, a = mixed_qkv[:n_tok], b[:n_tok], a[:n_tok]
            conv_w = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
            spec_masks, non_spec_idx = md.spec_sequence_masks, md.non_spec_state_indices_tensor
            if not self.allow_neg_eigval and spec_masks is None and md.num_prefills == 0 and md.num_decodes > 0:
                conv_out = ops.causal_conv1d_update(
                    mixed_qkv, conv_state, conv_w, None, self.activation,
                    conv_state_indices=non_spec_idx[:n_tok], validate_data=False,
                )
                ops.fused_recurrent_gated_delta_rule_packed_decode(
                    mixed_qkv=conv_out, a=a, b=b, A_log=self.A_log, dt_bias=self.dt_bias,
                    scale=self.head_k_dim ** -0.5, initial_state=ssm_state,
                    out=core_attn_out[:n_tok].unsqueeze(1),
                    ssm_state_indices=non_spec_idx[:n_tok], use_qk_l2norm_in_kernel=True,
                )
                return
            qkv_spec, qkv_ns = _run_delta_conv(self, mixed_qkv, conv_state, conv_w, md, ops)
            if self.allow_neg_eigval:
                out_spec, out_ns = _run_delta_neg_eigval(self, qkv_spec, qkv_ns, a, b, ssm_state, md, ops)
            else:
                out_spec, out_ns = _run_delta_sigmoid_gating(self, qkv_spec, qkv_ns, a, b, ssm_state, md, ops)
            if spec_masks is not None and out_ns is not None:
                merged = torch.empty((1, n_tok, *out_spec.shape[2:]), dtype=out_ns.dtype, device=out_ns.device)
                merged.index_copy_(1, md.spec_token_indx, out_spec)
                merged.index_copy_(1, md.non_spec_token_indx, out_ns)
                core_attn_out[:n_tok] = merged.squeeze(0)
            elif spec_masks is not None:
                core_attn_out[:n_tok] = out_spec.squeeze(0)
            elif out_ns is not None:
                core_attn_out[:n_tok] = out_ns.squeeze(0)

        def forward(self, hidden_states, positions=None):
            num_tokens = hidden_states.size(0)
            proj, _ = self.in_proj_all(hidden_states)
            mixed_qkv, z, b, a = proj.split(
                [self.local_conv_dim, self.local_value_dim, self.local_num_v_heads, self.local_num_v_heads],
                dim=-1,
            )
            core_attn_out = torch.empty(
                (num_tokens, self.local_num_v_heads, self.head_v_dim),
                dtype=hidden_states.dtype, device=hidden_states.device,
            )
            torch.ops.infergen.gated_delta_core(mixed_qkv, b, a, core_attn_out, self.prefix)
            norm = self.o_norm if self.separate else self.norm
            out_proj = self.o_proj if self.separate else self.out_proj
            normed = norm(core_attn_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
            return out_proj(normed.reshape(num_tokens, self.local_value_dim))[0]

    return GenericGatedDeltaLayer


def _build_generic_gated_delta_layer(cfg, spec, vllm_config, prefix):
    if torch.cuda.is_available():
        try:
            from vllm.triton_utils.allocation import set_triton_allocator
            set_triton_allocator(torch.cuda.current_device())
        except Exception:
            pass
    return _get_gated_delta_cls()(cfg, spec, vllm_config, prefix)
