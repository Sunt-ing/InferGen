"""Generic engine layer builders for key-decay and linear-decay recurrences."""
from functools import lru_cache
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.primitives.engine_delta import (
    _common_mamba_vllm_ops, _copy_weight_loader, _get_forward_context,
    _make_conv1d_weight_loader, _register_mamba_layer,
)


@lru_cache(maxsize=1)
def _kda_vllm_ops():
    try:
        from vllm.model_executor.layers.fla.ops.kda import (
            FusedRMSNormGated, chunk_kda, chunk_kda_with_fused_gate, fused_kda_gate, fused_recurrent_kda,
        )
    except ModuleNotFoundError:
        from vllm.third_party.flash_linear_attention.ops.kda import (
            FusedRMSNormGated, chunk_kda, chunk_kda_with_fused_gate, fused_kda_gate, fused_recurrent_kda,
        )
    return SimpleNamespace(
        **_common_mamba_vllm_ops(),
        FusedRMSNormGated=FusedRMSNormGated,
        chunk_kda=chunk_kda,
        chunk_kda_with_fused_gate=chunk_kda_with_fused_gate,
        fused_kda_gate=fused_kda_gate,
        fused_recurrent_kda=fused_recurrent_kda,
    )


def _apply_kda_conv(x_in, cs, conv_mod, md, n_tok, ops):
    cw = conv_mod.weight.view(conv_mod.weight.size(0), conv_mod.weight.size(2))
    if md.num_prefills > 0:
        return ops.causal_conv1d_fn(
            x_in.transpose(0, 1), cw, None, activation='silu',
            conv_states=cs, has_initial_state=md.has_initial_state,
            cache_indices=md.non_spec_state_indices_tensor,
            query_start_loc=md.non_spec_query_start_loc, metadata=md,
        ).transpose(0, 1)
    return ops.causal_conv1d_update(
        x_in, cs, cw, None, activation='silu',
        conv_state_indices=md.non_spec_state_indices_tensor[:n_tok], validate_data=True,
    )


def _run_key_decay_conv(layer, q_or_qkv, k, v, conv_state, md, n_tok, ops):
    if layer.full_gate:
        q_t, k_t, v_t = _apply_kda_conv(q_or_qkv[:n_tok], conv_state, layer.conv1d, md, n_tok, ops).split([layer.proj_size] * 3, dim=-1)
    else:
        q_t, k_t, v_t = (
            _apply_kda_conv(x_in[:n_tok], cs, conv_mod, md, n_tok, ops)
            for x_in, cs, conv_mod in zip(
                (q_or_qkv, k, v), conv_state.chunk(3, dim=-2), (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d),
            )
        )
    return tuple(t.contiguous().view(1, n_tok, layer.num_heads, layer.head_dim) for t in (q_t, k_t, v_t))


def _run_key_decay_recurrence(layer, q_t, k_t, v_t, g1, beta, recurrent_state, md, n_tok, ops):
    has_init = md.has_initial_state
    q_loc = md.non_spec_query_start_loc
    state_idx = md.non_spec_state_indices_tensor
    if md.num_prefills > 0:
        recurrent_state[state_idx[~has_init]] = 0
        init_st = recurrent_state[state_idx].contiguous()
        if layer.full_gate:
            g_val = (layer.lower_bound * torch.sigmoid(
                layer.A_log.float().exp().view(1, 1, layer.num_heads, 1)
                * (g1.float() + layer.dt_bias.float().view(1, 1, layer.num_heads, layer.head_dim))
            )).to(q_t.dtype)
            out_ns, last_st = ops.chunk_kda(
                q=q_t, k=k_t, v=v_t, g=g_val, beta=beta,
                initial_state=init_st, output_final_state=True,
                use_qk_l2norm_in_kernel=True, cu_seqlens=q_loc,
            )
        else:
            out_ns, last_st = ops.chunk_kda_with_fused_gate(
                q=q_t, k=k_t, v=v_t, raw_g=g1, beta=beta, A_log=layer.A_log, g_bias=layer.dt_bias,
                initial_state=init_st, output_final_state=True,
                use_qk_l2norm_in_kernel=True, cu_seqlens=q_loc,
            )
        recurrent_state[state_idx] = last_st
        return out_ns
    if layer.full_gate:
        g_val = (layer.lower_bound * torch.sigmoid(
            layer.A_log.float().exp().view(1, 1, layer.num_heads, 1)
            * (g1.float() + layer.dt_bias.float().view(1, 1, layer.num_heads, layer.head_dim))
        )).to(q_t.dtype)
    else:
        g_val = ops.fused_kda_gate(
            g1.reshape(n_tok, layer.proj_size), layer.A_log, layer.head_dim, g_bias=layer.dt_bias,
        ).unsqueeze(0)
    out_ns, _ = ops.fused_recurrent_kda(
        q=q_t, k=k_t, v=v_t, g=g_val, beta=beta, initial_state=recurrent_state,
        use_qk_l2norm_in_kernel=True, cu_seqlens=q_loc[:md.num_decodes + 1],
        ssm_state_indices=state_idx,
    )
    return out_ns


def _init_key_decay_projections(layer, cfg, prefix, ops):
    if layer.full_gate:
        layer.in_proj_qkvgfab = ops.MergedColumnParallelLinear(
            layer.hidden_size, [layer.proj_size] * 5 + [layer.num_heads],
            bias=False, quant_config=layer.quant_config, prefix=f'{prefix}.in_proj_qkvgfab',
        )
        layer.conv1d = ops.ColumnParallelLinear(
            input_size=layer.conv_size, output_size=3 * layer.proj_size,
            bias=False, params_dtype=torch.float32, prefix=f'{prefix}.conv1d',
        )
        layer.conv1d.weight.data = layer.conv1d.weight.data.unsqueeze(1)
        layer.conv1d.weight.weight_loader = _make_conv1d_weight_loader([layer.proj_size] * 3)
        layer.A_log = nn.Parameter(torch.empty(layer.num_heads, dtype=torch.float32))
        ops.set_weight_attrs(layer.A_log, {'weight_loader': _copy_weight_loader})
    else:
        for name, out_dim in (('q_proj', layer.proj_size), ('k_proj', layer.proj_size),
                              ('v_proj', layer.proj_size), ('b_proj', layer.num_heads)):
            setattr(layer, name, ops.ColumnParallelLinear(
                layer.hidden_size, out_dim, bias=False, quant_config=layer.quant_config, prefix=f'{prefix}.{name}',
            ))
        for a_name, b_name in (('f_a_proj', 'f_b_proj'), ('g_a_proj', 'g_b_proj')):
            setattr(layer, a_name, ops.ReplicatedLinear(
                layer.hidden_size, layer.head_dim, bias=False, quant_config=layer.quant_config, prefix=f'{prefix}.{a_name}',
            ))
            setattr(layer, b_name, ops.ColumnParallelLinear(
                layer.head_dim, layer.proj_size, bias=False, quant_config=layer.quant_config, prefix=f'{prefix}.{b_name}',
            ))
        for name in ('q_conv1d', 'k_conv1d', 'v_conv1d'):
            conv = ops.ColumnParallelLinear(
                input_size=layer.conv_size, output_size=layer.proj_size,
                bias=False, params_dtype=torch.float32, prefix=f'{prefix}.{name}',
            )
            conv.weight.data = conv.weight.data.unsqueeze(1)
            setattr(layer, name, conv)
        layer.A_log = nn.Parameter(torch.empty(1, 1, layer.num_heads, 1, dtype=torch.float32))
        ops.set_weight_attrs(layer.A_log, {'weight_loader': _copy_weight_loader})
    layer.dt_bias = nn.Parameter(torch.empty(layer.proj_size, dtype=torch.float32))
    ops.set_weight_attrs(layer.dt_bias, {'weight_loader': _copy_weight_loader})
    layer.o_norm = ops.FusedRMSNormGated(layer.head_dim, eps=cfg['rms_norm_eps'], activation='sigmoid')
    layer.o_proj = ops.RowParallelLinear(
        layer.proj_size, layer.hidden_size, bias=False,
        quant_config=layer.quant_config, prefix=f'{prefix}.o_proj',
    )


@lru_cache(maxsize=1)
def _get_key_decay_cls():
    ops = _kda_vllm_ops()

    class GenericKeyDecayLayer(nn.Module, ops.MambaBase):
        def __init__(self, cfg, spec, vllm_config, prefix):
            super().__init__()
            kda_cfg = cfg['linear_attn_config']
            self.prefix = prefix
            self.hidden_size = cfg['hidden_size']
            self.head_dim = kda_cfg['head_dim']
            self.num_heads = kda_cfg['num_heads']
            self.proj_size = self.head_dim * self.num_heads
            self.conv_size = kda_cfg['short_conv_kernel_size']
            self.full_gate = bool(spec.get('full_gate'))
            self.lower_bound = float(kda_cfg.get('gate_lower_bound', -5.0))
            self.model_config = vllm_config.model_config
            self.cache_config = vllm_config.cache_config
            self.quant_config = vllm_config.quant_config
            _init_key_decay_projections(self, cfg, prefix, ops)
            _register_mamba_layer(self, vllm_config, prefix, 'infergen::key_decay_core')

        @property
        def mamba_type(self):
            return ops.MambaAttentionBackendEnum.GDN_ATTN

        def get_state_dtype(self):
            return ops.MambaStateDtypeCalculator.kda_state_dtype(
                self.model_config.dtype, self.cache_config.mamba_cache_dtype,
            )

        def get_state_shape(self):
            return ops.MambaStateShapeCalculator.kda_state_shape(
                1, self.num_heads, self.head_dim, conv_kernel_size=self.conv_size,
            )

        def _forward_core(self, q_or_qkv, k, v, g1, beta, core_attn_out):
            attn_metadata = _get_forward_context().attn_metadata
            md = attn_metadata.get(self.prefix) if isinstance(attn_metadata, dict) else None
            if md is None:
                core_attn_out.zero_()
                return
            n_tok = md.num_actual_tokens
            if n_tok < core_attn_out.size(1):
                core_attn_out[:, n_tok:].zero_()
            conv_state, recurrent_state = self.kv_cache
            if not ops.is_conv_state_dim_first():
                conv_state = conv_state.transpose(-1, -2)
            q_t, k_t, v_t = _run_key_decay_conv(self, q_or_qkv, k, v, conv_state, md, n_tok, ops)
            out_ns = _run_key_decay_recurrence(
                self, q_t, k_t, v_t, g1[:, :n_tok], beta[:, :n_tok], recurrent_state, md, n_tok, ops,
            )
            core_attn_out[0, :n_tok] = out_ns[0, :n_tok]

        def forward(self, hidden_states, positions=None):
            num_tokens = hidden_states.size(0)
            core_attn_out = torch.empty(
                (1, num_tokens, self.num_heads, self.head_dim),
                dtype=hidden_states.dtype, device=hidden_states.device,
            )
            if self.full_gate:
                mixed, g2_flat, g1_flat, beta_raw = self.in_proj_qkvgfab(hidden_states)[0].split(
                    [3 * self.proj_size, self.proj_size, self.proj_size, self.num_heads], dim=-1,
                )
                g1 = g1_flat.reshape(1, num_tokens, self.num_heads, self.head_dim)
                g2 = g2_flat.reshape(num_tokens, self.num_heads, self.head_dim)
                beta = beta_raw.float().sigmoid().unsqueeze(0)
                empty = hidden_states.new_empty(0)
                torch.ops.infergen.key_decay_core(mixed, empty, empty, g1, beta, core_attn_out, self.prefix)
            else:
                q = self.q_proj(hidden_states)[0]
                k = self.k_proj(hidden_states)[0]
                v = self.v_proj(hidden_states)[0]
                beta = self.b_proj(hidden_states)[0].float().sigmoid().unsqueeze(0)
                g1 = self.f_b_proj(self.f_a_proj(hidden_states)[0])[0].reshape(1, num_tokens, self.num_heads, self.head_dim)
                g2 = self.g_b_proj(self.g_a_proj(hidden_states)[0])[0].reshape(num_tokens, self.num_heads, self.head_dim)
                torch.ops.infergen.key_decay_core(q, k, v, g1, beta, core_attn_out, self.prefix)
            out = self.o_norm(core_attn_out, g2).reshape(num_tokens, self.proj_size)
            return self.o_proj(out)[0]

    return GenericKeyDecayLayer


def _build_generic_key_decay_layer(cfg, spec, vllm_config, prefix):
    return _get_key_decay_cls()(cfg, spec, vllm_config, prefix)

@lru_cache(maxsize=1)
def _linear_vllm_ops():
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.lightning_attn import lightning_attention, linear_decode_forward_triton
    return SimpleNamespace(
        **_common_mamba_vllm_ops(),
        RMSNorm=RMSNorm,
        lightning_attention=lightning_attention,
        linear_decode_forward_triton=linear_decode_forward_triton,
    )


@lru_cache(maxsize=1)
def _get_linear_decay_cls():
    ops = _linear_vllm_ops()

    class GenericLinearDecayLayer(nn.Module, ops.MambaBase):
        def __init__(self, cfg, vllm_config, prefix):
            super().__init__()
            self.prefix = prefix
            self.model_config = vllm_config.model_config
            self.cache_config = vllm_config.cache_config
            self.quant_config = vllm_config.quant_config
            self.BLOCK = cfg.get('block', 256)
            self.hidden_size = cfg['hidden_size']
            self.num_heads = cfg['num_attention_heads']
            self.head_dim = cfg['head_dim']
            self.hidden_inner_size = self.head_dim * self.num_heads
            self.qkv_proj = ops.ColumnParallelLinear(
                self.hidden_size, self.hidden_inner_size * 3,
                bias=False, quant_config=self.quant_config, prefix=f'{prefix}.qkv_proj',
            )
            self.output_gate = ops.ColumnParallelLinear(
                self.hidden_size, self.hidden_inner_size,
                bias=False, quant_config=self.quant_config, prefix=f'{prefix}.output_gate',
            )
            self.out_proj = ops.RowParallelLinear(
                self.hidden_inner_size, self.hidden_size,
                bias=False, quant_config=self.quant_config, prefix=f'{prefix}.out_proj',
            )
            self.norm = ops.RMSNorm(self.hidden_inner_size, eps=cfg['rms_norm_eps'])
            self.slope_rate = self.tp_slope = None
            _register_mamba_layer(self, vllm_config, prefix, 'infergen::linear_decay_core')

        @property
        def mamba_type(self):
            return ops.MambaAttentionBackendEnum.LINEAR

        def get_state_dtype(self):
            return ops.MambaStateDtypeCalculator.linear_attention_state_dtype(
                self.model_config.dtype, self.cache_config.mamba_cache_dtype,
            )

        def get_state_shape(self):
            return ops.MambaStateShapeCalculator.linear_attention_state_shape(
                num_heads=self.num_heads, tp_size=1, head_dim=self.head_dim,
            )

        def _forward_core(self, hidden_states, output, positions):
            attn_metadata = _get_forward_context().attn_metadata
            md = attn_metadata.get(self.prefix) if isinstance(attn_metadata, dict) else None
            n_tok = (md.num_prefill_tokens + md.num_decode_tokens) if md is not None else hidden_states.shape[0]
            qkv, _ = self.qkv_proj(hidden_states[:n_tok])
            qkv = F.silu(qkv.to(torch.float32)).view(qkv.shape[0], self.num_heads, 3 * self.head_dim)
            q, k, v = torch.split(qkv, [self.head_dim] * 3, dim=-1)
            if md is None:
                hidden = torch.empty((q.shape[0], self.hidden_inner_size), device=q.device, dtype=q.dtype)
            else:
                kv_cache, state_idx = self.kv_cache[0], md.state_indices_tensor
                n_prefill, n_dec_tok = getattr(md, 'num_prefills', 0), getattr(md, 'num_decode_tokens', 0)
                for p_i in range(n_prefill):
                    s, e = md.query_start_loc[n_dec_tok + p_i], md.query_start_loc[n_dec_tok + p_i + 1]
                    if md.seq_lens[n_dec_tok + p_i] - (e - s) == 0:
                        kv_cache[state_idx[n_dec_tok + p_i], ...] = 0
                slope = self.tp_slope.to(torch.float32)
                parts = []
                if n_dec_tok > 0 or n_prefill == 0:
                    parts.append(ops.linear_decode_forward_triton(
                        q[:n_dec_tok].unsqueeze(2).contiguous(),
                        k[:n_dec_tok].unsqueeze(2).contiguous(),
                        v[:n_dec_tok].unsqueeze(2).contiguous(),
                        kv_cache, slope, state_idx[:md.num_decodes], 32,
                    ))
                for p_i in range(n_prefill):
                    s, e = md.query_start_loc[n_dec_tok + p_i], md.query_start_loc[n_dec_tok + p_i + 1]
                    sl_id = state_idx[n_dec_tok + p_i]
                    qs = q[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                    ks = k[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                    vs = v[s:e].transpose(0, 1).unsqueeze(0).contiguous()
                    hist = kv_cache[sl_id].reshape(1, self.num_heads, self.head_dim, self.head_dim).contiguous()
                    out_sl, hist = ops.lightning_attention(qs, ks, vs, slope, block_size=self.BLOCK, kv_history=hist)
                    kv_cache[sl_id].copy_(hist[:, :, -1, :, :].reshape(self.num_heads, self.head_dim, self.head_dim))
                    parts.append(out_sl.squeeze(0).transpose(0, 1).reshape(e - s, self.hidden_inner_size).contiguous())
                hidden = parts[0] if len(parts) == 1 else (torch.cat(parts, dim=0) if parts else torch.empty((0, self.hidden_inner_size), device=q.device, dtype=q.dtype))
            hidden = self.norm(hidden.to(hidden_states.dtype))
            gate, _ = self.output_gate(hidden_states[:n_tok])
            hidden = (F.sigmoid(gate) * hidden).to(hidden_states.dtype)
            output[:n_tok], _ = self.out_proj(hidden)

        def forward(self, hidden_states, positions=None):
            output = torch.empty_like(hidden_states)
            pos = positions if positions is not None else torch.arange(hidden_states.shape[0], device=hidden_states.device)
            torch.ops.infergen.linear_decay_core(hidden_states, output, pos, self.prefix)
            return output

    return GenericLinearDecayLayer


def _build_generic_linear_decay_layer(cfg, spec, vllm_config, prefix):
    return _get_linear_decay_cls()(cfg, vllm_config, prefix)
