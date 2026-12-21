"""Gated short-conv dispatch/custom ops and HistoryAttention."""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from infergen.backends.vllm.history_ops import (
    HistoryProjection,
    _get_history_backends,
    _make_history_cache_config,
    _require_eager_single_rank,
)


@lru_cache(maxsize=1)
def _gated_short_conv_context_fn():
    from vllm.forward_context import get_forward_context
    return get_forward_context


def _gated_short_conv_forward_context():
    return _gated_short_conv_context_fn()()


@lru_cache(maxsize=1)
def _gated_short_conv_ops():
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
        causal_conv1d_fn, causal_conv1d_update,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    return (causal_conv1d_fn, causal_conv1d_update), is_conv_state_dim_first


@lru_cache(maxsize=1)
def _gated_short_conv_ids():
    try:
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID
        return int(PAD_SLOT_ID), int(NULL_BLOCK_ID)
    except Exception:
        return -1, 0


@lru_cache(maxsize=1)
def _gated_short_conv_triton():
    try:
        from infergen.acceleration.recurrence import (
            fused_gated_short_conv_decode,
            fused_gated_short_conv_prefill,
        )
        return fused_gated_short_conv_prefill, fused_gated_short_conv_decode
    except Exception:
        return False


@lru_cache(maxsize=1)
def _ensure_gated_short_conv_op():
    try:
        from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    except Exception:
        def eager_break_during_capture(fn):
            return fn

    @torch.library.custom_op('infergen::gated_short_conv_core', mutates_args=('output',))
    @eager_break_during_capture
    def _gated_short_conv_core(bcx: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
        layer = _gated_short_conv_forward_context().no_compile_layers[layer_name]
        layer._run_conv_core(bcx, output)

    @_gated_short_conv_core.register_fake
    def _gated_short_conv_core_fake(bcx: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
        return None


def _split_bcx(bcx, gate_order, *, dim=-1):
    parts = bcx.chunk(3, dim=dim)
    return parts[gate_order[0]], parts[gate_order[1]], parts[gate_order[2]]


class _GatedShortConvMath(nn.Module):
    def __init__(self, in_weight, in_bias, conv_weight, conv_bias, out_weight, out_bias, gate_order):
        super().__init__()
        self.in_weight = in_weight
        self.in_bias = in_bias
        self.conv_weight = conv_weight
        self.conv_bias = conv_bias
        self.out_weight = out_weight
        self.out_bias = out_bias
        self.gate_order = tuple(gate_order)

    def forward(self, x, positions):
        unbatched = x.ndim == 2
        if unbatched:
            x = x.unsqueeze(0)
        bcx = F.linear(x, self.in_weight, self.in_bias)
        b_t, c_t, x_t = _split_bcx(bcx.transpose(-1, -2), self.gate_order, dim=-2)
        bx = b_t * x_t
        w = self.conv_weight
        if w.ndim == 2:
            w = w.unsqueeze(1)
        elif w.ndim == 3 and w.shape[1] != 1:
            w = w.reshape(w.shape[0], 1, -1)
        k = w.shape[-1]
        y = F.conv1d(bx, w, self.conv_bias, padding=k - 1, groups=w.shape[0])[..., :bx.shape[-1]]
        out = F.linear((c_t * y).transpose(-1, -2), self.out_weight, self.out_bias)
        return out.squeeze(0) if unbatched else out


def _conv_run_decode_slice(bcx_d, out_d, conv_weights, conv_bias, conv_state, attn_metadata,
                           gate_order, can_fused, fused_decode, null_block_id, causal_conv1d_update):
    if can_fused and attn_metadata.num_accepted_tokens is None:
        fused_decode(
            bcx_d, conv_weights, conv_bias, conv_state,
            attn_metadata.state_indices_tensor_d, out_d, gate_order, null_block_id=null_block_id,
        )
        return True
    b_d, c_d, x_d = _split_bcx(bcx_d, gate_order)
    bx_d = (b_d * x_d).contiguous()
    extra = (dict(num_accepted_tokens=attn_metadata.num_accepted_tokens,
                  query_start_loc=attn_metadata.query_start_loc_d,
                  max_query_len=attn_metadata.state_indices_tensor_d.size(-1))
             if attn_metadata.num_accepted_tokens is not None else {})
    causal_conv1d_update(
        bx_d, conv_state, conv_weights, conv_bias, activation=None,
        conv_state_indices=attn_metadata.state_indices_tensor_d, out=out_d, **extra,
    )
    out_d.mul_(c_d)
    return False


def _conv_run_prefill_slice(bcx_p, out_p, conv_weights, conv_bias, conv_state, attn_metadata,
                            gate_order, can_fused, fused_prefill, null_block_id, causal_conv1d_fn):
    if can_fused:
        fused_prefill(
            bcx_p, conv_weights, conv_bias, conv_state,
            attn_metadata.query_start_loc_p, attn_metadata.state_indices_tensor_p,
            attn_metadata.has_initial_states_p, out_p, gate_order, null_block_id=null_block_id,
        )
        return True
    b_p, c_p, x_p = _split_bcx(bcx_p, gate_order)
    bx_p = (b_p * x_p).contiguous()
    res = causal_conv1d_fn(
        bx_p.transpose(0, 1), conv_weights, conv_bias, activation=None,
        conv_states=conv_state, has_initial_state=attn_metadata.has_initial_states_p,
        cache_indices=attn_metadata.state_indices_tensor_p, metadata=attn_metadata,
        query_start_loc=attn_metadata.query_start_loc_p,
    ).transpose(0, 1)[:bcx_p.shape[0]]
    torch.mul(c_p, res, out=out_p)
    return False


def _run_gated_short_conv_core(layer, bcx, output):
    from infergen.acceleration.recurrence import _check_finite_output
    fc = _gated_short_conv_forward_context()
    attn_metadata_raw = fc.attn_metadata
    attn_metadata = attn_metadata_raw.get(layer.prefix) if isinstance(attn_metadata_raw, dict) else None
    if attn_metadata is None or not layer.kv_cache or layer.kv_cache[0].numel() == 0:
        b_t, c_t, x_t = _split_bcx(bcx, layer.gate_order)
        output.copy_(c_t * (b_t * x_t))
        return
    (causal_conv1d_fn, causal_conv1d_update), is_dim_first = _gated_short_conv_ops()
    conv_state = layer.kv_cache[0] if is_dim_first() else layer.kv_cache[0].transpose(-1, -2)
    conv_weights, conv_bias = layer.conv.weight, layer.conv.bias
    num_prefills = attn_metadata.num_prefills
    num_decodes = attn_metadata.num_decode_tokens
    num_prefill_tokens = attn_metadata.num_prefill_tokens
    has_prefill, has_decode = num_prefills > 0, num_decodes > 0
    if not bcx.is_cuda:
        b_t, c_t, x_t = _split_bcx(bcx, layer.gate_order)
        bx = (b_t * x_t).contiguous()
        hist = layer.conv_width - 1
        if has_decode:
            d_slots = attn_metadata.state_indices_tensor_d.tolist()
            for i in range(num_decodes):
                slot = int(d_slots[i])
                prev = conv_state[slot] if slot >= 0 else bx.new_zeros((conv_weights.shape[0], hist))
                window = torch.cat((prev, bx[i:i + 1].T), dim=-1)
                if slot >= 0 and hist > 0:
                    conv_state[slot].copy_(window[:, -hist:])
                y = (window * conv_weights).sum(dim=-1)
                if conv_bias is not None:
                    y = y + conv_bias
                output[i] = c_t[i] * y
        if has_prefill:
            start = num_decodes if has_decode else 0
            qsl = attn_metadata.query_start_loc_p.tolist()
            p_slots = attn_metadata.state_indices_tensor_p.tolist()
            p_init = attn_metadata.has_initial_states_p.tolist() if attn_metadata.has_initial_states_p is not None else [False] * num_prefills
            for r in range(num_prefills):
                q0, q1 = int(qsl[r]), int(qsl[r + 1])
                if q1 <= q0:
                    continue
                seg = bx[start + q0:start + q1].T
                slot = int(p_slots[r])
                prev = conv_state[slot] if (p_init[r] and slot >= 0) else seg.new_zeros((seg.shape[0], hist))
                window = torch.cat((prev, seg), dim=-1)
                if slot >= 0 and hist > 0:
                    conv_state[slot].copy_(window[:, -hist:])
                y = F.conv1d(window.unsqueeze(0), conv_weights.unsqueeze(1), conv_bias, groups=conv_weights.shape[0]).squeeze(0).T
                output[start + q0:start + q1] = c_t[start + q0:start + q1] * y
        total = (num_decodes if has_decode else 0) + (num_prefill_tokens if has_prefill else 0)
        if total < output.shape[0]:
            output[total:].zero_()
        _check_finite_output(output[:total])
        return

    fused_ops = _gated_short_conv_triton()
    can_fused = bool(fused_ops) and layer.conv_width in (2, 3, 4, 5) and bcx.stride(-1) == 1 and output.stride(-1) == 1
    fused_prefill, fused_decode = fused_ops if can_fused else (None, None)
    null_block_id = _gated_short_conv_ids()[1] if can_fused else 0

    checked_decode = True
    if has_decode:
        bcx_d = bcx if (not has_prefill and num_decodes == bcx.shape[0]) else bcx[:num_decodes]
        out_d = output if (not has_prefill and num_decodes == output.shape[0]) else output[:num_decodes]
        checked_decode = _conv_run_decode_slice(
            bcx_d, out_d, conv_weights, conv_bias, conv_state, attn_metadata,
            layer.gate_order, can_fused, fused_decode, null_block_id, causal_conv1d_update,
        )
    checked_prefill = True
    if has_prefill:
        start = num_decodes if has_decode else 0
        end = start + num_prefill_tokens
        bcx_p = bcx if (start == 0 and end == bcx.shape[0]) else bcx[start:end]
        out_p = output if (start == 0 and end == output.shape[0]) else output[start:end]
        checked_prefill = _conv_run_prefill_slice(
            bcx_p, out_p, conv_weights, conv_bias, conv_state, attn_metadata,
            layer.gate_order, can_fused, fused_prefill, null_block_id, causal_conv1d_fn,
        )
    total = (num_decodes if has_decode else 0) + (num_prefill_tokens if has_prefill else 0)
    if total < output.shape[0]:
        output[total:].zero_()
    if not (checked_decode and checked_prefill):
        _check_finite_output(output[:total])


@lru_cache(maxsize=1)
def _get_gated_short_conv_cls():
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear,
    )
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.model_executor.layers.mamba.mamba_utils import (
        MambaStateDtypeCalculator, MambaStateShapeCalculator,
    )
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

    class GatedShortConv(nn.Module, MambaBase):
        def __init__(self, spec, vllm_config, prefix):
            super().__init__()
            dim, width = int(spec['width']), int(spec['conv_width'])
            self.conv_dim, self.conv_width = dim, width
            self.gate_order = tuple(spec['gate_order'])
            self.prefix = prefix
            self.model_config = vllm_config.model_config
            self.cache_config = vllm_config.cache_config
            self.num_spec = getattr(vllm_config, 'num_speculative_tokens', 0) or 0
            self.in_proj = MergedColumnParallelLinear(
                input_size=dim, output_sizes=[dim, dim, dim], bias=bool(spec.get('in_bias')),
                quant_config=vllm_config.quant_config, prefix=f'{prefix}.in_proj',
            )
            self.conv = ColumnParallelLinear(
                input_size=width, output_size=dim, bias=bool(spec.get('conv_bias')), prefix=f'{prefix}.conv',
            )
            self.out_proj = RowParallelLinear(
                input_size=dim, output_size=dim, bias=bool(spec.get('out_bias')),
                quant_config=vllm_config.quant_config, prefix=f'{prefix}.out_proj',
            )
            self.kv_cache = (torch.tensor([]),)
            compilation_config = vllm_config.compilation_config
            if prefix in compilation_config.static_forward_context:
                raise ValueError(f'duplicate gated short-conv layer: {prefix}')
            compilation_config.static_forward_context[prefix] = self
            splitting = getattr(compilation_config, 'splitting_ops', None)
            if isinstance(splitting, list) and splitting and 'infergen::gated_short_conv_core' not in splitting:
                splitting.append('infergen::gated_short_conv_core')

        def _run_conv_core(self, bcx, output):
            _run_gated_short_conv_core(self, bcx, output)

        def forward(self, hidden_states, positions):
            shape = hidden_states.shape
            flat = hidden_states.reshape(-1, shape[-1])
            bcx, _ = self.in_proj(flat)
            gated = torch.empty((flat.shape[0], self.conv.weight.shape[0]), dtype=bcx.dtype, device=bcx.device)
            torch.ops.infergen.gated_short_conv_core(bcx, gated, self.prefix)
            out, _ = self.out_proj(gated)
            return out.reshape(shape)

        def get_state_dtype(self):
            return MambaStateDtypeCalculator.short_conv_state_dtype(
                self.model_config.dtype, self.cache_config.mamba_cache_dtype,
            )

        def get_state_shape(self):
            return MambaStateShapeCalculator.short_conv_state_shape(
                tp_world_size=get_tensor_model_parallel_world_size(),
                intermediate_size=self.conv_dim, conv_kernel=self.conv_width, num_spec=self.num_spec,
            )

        @property
        def mamba_type(self):
            return MambaAttentionBackendEnum.SHORT_CONV

    return GatedShortConv


def _make_gated_short_conv(spec, vllm_config, prefix):
    _ensure_gated_short_conv_op()
    return _get_gated_short_conv_cls()(spec, vllm_config, prefix)

class HistoryAttention(nn.Module):
    def __init__(self, spec, vllm_config, prefix):
        super().__init__()
        from vllm.model_executor.layers.attention import Attention
        from vllm.model_executor.layers.rotary_embedding import get_rope
        _require_eager_single_rank(
            vllm_config,
            'history attention requires TP=DP=DCP=1, eager execution, unquantized KV pages, and no speculative decoding',
        )
        self.projection = HistoryProjection(spec)
        self.dim, self.heads = spec['head_dim'], spec['heads']
        self.rope = None if spec['no_rope'] else get_rope(
            self.dim, max_position=spec['max_position'], is_neox_style=bool(spec.get('rope_neox', True)),
            rope_parameters={'rope_type': 'default', **spec.get('rope_parameters', {}),
                             'rope_theta': spec['rope_theta'],
                             'partial_rotary_factor': spec['rotary_dim'] / self.dim})
        window = spec.get('sliding_window')
        retained = max(window, spec['history_projection']['history_rows'] + 1) if window else None
        self.attn = Attention(self.heads, self.projection.pages.storage_dim, spec['scale'],
                              num_kv_heads=spec['kv_heads'], cache_config=_make_history_cache_config(vllm_config),
                              per_layer_sliding_window=retained,
                              attn_backend=_get_history_backends()['HistoryAttentionBackend'], prefix=prefix + '.attn')
        self.attn.history_math = self.projection.math
        self.attn.history_pages = self.projection.pages

    def weight_bindings(self):
        return {name: ('projection.math.' + name, None)
                for name in self.projection.math.description['weights']}

    def forward(self, x, positions):
        from vllm.forward_context import get_forward_context
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        context = get_forward_context()
        metadata = context.attn_metadata
        metadata = metadata.get(self.attn.layer_name) if metadata is not None else None
        q, k, v = self.projection(flat, positions, self.attn.kv_cache, metadata)
        if self.rope is not None:
            qi, ki = self.rope(positions, q[..., :self.dim].contiguous().flatten(1),
                              k[..., :self.dim].contiguous().flatten(1))
            q[..., :self.dim] = qi.view(-1, self.heads, self.dim)
            k[..., :self.dim] = ki.view(-1, self.projection.pages.kv_heads, self.dim)
        result = self.attn(q.flatten(1), k.flatten(1), v.flatten(1))
        result = result.view(-1, self.heads, self.projection.pages.storage_dim)[..., :self.dim]
        return self.projection.math.o_proj(result.reshape(flat.shape[0], -1)).reshape(shape)

