"""Unified vLLM attend and BlockAttention."""
from types import SimpleNamespace

import torch
from torch import nn

from infergen.backends.vllm.triton_attn import (
    _HAS_VLLM_TRITON,
    _PDL_OFF,
    _PDL_ON,
    _block_sparse_attn_gqa_kernel,
    _block_sparse_attn_head_kernel,
    _triton as _vllm_triton,
    _vllm_device_props,
    _vllm_num_stages,
    launch_splitk_reduce,
)


def attend(query, key, value, visible, *, block_size, positions, scale):
    b, h, q, d = query.shape
    kv, k = key.shape[1:3]
    num_blocks = (k + block_size - 1) // block_size
    if (block_size <= 0 or h % kv or key.shape != value.shape
            or key.shape[0] != b or key.shape[-1] != d
            or visible.shape != (b, kv, q, num_blocks)
            or visible.dtype != torch.bool or positions.shape != (b, q)):
        raise ValueError('inconsistent block attention geometry')
    if b == 0 or q == 0:
        return torch.empty_like(query)
    if (_HAS_VLLM_TRITON and query.is_cuda
            and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and key.dtype == query.dtype and value.dtype == query.dtype
            and d <= 256):
        output = torch.empty_like(query)
        gqa_group = h // kv
        use_fp32_dot = (query.dtype == torch.float32)
        block_d = max(16, _vllm_triton.next_power_of_2(d))
        block_n = min(32 if use_fp32_dot else 64, max(16, _vllm_triton.next_power_of_2(block_size)))
        sm_count, smem_optin, use_pdl = _vllm_device_props(query.device)
        pdl_kw = _PDL_ON if use_pdl else _PDL_OFF
        n_stages = _vllm_num_stages(smem_optin, 2 * block_n * block_d * query.element_size(), 3, use_fp32_dot)
        vis_u8 = visible.view(torch.uint8)
        in_strides = (
            query.stride(0), query.stride(1), query.stride(2), query.stride(3),
            key.stride(0), key.stride(1), key.stride(2), key.stride(3),
            value.stride(0), value.stride(1), value.stride(2), value.stride(3),
            vis_u8.stride(0), vis_u8.stride(1), vis_u8.stride(2), vis_u8.stride(3),
            positions.stride(0), positions.stride(1),
        )
        out_strides = (output.stride(0), output.stride(1), output.stride(2), output.stride(3))
        common_kw = dict(
            GQA_GROUP=gqa_group, BLOCK_N=block_n, D=d, BLOCK_D=block_d,
            USE_FP32_DOT=use_fp32_dot, LAUNCH_PDL=use_pdl, num_warps=4, num_stages=n_stages, **pdl_kw,
        )
        if 1 < gqa_group <= 16:
            block_g = max(16, _vllm_triton.next_power_of_2(gqa_group))
            base_ctas = b * kv
            num_splits = (min((sm_count + base_ctas - 1) // base_ctas, num_blocks // 4, 16)
                          if (q == 1 and base_ctas < sm_count and num_blocks >= 32) else 1)
            split_k = num_splits > 1
            if split_k:
                mid_acc = torch.empty((b, h, num_splits, d), dtype=torch.float32, device=query.device)
                mid_lse = torch.empty((b, h, num_splits), dtype=torch.float32, device=query.device)
                mid_strides = (mid_acc.stride(0), mid_acc.stride(1), mid_acc.stride(2), mid_acc.stride(3),
                               mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2))
            else:
                mid_acc = mid_lse = output
                mid_strides = (0, 0, 0, 0, 0, 0, 0)
            _block_sparse_attn_gqa_kernel[(base_ctas, num_splits if split_k else q)](
                query, key, value, vis_u8, positions, mid_acc, mid_lse, output,
                *in_strides, *mid_strides, *out_strides,
                float(scale), int(k), int(num_blocks), int(block_size), int(kv), int(num_splits),
                BLOCK_G=block_g, SPLIT_K=split_k, **common_kw,
            )
            if split_k:
                launch_splitk_reduce(
                    mid_acc, mid_lse, output, batch=b, heads=h, num_splits=num_splits,
                    dim=d, block_d=block_d, use_fp32_dot=use_fp32_dot, use_pdl=use_pdl, pdl_kw=pdl_kw,
                    so_h=output.stride(1), so_b=output.stride(0), so_d=output.stride(3),
                )
        else:
            _block_sparse_attn_head_kernel[(b * h, q)](
                query, key, value, vis_u8, positions, output,
                *in_strides, *out_strides,
                float(scale), int(k), int(num_blocks), int(block_size), int(h),
                **common_kw,
            )
        return output
    slots = torch.arange(k, device=query.device)
    keep = visible[..., slots // block_size] & (slots <= positions[:, None, :, None])
    groups = query.shape[1] // key.shape[1]
    k_exp = key if groups == 1 else key.repeat_interleave(groups, 1)
    v_exp = value if groups == 1 else value.repeat_interleave(groups, 1)
    keep_exp = keep if groups == 1 else keep.repeat_interleave(groups, 1)
    logits = (query @ k_exp.transpose(-1, -2)) * scale
    logits = logits.masked_fill(~keep_exp, float('-inf'))
    empty = ~keep_exp.any(-1, keepdim=True)
    probabilities = logits.masked_fill(empty, 0).softmax(-1, dtype=torch.float32).to(query.dtype)
    return probabilities.masked_fill(empty, 0) @ v_exp

def BlockAttention(spec, vllm_config, prefix):
    if spec['kind'] != 'block_sparse_attention':
        raise ValueError('block acceleration requires a certified block visibility kind')
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

    class RuntimeBlockAttention(nn.Module, AttentionLayerBase):
        supports_dcp = False

        def __init__(self, spec, vllm_config, prefix):
            super().__init__()
            from vllm.distributed import get_tensor_model_parallel_world_size
            from infergen.acceleration.specs import NormMath
            if get_tensor_model_parallel_world_size() != 1:
                raise ValueError('block visibility packing currently requires tensor_parallel_size=1')
            c = spec['config']
            self.spec, self.c, self.layer_name = spec, c, prefix
            self.h, self.kv, self.d = c['num_attention_heads'], c['num_key_value_heads'], c['head_dim']
            self.idx_d, self.idx_h = c['index_head_dim'], c['index_n_heads']
            if self.h % self.idx_h:
                raise ValueError('block index heads must divide query heads')
            width = c['hidden_size']
            biases = spec.get('biases', [])
            self.q_proj = nn.Linear(width, self.h * self.d, bias='q_proj' in biases)
            self.k_proj = nn.Linear(width, self.kv * self.d, bias='k_proj' in biases)
            self.v_proj = nn.Linear(width, self.kv * self.d, bias='v_proj' in biases)
            self.o_proj = nn.Linear(self.h * self.d, width, bias='o_proj' in biases)
            def norm(dim):
                source = nn.Module()
                source.weight = nn.Parameter(torch.zeros(dim))
                source.eps = c['rms_norm_eps']
                return NormMath(source, True)
            self.q_norm, self.k_norm = norm(self.d), norm(self.d)
            self.indexer = nn.Module()
            self.indexer.q_proj = nn.Linear(width, self.idx_h * self.idx_d, bias=False)
            self.indexer.k_proj = nn.Linear(width, self.idx_d, bias=False)
            self.indexer.q_norm, self.indexer.k_norm = norm(self.idx_d), norm(self.idx_d)
            self.cache_dim = max(32, self.d, self.idx_d)
            self.block_rows = vllm_config.cache_config.block_size
            self.impl = SimpleNamespace(num_heads=self.h, head_size=self.cache_dim)
            self.kv_cache = torch.empty(0)
            context = vllm_config.compilation_config.static_forward_context
            if prefix in context:
                raise ValueError(f'duplicate block region {prefix}')
            context[prefix] = self

        def get_attn_backend(self):
            from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
            return TritonAttentionBackend

        def get_kv_cache_spec(self, vllm_config):
            from vllm.v1.kv_cache_interface import FullAttentionSpec
            return FullAttentionSpec(block_size=self.block_rows, num_kv_heads=self.kv + 1,
                                     head_size=self.cache_dim, dtype=vllm_config.model_config.dtype)

        def _rope_cos_sin(self, positions, dtype):
            rp = self.c.get('rope_parameters', {})
            if rp.get('rope_type', 'default') != 'default':
                raise ValueError(f"BlockAttention does not support rope_type={rp.get('rope_type')!r}")
            rd = self.spec['rotary_dim']
            inv = getattr(self, '_rope_inv', None)
            if inv is None or inv.device != positions.device:
                inv = 1.0 / rp['rope_theta'] ** (
                    torch.arange(0, rd, 2, device=positions.device).float() / rd)
                self._rope_inv = inv
            angles = positions.float()[:, None] * inv
            angles = torch.cat((angles, angles), -1) if self.spec.get('rope_neox', True) else angles.repeat_interleave(2, -1)
            return angles.cos().to(dtype)[:, None], angles.sin().to(dtype)[:, None]

        def _apply_rope(self, x, cos, sin):
            rd = min(self.spec['rotary_dim'], x.shape[-1])
            c, s = cos[..., :rd], sin[..., :rd]
            part, rest = x[..., :rd], x[..., rd:]
            if self.spec.get('rope_neox', True):
                half = torch.cat((-part[..., rd // 2:], part[..., :rd // 2]), -1)
            else:
                half = torch.stack((-part[..., 1::2], part[..., 0::2]), -1).flatten(-2)
            return torch.cat((part * c + half * s, rest), -1)

        def forward(self, x, positions):
            from vllm.forward_context import get_forward_context
            flat = x.reshape(-1, x.shape[-1])
            metadata = get_forward_context().attn_metadata
            if metadata is None:
                return torch.zeros_like(x)
            md = metadata[self.layer_name]
            n = md.num_actual_tokens
            flat, positions = flat[:n], positions[:n]
            cos, sin = self._rope_cos_sin(positions, flat.dtype)
            query = self._apply_rope(self.q_norm(self.q_proj(flat).view(n, self.h, self.d)), cos, sin)
            key = self._apply_rope(self.k_norm(self.k_proj(flat).view(n, self.kv, self.d)), cos, sin)
            value = self.v_proj(flat).view(n, self.kv, self.d)
            iq = self._apply_rope(self.indexer.q_norm(self.indexer.q_proj(flat).view(n, self.idx_h, self.idx_d)), cos, sin)
            ik = self._apply_rope(self.indexer.k_norm(self.indexer.k_proj(flat).view(n, 1, self.idx_d)), cos, sin)
            slots = md.slot_mapping[:n]
            active = slots >= 0
            pages, offsets = slots[active] // self.block_rows, slots[active] % self.block_rows
            keys, values = self.kv_cache.split(self.cache_dim, -1)
            keys[pages, :self.kv, offsets, :self.d] = key[active]
            values[pages, :self.kv, offsets, :self.d] = value[active]
            keys[pages, self.kv:, offsets, :self.idx_d] = ik[active]
            result = torch.empty_like(query)
            starts, lengths = md.query_start_loc.tolist(), md.seq_lens.tolist()
            for request, length in enumerate(lengths):
                first, last = starts[request:request + 2]
                if first == last:
                    continue
                logical = torch.arange(length, device=x.device)
                page = md.block_table[request, logical // self.block_rows].long()
                offset = logical % self.block_rows
                k = keys[page, :self.kv, offset, :self.d].transpose(0, 1)[None]
                v = values[page, :self.kv, offset, :self.d].transpose(0, 1)[None]
                index_key = keys[page, self.kv, offset, :self.idx_d]
                index_query = iq[first:last].transpose(0, 1)
                pos = positions[first:last]
                scores = (index_query.float() @ index_key.float().t()).masked_fill(logical > pos[:, None], float('-inf'))
                size = self.c['index_block_size']
                blocks = (length + size - 1) // size
                scores = torch.nn.functional.pad(scores, (0, blocks * size - length), value=float('-inf'))
                scores = scores.view(self.idx_h, last - first, blocks, size).amax(-1)
                local = self.c['index_local_blocks']
                if local:
                    indices = (pos[:, None] // size - torch.arange(local, device=x.device)).clamp_min(0)
                    scores.scatter_(-1, indices[None].expand(self.idx_h, -1, -1), float('inf'))
                top_scores, selected = scores.topk(min(self.c['index_topk_blocks'], blocks), -1)
                selected = selected.masked_fill(top_scores == float('-inf'), blocks)
                visible = torch.zeros(self.idx_h, last - first, blocks + 1, dtype=torch.bool, device=x.device)
                visible.scatter_(-1, selected, True)
                q = query[first:last].transpose(0, 1)[None]
                if self.idx_h != self.kv:
                    visible = visible.repeat_interleave(self.h // self.idx_h, 0)
                    k, v = (tensor.repeat_interleave(self.h // self.kv, 1) for tensor in (k, v))
                scale = float(self.spec.get('scale') or (self.d ** -0.5))
                y = attend(q, k, v, visible[None, ..., :blocks], block_size=size,
                           positions=pos[None], scale=scale)
                result[first:last] = y[0].transpose(0, 1)
            output = self.o_proj(result.flatten(1))
            if n != x.numel() // x.shape[-1]:
                output = torch.nn.functional.pad(output, (0, 0, 0, x.numel() // x.shape[-1] - n))
            return output.reshape_as(x)

    return RuntimeBlockAttention(spec, vllm_config, prefix)


