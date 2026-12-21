"""ShortConvProjection, HistoryPageState, HistoryProjection, and CausalShortConv."""
import copy
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.specs import (
    HistoryAttentionMath,
    ShortConvMath as _ShortConv,
)
from infergen.backends.vllm.triton_attn import (
    _HAS_VLLM_TRITON,
    _PDL_OFF,
    _PDL_ON,
    _check_history_pages_kernel,
    _history_paged_decode_gqa_kernel,
    _history_paged_decode_head_kernel,
    _triton as _vllm_triton,
    _vllm_device_props,
    _vllm_num_stages,
    launch_splitk_reduce,
)


def _assert_cond(cond: torch.Tensor, msg: str) -> None:
    if cond.is_cuda:
        torch._assert_async(cond, msg)
    elif not bool(cond):
        raise ValueError(msg)


def _require_eager_single_rank(vllm_config, msg: str) -> None:
    parallel = vllm_config.parallel_config
    if (parallel.tensor_parallel_size != 1 or parallel.data_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or not vllm_config.model_config.enforce_eager
            or vllm_config.compilation_config.mode != 0
            or vllm_config.speculative_config is not None
            or vllm_config.cache_config.cache_dtype != 'auto'
            or vllm_config.quant_config is not None):
        raise ValueError(msg)


def _make_history_cache_config(vllm_config):
    cache = copy.copy(vllm_config.cache_config)
    cache.sliding_window = None
    return cache


class ShortConvProjection(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.math = _ShortConv(nn.Conv1d(spec['width'], spec['width'], spec['conv_kernel'],
                                       groups=spec['width'], padding=spec['conv_kernel'] - 1,
                                       bias=spec['conv_bias']))
        self.pages = HistoryPageState(dict(head_dim=0, kv_heads=1, raw_key_width=spec['width'],
                                          raw_value_width=0, history_rows=spec['conv_kernel'] - 1))

    def project(self, x, positions, cache, metadata):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        output = torch.zeros_like(flat)
        if metadata is not None:
            slots = getattr(metadata, 'slot_mapping', None)
            current = (slots, flat, flat[:, :0]) if slots is not None else None
            starts, lengths = metadata.query_start_loc.tolist(), metadata.seq_lens.tolist()
            count = self.pages.description['history_rows']
            dev = flat.device
            decode_reqs = []
            prefill_reqs = []
            for request, length in enumerate(lengths):
                begin, end = starts[request:request + 2]
                if begin == end:
                    continue
                prefix = length - end + begin
                if prefix < 0:
                    raise ValueError('short convolution requires consecutive absolute request positions')
                if end - begin == 1:
                    decode_reqs.append((request, begin, prefix))
                else:
                    prefill_reqs.append((request, begin, end, length, prefix))
            if decode_reqs:
                D = len(decode_reqs)
                d_req_ids = [r[0] for r in decode_reqs]
                d_begins = [r[1] for r in decode_reqs]
                d_prefixes = [r[2] for r in decode_reqs]
                d_begins_t = torch.tensor(d_begins, dtype=torch.long, device=dev)
                d_prefix_t = torch.tensor(d_prefixes, dtype=positions.dtype, device=dev)
                _assert_cond(
                    (positions.index_select(0, d_begins_t) == d_prefix_t).all(),
                    'short convolution requires consecutive absolute request positions',
                )
                if count > 0 and any(p > 0 for p in d_prefixes):
                    offsets = torch.arange(-count, 0, dtype=torch.long, device=dev)
                    pos_2d = d_prefix_t.to(torch.long).unsqueeze(1) + offsets.unsqueeze(0)
                    valid = pos_2d >= 0
                    pos_safe = pos_2d.clamp_min(0)
                    physical, rows = self.pages._read_batched_pages(cache, metadata.block_table, d_req_ids, pos_2d, valid, pos_safe)
                    prev_batch = torch.where(valid.unsqueeze(-1), rows[:, :, 0, :self.pages.raw_key], 0)
                    if current is not None and current[0].numel():
                        cur_slots, raw_key, _ = current
                        block_rows = cache.shape[2]
                        phys_slots = physical * block_rows + (pos_safe % block_rows)
                        matches = (valid.unsqueeze(-1)
                                   & (phys_slots.unsqueeze(-1) == cur_slots.view(1, 1, -1))
                                   & (cur_slots.view(1, 1, -1) >= 0))
                        idx = matches.int().argmax(dim=-1)
                        prev_batch = torch.where(matches.any(dim=-1).unsqueeze(-1), raw_key[idx], prev_batch)
                else:
                    prev_batch = flat.new_zeros((D, count, shape[-1]))
                out_dec = self.math(flat.index_select(0, d_begins_t).unsqueeze(1), prev_batch).squeeze(1)
                output.index_copy_(0, d_begins_t, out_dec)
            for request, begin, end, length, prefix in prefill_reqs:
                expected = torch.arange(prefix, length, device=positions.device)
                _assert_cond((positions[begin:end] == expected).all(),
                             'short convolution requires consecutive absolute request positions')
                previous, _ = self.pages.predecessors(cache, metadata.block_table[request], prefix, current)
                previous = F.pad(previous.transpose(1, 2), (count - previous.shape[1], 0)).transpose(1, 2)
                output[begin:end] = self.math(flat[None, begin:end], previous).squeeze(0)
        key = F.pad(flat, (0, self.pages.storage_dim - flat.shape[-1]))
        return output.reshape(shape), key

class HistoryPageState:
    def __init__(self, description):
        self.description = description
        self.dim, self.kv_heads = description['head_dim'], description['kv_heads']
        self.raw_key = description['raw_key_width'] // self.kv_heads
        self.raw_value = (description['raw_value_width'] + self.kv_heads - 1) // self.kv_heads
        extra_query = description.get('relative', {}).get('width', 0)
        width = self.dim + max(self.raw_key, self.raw_value, extra_query)
        self.storage_dim = ((width + 7) // 8) * 8

    def _validate_cache_layout(self, cache):
        if (cache.ndim != 4 or cache.shape[1] != self.kv_heads
                or cache.shape[-1] != 2 * self.storage_dim):
            raise ValueError('history cache requires [blocks, KV heads, block rows, 2 * storage_dim]')

    def _read_batched_pages(self, cache, block_table, req_ids, pos_2d, valid, pos_safe):
        self._validate_cache_layout(cache)
        block_rows, table_cols = cache.shape[2], block_table.shape[1]
        logical = pos_safe // block_rows
        _assert_cond(((~valid) | ((pos_2d >= 0) & (logical < table_cols))).all(),
                     'history read lies outside the request block table')
        req_t = torch.tensor(req_ids, dtype=torch.long, device=cache.device).unsqueeze(1)
        physical = block_table[req_t, logical.clamp(0, max(table_cols - 1, 0))].long()
        _assert_cond(((~valid) | ((physical > 0) & (physical < cache.shape[0]))).all(),
                     'request history has an unallocated physical page')
        rows = cache[physical.clamp(0, cache.shape[0] - 1), :, pos_safe % block_rows, :]
        return physical, rows

    def read(self, cache, table, positions):
        self._validate_cache_layout(cache)
        block_rows = cache.shape[2]
        if positions.numel() == 0:
            return cache.new_empty(0, self.kv_heads, 2 * self.storage_dim)
        logical = positions // block_rows
        _assert_cond(((positions >= 0) & (logical < table.numel())).all(),
                     'history read lies outside the request block table')
        physical = table[logical.clamp(0, max(table.numel() - 1, 0))].long()
        _assert_cond(((physical > 0) & (physical < cache.shape[0])).all(),
                     'request history has an unallocated physical page')
        return cache[physical.clamp(0, cache.shape[0] - 1), :, positions.clamp_min(0) % block_rows, :]

    def predecessors(self, cache, table, prefix, current=None):
        count = min(prefix, self.description['history_rows'])
        positions = torch.arange(prefix - count, prefix, device=cache.device)
        rows = self.read(cache, table, positions)
        k, v = rows.split(self.storage_dim, -1)
        key = k[..., self.dim:self.dim + self.raw_key].reshape(1, count, self.description['raw_key_width'])
        value = (v[..., self.dim:self.dim + self.raw_value].reshape(1, count, self.kv_heads * self.raw_value)
                 [..., :self.description['raw_value_width']])
        if count and current is not None and current[0].numel():
            slots, raw_key, raw_value = current
            physical = table[positions // cache.shape[2]].long() * cache.shape[2] + positions % cache.shape[2]
            matches = (physical[:, None] == slots[None, :]) & (slots[None, :] >= 0)
            indices = matches.int().argmax(dim=1)
            present = matches.any(dim=1)[None, :, None]
            key = torch.where(present, raw_key[indices][None], key)
            value = torch.where(present, raw_value[indices][None], value)
        return key, value

    def pack(self, q, k, v, raw_key, raw_value, relative):
        q, k, v = (a.squeeze(0).transpose(0, 1) for a in (q, k, v))
        raw_key = raw_key.reshape(-1, self.kv_heads, self.raw_key)
        raw_value = F.pad(raw_value, (0, self.kv_heads * self.raw_value - self.description['raw_value_width']))
        raw_value = raw_value.reshape(-1, self.kv_heads, self.raw_value)
        q = F.pad(q, (0, self.storage_dim - self.dim))
        k = F.pad(torch.cat((k, raw_key), -1), (0, self.storage_dim - self.dim - self.raw_key))
        v = F.pad(torch.cat((v, raw_value), -1), (0, self.storage_dim - self.dim - self.raw_value))
        if relative is not None:
            q[..., self.dim:self.dim + relative.shape[-1]] = relative.squeeze(0)
        return q, k, v

    def _attend_triton_paged(self, math, query, cache, metadata, output, decode_reqs, window):
        self._validate_cache_layout(cache)
        dev, D, block_rows, table_cols = query.device, len(decode_reqs), cache.shape[2], metadata.block_table.shape[1]
        d_req_ids = [r[0] for r in decode_reqs]
        d_begins = [r[1] for r in decode_reqs]
        d_lengths = [r[2] for r in decode_reqs]
        d_firsts = [max(0, l - window) if window else 0 for l in d_lengths]
        first_blks = [f // block_rows for f in d_firsts]
        end_blks = [(l - 1) // block_rows for l in d_lengths]
        if any(f < 0 or e >= table_cols for f, e in zip(d_firsts, end_blks)):
            raise ValueError('history read lies outside the request block table')
        max_req_blks = max(e - f + 1 for f, e in zip(first_blks, end_blks))
        meta_t = torch.tensor(
            [d_req_ids, d_begins, d_firsts, d_lengths, first_blks, end_blks], dtype=torch.int32, device=dev,
        )
        req_t, d_begins_t, firsts_t, lengths_t, first_blks_t, end_blks_t = meta_t.unbind(0)
        sm_count, smem_optin, use_pdl = _vllm_device_props(dev)
        pdl_kw = _PDL_ON if use_pdl else _PDL_OFF
        bt = metadata.block_table
        ok_flag = torch.ones((), dtype=torch.uint8, device=dev)
        _check_history_pages_kernel[(D,)](
            bt, req_t, first_blks_t, end_blks_t, ok_flag,
            bt.stride(0), bt.stride(1), int(cache.shape[0]),
            BLOCK_B=64, LAUNCH_PDL=use_pdl, num_warps=2, **pdl_kw,
        )
        torch._assert_async(ok_flag.view(torch.bool), 'request history has an unallocated physical page')
        heads, gqa_group = query.shape[1], math.groups
        use_fp32_dot = (query.dtype == torch.float32)
        block_d = max(16, _vllm_triton.next_power_of_2(self.dim))
        pages_per_tile = max(1, min(4, (32 if use_fp32_dot else 64) // block_rows))
        block_n = max(16, _vllm_triton.next_power_of_2(pages_per_tile * block_rows))
        n_stages = _vllm_num_stages(smem_optin, 2 * block_n * block_d * query.element_size(), 3, use_fp32_dot)
        common_strides = (
            query.stride(0), query.stride(1), query.stride(2),
            cache.stride(0), cache.stride(1), cache.stride(2), cache.stride(3),
            bt.stride(0), bt.stride(1),
        )
        out_strides = (output.stride(0), output.stride(1), output.stride(2))
        common_kw = dict(
            GQA_GROUP=gqa_group, BLOCK_ROWS=block_rows, PAGES_PER_TILE=pages_per_tile,
            BLOCK_N=block_n, D=self.dim, BLOCK_D=block_d,
            USE_FP32_DOT=use_fp32_dot, LAUNCH_PDL=use_pdl, num_warps=4, num_stages=n_stages, **pdl_kw,
        )
        if 1 < gqa_group <= 16:
            block_g = max(16, _vllm_triton.next_power_of_2(gqa_group))
            base_ctas = D * self.kv_heads
            max_tiles = (max_req_blks + pages_per_tile - 1) // pages_per_tile
            num_splits = min((sm_count + base_ctas - 1) // base_ctas, max_tiles // 2, 16) if (base_ctas < sm_count and max_tiles >= 8) else 1
            split_k = num_splits > 1
            if split_k:
                mid_acc = torch.empty((D, heads, num_splits, self.dim), dtype=torch.float32, device=dev)
                mid_lse = torch.empty((D, heads, num_splits), dtype=torch.float32, device=dev)
                mid_strides = (mid_acc.stride(0), mid_acc.stride(1), mid_acc.stride(2), mid_acc.stride(3),
                               mid_lse.stride(0), mid_lse.stride(1), mid_lse.stride(2))
            else:
                mid_acc = mid_lse = output
                mid_strides = (0, 0, 0, 0, 0, 0, 0)
            _history_paged_decode_gqa_kernel[(base_ctas, num_splits) if split_k else (base_ctas,)](
                query, cache, bt, req_t, d_begins_t, firsts_t, lengths_t, mid_acc, mid_lse, output,
                *common_strides, *mid_strides, *out_strides,
                float(math.scale), int(self.storage_dim), int(cache.shape[0]), int(self.kv_heads), int(num_splits),
                BLOCK_G=block_g, SPLIT_K=split_k, **common_kw,
            )
            if split_k:
                launch_splitk_reduce(
                    mid_acc, mid_lse, output, batch=D, heads=heads, num_splits=num_splits,
                    dim=self.dim, block_d=block_d, use_fp32_dot=use_fp32_dot, use_pdl=use_pdl, pdl_kw=pdl_kw,
                    so_h=output.stride(1), so_b=output.stride(0), so_d=output.stride(2), out_idx=d_begins_t,
                )
        else:
            _history_paged_decode_head_kernel[(D * heads,)](
                query, cache, bt, req_t, d_begins_t, firsts_t, lengths_t, output,
                *common_strides, *out_strides,
                float(math.scale), int(self.storage_dim), int(cache.shape[0]), int(heads),
                **common_kw,
            )

    def _attend_batched_decode(self, math, query, cache, metadata, output, decode_reqs, window, enable_gqa):
        dev, D = query.device, len(decode_reqs)
        d_req_ids = [r[0] for r in decode_reqs]
        d_begins = [r[1] for r in decode_reqs]
        d_firsts = [max(0, r[2] - window) if window else 0 for r in decode_reqs]
        d_klens = [r[2] - f for r, f in zip(decode_reqs, d_firsts)]
        max_klen = max(d_klens)
        firsts_t = torch.tensor(d_firsts, dtype=torch.long, device=dev)
        klens_t = torch.tensor(d_klens, dtype=torch.long, device=dev)
        offsets = torch.arange(max_klen, dtype=torch.long, device=dev)
        pos_2d = firsts_t.unsqueeze(1) + offsets.unsqueeze(0)
        valid = offsets.unsqueeze(0) < klens_t.unsqueeze(1)
        pos_safe = torch.where(valid, pos_2d, 0)
        _, rows = self._read_batched_pages(cache, metadata.block_table, d_req_ids, pos_2d, valid, pos_safe)
        k_raw, v_raw = rows.split(self.storage_dim, -1)
        k_b, v_b = k_raw[..., :self.dim].transpose(1, 2), v_raw[..., :self.dim].transpose(1, 2)
        if len(set(d_klens)) != 1:
            vmask = valid.view(D, 1, max_klen, 1)
            k_b, v_b = torch.where(vmask, k_b, 0), torch.where(vmask, v_b, 0)
            attn_mask = valid.view(D, 1, 1, max_klen)
        else:
            attn_mask = None
        d_begins_t = torch.tensor(d_begins, dtype=torch.long, device=dev)
        q_b = query.index_select(0, d_begins_t)[:, :, :self.dim].unsqueeze(2)
        res = F.scaled_dot_product_attention(
            q_b, k_b, v_b, attn_mask=attn_mask, scale=math.scale,
            dropout_p=0.0, is_causal=False, enable_gqa=enable_gqa,
        ).squeeze(2)
        output[d_begins_t, :, :self.dim] = res

    def attend(self, math, query, cache, metadata, output):
        output.zero_()
        starts, lengths = metadata.query_start_loc.tolist(), metadata.seq_lens.tolist()
        window = self.description['sliding_window']
        enable_gqa = math.groups != 1
        decode_reqs, other_reqs = [], []
        for request, length in enumerate(lengths):
            begin, end = starts[request:request + 2]
            if begin == end:
                continue
            if end - begin == 1 and math.mode != 'kv_short_relative' and length > 0:
                decode_reqs.append((request, begin, length))
            else:
                other_reqs.append((request, begin, end, length))
        use_triton_paged = (
            len(decode_reqs) >= 1 and _HAS_VLLM_TRITON and cache.is_cuda and query.is_cuda and output.is_cuda
            and query.dtype == cache.dtype and output.dtype == query.dtype
            and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and 0 < self.dim <= 256 and 1 <= cache.shape[2] <= 64
        )
        if use_triton_paged:
            self._attend_triton_paged(math, query, cache, metadata, output, decode_reqs, window)
        elif len(decode_reqs) >= 2:
            self._attend_batched_decode(math, query, cache, metadata, output, decode_reqs, window, enable_gqa)
        else:
            other_reqs.extend((r[0], r[1], r[1] + 1, r[2]) for r in decode_reqs)
        for request, begin, end, length in other_reqs:
            query_positions = torch.arange(length - end + begin, length, device=query.device)
            first = max(0, length - (end - begin) - window + 1) if window else 0
            key_positions = torch.arange(first, length, device=query.device)
            rows = self.read(cache, metadata.block_table[request], key_positions)
            k, v = rows.split(self.storage_dim, -1)
            k, v = (a[..., :self.dim].transpose(0, 1)[None] for a in (k, v))
            q = query[begin:end, :, :self.dim].transpose(0, 1)[None]
            if math.mode == 'kv_short_relative':
                causal = key_positions[None, :] <= query_positions[:, None]
                if window:
                    causal &= key_positions[None, :] > query_positions[:, None] - window
                width = self.description['relative']['width']
                relative = query[begin:end, :, self.dim:self.dim + width][None]
                bias, _ = math.relative_bias(relative, query_positions, key_positions)
                mask = torch.where(causal[None, None], bias, torch.finfo(q.dtype).min).contiguous()
                result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=math.scale,
                                                        dropout_p=0.0, is_causal=False, enable_gqa=enable_gqa)
            elif end - begin == 1:
                result = F.scaled_dot_product_attention(q, k, v, scale=math.scale, dropout_p=0.0,
                                                        is_causal=False, enable_gqa=enable_gqa)
            elif end - begin == length and not window:
                result = F.scaled_dot_product_attention(q, k, v, scale=math.scale, dropout_p=0.0,
                                                        is_causal=True, enable_gqa=enable_gqa)
            else:
                causal = key_positions[None, :] <= query_positions[:, None]
                if window:
                    causal &= key_positions[None, :] > query_positions[:, None] - window
                result = F.scaled_dot_product_attention(q, k, v, attn_mask=causal[None, None], scale=math.scale,
                                                        dropout_p=0.0, is_causal=False, enable_gqa=enable_gqa)
            output[begin:end, :, :self.dim].copy_(result.squeeze(0).transpose(0, 1))
        return output

class HistoryProjection(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.math = HistoryAttentionMath.from_description(spec['history_projection'])
        self.pages = HistoryPageState(spec['history_projection'])

    def forward(self, x, positions, cache, metadata):
        descriptor = self.math.description
        q = x.new_zeros(x.shape[0], descriptor['heads'], self.pages.storage_dim)
        k = x.new_zeros(x.shape[0], descriptor['kv_heads'], self.pages.storage_dim)
        v = torch.zeros_like(k)
        if metadata is None:
            return q, k, v
        starts, lengths = metadata.query_start_loc.tolist(), metadata.seq_lens.tolist()
        if (len(starts) != len(lengths) + 1 or starts[0] != 0 or starts[-1] > x.shape[0]
                or any(a > b for a, b in zip(starts, starts[1:]))
                or metadata.block_table.shape[0] != len(lengths)
                or positions.ndim != 1 or positions.numel() != x.shape[0]):
            raise ValueError('history projection batch does not match request metadata')
        raw_key, raw_value = self.math.raw_projection(x)
        slots = getattr(metadata, 'slot_mapping', None)
        current = (slots, raw_key, raw_value) if slots is not None else None
        for request, length in enumerate(lengths):
            begin, end = starts[request:request + 2]
            if begin == end:
                continue
            prefix = length - end + begin
            expected = torch.arange(prefix, length, device=positions.device)
            if prefix < 0 or end < begin or not torch.equal(positions[begin:end], expected):
                raise ValueError('history projection requires consecutive absolute request positions')
            old_key, old_value = self.pages.predecessors(cache, metadata.block_table[request], prefix, current)
            parts = self.math.project_request(x[None, begin:end], positions[begin:end], old_key, old_value,
                                             (raw_key[None, begin:end], raw_value[None, begin:end]))
            qi, ki, vi = self.pages.pack(*parts)
            q[begin:end], k[begin:end], v[begin:end] = qi, ki, vi
        return q, k, v

@lru_cache(maxsize=1)
def _get_history_backends():
    try:
        from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
    except ImportError:
        FlashAttentionBackend = FlashAttentionImpl = object

    class HistoryAttentionBackend(FlashAttentionBackend):
        supported_dtypes = [torch.float32, torch.float16, torch.bfloat16]
        supported_kv_cache_dtypes = ['auto']

        @staticmethod
        def get_impl_cls():
            return HistoryAttentionImpl

    class HistoryAttentionImpl(FlashAttentionImpl):
        def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                    output_scale=None, output_block_scale=None):
            if output_scale is not None or output_block_scale is not None or self.kv_cache_dtype != 'auto':
                raise ValueError('history attention requires unquantized KV pages and output')
            if attn_metadata is None:
                return output.zero_()
            return layer.history_pages.attend(layer.history_math, query, kv_cache, attn_metadata, output)

    class ShortConvHistoryBackend(HistoryAttentionBackend):
        @staticmethod
        def get_impl_cls():
            return ShortConvHistoryImpl

    class ShortConvHistoryImpl(FlashAttentionImpl):
        def forward(self, layer, query, key, value, kv_cache, attn_metadata, output,
                    output_scale=None, output_block_scale=None):
            return output.zero_()

    backends = {
        'HistoryAttentionBackend': HistoryAttentionBackend,
        'HistoryAttentionImpl': HistoryAttentionImpl,
        'ShortConvHistoryBackend': ShortConvHistoryBackend,
        'ShortConvHistoryImpl': ShortConvHistoryImpl,
    }
    for _name, _cls in backends.items():
        _cls.__qualname__ = _name
        _cls.__module__ = __name__
        globals()[_name] = _cls
    return backends


class CausalShortConv(ShortConvProjection):
    def __init__(self, spec, vllm_config, prefix):
        super().__init__(spec)
        from vllm.model_executor.layers.attention import Attention
        _require_eager_single_rank(
            vllm_config,
            'short convolution requires TP=DP=DCP=1, eager, unquantized KV pages, and no speculative decoding',
        )
        self.attn = Attention(1, self.pages.storage_dim, 1.0, num_kv_heads=1,
                              cache_config=_make_history_cache_config(vllm_config),
                              per_layer_sliding_window=max(spec['conv_kernel'], 1),
                              attn_backend=_get_history_backends()['ShortConvHistoryBackend'], prefix=prefix + '.attn')

    def forward(self, x, positions):
        from vllm.forward_context import get_forward_context
        context = get_forward_context()
        metadata = context.attn_metadata
        metadata = metadata.get(self.attn.layer_name) if metadata is not None else None
        output, key = self.project(x, positions, self.attn.kv_cache, metadata)
        self.attn(torch.zeros_like(key), key, torch.zeros_like(key))
        return output


