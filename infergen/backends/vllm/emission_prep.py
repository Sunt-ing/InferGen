"""Paged prefix forward, RegionEngineModel, gated short-conv fusion, and check examples."""
import math

import torch
from torch.fx import Node

from infergen.backends._fx_lower import (
    find_placeholder,
    kernel_index,
    match_gated_short_conv_core,
    unwrap_attr as _unwrap_fx_attr,
)
from infergen.backends.vllm.short_conv_ops import _GatedShortConvMath


def _init_token_state_cache(module, vllm_config, cache_name, *, checked=False):
    from vllm.v1.attention.backends.flex_attention import FlexAttentionBackend
    if vllm_config.cache_config.cache_dtype not in ('auto', 'float16', 'bfloat16'):
        raise ValueError('token-state byte rows require a cache dtype that exactly represents 0..255')
    if checked:
        from infergen.backends.vllm.regions import checked_attention as attn_ctor
    else:
        from vllm.model_executor.layers.attention import Attention as attn_ctor
    module.cache_name = cache_name
    module.token_state = attn_ctor(
        1, 32, 1., num_kv_heads=1,
        cache_config=vllm_config.cache_config, prefix=cache_name,
        attn_backend=FlexAttentionBackend,
    )


def _paged_prefix_forward(model, input_ids, positions, execute, width, dtype):
    from vllm.forward_context import get_forward_context
    def _empty_probe():
        out = torch.zeros(input_ids.numel(), width, dtype=dtype, device=input_ids.device)
        if input_ids.numel():
            execute(input_ids[:model.spec['max_length']].long())
        return out

    context = get_forward_context()
    metadata, padding = context.attn_metadata, context.is_padding
    if metadata is None:
        mappings = getattr(context, 'slot_mapping', None)
        dummy_slots = mappings.get(model.cache_name) if isinstance(mappings, dict) else None
        unassigned = (dummy_slots is not None and dummy_slots.numel() >= input_ids.numel()
                      and bool((dummy_slots < 0).all()))
        if (model.token_state.kv_cache.numel() and not unassigned
                and not (padding is not None and bool(padding.all()))):
            raise ValueError('scheduled token-state layer has no attention metadata')
        return _empty_probe()
    if padding is not None and bool(padding.all()):
        return torch.zeros(input_ids.numel(), width, dtype=dtype, device=input_ids.device)
    meta = metadata[model.cache_name]
    num_reqs = meta.num_reqs
    if not 0 <= num_reqs <= min(meta.seq_lens.numel(), meta.block_table.shape[0]):
        raise ValueError('token-state metadata has an invalid request count')
    bounds = meta.query_start_loc[:num_reqs + 1].cpu().tolist()
    lengths = meta.seq_lens[:num_reqs].cpu().tolist()
    table, slots = meta.block_table[:num_reqs], meta.slot_mapping
    if bool((table == 0).all()) and bool((slots < 0).all()):
        return _empty_probe()
    if (len(bounds) != num_reqs + 1 or bounds[0] != 0
            or any(start > end for start, end in zip(bounds, bounds[1:]))
            or bounds[-1] > min(input_ids.numel(), positions.numel(), slots.numel(), meta.num_actual_tokens)):
        raise ValueError('token-state metadata has invalid query boundaries')
    cache = model.token_state.kv_cache
    if cache.ndim != 4 or cache.shape[1] != 1 or cache.shape[-1] != 64:
        raise ValueError('token state requires the FlexAttention LBNHC cache layout')
    block_size = cache.shape[2]
    shifts = torch.arange(4, device=input_ids.device) * 8
    results = []
    pending = []
    for request, (start, end) in enumerate(zip(bounds, bounds[1:])):
        if start == end:
            continue
        length = lengths[request]
        if not 0 < length <= model.spec['max_length'] or end - start > length:
            raise ValueError('scheduled region length violates capture constraints')
        position = positions[start:end].long()
        if not torch.equal(position, torch.arange(
                length - end + start, length, device=position.device)):
            raise ValueError('scheduled region positions are not the current contiguous suffix')
        ids = input_ids[start:end].long()
        if bool(((ids < 0) | (ids >= 2**32)).any()):
            raise ValueError('token IDs must fit exactly in four unsigned bytes')
        if (length + block_size - 1) // block_size > table.shape[1]:
            raise ValueError('token-state page table does not cover the request')
        history_positions = torch.arange(length, device=input_ids.device)
        history_blocks = table[request, history_positions // block_size].long()
        if bool(((history_blocks <= 0) | (history_blocks >= cache.shape[0])).any()):
            raise ValueError('token-state request refers to an invalid cache page')
        blocks = history_blocks[position]
        if not torch.equal(slots[start:end].long(), blocks * block_size + position % block_size):
            raise ValueError('token-state slot mapping does not match the request page table')
        pending.append((position, ids, blocks, history_positions, history_blocks))
    for position, ids, blocks, _, _ in pending:
        cache[blocks, 0, position % block_size, :4] = (
            (ids[:, None] >> shifts) & 255).to(cache.dtype)
    for position, _, _, history_positions, history_blocks in pending:
        byte_rows = cache[history_blocks, 0, history_positions % block_size, :4].long()
        history = (byte_rows << shifts).sum(-1)
        output = execute(history)
        results.append(output.index_select(0, position))
    output = torch.cat(results, dim=0) if results else torch.empty(
        0, width, dtype=dtype, device=input_ids.device)
    if output.shape[0] < input_ids.numel():
        if padding is None or not bool(padding[output.shape[0]:].all()):
            raise ValueError('attention metadata omits non-padding region inputs')
        output = torch.nn.functional.pad(output, (0, 0, 0, input_ids.numel() - output.shape[0]))
    return output

def _match_gated_short_conv_call(rec_call, idx, conv_spec, positions_node, unwrap_attr):
    """Match in_proj(3D) -> transpose -> chunk(3) -> B*x -> conv -> C*y -> transpose -> out_proj."""
    if len(rec_call.args) != 4 or rec_call.args[0] is not positions_node:
        return None
    init_list, extra_list = rec_call.args[1], rec_call.args[3]
    if (not isinstance(init_list, (list, tuple)) or len(init_list) != 1
            or not isinstance(extra_list, (list, tuple)) or not (1 <= len(extra_list) <= 2)):
        return None
    m = match_gated_short_conv_core(rec_call, allow_bx_init_user=True)
    if m is None or len(m['tr_out'].users) != 1:
        return None
    lin_in, lin_out = m['proj'], next(iter(m['tr_out'].users))
    if not (isinstance(lin_in, Node) and str(lin_in.target) == 'aten.linear.default' and len(lin_in.users) == 1
            and isinstance(lin_out, Node) and str(lin_out.target) == 'aten.linear.default' and lin_out.args[0] is m['tr_out']):
        return None
    dim, width = int(conv_spec['channels']), int(conv_spec['width'])

    def _opt_bias(node_list, pos, expected):
        if len(node_list) <= pos or node_list[pos] is None:
            return None, None, True
        name, val = unwrap_attr(node_list[pos])
        return name, val, (val is not None and tuple(val.shape) == (expected,))

    conv_w_name, conv_w = unwrap_attr(extra_list[0])
    if conv_w is None or not ((conv_w.ndim == 3 and tuple(conv_w.shape) == (dim, 1, width))
                              or (conv_w.ndim == 2 and tuple(conv_w.shape) == (dim, width))):
        return None
    conv_b_name, conv_b, ok_cb = _opt_bias(extra_list, 1, dim)
    in_w_name, in_w = unwrap_attr(lin_in.args[1])
    in_b_name, in_b, ok_ib = _opt_bias(lin_in.args, 2, 3 * dim)
    out_w_name, out_w = unwrap_attr(lin_out.args[1])
    out_b_name, out_b, ok_ob = _opt_bias(lin_out.args, 2, dim)
    if (not (ok_cb and ok_ib and ok_ob)
            or in_w is None or in_w.ndim != 2 or tuple(in_w.shape) != (3 * dim, dim)
            or out_w is None or out_w.ndim != 2 or tuple(out_w.shape) != (dim, dim)):
        return None
    b_i, x_i = m['pre_indices']
    return dict(
        idx=idx, dim=dim, width=width, gate_order=[b_i, m['post_index'], x_i],
        hidden=lin_in.args[0], lin_out=lin_out,
        in_w_name=in_w_name, in_w=in_w, in_b_name=in_b_name, in_b=in_b,
        conv_w_name=conv_w_name, conv_w=conv_w, conv_b_name=conv_b_name, conv_b=conv_b,
        out_w_name=out_w_name, out_w=out_w, out_b_name=out_b_name, out_b=out_b,
    )


def _fuse_gated_short_conv(graph, specs, source):
    from infergen.acceleration.recurrence import _supports_convolution
    from infergen.acceleration.lowering import fuse_residual_norms
    from infergen.ir import lowered_state_contract

    if any(item['kind'] in ('mixer', 'gated_delta') for item in specs):
        return 0
    rec_indices = {i for i, item in enumerate(specs) if item['kind'] == 'recurrence'}
    if not rec_indices:
        return 0

    def unwrap_attr(node):
        name, val = _unwrap_fx_attr(graph, node)
        return (name, val) if isinstance(val, torch.Tensor) else (None, None)

    positions_node = find_placeholder(graph, 'positions')
    if positions_node is None:
        return 0

    matches = []
    for rec_call in list(graph.graph.nodes):
        idx = kernel_index(rec_call)
        if idx is None or idx not in rec_indices or not _supports_convolution(specs[idx]):
            continue
        matched = _match_gated_short_conv_call(rec_call, idx, specs[idx]['convolution'], positions_node, unwrap_attr)
        if matched is not None:
            matches.append(matched)

    if len(matches) != len(rec_indices) or len({(m['dim'], m['width']) for m in matches}) != 1:
        return 0

    for m in matches:
        idx = m['idx']
        new_spec = dict(
            kind='gated_short_conv', source='', width=m['dim'], conv_width=m['width'],
            gate_order=m['gate_order'],
            in_weight=m['in_w_name'], in_bias=m['in_b_name'],
            conv_weight=m['conv_w_name'], conv_bias=m['conv_b_name'],
            out_weight=m['out_w_name'], out_bias=m['out_b_name'],
            state_shapes=[[m['dim'], m['width'] - 1]],
            state_dtypes=list(specs[idx]['state_dtypes']),
        )
        new_spec['state_contract'] = lowered_state_contract(new_spec)
        specs[idx] = new_spec
        ref_mod = _GatedShortConvMath(
            m['in_w'], m['in_b'], m['conv_w'], m['conv_b'], m['out_w'], m['out_b'], m['gate_order'],
        )
        graph.add_submodule(f'kernels_{idx}', ref_mod)
        lin_out = m['lin_out']
        with graph.graph.inserting_before(lin_out):
            fused = graph.graph.call_module(f'kernels_{idx}', (m['hidden'], positions_node))
        fused.meta = lin_out.meta.copy()
        lin_out.replace_all_uses_with(fused)
    graph.graph.eliminate_dead_code()
    fuse_residual_norms(graph, specs)
    graph.graph.lint()
    return len(matches)


def _derive_check_example(source, specs, example, max_length, check_length):
    if check_length is not None:
        return example.repeat(math.ceil(check_length / example.numel()))[:check_length]
    min_check = 4
    for item in specs:
        dkb = item.get('dynamic_key_bias')
        if isinstance(dkb, dict) and isinstance(dkb.get('keep'), int) and dkb['keep'] < max_length:
            min_check = max(min_check, dkb['keep'] + 1)
        for key in ('conv_kernel', 'conv_width'):
            if isinstance(item.get(key), int):
                min_check = max(min_check, item[key])
        conv_spec = item.get('convolution')
        if isinstance(conv_spec, dict) and isinstance(conv_spec.get('width'), int):
            min_check = max(min_check, conv_spec['width'])
        cfg = item.get('config')
        if isinstance(cfg, dict):
            for key in ('linear_conv_kernel_dim', 'block', 'index_block_size'):
                if isinstance(cfg.get(key), int):
                    min_check = max(min_check, cfg[key])
        hp = item.get('history_projection')
        if isinstance(hp, dict) and isinstance(hp.get('history_rows'), int):
            min_check = max(min_check, hp['history_rows'] + 1)
    return example[:min(example.numel(), min_check)]


class RegionEngineModel(torch.nn.Module):
    def __init__(self, region, spec, vllm_config, prefix):
        super().__init__()
        from vllm.distributed import get_tensor_model_parallel_world_size
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError('complete engine regions currently require tensor_parallel_size=1')
        if vllm_config.quant_config is not None or vllm_config.model_config.dtype != torch.float32:
            raise ValueError('complete engine regions currently require unquantized float32 weights')
        if not vllm_config.model_config.enforce_eager:
            raise ValueError('complete engine regions require enforce_eager for dynamic boundaries')
        if vllm_config.model_config.max_model_len > spec['max_length']:
            raise ValueError('engine context exceeds the dynamic region input constraints')
        if spec['output_width'] != vllm_config.model_config.get_vocab_size():
            raise ValueError('engine region output width must equal the engine vocabulary size')
        self.region, self.spec = region, spec
        _init_token_state_cache(self, vllm_config, (prefix + '.' if prefix else '') + 'layers.0.token_state')

    def load_weights(self, weights):
        bindings = self.region.many.bindings if hasattr(self.region, 'many') else self.region.bindings
        names = {name.removeprefix('inner.'): name for name in bindings}
        self.region.load_weights((names[name], value) for name, value in weights)
        return set(dict(self.named_parameters()))

    def compute_logits(self, hidden_states):
        return hidden_states

    def embed_input_ids(self, input_ids):
        region = self.region.many if hasattr(self.region, 'many') else self.region
        weight = getattr(region, region.bindings[self.spec['embedding']])
        return torch.nn.functional.embedding(input_ids, weight, padding_idx=self.spec['padding_idx'])

    def forward(self, input_ids, positions, **kwargs):
        if any(value is not None for value in kwargs.values()):
            raise ValueError('engine region requires token IDs and positions; extra inputs need region state binding')
        return _paged_prefix_forward(self, input_ids, positions,
            lambda history: self.region.execute(history, accelerate=True),
            self.spec['output_width'], torch.float32)

