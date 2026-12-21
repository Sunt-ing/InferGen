"""TensorStateCache, token-stream scan/attention, and TokenStreamModel."""
from __future__ import annotations

from contextlib import contextmanager
from types import MethodType
from typing import Any, NamedTuple

import torch
from torch import nn
from torch.fx import GraphModule
from torch.fx.graph import CodeGen
from torch.nn import functional as F
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.cache_utils import Cache
from transformers.modeling_outputs import CausalLMOutputWithPast

from infergen.acceleration.emission import check_bound_positions as _check_bound_positions
from infergen.acceleration.lowering import lower
from infergen.acceleration.recurrence import ScanReference
from infergen.backends._fx_lower import (
    find_placeholder as _find_placeholder,
    kernel_index as _kernel_index,
)
from infergen.ir import combine_state_contracts, validate_state_contract


class BatchStreamContext(NamedTuple):
    tag: str
    store: Any
    slots: list[int]
    counts: list[int]
    firsts: list[int]
    growable: Any
    is_decode: bool
    is_tensor_buf: bool


class SeqStreamContext(NamedTuple):
    store: Any
    row: int
    prefix: int
    positions: torch.Tensor | None = None
    growable: Any = None


def _as_batch_context(context: Any) -> BatchStreamContext:
    return context if isinstance(context, BatchStreamContext) else BatchStreamContext(*context)


def _as_seq_context(context: Any) -> SeqStreamContext:
    return context if isinstance(context, SeqStreamContext) else SeqStreamContext(*context)


def _check(condition, message):
    if condition:
        raise ValueError(message)

def _replace_with_module(graph, target_node, name, module, args, *, erase=False):
    graph.add_module(name, module)
    with graph.graph.inserting_before(target_node):
        replacement = graph.graph.call_module(name, args)
    replacement.meta = dict(target_node.meta)
    target_node.replace_all_uses_with(replacement)
    if erase:
        graph.graph.erase_node(target_node)
    return replacement

def _finalize_graph(graph, *, prune_submodules=False):
    _check_bound_positions(graph)
    graph.graph.lint()
    if prune_submodules:
        graph.delete_all_unused_submodules()
    graph.graph.set_codegen(CodeGen())
    return GraphModule(graph, graph.graph)

def _static_cache_max_len(cache):
    return (getattr(cache, "get_max_length", None) or cache.get_max_cache_shape)()

class TensorStateCache(Cache):
    is_compileable = False

    def __init__(self, batch_size, owner, slot_contracts):
        super().__init__(layers=[])
        self.owner = owner
        self.slot_contracts = {s: validate_state_contract(c) for s, c in slot_contracts.items()}
        self.epoch, self.columns, self.states, self._growable = 0, 0, {}, {}
        self.lengths = [0] * batch_size

    def get_seq_length(self, layer_idx=0):
        return self.columns

    def get_max_cache_shape(self, layer_idx=0):
        return -1

    def reorder_cache(self, beam_idx):
        indices, slots = beam_idx.tolist(), {key[0] for key in self.states}
        self.states = {(s, r): tuple(t.clone() for t in self.states[s, o])
                       for r, o in enumerate(indices) for s in slots if (s, o) in self.states}
        self._growable.clear()
        self.lengths = [self.lengths[old] for old in indices]

    def crop(self, max_length):
        _check(type(max_length) is not int, 'cache crop requires an integer length')
        target = max(0, self.columns + max_length) if max_length < 0 else min(max_length, self.columns)
        if target == self.columns:
            return
        _check(not combine_state_contracts(self.slot_contracts.values())['truncatable'], 'tensor state is length_bound; restore a snapshot')
        lengths = [max(0, length - (self.columns - target)) for length in self.lengths]
        states = {}
        for (slot, row), values in self.states.items():
            contract = self.slot_contracts[slot]
            if contract['truncate'] == 'slice_prefix':
                states[slot, row] = tuple(t.narrow(contract['token_axis'], 0, lengths[row]).clone() for t in values)
            elif contract['truncate'] == 'set_length':
                cursor = contract['length_slot']
                _check(int(values[cursor].item()) != self.lengths[row], 'history cursor differs from the committed request length')
                copied = tuple(t.clone() for t in values)
                copied[cursor].fill_(lengths[row])
                states[slot, row] = copied
            else:
                raise ValueError('tensor state has no certified crop mapping')
        self.states, self.lengths, self.columns = states, lengths, target
        self._growable.clear()

    def snapshot(self):
        return dict(owner=self.owner, epoch=self.epoch, columns=self.columns, lengths=list(self.lengths),
                    slot_contracts={s: validate_state_contract(c) for s, c in self.slot_contracts.items()},
                    states={k: tuple(t.clone() for t in v) for k, v in self.states.items()})

    def restore(self, snapshot):
        _check(snapshot['owner'] is not self.owner or snapshot['epoch'] != self.epoch or snapshot['slot_contracts'] != self.slot_contracts,
               'cache snapshot belongs to another model or reset epoch')
        self.states = {k: tuple(t.clone() for t in v) for k, v in snapshot['states'].items()}
        self.lengths, self.columns = list(snapshot['lengths']), snapshot['columns']
        self._growable.clear()

    def clone(self):
        result = type(self)(len(self.lengths), self.owner, self.slot_contracts)
        result.epoch = self.epoch
        result.restore(self.snapshot())
        return result

    def retention(self):
        retained = sum(t.numel() * t.element_size() for values in self.states.values() for t in values)
        return dict(**combine_state_contracts(self.slot_contracts.values()),
                    committed=self.columns, retained_bytes=retained)

    def reset(self):
        self.states.clear()
        self._growable.clear()
        self.lengths, self.columns, self.epoch = [0] * len(self.lengths), 0, self.epoch + 1

class _TensorScan(nn.Module):
    def __init__(self, reference, slot, contract):
        super().__init__()
        self.reference, self.slot = reference, slot
        self.state_contract = validate_state_contract(contract)
        _check(self.state_contract['representation'] not in ('history_prefix', 'recurrent'),
               'tensor scan has no mapping for its state contract')

    def _load_state(self, store, row, prefix, initial, count=None):
        key = (self.slot, row)
        _check(bool(prefix and key not in store), 'tensor state is missing the committed request prefix')
        state = store.get(key, initial)
        _check(len(state) != len(initial) or any(
            a.shape != b.shape or a.dtype != b.dtype or a.device != b.device for a, b in zip(state, initial)
        ), 'tensor recurrence cache geometry differs from the captured initializer')
        if count is not None and self.state_contract['representation'] == 'history_prefix':
            _check(int(state[self.state_contract['length_slot']].item()) != prefix, 'history cursor differs from the request position')
            _check(prefix + count > self.state_contract['capacity'], 'history state exceeds its certified capacity')
        return state

    def _in_state(self, state):
        ref = self.reference
        if (getattr(ref, '_history_meta', None) is not None or getattr(ref, '_conv_meta', None) is not None
                or getattr(ref, '_delay_lag', None) is not None or getattr(ref, '_fold_meta', None) is not None):
            return state
        return tuple(t.clone() for t in state)

    def forward(self, positions, initial, streams, extra, context):
        if isinstance(context, tuple) and context and context[0] == '__batch__':
            return self._forward_batch(positions, initial, streams, extra, _as_batch_context(context))
        ctx = _as_seq_context(context)
        count = streams[0].shape[0]
        if ctx.positions is not positions:
            _check(not torch.equal(positions, torch.arange(ctx.prefix, ctx.prefix + count, device=positions.device)),
                   'tensor recurrence positions must extend the request consecutively')
        state = self._load_state(ctx.store, ctx.row, ctx.prefix, initial, count)
        result = self.reference.run(self._in_state(state), streams, extra)
        ctx.store[(self.slot, ctx.row)] = tuple(t.detach() for t in result[:self.reference.count])
        return result

    def _forward_batch(self, positions, initial, streams, extra, context):
        ctx = _as_batch_context(context)
        B = len(ctx.slots)
        dev = streams[0].device
        unique_slots = len(set(ctx.slots)) == B

        if ctx.is_decode and getattr(self.reference, '_conv_meta', None) is not None and (not ctx.is_tensor_buf or unique_slots):
            if ctx.is_tensor_buf:
                buf = ctx.store[self.slot][0]
                slots_t = torch.tensor(ctx.slots, dtype=torch.long, device=dev)
                prev = buf.index_select(0, slots_t).squeeze(1)
                if any(f == 0 for f in ctx.firsts):
                    init_row = initial[0].squeeze(0).to(device=prev.device, dtype=prev.dtype)
                    reset_mask = torch.tensor([f == 0 for f in ctx.firsts], dtype=torch.bool, device=dev).view(B, 1, 1)
                    prev = torch.where(reset_mask, init_row.unsqueeze(0), prev)
                updated, out = self.reference.run_conv_batch(prev, streams[0], extra)
                buf.index_copy_(0, slots_t, updated.detach())
                return (updated[-1], out)
            prev = torch.cat([self._load_state(ctx.store, r, f, initial)[0] for r, f in zip(ctx.slots, ctx.firsts)], dim=0)
            updated, out = self.reference.run_conv_batch(prev, streams[0], extra)
            for i, row in enumerate(ctx.slots):
                ctx.store[(self.slot, row)] = (updated[i].detach(),)
            return (updated[-1], out)

        raw_meta = getattr(self.reference, '_history_meta', None)
        meta = None
        if raw_meta is not None and ctx.is_tensor_buf:
            from infergen.acceleration.recurrence import (
                _can_use_triton_sdpa, _check_finite_output, _run_history_segment,
                _sdpa_batched_decode, _triton_ring_sdpa_decode, _unpack_history_meta,
            )
            meta = _unpack_history_meta(raw_meta)
            if ctx.is_decode and unique_slots and meta['sdpa'] is not None:
                sdpa = meta['sdpa']
                bufs = ctx.store[self.slot]
                retained = meta['retained']
                ret_map = meta['ret_map']
                n_ret = len(retained)
                cap = meta['capacity']
                window = meta['window']
                max_f = max(ctx.firsts) + 1
                _check(max_f > meta['max_length'], 'history request exceeds its allocated prefix capacity')
                slots_t = torch.tensor(ctx.slots, dtype=torch.long, device=dev)
                d_pos = torch.tensor(ctx.firsts, dtype=torch.long, device=dev)
                write_idx = torch.remainder(d_pos, cap) if window is not None else d_pos
                for r, idx in enumerate(retained):
                    bufs[r][slots_t, write_idx] = streams[idx][:B]
                bufs[n_ret].index_copy_(0, slots_t, (d_pos + 1).to(bufs[n_ret].dtype).unsqueeze(-1))
                k_buf = bufs[ret_map[sdpa['k_idx']]]
                v_buf = bufs[ret_map[sdpa['v_idx']]]
                va_buf = None if sdpa.get('v_add_idx') is None else bufs[ret_map[sdpa['v_add_idx']]]
                dk_buf = None if sdpa['doc_k_idx'] is None else bufs[ret_map[sdpa['doc_k_idx']]]
                q_in = streams[sdpa['q_idx']][:B]
                dq_in = None if sdpa['doc_q_idx'] is None else streams[sdpa['doc_q_idx']][:B]
                if dev.type == 'cuda' and _can_use_triton_sdpa(sdpa):
                    out = _triton_ring_sdpa_decode(sdpa, q_in, k_buf, v_buf, dq_in, dk_buf, slots_t, d_pos, cap, window, v_add_cache=va_buf)
                else:
                    k_len = min(max_f, cap) if window is not None else max_f
                    out = _sdpa_batched_decode(
                        sdpa, q_in, k_buf[slots_t, :k_len], v_buf[slots_t, :k_len], dq_in,
                        None if dk_buf is None else dk_buf[slots_t, :k_len], d_pos, cap, window,
                        v_add_batch=None if va_buf is None else va_buf[slots_t, :k_len], sanitize_invalid=True,
                    )
                _check_finite_output(out)
                return (*(bufs[r][ctx.slots[-1]] for r in range(self.reference.count)), out)

        outputs = []
        last_state = None
        start = 0
        n_state = self.reference.count
        for slot, count, first in zip(ctx.slots, ctx.counts, ctx.firsts):
            seg_streams = tuple(s[start:start + count] for s in streams)
            if meta is not None:
                bufs = ctx.store[self.slot]
                n_ret = len(meta['retained'])
                _check(first + count > meta['max_length'], 'history request exceeds its allocated prefix capacity')
                seg_out = _run_history_segment(self.reference, meta, [bufs[r][slot] for r in range(n_ret)],
                                               seg_streams, extra, 0, count, first, write_back=True)
                _check_finite_output(seg_out)
                bufs[n_ret][slot].fill_(first + count)
                last_state = tuple(b[slot] for b in bufs)
                outputs.append(seg_out)
            else:
                state = ((tuple(b[slot] for b in ctx.store[self.slot]) if first else initial) if ctx.is_tensor_buf
                         else self._load_state(ctx.store, slot, first, initial, count))
                res = self.reference.run(self._in_state(state), seg_streams, extra)
                last_state = tuple(t.detach() for t in res[:n_state])
                if ctx.is_tensor_buf:
                    for b, v in zip(ctx.store[self.slot], last_state):
                        b[slot].copy_(v)
                else:
                    ctx.store[(self.slot, slot)] = last_state
                outputs.append(res[n_state])
            start += count
        return (*last_state, outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0))

class _TensorAttention(nn.Module):
    _MAPPED = frozenset((
        'kind', 'source', 'state_contract', 'width', 'head_dim', 'output_width', 'value_head_dim',
        'heads', 'kv_heads', 'projection_paths', 'scale', 'biases', 'rotary_dim', 'rope_neox',
        'rope_theta', 'max_position', 'norm_names', 'qk_affine', 'eps', 'no_rope', 'qk_norm',
        'mask_kind', 'sliding_window', 'rope_fp16_steps', 'norm_post_rope', 'norm_projection',
    ))
    _NEUTRAL = {
        'value_scale': None, 'inverse_rope': False, 'rope_parameters': {}, 'position_scaling': None,
        'output_projection': 'o_proj', 'arithmetic_layout': None, 'output_gate': False,
        'gate_per_head': False, 'gate_bias': False, 'attention_sink': False, 'qk_centered': False,
        'key_multiplier': None, 'output_norm_eps': None, 'query_multiplier': None,
        'logits_soft_cap': None, 'alibi_slopes': None,
    }

    def __init__(self, source, spec, slot, reference):
        super().__init__()
        _check(bool(spec.keys() - self._MAPPED - self._NEUTRAL.keys()) or any(spec.get(k) != v for k, v in self._NEUTRAL.items()),
               'token-stream attention contains an unmapped semantic feature')
        _check(spec['mask_kind'] not in ('full_causal', 'sliding_causal'), 'token-stream attention has no mapping for its mask')
        self.slot, self.spec = slot, spec
        self.state_contract = validate_state_contract(spec['state_contract'])
        _check(self.state_contract['representation'] != 'kv_prefix', 'tensor attention requires a complete K/V prefix contract')
        self.coordinates = reference.coordinates if not spec['no_rope'] else None
        _check(self.coordinates is not None and not {'cos', 'sin'} <= set(self.coordinates.roles),
               'token-stream rotary attention requires certified cos/sin coordinates')
        self.q_norm = source.get_submodule(spec['norm_names'][0]) if spec['qk_norm'] else nn.Identity()
        self.k_norm = source.get_submodule(spec['norm_names'][1]) if spec['qk_norm'] else nn.Identity()
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            self.add_module(name, source.get_submodule(spec.get('projection_paths', {}).get(name, name)))

    def _project_qkv(self, x, positions):
        spec, count = self.spec, x.shape[1]
        q, k = self.q_proj(x), self.k_proj(x)
        if spec.get('norm_projection'):
            q, k = self.q_norm(q), self.k_norm(k)
        q = q.view(1, count, spec['heads'], spec['head_dim']).transpose(1, 2)
        k = k.view(1, count, spec['kv_heads'], spec['head_dim']).transpose(1, 2)
        if not spec.get('norm_projection') and not spec.get('norm_post_rope'):
            q, k = self.q_norm(q), self.k_norm(k)
        v = self.v_proj(x).view(1, count, spec['kv_heads'], spec['value_head_dim']).transpose(1, 2)
        if self.coordinates is not None:
            coords = dict(zip(self.coordinates.roles, self.coordinates(positions.new_zeros(count), positions)))
            cos, sin = (coords[n].to(device=x.device, dtype=x.dtype).unsqueeze(1) for n in ('cos', 'sin'))
            w = spec['rotary_dim']
            def rotate(val):
                a, tail = val[..., :w], val[..., w:]
                turned = (torch.cat((-a[..., w // 2:], a[..., :w // 2]), -1) if spec['rope_neox']
                          else torch.stack((-a[..., 1::2], a[..., ::2]), -1).flatten(-2))
                return torch.cat((a * cos + turned * sin, tail), -1)
            q, k = rotate(q), rotate(k)
        if spec.get('norm_post_rope'):
            q, k = self.q_norm(q), self.k_norm(k)
        return q, k, v

    def _update_kv(self, states, growable, row, prefix, k, v):
        key, total_len, old = (self.slot, row), prefix + k.shape[-2], states.get((self.slot, row))
        if old is None:
            _check(bool(prefix), 'attention cache is missing committed K/V rows')
        else:
            _check(old[0].shape[-2] != prefix or old[1].shape[-2] != prefix, 'attention cache length differs from the request position')
        if growable is not None:
            entry = growable.get(key)
            if (old is not None and entry is not None and entry[0].shape[-2] >= total_len
                    and old[0].untyped_storage().data_ptr() == entry[0].untyped_storage().data_ptr()
                    and old[1].untyped_storage().data_ptr() == entry[1].untyped_storage().data_ptr()):
                k_buf, v_buf = entry
            else:
                cap = max(64, total_len * 2)
                k_buf, v_buf = k.new_empty(1, k.shape[1], cap, k.shape[-1]), v.new_empty(1, v.shape[1], cap, v.shape[-1])
                if old is not None and prefix:
                    k_buf[:, :, :prefix, :].copy_(old[0])
                    v_buf[:, :, :prefix, :].copy_(old[1])
                growable[key] = (k_buf, v_buf)
            k_buf[:, :, prefix:total_len, :].copy_(k)
            v_buf[:, :, prefix:total_len, :].copy_(v)
            k, v = k_buf.narrow(-2, 0, total_len), v_buf.narrow(-2, 0, total_len)
        elif old is not None:
            k, v = torch.cat((old[0], k), -2), torch.cat((old[1], v), -2)
        states[key] = (k.detach(), v.detach())
        return k, v

    def _sdpa_single(self, q, k, v, positions, prefix, count, enable_gqa):
        spec, total_len, sliding = self.spec, prefix + count, self.spec['mask_kind'] != 'full_causal'
        if count == 1 or (not sliding and prefix == 0):
            if sliding:
                kept = min(total_len, spec['sliding_window'])
                k, v = k.narrow(-2, total_len - kept, kept), v.narrow(-2, total_len - kept, kept)
            return F.scaled_dot_product_attention(q, k, v, scale=spec['scale'], is_causal=(count > 1), enable_gqa=enable_gqa)
        kp = torch.arange(total_len, device=q.device)[None, :]
        mask = kp <= positions[:, None]
        if sliding:
            mask = mask & (kp > positions[:, None] - spec['sliding_window'])
        return F.scaled_dot_product_attention(q, k, v, mask, scale=spec['scale'], enable_gqa=enable_gqa)

    def _attend_batch(self, q, k, v, positions, context, enable_gqa):
        ctx = _as_batch_context(context)
        k_list = []
        v_list = []
        start = 0
        for row, count, prefix in zip(ctx.slots, ctx.counts, ctx.firsts):
            kr, vr = self._update_kv(
                ctx.store, ctx.growable, row, prefix,
                k[:, :, start:start + count, :], v[:, :, start:start + count, :],
            )
            k_list.append(kr)
            v_list.append(vr)
            start += count
        if ctx.is_decode and len(set(ctx.firsts)) == 1:
            qb = q.permute(2, 1, 0, 3)
            if self.spec['mask_kind'] == 'sliding_causal':
                tot = ctx.firsts[0] + 1
                kept = min(tot, self.spec['sliding_window'])
                kb = torch.cat([t.narrow(-2, tot - kept, kept) for t in k_list], dim=0)
                vb = torch.cat([t.narrow(-2, tot - kept, kept) for t in v_list], dim=0)
            else:
                kb = torch.cat(k_list, dim=0)
                vb = torch.cat(v_list, dim=0)
            return F.scaled_dot_product_attention(
                qb, kb, vb, scale=self.spec['scale'], is_causal=False, enable_gqa=enable_gqa
            ).squeeze(2).reshape(1, len(ctx.slots), -1)
        parts = []
        start = 0
        for i, (count, prefix) in enumerate(zip(ctx.counts, ctx.firsts)):
            o = self._sdpa_single(
                q[:, :, start:start + count, :], k_list[i], v_list[i],
                positions[start:start + count], prefix, count, enable_gqa,
            )
            parts.append(o.transpose(1, 2).contiguous().reshape(1, count, -1))
            start += count
        return torch.cat(parts, dim=1)

    def forward(self, x, positions, context):
        unbatched = x.ndim == 2
        if unbatched:
            x = x.unsqueeze(0)
        is_batch = isinstance(context, tuple) and context and context[0] == '__batch__'
        seq = None
        if not is_batch:
            seq = _as_seq_context(context)
            _check(x.ndim != 3 or x.shape[0] != 1, 'token-stream attention requires a single canonical batch lane')
            count = x.shape[1]
            if seq.positions is not positions:
                _check(not torch.equal(positions, torch.arange(seq.prefix, seq.prefix + count, device=x.device)),
                       'attention positions must extend the request consecutively')
        q, k, v = self._project_qkv(x, positions)
        enable_gqa = self.spec['heads'] != self.spec['kv_heads']
        if is_batch:
            flat_out = self._attend_batch(q, k, v, positions, _as_batch_context(context), enable_gqa)
        else:
            k, v = self._update_kv(seq.store, seq.growable, seq.row, seq.prefix, k, v)
            flat_out = self._sdpa_single(q, k, v, positions, seq.prefix, count, enable_gqa).transpose(1, 2).contiguous().reshape(1, count, -1)
        result = self.o_proj(flat_out)
        return result.squeeze(0) if unbatched else result

class TokenStreamModel(PreTrainedModel, GenerationMixin):
    config_class = PretrainedConfig
    _is_stateful = True

    def __init__(self, graph, config, specs, max_length):
        super().__init__(config)
        self.graph, self.specs, self.max_length, self._cache_owner = graph, specs, max_length, object()
        self._cache_slots = {m.slot: m.state_contract for m in graph.modules()
                             if isinstance(m, (_TensorAttention, _TensorScan))}
        self.eval()

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return False

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None,
                                      attention_mask=None, use_cache=True, position_ids=None, **kwargs):
        _check(bool(kwargs.get('output_attentions') or kwargs.get('output_hidden_states')),
               'token-stream generation exposes logits and tensor state only')
        if past_key_values is not None:
            input_ids = input_ids[:, past_key_values.get_seq_length():]
        if position_ids is not None:
            position_ids = position_ids[:, -input_ids.shape[1]:]
        return dict(input_ids=input_ids, past_key_values=past_key_values,
                    attention_mask=attention_mask, use_cache=use_cache, position_ids=position_ids)

    def forward(self, input_ids, past_key_values=None, attention_mask=None,
                use_cache=True, return_dict=True, position_ids=None, **kwargs):
        if kwargs:
            raise ValueError(f'unsupported token-stream forward arguments: {sorted(kwargs)}')
        _check(self.training or torch.is_grad_enabled(), 'token-stream generation supports inference under no_grad only')
        _check(input_ids.ndim != 2 or input_ids.shape[1] == 0, 'input_ids must be a nonempty batch of token rows')
        batch, count = input_ids.shape
        _check(position_ids is not None and position_ids.shape != input_ids.shape, 'position_ids must have one position per input token')
        cache = (past_key_values if use_cache and past_key_values is not None
                 else TensorStateCache(batch, self._cache_owner, self._cache_slots))
        _check(not isinstance(cache, TensorStateCache) or len(cache.lengths) != batch or cache.owner is not self._cache_owner,
               'token-stream cache must have one request slot per batch row')
        _check(cache.columns + count > self.max_length, 'sequence exceeds the certified token-stream plan')
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is not None:
            _check(attention_mask.ndim != 2 or attention_mask.shape != (batch, cache.columns + count), 'attention_mask must cover the complete request columns')
            _check(not torch.all((attention_mask == 0) | (attention_mask == 1)), 'attention_mask must be binary')
            _check(attention_mask[:, :cache.columns].sum(-1).tolist() != cache.lengths, 'attention_mask changes the committed request lengths')
            mask = attention_mask[:, -count:].bool()
            _check(bool(torch.any(mask[:, :-1] & ~mask[:, 1:])), 'token-stream generation accepts left padding only')
            _check(bool(cache.columns and not torch.all(mask)), 'padding cannot be appended to an existing tensor state')
        states, lengths, all_valid = dict(cache.states), list(cache.lengths), bool(mask.all())
        row_counts = [count] * batch if all_valid else mask.sum(-1).tolist()
        _check(not all_valid and any(c == 0 for c in row_counts), 'each request needs at least one input token')
        flat_tokens = input_ids.reshape(batch * count) if all_valid else input_ids[mask]
        flat_positions = (torch.tensor(lengths, dtype=torch.long, device=input_ids.device) if all_valid and count == 1
                          else torch.cat([torch.arange(p, p + c, device=input_ids.device) for p, c in zip(lengths, row_counts)]))
        _check(position_ids is not None and not torch.equal(position_ids.reshape(-1) if all_valid else position_ids[mask], flat_positions),
               'position_ids must match the source stream consecutive positions')
        ctx = (
            BatchStreamContext('__batch__', states, list(range(batch)), row_counts, list(lengths), cache._growable, all_valid and count == 1, False)
            if batch > 1
            else SeqStreamContext(states, 0, lengths[0], flat_positions, cache._growable)
        )
        result = self.graph(flat_tokens, flat_positions, ctx)
        flat_logits = result[0] if isinstance(result, (tuple, list)) else result
        _check(flat_logits.shape != (flat_tokens.numel(), self.config.vocab_size), 'captured token stream must return one vocabulary row per token')
        if all_valid:
            logits = flat_logits.reshape(batch, count, self.config.vocab_size)
        else:
            logits = flat_logits.new_zeros((batch, count, self.config.vocab_size))
            logits[mask] = flat_logits
        cache.states, cache.lengths, cache.columns = states, [l + c for l, c in zip(lengths, row_counts)], cache.columns + count
        out = CausalLMOutputWithPast(logits=logits, past_key_values=cache if use_cache else None)
        return out if return_dict else out.to_tuple()

def adapt_token_stream(model: nn.Module, example: torch.Tensor, *, max_length: int = 256, pad_token_id: int | None = None, eos_token_id: int | None = None,
                       allow_unverified_numerics: bool = False, summary_recenter: bool = False) -> TokenStreamModel:
    _check(example.ndim != 1 or example.dtype != torch.long, 'capture example must be a one-dimensional int64 token stream')
    _check(any(p.device.type != 'cpu' for p in model.parameters()),
           'capture token-stream weights on CPU before moving to the serving device')
    specs, graph = lower(model.eval(), example, max_length=max_length,
                         rope_theta=10000.0, max_position=max_length, fuse_residual_norm=False,
                         allow_unverified_numerics=allow_unverified_numerics, summary_recenter=summary_recenter)
    _check(any(spec['kind'] not in ('recurrence', 'attention', 'norm', 'mlp', 'dense_mlp') for spec in specs),
           'token-stream adapter requires captured tensor recurrence or attention regions')
    first = next(n for n in graph.graph.nodes if n.op not in ('placeholder', 'get_attr'))
    if (positions_ph := _find_placeholder(graph, 'positions')) is not None:
        first.prepend(positions_ph)
    with graph.graph.inserting_before(first):
        context = graph.graph.placeholder('state_context')
    for node in graph.graph.nodes:
        if (idx := _kernel_index(node)) is None:
            continue
        reference, spec = graph.get_submodule(node.target), specs[idx]
        if spec['kind'] in ('norm', 'mlp', 'dense_mlp'):
            graph.set_submodule(node.target, model.get_submodule(spec['source']))
            continue
        if spec['kind'] == 'attention':
            adapter = _TensorAttention(model.get_submodule(spec['source']), spec, node.name, reference)
        elif isinstance(reference, ScanReference):
            adapter = _TensorScan(reference, node.name, spec['state_contract'])
        else:
            raise ValueError('token-stream region has no tensor state adapter')
        graph.set_submodule(node.target, adapter)
        node.args = (*node.args, context)
    graph = _finalize_graph(graph)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    buffers = dict(model.named_buffers(remove_duplicate=False))
    original_parameters = {id(v) for v in parameters.values()}
    for name, value in list(graph.named_parameters(remove_duplicate=False)):
        if id(value) in original_parameters:
            continue
        if name not in parameters or parameters[name].shape != value.shape:
            raise ValueError(f'token-stream parameter has no source binding: {name}')
        owner, _, leaf = name.rpartition('.')
        graph.get_submodule(owner).register_parameter(leaf, parameters[name])
    for name, _ in list(graph.named_buffers(remove_duplicate=False)):
        if name in buffers:
            owner, _, leaf = name.rpartition('.')
            graph.get_submodule(owner).register_buffer(leaf, buffers[name])
    with torch.no_grad():
        output = model(example)
    _check(not isinstance(output, torch.Tensor) or output.ndim != 2 or output.shape[0] != example.numel(),
           'source must return a token-by-vocabulary tensor')
    config = PretrainedConfig(vocab_size=output.shape[-1], is_decoder=True, is_encoder_decoder=False,
                              pad_token_id=pad_token_id, eos_token_id=eos_token_id, use_cache=True)
    return TokenStreamModel(graph, config, specs, max_length)

@contextmanager
def _bounded_rope_capture(model, max_length):
    from transformers.modeling_rope_utils import dynamic_rope_update

    decorator_code = dynamic_rope_update(lambda *args: None).__code__
    changed = []
    try:
        for module in model.modules():
            limit = getattr(module, "original_max_seq_len", 0)
            current, original = getattr(module, "inv_freq", None), getattr(module, "original_inv_freq", None)
            if (getattr(module, "rope_type", None) != "dynamic" or not 0 < max_length <= limit
                    or getattr(module, "max_seq_len_cached", None) != limit
                    or not isinstance(current, torch.Tensor) or not isinstance(original, torch.Tensor)
                    or not torch.equal(current, original)):
                continue
            fn = getattr(module.forward, "__func__", module.forward)
            while fn is not None and getattr(fn, "__code__", None) is not decorator_code:
                fn = getattr(fn, "__wrapped__", None)
            if fn is not None:
                changed.append((module, module.__dict__.get("forward")))
                module.forward = MethodType(fn.__wrapped__, module)
        yield
    finally:
        for module, previous in reversed(changed):
            delattr(module, "forward") if previous is None else setattr(module, "forward", previous)

