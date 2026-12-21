"""Native replay/program wrappers, sparse indexers, SparseProgram, and synthesize()."""
from __future__ import annotations
import copy
from functools import reduce
import operator

import torch
from torch import nn
from torch.fx import GraphModule
from torch.fx.graph import CodeGen
from torch.nn import functional as F

from infergen.compiler.capture.algebra_core import Unsupported
from infergen.compiler.region import binding
from infergen.ir import SequenceProgram
from infergen.state import SnapshotProgram


_OPT_IN_MSG = 'Unverified floating-point regrouping; research execution requires explicit opt-in'

def _require_opt_in(allow, msg=_OPT_IN_MSG):
    if not allow:
        raise ArithmeticError(msg)

def _check_finite(t, err, msg):
    if not isinstance(t, torch.Tensor) or not torch.isfinite(t).all().item():
        raise err(msg)

def _select_output(result, path, strict=True):
    for key in path:
        if strict and isinstance(result, torch.Tensor):
            raise ValueError('output_path must select a Tensor leaf, not index its elements')
        result = getattr(result, key) if isinstance(key, str) and not isinstance(result, dict) else result[key]
    if strict and not isinstance(result, torch.Tensor):
        raise ValueError('output_path must select one Tensor leaf')
    return result

def _retention_report(committed, size, items, *, recoverability='truncatable', length_bound_items=()):
    return dict(items=items, committed=committed, retained_bytes=size, demand_bound_bytes=size, peak_bytes=size,
                bounded=False, recoverability=recoverability, truncatable=recoverability == 'truncatable',
                block=None, block_items=[], length_bound_items=list(length_bound_items))

def _check_native_chunk(tokens, input_shape, input_axis, msg):
    if (not isinstance(tokens, torch.Tensor) or tokens.ndim != len(input_shape) or not tokens.is_contiguous()
            or any(tokens.shape[i] != size for i, size in enumerate(input_shape) if i != input_axis)):
        raise ValueError(msg)

def _cat_dim(prev, cur, dim): return cur if prev is None else torch.cat((prev, cur), dim)
def _rope_theta(config, default=10000.0): return (getattr(config, 'rope_parameters', None) or {}).get('rope_theta', getattr(config, 'rope_theta', default))
def _get_attr(root, target): return reduce(getattr, target.split('.'), root)
def _causal_keep(length, positions, device): return torch.arange(length, device=device)[None, None, None, :] <= positions[:, None, :, None]
def _additive_mask(keep, dtype): return torch.zeros(keep.shape, dtype=dtype, device=keep.device).masked_fill(~keep, torch.finfo(dtype).min)
def _partial_rotary(t, rd, c, s): return torch.cat((rotary(t[..., :rd], c, s), t[..., rd:]), -1)

class NativeReplayProgram(SnapshotProgram):
    _shallow_clone = True
    def __init__(self, module, example, input_axis, output_axis, args, kwargs,
                 output_path, max_length=None, reason='derived synthesis declined', assume_causal=False):
        self.module, self.example = module, example.detach().clone(memory_format=torch.contiguous_format)
        self.input_axis, self.output_axis = input_axis, output_axis
        self.fixed_args, self.fixed_kwargs, self.output_path = args, kwargs, output_path
        self.input_shape, self.max_length = tuple(self.example.shape), max_length
        self.position_limit = max_length if max_length is not None else 2**63 - 1
        self.reason, self._assume_causal = reason, bool(assume_causal)
        self.reset()
    def reset(self):
        self.history, self.position = (self.example[:0].clone() if self.input_axis == 0 else None), 0
        self._reset_recovery()
    def _snapshot_state(self): return dict(position=self.position, history=self.history)
    def _load_recovery_state(self, state): self.position, self.history = state['position'], state['history']
    def retained_tensors(self): return [] if self.history is None else [self.history]
    def _select(self, result): return _select_output(result, self.output_path)
    def retention(self, committed=None):
        committed = self.position if committed is None else committed
        size = committed * (self.example.numel() // self.example.shape[self.input_axis]) * self.example.element_size()
        return _retention_report(committed, size, [dict(item='input_prefix', kind='input_prefix', retained_bytes=size, bounded=False, truncatable=True)])
    def truncate(self, length):
        if type(length) is not int or not 0 <= length <= self.position:
            raise ValueError('Native replay truncation requires an existing prefix')
        if self.history is not None:
            self.history = self.history.narrow(self.input_axis, 0, length).clone()
        self.position = length
        return self
    def _slice_prefix(self, prefix_len):
        slice_one = lambda v: v.narrow(self.input_axis, 0, prefix_len) if isinstance(v, torch.Tensor) and v.ndim == self.example.ndim and v.shape[self.input_axis] >= prefix_len else v
        return tuple(slice_one(v) for v in self.fixed_args), {k: slice_one(v) for k, v in self.fixed_kwargs.items()}
    def _eval_prefix(self, hist, pos, chunk):
        prefix = chunk if pos == 0 else torch.cat([hist, chunk], dim=self.input_axis)
        args, kwargs = self._slice_prefix(pos + chunk.shape[self.input_axis])
        return prefix, self._select(self.module(prefix, *args, **kwargs))
    def append(self, tokens, *, allow_unverified_numerics=False):
        _check_native_chunk(tokens, self.input_shape, self.input_axis, 'Expected a contiguous native chunk with unchanged static dimensions')
        if self.position + tokens.shape[self.input_axis] > self.position_limit:
            raise ValueError('Prefix exceeds the declared length domain')
        with torch.inference_mode(False), torch.no_grad():
            owned = tokens.detach().clone(memory_format=torch.contiguous_format)
            _check_finite(owned, ValueError, 'Nonfinite input outside the research numerical domain')
            n_new = owned.shape[self.input_axis]
            if self._assume_causal and n_new > 1:
                prefix, result = self._eval_prefix(self.history, self.position, owned)
                if result.shape[self.output_axis] == self.position + n_new:
                    output = result.narrow(self.output_axis, self.position, n_new).clone()
                    _check_finite(output, ArithmeticError, 'Nonfinite source output')
                    self.history, self.position = prefix, self.position + n_new
                    return output
            rows, history, position = [], self.history, self.position
            for step in range(n_new):
                prefix, result = self._eval_prefix(history, position, owned.narrow(self.input_axis, step, 1))
                value = result.narrow(self.output_axis, prefix.shape[self.input_axis] - 1, 1)
                _check_finite(value, ArithmeticError, 'Nonfinite source output')
                rows.append(value.clone())
                history, position = prefix, position + 1
            output = torch.cat(rows, dim=self.output_axis)
            self.history, self.position = history, position
            return output
    def describe(self):
        return {
            'schedule': [], 'mode': 'replay', 'boundary': 'native', 'reason': self.reason,
            'input_shape': self.input_shape, 'input_dtype': str(self.example.dtype),
            'output_semantics': 'one selected output row per committed prefix',
            'length_domain': {'singleton': 1, 'dynamic_min': 2, 'dynamic_max': self.max_length},
            'position_metadata': {'committed_tokens': self.position, 'limit': self.position_limit},
            'history_storage': 'the retained raw input prefix; no derived state',
            'cost_per_step': 'O(T) source Forward over the full prefix; no history reuse',
            'numerics': 'the source Forward itself, executed unmodified',
            'native_boundary': {'input_time_axis': self.input_axis, 'output_time_axis': self.output_axis,
                                'call': 'original Module(prefix, *sliced_args, **sliced_kwargs)',
                                'extra_inputs': 'any live tensor sharing the time axis is sliced to the same prefix', 'output_path': self.output_path},
            'scope': 'batch lanes, non-leading time axes, multiple live inputs'}

def synthesize_native_replay(module, example, input_axis, output_axis, args, kwargs,
                             output_path, max_length=None, reason='derived synthesis declined', assume_causal=False):
    program = NativeReplayProgram(module, example, input_axis, output_axis, args, kwargs, output_path, max_length=max_length, reason=reason, assume_causal=assume_causal)
    with torch.no_grad():
        s_args, s_kwargs = program._slice_prefix(example.shape[input_axis])
        probe = program._select(module(example, *s_args, **s_kwargs))
    if not isinstance(probe, torch.Tensor) or not probe.shape[output_axis] >= 1:
        raise ValueError('Source Forward must return a tensor along the declared output axis')
    return program

class ForwardBoundary(nn.Module):
    def __init__(self, module, input_axis, output_axis, args, kwargs, output_path):
        super().__init__()
        self.source, self.training = module, module.training
        self.input_axis, self.output_axis, self.fixed_args, self.fixed_kwargs, self.output_path = input_axis, output_axis, args, kwargs, output_path
    def forward(self, stream):
        return _select_output(self.source(stream.movedim(0, self.input_axis).contiguous(), *self.fixed_args, **self.fixed_kwargs), self.output_path).movedim(self.output_axis, 0)

class NativeProgram(SequenceProgram):
    def __init__(self, program, example, input_axis, output_axis, output_path):
        self.program, self.input_axis, self.output_axis = program, input_axis, output_axis
        self.input_shape, self.output_path = tuple(example.shape), output_path
        self._boundary_binding = binding((self.input_axis, self.output_axis, self.input_shape, self.output_path))
    states = property(lambda self: self.program.states)
    position = property(lambda self: self.program.position)
    def to(self, device=None, dtype=None):
        self.program.to(device=device, dtype=dtype)
        return self

    def reset(self): return self.program.reset()
    def snapshot(self): return self.program.snapshot()
    def restore(self, snapshot): return self.program.restore(snapshot)
    def retention(self, committed=None): return self.program.retention(committed)
    def retained_tensors(self): return self.program.retained_tensors()
    def clone(self):
        result = copy.copy(self)
        result.program = self.program.clone()
        return result
    def truncate(self, length):
        self.program.truncate(length)
        return self
    def compile_executor(self, example=None, **kwargs):
        if hasattr(self.program, 'compile_executor'):
            ex = None if example is None else example.movedim(self.input_axis, 0).contiguous()
            return self.program.compile_executor(ex, **kwargs)
        return False
    def append(self, tokens, *, allow_unverified_numerics=False):
        _require_opt_in(allow_unverified_numerics)
        if binding((self.input_axis, self.output_axis, self.input_shape, self.output_path)) != self._boundary_binding:
            raise ValueError('Captured native boundary configuration changed')
        _check_native_chunk(tokens, self.input_shape, self.input_axis, 'Expected a contiguous native input chunk with unchanged static dimensions')
        return self.program.append(tokens.movedim(self.input_axis, 0).contiguous(), allow_unverified_numerics=allow_unverified_numerics).movedim(0, self.output_axis)
    def describe(self):
        desc = self.program.describe()
        desc['boundary'] = 'native'
        desc['native_boundary'] = {
            'input_time_axis': self.input_axis, 'output_time_axis': self.output_axis,
            'input_static_shape': [None if i == self.input_axis else size for i, size in enumerate(self.input_shape)],
            'output_path': self.output_path, 'call': 'original Module(first live Tensor, *fixed_args, **fixed_kwargs)',
            'reference': 'selected Tensor leaf of the complete original Forward at each prefix, along its declared output time axis',
            'binding': 'original Module tree and fixed call values remain in the captured source contract',
            'layout': 'contiguous native input; canonical leading-time transport preserves all static lanes'}
        return desc

def synthesize_native(module: nn.Module, example: torch.Tensor, term_budget: int, max_length: int | None, input_time_axis: int,
                      output_time_axis: int, forward_args: tuple, forward_kwargs: dict | None, output_path: tuple, external_libraries: tuple[str, ...] = ()) -> NativeProgram:
    from infergen.compiler.program import synthesize_stream
    from infergen.acceleration import primitives as gated_delta
    if (not isinstance(example, torch.Tensor) or example.ndim < 1 or type(input_time_axis) is not int
            or not -example.ndim <= input_time_axis < example.ndim or type(output_time_axis) is not int
            or type(forward_args) is not tuple or type(forward_kwargs) is not dict or type(output_path) is not tuple
            or any(type(k) not in (int, str) for k in output_path) or not example.is_contiguous()
            or example.storage_offset() != 0 or any(type(k) is not str for k in forward_kwargs)):
        raise Unsupported('Native entry needs one contiguous Tensor, declared integer axes, fixed tuple/dict call values and a tuple output path')
    input_axis = input_time_axis % example.ndim
    boundary = ForwardBoundary(module, input_axis, output_time_axis, forward_args, forward_kwargs, output_path)
    program = synthesize_stream(boundary, example.movedim(input_axis, 0).contiguous(), term_budget,
                                max_length=max_length, native=True, external_libraries=external_libraries, boundaries=gated_delta)
    return NativeProgram(program, example, input_axis, output_time_axis % program.output.meta['val'].ndim, output_path)

def synthesize_native_with_fallback(module, example, term_budget, max_length, input_time_axis,
                                    output_time_axis, forward_args, forward_kwargs, output_path,
                                    derived_only=False, external_libraries=()):
    try:
        return synthesize_native(module, example, term_budget, max_length, input_time_axis, output_time_axis,
                                 forward_args, forward_kwargs, output_path, external_libraries=external_libraries)
    except Unsupported as declined:
        if derived_only:
            raise
        return synthesize_native_replay(
            module, example, input_time_axis % example.ndim, output_time_axis % example.ndim,
            forward_args, forward_kwargs, output_path, max_length=max_length, reason=f'derived native synthesis declined: {declined}')

class RMSMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight = nn.Parameter(source.weight.detach().clone())
        self.eps, self.centered = getattr(source, 'variance_epsilon', getattr(source, 'eps', None)), not hasattr(source, 'variance_epsilon')
    def forward(self, x):
        v = x.float()
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps)
        return (v * (1.0 + self.weight.float())).to(x.dtype) if self.centered else self.weight * v.to(x.dtype)

def _clone_module_shell(mod):
    memo = {id(t): t for t in (*mod.parameters(), *mod.buffers())}
    return copy.deepcopy(mod, memo)

def copy_math(source): return _clone_module_shell(source) if isinstance(source, (nn.Linear, nn.LayerNorm)) else RMSMath(source)

def rotary(x, cos, sin, interleaved=False):
    if interleaved:
        cos, sin = cos[..., :cos.shape[-1] // 2], sin[..., :sin.shape[-1] // 2]
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin

class TokenIndexer(nn.Module):
    def __init__(self, source, *, interleaved=False, tail=False, scale_weights=False):
        super().__init__()
        for name in ('wq_b', 'wk', 'k_norm', 'weights_proj'):
            setattr(self, name, copy_math(getattr(source, name)))
        self.heads, self.dim, self.rope_dim, self.topk = source.n_heads, source.head_dim, source.qk_rope_head_dim, source.index_topk
        self.interleaved, self.tail, self.scale_weights = interleaved, tail, scale_weights
    def project(self, x, residual, cos, sin):
        q = self.wq_b(residual).view(*x.shape[:-1], self.heads, self.dim)
        k = self.k_norm(self.wk(x).to(self.k_norm.weight.dtype)).to(x.dtype).unsqueeze(2)
        c, s = cos.unsqueeze(2), sin.unsqueeze(2)
        def apply_rope(t):
            if self.tail:
                p, r = t.split((self.dim - self.rope_dim, self.rope_dim), -1)
                return torch.cat((p, rotary(r, c, s, self.interleaved)), -1)
            r, p = t.split((self.rope_dim, self.dim - self.rope_dim), -1)
            return torch.cat((rotary(r, c, s, self.interleaved), p), -1)
        q, k = apply_rope(q), apply_rope(k).squeeze(2)
        weights = self.weights_proj(x.to(self.weights_proj.weight.dtype)).float() * self.heads**-0.5
        return q, k, (weights * self.dim**-0.5 if self.scale_weights else weights)
    def select(self, q, keys, weights, mask):
        scores = torch.matmul(q.float(), keys.transpose(-1, -2).float().unsqueeze(1))
        if not self.scale_weights:
            scores = scores * self.dim**-0.5
        scores = torch.matmul(weights.unsqueeze(-2), F.relu(scores)).squeeze(-2)
        scores = scores.masked_fill(~mask, float('-inf')) if mask.dtype == torch.bool else scores + mask
        return scores.topk(min(self.topk, keys.shape[1]), dim=-1).indices.to(torch.int32)
    def forward(self, x, residual, cos, sin, mask, keys=None):
        q, k, weights = self.project(x, residual, cos, sin)
        keys = _cat_dim(keys, k, 1)
        return self.select(q, keys, weights, mask), keys

class BlockIndexer(nn.Module):
    def __init__(self, source):
        super().__init__()
        for name in ('q_proj', 'k_proj', 'q_norm', 'k_norm'):
            setattr(self, name, copy_math(getattr(source, name)))
        self.heads, self.dim, self.query_heads = source.num_heads, source.head_dim, source.config.num_attention_heads
        self.block_size, self.topk, self.local = source.block_size, source.topk_blocks, source.local_blocks
    def project(self, x, cos, sin):
        q = self.q_norm(self.q_proj(x).view(*x.shape[:-1], self.heads, self.dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(*x.shape[:-1], 1, self.dim)).transpose(1, 2)
        rd = min(cos.shape[-1], self.dim)
        c, s = cos[..., :rd].unsqueeze(1), sin[..., :rd].unsqueeze(1)
        return _partial_rotary(q, rd, c, s), _partial_rotary(k, rd, c, s)
    def select(self, q, keys, positions):
        length = keys.shape[2]
        blocks = (length + self.block_size - 1) // self.block_size
        scores = torch.matmul(q.float(), keys.float().transpose(-1, -2)).masked_fill(~_causal_keep(length, positions, q.device), float('-inf'))
        scores = F.pad(scores, (0, blocks * self.block_size - length), value=float('-inf')).view(*scores.shape[:-1], blocks, self.block_size).amax(-1)
        if self.local:
            ids = (positions[..., None] // self.block_size - torch.arange(self.local, device=q.device)).clamp_min(0)
            scores = scores.scatter(-1, ids.unsqueeze(1).expand(-1, self.heads, -1, -1), float('inf'))
        values, ids = scores.topk(min(self.topk, blocks), -1)
        return ids.masked_fill(values == float('-inf'), -1)
    def mask(self, ids, length, positions, dtype, causal=None):
        blocks = (length + self.block_size - 1) // self.block_size
        keep = torch.zeros((*ids.shape[:-1], blocks + 1), dtype=torch.bool, device=ids.device).scatter(-1, ids.masked_fill(ids < 0, blocks), True)[..., :blocks]
        keep = keep.repeat_interleave(self.block_size, -1)[..., :length].repeat_interleave(self.query_heads // self.heads, 1)
        causal = _causal_keep(length, positions, ids.device) if causal is None else (causal == 0 if causal.dtype != torch.bool else causal)
        return _additive_mask(keep & causal, dtype)
    def forward(self, x, cos, sin, positions, keys=None):
        q, k = self.project(x, cos, sin)
        keys = _cat_dim(keys, k, 2)
        return self.select(q, keys, positions), keys

class SparseRegion(nn.Module):
    def __init__(self, source, *, interleaved=False, index_interleaved=False, tail=False, scale_weights=False):
        super().__init__()
        self.latent = hasattr(source, 'kv_a_proj_with_mqa')
        names = ('q_a_proj', 'q_a_layernorm', 'q_b_proj', 'kv_a_proj_with_mqa', 'kv_a_layernorm', 'kv_b_proj', 'o_proj') if self.latent else ('q_proj', 'k_proj', 'v_proj', 'q_norm', 'k_norm', 'o_proj')
        for name in names:
            setattr(self, name, copy_math(getattr(source, name)))
        self.heads, self.kv_heads, self.interleaved, self.scale = source.config.num_attention_heads, source.config.num_key_value_heads, interleaved, source.scaling
        if self.latent:
            self.rank, self.nope, self.rope_dim, self.value_dim = source.kv_lora_rank, source.qk_nope_head_dim, source.qk_rope_head_dim, source.v_head_dim
        else:
            self.dim = source.head_dim
        self.indexer = (None if getattr(source, 'indexer', None) is None else
                        TokenIndexer(source.indexer, interleaved=index_interleaved, tail=tail, scale_weights=scale_weights) if self.latent else BlockIndexer(source.indexer))
        if hasattr(source, 'gate_proj'):
            self.gate_proj = _clone_module_shell(source.gate_proj)
        if hasattr(source, 'sinks'):
            self.sinks = nn.Parameter(source.sinks.detach().clone())
    def forward(self, x, cos, sin, positions, mask, state=None, selection=None):
        batch, length, _ = x.shape
        previous = (None, None, None) if state is None else state
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        if self.latent:
            residual = self.q_a_layernorm(self.q_a_proj(x))
            qp, qr = self.q_b_proj(residual).view(batch, length, self.heads, self.nope + self.rope_dim).transpose(1, 2).split((self.nope, self.rope_dim), -1)
            latent, kr = self.kv_a_proj_with_mqa(x).split((self.rank, self.rope_dim), -1)
            latent = _cat_dim(previous[0], self.kv_a_layernorm(latent).view(batch, 1, length, self.rank), 2)
            kr = _cat_dim(previous[1], rotary(kr.view(batch, 1, length, self.rope_dim), c, s, self.interleaved), 2)
            kp, values = self.kv_b_proj(latent).view(batch, -1, self.heads, self.nope + self.value_dim).transpose(1, 2).split((self.nope, self.value_dim), -1)
            keys, q = torch.cat((kp, kr.expand(-1, self.heads, -1, -1)), -1), torch.cat((qp, rotary(qr, c, s, self.interleaved)), -1)
            if self.indexer is not None:
                selection, idx = self.indexer(x, residual, cos, sin, mask[:, 0], previous[2])
            else:
                idx = None
                if selection is None:
                    if not getattr(self, 'selection_all', False):
                        raise ValueError('shared sparse region requires a producer selection')
                    selection = torch.arange(keys.shape[2], device=x.device, dtype=torch.int32).view(1, 1, -1).expand(batch, length, -1)
            excluded = torch.ones((batch, length, keys.shape[2]), device=x.device, dtype=torch.bool).scatter(-1, selection.long(), False).unsqueeze(1)
            mask = mask & ~excluded if mask.dtype == torch.bool else mask.masked_fill(excluded, torch.finfo(x.dtype).min)
            state = (latent, kr, idx)
        else:
            q = self.q_norm(self.q_proj(x).view(batch, length, self.heads, self.dim)).transpose(1, 2)
            keys = self.k_norm(self.k_proj(x).view(batch, length, self.kv_heads, self.dim)).transpose(1, 2)
            values = _cat_dim(previous[1], self.v_proj(x).view(batch, length, self.kv_heads, self.dim).transpose(1, 2), 2)
            rd = cos.shape[-1]
            q, keys = _partial_rotary(q, rd, c, s), _cat_dim(previous[0], _partial_rotary(keys, rd, c, s), 2)
            if self.indexer is not None:
                selection, idx = self.indexer(x, cos, sin, positions, previous[2])
                mask = self.indexer.mask(selection, keys.shape[2], positions, q.dtype, mask)
            else:
                idx = None
            state = (keys, values, idx)
            keys, values = keys.repeat_interleave(self.heads // self.kv_heads, 1), values.repeat_interleave(self.heads // self.kv_heads, 1)
        if hasattr(self, 'sinks'):
            logits = torch.cat((torch.matmul(q, keys.transpose(-1, -2)) * self.scale + mask, self.sinks.view(1, -1, 1, 1).expand(batch, -1, length, -1)), -1)
            out = torch.matmul((logits - logits.max(-1, keepdim=True).values).softmax(-1)[..., :-1].to(values.dtype), values)
        else:
            out = F.scaled_dot_product_attention(q, keys, values, mask, scale=self.scale)
        out = out.transpose(1, 2).contiguous()
        if hasattr(self, 'gate_proj'):
            out = out * self.gate_proj(x).view_as(out).sigmoid()
        return self.o_proj(out.reshape(batch, length, -1)), selection, state

class _Context:
    def __init__(self): self.states, self.pending, self.lane = {}, {}, 0

class _SparseStep(nn.Module):
    def __init__(self, source, spec, index, context):
        super().__init__()
        mode = spec.get('index_mode', 'group_block_topk')
        self.math = SparseRegion(source, interleaved=mode in ('learned_token_topk', 'interleaved_token_topk'),
                                 index_interleaved=mode == 'interleaved_token_topk', tail=mode == 'tail_token_topk', scale_weights=mode == 'tail_token_topk')
        self.math.selection_all = spec.get('selection_all', False)
        self.spec, self.index, self.context = spec, index, context
        self.rotary_dim = self.math.rope_dim if self.math.latent else spec.get('rotary_dim', self.math.dim)
        self.theta = spec['config']['rope_parameters']['rope_theta'] if 'config' in spec else spec['rope_theta']
    def forward(self, x, positions, selection=None):
        unbatched = x.ndim == 2
        x, positions = (x.unsqueeze(0) if unbatched else x), positions.reshape(1, -1)
        inv = 1.0 / self.theta**(torch.arange(0, self.rotary_dim, 2, device=x.device).float() / self.rotary_dim)
        angles = torch.cat((positions.float().unsqueeze(-1) * inv,) * 2, -1)
        mask = _additive_mask(_causal_keep(int(positions[0, -1]) + 1, positions, x.device), x.dtype)
        key = (self.index, self.context.lane)
        value, selection, state = self.math(x, angles.cos().to(x.dtype), angles.sin().to(x.dtype), positions, mask, self.context.pending.get(key), selection)
        self.context.pending[key] = state
        value = value.squeeze(0) if unbatched else value
        if self.spec.get('outputs'):
            outputs = dict(output=value, selection=selection)
            return tuple(outputs[name] for name in self.spec['outputs'])
        return value

class _MoE(nn.Module):
    def __init__(self, source, spec):
        super().__init__()
        from infergen.acceleration.specs import MoEMath as _MoEMath
        ref = _clone_module_shell(_MoEMath(source, spec['normalize'], topk_softmax=spec.get('routing_rule') == 'topk_softmax_packed_silu'))
        for name in ('gate', 'experts', 'shared_expert', 'shared_experts', 'post_mlp_layernorm'):
            setattr(self, name, getattr(ref, name))
        if ref.biased_selection and not getattr(ref, 'nested_biased', False):
            self.register_buffer('e_score_correction_bias', ref.e_score_correction_bias)
        if ref.shared_expert is not None:
            self.shared_expert_gate = ref.shared_expert_gate
        self.spec = spec
    def forward(self, x):
        from infergen.acceleration.specs import biased_weights, group_limited_weights
        shape, flat, s = x.shape, x.reshape(-1, x.shape[-1]), self.spec
        if s.get('routing_rule') == 'topk_softmax_packed_silu':
            selected, ids = self.gate(flat).float().topk(s['top_k'], -1)
            weights = selected.softmax(-1).to(flat.dtype)
        elif s.get('biased_selection'):
            weights, ids = biased_weights(self.gate, self.gate.e_score_correction_bias if s.get('nested_biased') else self.e_score_correction_bias, flat, s['top_k'])
        elif s.get('group_limited'):
            weights, ids = group_limited_weights(self.gate, flat)
        else:
            logits = self.gate(flat)
            weights, ids = logits.softmax(-1, dtype=torch.float32).topk(s['top_k'], -1)
            weights = (weights / weights.sum(-1, keepdim=True) if s['normalize'] else weights).to(logits.dtype)
        result = torch.zeros_like(flat)
        for expert in range(self.experts.gate_up_proj.shape[0]):
            tokens, ranks = torch.where(ids == expert)
            gate, up = F.linear(flat[tokens], self.experts.gate_up_proj[expert]).chunk(2, -1)
            if s.get('gate_limit') is not None:
                gate, up = gate.clamp(max=s['gate_limit']), up.clamp(min=-s['gate_limit'], max=s['gate_limit'])
            activated = F.silu(gate) * up if s.get('gate_alpha') is None else (up + 1.0) * (gate * torch.sigmoid(gate * s['gate_alpha']))
            result.index_add_(0, tokens, (F.linear(activated, self.experts.down_proj[expert]) * weights[tokens, ranks, None]).to(result.dtype))
        if s.get('nested_biased'):
            return (result * s['routed_scale'] + self.shared_experts(flat)).reshape(shape)
        if self.shared_expert is not None:
            result = result + self.shared_expert(flat) * self.shared_expert_gate(flat).sigmoid()
        result = result.reshape(shape)
        if self.shared_experts is not None:
            result = result + self.shared_experts(x)
        return self.post_mlp_layernorm(result) if self.post_mlp_layernorm is not None else result

class _SingleLane(nn.Module):
    def __init__(self, source, args, kwargs, path):
        super().__init__()
        self.source, self.args, self.kwargs, self.path = source, args, kwargs, path
    def forward(self, tokens): return _select_output(self.source(tokens.unsqueeze(0), *self.args, **self.kwargs), self.path, strict=False).squeeze(0)

class SparseProgram(SnapshotProgram):
    def __init__(self, graph, specs, context, example, max_length, batched):
        self.graph, self.specs, self.context = graph, specs, context
        self.input_shape, self.dtype, self.device = tuple(example.shape), example.dtype, example.device
        self.max_length, self.batched, self._weights = max_length, batched, self._weight_binding()
        self.reset()
    states = property(lambda self: self.context.states)
    def _weight_binding(self): return tuple((id(p), p._version, p.dtype, p.device, tuple(p.shape)) for p in (*self.graph.parameters(), *self.graph.buffers()))
    def __getstate__(self): return {k: v for k, v in self.__dict__.items() if k != '_weights'}
    def __setstate__(self, state):
        self.__dict__.update(state)
        self._weights = self._weight_binding()
    def reset(self):
        self.position = 0
        self._reset_recovery()
        self.context.states, self.context.pending = {}, {}
    def _snapshot_state(self): return dict(position=self.position, states=self.states)
    def _load_recovery_state(self, state): self.position, self.context.states, self.context.pending = state['position'], state['states'], {}
    def retained_tensors(self): return [value for state in self.states.values() for value in state if isinstance(value, torch.Tensor)]
    def retention(self, committed=None):
        committed = self.position if committed is None else committed
        if type(committed) is not int or not 0 <= committed <= self.max_length:
            raise ValueError('Retention length is outside the sparse plan domain')
        items, lanes = [], (self.input_shape[0] if self.batched else 1)
        for name, module in self.graph.named_children():
            if not isinstance(module, _SparseStep):
                continue
            math = module.math
            width = (math.rank + math.rope_dim if math.latent else 2 * math.kv_heads * math.dim) + (math.indexer.dim if math.indexer is not None else 0)
            size = next(math.parameters()).element_size() * width * committed * lanes
            items.append(dict(item=name, kind=module.spec['kind'], retained_bytes=size, bytes=size, demand_bound_bytes=size,
                              bounded=False, truncatable=True, truncation='rows', frontier_rows={'state': ('prefix', committed, None)}))
        return _retention_report(committed, sum(item['retained_bytes'] for item in items), items)
    def truncate(self, length):
        if type(length) is not int or not 0 <= length <= self.position:
            raise ValueError('Sparse truncation requires an existing prefix')
        states = {}
        for (index, lane), state in self.states.items():
            region = self.graph.get_submodule(f'kernels_{index}').math
            states[index, lane] = tuple(v.narrow(1 if region.latent and i == 2 else 2, 0, length) if v is not None else None for i, v in enumerate(state))
        self.context.states, self.context.pending, self.position = states, {}, length
    def append(self, tokens, *, allow_unverified_numerics=False):
        _require_opt_in(allow_unverified_numerics)
        if self._weight_binding() != self._weights:
            raise ValueError('Captured sparse plan weights changed')
        if (not isinstance(tokens, torch.Tensor) or not tokens.is_contiguous() or tokens.dtype != self.dtype or tokens.device != self.device
                or tokens.ndim != len(self.input_shape) or self.batched and tokens.shape[0] != self.input_shape[0]):
            raise ValueError('Sparse plan requires contiguous token lanes with unchanged dtype, device and batch')
        count = tokens.shape[1] if self.batched else tokens.shape[0]
        if not count or self.position + count > self.max_length:
            raise ValueError('Prefix exceeds the declared sparse plan length domain or is empty')
        inputs, outputs = (tokens if self.batched else tokens.unsqueeze(0)), []
        self.context.pending = dict(self.context.states)
        try:
            with torch.inference_mode(False), torch.no_grad():
                for lane, values in enumerate(inputs):
                    self.context.lane, rows = lane, []
                    for step in range(count):
                        value = self.graph(values[step:step + 1], torch.tensor([self.position + step], device=tokens.device))
                        _check_finite(value, ArithmeticError, 'Nonfinite sparse plan output')
                        rows.append(value)
                    outputs.append(torch.cat(rows, 0))
        except BaseException:
            self.context.pending = {}
            raise
        self.context.states, self.context.pending, self.position = self.context.pending, {}, self.position + count
        return torch.stack(outputs, 0) if self.batched else outputs[0]
    def describe(self):
        return dict(
            mode='derived', executor='torch', engine_required=False,
            schedule=[dict(node=f'kernels_{i}', kind=s['kind'], dynamic_region=s['kind'] in ('sparse_attention', 'attention'),
                           state='compressed latent KV and index keys' if 'config' in s and 'kv_lora_rank' in s['config']
                                 else 'projected KV and index keys' if s['kind'] == 'attention' or s.get('index_mode') == 'group_block_topk' else None)
                      for i, s in enumerate(self.specs)],
            position_metadata=dict(committed_tokens=self.position, limit=self.max_length),
            state_bytes=sum(t.numel() * t.element_size() for t in self.retained_tensors()),
            raw_input_history=False, batch_lanes=self.input_shape[0] if self.batched else 1,
            numerics='explicit research opt-in; compare against the same-batch source')

def candidate(source): return any(hasattr(m, 'indexer') and (hasattr(m, 'kv_a_proj_with_mqa') or hasattr(m, 'q_proj') and hasattr(m, 'k_proj')) for m in source.modules())

_SPARSE_LOCAL_OPS = frozenset({'aten.add.Tensor', 'aten.mul.Tensor', 'aten.mul.Scalar', 'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.embedding.default', 'aten.alias.default', 'aten.clone.default', 'aten.linear.default', 'aten.expand.default', 'aten.to.dtype', 'aten.to.dtype_layout'})

def synthesize(source, example, *, max_length, batched=False, args=(), kwargs=None, output_path=()):
    from infergen.acceleration.lowering import lower
    from infergen.acceleration.specs import NormMath, MLPMath, DenseMLPMath
    if max_length is None:
        raise ValueError('Sparse native synthesis requires a declared max_length')
    if not isinstance(example, torch.Tensor) or example.dtype != torch.int64 or example.ndim != (2 if batched else 1) or not example.is_contiguous():
        raise ValueError('Sparse native synthesis requires a contiguous int64 token stream or batch')
    compiler_source = _SingleLane(source, args, kwargs or {}, output_path) if batched else source
    config = next(m.config for m in source.modules() if hasattr(m, 'indexer') and hasattr(m, 'config'))
    specs, captured = lower(compiler_source, example[0] if batched else example, max_length=max_length,
                            rope_theta=_rope_theta(config), max_position=getattr(config, 'max_position_embeddings', max_length), fuse_residual_norm=False)
    for node in captured.graph.nodes:
        if node.op != 'call_function' or (node.target is operator.getitem and node.args[0].op == 'call_module'):
            continue
        target = str(node.target)
        if target not in _SPARSE_LOCAL_OPS:
            raise ValueError(f'Native sparse schedule needs a state rule for outer operation {node.target}')
        if target == 'aten.squeeze.dim' and isinstance(node.args[0].meta['val'].shape[node.args[1]], torch.SymInt):
            raise ValueError('Native sparse outer squeeze cannot remove the growing token axis')
        if target == 'aten.linear.default' and isinstance(node.args[0].meta['val'].shape[-1], torch.SymInt):
            raise ValueError('Native sparse outer linear cannot contract the growing token axis')
    root, context, graph = nn.Module(), _Context(), copy.deepcopy(captured.graph)
    builders = {
        'sparse_attention': lambda m, s, i: _SparseStep(m, s, i, context),
        'attention': lambda m, s, i: _SparseStep(m, s, i, context),
        'norm': lambda m, s, i: _clone_module_shell(NormMath(m, s['centered'], 'native' if s.get('layer_norm') else False)),
        'mlp': lambda m, s, i: _clone_module_shell(MLPMath(m, s['hidden_act'])),
        'moe': lambda m, s, i: _MoE(m, s), 'dense_mlp': lambda m, s, i: _clone_module_shell(DenseMLPMath(m)),
    }
    for i, spec in enumerate(specs):
        if spec['kind'] not in builders:
            raise ValueError('Native sparse schedule has an unimplemented local kind: ' + spec['kind'])
        root.add_module(f'kernels_{i}', builders[spec['kind']](compiler_source.get_submodule(spec['source']), spec, i))
    for i, node in enumerate(graph.nodes):
        if node.op == 'get_attr':
            value = _get_attr(captured, node.target)
            if not isinstance(value, torch.Tensor):
                raise ValueError('Native sparse graph retains non-tensor source state')
            root.register_buffer(f'weight_{i}', value.detach().clone())
            node.target = f'weight_{i}'
        elif node.op == 'output':
            node.args = (node.args[0][0],)
    graph.set_codegen(CodeGen())
    graph._tracer_cls = torch.fx.Tracer
    return SparseProgram(GraphModule(root, graph), specs, context, example, max_length, batched)

