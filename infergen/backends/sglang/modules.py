"""SGLang graph modules, SglangGraphModel, and output-head matching."""
from __future__ import annotations

import logging, os
from pathlib import Path

import torch
from torch import nn
from torch.fx import Node

from infergen.backends._fx_lower import (
    _DEFAULT_NOOP_TARGETS as _NOOP_TARGETS,
    _DEFAULT_TRANSPOSE_PAIRS as _TRANSPOSE_PAIRS,
    _DEFAULT_VIEW_TARGETS as _VIEW_TARGETS,
    dense_mlp_activation as _dense_mlp_activation,
    kernel_index as _call_index,
    resolve_attr as _resolve_attr,
    rope_config as _rope_config,
    unwrap_attr as _unwrap_attr,
)


logger = logging.getLogger(__name__)
ARCH = 'InferGenSglangDefault'

_GRAPH_TEMPLATE = '''"""{title}

Generated from a lowered FX graph by `infergen.backends.sglang`; regenerate rather than editing.
"""
import operator, os
from math import inf, nan
import torch
from torch import device
from infergen.backends.sglang import SglangGraphModel

SPEC = {spec}

class {name}(SglangGraphModel):
    """{name}: derived lowered-FX SGLang model module."""
    spec = SPEC

{graph_code}

EntryClass = {name}
'''

_CONTIGUOUS_OUTPUT_OPS = frozenset({
    'aten.add.Tensor', 'aten.sub.Tensor', 'aten.mul.Tensor', 'aten.mul.Scalar',
    'aten.div.Tensor', 'aten.div.Scalar', 'aten.neg.default', 'aten.silu.default',
    'aten.gelu.default', 'aten.relu.default', 'aten.tanh.default', 'aten.sigmoid.default',
    'aten.to.dtype', 'aten._to_copy.default', 'aten.clone.default', 'aten.contiguous.default',
    'aten.cat.default',
})
_RANK_AGNOSTIC_OPS = frozenset({
    'aten.add.Tensor', 'aten.sub.Tensor', 'aten.mul.Tensor', 'aten.mul.Scalar',
    'aten.div.Tensor', 'aten.div.Scalar', 'aten.neg.default', 'aten.silu.default',
    'aten.gelu.default', 'aten.relu.default', 'aten.tanh.default', 'aten.sigmoid.default',
    'aten.to.dtype', 'aten._to_copy.default', 'aten.alias.default', 'aten.clone.default',
    'aten.contiguous.default', 'aten.dropout.default',
})
_ATTN_MAPPED = set(
    'state_contract source width output_width head_dim value_head_dim rotary_dim heads kv_heads qk_norm qk_affine '
    'eps rope_neox rope_parameters rope_theta max_position projection_paths norm_names biases scale logits_soft_cap '
    'sliding_window mask_kind no_rope packed_conv1d source_aliases'.split())
_ATTN_NEUTRAL = {
    **dict.fromkeys('inverse_rope differential norm_post_rope norm_projection qk_centered '
                    'attention_sink named_kv complex_rope output_gate gate_per_head gate_bias rope_fp16_steps'.split(), False),
    **dict.fromkeys('packed_linear key_multiplier query_multiplier value_scale '
                    'position_scaling output_norm_eps dynamic_key_bias alibi_slopes arithmetic_layout'.split(), None),
    'kind': 'attention', 'output_projection': 'o_proj',
}
_DENSE_REQUIRED_KEYS = tuple(
    'query_heads num_layers kv_heads head_width hidden_size intermediate_size vocab_size rms_norm_eps '
    'rope_theta rope_scaling hidden_act attention_bias tie_word_embeddings max_position_embeddings qk_norm rope_neox'.split())

def _fail_if(cond, msg):
    if cond: raise ValueError(msg)

def _is_noop(node):
    return isinstance(node, Node) and str(node.target) in _NOOP_TARGETS and len(node.args) == 1 and not node.kwargs

def _strip_noop(node):
    while _is_noop(node): node = node.args[0]
    return node

def _get_attr(graph, node, refuse=None, *, unwrap=False):
    if unwrap:
        target, val = _unwrap_attr(graph, node, view_targets=(*_NOOP_TARGETS, *_VIEW_TARGETS))
        if target is not None:
            return target, val
    elif isinstance(node, Node) and node.op == 'get_attr':
        return node.target, _resolve_attr(graph, node.target)
    (refuse or (lambda m: _fail_if(True, m)))(f'expected parameter attribute, got {node}')

def _graph_placeholders(graph, refuse=None, msg=''):
    pos = [n for n in graph.graph.nodes if n.op == 'placeholder' and n.target == 'positions']
    tok = [n for n in graph.graph.nodes if n.op == 'placeholder' and n.target != 'positions']
    if len(pos) != 1 or len(tok) != 1:
        refuse(msg) if refuse else _fail_if(True, msg)
    return pos[0], tok[0]

def _strip_prefix(name, prefix='inner.'):
    return name.removeprefix(prefix) if prefix else name

def _all_aliases(graph, attr_name, stream_prefix='inner.'):
    names = [attr_name, *graph.meta.get('parameter_aliases', {}).get(attr_name, ())]
    return list(dict.fromkeys(_strip_prefix(n, stream_prefix) for n in names if n))

def _resolve_alias(graph, attr_name, suffix=None):
    if suffix is not None:
        for item in (attr_name, *graph.meta.get('parameter_aliases', {}).get(attr_name, ())):
            if item.endswith(suffix): return item.removeprefix('inner.')
    return attr_name.removeprefix('inner.')

def _is_standard_rmsnorm(spec, width, eps=None):
    return not (spec.get('layer_norm') or spec.get('centered') or spec.get('bias') or not spec.get('affine')
                or spec.get('affine_width') or spec['width'] != width or (eps is not None and spec['eps'] != eps))

def _write_package(out_dir, name, source, *, exist_ok=True, extra_files=None):
    package = Path(out_dir) / f'infergen_{name.lower()}'
    package.mkdir(parents=True, exist_ok=exist_ok)
    (package / '__init__.py').write_text('')
    path = package / 'model.py'
    path.write_text(source)
    for filename, content in (extra_files or {}).items():
        (package / filename).write_text(content)
    return package, path

def _apply_2d(x, fn):
    if x.ndim == 3:
        b, t, c = x.shape
        return fn(x.reshape(b * t, c)).view(b, t, -1)
    return fn(x)

class _SglangAttention(nn.Module):
    def __init__(self, layer_id, spec, defaults, quant_config=None, prefix=''):
        super().__init__()
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear
        from sglang.srt.layers.radix_attention import RadixAttention
        from sglang.srt.layers.rotary_embedding import get_rope
        from sglang.srt.models.utils import apply_qk_norm
        from sglang.srt.utils import add_prefix

        hidden, out_width = int(spec['width']), int(spec.get('output_width', spec['width']))
        heads, kv_heads, width = int(spec['heads']), int(spec['kv_heads']), int(spec['head_dim'])
        biases = set(spec.get('biases') or ())
        self.head_width, self.scaling = width, float(spec.get('scale') or (width ** -0.5))
        self.qk_norm = bool(spec.get('qk_norm', False))
        self._apply_qk_norm = apply_qk_norm if self.qk_norm else None
        if self.qk_norm:
            eps = float(spec['eps'] if spec.get('eps') is not None else defaults['rms_norm_eps'])
            self.q_norm, self.k_norm = RMSNorm(width, eps=eps), RMSNorm(width, eps=eps)
        self.qkv_proj = QKVParallelLinear(
            hidden, width, heads, kv_heads, bias=bool(biases & {'q_proj', 'k_proj', 'v_proj'}),
            quant_config=quant_config, prefix=add_prefix('qkv_proj', prefix))
        if self.qkv_proj.bias is not None:
            with torch.no_grad(): self.qkv_proj.bias.zero_()
        self.heads, self.kv_heads = self.qkv_proj.num_heads, self.qkv_proj.num_kv_heads
        self.q_size, self.kv_size = self.heads * width, self.kv_heads * width
        self._qkv_split = (self.q_size, self.kv_size, self.kv_size)
        self.o_proj = RowParallelLinear(
            heads * width, out_width, bias='o_proj' in biases, quant_config=quant_config,
            reduce_results=True, prefix=add_prefix('o_proj', prefix))
        if spec.get('no_rope'):
            self.rotary_emb = None
        else:
            rp = spec.get('rope_parameters') or None
            rope_scaling = rp if (rp and rp.get('rope_type')) else defaults.get('rope_scaling')
            self.rotary_emb = get_rope(
                width, rotary_dim=int(spec.get('rotary_dim', width)),
                max_position=int(spec.get('max_position') or defaults['max_position_embeddings']),
                base=float(spec.get('rope_theta') or defaults['rope_theta']),
                rope_scaling=rope_scaling, is_neox_style=bool(spec.get('rope_neox', True)))
        sw = spec.get('sliding_window')
        self.attn = RadixAttention(
            self.heads, width, self.scaling, num_kv_heads=self.kv_heads, layer_id=layer_id,
            logit_cap=float(spec.get('logits_soft_cap') or 0.0),
            sliding_window_size=(int(sw) - 1 if sw else -1), prefix=add_prefix('attn', prefix))

    def forward(self, hidden_states, positions, forward_batch):
        def _run(x):
            q, k, v = self.qkv_proj(x)[0].split(self._qkv_split, dim=-1)
            if self.qk_norm:
                q, k = self._apply_qk_norm(q=q, k=k, q_norm=self.q_norm, k_norm=self.k_norm, head_dim=self.head_width)
            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)
            return self.o_proj(self.attn(q, k, v, forward_batch))[0]
        return _apply_2d(hidden_states, _run)

class _SglangNorm(nn.Module):
    def __init__(self, spec):
        super().__init__()
        width, eps = int(spec['width']), float(spec['eps'])
        affine, has_bias = bool(spec.get('affine', True)), bool(spec.get('bias'))
        self._is_rms = not spec.get('layer_norm') and affine and not has_bias
        self._biased_rms = not spec.get('layer_norm') and has_bias
        if self._is_rms:
            from sglang.srt.layers.layernorm import RMSNorm
            self.norm = RMSNorm(width, eps=eps)
        elif spec.get('layer_norm'):
            self.norm = nn.LayerNorm(width, eps=eps, elementwise_affine=affine,
                                     bias=bool(spec.get('bias', True)))
        elif self._biased_rms:
            self.norm, self.eps = nn.Module(), eps
            if affine:
                self.norm.register_parameter('weight', nn.Parameter(torch.ones(width)))
            self.norm.register_parameter('bias', nn.Parameter(torch.zeros(width)))
        else:
            self.norm, self.eps = None, eps

    def _unaffined(self, x):
        out = (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        if self._biased_rms:
            if hasattr(self.norm, 'weight'):
                out = out * self.norm.weight
            out = out + self.norm.bias
        return out

    def forward(self, x, residual=None):
        if x.ndim != 2:
            shape = x.shape
            if residual is None:
                return self.forward(x.reshape(-1, shape[-1])).view(shape)
            out, res = self.forward(x.reshape(-1, shape[-1]), residual.reshape(-1, shape[-1]))
            return out.view(shape), res.view(shape)
        if self._is_rms:
            return self.norm(x, residual)
        fn = self._unaffined if (self.norm is None or self._biased_rms) else self.norm
        if residual is None:
            return fn(x)
        res = x + residual
        return fn(res), res

class _SglangMLP(nn.Module):
    def __init__(self, spec, quant_config=None, prefix=''):
        super().__init__()
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear
        from sglang.srt.utils import add_prefix

        hidden, inter = int(spec['width']), int(spec['intermediate'])
        biases, names = set(spec.get('biases') or ()), list(spec.get('mlp_names') or ('gate_proj', 'up_proj', 'down_proj'))
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden, [inter, inter], bias=bool(biases & {names[0], names[1], 'gate_proj', 'up_proj', 'gate_up_proj'}),
            quant_config=quant_config, prefix=add_prefix('gate_up_proj', prefix))
        if self.gate_up_proj.bias is not None:
            with torch.no_grad(): self.gate_up_proj.bias.zero_()
        self.down_proj = RowParallelLinear(
            inter, hidden, bias=bool(biases & {names[2], 'down_proj'}), quant_config=quant_config,
            reduce_results=True, prefix=add_prefix('down_proj', prefix))
        act = spec.get('hidden_act', 'silu')
        if act == 'silu':
            self.act_fn = SiluAndMul()
        elif act in ('gelu', 'gelu_tanh', 'gelu_pytorch_tanh'):
            from sglang.srt.layers.activation import GeluAndMul
            self.act_fn = GeluAndMul(approximate='tanh' if 'tanh' in act else 'none')
        else:
            raise NotImplementedError(f'unsupported SGLang gated MLP activation: {act}')

    def forward(self, x):
        return _apply_2d(x, lambda z: self.down_proj(self.act_fn(self.gate_up_proj(z)[0]))[0])

class _SglangDenseMLP(nn.Module):
    def __init__(self, spec, quant_config=None, prefix=''):
        super().__init__()
        from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
        from sglang.srt.utils import add_prefix

        hidden, inter, lm = int(spec['width']), int(spec['intermediate']), spec.get('linear_mlp') or {}
        self.up_proj = ColumnParallelLinear(
            hidden, inter, bias=bool(spec.get('up_bias', not lm)), gather_output=False,
            quant_config=quant_config, prefix=add_prefix('up_proj', prefix))
        self.down_proj = RowParallelLinear(
            inter, hidden, bias=bool(spec.get('down_bias', not lm)), input_is_parallel=True,
            quant_config=quant_config, reduce_results=True, prefix=add_prefix('down_proj', prefix))
        act = lm.get('activation', 'gelu_new')
        self.act_fn = _dense_mlp_activation(act, inplace=True)
        if self.act_fn is None:
            raise NotImplementedError(f'unsupported SGLang dense MLP activation: {act}')

    def forward(self, x):
        return _apply_2d(x, lambda z: self.down_proj(self.act_fn(self.up_proj(z)[0]))[0])

class _SglangShortConv(nn.Module):
    def __init__(self, layer_id, spec):
        super().__init__()
        from sglang.srt.layers.attention.mamba.causal_conv1d import causal_conv1d_fn, causal_conv1d_update
        from sglang.srt.model_executor.forward_context import get_attn_backend
        from sglang.srt.model_loader.weight_utils import sharded_weight_loader
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.utils import set_weight_attrs

        self.layer_id, self.channels, self.conv_kernel = layer_id, int(spec['channels']), int(spec['conv_width'])
        parallel = get_parallel()
        self.tp_size, self.tp_rank = parallel.tp_size, getattr(parallel, 'tp_rank', 0)
        _fail_if(self.channels % self.tp_size != 0, f'conv channels {self.channels} not divisible by tp_size {self.tp_size}')
        self.channels_per_part = self.channels // self.tp_size
        self.tp_start, self.tp_end = self.tp_rank * self.channels_per_part, (self.tp_rank + 1) * self.channels_per_part
        self.conv_weight = nn.Parameter(torch.empty(self.channels_per_part, self.conv_kernel))
        set_weight_attrs(self.conv_weight, {'weight_loader': sharded_weight_loader(0, parallel_group='tp')})
        if spec.get('conv_bias'):
            self.conv_bias = nn.Parameter(torch.empty(self.channels_per_part))
            set_weight_attrs(self.conv_bias, {'weight_loader': sharded_weight_loader(0, parallel_group='tp')})
        else:
            self.register_parameter('conv_bias', None)
        self._conv_fn, self._conv_upd, self._get_attn_backend = causal_conv1d_fn, causal_conv1d_update, get_attn_backend
        self._zero_copy_prefill = 2 <= self.conv_kernel <= 4
        if self.tp_size > 1:
            from sglang.srt.distributed import tensor_model_parallel_all_gather
            self._all_gather = tensor_model_parallel_all_gather
        else:
            self._all_gather = None

    def _run_conv(self, x_2d, forward_batch):
        meta = self._get_attn_backend().conv_state_metadata(self.layer_id, forward_batch)
        conv_state = meta.layer_cache.conv[0]
        if forward_batch.forward_mode.is_decode():
            return self._conv_upd(x_2d, conv_state, self.conv_weight, self.conv_bias,
                                  activation=None, conv_state_indices=meta.cache_indices)
        if x_2d.shape[0] == 0:
            return x_2d
        seq_lens_cpu = getattr(forward_batch, 'extend_seq_lens_cpu', None)
        qsl = meta.query_start_loc
        zero_copy = (
            self._zero_copy_prefill and x_2d.stride(0) != 1
            and isinstance(seq_lens_cpu, (list, tuple)) and seq_lens_cpu
            and qsl is not None and len(seq_lens_cpu) == qsl.shape[0] - 1
            and max(seq_lens_cpu) > 0
        )
        x_t = x_2d.transpose(0, 1) if zero_copy else x_2d.transpose(0, 1).contiguous()
        kw = {'seq_lens_cpu': seq_lens_cpu} if zero_copy else {}
        return self._conv_fn(
            x_t, self.conv_weight, self.conv_bias,
            query_start_loc=qsl, cache_indices=meta.cache_indices,
            has_initial_state=meta.has_initial_state, conv_states=conv_state,
            activation=None, **kw,
        ).transpose(0, 1)

    def forward(self, x, forward_batch):
        if forward_batch.forward_mode.is_idle(): return x
        def _run(z):
            x_local = z[:, self.tp_start:self.tp_end].contiguous() if self.tp_size > 1 else z
            out_local = self._run_conv(x_local, forward_batch)
            return self._all_gather(out_local, dim=-1) if self.tp_size > 1 else out_local
        return _apply_2d(x, _run)

class _SglangGatedShortConv(_SglangShortConv):
    def __init__(self, layer_id, spec, quant_config=None, prefix=''):
        super().__init__(layer_id, spec)
        from sglang.srt.layers.linear import MergedColumnParallelLinear, RowParallelLinear
        from sglang.srt.utils import add_prefix

        h_in, h_out, ch = int(spec['hidden_in']), int(spec['hidden_out']), self.channels
        self.pre_a, self.pre_b = spec['pre_indices']
        self.post_idx = spec['post_index']
        self.in_proj = MergedColumnParallelLinear(
            h_in, [ch, ch, ch], bias=bool(spec.get('in_bias')),
            quant_config=quant_config, prefix=add_prefix('in_proj', prefix))
        self.out_proj = RowParallelLinear(
            ch, h_out, bias=bool(spec.get('out_bias')), input_is_parallel=True,
            quant_config=quant_config, prefix=add_prefix('out_proj', prefix))

    def forward(self, hidden_states, forward_batch):
        if forward_batch.forward_mode.is_idle(): return hidden_states
        def _run(z):
            parts = self.in_proj(z)[0].chunk(3, dim=-1)
            conv_out = self._run_conv(parts[self.pre_a] * parts[self.pre_b], forward_batch)
            gated = conv_out.mul_(parts[self.post_idx]) if conv_out.is_contiguous() else conv_out * parts[self.post_idx]
            return self.out_proj(gated)[0]
        return _apply_2d(hidden_states, _run)

class SglangGraphModel(nn.Module):
    """Generic SGLang runtime executing any InferGen lowered FX graph."""

    fall_back_to_pt_during_load = False

    def __init__(self, config, quant_config=None, prefix=''):
        super().__init__()
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
        from sglang.srt.utils import add_prefix

        if marker := os.environ.get('INFERGEN_SGLANG_MARKER'):
            with open(marker, 'a') as handle: handle.write(f'{type(self).__name__}\n')
        spec = self.spec
        self.config, self.quant_config = config, quant_config
        self._keep_batch_dim = bool(spec.get('keep_batch_dim', False))
        self.num_attention_layers = int(spec['num_attention_layers'])
        self.num_conv_layers = int(spec.get('num_conv_layers', 0))
        self.num_layers = int(spec['num_layers'])
        self._is_hybrid = self.num_conv_layers > 0

        self.embed_tokens = VocabParallelEmbedding(
            int(spec.get('embedding_count', spec['vocab_size'])), int(spec['hidden_size']),
            quant_config=quant_config, prefix=add_prefix('embed_tokens', prefix))
        self.lm_head = (self.embed_tokens if spec.get('tie_word_embeddings') else ParallelLMHead(
            int(spec['vocab_size']), int(spec['hidden_size']), bias=bool(spec.get('head_bias')),
            quant_config=quant_config, prefix=add_prefix('lm_head', prefix)))
        self.logits_processor = LogitsProcessor(config)

        self.token_embeddings = nn.ModuleList([
            nn.Embedding(int(t['count']), int(t['width']), padding_idx=t.get('padding_idx'))
            for t in spec.get('token_embeddings', ())])
        self.residual_linears = nn.ModuleList([
            nn.Linear(int(lin['in_features']), int(lin['out_features']), bias=bool(lin['bias']))
            for lin in spec.get('residual_linears', ())])
        self.extra_params = nn.ParameterList([
            nn.Parameter(torch.empty(p['shape'], dtype=getattr(torch, p['dtype'])), requires_grad=False)
            for p in spec.get('extra_params', ())])
        for i, c in enumerate(spec.get('constants', ())):
            self.register_buffer(f'const_{i}', torch.tensor(c['value'], dtype=getattr(torch, c['dtype'])), persistent=False)

        defaults = {k: spec.get(k) for k in ('rms_norm_eps', 'rope_theta', 'rope_scaling', 'max_position_embeddings')}
        builders = {
            'attention': lambda ks, kp: _SglangAttention(ks['layer_id'], ks, defaults, quant_config=quant_config, prefix=kp),
            'norm': lambda ks, _kp: _SglangNorm(ks),
            'mlp': lambda ks, kp: _SglangMLP(ks, quant_config=quant_config, prefix=kp),
            'dense_mlp': lambda ks, kp: _SglangDenseMLP(ks, quant_config=quant_config, prefix=kp),
            'short_conv': lambda ks, _kp: _SglangShortConv(ks['layer_id'], ks),
            'gated_short_conv': lambda ks, kp: _SglangGatedShortConv(ks['layer_id'], ks, quant_config=quant_config, prefix=kp),
        }
        for kspec in spec['kernels']:
            idx, kind = kspec['index'], kspec['kind']
            _fail_if(kind not in builders, f'unsupported SGLang graph kernel kind: {kind!r}')
            self.add_module(f'kernels_{idx}', builders[kind](kspec, add_prefix(f'kernels_{idx}', prefix)))

        self._weight_map, self._required_shards = {}, {}
        for keys, target, shard_id, squeeze_dim, transform in spec['weight_bindings']:
            existing = next((self._weight_map[k] for k in keys if k in self._weight_map), None)
            if existing is not None:
                prev_target, prev_shard, _, _ = existing
                if prev_target != target and prev_shard == shard_id:
                    owner_path, _, leaf = target.rpartition('.')
                    setattr(self.get_submodule(owner_path) if owner_path else self, leaf, self.get_parameter(prev_target))
                continue
            entry = (target, shard_id, squeeze_dim, transform)
            for k in keys: self._weight_map[k] = entry
            if shard_id is not None: self._required_shards.setdefault(target, set()).add(shard_id)

    @property
    def start_layer(self): return 0
    @property
    def end_layer(self): return self.num_layers
    def get_input_embeddings(self): return self.embed_tokens
    def get_num_kv_cache_layers(self) -> int: return self.num_attention_layers

    def get_attention_sliding_window_size(self):
        windows = [int(k['sliding_window']) - 1 for k in self.spec['kernels']
                   if k['kind'] == 'attention' and k.get('sliding_window')]
        return max(windows) if windows else None

    def _embed(self, input_ids, input_embeds=None):
        h = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        return h.unsqueeze(0) if self._keep_batch_dim else h

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None, **kwargs):
        if self._is_hybrid and forward_batch.forward_mode.is_idle():
            hidden = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
            return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        hidden = self._run_graph(input_ids, positions, forward_batch, input_embeds)
        if hidden.ndim == 3 and hidden.shape[0] == 1: hidden = hidden.squeeze(0)
        return self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)

    @torch.no_grad()
    def load_weights(self, weights):
        try:
            from sglang.srt.model_loader.weight_utils import default_weight_loader
        except Exception:
            default_weight_loader = None
        params, aliases = dict(self.named_parameters()), self.spec.get('checkpoint_parameter_aliases') or {}
        unused = set(self.spec.get('unused_checkpoint_keys') or ()) | set(self.spec.get('unused_parameters') or ())
        loaded, seen_shards = set(), {}
        for name, tensor in weights:
            if 'rotary_emb.inv_freq' in name or name in unused: continue
            entry = self._weight_map.get(aliases.get(name, name))
            if entry is None or entry[0] not in params:
                raise ValueError(f'unexpected SGLang checkpoint weight: {name}')
            target, shard_id, squeeze_dim, transform = entry
            if squeeze_dim is not None: tensor = tensor.squeeze(squeeze_dim)
            if transform == 'transpose': tensor = tensor.t().contiguous()
            elif transform == 'unit_offset': tensor = tensor + 1.0
            param, loader = params[target], getattr(params[target], 'weight_loader', default_weight_loader)
            if transform in ('packed_mlp', 'packed_qkv', 'packed_qkv_t'):
                if transform == 'packed_qkv_t': tensor = tensor.t().contiguous()
                if transform == 'packed_mlp':
                    sids, chunks = (0, 1), tensor.chunk(2, dim=0)
                    pchunks = None if loader else param.chunk(2, dim=0)
                else:
                    sids = ('q', 'k', 'v')
                    owner_path = target.rsplit('.', 2)[0]
                    owner = self.get_submodule(owner_path) if owner_path else self
                    splits = getattr(owner, '_qkv_split', None)
                    if splits is not None and sum(splits) == tensor.shape[0]:
                        chunks = tensor.split(splits, dim=0)
                        pchunks = None if loader else param.split(splits, dim=0)
                    else:
                        _fail_if(tensor.shape[0] % 3 != 0, f'packed QKV shape mismatch for {target}: {tuple(tensor.shape)}')
                        chunks = tensor.chunk(3, dim=0)
                        pchunks = None if loader else param.chunk(3, dim=0)
                for i, (sid, chunk) in enumerate(zip(sids, chunks)):
                    loader(param, chunk, sid) if loader else pchunks[i].copy_(chunk)
                loaded.add(target)
                continue
            if loader is None: param.copy_(tensor)
            elif shard_id is not None: loader(param, tensor, shard_id)
            else: loader(param, tensor)
            if shard_id is not None:
                seen_shards.setdefault(target, set()).add(shard_id)
                if seen_shards[target] >= self._required_shards.get(target, set()): loaded.add(target)
            else:
                loaded.add(target)
        if missing := set(params) - loaded:
            raise ValueError(f'unloaded SGLang graph weights: {sorted(missing)}')
        return loaded

def _match_output_head(graph, final_node, emb_weight, refuse=None, *, strict_squeeze=False, unwrap=False):
    fail = refuse or (lambda msg='': _fail_if(True, msg))
    out = next(n for n in graph.graph.nodes if n.op == 'output').args[0]
    out = _strip_noop(out[0] if isinstance(out, (tuple, list)) and len(out) == 1 else out)
    target = str(out.target) if isinstance(out, Node) else ''
    if strict_squeeze:
        ok = ((target == 'aten.select.int' and len(out.args) == 3 and not out.kwargs and out.args[1:] == (0, 0))
              or (target == 'aten.squeeze.dim' and len(out.args) == 2 and not out.kwargs and out.args[1] == 0))
        if not ok: fail()
        out = _strip_noop(out.args[0])
    elif target in ('aten.squeeze.dim', 'aten.select.int'):
        out = _strip_noop(out.args[0])
    if out is final_node: return None, None
    if (not isinstance(out, Node) or str(out.target) != 'aten.linear.default'
            or (strict_squeeze and (len(out.args) != 2 or out.kwargs)) or _strip_noop(out.args[0]) is not final_node):
        fail('expected linear output head on final norm')
    head_attr, head_weight = _get_attr(graph, out.args[1], refuse, unwrap=unwrap)
    if head_weight.shape != emb_weight.shape: fail('output head shape differs from embedding weight')
    if strict_squeeze and head_weight is not emb_weight and not head_attr.endswith('lm_head.weight'): fail()
    return (head_weight is emb_weight), _resolve_alias(graph, head_attr, suffix='lm_head.weight')

class _OneStream(nn.Module):
    def __init__(self, inner, attr='inner'):
        super().__init__()
        self._stream_attr = attr
        setattr(self, attr, inner)
    def forward(self, tokens):
        return getattr(self, self._stream_attr)(tokens.unsqueeze(0), use_cache=False).logits.squeeze(0)

class _CertifiedAttentionFeatures(list):
    def __init__(self, entries, template):
        super().__init__(entries)
        self.template = template

