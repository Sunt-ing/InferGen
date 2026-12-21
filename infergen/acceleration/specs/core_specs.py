"""Core reference math specs for short conv, history attention, norms, MoE, and MLP."""
import math

import torch
from torch import nn
from torch.nn import functional as F


FUSED_ACTIVATIONS = ('silu', 'gelu', 'gelu_pytorch_tanh')
_RESIDUAL_ROUTER_RULES = ('logit_bias_selected_sigmoid', 'unrenormalized_softmax_scale', 'sigmoid_bias_probability_scale')
_MIXER_CAPTURES, _CERTIFIED_BLOCK_SCANS, _CERTIFIED_MIXER_SHA, _MISSING_ATTR = {}, set(), {}, object()
_ACT_FNS = {
    'silu': F.silu,
    'relu': F.relu,
    'relu2': lambda x: torch.square(F.relu(x)),
    'gelu_new': lambda x: 0.5 * x * (1.0 + torch.tanh((2.0 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3.0)))),
    'quick_gelu': lambda x: x * torch.sigmoid(1.702 * x),
    'gelu_tanh_07978': lambda x: x * 0.5 * (1.0 + torch.tanh(x * 0.79788456 * (1 + 0.044715 * x * x))),
}

def _require(cond, msg):
    if not cond:
        raise ValueError(msg)
def _copy(dst, src, *names, optional=False):
    for name in names:
        if not optional or hasattr(src, name):
            setattr(dst, name, getattr(src, name))
def _make_mod(**attrs):
    mod = nn.Module()
    for name, val in attrs.items():
        setattr(mod, name, val)
    return mod
def _first_attr(obj, *names, default=None):
    return next((getattr(obj, n) for n in names if hasattr(obj, n)), default)
def _attr_path(obj, *path):
    for name in path:
        obj = getattr(obj, name, None)
    return obj
def _all_type(obj, names, typ):
    return all(type(getattr(obj, n, None)) is typ for n in names)
def _is_finite(v, pos=False):
    return type(v) in (int, float) and math.isfinite(v) and (not pos or v > 0)
def _norm_eps(m):
    return getattr(m, 'variance_epsilon', getattr(m, 'eps', None))
def _linear_alias(weight):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    layer.weight = weight
    return layer

def _is_plain_linear(mod):
    return (type(mod) is nn.Linear and 'forward' not in mod.__dict__
            and not getattr(mod, '_forward_hooks', None) and not getattr(mod, '_forward_pre_hooks', None))

def _sig_mul(a, b):
    from infergen.acceleration.structured_region import _sig_digest
    digest_memo = {}
    return ('aten.mul.Tensor', tuple(sorted((a, b), key=lambda item: _sig_digest(item, digest_memo))), ())

def _sig_linear(inp, name, mod):
    prefix = f'{name}.' if name else ''
    bias = (('weight', f'{prefix}bias'),) if mod.bias is not None else ()
    return ('aten.linear.default', (inp, ('weight', f'{prefix}weight'), *bias), ())

def _sig_rms_norm(inp, x_dtype, eps, weight_name=None):
    xf = inp if x_dtype == torch.float32 else ('aten.to.dtype', (inp, torch.float32), ())
    mean = ('aten.mean.dim', (('aten.pow.Tensor_Scalar', (xf, 2), ()), (-1,), True), ())
    rsqrt = ('aten.rsqrt.default', (('aten.add.Tensor', (mean, eps), ()),), ())
    normed = _sig_mul(xf, rsqrt)
    casted = normed if x_dtype == torch.float32 else ('aten.to.dtype', (normed, x_dtype), ())
    return casted if weight_name is None else _sig_mul(casted, ('weight', weight_name))

def _sig_rotary_neox(t, cos_u, sin_u, half):
    s2 = ('aten.neg.default', (('aten.slice.Tensor', (t, 3, half, 9223372036854775807), ()),), ())
    s1 = ('aten.slice.Tensor', (t, 3, 0, half), ())
    cat = ('aten.cat.default', ((s2, s1), -1), ())
    return ('aten.add.Tensor', (_sig_mul(t, cos_u), _sig_mul(cat, sin_u)), ())

def _sig_repeat_heads(t, b, kv_h, groups, h, d):
    return ('aten.reshape.default', (('aten.expand.default', (('aten.unsqueeze.default', (t, 2), ()), (b, kv_h, groups, 'T', d)), ()), (b, h, 'T', d)), ())

def _causal_dw_conv(conv, channels=None, kernel=None, *, zero_pad=False):
    return (type(conv) is nn.Conv1d and conv.in_channels == conv.out_channels == conv.groups
            and conv.stride == conv.dilation == (1,) and conv.padding == (conv.kernel_size[0] - 1,)
            and (not zero_pad or conv.padding_mode == 'zeros')
            and (channels is None or conv.in_channels == channels) and (kernel is None or conv.kernel_size == (kernel,)))
def _check_unquantized_linears(module, msg):
    _require(not any(type(m) is not nn.Linear or m.bias is not None for m in module.modules() if isinstance(m, nn.Linear)), msg)
def _check_shared_mlp(shared, d, msg, *, exact=True):
    check = (lambda m: type(m) is nn.Linear) if exact else (lambda m: isinstance(m, nn.Linear))
    _require(all(check(getattr(shared, n, None)) and getattr(shared, n).bias is None for n in ('gate_proj', 'up_proj', 'down_proj'))
             and shared.gate_proj.weight.shape == shared.up_proj.weight.shape and shared.gate_proj.in_features == d
             and shared.down_proj.weight.shape == (d, shared.gate_proj.out_features), msg)
def _build_experts(src, e, *, transposed=False):
    return _make_mod(gate_up_proj=src.gate_up_proj, down_proj=src.down_proj, num_experts=e, has_gate=True,
                     is_concatenated=True, has_bias=False, is_transposed=transposed, has_post_expert_norm=False, _is_expert_parallel=False)

def _rotate_half(x, dim=None, *, inverse=False):
    half = (x.shape[-1] if dim is None else dim) // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat((second, -first), -1) if inverse else torch.cat((-second, first), -1)
def _rotary_neox(x, cos, sin, rd=None):
    if rd is not None:
        part, rest = x[..., :rd], x[..., rd:]
        return torch.cat((part * cos + _rotate_half(part, rd) * sin, rest), -1)
    return x * cos + _rotate_half(x) * sin
def _rotary_interleaved(x, cos, sin, rd):
    part, rest = x[:, :, :, :rd], x[:, :, :, rd:]
    sine, cosine = sin[:, :, None, :].repeat_interleave(2, 3), cos[:, :, None, :].repeat_interleave(2, 3)
    return torch.cat((part * cosine + torch.stack((-part[:, :, :, 1::2], part[:, :, :, ::2]), -1).flatten(-2) * sine, rest), -1)
def _apply_act(x, act):
    fn = _ACT_FNS.get(act)
    return fn(x) if fn is not None else F.gelu(x, approximate='tanh' if act in ('gelu_pytorch_tanh', 'tanh') else ('none' if act in ('gelu', 'none') else act))

def _clamped_swiglu(gate, up, alpha, limit, *, offset=1.0):
    gate, up = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
    return (up + offset) * (gate * torch.sigmoid(gate * alpha))

def _grouped_mm_forward(experts, hidden_states, top_k_index, top_k_weights):
    from transformers.integrations.moe import grouped_mm_experts_forward
    return grouped_mm_experts_forward(experts, hidden_states, top_k_index, top_k_weights)

def _group_mask(group_scores, ng, topk_g, width):
    groups = torch.topk(group_scores, topk_g, dim=-1, sorted=False)[1]
    return torch.zeros_like(group_scores).scatter_(1, groups, 1).unsqueeze(-1).expand(-1, ng, width // ng).reshape(-1, width)
def _select_top_weights(scores, bias, k, *, dim=-1, gdim=1, sorted=True, eps=None, norm=True, scale=None, cast=None, type_as=None):
    ids = torch.topk(scores + bias, k, dim=dim, sorted=sorted)[1]
    w = scores.gather(gdim, ids)
    w = w.type_as(type_as) if type_as is not None else w
    if norm:
        denom = w.sum(dim=-1, keepdim=True)
        w = w / (denom if eps is None else denom + eps)
    w = w * scale if scale is not None else w
    return (w.to(cast) if cast is not None else w), ids
def _seg_route(layer, flat, top_k):
    selected, ids = layer(flat).float().topk(top_k, dim=1)
    gates = torch.softmax(selected, dim=1).type_as(flat)
    counts = torch.zeros([gates.size(0), layer.out_features], dtype=gates.dtype, device=gates.device).scatter(1, ids, 1).long().sum(0).tolist()
    _, order = ids.flatten().sort(0)
    return counts, order, order.div(top_k, rounding_mode='trunc'), gates.flatten()[order]
def _seg_linear(tensor, weight, counts):
    return torch.cat([F.linear(part, weight[i]) for i, part in enumerate(tensor.split(counts, dim=0))], dim=0)
def _pad_history(previous, count):
    previous = previous[:, -count:] if count else previous[:, :0]
    return F.pad(previous.transpose(1, 2), (count - previous.shape[1], 0)).transpose(1, 2)

def _tracked_certify(module, cache, key, verify_fn, *, store=False):
    from infergen.acceleration.structured_region import track_layer_idx
    if key is not None and key in cache:
        return cache[key] if store else None
    try:
        with track_layer_idx(module) as trackers:
            result = verify_fn()
        cacheable = not any(t.branched for t in trackers)
    except TypeError:
        result, cacheable = verify_fn(), False
    if key is not None and cacheable:
        if len(cache) >= 128:
            cache.clear()
        if store:
            cache[key] = result
        else:
            cache.add(key)
    return result

def repeat_heads(value, groups, *, force=False):
    if groups == 1 and not force:
        return value
    b, h, t, d = value.shape
    return value[:, :, None, :, :].expand(b, h, groups, t, d).reshape(b, h * groups, t, d)

def candidate(module):
    if (_all_type(module, ('q_proj', 'k_proj', 'v_proj', 'r_proj', 'o_proj'), nn.Linear)
            and all(type(_attr_path(module, n, 'conv1d')) is nn.Conv1d for n in ('k_sconv', 'v_sconv'))
            and isinstance(_attr_path(module, 'rel_logits_proj', 'proj'), nn.Parameter)):
        return 'kv_short_relative'
    proj = getattr(module, 'qkv_proj', None)
    if (_all_type(proj, ('q_proj', 'k_proj', 'v_proj_current', 'v_proj_delayed'), nn.Linear)
            and _all_type(proj, ('conv_qk_depthwise', 'conv_qk_grouped'), nn.Conv1d)
            and isinstance(_attr_path(module, 'qk_norm', 'temp'), nn.Parameter) and type(getattr(module, 'o_proj', None)) is nn.Linear):
        return 'qk_cascade_delayed'
    return None

def short_conv_candidate(module):
    conv = getattr(module, 'conv1d', None)
    return _causal_dw_conv(conv, zero_pad=True) and set(dict(module.named_parameters())) == {'conv1d.weight', *({'conv1d.bias'} if conv.bias is not None else set())}

def describe(source):
    mode = candidate(source)
    _require(mode is not None and not source.training, 'history attention requires an eval-mode certified projection structure')
    proj = source if mode == 'kv_short_relative' else source.qkv_proj
    q, k, d = proj.q_proj, proj.k_proj, source.head_dim
    _require(isinstance(d, int) and d >= 1 and not q.out_features % d and not k.out_features % d and not q.out_features % k.out_features
             and q.in_features == k.in_features and source.o_proj.weight.shape == (q.in_features, q.out_features),
             'history attention requires complete Q/K heads and an output restoring hidden width')
    h, kv, linears, convolutions = q.out_features // d, k.out_features // d, {}, {}
    for name, mod in source.named_modules():
        if type(mod) is nn.Linear:
            linears[name] = dict(in_features=mod.in_features, out_features=mod.out_features, bias=mod.bias is not None)
        elif type(mod) is nn.Conv1d:
            _require(mod.stride == (1,) and mod.dilation == (1,) and mod.padding_mode == 'zeros', 'history convolution requires unit stride/dilation and zero padding')
            convolutions[name] = dict(in_channels=mod.in_channels, out_channels=mod.out_channels,
                kernel_size=mod.kernel_size[0], padding=mod.padding[0], groups=mod.groups, bias=mod.bias is not None)
    result = dict(mode=mode, linears=linears, convolutions=convolutions, width=q.in_features, heads=h, kv_heads=kv,
                  head_dim=d, scale=source.scaling, sliding_window=source.sliding_window, weights=list(dict(source.named_parameters())))
    _require(isinstance(result['scale'], (int, float)) and math.isfinite(result['scale']), 'history attention requires a finite static attention scale')
    if mode == 'kv_short_relative':
        _require(all(_causal_dw_conv(getattr(source, n).conv1d, k.out_features) for n in ('k_sconv', 'v_sconv')), 'short K/V history requires causal depthwise convolutions')
        norms = [getattr(source, n, None) for n in ('q_norm', 'k_norm')]
        _require(all(getattr(n, 'weight', torch.empty(0)).shape == (d,) and isinstance(getattr(n, 'variance_epsilon', None), (int, float))
                     and n.variance_epsilon > 0 for n in norms), 'relative history attention requires per-head RMSNorm with positive epsilon')
        _require(source.v_proj.weight.shape == k.weight.shape, 'short K/V history requires equal key/value geometry')
        extent, bank = source.rel_logits_proj.rel_extent, source.rel_logits_proj.proj
        _require(bank.ndim == 2 and extent >= 1 and bank.shape[1] == extent and source.r_proj.weight.shape == (h * bank.shape[0], q.in_features),
                 'relative history bias requires a complete per-query distance bank')
        floor = getattr(source.config, 'log_scaling_n_floor', None)
        scaling = dict(floor=floor, alpha=source.config.log_scaling_alpha) if not source.is_sliding and floor is not None else None
        _require(not scaling or (math.isfinite(floor) and floor > 0 and math.isfinite(scaling['alpha'])),
                 'relative query scaling requires a positive finite floor and finite alpha')
        result.update(norm_eps=[n.variance_epsilon for n in norms], relative=dict(width=bank.shape[0], extent=extent), log_scaling=scaling,
                      raw_key_width=k.out_features, raw_value_width=k.out_features,
                      history_rows=max(source.k_sconv.conv1d.kernel_size[0], source.v_sconv.conv1d.kernel_size[0]) - 1)
    else:
        first, second, ch = proj.conv_qk_depthwise, proj.conv_qk_grouped, q.out_features + k.out_features
        _require(all(c.in_channels == ch and c.out_channels == ch and c.padding == (0,) for c in (first, second))
                 and first.groups == ch and second.groups == h + kv and not k.out_features % 2 and source.qk_norm.temp.shape == (kv,)
                 and all(getattr(proj, n).weight.shape == (k.out_features // 2, q.in_features) for n in ('v_proj_current', 'v_proj_delayed')),
                 'cascaded history requires depthwise/grouped QK convolutions and two half-width V projections')
        result.update(history_rows=max(first.kernel_size[0] + second.kernel_size[0] - 2, 1), raw_key_width=ch, raw_value_width=k.out_features // 2)
    return result

class ShortConvMath(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv1d = conv
    def forward(self, x, previous=None):
        dtype, x = x.dtype, x.float()
        residual, t, stream, weight = x, x.shape[1], x.transpose(1, 2), self.conv1d.weight.squeeze(1)
        if previous is None:
            y = F.conv1d(stream.to(weight.dtype), weight.unsqueeze(1), self.conv1d.bias, padding=weight.shape[-1] - 1, groups=stream.shape[1])[:, :, :t]
        else:
            stream = torch.cat((previous.float().transpose(1, 2), stream), -1)
            y = F.conv1d(stream.to(weight.dtype), weight.unsqueeze(1), self.conv1d.bias, groups=stream.shape[1])[:, :, -t:]
        return (y.to(x.dtype).transpose(1, 2) + residual).to(dtype)

class RelativeLogitsMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.proj, self.rel_extent = source.proj, source.rel_extent
    def forward(self, relative, queries, keys):
        logits = (relative @ self.proj).transpose(1, 2)
        distance = (queries[:, None] - keys[None, :])[None, None, :, :]
        return logits.gather(-1, distance.clamp(0, self.rel_extent - 1).expand(*logits.shape[:2], -1, -1)).masked_fill(
            (distance < 0) | (distance >= self.rel_extent), 0.0)

class CascadedProjectionMath(nn.Module):
    def __init__(self, source, d):
        super().__init__()
        _copy(self, source, 'q_proj', 'k_proj', 'v_proj_current', 'v_proj_delayed', 'conv_qk_depthwise', 'conv_qk_grouped')
        self.dim, self.groups = d, self.q_proj.out_features // self.k_proj.out_features
        self.history = self.conv_qk_depthwise.kernel_size[0] + self.conv_qk_grouped.kernel_size[0] - 2
    def forward(self, x, previous=None, delayed=None, *, return_raw=False, raw=None):
        shape, heads = x.shape[:-1], (*x.shape[:-1], -1, self.dim)
        q, k = (self.q_proj(x), self.k_proj(x)) if raw is None else raw[0].split((self.q_proj.out_features, self.k_proj.out_features), dim=-1)
        qk = torch.cat([q, k], dim=-1)
        qr = (q.view(*heads) + repeat_heads(k.view(*heads).transpose(1, 2), self.groups).transpose(1, 2)) * 0.5
        kr = qr.view(*shape, -1, self.groups, self.dim).mean(dim=-2)
        stream = qk.transpose(1, 2)
        stream = F.pad(stream, (self.history, 0)) if previous is None else torch.cat([previous.transpose(1, 2), stream], dim=-1)
        mixed = self.conv_qk_grouped(self.conv_qk_depthwise(stream)).transpose(1, 2)
        w = qr.shape[-2] * qr.shape[-1]
        q, k = mixed[..., :w].view(*heads) + qr, mixed[..., w:].view(*heads) + kr
        future = self.v_proj_delayed(x) if raw is None else raw[1]
        initial = self.v_proj_delayed(x.new_zeros(shape[0], 1, x.shape[-1])) if delayed is None else delayed
        value = torch.cat([self.v_proj_current(x), torch.cat([initial, future[:, :-1]], dim=1)], dim=-1).view(*heads)
        return (q, k, value, qk, future) if return_raw else (q, k, value)

class L2TemperatureMath(nn.Module):
    def __init__(self, temp, d):
        super().__init__()
        self.temp, self.scale = temp, d ** 0.5
    def forward(self, q, k):
        eps = torch.finfo(q.dtype).eps
        return (q * (self.scale / q.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)),
                k * (self.scale / k.norm(p=2, dim=-1, keepdim=True).clamp_min(eps)) * self.temp[None, None, :, None])

class HistoryAttentionMath(nn.Module):
    def __init__(self, source, description=None):
        super().__init__()
        self.description = d = describe(source) if description is None else description
        self.mode, self.dim, self.heads, self.groups, self.scale, self.o_proj = (
            d['mode'], d['head_dim'], d['heads'], d['heads'] // d['kv_heads'], d['scale'], source.o_proj)
        if self.mode == 'kv_short_relative':
            _copy(self, source, 'q_proj', 'k_proj', 'v_proj', 'r_proj')
            self.k_sconv, self.v_sconv = ShortConvMath(source.k_sconv.conv1d), ShortConvMath(source.v_sconv.conv1d)
            self.q_norm, self.k_norm, self.rel_logits_proj = NormMath(source.q_norm, False), NormMath(source.k_norm, False), RelativeLogitsMath(source.rel_logits_proj)
        else:
            self.qkv_proj, self.qk_norm = CascadedProjectionMath(source.qkv_proj, self.dim), L2TemperatureMath(source.qk_norm.temp, self.dim)

    @classmethod
    def from_description(cls, description):
        source = nn.Module()
        def install(path, value):
            parent, *parts = source, *path.split('.')
            leaf = parts.pop()
            for name in parts:
                if not hasattr(parent, name):
                    parent.add_module(name, nn.Module())
                parent = getattr(parent, name)
            setattr(parent, leaf, value)
        for kind, factory in (('linears', nn.Linear), ('convolutions', nn.Conv1d)):
            for name, geom in description[kind].items():
                install(name, factory(**geom))
        if description['mode'] == 'kv_short_relative':
            for name, eps in zip(('q_norm', 'k_norm'), description['norm_eps']):
                install(name, _make_mod(weight=nn.Parameter(torch.empty(description['head_dim'])), variance_epsilon=eps))
            g = description['relative']
            install('rel_logits_proj', _make_mod(proj=nn.Parameter(torch.empty(g['width'], g['extent'])), rel_extent=g['extent']))
        else:
            install('qk_norm', _make_mod(temp=nn.Parameter(torch.empty(description['kv_heads']))))
        result = cls(source, description)
        _require(set(dict(result.named_parameters())) == set(description['weights']), 'history weight description contains unbound source parameters')
        return result

    def _log_tau(self, positions):
        s = self.description['log_scaling']
        return (1.0 + s['alpha'] * torch.log(((positions + 1).float() / s['floor']).clamp(min=1.0))).view(1, 1, -1, 1)
    def relative_bias(self, relative, queries, keys):
        bias, tau = self.rel_logits_proj(relative, queries, keys), None
        if self.description['log_scaling']:
            tau = self._log_tau(queries)
            bias = (bias.float() * tau).to(bias.dtype)
        return bias, tau
    def raw_projection(self, x):
        return (self.k_proj(x), self.v_proj(x)) if self.mode == 'kv_short_relative' else (
            torch.cat((self.qkv_proj.q_proj(x), self.qkv_proj.k_proj(x)), dim=-1), self.qkv_proj.v_proj_delayed(x))
    def project_request(self, x, positions, previous_key, previous_value, raw=None):
        shape = (*x.shape[:-1], -1, self.dim)
        if self.mode == 'kv_short_relative':
            raw_key, raw_value = self.raw_projection(x) if raw is None else raw
            q = self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2)
            k = self.k_norm(self.k_sconv(raw_key, _pad_history(previous_key, self.k_sconv.conv1d.kernel_size[0] - 1)).view(shape)).transpose(1, 2)
            v = self.v_sconv(raw_value, _pad_history(previous_value, self.v_sconv.conv1d.kernel_size[0] - 1)).view(shape).transpose(1, 2)
            relative = self.r_proj(x).view(*x.shape[:-1], self.heads, -1)
            q = (q.float() * self._log_tau(positions)).to(q.dtype) if self.description['log_scaling'] else q
        else:
            q, k, v, raw_key, raw_value = self.qkv_proj(x, _pad_history(previous_key, self.qkv_proj.history),
                                                        previous_value[:, -1:] if previous_value.shape[1] else None, return_raw=True, raw=raw)
            q, k = self.qk_norm(q, k)
            q, k, v, relative = *(a.transpose(1, 2) for a in (q, k, v)), None
        return q, k, v, raw_key, raw_value, relative
    def forward(self, x, cos, sin=None, mask=None):
        shape, heads = x.shape[:-1], (*x.shape[:-1], -1, self.dim)
        if self.mode == 'kv_short_relative':
            q, k, v, rel = self.q_proj(x), self.k_sconv(self.k_proj(x)), self.v_sconv(self.v_proj(x)), self.r_proj(x)
            q, k, v = self.q_norm(q.view(heads)).transpose(1, 2), self.k_norm(k.view(heads)).transpose(1, 2), v.view(heads).transpose(1, 2)
            keys, queries = torch.arange(k.shape[2], device=x.device) + 0, torch.arange(q.shape[2], device=x.device) + 0
            bias = self.rel_logits_proj(rel.view(*shape, self.heads, -1), queries, keys)
            if self.description['log_scaling']:
                tau = self._log_tau(queries)
                q, bias = (q.float() * tau).to(q.dtype), (bias.float() * tau).to(bias.dtype)
            mask = (torch.where(cos, bias, torch.finfo(k.dtype).min) if cos.dtype == torch.bool else bias + cos).contiguous()
        else:
            q, k, v = self.qkv_proj(x)
            q, k = self.qk_norm(q, k)
            q, k, v = (a.transpose(1, 2) for a in (q, k, v))
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
            q, k = _rotary_neox(q, cos, sin, cos.shape[-1]), _rotary_neox(k, cos, sin, cos.shape[-1])
        k, v = repeat_heads(k, self.groups), repeat_heads(v, self.groups)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0, scale=self.scale, is_causal=False).transpose(1, 2).contiguous().reshape(*shape, -1)
        return self.o_proj(y.contiguous() if self.mode == 'kv_short_relative' else y)

class NormMath(nn.Module):
    def __init__(self, source, centered=None, layer_norm=False, flatten_width=None):
        super().__init__()
        self.weight, self.bias = getattr(source, 'weight', None), (getattr(source, 'bias', None) if layer_norm else None)
        self.normalized_shape, self.layer_norm, self.flatten_width = getattr(source, 'normalized_shape', None), layer_norm, flatten_width
        self.centered, self.eps = ((not hasattr(source, 'variance_epsilon')) if centered is None else centered), _norm_eps(source)
    def forward(self, x):
        if self.layer_norm == 'rms':
            return F.rms_norm(x, self.normalized_shape or x.shape[-1:], self.weight, self.eps)
        if self.layer_norm == 'native':
            weight = self.weight + 1.0 if self.centered and self.weight is not None else self.weight
            return F.layer_norm(x, self.weight.shape if self.weight is not None else self.normalized_shape or x.shape[-1:], weight, self.bias, self.eps)
        dtype, x = x.dtype, x.to(torch.float32)
        var = x.var(-1, unbiased=False, keepdim=True) if self.layer_norm == 'variance' else None
        x = x - x.mean(-1, keepdim=True) if self.layer_norm else x
        normed = x * torch.rsqrt((x.pow(2).mean(-1, keepdim=True) if var is None else var) + (torch.finfo(dtype).eps if self.eps is None else self.eps))
        normed = normed.reshape(*normed.shape[:-2], self.flatten_width) if self.flatten_width is not None else normed
        if self.weight is None:
            return normed.to(dtype)
        if self.centered == 'weight_first':
            return (normed * (self.weight.float() + 1.0)).to(dtype)
        if self.centered:
            return (normed * (1.0 + self.weight.float())).to(dtype)
        result = self.weight * normed.to(dtype)
        return result if self.bias is None else result + self.bias

class CausalProjectionMath(nn.Module):
    def __init__(self, module, batch_axis=False):
        super().__init__()
        self.head_dim, self.batch_axis = module.head_dim, batch_axis
        _copy(self, module, 'q_proj', 'k_proj', 'v_proj', 'o_proj')
    def forward(self, x):
        d = self.head_dim
        proj = (lambda m: m(x).view(1, -1, m.out_features // d, d).transpose(1, 2)) if self.batch_axis else (
            lambda m: m(x).view(-1, m.out_features // d, d).transpose(0, 1))
        y = F.scaled_dot_product_attention(proj(self.q_proj), proj(self.k_proj), proj(self.v_proj),
                                           is_causal=True, enable_gqa=self.q_proj.out_features != self.k_proj.out_features)
        return self.o_proj((y.transpose(1, 2) if self.batch_axis else y.transpose(0, 1)).reshape(-1, self.q_proj.out_features))

def gated_mlp_candidate(module):
    projs = {'down_proj', 'gate_up_proj', 'gate_proj', 'up_proj', 'ffn_sub_norm'}
    return (not any(next(c.parameters(), None) is not None for n, c in module.named_children() if n not in projs)
            and type(getattr(module, 'down_proj', None)) is nn.Linear
            and (type(getattr(module, 'gate_up_proj', None)) is nn.Linear or _all_type(module, ('gate_proj', 'up_proj'), nn.Linear)))

def gated_mlp_triples(module):
    """Return structurally valid (gate, up, down) nn.Linear child name triples."""
    if _all_type(module, ('down_proj', 'gate_proj', 'up_proj'), nn.Linear):
        return (('gate_proj', 'up_proj', 'down_proj'),) if gated_mlp_candidate(module) else ()
    if next(module.parameters(recurse=False), None) is not None:
        return ()
    children = list(module.named_children())
    linears = [(n, c) for n, c in children if type(c) is nn.Linear]
    if len(linears) != 3 or any(next(c.parameters(), None) is not None for n, c in children if type(c) is not nn.Linear and n != 'ffn_sub_norm'):
        return ()
    triples = []
    for idx, (dn, down) in enumerate(linears):
        (an, a), (bn, b) = [item for j, item in enumerate(linears) if j != idx]
        if a.weight.shape == b.weight.shape == (down.in_features, down.out_features):
            triples.extend(((an, bn, dn), (bn, an, dn)))
    return tuple(triples)

def group_limited_weights(gate, x):
    scores = F.linear(x.float(), gate.weight.float()).sigmoid()
    choice = scores + gate.e_score_correction_bias
    mask = _group_mask(choice.view(-1, gate.num_group, scores.shape[-1] // gate.num_group).topk(2, dim=-1)[0].sum(-1),
                       gate.num_group, gate.topk_group, scores.shape[-1])
    ids = torch.topk(choice.masked_fill(~mask.bool(), float('-inf')), gate.top_k, dim=-1, sorted=False)[1]
    weights = scores.gather(1, ids)
    if gate.norm_topk_prob:
        weights /= weights.sum(-1, keepdim=True) + 1e-20
    return weights * gate.routed_scaling_factor, ids

def biased_weights(gate, bias, x, top_k):
    scores = F.linear(x.reshape(-1, gate.weight.shape[1]).to(gate.weight.dtype), gate.weight).float().sigmoid()
    ids = torch.topk(scores + bias, top_k, dim=-1, sorted=False)[1]
    weights = scores.gather(1, ids)
    weights /= weights.sum(-1, keepdim=True)
    return weights, ids

class TokenRoutedMoEMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.gate = _make_mod(weight=source.gate.weight)
        self.gate.register_buffer('tid2eid', source.gate.tid2eid)
        e, twice_i, d = source.experts.gate_up_proj.shape
        self.experts, self.shared_experts = _build_experts(source.experts, e), nn.Module()
        _copy(self.shared_experts, source.shared_experts, 'gate_proj', 'up_proj', 'down_proj')
        self.top_k, self.scale, self.limit = source.gate.top_k, source.gate.routed_scaling_factor, source.experts.limit
        msg = 'token-routed MoE requires an int64 [vocabulary, top-k] table and bias-free clamped experts'
        _require(not twice_i % 2 and self.experts.down_proj.shape == (e, d, twice_i // 2) and self.gate.weight.shape == (e, d)
                 and type(self.top_k) is int and 0 < self.top_k <= e and self.gate.tid2eid.ndim == 2
                 and self.gate.tid2eid.shape[1] == self.top_k and self.gate.tid2eid.dtype == torch.int64
                 and bool(((self.gate.tid2eid >= 0) & (self.gate.tid2eid < e)).all())
                 and _is_finite(self.limit, True) and _is_finite(self.scale) and source.shared_experts.limit == self.limit, msg)
        _check_shared_mlp(self.shared_experts, d, msg)
    def router_weights(self, x, input_ids):
        scores = F.softplus(F.linear(x.reshape(-1, self.gate.weight.shape[1]), self.gate.weight)).sqrt()
        ids = self.gate.tid2eid[input_ids.reshape(-1)].long()
        weights = scores.gather(1, ids)
        return weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.scale, ids
    def activation(self, packed):
        gate, up = packed.chunk(2, dim=-1)
        return F.silu(gate.clamp(max=self.limit)) * up.clamp(min=-self.limit, max=self.limit)
    def forward(self, x, input_ids):
        batch, length, width = x.shape
        weights, ids = self.router_weights(x, input_ids)
        self.experts._apply_gate = self.activation
        routed = _grouped_mm_forward(self.experts, x.view(-1, width), ids, weights).view(batch, length, width)
        s = self.shared_experts
        return routed + s.down_proj(F.silu(s.gate_proj(x).clamp(max=self.limit)) * s.up_proj(x).clamp(min=-self.limit, max=self.limit))

class MoEMath(nn.Module):
    def __init__(self, source, normalize, *, topk_softmax=False,
                 softmax_all_then_topk_renormalize=False, router_rule=None, softmax_before_topk=False):
        super().__init__()
        router = source.router if topk_softmax else source.gate
        self.gate = _make_mod(weight=getattr(router, 'wg', getattr(router, 'gate', router)).weight)
        self.router_rule, self.topk_softmax, self.softmax_all_then_topk_renormalize, self.softmax_before_topk = (
            router_rule, topk_softmax, softmax_all_then_topk_renormalize, softmax_before_topk)
        self.transposed_experts = getattr(source.experts, 'is_transposed', False)
        gs = source.experts.gate_up_proj.shape
        e, twice_i, d = (gs[0], gs[2], gs[1]) if self.transposed_experts else gs
        self.experts = _build_experts(source.experts, e, transposed=self.transposed_experts)
        _require(self.gate.weight.shape == (e, d) and not twice_i % 2
                 and self.experts.down_proj.shape == ((e, twice_i // 2, d) if self.transposed_experts else (e, d, twice_i // 2)),
                 'MoE requires packed [E,2I,D] / [E,D,I] weights')
        self.top_k = getattr(router, 'top_k', getattr(source, 'top_k', None))
        _require(type(self.top_k) is int and 0 < self.top_k <= e, 'MoE requires a static top-k within the expert count')
        self.normalize, self.swiglu_limit = normalize, getattr(source.experts, 'swiglu_limit', None)
        if router_rule in ('sigmoid_external_bias_scale', 'sigmoid_external_bias_epsilon_scale'):
            self.expert_bias = source.expert_bias
            scale = router.route_scale if router_rule == 'sigmoid_external_bias_scale' else router.routed_scaling_factor
            if router_rule == 'sigmoid_external_bias_scale':
                self.gate.route_scale = scale
            _require(self.expert_bias.shape == (e,) and _is_finite(scale), 'external MoE bias requires one value per expert and a finite route scale')
        self.biased_selection = hasattr(source, 'e_score_correction_bias')
        if self.biased_selection:
            self.register_buffer('e_score_correction_bias', source.e_score_correction_bias)
            _require(self.e_score_correction_bias.shape == (e,), 'MoE selection bias must have one value per expert')
        self.group_limited = hasattr(router, 'e_score_correction_bias') and getattr(router, 'num_group', None) is not None
        self.shared_experts = self.post_mlp_layernorm = self.shared_expert = None
        if hasattr(source, 'shared_mlp'):
            msg = 'unconditional shared MLP requires bias-free [I,D] / [D,I] projections'
            _require(gated_mlp_candidate(source.shared_mlp) and not hasattr(source.shared_mlp, 'gate_up_proj'), msg)
            _check_shared_mlp(source.shared_mlp, d, msg)
            self.shared_experts = MLPMath(source.shared_mlp, 'silu')
        if self.group_limited:
            _copy(self.gate, source.gate, 'num_group', 'topk_group', 'top_k', 'norm_topk_prob', 'routed_scaling_factor')
            self.gate.register_buffer('e_score_correction_bias', source.gate.e_score_correction_bias)
            ng, tg = self.gate.num_group, self.gate.topk_group
            _require(type(ng) is int and ng > 0 and not e % ng and e // ng >= 2 and 0 < tg <= ng and self.top_k <= tg * (e // ng), 'MoE requires valid static expert groups')
            if getattr(source, 'post_mlp_layernorm', None) is not None:
                _require(source.post_mlp_layernorm.weight.shape == (d,), 'MoE output RMSNorm requires one weight per hidden dimension')
                self.post_mlp_layernorm = NormMath(source.post_mlp_layernorm, centered=False)
        if hasattr(source, 'shared_expert') and hasattr(source, 'shared_expert_gate'):
            _check_shared_mlp(source.shared_expert, d, 'MoE shared expert requires separate bias-free [I,D] / [D,I] weights', exact=False)
            _require(source.shared_expert_gate.weight.shape == (1, d) and getattr(source.shared_expert_gate, 'bias', None) is None, 'MoE shared gate requires a bias-free [1,D] weight')
            self.shared_expert, self.shared_expert_gate = MLPMath(source.shared_expert, 'silu'), _linear_alias(source.shared_expert_gate.weight)
        if (topk_softmax or self.group_limited or router_rule is not None) and getattr(source, 'shared_experts', None) is not None:
            if topk_softmax or router_rule is not None:
                _check_shared_mlp(source.shared_experts, d, 'MoE shared sum requires separate bias-free [I,D] / [D,I] weights', exact=topk_softmax)
            self.shared_experts = MLPMath(source.shared_experts, 'silu')
        if router_rule is not None:
            _copy(self.gate, router, 'expert_selection_fn', 'norm_topk_prob', 'norm_min', 'router_scaling_factor',
                  'routed_scaling_factor', 'topk_method', 'num_group', 'topk_group', 'router_jitter_noise', 'router_logit_softcapping', optional=True)
            if hasattr(router, 'e_score_correction_bias'):
                self.gate.register_buffer('e_score_correction_bias', router.e_score_correction_bias)
            if hasattr(router, 'moe_statics'):
                self.gate.moe_statics = nn.Module()
                self.gate.moe_statics.register_buffer('e_score_correction_bias', router.moe_statics.e_score_correction_bias)
            self.shared_combination, self.fp32_combine, self.output_scale = (
                getattr(source, 'shared_expert_combination_strategy', 'sum'), getattr(source, 'enable_moe_fp32_combine', False), getattr(source, 'routed_scaling_factor', None))
            _require(router_rule != 'masked_independent_softmax' or self.top_k == 2, 'masked independent softmax requires exactly two experts')

    def activation(self, packed):
        gate, up = packed.chunk(2, dim=-1)
        if self.swiglu_limit is not None:
            gate, up = gate.clamp(min=None, max=self.swiglu_limit), up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return F.silu(gate) * up

    def forward(self, x):
        if self.router_rule == 'sigmoid_external_bias_scale':
            b, l, w = x.shape
            flat, (weights, ids) = x.view(-1, w), self.router_weights(x)
            self.experts._apply_gate = lambda v: F.silu(v.chunk(2, -1)[0]) * v.chunk(2, -1)[1]
            return self.shared_experts(flat).view(b, l, w) + _grouped_mm_forward(self.experts, flat, ids, weights).view(b, l, w)
        shape, residual = x.shape, x
        x = x.reshape(-1, shape[-1])
        if self.router_rule is not None:
            weights, ids = self.router_weights(residual if self.router_rule in _RESIDUAL_ROUTER_RULES else x)
        elif self.softmax_all_then_topk_renormalize:
            weights, ids = torch.topk(torch.softmax(F.linear(x.reshape(-1, shape[-1]), self.gate.weight).float(), dim=-1), self.top_k, dim=-1)
            weights /= weights.sum(dim=-1, keepdim=True)
        elif self.softmax_before_topk:
            weights, ids = torch.topk(torch.softmax(F.linear(x, self.gate.weight), dim=-1, dtype=torch.float32), self.top_k, dim=-1)
            weights = weights.to(x.dtype)
        elif self.topk_softmax:
            selected, ids = torch.topk(F.linear(x, self.gate.weight).float(), self.top_k, dim=-1)
            weights = torch.softmax(selected, dim=-1).type_as(x)
        elif self.biased_selection:
            weights, ids = biased_weights(self.gate, self.e_score_correction_bias, x, self.top_k)
        elif self.group_limited:
            weights, ids = group_limited_weights(self.gate, x)
        else:
            logits = F.linear(x.reshape(-1, shape[-1]), self.gate.weight)
            weights, ids = torch.topk(torch.softmax(logits, dim=-1, dtype=torch.float32), self.top_k, dim=-1)
            if self.normalize:
                weights /= weights.sum(dim=-1, keepdim=True)
            weights = weights.to(logits.dtype)
        self.experts._apply_gate = self.activation
        result = _grouped_mm_forward(self.experts, x, ids, weights)
        result = result + F.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x) if self.shared_expert is not None else result
        if self.router_rule is not None:
            if self.router_rule in _RESIDUAL_ROUTER_RULES:
                return result.reshape(shape) + self.shared_experts(residual)
            result = result * self.output_scale if self.output_scale is not None else result
            if self.shared_experts is not None:
                shared = self.shared_experts(x)
                result = (result.float() + shared.float()).to(x.dtype) if self.fp32_combine else result + shared
                result = result / 2 if self.shared_combination == 'average' else result
            return result.reshape(shape)
        result = result.reshape(shape)
        result = result + self.shared_experts(x.view(shape) if self.transposed_experts else residual) if self.shared_experts is not None else result
        return self.post_mlp_layernorm(result) if self.post_mlp_layernorm is not None else result

    def router_weights(self, x):
        gate, rule, w, k = self.gate, self.router_rule, self.gate.weight, self.top_k
        if rule == 'selected_activation':
            weights, ids = torch.topk(F.linear(x, w), k, dim=-1)
            _require(gate.expert_selection_fn in ('softmax', 'sigmoid'), 'unsupported selected activation')
            if gate.expert_selection_fn == 'softmax':
                weights = F.softmax(weights, dim=1, dtype=torch.float)
            else:
                weights = F.sigmoid(weights)
                weights = weights / torch.sum(weights, dim=-1, keepdims=True) if gate.norm_topk_prob else weights
            return weights.to(x.dtype), ids
        if rule == 'sigmoid_external_bias_scale':
            return _select_top_weights(torch.sigmoid(F.linear(x.view(-1, w.shape[1]), w).to(torch.float32)), self.expert_bias, k, dim=1, eps=1e-20, scale=gate.route_scale)
        if rule == 'sigmoid_external_bias_epsilon_scale':
            logits = F.linear(x, w)
            return _select_top_weights(logits.sigmoid(), self.expert_bias, k, eps=1e-6, norm=gate.norm_topk_prob, scale=gate.routed_scaling_factor, type_as=logits)
        if rule == 'sigmoid_bias_epsilon_scale':
            return _select_top_weights(torch.sigmoid(F.linear(x.reshape(-1, w.shape[1]).float(), w.float())), self.e_score_correction_bias, k, sorted=False, eps=1e-20, scale=gate.router_scaling_factor)
        if rule == 'sigmoid_bias_probability_scale':
            return _select_top_weights(F.linear(x.view(-1, w.shape[1]).float(), w.float()).sigmoid(), gate.e_score_correction_bias, k, sorted=False, eps=1e-20, norm=gate.norm_topk_prob, scale=gate.routed_scaling_factor)
        if rule == 'sigmoid_bias_output_scale':
            logits = F.linear(x.reshape(-1, w.shape[1]), w).float()
            logits = torch.tanh(logits / gate.router_logit_softcapping) * gate.router_logit_softcapping if gate.router_logit_softcapping > 0.0 else logits
            scores = torch.sigmoid(logits)
            return _select_top_weights(scores, gate.e_score_correction_bias.to(scores.dtype), k, gdim=-1, cast=x.dtype)
        if rule == 'softmax_bias_clamp':
            scores = F.softmax(F.linear(x.float(), w.float()), dim=1, dtype=torch.float)
            ids = torch.topk(scores + gate.moe_statics.e_score_correction_bias.squeeze(), k, dim=-1)[1]
            weights = torch.gather(scores, dim=-1, index=ids)
            return (weights / torch.clamp(weights.sum(dim=-1, keepdim=True), min=gate.norm_min)).to(x.dtype), ids
        if rule == 'logit_bias_selected_sigmoid':
            logits = F.linear(x.reshape(-1, w.shape[1]).float(), w.float())
            ids = torch.topk(logits + gate.e_score_correction_bias, k, dim=-1)[1]
            weights = logits.gather(1, ids).sigmoid()
            return (weights / weights.sum(dim=-1, keepdim=True) if gate.norm_topk_prob else weights), ids
        if rule == 'unrenormalized_softmax_scale':
            scores = F.linear(x.view(-1, w.shape[1]).float(), w.float()).softmax(dim=-1, dtype=torch.float32)
            if gate.topk_method == 'group_limited_greedy':
                gs = scores.view(-1, gate.num_group, scores.shape[-1] // gate.num_group).max(dim=-1).values
                scores = scores.masked_fill(~_group_mask(gs, gate.num_group, gate.topk_group, scores.shape[-1]).bool(), 0.0)
            else:
                _require(gate.topk_method == 'greedy', 'unsupported softmax group selection')
            weights, ids = torch.topk(scores, k, dim=-1, sorted=False)
            return weights * gate.routed_scaling_factor, ids
        if rule == 'masked_independent_softmax':
            scores = F.linear(x, w)
            def pick(pool):
                thr, idx = pool.max(dim=-1, keepdim=True)
                mask = ((thr - scores) / scores.abs().clamp(min=thr)) > (2 * gate.router_jitter_noise)
                return torch.softmax(pool.masked_fill(mask, float('-inf')), dim=-1).gather(-1, idx), idx
            w1, i1 = pick(scores)
            w2, i2 = pick(torch.scatter(scores, -1, i1, float('-inf')))
            return torch.concat((w1, w2), dim=-1), torch.concat((i1, i2), dim=-1)
        raise ValueError('unsupported router arithmetic')

class FlattenAffineNorm(nn.Module):
    def __init__(self, norm, spec):
        super().__init__()
        self.norm, self.centered, self.weight = norm, spec['centered'], nn.Parameter(torch.ones(spec['affine_width']))
        self.bias = nn.Parameter(torch.zeros_like(self.weight)) if spec['bias'] else None
    def forward(self, x):
        normed = self.norm(x.float()).flatten(-2)
        if self.centered:
            return (normed * (1.0 + self.weight.float())).to(x.dtype)
        result = normed.to(x.dtype) * self.weight
        return result if self.bias is None else result + self.bias

class UnitNormMath(nn.Module):
    def __init__(self, eps):
        super().__init__()
        self.eps = eps
    def forward(self, x):
        v = x.float()
        return (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x)

def gaussian_sparse_gate(inputs, sparsity, *, probability=None):
    prob = torch.tensor(sparsity, dtype=torch.float32, device=inputs.device) if probability is None else probability
    mult = torch.distributions.Normal(0, 1).icdf(prob).type(inputs.dtype)
    return F.relu(inputs - (inputs.mean(dim=-1, keepdim=True) + inputs.std(dim=-1, keepdim=True, unbiased=False) * mult))

class MLPMath(nn.Module):
    def __init__(self, source, hidden_act, packed_view=False, names=None):
        super().__init__()
        if names is not None:
            self.gate_name, self.up_name, self.down_name, self.packed_name = *names, None
            _copy(self, source, *names)
        else:
            pair = linear_mlp_pair(source, packed=True)
            self.down_name = 'down_proj' if hasattr(source, 'down_proj') else pair[1]
            self.packed_name = 'gate_up_proj' if hasattr(source, 'gate_up_proj') else (pair[0] if pair else None)
            self.add_module(self.down_name, getattr(source, self.down_name))
            if self.packed_name:
                self.add_module(self.packed_name, getattr(source, self.packed_name))
                self.gate_name = self.up_name = None
            else:
                self.gate_name, self.up_name, self.gate_proj, self.up_proj = 'gate_proj', 'up_proj', source.gate_proj, source.up_proj
        self.hidden_act, self.packed_view, self.activation_sparsity = hidden_act, packed_view, getattr(source, 'activation_sparsity', 0.0)
        self.gate_multiplier, self.down_multiplier = getattr(source, 'gate_multiplier', None), getattr(source, 'down_multiplier', None)
        self.ffn_sub_norm = NormMath(source.ffn_sub_norm, False) if hasattr(source, 'ffn_sub_norm') else None
        if hidden_act == 'swiglu_clamp':
            self.alpha, self.limit = source.swiglu_alpha, source.swiglu_limit
    def forward(self, x):
        if self.packed_name:
            packed = getattr(self, self.packed_name)(x)
            if self.packed_view:
                packed = packed.view(*x.shape[:-1], 2, -1)
                gate, up = packed[..., 0, :], packed[..., 1, :]
            else:
                gate, up = packed.chunk(2, dim=-1)
        else:
            gate, up = getattr(self, self.gate_name)(x), getattr(self, self.up_name)(x)
        gate = gate * self.gate_multiplier if self.gate_multiplier is not None else gate
        gate = gaussian_sparse_gate(gate, self.activation_sparsity) if self.activation_sparsity > 0.0 else gate
        if self.hidden_act == 'swiglu_clamp':
            return getattr(self, self.down_name)(_clamped_swiglu(gate, up, self.alpha, self.limit))
        value = _apply_act(gate, self.hidden_act) * up
        value = self.ffn_sub_norm(value) if self.ffn_sub_norm is not None else value
        value = getattr(self, self.down_name)(value)
        return value * self.down_multiplier if self.down_multiplier is not None else value

def linear_binding(module):
    leaves = [(name, child) for name, child in module.named_modules() if type(child) is nn.Linear]
    _require(len(leaves) == 1, 'projection requires one unquantized linear weight owner')
    return leaves[0]

def linear_mlp_pair(module, packed=False):
    children = list(module.named_children())
    pair = [(n, c) for n, c in children if type(c) is nn.Linear]
    if (len(pair) == 2 and all(not list(c.parameters()) and not list(c.buffers()) for _, c in children if type(c) is not nn.Linear)
            and pair[0][1].weight.shape == (pair[1][1].weight.shape[1] * (2 if packed else 1), pair[1][1].weight.shape[0])):
        return tuple(name for name, _ in pair)
    return None

