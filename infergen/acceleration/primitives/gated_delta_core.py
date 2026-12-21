import importlib
import inspect
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.primitives import lightning_attention as _la, key_decay as _kd
from infergen.acceleration.primitives.registry import REGISTRY, PrimitiveSpec
from infergen.acceleration.primitives.delta_layout import BoundDelta, delta_layout
from infergen.acceleration.primitives._common import (
    _certify_step_ssa, _frozen_param, _fused_in_proj, _rollout_step_reference,
    _run_delta_recurrence, _run_delta_slot_step,
)
from infergen.acceleration.specs import (
    MixerStepCache, _as_slot_batch, _conv1d_seq, _conv1d_slot, _conv1d_varlen,
)
from infergen.acceleration.specs.core_specs import _tracked_certify
from infergen.acceleration.structured_region import shallow_module_copy as _shallow_module_copy

_CERTIFIED_DELTAS = {}
_CERTIFIED_MOE = {}
_MISSING_ATTR = object()

class SourceStep(nn.Module):
    def __init__(self, module, **kwargs):
        super().__init__()
        self.inner, self.kwargs = module, kwargs
        self._cache_kw = 'cache' if 'cache' in inspect.signature(module.forward).parameters else 'cache_params'
    def forward(self, x, conv, state):
        cache = MixerStepCache(conv, state, getattr(self.inner, 'layer_idx', 0), strict_single_state=True)
        return self.inner(x, **{self._cache_kw: cache}, **self.kwargs), cache.conv, cache.recurrent

@contextmanager
def reference_kernels(module):
    ns, saved = importlib.import_module(type(module).__module__), {}
    for name, fn in list(vars(ns).items()):
        if inspect.isfunction(fn) and hasattr(fn, '__wrapped__'):
            saved[name] = fn
            while hasattr(fn, '__wrapped__'):
                fn = fn.__wrapped__
            setattr(ns, name, fn)
    try:
        yield
    finally:
        for name, fn in saved.items():
            setattr(ns, name, fn)

class DeltaStep(nn.Module):
    def __init__(self, module):
        super().__init__()
        if not isinstance(module, BoundDelta):
            module, _ = _bound_delta(module, keyed=False)
        m = self.inner = nn.Module()
        for name in ('hidden_size', 'num_v_heads', 'num_k_heads', 'head_k_dim', 'head_v_dim', 'key_dim', 'value_dim', 'conv_dim', 'conv_kernel_size'):
            setattr(m, name, getattr(module, name))
        m.separate = hasattr(module, 'o_norm')
        norm = module.o_norm if m.separate else module.norm
        m.layer_norm_epsilon, m.allow_neg_eigval = (norm.variance_epsilon if m.separate else module.layer_norm_epsilon), getattr(module, 'allow_neg_eigval', False)
        for name in ('conv1d', 'out_proj', 'in_proj_qkvz', 'in_proj_ba', 'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a',
                     'q_proj', 'k_proj', 'v_proj', 'g_proj', 'a_proj', 'b_proj', 'o_proj'):
            if hasattr(module, name):
                setattr(m, name, _shallow_module_copy(getattr(module, name), detach_params=True))
        m.A_log, m.dt_bias, cnorm = _frozen_param(module.A_log), _frozen_param(module.dt_bias), nn.Module()
        cnorm.weight, cnorm.activation = _frozen_param(norm.weight), getattr(norm, 'activation', 'silu')
        setattr(m, 'o_norm' if m.separate else 'norm', cnorm)
        self._fused_proj_cache = None

    def _project_inputs(self, x):
        m = self.inner
        batch, length, _ = x.shape
        ratio = m.num_v_heads // m.num_k_heads
        if hasattr(m, 'in_proj_qkvz'):
            vg = m.head_v_dim * ratio
            fp = _fused_in_proj(self, (m.in_proj_qkvz, m.in_proj_ba))
            if fp is not None:
                fused_w, sizes = fp
                qkvz_raw, ba_raw = F.linear(x, fused_w).split(sizes, dim=-1)
            else:
                qkvz_raw, ba_raw = m.in_proj_qkvz(x), m.in_proj_ba(x)
            qkvz = qkvz_raw.view(batch, length, m.num_k_heads, 2 * m.head_k_dim + 2 * vg)
            ba = ba_raw.view(batch, length, m.num_k_heads, 2 * ratio)
            q, k, v, z = torch.split(qkvz, [m.head_k_dim, m.head_k_dim, vg, vg], dim=3)
            b, a = (t.reshape(batch, length, m.num_v_heads) for t in torch.split(ba, [ratio, ratio], dim=3))
            v, z = (t.reshape(batch, length, -1, m.head_v_dim) for t in (v, z))
            mixed = torch.cat(tuple(t.reshape(batch, length, -1) for t in (q, k, v)), dim=-1)
            return mixed, z, b, a
        if m.separate:
            fp = _fused_in_proj(self, (m.q_proj, m.k_proj, m.v_proj, m.g_proj, m.b_proj, m.a_proj))
            if fp is not None:
                fused_w, sizes = fp
                conv_sz = sizes[0] + sizes[1] + sizes[2]
                return F.linear(x, fused_w).split((conv_sz, sizes[3], sizes[4], sizes[5]), dim=-1)
            return torch.cat([m.q_proj(x), m.k_proj(x), m.v_proj(x)], dim=-1), m.g_proj(x), m.b_proj(x), m.a_proj(x)
        fp = _fused_in_proj(self, (m.in_proj_qkv, m.in_proj_z, m.in_proj_b, m.in_proj_a))
        if fp is not None:
            fused_w, sizes = fp
            mixed, z_raw, b, a = F.linear(x, fused_w).split(sizes, dim=-1)
        else:
            mixed, z_raw, b, a = m.in_proj_qkv(x), m.in_proj_z(x), m.in_proj_b(x), m.in_proj_a(x)
        return mixed, z_raw.reshape(batch, length, -1, m.head_v_dim), b, a

    def _finish_output(self, output, z, batch, length, out_dtype):
        m = self.inner
        norm = m.o_norm if m.separate else m.norm
        use_silu = norm.activation in ('silu', 'swish')
        if output.is_cuda and z.is_cuda and m.head_v_dim <= 8192:
            from infergen.kernels import native_gated_rms_norm
            y_norm = native_gated_rms_norm(
                output.to(out_dtype).reshape(-1, m.head_v_dim),
                z.reshape(-1, m.head_v_dim),
                norm.weight,
                float(m.layer_norm_epsilon),
                int(m.head_v_dim),
                gate_before_norm=False,
                use_silu=use_silu,
                out_dtype=out_dtype,
            )
            if hasattr(m, 'in_proj_qkvz'):
                y_out = y_norm.reshape(z.shape).reshape(batch, length, -1)
            else:
                y_out = y_norm.reshape(batch, length, -1)
            return m.o_proj(y_out) if m.separate else m.out_proj(y_out)
        output = output.to(out_dtype)
        original_shape = z.shape
        output, z = output.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)
        dtype = output.dtype
        output = output.float()
        output = output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + m.layer_norm_epsilon)
        output = norm.weight * output.to(dtype)
        output = output * (F.silu(z.float()) if use_silu else z.float().sigmoid())
        output = output.to(dtype)
        if hasattr(m, 'in_proj_qkvz'):
            output = output.reshape(original_shape).reshape(batch, length, -1)
        else:
            output = output.reshape(batch, length, -1)
        return m.o_proj(output) if m.separate else m.out_proj(output)

    def forward(self, x, conv, state):
        m, (batch, length, _) = self.inner, x.shape
        assert length == 1, 'DeltaStep advances exactly one token row'
        ratio = m.num_v_heads // m.num_k_heads
        if hasattr(m, 'in_proj_qkvz'):
            vg = m.head_v_dim * ratio
            qkvz = m.in_proj_qkvz(x).view(batch, length, m.num_k_heads, 2 * m.head_k_dim + 2 * vg)
            ba = m.in_proj_ba(x).view(batch, length, m.num_k_heads, 2 * ratio)
            q, k, v, z = torch.split(qkvz, [m.head_k_dim, m.head_k_dim, vg, vg], dim=3)
            b, a = (t.reshape(batch, length, m.num_v_heads) for t in torch.split(ba, [ratio, ratio], dim=3))
            v, z = (t.reshape(batch, length, -1, m.head_v_dim) for t in (v, z))
            mixed = torch.cat(tuple(t.reshape(batch, length, -1) for t in (q, k, v)), dim=-1)
        elif m.separate:
            mixed, z, b, a = torch.cat([m.q_proj(x), m.k_proj(x), m.v_proj(x)], dim=-1), m.g_proj(x), m.b_proj(x), m.a_proj(x)
        else:
            mixed, z, b, a = m.in_proj_qkv(x), m.in_proj_z(x).reshape(batch, length, -1, m.head_v_dim), m.in_proj_b(x), m.in_proj_a(x)
        conv = conv.clone()
        joined = torch.cat([conv, mixed.transpose(1, 2)], dim=-1).to(m.conv1d.weight.dtype)
        conv.copy_(joined[:, :, -conv.shape[-1]:])
        mixed = F.silu(F.conv1d(joined, m.conv1d.weight.squeeze(1).unsqueeze(1), None, padding=0, groups=m.conv_dim)[:, :, -length:]).to(x.dtype).transpose(1, 2)
        q, k, v = torch.split(mixed, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        sfn = (lambda t, d: t.view(batch, length, -1, d)) if m.separate else (lambda t, d: t.reshape(batch, length, -1, d))
        q, k, v = sfn(q, m.head_k_dim), sfn(k, m.head_k_dim), sfn(v, m.head_v_dim)
        beta = b.sigmoid() * 2.0 if m.allow_neg_eigval else b.sigmoid()
        g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
        if ratio > 1:
            q, k = (t.repeat_interleave(ratio, dim=2) for t in (q, k))
        q, k, v, beta, g = [t.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format) for t in (q, k, v, beta, g)]
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / (q.shape[-1] ** .5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        next_state, output, (qt, kt, vt) = state.clone().to(v), torch.zeros_like(v), (q[:, :, 0], k[:, :, 0], v[:, :, 0])
        next_state = next_state * g[:, :, 0].exp()[..., None, None]
        delta = (vt - (next_state * kt.unsqueeze(-1)).sum(dim=-2)) * beta[:, :, 0].unsqueeze(-1)
        next_state = next_state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        output[:, :, 0] = (next_state * qt.unsqueeze(-1)).sum(dim=-2)
        output = output.transpose(1, 2).contiguous().to(x.dtype)
        original_shape, (output, z) = z.shape, (output.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim))
        dtype, norm = output.dtype, (m.o_norm if m.separate else m.norm)
        output = output.float()
        output = norm.weight * (output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + m.layer_norm_epsilon)).to(dtype)
        output = (output * (F.silu(z.float()) if norm.activation in ('silu', 'swish') else z.float().sigmoid())).to(dtype)
        output = output.reshape(original_shape).reshape(batch, length, -1) if hasattr(m, 'in_proj_qkvz') else output.reshape(batch, length, -1)
        return (m.o_proj(output) if m.separate else m.out_proj(output)), conv, next_state

    def _prepare_qkvgb(self, mixed, b, a, batch, length):
        m = self.inner
        q, k, v = torch.split(mixed, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        sfn = (lambda t, d: t.view(batch, length, -1, d)) if m.separate else (lambda t, d: t.reshape(batch, length, -1, d))
        q, k, v = sfn(q, m.head_k_dim), sfn(k, m.head_k_dim), sfn(v, m.head_v_dim)
        beta = b.sigmoid() * 2.0 if m.allow_neg_eigval else b.sigmoid()
        g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
        ratio = m.num_v_heads // m.num_k_heads
        if ratio > 1:
            q, k = (t.repeat_interleave(ratio, dim=2) for t in (q, k))
        q, k, v, beta, g = [t.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                            for t in (q, k, v, beta, g)]
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / (q.shape[-1] ** .5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        return q, k, v, beta, g

    def _run_chunk(self, x, conv, state, *, inplace):
        m = self.inner
        batch, length, _ = x.shape
        mixed, z, b, a = self._project_inputs(x)
        mixed, next_conv = _conv1d_seq(
            mixed, conv, m.conv1d, length=length, out_dtype=x.dtype,
            groups=m.conv_dim, inplace=inplace, use_bias=False,
        )
        from infergen import kernels as _nc
        can_chunk = (
            x.is_cuda and length >= 32 and m.head_k_dim <= 256 and m.head_v_dim <= 256
            and (not inplace or (not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing()))
        )
        if can_chunk:
            cu = torch.arange(0, (batch + 1) * length, length, dtype=torch.int32, device=x.device)
            sids = torch.arange(batch, dtype=torch.int64, device=x.device)
            dst_state = state if inplace else torch.empty_like(state, dtype=torch.float32)
            out_c = _nc.native_chunk_gated_delta_varlen(
                mixed.reshape(batch * length, -1), b.reshape(batch * length, -1), a.reshape(batch * length, -1),
                m.A_log, m.dt_bias, cu, sids, dst_state,
                num_k_heads=m.num_k_heads, num_v_heads=m.num_v_heads,
                head_k_dim=m.head_k_dim, head_v_dim=m.head_v_dim,
                allow_neg_eigval=m.allow_neg_eigval,
                init_state=state.to(torch.float32),
            )
            if out_c is not None:
                out = self._finish_output(out_c.reshape(batch, length, m.num_v_heads, m.head_v_dim), z, batch, length, x.dtype)
                return out if inplace else (out, next_conv, dst_state)
        q, k, v, beta, g = self._prepare_qkvgb(mixed, b, a, batch, length)
        output, next_state = _run_delta_recurrence(
            q, k, v, g, beta, state, vec_decay=False,
            head_k_dim=m.head_k_dim, head_v_dim=m.head_v_dim, inplace=inplace,
        )
        out = self._finish_output(output.transpose(1, 2).contiguous(), z, batch, length, x.dtype)
        return out if inplace else (out, next_conv, next_state)

    def step_chunk(self, x, conv, state):
        return self._run_chunk(x, conv, state, inplace=False)

    def step_static_b1(self, x, conv_buf, state_buf):
        return self._run_chunk(x, conv_buf, state_buf, inplace=True)

    def step_slot_batch(self, x, conv_pool, state_pool, slot_ids):
        from infergen import kernels as _nc
        orig_shape = x.shape
        x_b = _as_slot_batch(x, slot_ids)
        m, batch = self.inner, x_b.shape[0]
        mixed, z, b, a = self._project_inputs(x_b)
        mixed = _conv1d_slot(
            mixed, conv_pool, m.conv1d, slot_ids, out_dtype=x_b.dtype,
            groups=m.conv_dim, use_bias=False,
        )
        if x_b.is_cuda and state_pool.is_cuda and m.head_k_dim <= 256 and m.head_v_dim <= 256:
            output = _nc.native_gated_delta_slot_step_fused(
                mixed.squeeze(1), b.squeeze(1), a.squeeze(1), m.A_log, m.dt_bias,
                state_pool, slot_ids,
                m.num_k_heads, m.num_v_heads, m.head_k_dim, m.head_v_dim, m.allow_neg_eigval,
            ).reshape(batch, 1, m.num_v_heads, m.head_v_dim)
        else:
            q, k, v, beta, g = self._prepare_qkvgb(mixed, b, a, batch, 1)
            output = _run_delta_slot_step(
                q[:, :, 0], k[:, :, 0], v[:, :, 0], g[:, :, 0], beta[:, :, 0],
                state_pool, slot_ids, vec_decay=False,
            )
        return self._finish_output(output, z, batch, 1, x_b.dtype).reshape(orig_shape)

    def step_varlen_packed(self, x, cu_seqlens, max_seqlen, slot_ids, conv_pool, state_pool):
        from infergen.kernels import native_chunk_gated_delta_varlen, native_varlen_gated_delta_recurrence
        m, t_tot = self.inner, int(x.shape[1])
        k_w, k_state = int(m.conv1d.weight.shape[-1]), int(conv_pool.shape[-1])
        if not (x.is_cuda and k_w <= 16 and k_state <= 16 and m.head_k_dim <= 256 and m.head_v_dim <= 256):
            return None
        mixed, z, b, a = self._project_inputs(x)
        mixed_2d = _conv1d_varlen(mixed.squeeze(0), conv_pool, m.conv1d, cu_seqlens, max_seqlen, slot_ids, out_dtype=x.dtype)
        if max_seqlen >= 32:
            output = native_chunk_gated_delta_varlen(
                mixed_2d, b.squeeze(0), a.squeeze(0), m.A_log, m.dt_bias,
                cu_seqlens, slot_ids, state_pool,
                num_k_heads=m.num_k_heads, num_v_heads=m.num_v_heads,
                head_k_dim=m.head_k_dim, head_v_dim=m.head_v_dim,
                allow_neg_eigval=m.allow_neg_eigval,
            )
            if output is not None:
                return self._finish_output(output.unsqueeze(0), z, 1, t_tot, x.dtype)
        q, k, v, beta, g = self._prepare_qkvgb(mixed_2d.unsqueeze(0), b, a, 1, t_tot)
        output = native_varlen_gated_delta_recurrence(
            q, k, v, g, beta, cu_seqlens, slot_ids, state_pool, vec_decay=False,
        ).transpose(1, 2).contiguous()
        return self._finish_output(output, z, 1, t_tot, x.dtype)

def _delta_only_candidate(module):
    return delta_layout(module, keyed=False) is not None


def candidate(module):
    return REGISTRY.match_module(module) is not None


def _step_math(module):
    spec = REGISTRY.match_module(module)
    if spec is None:
        raise ValueError('No matching recurrent primitive')
    return spec.step_cls(module)


def certify(module):
    result = REGISTRY.certify_module(module)
    if result is None or result[1] is not True:
        raise ValueError('No certified recurrent primitive')
    return True


def _certify_delta(module, *, keyed=False):
    _bound_delta(module, keyed=keyed)
    return True


def _bound_delta(source, *, keyed):
    from infergen.acceleration.structured_region import structural_certify_key
    layout = delta_layout(source, keyed=keyed)
    if layout is None:
        raise ValueError('No compatible delta projection, gate or convolution geometry')
    cache_key = structural_certify_key(source, extra=('gated_delta', keyed))
    def verify():
        value_error = None
        runtime_error = None
        for variant in layout.variants():
            try:
                return variant, _verify_delta(source, variant)
            except torch.OutOfMemoryError:
                raise
            except ValueError as error:
                value_error = value_error or error
            except RuntimeError as error:
                runtime_error = runtime_error or error
        raise value_error or runtime_error

    layout, roles = _tracked_certify(source, _CERTIFIED_DELTAS, cache_key, verify, store=True)
    return layout.bind(source, roles), roles


def _verify_delta(source, layout):
    module = layout.bind(source, layout.paths)
    full_gate = layout.keyed and hasattr(module.forget_gate, 'f_proj')
    norm = module.o_norm if hasattr(module, 'o_norm') else module.norm
    if norm.activation not in (('sigmoid',) if layout.keyed else ('silu', 'swish', 'sigmoid')):
        raise ValueError('Unsupported delta output gate')
    canonical = _kd.KeyDecayStep if layout.keyed else DeltaStep
    dev, dt = module.conv1d.weight.device, module.conv1d.weight.dtype
    roles = None
    for size in (1, 2):
        canon_step = canonical(module)
        x_dt = next(m.weight.dtype for m in canon_step.inner.children() if type(m) is nn.Linear)
        args = (
            torch.randn(size, 1, module.hidden_size, device=dev, dtype=x_dt),
            torch.randn(size, module.conv_dim, module.conv_kernel_size - int(full_gate), device=dev, dtype=dt),
            torch.randn(size, module.num_v_heads, module.head_k_dim, module.head_v_dim, device=dev, dtype=torch.float32),
        )
        batch = torch.export.Dim('delta_batch', min=2, max=64)
        dyn = ({0: batch}, {0: batch}, {0: batch}) if size == 2 else None
        with reference_kernels(source), torch.no_grad():
            wrappers = [SourceStep(source), canon_step]
            if full_gate:
                wrappers.append(SourceStep(source, position_embeddings=tuple(
                    torch.randn(size, 1, module.head_dim, device=dev, dtype=x_dt) for _ in range(2))))
            roles = _certify_step_ssa(
                wrappers, args, dyn, ('x', 'conv', 'state'),
                'gated delta single-step arithmetic does not match the native transition',
                infer_paths=roles is None,
                source_weights=None if roles is None else {'inner.' + path: role for role, path in roles.items()},
            )
        layout.validate(source, roles)
        module = layout.bind(source, roles)
    return roles


class DeltaReference(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.linear = _la.LightningReference(module) if _la.candidate(module) else None
        if self.linear is None:
            self.math = _step_math(module)
    def forward(self, x, positions=None):
        if self.linear is not None:
            return self.linear(x, positions)
        m, b = self.math.inner, (1 if x.ndim == 2 else x.shape[0])
        conv = x.new_zeros(b, m.conv_dim, m.conv_kernel_size)
        state = x.new_zeros(b, m.num_v_heads, m.head_k_dim, m.head_v_dim, dtype=torch.float32)
        if isinstance(self.math, _kd.KeyDecayStep):
            unbatched = x.ndim == 2
            result = self.math.sequence(x.unsqueeze(0) if unbatched else x, conv, state)[0]
            return result.squeeze(0) if unbatched else result
        return _rollout_step_reference(self.math, x, (conv, state))

def specification(module):
    base = dict(arithmetic_certificate='single_step_ssa', state_owner='engine_recurrent_cache')
    if _la.candidate(module):
        paths, eps = _la.certified_layout(module)
        proj = module.get_submodule(paths['qkv_proj.weight'].removesuffix('.weight'))
        slope = getattr(module, paths['slope_rate'])
        base['weight_paths'] = paths.copy()
        return dict(base, state_owner='engine_linear_cache', lightning=True, interleaved=False, slope_rate=slope.tolist(),
                    config=dict(hidden_size=proj.in_features, hidden_act='silu', num_attention_heads=slope.shape[0],
                                head_dim=proj.out_features // (3 * slope.shape[0]), block=getattr(module, 'block_size', 256),
                                rms_norm_eps=eps, lightning=True))
    keyed = _kd.candidate(module)
    module, paths = _bound_delta(module, keyed=keyed)
    base['weight_paths'] = paths.copy()
    conv_state = [module.conv_dim, module.conv_kernel_size - 1]
    common_cfg = dict(hidden_size=module.hidden_size, hidden_act=module.activation, linear_conv_kernel_dim=module.conv_kernel_size)
    if keyed:
        full_gate, h, d, k = hasattr(module.forget_gate, 'f_proj'), module.num_heads, module.head_dim, module.conv_kernel_size
        gate_cfg = dict(use_full_rank_gate=True, gate_lower_bound=module.forget_gate.lower_bound) if full_gate else {}
        return dict(base, interleaved=False, key_decay=True, full_gate=full_gate, state=dict(conv=conv_state, recurrent=[h, d, d]),
                    config=dict(common_cfg, linear_num_key_heads=h, linear_num_value_heads=h, linear_key_head_dim=d, linear_value_head_dim=d,
                                rms_norm_eps=module.o_norm.variance_epsilon, key_decay=True,
                                linear_attn_config=dict(head_dim=d, num_heads=h, short_conv_kernel_size=k, **gate_cfg)))
    separate = hasattr(module, 'o_norm')
    norm = module.o_norm if separate else module.norm
    fields = dict(common_cfg, rms_norm_eps=norm.variance_epsilon if separate else module.layer_norm_epsilon,
                  linear_num_key_heads=module.num_k_heads, linear_num_value_heads=module.num_v_heads,
                  linear_key_head_dim=module.head_k_dim, linear_value_head_dim=module.head_v_dim,
                  output_gate_type=getattr(norm, 'activation', 'silu'),
                  linear_allow_neg_eigval=module.allow_neg_eigval)
    return dict(base, config=fields, interleaved=hasattr(module, 'in_proj_qkvz'), separate=separate,
                state=dict(conv=conv_state, recurrent=[module.num_v_heads, module.head_v_dim, module.head_k_dim]))

def _mixer_candidate(module):
    from infergen.acceleration import specs as _ms
    return _ms.block_scan_candidate(module) or _ms.single_step_mixer_candidate(module)

_BOUNDARY_NEUTRAL_KWARGS = frozenset((
    'past_key_values', 'cache', 'use_cache', 'output_attentions',
    'cache_position', 'position_embeddings', 'position_ids',
))

def _make_boundary_forward(*, is_moe, is_linear, allow_pos_emb, explicit_params):
    def _boundary_forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        if is_moe:
            if cache_params is not None or attention_mask is not None or kwargs:
                raise ValueError('capture boundary requires unmasked, uncached source input with no extra kwargs')
            return hidden_states.clone()
        if cache_params is not None or attention_mask is not None:
            raise ValueError('capture boundary requires unpadded, uncached source input')
        extra = set(kwargs) - _BOUNDARY_NEUTRAL_KWARGS
        if extra:
            raise ValueError(f'capture boundary rejected uncertified kwargs: {sorted(extra)}')
        if (kwargs.get('past_key_values') is not None or kwargs.get('cache') is not None
                or kwargs.get('use_cache') or kwargs.get('output_attentions')):
            raise ValueError('capture boundary requires uncached source input')
        if kwargs.get('position_embeddings') is not None and not allow_pos_emb:
            raise ValueError('capture boundary rejected uncertified position_embeddings')
        if kwargs.get('position_ids') is not None and not is_linear and 'position_ids' in explicit_params:
            raise ValueError('capture boundary rejected uncertified position_ids')
        return (hidden_states.clone(), None) if is_linear else hidden_states.clone()
    return _boundary_forward

@contextmanager
def capture_boundaries(source, *, include_moe=False):
    import inspect
    from infergen.acceleration import specs as _ms
    from infergen.acceleration.structured_region import moe_candidate as _moe_candidate
    saved = []
    has_boundary = any(candidate(m) or _mixer_candidate(m) for m in source.modules())
    try:
        for module in source.modules():
            is_delta = candidate(module)
            is_block = not is_delta and _ms.block_scan_candidate(module)
            is_single = not is_delta and not is_block and _ms.single_step_mixer_candidate(module)
            if not (is_delta or is_block or is_single or (include_moe and has_boundary and _moe_candidate(module))):
                continue
            try:
                if is_delta:
                    certify(module)
                elif is_block:
                    _ms.certify_block_scan_native(module)
                elif is_single:
                    _ms.certify_mixer(module)
                else:
                    from infergen.acceleration.primitives.engine_plan import moe_math
                    moe_math(module)
            except Exception as error:
                from infergen.compiler.capture.algebra_core import Unsupported
                raise Unsupported(f'Native arithmetic certification refused: {error}') from error
            orig_attr = module.__dict__.get('forward', _MISSING_ATTR)
            try:
                explicit_params = frozenset(inspect.signature(module.forward).parameters)
            except (TypeError, ValueError):
                explicit_params = frozenset()
            is_moe = not (is_delta or is_block or is_single)
            is_linear = _la.candidate(module)
            key_layout = delta_layout(module, keyed=True) if is_delta else None
            allow_pos_emb = is_block or is_linear or bool(key_layout and 'forget_gate.f_proj.weight' in key_layout.paths)
            saved.append((module, orig_attr))
            module.forward = MethodType(
                _make_boundary_forward(
                    is_moe=is_moe,
                    is_linear=is_linear,
                    allow_pos_emb=allow_pos_emb,
                    explicit_params=explicit_params,
                ),
                module,
            )
        yield {id(m) for m, _ in saved}
    finally:
        for module, orig_attr in reversed(saved):
            module.__dict__.pop('forward', None) if orig_attr is _MISSING_ATTR else module.__dict__.__setitem__('forward', orig_attr)


def _register_primitive():
    REGISTRY.register(PrimitiveSpec(
        name='gated_delta',
        family='delta_rule_recurrence',
        match=_delta_only_candidate,
        certify=_certify_delta,
        step_cls=DeltaStep,
        description='Scalar-decay gated delta-rule recurrent transition with causal depthwise conv1d.',
    ))


_register_primitive()
