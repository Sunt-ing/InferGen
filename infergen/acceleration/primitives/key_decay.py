import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.primitives.delta_layout import BoundDelta, delta_layout
from infergen.acceleration.primitives._common import (
    _frozen_param, _fused_in_proj, _run_delta_recurrence, _run_delta_slot_step,
)
from infergen.acceleration.specs import _as_slot_batch, _conv1d_seq, _conv1d_slot, _conv1d_varlen
from infergen.acceleration.structured_region import shallow_module_copy as _shallow_module_copy

def candidate(module):
    return delta_layout(module, keyed=True) is not None


class KeyDecayStep(nn.Module):
    def __init__(self, source):
        super().__init__()
        if not isinstance(source, BoundDelta):
            from infergen.acceleration.primitives.gated_delta_core import _bound_delta
            source, _ = _bound_delta(source, keyed=True)
        m = self.inner = nn.Module()
        m.full_gate = hasattr(source.forget_gate, 'f_proj')
        for n in ('conv1d', 'q_proj', 'k_proj', 'v_proj', 'b_proj', 'o_proj', *(('g_proj',) if m.full_gate else ('g_a_proj', 'g_b_proj'))):
            setattr(m, n, _shallow_module_copy(getattr(source, n), detach_params=True))
        fg = m.forget_gate = nn.Module()
        for n in (('f_proj',) if m.full_gate else ('f_a_proj', 'f_b_proj')):
            setattr(fg, n, _shallow_module_copy(getattr(source.forget_gate, n), detach_params=True))
        if m.full_gate:
            fg.lower_bound = source.forget_gate.lower_bound
        for n in ('A_log', 'dt_bias'):
            setattr(fg, n, _frozen_param(getattr(source.forget_gate, n)))
        m.o_norm = nn.Module()
        m.o_norm.weight = _frozen_param(source.o_norm.weight)
        m.eps, m.hidden_size, m.conv_dim, m.conv_kernel_size = source.o_norm.variance_epsilon, source.hidden_size, source.conv_dim, source.conv_kernel_size
        m.num_v_heads = m.num_k_heads = source.num_heads
        m.head_k_dim = m.head_v_dim = source.head_dim
        self._fused_proj_cache = None

    def _project_inputs(self, x):
        m = self.inner
        gate = m.forget_gate
        if m.full_gate:
            fp = _fused_in_proj(self, (m.q_proj, m.k_proj, m.v_proj, m.g_proj, gate.f_proj, m.b_proj))
            if fp is not None:
                fused_w, sizes = fp
                conv_sz = sizes[0] + sizes[1] + sizes[2]
                return F.linear(x, fused_w).split((conv_sz, sizes[3], sizes[4], sizes[5]), dim=-1)
            return torch.cat([m.q_proj(x), m.k_proj(x), m.v_proj(x)], dim=-1), m.g_proj(x), gate.f_proj(x), m.b_proj(x)
        fp = _fused_in_proj(self, (m.q_proj, m.k_proj, m.v_proj, m.g_a_proj, gate.f_a_proj, m.b_proj))
        if fp is not None:
            fused_w, sizes = fp
            conv_sz = sizes[0] + sizes[1] + sizes[2]
            qkv, ga, fa, b_raw = F.linear(x, fused_w).split((conv_sz, sizes[3], sizes[4], sizes[5]), dim=-1)
            return qkv, m.g_b_proj(ga), gate.f_b_proj(fa), b_raw
        return (torch.cat([m.q_proj(x), m.k_proj(x), m.v_proj(x)], dim=-1),
                m.g_b_proj(m.g_a_proj(x)), gate.f_b_proj(gate.f_a_proj(x)), m.b_proj(x))

    def _compute_gates(self, f_raw, b_raw, b, t, x_dtype):
        m = self.inner
        gate = m.forget_gate
        shape = (b, t, -1, m.head_k_dim)
        if m.full_gate:
            g = f_raw.float().view(b, t, m.num_k_heads, m.head_k_dim) + gate.dt_bias.view(1, 1, m.num_k_heads, m.head_k_dim)
            g = (gate.lower_bound * torch.sigmoid(gate.A_log.exp().view(1, 1, m.num_k_heads, 1) * g)).to(x_dtype)
        else:
            g = (f_raw.float() + gate.dt_bias.float().view(1, 1, -1)).view(shape)
            g = -torch.exp(gate.A_log.float()) * torch.where(g > 20.0, g, torch.log(1.0 + torch.exp(g)))
        return g.to(torch.float32), torch.sigmoid(b_raw).to(torch.float32)

    def _finish_output(self, output, z_raw, b, t, x_dtype):
        m = self.inner
        z = z_raw.view(b, t, -1, m.head_k_dim)
        output = output.to(x_dtype).float()
        output = (m.o_norm.weight.float() * (output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + m.eps)) * torch.sigmoid(z.float())).to(x_dtype)
        return m.o_proj(output.reshape(b, t, -1))

    def forward(self, x, conv, state):
        assert x.shape[1] == 1, 'key decay advances exactly one token'
        return self.sequence(x, conv, state)

    def _prepare_qkvgb(self, mixed, f_raw, b_raw, b, t, x_dtype):
        m = self.inner
        shape = (b, t, -1, m.head_k_dim)
        q, k, v = [val.view(shape).to(torch.float32) for val in torch.split(mixed, [m.num_v_heads * m.head_k_dim] * 3, dim=-1)]
        g, beta = self._compute_gates(f_raw, b_raw, b, t, x_dtype)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (1 / (q.shape[-1] ** .5))
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        return q, k, v, g, beta

    def _run_chunk(self, x, conv, state, *, inplace):
        m, (b, t, _) = self.inner, x.shape
        qkv, z_raw, f_raw, b_raw = self._project_inputs(x)
        mixed, next_conv = _conv1d_seq(
            qkv, conv, m.conv1d, length=t, out_dtype=x.dtype,
            groups=m.conv_dim, inplace=inplace, use_bias=False,
        )
        q, k, v, g, beta = self._prepare_qkvgb(mixed, f_raw, b_raw, b, t, x.dtype)
        output, next_state = _run_delta_recurrence(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            g.transpose(1, 2), beta.transpose(1, 2), state, vec_decay=True,
            head_k_dim=m.head_k_dim, head_v_dim=m.head_v_dim, inplace=inplace,
        )
        out = self._finish_output(output.transpose(1, 2), z_raw, b, t, x.dtype)
        return out if inplace else (out, next_conv, next_state.to(torch.float32))

    def step_chunk(self, x, conv, state):
        return self._run_chunk(x, conv, state, inplace=False)

    def step_static_b1(self, x, conv_buf, state_buf):
        return self._run_chunk(x, conv_buf, state_buf, inplace=True)

    def step_slot_batch(self, x, conv_pool, state_pool, slot_ids):
        orig_shape = x.shape
        x_b = _as_slot_batch(x, slot_ids)
        m, b = self.inner, x_b.shape[0]
        qkv, z_raw, f_raw, b_raw = self._project_inputs(x_b)
        mixed = _conv1d_slot(
            qkv, conv_pool, m.conv1d, slot_ids, out_dtype=x_b.dtype,
            groups=m.conv_dim, use_bias=False,
        )
        q, k, v, g, beta = self._prepare_qkvgb(mixed, f_raw, b_raw, b, 1, x_b.dtype)
        output = _run_delta_slot_step(
            q[:, 0], k[:, 0], v[:, 0], g[:, 0], beta[:, 0],
            state_pool, slot_ids, vec_decay=True,
        )
        return self._finish_output(output, z_raw, b, 1, x_b.dtype).reshape(orig_shape)

    def step_varlen_packed(self, x, cu_seqlens, max_seqlen, slot_ids, conv_pool, state_pool):
        from infergen.kernels import native_varlen_gated_delta_recurrence
        m, t_tot = self.inner, int(x.shape[1])
        k_w, k_state = int(m.conv1d.weight.shape[-1]), int(conv_pool.shape[-1])
        if not (x.is_cuda and k_w <= 16 and k_state <= 16 and m.head_k_dim <= 256 and m.head_v_dim <= 256):
            return None
        qkv, z_raw, f_raw, b_raw = self._project_inputs(x)
        mixed = _conv1d_varlen(qkv.squeeze(0), conv_pool, m.conv1d, cu_seqlens, max_seqlen, slot_ids, out_dtype=x.dtype).unsqueeze(0)
        q, k, v, g, beta = self._prepare_qkvgb(mixed, f_raw, b_raw, 1, t_tot, x.dtype)
        output = native_varlen_gated_delta_recurrence(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            g.transpose(1, 2), beta.transpose(1, 2), cu_seqlens, slot_ids, state_pool, vec_decay=True,
        ).transpose(1, 2).contiguous()
        return self._finish_output(output, z_raw, 1, t_tot, x.dtype)

    def sequence(self, x, conv, state, *, use_triton=False):
        m, (b, t, _) = self.inner, x.shape
        shape, conv = (b, t, -1, m.head_k_dim), conv.clone()
        joined = torch.cat([conv, torch.cat([m.q_proj(x), m.k_proj(x), m.v_proj(x)], dim=-1).transpose(1, 2)], dim=-1).to(m.conv1d.weight.dtype)
        conv.copy_(joined[:, :, -conv.shape[-1]:])
        mixed = F.silu(F.conv1d(joined, m.conv1d.weight.squeeze(1).unsqueeze(1), None, padding=0, groups=m.conv_dim)[:, :, -t:]).to(x.dtype).transpose(1, 2)
        q, k, v = [val.view(shape) for val in torch.split(mixed, [m.num_v_heads * m.head_k_dim] * 3, dim=-1)]
        gate = m.forget_gate
        if m.full_gate:
            g = gate.f_proj(x).float().view(b, t, m.num_k_heads, m.head_k_dim) + gate.dt_bias.view(1, 1, m.num_k_heads, m.head_k_dim)
            g = (gate.lower_bound * torch.sigmoid(gate.A_log.exp().view(1, 1, m.num_k_heads, 1) * g)).to(x.dtype)
        else:
            g = (gate.f_b_proj(gate.f_a_proj(x)).float() + gate.dt_bias.float().view(1, 1, -1)).view(shape)
            g = -torch.exp(gate.A_log.float()) * torch.where(g > 20.0, g, torch.log(1.0 + torch.exp(g)))
        q, k, v, g, beta = [val.to(torch.float32) for val in (q, k, v, g, torch.sigmoid(m.b_proj(x)))]
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (1 / (q.shape[-1] ** .5))
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        from infergen.kernels import _HAS_TRITON, gated_delta_recurrence_triton
        if use_triton and _HAS_TRITON and x.is_cuda and m.head_k_dim <= 256 and m.head_v_dim <= 256:
            output, next_state = gated_delta_recurrence_triton(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                g.transpose(1, 2), beta.transpose(1, 2), state.to(torch.float32),
                vec_decay=True,
            )
            output = output.transpose(1, 2)
        else:
            output, next_state = torch.zeros(b, t, k.shape[2], v.shape[-1], dtype=v.dtype, device=v.device), state.clone().to(v)
            for pos in range(t):
                qt, kt, vt = q[:, pos], k[:, pos], v[:, pos]
                next_state = next_state * g[:, pos][..., None].exp()
                delta = (vt - (next_state * kt[..., None]).sum(dim=-2)) * beta[:, pos][..., None]
                next_state = next_state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
                output[:, pos] = (next_state * qt.unsqueeze(-1)).sum(dim=-2)
        z = (m.g_proj(x) if m.full_gate else m.g_b_proj(m.g_a_proj(x))).view(shape)
        output = output.to(x.dtype).float()
        output = (m.o_norm.weight.float() * (output * torch.rsqrt(output.pow(2).mean(-1, keepdim=True) + m.eps)) * torch.sigmoid(z.float())).to(x.dtype)
        return m.o_proj(output.reshape(b, t, -1)), conv, next_state.to(torch.float32)


def _certify_key_decay(module):
    from infergen.acceleration.primitives.gated_delta_core import _certify_delta
    return _certify_delta(module, keyed=True)


def _register_primitive():
    from infergen.acceleration.primitives.registry import REGISTRY, PrimitiveSpec
    REGISTRY.register(PrimitiveSpec(
        name='key_decay',
        family='vector_decay_delta_recurrence',
        match=candidate,
        certify=_certify_key_decay,
        step_cls=KeyDecayStep,
        description='Vector-decay delta-rule recurrent transition with causal depthwise conv1d.',
    ))


_register_primitive()
