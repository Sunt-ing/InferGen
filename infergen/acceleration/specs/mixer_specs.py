# Portions (`scan_pad`, `scan_chunks`, `scan_segment_sum`, `block_scan`) are
# adapted and modified from HuggingFace Transformers v5.22.2
# (mamba2/modeling_mamba2.py), Copyright 2024 state-spaces/mamba2 org and
# HuggingFace Inc. team, licensed under Apache-2.0 (see LICENSE).
"""Block-scan and selective mixer math specs, step modules, and certification."""
from contextlib import contextmanager
import hashlib
import inspect
import math
import operator
from types import MethodType, SimpleNamespace

import torch
from torch import nn
from torch.fx import Graph
from torch.nn import functional as F

from infergen.acceleration.structured_region import reference as _reference

from infergen.acceleration.specs.core_specs import (
    _MIXER_CAPTURES,
    _CERTIFIED_BLOCK_SCANS,
    _CERTIFIED_MIXER_SHA,
    _MISSING_ATTR,
    _require,
    _copy,
    _make_mod,
    _attr_path,
    _all_type,
    _norm_eps,
    _causal_dw_conv,
    _tracked_certify,
)
from infergen.acceleration.specs.attention_specs import (
    _has_mixer_core,
    block_scan_candidate,
)

def scan_pad(input_tensor, pad_size):
    return F.pad(input_tensor, (0, 0, 0, 0, 0, pad_size, 0, 0) if len(input_tensor.shape) == 4 else (0, 0, 0, pad_size, 0, 0), mode='constant', value=0)

def scan_chunks(input_tensor, pad_size, chunk_size):
    t = scan_pad(input_tensor, pad_size)
    return t.reshape(t.shape[0], -1, chunk_size, *t.shape[2:])

def scan_segment_sum(input_tensor):
    cs = input_tensor.size(-1)
    input_tensor = input_tensor[..., None].expand(*input_tensor.size(), cs)
    segsum = torch.cumsum(input_tensor.masked_fill(~torch.tril(torch.ones(cs, cs, device=input_tensor.device, dtype=torch.bool), diagonal=-1), 0), dim=-2)
    return segsum.masked_fill(~torch.tril(torch.ones(cs, cs, device=input_tensor.device, dtype=torch.bool), diagonal=0), -torch.inf)

def block_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_limit=(0., float('inf'))):
    batch_size, seq_len, num_heads, head_dim = hidden_states.shape
    dt = torch.clamp(F.softplus(dt + dt_bias.to(dt.dtype)), min=dt_limit[0], max=dt_limit[1])
    hidden_states, rep = hidden_states.float(), num_heads // B.shape[2]
    B, C = B.float().repeat_interleave(rep, dim=2, output_size=num_heads), C.float().repeat_interleave(rep, dim=2, output_size=num_heads)
    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    D_residual = D[..., None] * scan_pad(hidden_states, pad_size)
    hidden_states, A = hidden_states * dt[..., None].float(), A.to(hidden_states.dtype) * dt.float()
    hidden_states, A, B, C = [scan_chunks(t, pad_size, chunk_size) for t in (hidden_states, A, B, C)]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)
    Y_diag = torch.einsum('bclsh,bcshp->bclhp', torch.einsum('bclhn,bcshn->bclsh', C, B) * torch.exp(scan_segment_sum(A)).permute(0, 2, 3, 4, 1), hidden_states)
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    states = torch.einsum('bclhn,bclhp->bchpn', B * decay_states.permute(0, -2, -1, 1)[..., None], hidden_states)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    states = torch.einsum('bzch,bzhpn->bchpn', torch.exp(scan_segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))).transpose(1, 3), states)[:, :-1]
    Y_off = torch.einsum('bclhn,bchpn->bclhp', C, states) * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    output = (Y_diag + Y_off).contiguous().reshape(batch_size, -1, num_heads, head_dim) + D_residual
    return output[:, :seq_len] if pad_size > 0 else output

class BlockScanMath(nn.Module):
    def __init__(self, source):
        super().__init__()
        _copy(self, source, 'in_proj', 'out_proj', 'conv1d', 'A_log', 'D', 'dt_bias', 'chunk_size')
        self.rms = type(source.norm) is not nn.Identity
        self.norm = _make_mod(weight=source.norm.weight) if self.rms else nn.Module()
        self.width, self.intermediate, self.heads, self.head_dim, self.groups, self.state_size = (
            source.hidden_size, source.intermediate_size, source.num_heads, source.head_dim, source.n_groups, source.ssm_state_size)
        self.eps, self.norm_group_size = (source.norm.variance_epsilon if self.rms else 1e-6), getattr(source.norm, 'group_size', None)
        self.dt_limit, self.input_scale = tuple(source.time_step_limit), getattr(source, 'ssm_in_multiplier', None)
        self.register_buffer('mup_vector', getattr(source, 'mup_vector', None))
    def forward(self, x):
        batch, length, _, dtype = *x.shape, x.dtype
        x = x * self.input_scale if self.input_scale is not None else x
        projected = self.in_proj(x)
        projected = projected * self.mup_vector if self.mup_vector is not None else projected
        gate, value, dt = projected.split([self.intermediate, self.conv1d.in_channels, self.heads], dim=-1)
        value = F.silu(F.conv1d(value.transpose(1, 2), self.conv1d.weight.squeeze(1).unsqueeze(1), self.conv1d.bias,
                                padding=self.conv1d.kernel_size[0] - 1, groups=self.conv1d.in_channels)[..., :length]).transpose(1, 2)
        value, B, C = value.split([self.intermediate, self.groups * self.state_size, self.groups * self.state_size], dim=-1)
        y = block_scan(value.view(batch, length, self.heads, self.head_dim), dt, -torch.exp(self.A_log.float()),
                       B.view(batch, length, self.groups, self.state_size), C.view(batch, length, self.groups, self.state_size),
                       self.chunk_size, D=self.D, dt_bias=self.dt_bias, dt_limit=self.dt_limit)
        y = y.reshape(batch, length, -1).float() * F.silu(gate.float())
        if self.rms:
            y = y.view(batch, length, self.intermediate // self.norm_group_size, self.norm_group_size) if self.norm_group_size is not None else y
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
            y = self.norm.weight * (y.view(batch, length, self.intermediate) if self.norm_group_size is not None else y)
        return self.out_proj(y.to(dtype))

def _as_slot_batch(x, slot_ids):
    b = slot_ids.shape[0]
    if x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == b:
        return x.reshape(b, 1, x.shape[2])
    if x.ndim == 2 and x.shape[0] == b:
        return x.unsqueeze(1)
    return x

def _slot_scatter_update(pool, safe_slots, slot_ids, active, next_val):
    if next_val.dtype != pool.dtype:
        next_val = next_val.to(pool.dtype)
    b = slot_ids.shape[0]
    is_zero = slot_ids == 0
    zero_idx = is_zero.to(torch.long).argmax().view(1)
    zero_val = torch.where(is_zero.any(), next_val.index_select(0, zero_idx), pool.narrow(0, 0, 1))
    mask = active.view(b, *([1] * (next_val.ndim - 1)))
    pool.index_copy_(0, safe_slots, torch.where(mask, next_val, zero_val))

def _conv1d_seq(value, conv, conv1d, *, length, out_dtype, groups=None,
                inplace=False, use_bias=True, cast_out=True, transposed=False):
    v_t = value if transposed else value.transpose(1, 2)
    if conv.shape[-1] > 0:
        joined = torch.cat([conv, v_t], dim=-1).to(conv1d.weight.dtype)
        tail = joined[:, :, -conv.shape[-1]:]
        if inplace:
            conv.copy_(tail)
            next_conv = conv
        else:
            next_conv = tail.to(conv.dtype).contiguous()
    else:
        joined, next_conv = v_t.to(conv1d.weight.dtype), conv
    conv_out = F.conv1d(
        joined, conv1d.weight.squeeze(1).unsqueeze(1), conv1d.bias if use_bias else None,
        padding=0, groups=conv1d.in_channels if groups is None else groups,
    )[:, :, -length:]
    conv_out = F.silu(conv_out)
    if cast_out:
        conv_out = conv_out.to(out_dtype)
    return conv_out.transpose(1, 2), next_conv

def _conv1d_slot(value, conv_pool, conv1d, slot_ids, *, out_dtype, groups=None,
                 use_bias=True, cast_out=True, transposed=False, use_triton=True):
    k_w = int(conv1d.weight.shape[-1])
    if (use_triton and value.is_cuda and conv_pool.is_cuda
            and 1 < k_w <= 16 and (k_w - 1) <= conv_pool.shape[-1] <= 16):
        from infergen import kernels as _nc
        v_2d = value.squeeze(-1) if transposed else value.squeeze(1)
        return _nc.native_slot_conv1d_step(
            v_2d, conv_pool, conv1d.weight.squeeze(1), conv1d.bias if use_bias else None,
            slot_ids, state_time_dim=2, apply_silu=True, update_state=True,
        ).unsqueeze(1)
    safe_slots = slot_ids.clamp(min=0).to(torch.long)
    active = slot_ids >= 0
    v_t = value if transposed else value.transpose(1, 2)
    if conv_pool.shape[-1] > 0:
        conv_b = conv_pool.index_select(0, safe_slots)
        joined = torch.cat([conv_b, v_t], dim=-1).to(conv1d.weight.dtype)
        next_conv = joined[:, :, -conv_b.shape[-1]:].contiguous()
        _slot_scatter_update(conv_pool, safe_slots, slot_ids, active, next_conv)
    else:
        joined = v_t.to(conv1d.weight.dtype)
    conv_out = F.conv1d(
        joined, conv1d.weight.squeeze(1).unsqueeze(1), conv1d.bias if use_bias else None,
        padding=0, groups=conv1d.in_channels if groups is None else groups,
    )[:, :, -1:]
    conv_out = F.silu(conv_out)
    if cast_out:
        conv_out = conv_out.to(out_dtype)
    return conv_out.transpose(1, 2)

def _conv1d_varlen(value_2d, conv_pool, conv1d, cu_seqlens, max_seqlen, slot_ids, *, out_dtype):
    from infergen.kernels import native_varlen_causal_conv1d, native_varlen_ring_deposit
    k_state = int(conv_pool.shape[-1])
    if int(conv1d.weight.shape[-1]) > 1 and k_state > 0:
        native_varlen_ring_deposit(value_2d, conv_pool.transpose(1, 2), cu_seqlens, slot_ids, k_state)
    w_2d = conv1d.weight.squeeze(1)
    if w_2d.dtype != value_2d.dtype:
        w_2d = w_2d.to(value_2d.dtype)
    b_1d = conv1d.bias
    if b_1d is not None and b_1d.dtype != value_2d.dtype:
        b_1d = b_1d.to(value_2d.dtype)
    return F.silu(native_varlen_causal_conv1d(value_2d, w_2d, b_1d, cu_seqlens, max_seqlen)).to(out_dtype)

class BlockScanStep(nn.Module):
    def __init__(self, source):
        super().__init__()
        from infergen.acceleration.structured_region import shallow_module_copy as _shallow_module_copy
        for name in ('in_proj', 'out_proj', 'conv1d'):
            setattr(self, name, _shallow_module_copy(getattr(source, name), detach_params=True))
        for name in ('A_log', 'D', 'dt_bias'):
            setattr(self, name, nn.Parameter(getattr(source, name).detach(), requires_grad=False))
        self.rms = type(source.norm) is not nn.Identity
        self.norm = _make_mod(weight=nn.Parameter(source.norm.weight.detach(), requires_grad=False)) if self.rms else nn.Module()
        self.width, self.intermediate, self.heads, self.head_dim, self.groups, self.state_size = (
            source.hidden_size, source.intermediate_size, source.num_heads, source.head_dim, source.n_groups, source.ssm_state_size)
        self.eps, self.norm_group_size = (source.norm.variance_epsilon if self.rms else 1e-6), getattr(source.norm, 'group_size', None)
        self.dt_limit, self.input_scale = tuple(source.time_step_limit), getattr(source, 'ssm_in_multiplier', None)
        self.conv_kernel_size = int(source.conv_kernel_size)
        mup = getattr(source, 'mup_vector', None)
        self.register_buffer('mup_vector', None if mup is None else mup.detach())

    def initial_state(self, batch):
        conv_w = max(self.conv_kernel_size - 1, 0)
        conv = self.conv1d.weight.new_zeros(batch, self.conv1d.in_channels, conv_w)
        ssm = self.in_proj.weight.new_zeros(batch, self.heads, self.head_dim, self.state_size, dtype=torch.float32)
        return conv, ssm

    def _finish_output(self, y, gate, batch, length, out_dtype):
        if self.rms and y.is_cuda and gate.is_cuda:
            group_size = self.norm_group_size if self.norm_group_size is not None else self.intermediate
            if group_size <= 8192:
                from infergen.kernels import native_gated_rms_norm
                y_norm = native_gated_rms_norm(
                    y.reshape(batch, length, self.intermediate),
                    gate.reshape(batch, length, self.intermediate),
                    self.norm.weight,
                    float(self.eps),
                    int(group_size),
                    gate_before_norm=True,
                    use_silu=True,
                    out_dtype=out_dtype,
                )
                return self.out_proj(y_norm)
        y = y.reshape(batch, length, self.intermediate).float() * F.silu(gate.float())
        if self.rms:
            if self.norm_group_size is not None:
                y = y.view(batch, length, self.intermediate // self.norm_group_size, self.norm_group_size)
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
            if self.norm_group_size is not None:
                y = y.view(batch, length, self.intermediate)
            y = self.norm.weight * y
        return self.out_proj(y.to(out_dtype))

    def _scan_pytorch(self, val, dt_c, A, B_t, C_t, state, *, clone_state=True):
        batch, length, _, _ = val.shape
        next_state = state.to(torch.float32).clone() if clone_state else state.to(torch.float32)
        val_f = val.float()
        rep = self.heads // self.groups
        B_h = B_t.float().repeat_interleave(rep, dim=2) if rep > 1 else B_t.float()
        C_h = C_t.float().repeat_interleave(rep, dim=2) if rep > 1 else C_t.float()
        D_f = self.D.float()
        if length == 1:
            dt_0 = dt_c[:, 0]
            dA = torch.exp(A * dt_0)
            v_0 = val_f[:, 0]
            next_state = next_state * dA[..., None, None] + (v_0 * dt_0[..., None])[..., None] * B_h[:, 0, :, None, :]
            y = ((next_state * C_h[:, 0, :, None, :]).sum(-1) + D_f[..., None] * v_0).unsqueeze(1)
            return y, next_state
        y = val_f.new_empty(batch, length, self.heads, self.head_dim)
        for t in range(length):
            dt_t = dt_c[:, t]
            dA = torch.exp(A * dt_t)
            v_t = val_f[:, t]
            next_state = next_state * dA[..., None, None] + (v_t * dt_t[..., None])[..., None] * B_h[:, t, :, None, :]
            y[:, t] = (next_state * C_h[:, t, :, None, :]).sum(-1) + D_f[..., None] * v_t
        return y, next_state

    def _project(self, x):
        x_in = x * self.input_scale if self.input_scale is not None else x
        projected = self.in_proj(x_in)
        if self.mup_vector is not None:
            projected = projected * self.mup_vector
        return projected.split([self.intermediate, self.conv1d.in_channels, self.heads], dim=-1)

    def _split_conv(self, conv_out, batch, length):
        val, B_t, C_t = conv_out.split([self.intermediate, self.groups * self.state_size, self.groups * self.state_size], dim=-1)
        return (
            val.view(batch, length, self.heads, self.head_dim),
            B_t.view(batch, length, self.groups, self.state_size),
            C_t.view(batch, length, self.groups, self.state_size),
        )

    def _run_chunk(self, x, conv, state, *, inplace):
        batch, length, _ = x.shape
        gate, value, dt = self._project(x)
        conv_out, next_conv = _conv1d_seq(value, conv, self.conv1d, length=length, out_dtype=x.dtype, inplace=inplace)
        val, B_t, C_t = self._split_conv(conv_out, batch, length)
        from infergen import kernels as _nc
        can_chunk = (
            x.is_cuda and length >= 32 and self.state_size <= 256 and self.head_dim <= 256
            and self.heads % self.groups == 0
            and (not inplace or (not torch.compiler.is_compiling() and not torch.cuda.is_current_stream_capturing()))
        )
        if can_chunk:
            cu = torch.arange(0, (batch + 1) * length, length, dtype=torch.int32, device=x.device)
            sids = torch.arange(batch, dtype=torch.int64, device=x.device)
            dst_state = state if inplace else torch.empty_like(state, dtype=torch.float32)
            y_c = _nc.native_chunk_ssm_varlen(
                val.reshape(batch * length, self.heads, self.head_dim),
                dt.reshape(batch * length, self.heads),
                self.dt_bias, self.A_log,
                B_t.reshape(batch * length, self.groups, self.state_size),
                C_t.reshape(batch * length, self.groups, self.state_size),
                self.D, self.dt_limit[0], self.dt_limit[1],
                cu, sids, dst_state, init_state=state.to(torch.float32),
            )
            if y_c is not None:
                out = self._finish_output(y_c.reshape(batch, length, self.heads, self.head_dim), gate, batch, length, x.dtype)
                return out if inplace else (out, next_conv, dst_state)
        dt_c = torch.clamp(F.softplus(dt.float() + self.dt_bias.float()), min=self.dt_limit[0], max=self.dt_limit[1])
        A = -torch.exp(self.A_log.float())
        if x.is_cuda and hasattr(torch.ops.infergen, 'native_block_ssm_scan'):
            y, next_state = torch.ops.infergen.native_block_ssm_scan(
                val, dt_c, A, B_t, C_t, self.D.float(), state.to(torch.float32),
            )
        else:
            y, next_state = self._scan_pytorch(val, dt_c, A, B_t, C_t, state, clone_state=not inplace)
        if inplace:
            state.copy_(next_state.to(state.dtype))
            return self._finish_output(y, gate, batch, length, x.dtype)
        return self._finish_output(y, gate, batch, length, x.dtype), next_conv, next_state

    def step_chunk(self, x, conv, state):
        return self._run_chunk(x, conv, state, inplace=False)

    def forward(self, x, conv, state):
        return self.step_chunk(x, conv, state)

    def step_static_b1(self, x, conv_buf, ssm_buf):
        return self._run_chunk(x, conv_buf, ssm_buf, inplace=True)

    def step_slot_batch(self, x, conv_pool, ssm_pool, slot_ids):
        from infergen import kernels as _nc
        orig_shape = x.shape
        x_b = _as_slot_batch(x, slot_ids)
        batch = x_b.shape[0]
        gate, value, dt = self._project(x_b)
        conv_out = _conv1d_slot(value, conv_pool, self.conv1d, slot_ids, out_dtype=x_b.dtype)
        val, B_t, C_t = self._split_conv(conv_out, batch, 1)
        if x_b.is_cuda and ssm_pool.is_cuda and self.state_size <= 256 and self.heads % self.groups == 0:
            y = _nc.native_block_scan_slot_step_fused(
                val.squeeze(1), dt.squeeze(1), self.dt_bias, self.A_log,
                B_t.squeeze(1), C_t.squeeze(1), self.D,
                self.dt_limit[0], self.dt_limit[1], ssm_pool, slot_ids,
            )
        else:
            safe_slots, active = slot_ids.clamp(min=0).to(torch.long), slot_ids >= 0
            dt_c = torch.clamp(F.softplus(dt.float() + self.dt_bias.float()), min=self.dt_limit[0], max=self.dt_limit[1])
            A = -torch.exp(self.A_log.float())
            s_b = ssm_pool.index_select(0, safe_slots).to(torch.float32)
            val_f, dt_1 = val.squeeze(1).float(), dt_c.squeeze(1)
            rep = self.heads // self.groups
            B_h = B_t.squeeze(1).float().repeat_interleave(rep, dim=1) if rep > 1 else B_t.squeeze(1).float()
            C_h = C_t.squeeze(1).float().repeat_interleave(rep, dim=1) if rep > 1 else C_t.squeeze(1).float()
            dA = torch.exp(A * dt_1)
            next_s = s_b * dA[..., None, None] + (val_f * dt_1[..., None])[..., None] * B_h[:, :, None, :]
            _slot_scatter_update(ssm_pool, safe_slots, slot_ids, active, next_s)
            y = (next_s * C_h[:, :, None, :]).sum(-1) + self.D.float()[..., None] * val_f
        return self._finish_output(y, gate, batch, 1, x_b.dtype).reshape(orig_shape)

    def step_varlen_packed(self, x, cu_seqlens, max_seqlen, slot_ids, conv_pool, ssm_pool):
        from infergen.kernels import native_chunk_ssm_varlen
        t_tot, k_state = int(x.shape[1]), int(conv_pool.shape[-1])
        if not (x.is_cuda and 1 <= self.conv_kernel_size <= 16 and k_state <= 16
                and self.state_size <= 256 and self.head_dim <= 256 and self.heads % self.groups == 0):
            return None
        gate, value, dt = self._project(x)
        conv_out = _conv1d_varlen(value.squeeze(0), conv_pool, self.conv1d, cu_seqlens, max_seqlen, slot_ids, out_dtype=x.dtype)
        val, B_t, C_t = conv_out.split([self.intermediate, self.groups * self.state_size, self.groups * self.state_size], dim=-1)
        y = native_chunk_ssm_varlen(
            val.view(t_tot, self.heads, self.head_dim),
            dt.squeeze(0), self.dt_bias, self.A_log,
            B_t.view(t_tot, self.groups, self.state_size),
            C_t.view(t_tot, self.groups, self.state_size),
            self.D, self.dt_limit[0], self.dt_limit[1],
            cu_seqlens, slot_ids, ssm_pool,
        )
        if y is None:
            return None
        return self._finish_output(y.unsqueeze(0), gate, 1, t_tot, x.dtype)

class BlockScanReference(nn.Module):
    def __init__(self, mixer, **kwargs):
        super().__init__()
        self.mixer, self.kwargs = mixer, kwargs
    def forward(self, x):
        return self.mixer(x, **self.kwargs)

def _check_mixer_common(module, linears, msg_proj, msg_act):
    _require(not module.training and _all_type(module, linears, nn.Linear), msg_proj)
    _require(module.activation == 'silu' and module.conv_kernel_size >= 1, msg_act)
    _require((module.in_proj.bias is None) == (module.out_proj.bias is None), 'engine requires matching input/output projection bias settings')

def _mixer_spec(module, version, width, state_size, intermediate, conv, rms, eps, state_shapes, **extra):
    return dict(version=version, width=width, state_size=state_size, conv_kernel=module.conv_kernel_size,
                intermediate=intermediate, activation=module.activation, use_bias=module.in_proj.bias is not None,
                use_conv_bias=conv.bias is not None, use_rms_norm=rms, rms_norm_eps=eps, state_shapes=state_shapes, **extra)

def _validate_block_scan_structure(module, *, allow_low_precision=False):
    _require(not module.training and _all_type(module, ('in_proj', 'out_proj'), nn.Linear), 'block-scan mapping requires eval-mode unquantized projections')
    if allow_low_precision:
        _require(module.in_proj.weight.dtype in (torch.float32, torch.float16, torch.bfloat16),
                 'native block-scan mapping requires float32, float16, or bfloat16 weights')
    else:
        _require(module.in_proj.weight.dtype == torch.float32, 'MambaMixer2 rounds SSD output before gated RMSNorm; FP16/BF16 fail atol=1e-5, rtol=1e-4')
    norm, rms = getattr(module, 'norm', None), type(getattr(module, 'norm', None)) is not nn.Identity
    _require(not rms or (isinstance(norm, nn.Module) and isinstance(getattr(norm, 'weight', None), nn.Parameter) and hasattr(norm, 'variance_epsilon')),
             'block-scan mapping requires weighted gated RMSNorm')
    h, p, g, n, i, conv = module.num_heads, module.head_dim, module.n_groups, module.ssm_state_size, module.intermediate_size, module.conv1d
    _require(min(h, p, g, n, module.chunk_size) >= 1 and not h % g and i == h * p and all(tuple(getattr(module, a).shape) == (h,) for a in ('A_log', 'D', 'dt_bias'))
             and _causal_dw_conv(conv, i + 2 * g * n, module.conv_kernel_size)
             and module.in_proj.in_features == module.hidden_size and module.in_proj.out_features == 2 * i + 2 * g * n + h
             and module.out_proj.in_features == i and module.out_proj.out_features == module.hidden_size and (not rms or tuple(module.norm.weight.shape) == (i,)),
             'block-scan head/group/projection geometry has no certified mapping')
    _check_mixer_common(module, ('in_proj', 'out_proj'), 'block-scan mapping requires eval-mode unquantized projections', 'block-scan mapping requires causal SiLU convolution')
    group_size = getattr(norm, 'group_size', i)
    _require(isinstance(group_size, int) and group_size >= 1 and not i % group_size, 'block-scan RMSNorm groups must partition the intermediate width')
    lower, upper = module.time_step_limit
    _require(0 <= lower <= upper and math.isfinite(lower) and upper > 0, 'block-scan dt_limit requires finite nonnegative lower and positive upper')
    scales = getattr(module, 'mup_vector', None)
    if allow_low_precision:
        _require(scales is None or tuple(scales.shape) == (1, 1, module.in_proj.out_features),
                 'block-scan projection scaling requires [1, 1, out_features] multipliers')
    else:
        _require(scales is None or (tuple(scales.shape) == (1, 1, module.in_proj.out_features) and bool(torch.all(scales == 1))),
                 'block-scan projection scaling requires identity channel multipliers')
    return h, p, g, n, i, conv, rms, group_size, lower, upper

def _certify_block_scan(module, *, native):
    from infergen.acceleration.structured_region import structural_certify_key
    geom = _validate_block_scan_structure(module, allow_low_precision=native)
    reference, lengths = BlockScanMath(module), tuple(sorted({1, 3, module.chunk_size + 1}))
    msg = 'block-scan sequence arithmetic has no certified native mapping' if native else 'block-scan sequence arithmetic has no certified MambaMixer2 mapping'
    def _verify():
        for length in lengths:
            x = module.in_proj.weight.new_zeros(2, length, module.hidden_size)
            expected = _reference(BlockScanReference(reference), (x,), None, concrete_shapes=True)
            _require(_reference(BlockScanReference(module), (x,), None, concrete_shapes=True) == expected, msg)
            _require(_reference(BlockScanReference(module, position_embeddings=None), (x,), None, concrete_shapes=True) == expected,
                     'block-scan position_embeddings=None changes the certified arithmetic')
            if native:
                _require(_reference(BlockScanReference(module, position_embeddings=(x, x)), (x,), None, concrete_shapes=True) == expected,
                         'block-scan position_embeddings changes the certified arithmetic')
    extra = ('block_scan_native', lengths, str(module.in_proj.weight.dtype)) if native else ('block_scan', lengths)
    _tracked_certify(module, _CERTIFIED_BLOCK_SCANS, structural_certify_key(module, extra=extra, skip_buffers=('mup_vector',)), _verify)
    return geom, reference

def certify_block_scan(module):
    (h, p, g, n, i, conv, rms, group_size, lower, upper), reference = _certify_block_scan(module, native=False)
    return _mixer_spec(module, 2, module.hidden_size, n, i, conv, rms, reference.eps,
                       [[conv.in_channels, module.conv_kernel_size - 1], [h, p, n]], n_groups=g, num_heads=h, head_dim=p,
                       norm_groups=i // group_size, dt_limit=[lower, upper if math.isfinite(upper) else None], input_scale=reference.input_scale)

def certify_block_scan_native(module):
    _certify_block_scan(module, native=True)
    return True

def single_step_mixer_candidate(module):
    return _has_mixer_core(module, 2) and not hasattr(module, 'chunk_size')

class _MixerCacheSlot:
    def __init__(self, expected, owner, attr):
        self._expected, self._owner, self._attr = expected, owner, attr
    def _check(self, key):
        if key is not self._expected and int(key) != 0:
            raise IndexError(key)
    def __getitem__(self, key):
        self._check(key)
        return getattr(self._owner, self._attr)
    def __setitem__(self, key, value):
        self._check(key)
        setattr(self._owner, self._attr, value)

class MixerStepCache:
    def __init__(self, conv, recurrent, layer_idx=0, *, strict_single_state=False):
        self.conv, self.recurrent = conv.clone(), recurrent.clone()
        self._layer_idx, self.layers, self.record_past = layer_idx, {layer_idx: self}, False
        self._strict_single_state = strict_single_state
    conv_states = property(lambda self: _MixerCacheSlot(self._layer_idx, self, 'conv'))
    recurrent_states = property(lambda self: _MixerCacheSlot(self._layer_idx, self, 'recurrent'))
    def has_previous_state(self, layer_idx=None, *, state_idx=0):
        if self._strict_single_state and state_idx not in (None, 0):
            raise ValueError('gated delta transition has one recurrent state')
        return True
    def update_recurrent_state(self, state, *args):
        self.recurrent = state
        return state
    def get_conv_state(self, *args, **kwargs):
        return self.conv
    def get_recurrent_state(self, *args, **kwargs):
        return self.recurrent
    def is_recording_past(self, *args):
        return False
    def increase_count(self, *args, **kwargs):
        return None
    def get_recurrent_states_to_keep(self, *args, **kwargs):
        return 0

class MixerStep(nn.Module):
    def __init__(self, mixer):
        super().__init__()
        self.mixer = mixer
        self._cache_kw = 'cache' if 'cache' in inspect.signature(mixer.forward).parameters else 'cache_params'
    def forward(self, x, conv, recurrent):
        cache = MixerStepCache(conv, recurrent, getattr(self.mixer, 'layer_idx', 0))
        return self.mixer(x, **{self._cache_kw: cache}), cache.conv, cache.recurrent

class MixerMathStep(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.mixer = (WeightedSelectiveMixerMath if isinstance(_attr_path(module, 'dt_layernorm', 'weight'), nn.Parameter) else SelectiveMixerMath)(module)
    def forward(self, x, conv, recurrent):
        return self.mixer.step(x, conv, recurrent)

def certify_mixer(module):
    from infergen.acceleration.structured_region import structural_certify_key
    if block_scan_candidate(module):
        return certify_block_scan(module)
    _require(single_step_mixer_candidate(module), 'block scans and unmatched state layouts retain native execution')
    _check_mixer_common(module, ('in_proj', 'out_proj', 'x_proj', 'dt_proj'),
                        'mixer acceleration requires eval-mode unquantized linear projections',
                        'SSM transition requires SiLU and a positive convolution width')
    conv = module.conv1d
    _require(type(conv) is nn.Conv1d, 'mixer acceleration requires an unquantized depthwise convolution')
    _require(_causal_dw_conv(conv) and conv.padding == (module.conv_kernel_size - 1,), 'SSM transition requires a causal depthwise unit-stride convolution')
    _require(not hasattr(module, 'dt_layernorm') or len({_norm_eps(getattr(module, n)) for n in ('dt_layernorm', 'b_layernorm', 'c_layernorm')}) == 1,
             'engine requires matching selective projection norm epsilons')
    own = MixerMathStep(module)
    conv_state, recurrent = own.mixer.initial_state(2)
    def _verify():
        args = (torch.randn(2, 1, module.hidden_size, device=conv_state.device, dtype=conv_state.dtype), torch.randn_like(conv_state), torch.randn_like(recurrent))
        kw = dict(all_outputs=True, names=('x', 'conv', 'recurrent'), functionalize=True)
        actual = _reference(MixerStep(module), args, None, **kw)
        _require(actual == _reference(own, args, None, **kw), 'mixer single-step arithmetic or state update has no certified state-transition mapping')
        return hashlib.sha256(repr(actual).encode()).hexdigest()
    sig_sha = _tracked_certify(module, _CERTIFIED_MIXER_SHA, structural_certify_key(module, extra=('single_step_mixer',)), _verify, store=True)
    m = own.mixer
    return _mixer_spec(module, m.version, m.width, m.state_size, m.intermediate, conv, m.rms,
                       m.eps or 1e-5, [list(conv_state.shape[1:]), list(recurrent.shape[1:])], transition_signature_sha256=sig_sha,
                       rms_norm_has_weight=isinstance(m, WeightedSelectiveMixerMath), time_step_rank=m.rank)

@torch.library.custom_op('infergen::engine_mixer_capture', mutates_args=())
def capture_mixer(x: torch.Tensor, weights: list[torch.Tensor], key: str) -> torch.Tensor:
    return _MIXER_CAPTURES[key](x)

@capture_mixer.register_fake
def capture_mixer_fake(x, weights, key):
    return torch.empty_like(x)

@contextmanager
def capture_mixer_regions(source, *, delta_primitive=None):
    records, saved_forwards, prefix_key = {}, [], str(id(source)) + ':'
    try:
        for path, module in source.named_modules():
            delta = bool(delta_primitive is not None and delta_primitive.candidate(module))
            if not (delta or single_step_mixer_candidate(module) or block_scan_candidate(module)):
                continue
            if delta:
                delta_primitive.certify(module)
                spec = dict(delta_primitive.specification(module), kind='gated_delta')
            else:
                spec = certify_mixer(module)
            records[path], key = spec, prefix_key + path
            orig_bound, orig_attr = module.forward, module.__dict__.get('forward', _MISSING_ATTR)
            _MIXER_CAPTURES[key] = (lambda x, _o=orig_bound: _o(x, position_embeddings=None, attention_mask=None)[0]) if spec.get('lightning') else orig_bound
            def opaque(self, hidden_states, cache_params=None, attention_mask=None, *, _key=key, _block=spec.get('version') == 2,
                       _delta=delta, _linear=spec.get('lightning', False), _full_gate=spec.get('full_gate', False), cache=None, **kwargs):
                neutral = (_block and set(kwargs) <= {'position_embeddings', 'use_cache', 'cache_position', 'output_hidden_states'}
                           and kwargs.get('position_embeddings') is None and not kwargs.get('use_cache', False)
                           or _delta and set(kwargs) <= {'use_cache', 'output_hidden_states'} and not kwargs.get('use_cache', False)
                           or _linear and set(kwargs) <= {'position_embeddings', 'position_ids', 'past_key_values', 'use_cache', 'output_hidden_states'}
                           and kwargs.get('past_key_values') is None and not kwargs.get('use_cache', False)
                           or _full_gate and set(kwargs) <= {'position_embeddings', 'output_hidden_states'})
                _require(cache_params is None and cache is None and attention_mask is None and (not kwargs or neutral),
                         'mixer capture requires unmasked uncached source execution')
                value = capture_mixer(hidden_states, list(self.parameters()), _key)
                return (value, None) if _linear else value
            saved_forwards.append((module, orig_attr))
            module.forward = MethodType(opaque, module)
        yield source, records
    finally:
        for module, orig_attr in reversed(saved_forwards):
            module.__dict__.pop('forward', None) if orig_attr is _MISSING_ATTR else module.__dict__.__setitem__('forward', orig_attr)
        for key in [k for k in _MIXER_CAPTURES if k.startswith(prefix_key)]:
            del _MIXER_CAPTURES[key]

class MixerReference(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.math = BlockScanMath(module) if block_scan_candidate(module) else MixerMathStep(module).mixer
    def forward(self, x):
        unbatched = x.ndim == 2
        x = x.unsqueeze(0) if unbatched else x
        if isinstance(self.math, BlockScanMath):
            result = self.math(x)
        else:
            conv, state, outputs = *self.math.initial_state(x.shape[0]), []
            for pos in range(x.shape[1]):
                y, conv, state = self.math.step(x[:, pos:pos + 1], conv, state)
                outputs.append(y)
            result = torch.cat(outputs, dim=1)
        return result.squeeze(0) if unbatched else result

def validate_mixer_capture(exported, records, *, expected_outputs=1, allow_outlined=False):
    from infergen.compiler.capture.feature_bridge import validate_purity
    graph, env, call_nodes = Graph(), {}, set()
    for node in exported.graph.nodes:
        op = str(node.target) if node.op == 'call_function' else ''
        if allow_outlined and op in ('infergen.outline_in.default', 'infergen.outline_out.default'):
            env[node] = env[node.args[2]]
        elif allow_outlined and op == 'infergen.outline_call.default':
            call_nodes.add(node)
        elif allow_outlined and node.op == 'call_function' and node.target is operator.getitem and node.args[0] in call_nodes:
            env[node] = graph.placeholder('outlined_' + node.name)
            env[node].meta = node.meta.copy()
        elif op == 'infergen.engine_mixer_capture.default' and (records or not allow_outlined):
            _require(node.args[2].split(':', 1)[1] in records, 'uncertified recurrent capture boundary')
            env[node] = graph.placeholder('certified_' + node.name)
            env[node].meta = node.meta.copy()
        else:
            env[node] = graph.node_copy(node, lambda n: env[n])
    validate_purity(SimpleNamespace(graph=graph, call_spec=exported.call_spec, graph_signature=exported.graph_signature), expected_outputs=expected_outputs)

class SelectiveMixerMath(nn.Module):
    kind, _cast_out = 'ssm', True
    def __init__(self, source):
        super().__init__()
        _copy(self, source, 'in_proj', 'out_proj', 'conv1d', 'A_log', 'D', 'x_proj', 'dt_proj')
        self.width, self.intermediate, self.state_size = source.hidden_size, source.intermediate_size, source.ssm_state_size
        self.version, self.rank, self.rms = 1, source.time_step_rank, hasattr(source, 'dt_layernorm')
        self.eps = _norm_eps(source.dt_layernorm) if self.rms else None
    def initial_state(self, batch):
        conv = self.conv1d.weight.new_zeros(batch, self.conv1d.in_channels, self.conv1d.kernel_size[0])
        return conv, torch.zeros(batch, self.intermediate, self.state_size, dtype=torch.float32, device=conv.device)
    def _rms(self, x):
        v = x.float()
        return (v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
    def _norm_dbc(self, dt, B, C):
        return (self._rms(dt), self._rms(B), self._rms(C)) if self.rms else (dt, B, C)
    def _recurrence(self, dt, A, B, value, state):
        dt = F.softplus(dt + self.dt_proj.bias.float().to(dt.dtype))
        decay = torch.exp(dt.float()[..., None] * A.float()).to(device=state.device)
        next_state = state.float() * decay + (dt.float()[..., None] * B.float()[:, None, :]) * value.float()[..., None]
        state.copy_(next_state.to(state.dtype))
        return next_state
    def step(self, x, conv, state):
        conv, state = conv.clone(), state.clone()
        value, gate = self.in_proj(x).transpose(1, 2).chunk(2, dim=1)
        weight = self.conv1d.weight.squeeze(1)
        history = torch.cat((conv, value), -1).to(weight.dtype)
        conv.copy_(history[..., -conv.shape[-1]:])
        value = F.conv1d(history, weight.unsqueeze(1), self.conv1d.bias, groups=self.conv1d.in_channels if self._cast_out else self.intermediate)[..., -1:]
        value = F.silu(value).to(x.dtype if self._cast_out else value.dtype).transpose(1, 2)
        A = -self.A_log.float().exp()
        dt, B, C = self._norm_dbc(*self.x_proj(value).split((self.rank, self.state_size, self.state_size), -1))
        dt, value, B, C = (self.dt_proj.weight @ dt.transpose(1, 2))[..., 0], value.transpose(1, 2)[..., 0], B[:, 0], C[:, 0]
        next_state = self._recurrence(dt, A, B, value, state)
        y = (torch.matmul(next_state.to(C.dtype), C.unsqueeze(-1)).squeeze(-1) + value * self.D) * F.silu(gate[..., 0])
        y = y.to(value.dtype) if self._cast_out else y
        return self.out_proj(y.unsqueeze(-1).transpose(1, 2).to(x.dtype)), conv, state

    def _step_output(self, ns, val_t, c_t, gate_t):
        yt = (torch.matmul(ns.to(device=c_t.device, dtype=c_t.dtype), c_t.unsqueeze(-1)).squeeze(-1) + val_t * self.D) * F.silu(gate_t)
        return yt.to(val_t.dtype) if self._cast_out else yt

    def _run_chunk(self, x, conv, state, *, inplace):
        _, length, _ = x.shape
        if not inplace and length == 1:
            return self.step(x, conv, state)
        next_state = state if inplace else state.clone()
        value, gate = self.in_proj(x).transpose(1, 2).chunk(2, dim=1)
        groups = self.conv1d.in_channels if self._cast_out else self.intermediate
        value, next_conv = _conv1d_seq(
            value, conv, self.conv1d, length=length, out_dtype=x.dtype,
            groups=groups, inplace=inplace, cast_out=self._cast_out, transposed=True,
        )
        A = -self.A_log.float().exp()
        dt_in, B_t, C_t = self._norm_dbc(*self.x_proj(value).split((self.rank, self.state_size, self.state_size), -1))
        dt_all = F.linear(dt_in, self.dt_proj.weight)
        if inplace and length == 1:
            ns = self._recurrence(dt_all[:, 0], A, B_t[:, 0], value[:, 0], next_state)
            return self.out_proj(self._step_output(ns, value[:, 0], C_t[:, 0], gate[..., 0]).unsqueeze(1).to(x.dtype))
        outs = [
            self._step_output(self._recurrence(dt_all[:, t], A, B_t[:, t], value[:, t], next_state), value[:, t], C_t[:, t], gate[..., t])
            for t in range(length)
        ]
        out = self.out_proj(torch.stack(outs, dim=1).to(x.dtype))
        return out if inplace else (out, next_conv, next_state)

    def step_chunk(self, x, conv, state):
        return self._run_chunk(x, conv, state, inplace=False)

    def step_static_b1(self, x, conv_buf, state_buf):
        return self._run_chunk(x, conv_buf, state_buf, inplace=True)

    def step_slot_batch(self, x, conv_pool, state_pool, slot_ids):
        orig_shape = x.shape
        x_b = _as_slot_batch(x, slot_ids)
        safe_slots, active = slot_ids.clamp(min=0).to(torch.long), slot_ids >= 0
        value, gate = self.in_proj(x_b).transpose(1, 2).chunk(2, dim=1)
        groups = self.conv1d.in_channels if self._cast_out else self.intermediate
        value = _conv1d_slot(
            value, conv_pool, self.conv1d, slot_ids, out_dtype=x_b.dtype,
            groups=groups, cast_out=self._cast_out, transposed=True, use_triton=False,
        )
        A = -self.A_log.float().exp()
        dt_in, B_t, C_t = self._norm_dbc(*self.x_proj(value).split((self.rank, self.state_size, self.state_size), -1))
        dt, val_0, B_0, C_0 = F.linear(dt_in, self.dt_proj.weight)[:, 0], value[:, 0], B_t[:, 0], C_t[:, 0]
        s_b = state_pool.index_select(0, safe_slots)
        next_s = self._recurrence(dt, A, B_0, val_0, s_b)
        _slot_scatter_update(state_pool, safe_slots, slot_ids, active, s_b)
        y = self._step_output(next_s, val_0, C_0, gate[..., 0])
        return self.out_proj(y.unsqueeze(1).to(x_b.dtype)).reshape(orig_shape)

class WeightedSelectiveMixerMath(SelectiveMixerMath):
    _cast_out = False
    def __init__(self, source):
        super().__init__(source)
        _copy(self, source, 'dt_layernorm', 'b_layernorm', 'c_layernorm')
    def _norm_dbc(self, dt, B, C):
        def norm(v, n):
            f = v.float()
            return n.weight * (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + n.variance_epsilon)).to(v.dtype)
        return norm(dt, self.dt_layernorm), norm(B, self.b_layernorm), norm(C, self.c_layernorm)
    def _recurrence(self, dt, A, B, value, state):
        dt = F.softplus(dt + self.dt_proj.bias.float())
        next_state = state * torch.exp(dt.unsqueeze(2) * A) + dt.unsqueeze(2) * B.unsqueeze(1) * value.unsqueeze(2)
        state.copy_(next_state)
        return next_state

class SelectiveMixerStep(nn.Module):
    def __init__(self, module):
        super().__init__()
        from infergen.acceleration.structured_region import shallow_module_copy as _shallow_module_copy
        cls = WeightedSelectiveMixerMath if isinstance(_attr_path(module, 'dt_layernorm', 'weight'), nn.Parameter) else SelectiveMixerMath
        self.mixer = _shallow_module_copy(cls(module), detach_params=True)
    def initial_state(self, batch):
        return self.mixer.initial_state(batch)
    def forward(self, x, conv, state):
        return self.mixer.step(x, conv, state)
    def step_chunk(self, x, conv, state):
        return self.mixer.step_chunk(x, conv, state)
    def step_static_b1(self, x, conv_buf, state_buf):
        return self.mixer.step_static_b1(x, conv_buf, state_buf)
    def step_slot_batch(self, x, conv_pool, state_pool, slot_ids):
        return self.mixer.step_slot_batch(x, conv_pool, state_pool, slot_ids)
