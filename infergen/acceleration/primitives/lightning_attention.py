import torch
from torch import nn
from torch.nn import functional as F

from infergen.acceleration.primitives._common import _certify_step_ssa, _frozen_param, _rollout_step_reference
from infergen.acceleration.primitives.delta_layout import norm_geometry
from infergen.acceleration.specs import _as_slot_batch, _slot_scatter_update
from infergen.acceleration.specs.core_specs import _tracked_certify
from infergen.acceleration.structured_region import shallow_module_copy as _shallow_module_copy

_CERTIFIED_LIGHTNING = {}

def _layouts(module):
    buffers = getattr(module, '_buffers', {})
    if not buffers:
        return
    children = module._modules
    projections = [name for name, sub in children.items() if type(sub) is nn.Linear and sub.bias is None]
    if len(projections) != 3:
        return
    for slope, tensor in buffers.items():
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or tensor.shape[1:] != (1, 1) or not tensor.shape[0]:
            continue
        for qkv in projections:
            channels, width = children[qkv].weight.shape
            if channels % (3 * tensor.shape[0]):
                continue
            size = channels // 3
            for norm, sub in children.items():
                if not (geometry := norm_geometry(sub)) or geometry[1] != size:
                    continue
                for gate in projections:
                    if gate == qkv or children[gate].weight.shape != (size, width):
                        continue
                    out = next(name for name in projections if name not in (gate, qkv))
                    if children[out].weight.shape == (width, size):
                        yield {'slope_rate': slope, 'qkv_proj.weight': qkv + '.weight',
                               'norm.weight': norm + '.' + geometry[0], 'output_gate.weight': gate + '.weight',
                               'out_proj.weight': out + '.weight'}, geometry[2]


def candidate(module):
    return next(_layouts(module), None) is not None


class _Cache:
    def __init__(self, state):
        self.state = state.clone()
    get_linear_cache = lambda self, *a: self.state
    def set_linear_cache(self, index, value):
        self.state = value

class SourceStep(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.inner = module
    def forward(self, x, state):
        cache = _Cache(state)
        return self.inner(x, position_embeddings=None, attention_mask=None, past_key_values=cache)[0], cache.state

class LightningStep(nn.Module):
    def __init__(self, module, roles=None):
        super().__init__()
        paths, eps = roles or certified_layout(module)
        m = self.inner = nn.Module()
        for name in ('qkv_proj', 'output_gate', 'out_proj'):
            projection = module.get_submodule(paths[name + '.weight'].removesuffix('.weight'))
            setattr(m, name, _shallow_module_copy(projection, detach_params=True))
        m.norm = nn.Module()
        m.norm.variance_epsilon = eps
        m.norm.weight = _frozen_param(module.get_parameter(paths['norm.weight']))
        m.register_buffer('slope_rate', getattr(module, paths['slope_rate']).detach())
        m.heads = m.slope_rate.shape[0]
        m.dim = m.qkv_proj.out_features // (3 * m.heads)
    def forward(self, x, state):
        m, (b, t, _) = self.inner, x.shape
        assert t == 1, 'lightning attention advances exactly one token'
        qkv = F.silu(m.qkv_proj(x)).reshape(b, t, m.heads, 3 * m.dim)
        q, k, v = [val.transpose(1, 2)[:, :, 0:1] for val in torch.split(qkv, m.dim, dim=3)]
        state = torch.exp(-m.slope_rate) * state.clone() + torch.matmul(k.transpose(-1, -2), v)
        y = torch.cat([torch.matmul(q, state)], dim=-2).transpose(1, 2).reshape(b, t, m.heads * m.dim)
        norm = y.float()
        norm = norm * torch.rsqrt(norm.pow(2).mean(-1, keepdim=True) + m.norm.variance_epsilon)
        return m.out_proj(F.sigmoid(m.output_gate(x)) * (m.norm.weight * norm.to(y.dtype))), state

    def _finish_output(self, x, y_h, b, t):
        m = self.inner
        y = y_h.transpose(1, 2).reshape(b, t, m.heads * m.dim)
        dtype = y.dtype
        normalized = y.float()
        normalized = normalized * torch.rsqrt(normalized.pow(2).mean(-1, keepdim=True) + m.norm.variance_epsilon)
        y = m.norm.weight * normalized.to(dtype)
        y = F.sigmoid(m.output_gate(x)) * y
        return m.out_proj(y)

    def _run_chunk(self, x, state, *, inplace):
        m = self.inner
        b, t, _ = x.shape
        if not inplace and t == 1 and not x.is_cuda:
            return self.forward(x, state)
        qkv = F.silu(m.qkv_proj(x)).reshape(b, t, m.heads, 3 * m.dim)
        q, k, v = [value.transpose(1, 2) for value in torch.split(qkv, m.dim, dim=3)]
        from infergen import kernels as _nc
        if x.is_cuda and hasattr(torch.ops.infergen, 'native_lightning_recurrence'):
            y_h, next_state = torch.ops.infergen.native_lightning_recurrence(q, k, v, m.slope_rate, state)
        elif _nc._HAS_TRITON and x.is_cuda and m.dim <= 256:
            y_h, next_state = _nc.lightning_recurrence_triton(q, k, v, m.slope_rate, state)
        elif inplace and t == 1:
            next_state = torch.exp(-m.slope_rate) * state + torch.matmul(k.transpose(-1, -2), v)
            state.copy_(next_state.to(state.dtype))
            return self._finish_output(x, torch.matmul(q, state), b, t)
        else:
            next_state = state if inplace else state.clone()
            decay = torch.exp(-m.slope_rate)
            rows = []
            for pos in range(t):
                qp, kp, vp = q[:, :, pos:pos + 1], k[:, :, pos:pos + 1], v[:, :, pos:pos + 1]
                next_state = decay * next_state + torch.matmul(kp.transpose(-1, -2), vp)
                rows.append(torch.matmul(qp, next_state))
            y_h = torch.cat(rows, dim=-2)
        if inplace:
            state.copy_(next_state.to(state.dtype))
            return self._finish_output(x, y_h, b, t)
        return self._finish_output(x, y_h, b, t), next_state

    def step_chunk(self, x, state):
        return self._run_chunk(x, state, inplace=False)

    def step_static_b1(self, x, state_buf):
        return self._run_chunk(x, state_buf, inplace=True)

    def step_slot_batch(self, x, state_pool, slot_ids):
        orig_shape = x.shape
        x_b = _as_slot_batch(x, slot_ids)
        b = x_b.shape[0]
        m = self.inner
        qkv = F.silu(m.qkv_proj(x_b)).reshape(b, 1, m.heads, 3 * m.dim)
        q, k, v = [value.transpose(1, 2) for value in torch.split(qkv, m.dim, dim=3)]
        import infergen.kernels  # noqa: F401
        if x_b.is_cuda and hasattr(torch.ops.infergen, 'native_lightning_slot_step'):
            y_h = torch.ops.infergen.native_lightning_slot_step(
                q.squeeze(2), k.squeeze(2), v.squeeze(2), m.slope_rate, state_pool, slot_ids,
            ).reshape(b, m.heads, 1, m.dim)
        else:
            safe_slots, active = slot_ids.clamp(min=0).to(torch.long), slot_ids >= 0
            s_b = state_pool.index_select(0, safe_slots)
            next_s = torch.exp(-m.slope_rate) * s_b + torch.matmul(k.transpose(-1, -2), v)
            _slot_scatter_update(state_pool, safe_slots, slot_ids, active, next_s)
            y_h = torch.matmul(q, next_s)
        return self._finish_output(x_b, y_h, b, 1).reshape(orig_shape)

def certified_layout(module):
    from infergen.acceleration.structured_region import structural_certify_key
    layouts = list(_layouts(module))
    if not layouts:
        raise ValueError('No compatible linear decay geometry')
    cache_key = structural_certify_key(module, extra=('lightning_attention',), skip_buffers=(layouts[0][0]['slope_rate'],))

    def verify(roles):
        canon_step = LightningStep(module, roles)
        m = canon_step.inner
        heads, dim, width = m.heads, m.dim, m.qkv_proj.in_features
        dev, dt = m.qkv_proj.weight.device, m.qkv_proj.weight.dtype
        weights = {'inner.' + path: role for role, path in roles[0].items()}
        for b in (1, 2):
            args = (torch.randn(b, 1, width, device=dev, dtype=dt),
                    torch.randn(b, heads, dim, dim, device=dev, dtype=dt))
            batch = torch.export.Dim('linear_batch', min=2, max=64)
            dyn = ({0: batch}, {0: batch}) if b == 2 else None
            with torch.no_grad():
                _certify_step_ssa(
                    (SourceStep(module), canon_step), args, dyn, ('x', 'state'),
                    'lightning attention state or output arithmetic differs from its engine transition',
                    source_weights=weights,
                )

    def resolve():
        for i, roles in enumerate(layouts):
            try:
                verify(roles)
                return roles
            except ValueError:
                if i + 1 == len(layouts):
                    raise
    return _tracked_certify(module, _CERTIFIED_LIGHTNING, cache_key, resolve, store=True)


def certify(module):
    certified_layout(module)
    return True

class LightningReference(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.math = LightningStep(module)
    def forward(self, x, positions=None):
        m, b = self.math.inner, (1 if x.ndim == 2 else x.shape[0])
        return _rollout_step_reference(self.math, x, (x.new_zeros(b, m.heads, m.dim, m.dim),))


def _register_primitive():
    from infergen.acceleration.primitives.registry import REGISTRY, PrimitiveSpec
    REGISTRY.register(PrimitiveSpec(
        name='lightning_attention',
        family='linear_decay_attention',
        match=candidate,
        certify=certify,
        step_cls=LightningStep,
        description='Per-head exponential-decay linear attention recurrence.',
    ))


_register_primitive()
