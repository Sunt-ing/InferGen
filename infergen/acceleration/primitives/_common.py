"""Shared runtime, projection, recurrence, and SSA certification helpers for primitives."""
import torch
from torch import nn

from infergen.acceleration.specs import _slot_scatter_update


def _frozen_param(tensor):
    return nn.Parameter(tensor.detach(), requires_grad=False)


def _fused_in_proj(owner, linears):
    if any(lin.bias is not None for lin in linears):
        return None
    weights = tuple(lin.weight for lin in linears)
    first = weights[0]
    if any(w.dtype != first.dtype or w.device != first.device for w in weights[1:]):
        return None
    cached = owner._fused_proj_cache
    is_compiling = getattr(getattr(torch, 'compiler', None), 'is_compiling', None)
    if is_compiling is not None and is_compiling():
        if cached is not None and cached[1].dtype == first.dtype and cached[1].device == first.device:
            return cached[1], cached[2]
        return torch.cat(weights, dim=0), tuple(w.shape[0] for w in weights)
    key = tuple((w.data_ptr(), w.dtype, w.device, w._version) for w in weights)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    with torch.no_grad():
        fused = torch.cat(weights, dim=0).contiguous()
    sizes = tuple(w.shape[0] for w in weights)
    owner._fused_proj_cache = (key, fused, sizes)
    return fused, sizes


def _run_delta_recurrence(q, k, v, g, beta, state, *, vec_decay, head_k_dim, head_v_dim, inplace=False):
    from infergen import kernels as _nc
    length = v.shape[2]
    if q.is_cuda and hasattr(torch.ops.infergen, 'native_gated_delta_recurrence'):
        output, next_state = torch.ops.infergen.native_gated_delta_recurrence(
            q, k, v, g, beta, state.to(torch.float32), vec_decay,
        )
    elif _nc._HAS_TRITON and q.is_cuda and head_k_dim <= 256 and head_v_dim <= 256:
        output, next_state = _nc.gated_delta_recurrence_triton(
            q, k, v, g, beta, state.to(torch.float32), vec_decay=vec_decay,
        )
    elif inplace and length == 1:
        qt, kt, vt = q[:, :, 0], k[:, :, 0], v[:, :, 0]
        decay = g[:, :, 0][..., None].exp() if vec_decay else g[:, :, 0].exp()[..., None, None]
        next_state = state.to(v) * decay
        delta = (vt - (next_state * kt.unsqueeze(-1)).sum(dim=-2)) * beta[:, :, 0].unsqueeze(-1)
        next_state = next_state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        output = (next_state * qt.unsqueeze(-1)).sum(dim=-2).unsqueeze(2)
    else:
        next_state = state.to(v) if inplace else state.clone().to(v)
        output = torch.zeros_like(v)
        for pos in range(length):
            qt, kt, vt = q[:, :, pos], k[:, :, pos], v[:, :, pos]
            decay = g[:, :, pos][..., None].exp() if vec_decay else g[:, :, pos].exp()[..., None, None]
            next_state = next_state * decay
            delta = (vt - (next_state * kt.unsqueeze(-1)).sum(dim=-2)) * beta[:, :, pos].unsqueeze(-1)
            next_state = next_state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            output[:, :, pos] = (next_state * qt.unsqueeze(-1)).sum(dim=-2)
    if inplace:
        state.copy_(next_state.to(state.dtype))
    return output, next_state


def _run_delta_slot_step(q, k, v, g, beta, state_pool, slot_ids, *, vec_decay):
    import infergen.kernels  # noqa: F401
    if q.is_cuda and hasattr(torch.ops.infergen, 'native_gated_delta_slot_step'):
        return torch.ops.infergen.native_gated_delta_slot_step(
            q, k, v, g, beta, state_pool, slot_ids, vec_decay,
        ).unsqueeze(1)
    safe_slots, active = slot_ids.clamp(min=0).to(torch.long), slot_ids >= 0
    s_b = state_pool.index_select(0, safe_slots).to(torch.float32)
    decay = g[..., None].exp() if vec_decay else g.exp()[..., None, None]
    next_s = s_b * decay
    delta = (v - (next_s * k.unsqueeze(-1)).sum(dim=-2)) * beta.unsqueeze(-1)
    next_s = next_s + k.unsqueeze(-1) * delta.unsqueeze(-2)
    _slot_scatter_update(state_pool, safe_slots, slot_ids, active, next_s)
    return (next_s * q.unsqueeze(-1)).sum(dim=-2).unsqueeze(1)


def _weight_order(signature):
    seen, names = set(), {}
    def visit(obj):
        if not isinstance(obj, tuple) or id(obj) in seen:
            return
        seen.add(id(obj))
        if len(obj) == 2 and obj[0] == 'weight':
            names[obj[1]] = None
        else:
            for arg in obj:
                visit(arg)
    visit(signature)
    return list(names)


def _certify_step_ssa(wrappers, args, dyn, input_names, error_msg, *, source_weights=None, infer_paths=False):
    from infergen.acceleration.structured_region import fx_functionalize as _fx_functionalize, signature as _signature
    from infergen.compiler.capture.contract import export_forward

    def signature(ep, bindings=None):
        graph = ep.module()
        inputs = [n for n in graph.graph.nodes if n.op == 'placeholder']
        boundary = dict(zip(inputs, input_names))
        if bindings:
            for node in graph.graph.nodes:
                if node.op == 'get_attr' and node.target in bindings:
                    boundary[node] = ('weight', bindings[node.target])
        return _signature(next(n for n in graph.graph.nodes if n.op == 'output').args[0], boundary, 'inner.')

    def match(programs):
        expected = signature(programs[1])
        bindings = source_weights
        if infer_paths:
            roles = _weight_order(expected)
            actual = _weight_order(signature(programs[0]))
            if len(roles) != len(actual):
                return None
            bindings = {'inner.' + path: role for path, role in zip(actual, roles)}
        if all(signature(ep, bindings) == expected for i, ep in enumerate(programs) if i != 1):
            return bindings or {}
        return None

    eps = [export_forward(wrapper, args, dynamic_shapes=dyn, strict=False) for wrapper in wrappers]
    found = match(eps) if all(_fx_functionalize(ep, recompile=False) for ep in eps) else None
    if found is None:
        found = match([ep.run_decompositions({}) for ep in eps])
    if found is None:
        raise ValueError(error_msg)
    return {role: name.removeprefix('inner.') for name, role in found.items()}


def _rollout_step_reference(step_fn, x, state):
    unbatched = x.ndim == 2
    x = x.unsqueeze(0) if unbatched else x
    rows = []
    for pos in range(x.shape[1]):
        y, *state = step_fn(x[:, pos:pos + 1], *state)
        rows.append(y)
    result = torch.cat(rows, dim=1)
    return result.squeeze(0) if unbatched else result
