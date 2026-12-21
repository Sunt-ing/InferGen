import math
from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace

from torch import nn


class BoundDelta(SimpleNamespace):
    pass


@dataclass(frozen=True)
class DeltaLayout:
    keyed: bool
    dimensions: dict
    paths: dict[str, str]
    output_gate: str
    lower_bound: float | None
    key_dims: tuple[int, ...]

    def variants(self):
        for dk in self.key_dims:
            for negative in (False, True) if not self.keyed else (False,):
                dims = dict(self.dimensions, head_k_dim=dk, num_k_heads=self.dimensions['key_dim'] // dk,
                            allow_neg_eigval=negative)
                yield replace(self, dimensions=dims)

    def validate(self, source, paths):
        if paths.keys() != self.paths.keys() or set(paths.values()) != set(self.paths.values()):
            raise ValueError('Incomplete delta weight binding')
        for role, path in paths.items():
            template = self.paths[role]
            left, right = source.get_parameter(template), source.get_parameter(path)
            if (left.shape, left.dtype, left.device) != (right.shape, right.dtype, right.device):
                raise ValueError('Delta weight geometry changed during certification')
            if role.endswith('norm.weight') and path != template:
                raise ValueError('Delta normalization weight mismatch')

    def bind(self, source, paths):
        m = BoundDelta(**self.dimensions)
        if self.keyed:
            m.forget_gate = SimpleNamespace()
            if 'forget_gate.f_proj.weight' in paths:
                m.forget_gate.lower_bound = self.lower_bound
        for role, path in paths.items():
            owner = m.forget_gate if role.startswith('forget_gate.') else m
            attr = role.removeprefix('forget_gate.')
            if attr in ('A_log', 'dt_bias'):
                setattr(owner, attr, source.get_parameter(path))
            elif attr in ('norm.weight', 'o_norm.weight'):
                norm = SimpleNamespace(weight=source.get_parameter(path), variance_epsilon=m.layer_norm_epsilon,
                                       activation=self.output_gate)
                setattr(owner, attr.split('.')[0], norm)
            else:
                setattr(owner, attr.removesuffix('.weight'), source.get_submodule(path.rsplit('.', 1)[0]))
        return m


def _projection_shapes(width, k, v, h, d, count, keyed):
    if not keyed:
        if count == 3:
            return {'in_proj_qkvz': (2 * (k + v), width), 'in_proj_ba': (2 * h, width), 'out_proj': (width, v)}
        if count == 5:
            return {'in_proj_qkv': (2 * k + v, width), 'in_proj_z': (v, width), 'in_proj_a': (h, width),
                    'in_proj_b': (h, width), 'out_proj': (width, v)}
        if count != 7:
            return {}
    shapes = {'q_proj': (k, width), 'k_proj': (k, width), 'v_proj': (v, width),
              'b_proj': (h, width), 'o_proj': (width, v)}
    if not keyed:
        return dict(shapes, a_proj=(h, width), g_proj=(v, width))
    if count == 7:
        return {**shapes, 'g_proj': (v, width), 'forget_gate.f_proj': (v, width)}
    if count == 9:
        return {**shapes, 'g_a_proj': (d, width), 'g_b_proj': (v, d),
                'forget_gate.f_a_proj': (d, width), 'forget_gate.f_b_proj': (v, d)}
    return {}


def norm_geometry(sub):
    if sub is None or sub._modules or len(sub._parameters) != 1:
        return None
    eps = {value for value in vars(sub).values() if type(value) is float and value > 0}
    if len(eps) != 1:
        return None
    for key, weight in sub.named_parameters(recurse=False):
        if weight.ndim == 1 and weight.numel():
            return key, weight.numel(), eps.pop()
    return None


def _extract_delta_components(module, keyed):
    children = getattr(module, '_modules', {})
    convs = [(n, m) for n, m in children.items() if type(m) is nn.Conv1d]
    if len(convs) != 1:
        return None
    conv_name, conv = convs[0]
    c = conv.out_channels
    if conv.bias is not None or conv.groups != c or conv.in_channels != c:
        return None
    gates = [
        (n, m) for n, m in children.items()
        if m is not None and len(m._parameters) == 2 and any(type(sub) is nn.Linear for sub in m.children())
    ]
    if len(gates) != int(keyed):
        return None
    gate_name, gate = gates[0] if keyed else (None, module)
    params = list(gate.named_parameters(recurse=False))
    norms = [(name, sub, geometry) for name, sub in children.items() if (geometry := norm_geometry(sub))]
    if len(params) != 2 or len(norms) != 1:
        return None
    linears = {name: sub for name, sub in module.named_modules() if type(sub) is nn.Linear and sub.bias is None}
    if not linears or len(linears) != len({id(m.weight) for m in linears.values()}):
        return None
    return conv_name, conv, gate_name, gate, params, norms[0], linears


def _resolve_delta_geometry(conv, gate, params, norm, d, linears, keyed):
    c = conv.out_channels
    width = Counter(sub.in_features for sub in linears.values()).most_common(1)[0][0]
    h = c // (3 * d) if keyed else params[0][1].numel()
    v = h * d
    k = (c - v) // 2
    if not h or k <= 0 or c != 2 * k + v:
        return None
    if keyed and k != v:
        return None
    widths = [k // heads for heads in range(1, h + 1) if not h % heads and not k % heads]
    key_dims = (d,) if keyed else tuple(sorted(widths, key=lambda w: abs(w - d)))
    activations = {x for x in vars(norm).values() if type(x) is str and x in ('silu', 'swish', 'sigmoid')}
    if len(activations) > 1:
        return None
    output_gate = next(iter(activations), 'sigmoid' if keyed else 'silu')
    lower_bound = None
    if keyed and len(linears) == 7:
        bounds = {x for x in vars(gate).values() if type(x) in (float, int) and math.isfinite(x) and x < 0}
        if len(bounds) != 1:
            return None
        lower_bound = bounds.pop()
    return width, h, v, k, key_dims, output_gate, lower_bound


def _bind_delta_param_paths(module, conv_name, norm_name, scale, gate_name, params, linears, shapes, h, v, keyed):
    separate = keyed or len(linears) == 7
    paths = {
        'conv1d.weight': conv_name + '.weight',
        'o_norm.weight' if separate else 'norm.weight': norm_name + '.' + scale,
    }
    remaining = {name + '.weight': tuple(sub.weight.shape) for name, sub in linears.items()}
    prefix = gate_name + '.' if keyed else ''
    remaining.update({prefix + name: tuple(p.shape) for name, p in params})
    targets = {name + '.weight': shape for name, shape in shapes.items()}
    gate_prefix = 'forget_gate.' if keyed else ''
    targets[gate_prefix + 'A_log'] = (1, 1, h, 1) if keyed and len(linears) == 9 else (h,)
    targets[gate_prefix + 'dt_bias'] = (v if keyed else h,)
    for role, shape in targets.items():
        path = next((name for name, actual in remaining.items() if actual == shape), None)
        if path is None:
            return None
        paths[role] = path
        del remaining[path]
    if remaining or set(paths.values()) != set(dict(module.named_parameters())):
        return None
    return paths


def delta_layout(module, *, keyed):
    extracted = _extract_delta_components(module, keyed)
    if extracted is None:
        return None
    conv_name, conv, gate_name, gate, params, (norm_name, norm, (scale, d, eps)), linears = extracted
    resolved = _resolve_delta_geometry(conv, gate, params, norm, d, linears, keyed)
    if resolved is None:
        return None
    width, h, v, k, key_dims, output_gate, lower_bound = resolved
    shapes = _projection_shapes(width, k, v, h, d, len(linears), keyed)
    paths = _bind_delta_param_paths(module, conv_name, norm_name, scale, gate_name, params, linears, shapes, h, v, keyed)
    if paths is None:
        return None
    dimensions = dict(
        hidden_size=width, num_v_heads=h, head_v_dim=d,
        key_dim=k, value_dim=v, conv_dim=conv.out_channels, conv_kernel_size=conv.kernel_size[0],
        layer_norm_epsilon=eps, activation='silu',
        num_heads=h, head_dim=d,
    )
    return DeltaLayout(keyed, dimensions, paths, output_gate, lower_bound, key_dims)
