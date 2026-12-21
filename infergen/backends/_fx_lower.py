"""Shared neutral FX lowering helpers for Layer-5 backends (vllm, sglang, transformers)."""
from __future__ import annotations

import operator
import os
from typing import Any

import torch
from torch import nn
from torch.fx import Node
from torch.nn import functional as F

from infergen.acceleration.specs import ScalarDivide as _ScalarDivide

_DEFAULT_NOOP_TARGETS = ('aten.alias.default', 'aten.contiguous.default')
_DEFAULT_VIEW_TARGETS = ('aten.squeeze.dim', 'aten.unsqueeze.default', 'aten.view.default', 'aten.reshape.default')
_DEFAULT_TRANSPOSE_PAIRS = frozenset({(-1, -2), (-2, -1), (1, 2), (2, 1)})


def resolve_attr(obj: Any, target: Any) -> Any:
    for part in str(target).split('.'):
        obj = getattr(obj, part)
    return obj


def unwrap_attr(
    graph: Any,
    node: Any,
    *,
    view_targets: tuple[str, ...] = (*_DEFAULT_NOOP_TARGETS, 'aten.squeeze.dim', 'aten.unsqueeze.default'),
) -> tuple[str | None, Any]:
    seen: set[Any] = set()
    while isinstance(node, Node) and node not in seen:
        seen.add(node)
        if node.op == 'get_attr':
            val = resolve_attr(graph, node.target)
            return str(node.target), val
        if node.op == 'call_function' and str(node.target) in view_targets and node.args:
            node = node.args[0]
            continue
        return None, None
    return None, None


def kernel_index(node: Any) -> int | None:
    if isinstance(node, Node) and node.op == 'call_module' and str(node.target).startswith('kernels_'):
        return int(str(node.target).removeprefix('kernels_'))
    return None


def find_placeholder(graph_or_mod: Any, target: str, default: Any = None) -> Any:
    nodes = graph_or_mod.graph.nodes if hasattr(graph_or_mod, 'graph') else graph_or_mod.nodes
    return next((n for n in nodes if n.op == 'placeholder' and n.target == target), default)


def collect_module_aliases(
    source: nn.Module,
    needed_sources: set[str] | None = None,
) -> tuple[dict[tuple, list[str]], dict[str, tuple]]:
    """Group source submodules sharing identical parameter identities into alias lists."""
    source_modules = dict(source.named_modules(remove_duplicate=False))
    needed_first: set[tuple[str, int]] | None = None
    if needed_sources is not None:
        needed_first = set()
        for name in needed_sources:
            mod = source_modules.get(name)
            if mod is not None:
                first = next(mod.named_parameters(remove_duplicate=False), None)
                if first is not None:
                    needed_first.add((first[0], id(first[1])))
        if not needed_first:
            return {}, {}
    module_aliases: dict[tuple, list[str]] = {}
    signatures: dict[str, tuple] = {}
    for name, module in source_modules.items():
        if needed_first is not None:
            first = next(module.named_parameters(remove_duplicate=False), None)
            if first is None or (first[0], id(first[1])) not in needed_first:
                continue
        sig = tuple((key, id(value)) for key, value in module.named_parameters(remove_duplicate=False))
        if sig:
            signatures[name] = sig
            module_aliases.setdefault(sig, []).append(name)
    return module_aliases, signatures


def normalize_fx_device_and_dtype(g: Any, token_ph: Node, *, require_device_kw_for_dtype: bool = False) -> None:
    """Normalize aten.to.dtype_layout -> aten.to.dtype and replace hardcoded torch.device literals."""
    for node in list(g.nodes):
        if str(node.target) != 'aten.to.dtype_layout':
            continue
        kw = node.kwargs
        if kw.get('dtype') is None or kw.get('memory_format') is not None:
            continue
        if require_device_kw_for_dtype and not isinstance(kw.get('device'), torch.device):
            continue
        node.target = torch.ops.aten.to.dtype
        node.args = (node.args[0], kw['dtype'])
        node.kwargs = {}
    if any(
        isinstance(n.kwargs.get('device'), torch.device)
        or (str(n.target) == 'aten.to.device' and len(n.args) > 1 and isinstance(n.args[1], torch.device))
        for n in g.nodes
    ):
        with g.inserting_after(token_ph):
            dev_node = g.call_function(getattr, (token_ph, 'device'))
        for node in g.nodes:
            if isinstance(node.kwargs.get('device'), torch.device):
                node.kwargs = dict(node.kwargs, device=dev_node)
            if str(node.target) == 'aten.to.device' and len(node.args) > 1 and isinstance(node.args[1], torch.device):
                node.args = (node.args[0], dev_node, *node.args[2:])


def match_gated_short_conv_core(
    rec_node: Node,
    *,
    require_movedim_exact: bool = False,
    allow_bx_init_user: bool = False,
    chunk_dims: tuple[int, ...] = (-2, 1),
    transpose_pairs: frozenset[tuple[int, int]] = _DEFAULT_TRANSPOSE_PAIRS,
) -> dict[str, Any] | None:
    """Match core FX pattern: tr_in -> chunk(3) -> (B*x) -> movedim -> rec -> getitem(1) -> movedim -> (C*y) -> tr_out."""
    def _sole_user(node: Node) -> Node | None:
        users = list(node.users)
        return users[0] if len(users) == 1 else None

    if len(rec_node.args) != 4:
        return None
    init_list, stream_list = rec_node.args[1], rec_node.args[2]
    if not isinstance(stream_list, (list, tuple)) or len(stream_list) != 1:
        return None
    moved_in = stream_list[0]
    in_dims = ((2, 0),) if require_movedim_exact else ((2, 0), (-1, 0))
    if not (isinstance(moved_in, Node) and str(moved_in.target) == 'aten.movedim.int'
            and tuple(moved_in.args[1:]) in in_dims):
        return None
    if require_movedim_exact and len(moved_in.users) != 1:
        return None
    bx = moved_in.args[0]
    if not (isinstance(bx, Node) and str(bx.target) == 'aten.mul.Tensor' and len(bx.args) == 2):
        return None
    allowed_bx_users: set[Any] = {moved_in}
    if (allow_bx_init_user and isinstance(init_list, (list, tuple)) and len(init_list) == 1
            and isinstance(init_list[0], Node) and str(init_list[0].target) == 'aten.new_zeros.default'
            and init_list[0].args and init_list[0].args[0] is bx):
        allowed_bx_users.add(init_list[0])
    if not set(bx.users).issubset(allowed_bx_users):
        return None
    stream_out = _sole_user(rec_node)
    if not (stream_out is not None and stream_out.op == 'call_function'
            and stream_out.target is operator.getitem and len(stream_out.args) == 2 and stream_out.args[1] == 1):
        return None
    moved_out = _sole_user(stream_out)
    out_dims = ((0, 2),) if require_movedim_exact else ((0, 2), (0, -1))
    if not (isinstance(moved_out, Node) and str(moved_out.target) == 'aten.movedim.int'
            and tuple(moved_out.args[1:]) in out_dims):
        return None
    cy = _sole_user(moved_out)
    if not (isinstance(cy, Node) and str(cy.target) == 'aten.mul.Tensor' and len(cy.args) == 2):
        return None
    tr_out = _sole_user(cy)
    if not (isinstance(tr_out, Node) and str(tr_out.target) == 'aten.transpose.int'
            and tuple(tr_out.args[1:]) in transpose_pairs):
        return None
    p_a, p_b = bx.args
    p_c = cy.args[1] if cy.args[0] is moved_out else (cy.args[0] if cy.args[1] is moved_out else None)
    if not (all(isinstance(p, Node) and p.target is operator.getitem and len(p.args) == 2 and len(p.users) == 1
                for p in (p_a, p_b, p_c))
            and p_a.args[0] is p_b.args[0] is p_c.args[0]
            and {p_a.args[1], p_b.args[1], p_c.args[1]} == {0, 1, 2}):
        return None
    chunk_node = p_a.args[0]
    if not (isinstance(chunk_node, Node) and str(chunk_node.target) == 'aten.chunk.default'
            and len(chunk_node.args) >= 2 and chunk_node.args[1] == 3
            and (len(chunk_node.args) < 3 or chunk_node.args[2] in chunk_dims)
            and len(chunk_node.users) == 3):
        return None
    tr_in = chunk_node.args[0]
    if not (isinstance(tr_in, Node) and str(tr_in.target) == 'aten.transpose.int'
            and tuple(tr_in.args[1:]) in transpose_pairs and _sole_user(tr_in) is chunk_node):
        return None
    return dict(
        moved_in=moved_in, stream_out=stream_out, moved_out=moved_out,
        bx=bx, cy=cy, tr_in=tr_in, tr_out=tr_out, chunk_node=chunk_node,
        proj=tr_in.args[0], pre_indices=(int(p_a.args[1]), int(p_b.args[1])), post_index=int(p_c.args[1]),
    )


_POS_INVALID = object()


def _sym_t_plus(env: dict[Node, Any], x: Any) -> int | None:
    return v[1] if isinstance(x, Node) and (v := env.get(x)) and v[0] == 'sym_t' else None


def _sym_int(env: dict[Node, Any], x: Any) -> int | None:
    if type(x) is int:
        return x
    return v[1] if isinstance(x, Node) and (v := env.get(x)) and v[0] == 'const_int' else None


def _eval_pos_add_sub(env: dict[Node, Any], t: str, args: tuple[Any, ...]) -> Any:
    is_sub = 'sub' in t
    a0 = env.get(args[0]) if isinstance(args[0], Node) else None
    a1 = env.get(args[1]) if isinstance(args[1], Node) else None
    i0 = _sym_int(env, args[0])
    i1 = _sym_int(env, args[1])
    sgn = -1 if is_sub else 1
    if a0 and a0[0] in ('sym_t', 'seq') and i1 is not None:
        return (a0[0], a0[1] + sgn * i1, *a0[2:])
    if not is_sub and a1 and a1[0] in ('sym_t', 'seq') and i0 is not None:
        return (a1[0], a1[1] + i0, *a1[2:])
    if not is_sub and i0 is not None and i1 is not None:
        return ('const_int', i0 + i1)
    return None


def _eval_pos_arange(env: dict[Node, Any], t: str, args: tuple[Any, ...], kw: dict[str, Any]) -> Any:
    if kw.get('dtype') not in (None, torch.int64):
        return _POS_INVALID
    if t == 'aten.arange.default' and len(args) == 1:
        start, end, step = 0, _sym_t_plus(env, args[0]), 1
    elif t == 'aten.arange.start' and len(args) == 2:
        start, end, step = _sym_int(env, args[0]), _sym_t_plus(env, args[1]), 1
    elif t == 'aten.arange.start_step' and len(args) == 3:
        start, end, step = _sym_int(env, args[0]), _sym_t_plus(env, args[1]), _sym_int(env, args[2])
    else:
        return _POS_INVALID
    if start is not None and end is not None and step == 1 and end == start:
        return ('seq', start, 1)
    return None


def _eval_pos_slice(env: dict[Node, Any], args: tuple[Any, ...], max_length: int) -> Any:
    src = env.get(args[0]) if isinstance(args[0], Node) else None
    axis = _sym_int(env, args[1])
    start = _sym_int(env, args[2])
    end = _sym_t_plus(env, args[3])
    step = _sym_int(env, args[4]) if len(args) > 4 else 1
    if src is None or step != 1:
        return None
    if src[0] == 'seq' and start in (None, 0) and end == 0 and axis in (src[2] - 1, -1):
        return src
    if src[0] != 'const_tensor':
        return None
    tbl = src[1]
    s = 0 if start is None else start
    if tbl.dtype != torch.int64 or s < 0 or end != s or tbl.ndim not in (1, 2):
        return None
    row = tbl if tbl.ndim == 1 else (tbl[0] if tbl.shape[0] == 1 else None)
    if (row is not None and axis in (tbl.ndim - 1, -1) and row.shape[0] >= s + max_length
            and torch.equal(row[s:s + max_length], torch.arange(s, s + max_length))):
        return ('seq', s, tbl.ndim)
    return None


def _eval_pos_view_or_ones(env: dict[Node, Any], t: str, args: tuple[Any, ...], kw: dict[str, Any]) -> Any:
    if t == 'aten.unsqueeze.default' and len(args) == 2 and not kw:
        a0 = env.get(args[0]) if isinstance(args[0], Node) else None
        if a0 and a0[0] == 'seq' and a0[2] == 1 and args[1] in (0, -2):
            return ('seq', a0[1], 2)
        return None
    if t in ('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default', 'aten.expand.default') and len(args) == 2 and not kw:
        a0 = env.get(args[0]) if isinstance(args[0], Node) else None
        shape = args[1]
        if a0 and a0[0] == 'seq' and isinstance(shape, (list, tuple)):
            if len(shape) == 1 and (_sym_t_plus(env, shape[0]) == 0 or shape[0] == -1):
                return ('seq', a0[1], 1)
            if len(shape) == 2 and shape[0] == 1 and (_sym_t_plus(env, shape[1]) == 0 or shape[1] == -1):
                return ('seq', a0[1], 2)
        return None
    if t in ('aten.to.dtype', 'aten.to.dtype_layout', 'aten.to.device', 'aten._to_copy.default',
             'aten.alias.default', 'aten.clone.default', 'aten.contiguous.default'):
        a0 = env.get(args[0]) if isinstance(args[0], Node) else None
        dtype = kw.get('dtype', args[1] if t == 'aten.to.dtype' and len(args) > 1 else None)
        return a0 if a0 and a0[0] == 'seq' and dtype in (None, torch.int64) else None
    if t == 'aten.cumsum.default' and len(args) >= 2:
        a0 = env.get(args[0]) if isinstance(args[0], Node) else None
        if a0 and a0[0] == 'ones' and _sym_int(env, args[1]) in (a0[1] - 1, -1) and kw.get('dtype') in (None, torch.int64):
            return ('seq', 1, a0[1])
        return None
    if t in ('aten.ones.default', 'aten.full.default'):
        shape = args[0] if args else ()
        if ((t == 'aten.ones.default') or (len(args) > 1 and args[1] == 1)) and isinstance(shape, (list, tuple)):
            if len(shape) == 1 and _sym_t_plus(env, shape[0]) == 0:
                return ('ones', 1)
            if len(shape) == 2 and shape[0] == 1 and _sym_t_plus(env, shape[1]) == 0:
                return ('ones', 2)
    return None


def _eval_pos_call(env: dict[Node, Any], tokens_ph: Node | None, n: Node, max_length: int) -> Any:
    t = str(n.target)
    args = n.args
    kw = n.kwargs
    if n.target is getattr and len(args) == 2 and args[0] is tokens_ph and args[1] == 'device':
        return ('dev',)
    if t == 'aten.sym_size.int' and len(args) == 2 and args[0] is tokens_ph and args[1] == 0:
        return ('sym_t', 0)
    if t in ('<built-in function add>', 'aten.add.Scalar', 'aten.add.Tensor',
             '<built-in function sub>', 'aten.sub.Scalar', 'aten.sub.Tensor') and len(args) == 2 and not kw:
        return _eval_pos_add_sub(env, t, args)
    if t in ('aten.arange.default', 'aten.arange.start', 'aten.arange.start_step'):
        return _eval_pos_arange(env, t, args, kw)
    if t == 'aten.slice.Tensor' and len(args) >= 4 and not kw:
        return _eval_pos_slice(env, args, max_length)
    return _eval_pos_view_or_ones(env, t, args, kw)


def prove_linear_position_indices(evaluate: Any, expected_offset: int, expected_ndim: int, max_length: int) -> bool:
    """Symbolically prove `evaluate(zeros(T))` equals `arange(T) + offset` (1D or (1, T)) for 1..max_length."""
    tokens_ph = None
    env: dict[Node, Any] = {}
    out_val = None
    for n in evaluate.graph.nodes:
        if n.op == 'placeholder':
            if tokens_ph is not None:
                return False
            tokens_ph = n
            env[n] = ('tokens',)
        elif n.op == 'get_attr':
            val = resolve_attr(evaluate, n.target)
            if isinstance(val, torch.Tensor):
                env[n] = ('const_int', int(val.item())) if val.ndim == 0 and not val.is_floating_point() else ('const_tensor', val)
        elif n.op == 'call_function':
            res = _eval_pos_call(env, tokens_ph, n, max_length)
            if res is _POS_INVALID:
                return False
            if res is not None:
                env[n] = res
        elif n.op == 'output':
            out = n.args[0]
            if isinstance(out, (tuple, list)) and len(out) == 1 and isinstance(out[0], Node):
                out_val = env.get(out[0])
    return out_val == ('seq', expected_offset, expected_ndim)


def verify_linear_positions(evaluate: Any, offset: int, ndim: int, max_length: int, err_msg: str) -> None:
    """Certify linear position indices across 1..max_length (fast symbolic proof + sampled checks, else exhaustive)."""
    proven = prove_linear_position_indices(evaluate, offset, ndim, max_length)
    lengths = (
        sorted({n for n in (1, 2, 3, 5, 17, 257, 1024, max(1, max_length - 1), max_length) if 1 <= n <= max_length})
        if proven else range(1, max_length + 1)
    )
    for length in lengths:
        value, = evaluate(torch.zeros(length, dtype=torch.long))
        expected = torch.arange(length) + offset
        if ndim == 2:
            expected = expected.unsqueeze(0)
        if not torch.equal(value, expected):
            raise ValueError(err_msg)


def build_head_transform_module(item: dict[str, Any], *, source: nn.Module | None = None) -> nn.Module:
    kind = item['kind']
    if kind == 'scalar_div':
        return _ScalarDivide(item['divisor'])
    if kind == 'gelu':
        return nn.GELU(approximate=item['approximate'])
    if kind in ('linear', 'layer_norm'):
        if source is not None:
            return source.get_submodule(item['source'])
        if kind == 'linear':
            return nn.Linear(item['in_features'], item['out_features'], bias=item['bias'])
        return nn.LayerNorm(item['normalized_shape'], eps=item['eps'], bias=item['bias'])
    raise ValueError('unsupported certified output head transform')


def dense_mlp_activation(name: str | None, *, inplace: bool = False):
    if name == 'silu':
        return (lambda z: F.silu(z, inplace=True)) if inplace else F.silu
    if name == 'relu':
        return (lambda z: F.relu(z, inplace=True)) if inplace else F.relu
    if name == 'relu2':
        return (lambda z: F.relu_(z).square_()) if inplace else (lambda z: torch.square(F.relu(z)))
    if name == 'gelu_tanh_07978':
        return lambda z: z * 0.5 * (1.0 + torch.tanh(z * 0.79788456 * (1.0 + 0.044715 * z * z)))
    if name in ('none', 'tanh'):
        return lambda z: F.gelu(z, approximate=name)
    if name in (None, 'gelu_new'):
        return (lambda z: F.gelu(z, approximate='tanh')) if inplace else (
            lambda z: 0.5 * z * (1.0 + torch.tanh((2.0 / torch.pi) ** 0.5 * (z + 0.044715 * torch.pow(z, 3.0))))
        )
    return None


def tf32_enabled() -> bool:
    override = os.environ.get('NVIDIA_TF32_OVERRIDE')
    return override == '1' or (override != '0' and torch.backends.cuda.matmul.allow_tf32)


def rope_config(config: Any, default_theta: float | None = None) -> tuple[Any, Any]:
    rope = getattr(config, 'rope_parameters', None) or {}
    return (
        rope.get('rope_theta', getattr(config, 'rope_theta', default_theta)),
        rope if rope.get('rope_type') else getattr(config, 'rope_scaling', None),
    )
