"""Unified SSA Python code builder, liveness dead-var pruner, and fusion helpers."""
from __future__ import annotations

import operator
import re
import sys
from typing import Any, Callable

import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import RESHAPE_OPERATORS
from infergen.compiler.analysis.ops import PARTITION, PROJECTION
from infergen.compiler.analysis.stream_rules import _FILL_FACTORIES, compile_shape_arg, stream_axis
from infergen.compiler.program.fusions import (
    _add_rms_norm,
    _add_rms_norm_ext,
    _emit_peephole,
    _geglu,
    _peephole_fusions,
    _relu_sq,
    _rms_norm_ext,
    _rope_half,
    _swiglu,
)

_VREF_RE = re.compile(r'\bv\d+\b')


class CodegenAbort(Exception):
    """Control-flow signal raised by emitters when a graph falls outside a codegen fast path."""


def default_fusion_consts(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the standard constant namespace shared by all compiled executors."""
    consts: dict[str, Any] = {
        'torch': torch,
        'inf': float('inf'),
        'nan': float('nan'),
        '_rms_norm': torch.rms_norm,
        '_rms_norm_ext': _rms_norm_ext,
        '_add_rms_norm': _add_rms_norm,
        '_add_rms_norm_ext': _add_rms_norm_ext,
        '_rope_half': _rope_half,
        '_geglu': _geglu,
        '_silu': torch._C._nn.silu,
        '_relu_sq': _relu_sq,
        '_swiglu': _swiglu,
        '_linear': torch._C._nn.linear,
    }
    if extra:
        consts.update(extra)
    return consts


def format_tuple_expr(items: list[str] | tuple[str, ...]) -> str:
    """Format a Python tuple literal expression for 0, 1, or N item expressions."""
    if not items:
        return '()'
    if len(items) == 1:
        return f'({items[0]},)'
    return '(' + ', '.join(items) + ')'


def prune_dead_vars(
    lines: list[str],
    ret_items: tuple[str, ...] | list[str],
    preamble: tuple[str, ...] | list[str] = (),
) -> list[str]:
    """Insert `del` statements immediately after each SSA variable's last use.

    Supports both single-LHS (`v0 = ...`) and multi-LHS unpacking (`v0, v1 = ...`),
    and respects indented `if`/`else`/`elif` blocks by deferring `del` until the end
    of the enclosing top-level block.
    """
    defined: set[str] = set()
    last_top: dict[str, int] = {}
    top_idx = -1
    for idx, line in enumerate(lines):
        st = line.lstrip()
        if line.startswith('    ') and not line.startswith('     ') and not st.startswith(('else:', 'elif ')):
            top_idx = idx
        if st.startswith('v') and ' = ' in st:
            lhs, rhs = st.split(' = ', 1)
            lhs_parts = [p.strip() for p in lhs.split(',')]
            if lhs_parts and all(p.isidentifier() and p.startswith('v') and p[1:].isdigit() for p in lhs_parts):
                for part in lhs_parts:
                    defined.add(part)
                    last_top.setdefault(part, top_idx)
                for m in _VREF_RE.findall(rhs):
                    last_top[m] = top_idx
                continue
        if top_idx >= 0:
            for m in _VREF_RE.findall(st):
                last_top[m] = top_idx
    for item in ret_items:
        for m in _VREF_RE.findall(item):
            last_top[m] = len(lines)

    dels_after: dict[int, list[str]] = {}
    for var, tidx in last_top.items():
        if var in defined and 0 <= tidx < len(lines):
            end = tidx
            while end + 1 < len(lines) and (
                lines[end + 1].startswith('     ') or lines[end + 1].lstrip().startswith(('else:', 'elif '))
            ):
                end += 1
            dels_after.setdefault(end, []).append(var)

    pruned = list(preamble)
    for idx, line in enumerate(lines):
        pruned.append(line)
        if dead := dels_after.get(idx):
            pruned.append('    del ' + ', '.join(dead))
    return pruned


def compute_window_limits(program: Any) -> dict[str, int]:
    """Compute bounded sliding-window retention limits per frontier name."""
    window_limits: dict[str, int] = {}
    for fname, consumers in program.frontier_consumers.items():
        if all(p.demand.get(fr) == ('newest', 1) for fr, p in consumers):
            continue
        if any(getattr(p, 'band', None) is None and p.demand.get(fr, ('prefix', 0))[0] == 'prefix'
               for fr, p in consumers):
            continue
        non_newest = [
            (p.demand.get(fr, ('prefix', 0)), getattr(p, 'band', None))
            for fr, p in consumers if p.demand.get(fr, ('prefix', 0)) != ('newest', 1)
        ]
        if non_newest and all(b is not None and (d[0] == 'prefix' or d == ('window', b)) for d, b in non_newest):
            window_limits[fname] = max(b for _, b in non_newest)
    return window_limits


def classify_frontier_retention(
    program: Any,
    fname: str,
    window_limits: dict[str, int],
) -> tuple[str, int | None]:
    """Classify a frontier as ('newest', None) or ('kv', window_limit_or_None); abort if unsupported."""
    consumers = program.frontier_consumers[fname]
    if all(p.demand.get(fr) == ('newest', 1) for fr, p in consumers):
        return 'newest', None
    if any(getattr(p, 'band', None) is None and p.demand.get(fr, ('prefix', 0))[0] == 'prefix'
           for fr, p in consumers):
        return 'kv', None
    if fname in window_limits:
        return 'kv', window_limits[fname]
    raise CodegenAbort()


def history_demand_ok(sub: Any, front: Node, band: int | None) -> bool:
    d = sub.demand.get(front, ('prefix', 0))
    return d == ('newest', 1) or d[0] == 'prefix' or (band is not None and d == ('window', band))


def collect_ring_specs(
    program: Any,
    *,
    fills: dict[str, Any] | None = None,
) -> tuple[list[tuple[Any, ...]], dict[str, int]] | None:
    """Collect ring buffer specs and name->index map across program.row_span."""
    region = program.region
    ring_specs: list[tuple[Any, ...]] = []
    ring_index: dict[str, int] = {}
    for base_name, span in program.row_span.items():
        if base_name not in region.nodes:
            return None
        b_axis = stream_axis(region, region.nodes[base_name])
        if b_axis is None:
            return None
        ring_index[base_name] = len(ring_specs)
        ring_specs.append((base_name, b_axis, span) if fills is None else (base_name, b_axis, span, fills.get(base_name)))
    return ring_specs, ring_index


def get_static_history_spec(sub: Any) -> tuple[Any, ...] | None:
    spec = getattr(sub, '_static_decode_spec', None)
    if spec is None and (pair := getattr(sub, '_static_kv_pair', None)) is not None:
        return ('sdpa', *pair)
    return spec


def validate_static_history_group(
    names: tuple[str, ...] | list[str],
    kv_index: dict[str, int],
    kv_specs: list[tuple[str, int, int | None]],
    *,
    disallow_window: bool = False,
) -> list[int] | None:
    """Resolve frontier names to deduplicated KV indices sharing one window limit."""
    grp: list[int] = []
    for nm in names:
        if nm not in kv_index:
            return None
        idx = kv_index[nm]
        if idx not in grp:
            grp.append(idx)
    if not grp or len({kv_specs[idx][2] for idx in grp}) != 1:
        return None
    if disallow_window and kv_specs[grp[0]][2] is not None:
        return None
    return grp


def register_history_frontiers(
    cb: 'CodeBuilder',
    program: Any,
    sub: Any,
    detail: dict[str, Any],
    *,
    kv_index: dict[str, int],
    kv_specs: list[tuple[str, int, int | None]],
    deposited_names: set[str],
    window_limits: dict[str, int],
    front_new_var: dict[str, str],
    newest_specs: list[tuple[str, int]] | None = None,
    newest_vars: list[str] | None = None,
) -> tuple[list[str], dict[str, tuple[int, str, int]]]:
    """Ensure frontier SSA vars, register newly deposited KV slots, and collect call args."""
    arg_vars: list[str] = []
    new_deposits: dict[str, tuple[int, str, int]] = {}
    for front in detail['frontier']:
        fv = cb.ensure(front)
        fname, faxis = front.name, program.bank_axes[front.name]
        front_new_var[fname] = fv
        is_newest = (sub.demand.get(front) == ('newest', 1))
        if fname not in deposited_names:
            deposited_names.add(fname)
            ret_kind, wlim = classify_frontier_retention(program, fname, window_limits)
            if ret_kind == 'newest':
                if newest_specs is not None:
                    newest_specs.append((fname, faxis))
                    newest_vars.append(fv)
            else:
                kidx = len(kv_specs)
                kv_index[fname] = kidx
                kv_specs.append((fname, faxis, wlim))
                new_deposits[fname] = (kidx, fv, faxis)
        if is_newest:
            arg_vars.append(fv)
        elif fname in kv_index:
            arg_vars.append(f'kv_{kv_index[fname]}')
        else:
            raise CodegenAbort()
    return arg_vars, new_deposits


def validate_scan_shape(
    region: Any,
    node: Node,
    detail: Any,
    *,
    require_cuda: bool = False,
) -> tuple[torch.Tensor, int, tuple[int, ...], torch.dtype]:
    """Validate a scan node and return (val, stream_axis, state_shape, state_dtype)."""
    val = node.meta.get('val')
    if not isinstance(val, torch.Tensor) or (require_cuda and not val.is_cuda):
        raise CodegenAbort()
    if isinstance(detail, dict) and (detail.get('offset', 0) or detail.get('head') is not None):
        raise CodegenAbort()
    s_axis = detail.get('axis') if isinstance(detail, dict) else None
    if s_axis is None:
        s_axis = stream_axis(region, node)
    if s_axis is None:
        raise CodegenAbort()
    st_sh: list[int] = []
    for i, s in enumerate(val.shape):
        if i == s_axis:
            st_sh.append(1)
        elif type(s) is int:
            st_sh.append(s)
        else:
            raise CodegenAbort()
    st_dt = torch.float64 if val.is_floating_point() else val.dtype
    return val, s_axis, tuple(st_sh), st_dt


def validate_gated_delta_init(
    sub: Any,
    *,
    required_attrs: tuple[str, ...],
    require_b1_dim0: bool = False,
    require_tuple: bool = False,
) -> tuple[torch.Tensor, ...] | list[torch.Tensor]:
    """Validate a gated-delta submodule interface and return its initial state tensors."""
    if not all(hasattr(sub, a) for a in required_attrs):
        raise CodegenAbort()
    with torch.no_grad():
        init_st = sub.initialize()
    seq_types = (tuple,) if require_tuple else (tuple, list)
    if not isinstance(init_st, seq_types) or (require_tuple and not init_st):
        raise CodegenAbort()
    for t in init_st:
        if not isinstance(t, torch.Tensor) or (require_b1_dim0 and (t.ndim < 1 or t.shape[0] != 1)):
            raise CodegenAbort()
    return init_st


def emit_source_bound_batched_read(cb: 'CodeBuilder', node: Node, detail: dict[str, Any], pos_var: str) -> None:
    """Emit a static source-bound row gather into batched/packed positions."""
    src_node = detail['source']
    src_meta, axis = src_node.meta.get('val'), detail['axis']
    if detail.get('offsets') or not isinstance(src_meta, torch.Tensor) or type(lim := src_meta.shape[axis]) is not int:
        raise CodegenAbort()
    src_v, off, layout = cb.ensure(src_node), detail['offset'], detail.get('layout')
    if layout:
        cb.emit(f'_batched_source_bound_read({src_v}, {pos_var}, {axis}, {off}, {lim}, {cb.add_const(layout)})', node)
    else:
        cb.emit(f'_batched_source_bound_read({src_v}, {pos_var}, {axis}, {off}, {lim})', node)


class CodeBuilder:
    """Structured SSA Python code builder with constant pool, shape expressions, and liveness pruning."""

    def __init__(
        self,
        region: Any,
        program: Any,
        *,
        dim_expr: str | int = 'B',
        input_var: str = 'x_chunk',
        extra_consts: dict[str, Any] | None = None,
    ) -> None:
        self.region = region
        self.program = program
        self.dim_expr = dim_expr
        self.consts: dict[str, Any] = default_fusion_consts(extra_consts)
        self.lines: list[str] = []
        self.node_var: dict[Node, str] = {}
        self.fused_counts: dict[str, int] = {
            'rms_norm': 0, 'silu': 0, 'swiglu': 0, 'relu_sq': 0, 'parallel_linear': 0,
        }
        self.has_direct_history: bool = False
        self._counter = 0
        if program is not None and len(getattr(program, 'schedule', ())) > 2000:
            sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
        if region is not None and getattr(region, 'input_name', None) in getattr(region, 'nodes', {}):
            self.node_var[region.nodes[region.input_name]] = input_var

    def fresh(self) -> str:
        idx = self._counter
        self._counter = idx + 1
        return f'v{idx}'

    def add_const(self, val: Any) -> str:
        name = f'c{len(self.consts)}'
        self.consts[name] = val
        return name

    def emit(self, rhs: str, node: Node | None = None) -> str:
        var = self.fresh()
        self.lines.append(f'    {var} = {rhs}')
        if node is not None:
            self.node_var[node] = var
        return var

    def emit_stmt(self, stmt: str, *, indent: str = '    ') -> None:
        self.lines.append(f'{indent}{stmt}')

    def record_hist_ok(self, var: str) -> None:
        if not self.has_direct_history:
            self.emit_stmt(f'_hist_ok = torch.isfinite({var}).all()')
            self.has_direct_history = True
        else:
            self.emit_stmt(f'_hist_ok = _hist_ok & torch.isfinite({var}).all()')

    def emit_position_arange(self, node: Node, detail: dict[str, Any], prelude: int) -> str:
        st, meta = detail['step'], node.meta['val']
        s0 = f'{detail["start"]} + ({prelude} + pos) * {st}' if prelude else f'{detail["start"]} + pos * {st}'
        return self.emit(
            f'torch.arange({s0}, ({s0}) + B * {st}, {st}, dtype={self.add_const(meta.dtype)}, device={self.add_const(meta.device)})',
            node,
        )

    def run_schedule(
        self,
        handlers: dict[str, Callable[..., Any]],
        *,
        op_resolver: Callable[..., Any],
        parallel_linears: tuple[dict[Any, Any], set[Any]],
        peephole: tuple[set[Any], dict[Any, Any]] | None = None,
        view_as_reshape: bool = False,
        unpack_linears: bool = True,
        allow_stream_const: bool = False,
        position_emitter: Callable[[Node, dict[str, Any]], Any] | None = None,
        fallback_handler: Callable[..., Any] | None = None,
    ) -> None:
        """Walk program.schedule, dispatching fusions, local ops, constants, positions, and stateful handlers."""
        peep_skip, peep_fused = _peephole_fusions(self.program) if peephole is None else peephole
        lin_leader, lin_skip = parallel_linears
        for sched_i, (kind, node, sub, detail) in enumerate(self.program.schedule):
            if node in peep_skip or node in lin_skip:
                continue
            if (pl := lin_leader.get(node)) is not None:
                self.emit_parallel_linear(pl, unpack=unpack_linears)
            elif (fuse := peep_fused.get(node)) is not None:
                self.emit_peephole(fuse, node)
            elif kind in ('local', 'step_scalar'):
                self.emit_local_op(node, op_resolver, view_as_reshape=view_as_reshape)
            elif kind == 'constant':
                if not allow_stream_const and stream_axis(self.region, node) is not None:
                    raise CodegenAbort()
                self.node_var[node] = self.add_const(detail['value'])
            elif kind == 'position' and position_emitter is not None:
                position_emitter(node, detail)
            elif (handler := handlers.get(kind)) is not None:
                handler(sched_i, node, sub, detail)
            elif fallback_handler is not None:
                fallback_handler(kind, node, sub, detail)
            else:
                raise CodegenAbort()

    def emit_shape_expr(self, node: Node) -> str | None:
        compiled = compile_shape_arg(self.region, node)
        if compiled is None:
            return None
        if type(compiled) is int:
            return str(compiled)
        if isinstance(self.dim_expr, int):
            dim_val = self.dim_expr
            if type(compiled) is tuple and len(compiled) == 2:
                a, b = compiled
                return str(a * dim_val + b)
            return str(int(compiled[2]) if dim_val == 1 else int(compiled[1](dim_val)))
        sym = self.dim_expr
        if type(compiled) is tuple and len(compiled) == 2:
            a, b = compiled
            lhs = sym if a == 1 else f'{a} * {sym}'
            if b == 0:
                return lhs if a == 1 else f'({lhs})'
            return f'({lhs} + {b})' if b > 0 else f'({lhs} - {-b})'
        return f'({compiled[2]} if {sym} == 1 else int({self.add_const(compiled[1])}({sym})))'

    def emit_tree(self, val: Any, *, shape_mode: bool = False) -> str:
        if isinstance(val, Node):
            if shape_mode and (s := self.emit_shape_expr(val)) is not None:
                return s
            return self.ensure(val)
        if isinstance(val, tuple):
            inner = ', '.join(self.emit_tree(x, shape_mode=shape_mode) for x in val)
            return f'({inner},)' if len(val) == 1 else f'({inner})'
        if isinstance(val, list):
            return '[' + ', '.join(self.emit_tree(x, shape_mode=shape_mode) for x in val) + ']'
        if isinstance(val, dict):
            return '{' + ', '.join(f'{k!r}: {self.emit_tree(v, shape_mode=shape_mode)}' for k, v in val.items()) + '}'
        if type(val) in (int, float, bool, str, type(None)):
            return repr(val)
        return self.add_const(val)

    def call_args(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        shape_first: bool = False,
        shape_rest: bool = False,
    ) -> str:
        a_s = [self.emit_tree(a, shape_mode=(shape_first if i == 0 else shape_rest)) for i, a in enumerate(args)]
        kw_s = [f'{k}={self.emit_tree(v, shape_mode=shape_rest)}' for k, v in kwargs.items()]
        return ', '.join([*a_s, *kw_s])

    def ensure(self, node: Node) -> str:
        if node in self.node_var:
            return self.node_var[node]
        if self.program is not None and node in self.program.row_reads:
            raise CodegenAbort()
        if node.op == 'placeholder' and node.name in self.region.parameters:
            c = self.add_const(self.region.parameters[node.name])
            self.node_var[node] = c
            return c
        if node.op == 'call_function':
            op_name = self.region.op_name(node)
            if self.region.source_bound(node) or op_name in PARTITION or op_name in PROJECTION:
                return self.emit(f'{self.add_const(node.target)}({self.call_args(node.args, node.kwargs)})', node)
            if not isinstance(node.meta.get('val'), torch.Tensor):
                if (s := self.emit_shape_expr(node)) is not None:
                    self.node_var[node] = s
                    return s
                return self.emit(f'{self.add_const(node.target)}({self.call_args(node.args, node.kwargs)})', node)
        raise CodegenAbort()

    def emit_parallel_linear(self, lin_grp: tuple[Any, ...], *, unpack: bool = False) -> None:
        x_n, w_cat, b_cat, members, sizes = lin_grp
        xv, w_c = self.ensure(x_n), self.add_const(w_cat)
        lin_rhs = f'_linear({xv}, {w_c})' if b_cat is None else f'_linear({xv}, {w_c}, {self.add_const(b_cat)})'
        if unpack:
            v_cat = self.emit(lin_rhs)
            if len(members) == 1:
                self.node_var[members[0]] = v_cat
            else:
                split_vars = [self.fresh() for _ in members]
                self.emit_stmt(f'{", ".join(split_vars)} = {v_cat}.split({sizes!r}, dim=-1)')
                for m_node, sv in zip(members, split_vars):
                    self.node_var[m_node] = sv
        else:
            sp_v = self.emit(f'{lin_rhs}.split({sizes!r}, dim=-1)')
            for m_i, m_node in enumerate(members):
                self.emit(f'{sp_v}[{m_i}]', m_node)
        self.fused_counts['parallel_linear'] += 1

    def emit_peephole(self, fuse: tuple[Any, ...], node: Node) -> None:
        _emit_peephole(fuse, node, self.ensure, self.fresh, self.lines, self.node_var, self.fused_counts)

    def emit_position(
        self,
        node: Node,
        detail: dict[str, Any],
        input_device: torch.device,
        pos_expr: str,
        *,
        prelude: int = 0,
        skip_int64_noop: bool = False,
    ) -> str:
        meta = node.meta.get('val')
        if not isinstance(meta, torch.Tensor) or meta.device != input_device:
            raise CodegenAbort()
        start_base, step_val = detail['start'], detail['step']
        dtype_c = self.add_const(meta.dtype)
        base_expr = f'({pos_expr} + {prelude})' if prelude else pos_expr
        scaled = f'{base_expr} * {step_val}' if step_val != 1 else base_expr
        shifted = f'{scaled} + {start_base}' if start_base != 0 else scaled
        if skip_int64_noop and meta.dtype == torch.int64 and shifted == pos_expr:
            return self.emit(pos_expr, node)
        return self.emit(f'({shifted}).to({dtype_c})', node)

    def emit_local_op(
        self,
        node: Node,
        op_resolver: Callable[..., Any],
        *,
        view_as_reshape: bool = False,
    ) -> str:
        """Emit an SSA assignment for a local or step_scalar ATen/Python FX node."""
        op_name, args, kw = self.region.op_name(node), node.args, node.kwargs
        if op_name in ('aten.view.default', 'aten.reshape.default') and len(args) == 2 and not kw:
            method = 'reshape' if view_as_reshape else op_name.split('.')[1]
            return self.emit(f'{self.ensure(args[0])}.{method}({self.emit_tree(args[1], shape_mode=True)})', node)
        if (view_as_reshape and op_name == 'aten.copy.default' and len(args) == 2 and not kw
                and len(node.users) == 1 and self.region.op_name(next(iter(node.users))) == 'aten.slice_scatter.default'):
            dst, src = self.ensure(args[0]), self.ensure(args[1])
            return self.emit(f'{src}.to({dst}).expand_as({dst})', node)
        if (view_as_reshape and op_name == 'aten.clone.default' and kw == {'memory_format': torch.contiguous_format}
                and len(node.users) == 1 and self.region.op_name(next(iter(node.users))) in
                ('aten.view.default', 'aten.reshape.default', 'aten._unsafe_view.default')):
            return self.emit(f'{self.ensure(args[0])}.contiguous()', node)
        if op_name == 'aten.contiguous.default' and len(args) == 1 and not kw:
            return self.emit(f'{self.ensure(args[0])}.contiguous()', node)
        if op_name == 'aten.transpose.int' and len(args) == 3 and not kw:
            return self.emit(f'{self.ensure(args[0])}.transpose({self.emit_tree(args[1])}, {self.emit_tree(args[2])})', node)
        if node.target is operator.getitem and len(args) == 2 and not kw:
            return self.emit(f'{self.ensure(args[0])}[{self.emit_tree(args[1])}]', node)
        if (op_name == 'aten.slice.Tensor' and len(args) in (4, 5) and not kw
                and type(args[1]) is int and isinstance(args[0], Node)
                and isinstance(args[0].meta.get('val'), torch.Tensor)):
            ndim, a0 = args[0].meta['val'].ndim, self.ensure(args[0])
            dim = args[1] % ndim
            s0 = '' if args[2] is None else self.emit_tree(args[2], shape_mode=True)
            s1 = '' if args[3] in (None, 9223372036854775807) else self.emit_tree(args[3], shape_mode=True)
            st = args[4] if len(args) == 5 else 1
            sl = f'{s0}:{s1}{"" if st in (None, 1) else ":" + self.emit_tree(st, shape_mode=True)}'
            idx = f'..., {sl}' if dim == ndim - 1 else (sl if dim == 0 else ', '.join(sl if i == dim else ':' for i in range(ndim)))
            return self.emit(f'{a0}[{idx}]', node)
        if op_name == 'aten.alias.default' and len(args) == 1 and not kw:
            a0 = self.ensure(args[0])
            return self.emit(f'{a0}.view({a0}.shape)', node)
        if (op_name == 'aten._to_copy.default' and len(args) == 1
                and set(kw).issubset(('dtype', 'device', 'non_blocking', 'memory_format'))):
            args_str = ', '.join([*(f'{k}={self.emit_tree(v)}' for k, v in kw.items()), 'copy=True'])
            return self.emit(f'{self.ensure(args[0])}.to({args_str})', node)
        if op_name == 'aten.to.dtype' and len(args) >= 2 and not kw:
            return self.emit(f'{self.ensure(args[0])}.to({", ".join(self.emit_tree(a) for a in args[1:])})', node)
        op_c = self.add_const(op_resolver(op_name, node.target, bool(kw), kw.keys()))
        call_s = self.call_args(
            args, kw,
            shape_first=(op_name in _FILL_FACTORIES),
            shape_rest=(op_name in RESHAPE_OPERATORS or op_name == 'aten.expand.default'),
        )
        return self.emit(f'{op_c}({call_s})', node)

    def compile_fn(
        self,
        fn_name: str,
        params: list[str] | tuple[str, ...],
        ret_expr: str,
        *,
        filename: str,
        preamble: list[str] | tuple[str, ...] = (),
        prune: bool = True,
        ret_items: list[str] | tuple[str, ...] | None = None,
    ) -> Callable[..., Any]:
        """Compile accumulated SSA lines into a Python callable in an isolated namespace."""
        if prune:
            live = [ret_expr] if ret_items is None else list(ret_items)
            body_lines = prune_dead_vars(self.lines, live, preamble=preamble)
        else:
            body_lines = [*preamble, *self.lines]
        body = [f'def {fn_name}({", ".join(params)}):', *body_lines, f'    return {ret_expr}']
        ns = dict(self.consts)
        exec(compile('\n'.join(body), filename, 'exec'), ns)
        fn = ns[fn_name]
        fn._fused_counts = dict(self.fused_counts)
        return fn
