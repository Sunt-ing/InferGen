"""History kernel AST/FX node codegen compiler."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import RESHAPE_OPERATORS, pure_pointwise
from infergen.compiler.capture.normalize import affine_index
from infergen.compiler.region import (
    AXIS_SOFTMAX,
    FiniteDomainError,
    MATRIX,
    PERMUTE,
    POINTWISE,
    RANGE,
    _SYM_SELF,
    _compile_shape_spec,
    range_arguments,
)
from infergen.compiler.analysis.stream_rules import FUSED_MATRIX
from infergen.compiler.history.analysis import (
    EXCLUSION_RESHAPE,
    _AND_2,
    _COPY_ALIAS,
    _DTYPE_CAST,
    _tval,
    _uniform,
)
from infergen.compiler.history.codegen_derived import DerivedKVMatcher
from infergen.compiler.history.codegen_sdpa import SDPAEmitter
from infergen.compiler.history.codegen_window import WindowKernelBuilder
from infergen.compiler.history.synthesize import (
    _KernelAbort,
    _box_shape_str,
    _broadcast_dims,
    _lin_add,
    _lin_code,
    _lin_scale,
    _lin_sub,
    _req,
)


class _HistoryKernelCompiler:
    """Composed history contraction compiler delegating derived-KV, SDPA, and window codegen."""

    def __init__(self, program: Any, *, static_window: int | None = None, lag_mode: bool = False, batched_dim0: bool = False) -> None:
        self.program, self.region = program, program.region
        self.static_window, self.lag_mode, self.batched_dim0 = static_window, lag_mode, batched_dim0
        self._tail_stop = None
        self.frontier_index = {n: i for i, n in enumerate(program.frontier)}
        self.frontier_axes = dict(zip(program.frontier, program.frontier_axes))
        self.frontier_newest = {n: (program.demand.get(n) == ('newest', 1)) for n in program.frontier}
        self.node_shapes, self.lines, self.memo, self.counter = {}, [], {}, 0
        self.false_at_b1, self.paged_spec, self.static_sdpa_spec = set(), [], []
        self.used_frontiers, self.used_lag = set(), set()
        self.consts = {'torch': torch, 'F': torch.nn.functional,
                       'FiniteDomainError': FiniteDomainError, 'inf': math.inf, 'nan': math.nan}
        self.derived = DerivedKVMatcher(self)
        self.sdpa = SDPAEmitter(self)
        self.window = WindowKernelBuilder(self)

    def build(self):
        return self.window.build()

    def reset_codegen(self) -> None:
        self.lines.clear()
        self.memo.clear()
        self.false_at_b1.clear()
        self.used_frontiers.clear()
        self.used_lag.clear()
        self.paged_spec.clear()
        self.static_sdpa_spec.clear()

    def fresh(self) -> str:
        v = f'v{self.counter}'
        self.counter += 1
        return v

    def apply_lead_dim(self, var: str, squeeze: bool, unsqueeze: bool) -> str:
        if squeeze:
            return self.emit(f'{var}.squeeze(0)')
        return self.emit(f'{var}.unsqueeze(0)') if unsqueeze else var

    def exec_fn(self, body: list[str], fn_name: str, filename: str, extra_consts: dict[str, Any] | None = None) -> Any:
        ns = dict(self.consts) if not extra_consts else {**self.consts, **extra_consts}
        exec(compile('\n'.join(body), filename, 'exec'), ns)
        return ns[fn_name]

    def emit(self, expr: str) -> str:
        v = self.fresh()
        self.lines.append(f'    {v} = {expr}')
        return v

    def add_const(self, val: Any) -> str:
        name = f'c{len(self.consts)}'
        self.consts[name] = val
        return name

    def op_const(self, name: str, node: Node) -> str:
        if self.batched_dim0 and not node.kwargs and name in ('aten.matmul.default', 'aten.bmm.default', 'aten.mm.default'):
            return self.add_const(torch.matmul)
        direct = None if node.kwargs else {'aten.matmul.default': torch.matmul,
                                           'aten.bmm.default': torch.bmm, 'aten.mm.default': torch.mm}.get(name)
        return self.add_const(node.target if direct is None else direct)

    def _align_b0(self, var: str, src_rank: int, dst_rank: int) -> str:
        if not self.batched_dim0 or src_rank >= dst_rank or src_rank == 0:
            return var
        return self.emit(f'{var}[:, {", ".join(["None"] * (dst_rank - src_rank))}, ...]')

    def _bshape_str(self, box) -> str:
        s = _box_shape_str(box)
        if not self.batched_dim0:
            return s
        return '(_B,)' if s == '()' else f'(_B, {s[1:]}'

    def sym_shape(self, node: Node):
        if node in self.node_shapes:
            return self.node_shapes[node]
        val = _tval(node)
        _req(val is not None)
        kind, spec = _compile_shape_spec(val.shape, self.region.symbol)
        _req(kind != 'meta')
        dims = []
        for d in spec:
            _req(type(d) in (int, tuple) or d is _SYM_SELF)
            dims.append((0, 0, d) if type(d) is int else ((1, 0, 0) if d is _SYM_SELF else (d[0], 0, d[1])))
        self.node_shapes[node] = res = tuple(dims)
        return res

    def full_box(self, node: Node):
        return tuple(((0, 0, 0), d) for d in self.sym_shape(node))

    def broadcast_box(self, node: Node, box):
        return _broadcast_dims(self.sym_shape(node), box)

    def slice_expr(self, var: str, box, origin_box, *, unbatched: bool = False) -> str:
        if box == origin_box:
            return var
        parts = [':' if (lo, hi) == (olo, ohi) else f'{_lin_code(_lin_sub(lo, olo))}:{_lin_code(_lin_sub(hi, olo))}'
                 for (lo, hi), (olo, ohi) in zip(box, origin_box)]
        if self.batched_dim0 and not unbatched:
            parts.insert(0, ':')
        return f'{var}[{", ".join(parts)}]'

    def emit_scalar(self, arg: Any) -> str:
        if isinstance(arg, Node):
            val = arg.meta.get('val')
            if isinstance(val, torch.SymInt):
                expr = val.node.expr
                if expr == self.region.symbol:
                    return 'kept'
                _req(not expr.free_symbols)
                return str(int(expr))
            _req(isinstance(val, (int, float, bool)))
            return repr(val)
        if isinstance(arg, (int, float, bool, type(None), str)):
            return repr(arg)
        if isinstance(arg, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
            return self.add_const(arg)
        _req(isinstance(arg, (tuple, list)))
        inner = ', '.join(self.emit_scalar(x) for x in arg)
        return (f'({inner},)' if len(arg) == 1 else f'({inner})') if isinstance(arg, tuple) else f'[{inner}]'

    def _emit_op(self, name: str, node: Node, head_args: list[str], tail_args=()) -> str:
        rest = [self.emit_scalar(x) for x in tail_args]
        kw_s = [f'{k}={self.emit_scalar(val)}' for k, val in node.kwargs.items()]
        return self.emit(f'{self.op_const(name, node)}({", ".join([*head_args, *rest, *kw_s])})')

    def compile_node(self, node: Node, box) -> str:
        key = (node, box)
        if key not in self.memo:
            v = self._compile_node_inner(node, box)
            if node in self.program.reconstructed_frontiers and node not in self.frontier_index:
                v = self.emit(f'{v}.contiguous()')
            self.memo[key] = v
        return self.memo[key]

    def _compile_reshape_op(self, node: Node, box, sh) -> str:
        csh, src_box, i, j = self.sym_shape(node.args[0]), [], 0, 0
        while i < len(csh) or j < len(box):
            if i < len(csh) and j < len(box) and csh[i] == sh[j]:
                src_box.append(box[j])
                i, j = i + 1, j + 1
            elif i < len(csh) and j < len(box) and csh[i][0] > 0 and csh[i][1:] == (0, 0) and sh[j][0] > 0 and sh[j][1:] == (0, 0):
                ac, ao, bj, i_s, j_s = csh[i][0], sh[j][0], box[j], i + 1, j + 1
                pi, pj = ac, ao
                while pi != pj:
                    if pi < pj and i_s < len(csh):
                        _req(csh[i_s][:2] == (0, 0))
                        pi, i_s = pi * csh[i_s][2], i_s + 1
                    elif j_s < len(box):
                        _req(sh[j_s][:2] == (0, 0) and box[j_s] == ((0, 0, 0), sh[j_s]))
                        pj, j_s = pj * sh[j_s][2], j_s + 1
                    else:
                        raise _KernelAbort()
                if ac >= ao and ac % ao == 0:
                    r = ac // ao
                    src_box.append((_lin_scale(bj[0], r), _lin_scale(bj[1], r)))
                elif ao > ac and ao % ac == 0:
                    r, (lo, hi) = ao // ac, bj
                    _req(all(v % r == 0 for v in (*lo, *hi)))
                    src_box.append(((lo[0] // r, lo[1] // r, lo[2] // r), (hi[0] // r, hi[1] // r, hi[2] // r)))
                else:
                    raise _KernelAbort()
                src_box.extend(((0, 0, 0), csh[k]) for k in range(i + 1, i_s))
                i, j = i_s, j_s
            elif i < len(csh) and csh[i] == (0, 0, 1) and (j == len(box) or sh[j] != (0, 0, 1)):
                src_box.append(((0, 0, 0), (0, 0, 1)))
                i += 1
            elif j < len(box) and sh[j] == (0, 0, 1) and box[j] == ((0, 0, 0), (0, 0, 1)) and (i == len(csh) or csh[i] != (0, 0, 1)):
                j += 1
            else:
                _req(i < len(csh) and j < len(box))
                pi, pj, i0 = 1, 1, i
                while True:
                    if pi <= pj and i < len(csh):
                        _req(csh[i][:2] == (0, 0))
                        pi, i = pi * csh[i][2], i + 1
                    elif j < len(box):
                        _req(sh[j][:2] == (0, 0) and box[j] == ((0, 0, 0), sh[j]))
                        pj, j = pj * sh[j][2], j + 1
                    else:
                        raise _KernelAbort()
                    if pi == pj:
                        break
                src_box.extend(((0, 0, 0), csh[k]) for k in range(i0, i))
        _req(i == len(csh) and j == len(box))
        return self.emit(f'{self.compile_node(node.args[0], tuple(src_box))}.reshape({self._bshape_str(box)})')

    def _compile_cat_op(self, node: Node, box, sh) -> str:
        tensors, dim = node.args[0], (int(node.args[1]) if len(node.args) > 1 else 0) % len(box)
        if (self.static_window is not None or self.lag_mode) and (lag := self.derived.match_shift1_cat(node, dim)) is not None:
            f_node, f_idx, f_ax, sl_tail = lag
            if box[dim] == ((0, 0, 0), sh[dim]):
                self.used_lag.add(f_idx)
                v_lag = f'fl{f_idx}' if self.lag_mode else self.emit(f'f{f_idx}.index_select({f_ax}, _k_idx_lag)')
                origin = tuple(((0, 0, 0), d) for d in self.sym_shape(f_node))
                lag_box = list(origin)
                for d_i, (lo_c, hi_c) in sl_tail.items():
                    lag_box[d_i] = ((0, 0, lo_c), (0, 0, hi_c))
                for d_i in range(len(box)):
                    if d_i != dim and d_i not in sl_tail:
                        lag_box[d_i] = box[d_i]
                expr = self.slice_expr(v_lag, tuple(lag_box), origin)
                return v_lag if expr == v_lag else self.emit(expr)
        t_shapes = [self.sym_shape(t) for t in tensors]
        if box[dim] == ((0, 0, 0), sh[dim]):
            if sh[dim][:2] != (0, 0):
                _req(self.program.band is None)
            parts = [self.compile_node(t, box[:dim] + (((0, 0, 0), tsh[dim]),) + box[dim + 1:]) for t, tsh in zip(tensors, t_shapes)]
            edim = dim + 1 if self.batched_dim0 else dim
            return self.emit(f'torch.cat(({", ".join(parts)},), {edim})' if len(parts) == 1 else f'torch.cat(({", ".join(parts)}), {edim})')
        if sh[dim][:2] == (0, 0) and box[dim][0][:2] == (0, 0) and box[dim][1][:2] == (0, 0) and all(tsh[dim][:2] == (0, 0) for tsh in t_shapes):
            lo, hi, off, parts = box[dim][0][2], box[dim][1][2], 0, []
            for t, tsh in zip(tensors, t_shapes):
                sz = tsh[dim][2]
                s0, s1 = max(lo, off) - off, min(hi, off + sz) - off
                if s1 > s0:
                    parts.append(self.compile_node(t, box[:dim] + (((0, 0, s0), (0, 0, s1)),) + box[dim + 1:]))
                off += sz
            _req(bool(parts))
            edim = dim + 1 if self.batched_dim0 else dim
            return parts[0] if len(parts) == 1 else self.emit(f'torch.cat(({", ".join(parts)}), {edim})')
        raise _KernelAbort()

    def _compile_pointwise_op(self, node: Node, name: str, box, sh) -> str:
        args, kwargs = node.args, node.kwargs

        def _res(x):
            if _tval(x) is None:
                return self.emit_scalar(x)
            return self._align_b0(self.compile_node(x, self.broadcast_box(x, box)), len(self.sym_shape(x)), len(box))

        if name in _AND_2 and len(args) == 2 and not kwargs:
            other = args[1] if self._is_const_true_any(args[0]) else (args[0] if self._is_const_true_any(args[1]) else None)
            if (oval := _tval(other)) is not None and oval.dtype == node.meta['val'].dtype:
                vo = _res(other)
                return self.emit(f'{vo}.expand({self._bshape_str(box)})') if self.sym_shape(other) != sh else vo

        def _bmask_expr(mvar):
            if not self.batched_dim0:
                return mvar
            ones = ', '.join(['1'] * max(0, len(box) - 1))
            return f'{mvar}.view(_B, {ones}, {self.static_window})' if ones else mvar

        if name == 'aten.masked_fill.Scalar' and len(args) == 3 and not kwargs:
            vx = _res(args[0])
            saved_len = len(self.lines)
            vm = _res(args[1])
            fill_s, op_c = self.emit_scalar(args[2]), self.op_const(name, node)
            if self.static_window is not None:
                fval = args[2]
                if (fval == -math.inf or (type(fval) in (int, float) and fval < -1e4)) and len(box) >= 2 and box[-1] == ((0, 0, 0), (1, 0, 0)):
                    vm = self.emit(f'({vm} | {_bmask_expr("_k_invalid")})')
            if vm in self.false_at_b1 and len(self.lines) > saved_len:
                mask_lines = self.lines[saved_len:]
                del self.lines[saved_len:]
                v = self.fresh()
                self.lines.extend(['    if block == 1:', f'        {v} = {vx}', '    else:',
                                   *('    ' + ml for ml in mask_lines), f'        {v} = {op_c}({vx}, {vm}, {fill_s})'])
                return v
            return self.emit(f'{op_c}({vx}, {vm}, {fill_s})')

        if self.static_window is not None and name in ('aten.where.self', 'aten.where.ScalarOther', 'aten.where.ScalarSelf') and len(args) == 3 and not kwargs:
            if len(box) >= 2 and box[-1] == ((0, 0, 0), (1, 0, 0)):
                c_other = self._const_fill_any(args[2]) if name == 'aten.where.self' else (args[2] if name == 'aten.where.ScalarOther' else None)
                c_self = self._const_fill_any(args[1]) if name == 'aten.where.self' else (args[1] if name == 'aten.where.ScalarSelf' else None)
                mask_op = None
                if c_other is not None and (c_other == -math.inf or (type(c_other) in (int, float) and c_other < -1e4)):
                    mask_op = ('&', '_k_valid')
                elif c_self is not None and (c_self == -math.inf or (type(c_self) in (int, float) and c_self < -1e4)):
                    mask_op = ('|', '_k_invalid')
                if mask_op is not None:
                    v0 = self.emit(f'({_res(args[0])} {mask_op[0]} {_bmask_expr(mask_op[1])})')
                    return self.emit(f'{self.op_const(name, node)}({v0}, {_res(args[1])}, {_res(args[2])})')

        return self.emit(f'{self.op_const(name, node)}({", ".join([*(_res(a) for a in args), *(f"{k}={_res(v)}" for k, v in kwargs.items())])})')

    def _compile_permute_op(self, name: str, args, box) -> str:
        rank = len(box)
        if name == 'aten.transpose.int':
            perm = list(range(rank))
            a, b = int(args[1]) % rank, int(args[2]) % rank
            perm[a], perm[b] = perm[b], perm[a]
            perm = tuple(perm)
        elif name == 'aten.permute.default':
            perm = tuple(int(d) % rank for d in args[1])
        elif name in ('aten.t.default', 'aten.numpy_T.default'):
            perm = tuple(reversed(range(rank)))
        else:
            raise _KernelAbort()
        inv = {j: box[i] for i, j in enumerate(perm)}
        ep = (0, *(p + 1 for p in perm)) if self.batched_dim0 else perm
        return self.emit(f'{self.compile_node(args[0], tuple(inv[i] for i in range(rank)))}.permute({ep!r})')

    def _compile_squeeze_op(self, name: str, args, box) -> str:
        csh = self.sym_shape(args[0])
        dropped = {int(a) % len(csh) for a in (args[1] if isinstance(args[1], (list, tuple)) else (args[1],))}
        src_box = []
        pos = 0
        for axis, size in enumerate(csh):
            if axis in dropped and size == (0, 0, 1):
                src_box.append(((0, 0, 0), (0, 0, 1)))
            else:
                src_box.append(box[pos])
                pos += 1
        _req(pos == len(box))
        arg_s = (repr(tuple(d + 1 for d in sorted(dropped))) if self.batched_dim0
                 else (repr(int(args[1])) if name == 'aten.squeeze.dim' else repr(tuple(int(a) for a in args[1]))))
        return self.emit(f'{self.compile_node(args[0], tuple(src_box))}.squeeze({arg_s})')

    def _compile_sum_amax_op(self, node: Node, name: str, args, kwargs, box) -> str:
        csh = self.sym_shape(args[0])
        dims_arg = args[1] if len(args) > 1 else kwargs.get('dim', [])
        dims = {int(a) % len(csh) for a in (dims_arg if isinstance(dims_arg, (list, tuple)) else (dims_arg,))}
        keepdim = bool(args[2]) if len(args) > 2 else bool(kwargs.get('keepdim', False))
        src_box = []
        cur = 0
        for idx, size in enumerate(csh):
            src_box.append(((0, 0, 0), size) if idx in dims else box[cur])
            cur += int(keepdim) if idx in dims else 1
        if self.batched_dim0:
            if node.kwargs:
                raise _KernelAbort()
            return self._emit_op(name, node, [self.compile_node(args[0], tuple(src_box))], ([d + 1 for d in sorted(dims)], *args[2:]))
        return self._emit_op(name, node, [self.compile_node(args[0], tuple(src_box))], args[1:])

    def _compile_slice_op(self, node: Node, args, kwargs, box) -> str:
        if self._is_identity_slice(node):
            return self.compile_node(args[0], box)
        _req(not kwargs and len(args) >= 4 and type(args[1]) is int and (len(args) < 5 or args[4] in (None, 1)))
        csh = self.sym_shape(args[0])
        start_raw = args[2]
        dim = int(args[1]) % len(csh)
        if start_raw is None:
            st = (0, 0, 0)
        elif type(start_raw) is int:
            if start_raw >= 0:
                st = (0, 0, min(start_raw, csh[dim][2]) if csh[dim][:2] == (0, 0) else start_raw)
            elif csh[dim][:2] == (0, 0):
                st = (0, 0, max(0, csh[dim][2] + start_raw))
            else:
                _req(self.program.band is None)
                st = _lin_add(csh[dim], (0, 0, start_raw))
        else:
            raise _KernelAbort()
        if csh[dim][:2] != (0, 0):
            _req(self.program.band is None)
        src_iv = (_lin_add(st, box[dim][0]), _lin_add(st, box[dim][1]))
        return self.compile_node(args[0], box[:dim] + (src_iv,) + box[dim + 1:])

    def _compile_structural_op(self, node: Node, name: str, box, sh) -> str | None:
        args = node.args
        kwargs = node.kwargs
        if name in PERMUTE:
            return self._compile_permute_op(name, args, box)
        if name == 'aten.unsqueeze.default':
            axis = int(args[1]) % len(box)
            return self.emit(f'{self.compile_node(args[0], box[:axis] + box[axis + 1:])}.unsqueeze({axis + 1 if self.batched_dim0 else axis})')
        if name in ('aten.squeeze.dim', 'aten.squeeze.dims'):
            return self._compile_squeeze_op(name, args, box)
        if name == 'aten.expand.default':
            src_v = self._align_b0(self.compile_node(args[0], self.broadcast_box(args[0], box)), len(self.sym_shape(args[0])), len(box))
            return self.emit(f'{src_v}.expand({self._bshape_str(box)})')
        if name in RESHAPE_OPERATORS:
            return self._compile_reshape_op(node, box, sh)
        if name == 'aten.type_as.default':
            return self.emit(f'{self.compile_node(args[0], box)}.to({self.add_const(args[1].meta["val"].dtype)})')
        if name in ('aten.sum.dim_IntList', 'aten.amax.default'):
            return self._compile_sum_amax_op(node, name, args, kwargs, box)
        if name == 'aten.select.int' and not kwargs and len(args) == 3 and type(args[1]) is int and type(args[2]) is int:
            csh = self.sym_shape(args[0])
            dim = int(args[1]) % len(csh)
            _req(csh[dim][:2] == (0, 0))
            idx = int(args[2]) % csh[dim][2]
            return self.emit(f'{self.compile_node(args[0], box[:dim] + (((0, 0, idx), (0, 0, idx + 1)),) + box[dim:])}.select({dim + 1 if self.batched_dim0 else dim}, 0)')
        if name == 'aten.slice.Tensor':
            return self._compile_slice_op(node, args, kwargs, box)
        return None

    def _compile_frontier_or_param(self, node: Node, box) -> str | None:
        if node in self.frontier_index:
            idx = self.frontier_index[node]
            axis = self.frontier_axes[node]
            sh = self.sym_shape(node)
            self.used_frontiers.add(idx)
            if self.frontier_newest[node]:
                _req(box[axis] == ((1, -1, 0), (1, 0, 0)))
                origin = tuple((((1, -1, 0), (1, 0, 0)) if i == axis else ((0, 0, 0), d)) for i, d in enumerate(sh))
                var_nm = f'f{idx}'
            else:
                origin = tuple(((0, 0, 0), d) for d in sh)
                var_nm = f'_fw_{idx}' if self.static_window is not None else f'f{idx}'
            expr = self.slice_expr(var_nm, box, origin)
            return expr if expr == var_nm else self.emit(expr)
        if node.op == 'placeholder':
            _req(node.name in self.region.parameters)
            p = self.add_const(self.region.parameters[node.name])
            expr = self.slice_expr(p, box, self.full_box(node), unbatched=True)
            v = p if expr == p else self.emit(expr)
            return self.emit(f'{v}.unsqueeze(0).expand(_B, *({v}.shape))') if (self.batched_dim0 and len(box) > 0) else v
        return None

    def _compile_tri_op(self, name: str, args, kwargs, box) -> str:
        val_var = self.compile_node(args[0], box)
        diag = args[1] if len(args) > 1 else kwargs.get('diagonal', 0)
        _req(type(diag) is int)
        (r0, r1), (c0, c1) = box[-2], box[-1]
        cmp = '<=' if name == 'aten.tril.default' else '>='
        d_str = f' + {diag}' if diag > 0 else (f' - {-diag}' if diag < 0 else '')
        v = self.emit(
            f'torch.where(torch.arange({_lin_code(c0)}, {_lin_code(c1)}, device={val_var}.device)[None, :] {cmp} '
            f'torch.arange({_lin_code(r0)}, {_lin_code(r1)}, device={val_var}.device)[:, None]{d_str}, '
            f'{val_var}, torch.zeros((), dtype={val_var}.dtype, device={val_var}.device))')
        if name == 'aten.triu.default' and diag >= 1 and (r0, r1) == ((1, -1, 0), (1, 0, 0)) and (c0, c1) == ((0, 0, 0), (1, 0, 0)):
            self.false_at_b1.add(v)
        return v

    def _compile_range_op(self, node: Node, box) -> str:
        start, _, step = range_arguments(node)
        s_val = start.meta['val'] if isinstance(start, Node) else start
        st_val = step.meta['val'] if isinstance(step, Node) else step
        _req(type(s_val) in (int, float) and type(st_val) in (int, float))
        (lo, hi) = box[0]
        dtype_c = self.add_const(node.meta['val'].dtype)
        if type(s_val) is int and type(st_val) is int:
            v = self.emit(f'torch.arange({_lin_code(_lin_add((0, 0, s_val), _lin_scale(lo, st_val)))}, {_lin_code(_lin_add((0, 0, s_val), _lin_scale(hi, st_val)))}, {st_val}, dtype={dtype_c}, device=_dev)')
        else:
            v = self.emit(f'torch.arange({s_val!r} + ({_lin_code(lo)}) * {st_val!r}, {s_val!r} + ({_lin_code(hi)}) * {st_val!r}, {st_val!r}, dtype={dtype_c}, device=_dev)')
        return self.emit(f'{v}.unsqueeze(0).expand(_B, -1)') if self.batched_dim0 else v

    def _compile_matrix_op(self, node: Node, name: str, args, box) -> str:
        if self.batched_dim0 and name in FUSED_MATRIX:
            raise _KernelAbort()
        a, b = args[1:3] if name in FUSED_MATRIX else args[:2]
        sa = self.sym_shape(a)
        sb = self.sym_shape(b)
        _req(len(sa) >= 2 and len(sb) >= 2)
        va = self._align_b0(self.compile_node(a, _broadcast_dims(sa[:-2], box[:-2]) + (box[-2], ((0, 0, 0), sa[-1]))), len(sa), len(box))
        vb = self._align_b0(self.compile_node(b, _broadcast_dims(sb[:-2], box[:-2]) + (((0, 0, 0), sb[-2]), box[-1])), len(sb), len(box))
        head = [self.compile_node(args[0], self.broadcast_box(args[0], box)), va, vb] if name in FUSED_MATRIX else [va, vb]
        return self._emit_op(name, node, head)

    def _compile_index_tensor_op(self, node: Node, args, box) -> str | None:
        if self.batched_dim0:
            raise _KernelAbort()
        base, indices = args
        if (cf := self._const_fill_any(base)) is not None:
            return self.emit(f'torch.full({_box_shape_str(box)}, {self.emit_scalar(cf)}, dtype={self.add_const(node.meta["val"].dtype)}, device=_dev)')
        if isinstance(indices, (list, tuple)) and indices and all(isinstance(idx, Node) for idx in indices):
            base_sh = self.sym_shape(base)
            n_idx = len(indices)
            b_rank = len(box) - (len(base_sh) - n_idx)
            if n_idx <= len(base_sh) and b_rank >= 1 and all(len(self.sym_shape(idx)) <= b_rank for idx in indices):
                v_base = self.compile_node(base, tuple(((0, 0, 0), base_sh[i]) for i in range(n_idx)) + box[b_rank:])
                v_idxs = [self.compile_node(idx, self.broadcast_box(idx, box[:b_rank])) for idx in indices]
                return self.emit(f'{v_base}[{", ".join(v_idxs)}]')
        return None

    def _compile_node_inner(self, node: Node, box) -> str:
        if self._tail_stop is node:
            raise _KernelAbort()
        if (leaf := self._compile_frontier_or_param(node, box)) is not None:
            return leaf
        _req(node.op == 'call_function')
        name = self.region.op_name(node)
        args = node.args
        kwargs = node.kwargs
        sh = self.sym_shape(node)
        if name in ('aten.tril.default', 'aten.triu.default'):
            return self._compile_tri_op(name, args, kwargs, box)
        if name == 'aten.scalar_tensor.default' and args:
            return self.emit(f'torch.tensor({self.emit_scalar(args[0])}, dtype={self.add_const(node.meta["val"].dtype)}, device=_dev)')
        if name in ('aten.ones.default', 'aten.zeros.default', 'aten.full.default',
                    'aten.ones_like.default', 'aten.zeros_like.default', 'aten.full_like.default'):
            shape_str = self._bshape_str(box)
            dtype_c = self.add_const(node.meta['val'].dtype)
            fn = f'full({shape_str}, {self.emit_scalar(args[1])}' if name in ('aten.full.default', 'aten.full_like.default') else f'{"ones" if name.startswith("aten.ones") else "zeros"}({shape_str}'
            return self.emit(f'torch.{fn}, dtype={dtype_c}, device=_dev)')
        if name in RANGE:
            return self._compile_range_op(node, box)
        if name in MATRIX or name in FUSED_MATRIX:
            return self._compile_matrix_op(node, name, args, box)
        if name in AXIS_SOFTMAX:
            csh = self.sym_shape(args[0])
            dim = int(args[1]) % len(csh)
            src_box = tuple(((0, 0, 0), csh[i]) if i == dim else box[i] for i in range(len(csh)))
            v = self._emit_op(name, node, [self.compile_node(args[0], src_box)], (dim + 1, *args[2:]) if self.batched_dim0 else args[1:])
            return self.emit(self.slice_expr(v, box, src_box)) if box[dim] != ((0, 0, 0), csh[dim]) else v
        if (s_res := self._compile_structural_op(node, name, box, sh)) is not None:
            return s_res
        if name == 'aten.cat.default' and not kwargs and args and isinstance(args[0], (list, tuple)) and args[0]:
            return self._compile_cat_op(node, box, sh)
        if name == 'aten.cumsum.default' and len(args) >= 2 and not kwargs and type(args[1]) is int:
            dim = args[1] % len(sh)
            if box[dim] == ((0, 0, 0), sh[dim]):
                return self.emit(f'torch.cumsum({self.compile_node(args[0], box)}, {dim + 1 if self.batched_dim0 else dim})')
        if name == 'aten.index.Tensor' and len(args) == 2 and not kwargs:
            if (idx_res := self._compile_index_tensor_op(node, args, box)) is not None:
                return idx_res
        if name in POINTWISE or pure_pointwise(node):
            return self._compile_pointwise_op(node, name, box, sh)
        raise _KernelAbort()

    def _is_identity_slice(self, n: Any) -> bool:
        if (not isinstance(n, Node) or n.op != 'call_function' or self.region.op_name(n) != 'aten.slice.Tensor'
                or len(n.args) < 2 or n.kwargs or (n.args[2] if len(n.args) >= 3 else None) not in (0, None)
                or (n.args[4] if len(n.args) >= 5 else 1) not in (1, None)):
            return False
        try:
            return self.sym_shape(n) == self.sym_shape(n.args[0])
        except _KernelAbort:
            return False

    def _const_fill_any(self, n: Any):
        if type(n) in (int, float, bool):
            return n
        unwrap = (*_COPY_ALIAS, *_DTYPE_CAST, *EXCLUSION_RESHAPE, 'aten.unsqueeze.default',
                  'aten.squeeze.dim', 'aten.squeeze.dims', 'aten.expand.default', 'aten.index.Tensor')
        while isinstance(n, Node) and n.op == 'call_function':
            nm = self.region.op_name(n)
            if nm in unwrap or (nm == 'aten.slice.Tensor' and self._is_identity_slice(n)):
                n = n.args[0]
            elif nm in ('aten.full.default', 'aten.full_like.default') and len(n.args) >= 2 and type(n.args[1]) in (int, float, bool):
                return n.args[1]
            elif nm == 'aten.scalar_tensor.default' and n.args and type(n.args[0]) in (int, float, bool):
                return n.args[0]
            elif nm in ('aten.zeros.default', 'aten.ones.default', 'aten.zeros_like.default', 'aten.ones_like.default'):
                return int(nm.startswith('aten.ones'))
            elif nm in ('aten.add.Tensor', 'aten.add.Scalar', 'aten.sub.Tensor', 'aten.sub.Scalar',
                        'aten.mul.Tensor', 'aten.mul.Scalar') and len(n.args) == 2 and not n.kwargs:
                c0, c1 = self._const_fill_any(n.args[0]), self._const_fill_any(n.args[1])
                if type(c0) in (int, float, bool) and type(c1) in (int, float, bool):
                    return (c0 + c1) if nm.startswith('aten.add.') else ((c0 - c1) if nm.startswith('aten.sub.') else c0 * c1)
                return None
            else:
                return _uniform(n, {})
        if isinstance(n, Node) and n.op == 'placeholder' and n.name in self.region.parameters:
            t = self.region.parameters[n.name]
            return t.item() if isinstance(t, torch.Tensor) and t.numel() == 1 else None
        return None

    def _is_const_true_any(self, n: Any) -> bool:
        cf, val = self._const_fill_any(n), _tval(n)
        if (cf is True or cf == 1) and val is not None and val.dtype == torch.bool:
            return True
        if not (isinstance(n, Node) and n.op == 'call_function'):
            return False
        nm = self.region.op_name(n)
        if nm in (*_COPY_ALIAS, 'aten.unsqueeze.default', 'aten.expand.default') or (nm == 'aten.slice.Tensor' and self._is_identity_slice(n)):
            return self._is_const_true_any(n.args[0])
        if nm in _DTYPE_CAST:
            return val is not None and val.dtype == torch.bool and self._is_const_true_any(n.args[0])
        if nm == 'aten.eq.Tensor' and len(n.args) == 2:
            c0, c1 = self._const_fill_any(n.args[0]), self._const_fill_any(n.args[1])
            return c0 is not None and c0 == c1
        return nm in _AND_2 and len(n.args) == 2 and self._is_const_true_any(n.args[0]) and self._is_const_true_any(n.args[1])

    def _axis_arange_vec(self, n: Any):
        sym_t, sh = (self.program.subpositions, 0, 0), self.sym_shape(n)
        if len(sh) < 2 or sh[-2:] not in ((sym_t, (0, 0, 1)), ((0, 0, 1), sym_t)) or any(d[0] != 0 for d in sh[:-2]):
            return None
        is_q = sh[-2] == sym_t
        cur, cur_axis = n, len(sh) - (2 if is_q else 1)
        while isinstance(cur, Node) and cur.op == 'call_function':
            nm = self.region.op_name(cur)
            if nm in _COPY_ALIAS or (nm == 'aten.slice.Tensor' and self._is_identity_slice(cur)):
                cur = cur.args[0]
            elif nm in ('aten.add.Tensor', 'aten.add.Scalar', 'aten.sub.Scalar') and len(cur.args) == 2 and not cur.kwargs:
                a0, a1 = cur.args
                if isinstance(a0, Node) and a1 == 0:
                    cur = a0
                elif nm.startswith('aten.add') and isinstance(a1, Node) and a0 == 0:
                    cur = a1
                else:
                    return None
            elif nm == 'aten.unsqueeze.default' and len(cur.args) >= 2:
                uax = int(cur.args[1]) % len(self.sym_shape(cur))
                if uax == cur_axis:
                    return None
                cur_axis, cur = cur_axis - int(uax < cur_axis), cur.args[0]
            elif nm == 'aten.expand.default':
                psh = self.sym_shape(cur.args[0])
                pad = len(self.sym_shape(cur)) - len(psh)
                if cur_axis < pad or psh[cur_axis - pad] != sym_t:
                    return None
                cur_axis, cur = cur_axis - pad, cur.args[0]
            elif nm in RANGE:
                if cur_axis != 0 or len(self.sym_shape(cur)) != 1:
                    return None
                s0, _, st = range_arguments(cur)
                s_val = s0.meta['val'] if isinstance(s0, Node) else s0
                st_val = st.meta['val'] if isinstance(st, Node) else st
                return ((1, 0, 0) if is_q else (0, 1, 0)) if s_val == 0 and st_val == 1 else None
            else:
                return None
        return None

    def _pos_linear(self, n: Any):
        if type(n) is int:
            return (0, 0, n)
        while isinstance(n, Node) and n.op == 'call_function':
            val = _tval(n)
            if val is None or val.dtype == torch.bool or val.is_floating_point() or val.is_complex():
                return None
            if type(cf := self._const_fill_any(n)) is int:
                return (0, 0, cf)
            if (vec := self._axis_arange_vec(n)) is not None:
                return vec
            if (ai := affine_index(n, self.region.input_meta.shape[0])) is not None:
                sh = self.sym_shape(n)
                sym_t = (self.program.subpositions, 0, 0)
                if (len(sh) >= 2 and len(ai.coefficients) == len(sh) and all(c == 0 for c in ai.coefficients[:-2])
                        and (ai.coefficients[-2] == 0 or sh[-2] == sym_t)
                        and (ai.coefficients[-1] == 0 or sh[-1] == sym_t)):
                    return (ai.coefficients[-2], ai.coefficients[-1], ai.offset)
            nm, sh = self.region.op_name(n), self.sym_shape(n)
            if nm in _COPY_ALIAS or (nm == 'aten.slice.Tensor' and self._is_identity_slice(n)):
                n = n.args[0]
            elif nm == 'aten.unsqueeze.default' and len(n.args) >= 2 and len(sh) >= 3 and int(n.args[1]) % len(sh) < len(sh) - 2:
                n = n.args[0]
            elif nm == 'aten.expand.default' and len(sh) >= 2:
                psh, res = self.sym_shape(n.args[0]), self._pos_linear(n.args[0])
                if res is None or len(psh) < 2:
                    return None
                return res if ((psh[-2] == sh[-2] or (psh[-2] == (0, 0, 1) and res[0] == 0))
                               and (psh[-1] == sh[-1] or (psh[-1] == (0, 0, 1) and res[1] == 0))) else None
            elif nm == 'aten.neg.default' and len(n.args) == 1 and not n.kwargs:
                res = self._pos_linear(n.args[0])
                return None if res is None else (-res[0], -res[1], -res[2])
            elif nm in ('aten.add.Tensor', 'aten.add.Scalar', 'aten.sub.Tensor', 'aten.sub.Scalar') and len(n.args) == 2:
                alpha = n.kwargs.get('alpha', 1)
                pa, pb = (self._pos_linear(n.args[0]), self._pos_linear(n.args[1])) if type(alpha) is int else (None, None)
                if pa is None or pb is None:
                    return None
                s = -alpha if nm.startswith('aten.sub.') else alpha
                return (pa[0] + s * pb[0], pa[1] + s * pb[1], pa[2] + s * pb[2])
            else:
                return None
        if isinstance(n, Node) and (val := _tval(n)) is not None and not (val.dtype == torch.bool or val.is_floating_point() or val.is_complex()):
            if type(cf := self._const_fill_any(n)) is int:
                return (0, 0, cf)
            return self._axis_arange_vec(n)
        return None

    def _unit_step_time_vec(self, node: Any, step_lit: Any) -> bool:
        """Prove a 1D/broadcasted tensor equals offset + step_lit * t along its last axis."""
        if not isinstance(node, Node) or type(step_lit) is not int:
            return False
        time, cur = self.region.input_meta.shape[0], node
        for _ in range(16):
            if not isinstance(cur, Node) or (val := _tval(cur)) is None or val.ndim < 1 or val.shape[-1] != time:
                return False
            if (ai := affine_index(cur, time)) is not None:
                return len(ai.coefficients) == val.ndim and ai.coefficients[-1] == step_lit and all(c == 0 for c in ai.coefficients[:-1])
            if cur.op != 'call_function' or not cur.args or not isinstance(cur.args[0], Node):
                return False
            nm, src = self.region.op_name(cur), cur.args[0]
            if (sval := _tval(src)) is None or sval.ndim < 1 or sval.shape[-1] != time:
                return False
            if nm in _COPY_ALIAS or nm in _DTYPE_CAST or (nm == 'aten.slice.Tensor' and self._is_identity_slice(cur)):
                cur = src
            elif nm == 'aten.select.int' and len(cur.args) >= 3 and type(cur.args[1]) is int:
                ax = cur.args[1] % sval.ndim
                if ax == sval.ndim - 1:
                    return False
                if sval.shape[ax] == 1:
                    cur = src
                elif (src.op == 'call_function' and self.region.op_name(src) == 'aten.expand.default'
                      and isinstance(src.args[0], Node) and (es := _tval(src.args[0])) is not None
                      and es.ndim == sval.ndim and es.shape[ax] == 1 and es.shape[-1] == time):
                    cur = src.args[0]
                else:
                    return False
            elif nm == 'aten.expand.default' and sval.ndim <= val.ndim and all(d == 1 for d in sval.shape[:-1]):
                cur = src
            elif nm in ('aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.default', *RESHAPE_OPERATORS) and all(d == 1 for d in val.shape[:-1]) and all(d == 1 for d in sval.shape[:-1]):
                cur = src
            else:
                return False
        return False

    def _is_constant_doc_pair(self, a: Any, b: Any) -> bool:
        """Prove eq(doc[q], doc[k]) is identically True when doc = cumsum(diff(pos) != step) and pos has constant step."""
        if not (isinstance(a, Node) and isinstance(b, Node)):
            return False

        def _doc_src(x):
            cur = x
            for _ in range(8):
                if not (isinstance(cur, Node) and cur.op == 'call_function'):
                    return None
                nm = self.region.op_name(cur)
                if nm == 'aten.index.Tensor' and len(cur.args) == 2 and isinstance(cur.args[0], Node):
                    return cur.args[0]
                if nm in (*_COPY_ALIAS, 'aten.unsqueeze.default', 'aten.expand.default', *RESHAPE_OPERATORS):
                    cur = cur.args[0]
                else:
                    return None
            return None

        doc = _doc_src(a)
        if doc is None or doc is not _doc_src(b) or doc.op != 'call_function':
            return False
        if self.region.op_name(doc) != 'aten.cumsum.default' or len(doc.args) < 2 or not isinstance(flag := doc.args[0], Node):
            return False
        if flag.op != 'call_function' or self.region.op_name(flag) != 'aten.ne.Scalar' or len(flag.args) != 2:
            return False
        diff, step_lit = flag.args[0], flag.args[1]
        if not isinstance(diff, Node) or type(step_lit) is not int or diff.op != 'call_function' or self.region.op_name(diff) != 'aten.sub.Tensor' or len(diff.args) != 2 or diff.kwargs.get('alpha', 1) != 1:
            return False
        tail_s, head_s = diff.args
        if not (isinstance(tail_s, Node) and isinstance(head_s, Node) and tail_s.op == 'call_function' and head_s.op == 'call_function'
                and self.region.op_name(tail_s) == 'aten.slice.Tensor' and self.region.op_name(head_s) == 'aten.slice.Tensor'
                and len(tail_s.args) >= 3 and len(head_s.args) >= 3 and tail_s.args[0] is head_s.args[0]):
            return False
        joined = tail_s.args[0]
        if not (isinstance(joined, Node) and joined.op == 'call_function' and self.region.op_name(joined) == 'aten.cat.default'):
            return False
        jval = _tval(joined)
        if jval is None or jval.ndim < 1:
            return False
        cat_dim = (joined.args[1] if len(joined.args) > 1 else joined.kwargs.get('dim', 0)) % jval.ndim
        if (cat_dim != jval.ndim - 1 or (tail_s.args[1] % jval.ndim) != cat_dim or (head_s.args[1] % jval.ndim) != cat_dim
                or tail_s.args[2] != 1 or head_s.args[2] not in (0, None)
                or (tail_s.args[4] if len(tail_s.args) >= 5 else 1) not in (1, None)
                or (head_s.args[4] if len(head_s.args) >= 5 else 1) not in (1, None)):
            return False
        parts = joined.args[0]
        if not (isinstance(parts, (list, tuple)) and len(parts) == 2 and all(isinstance(p, Node) for p in parts)):
            return False
        lead, pos_node = parts
        pval = _tval(pos_node)
        if pval is None or _tval(tail_s).shape != pval.shape or _tval(head_s).shape != pval.shape:
            return False
        if not (lead.op == 'call_function' and self.region.op_name(lead) in ('aten.sub.Tensor', 'aten.sub.Scalar')
                and len(lead.args) == 2 and lead.kwargs.get('alpha', 1) == 1
                and lead.args[1] == step_lit and isinstance(pos0 := lead.args[0], Node)):
            return False
        if not (pos0.op == 'call_function' and self.region.op_name(pos0) == 'aten.slice.Tensor'
                and len(pos0.args) >= 4 and pos0.args[0] is pos_node and (pos0.args[1] % pval.ndim) == cat_dim
                and pos0.args[2] in (0, None) and pos0.args[3] == 1
                and (len(pos0.args) < 5 or pos0.args[4] == 1)):
            return False
        return self._unit_step_time_vec(pos_node, step_lit)
