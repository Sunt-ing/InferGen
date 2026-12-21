"""History kernel doc-id, causal-interval, and derived-KV matcher."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch.fx import Node

from infergen.compiler.analysis.index_domains import RESHAPE_OPERATORS, pure_pointwise
from infergen.compiler.region import PERMUTE, POINTWISE
from infergen.compiler.history.analysis import (
    _AND_2,
    _COPY_ALIAS,
    _DTYPE_CAST,
    _FLIP_CMP,
    _NEGATE_CMP,
    _NOT_OPS,
    _OR_2,
    _ORDER_CMP_OPS,
    _tval,
)
from infergen.compiler.history.synthesize import _KernelAbort


class DerivedKVMatcher:
    """Composed pattern matcher for doc-id masks, causal intervals, GQA unwrapping, and derived KV."""

    def __init__(self, compiler: Any) -> None:
        self.c = compiler

    def doc_eq_pair(self, n: Any, *, keep_true: bool):
        c = self.c
        if not (isinstance(n, Node) and n.op == 'call_function'):
            return None
        nm = c.region.op_name(n)
        if nm in _NOT_OPS and len(n.args) == 1:
            return self.doc_eq_pair(n.args[0], keep_true=not keep_true)
        if nm != ('aten.eq.Tensor' if keep_true else 'aten.ne.Tensor') or len(n.args) != 2 or n.kwargs:
            return None
        a, b = n.args
        if not (isinstance(a, Node) and isinstance(b, Node)):
            return None
        sym_t = (c.program.subpositions, 0, 0)
        sa, sb = c.sym_shape(a), c.sym_shape(b)
        if len(sa) < 2 or len(sb) < 2 or any(d != (0, 0, 1) for d in (*sa[:-2], *sb[:-2])):
            return None
        if sa[-2:] == (sym_t, (0, 0, 1)) and sb[-2:] == ((0, 0, 1), sym_t):
            return a, b
        return (b, a) if sb[-2:] == (sym_t, (0, 0, 1)) and sa[-2:] == ((0, 0, 1), sym_t) else None

    def _unwrap_causal_view(self, n: Node, nm: str, sh: Any, sym_t: Any):
        c = self.c
        prev = n.args[0]
        if nm in _DTYPE_CAST:
            val = _tval(n)
            same_t = isinstance(prev, Node) and len(c.sym_shape(prev)) >= 2 and c.sym_shape(prev)[-2:] == sh[-2:] == (sym_t, sym_t)
            return (prev, False) if ((val is not None and val.dtype == torch.bool) or same_t) else None
        psh = c.sym_shape(prev) if isinstance(prev, Node) else ()
        if nm == 'aten.unsqueeze.default' and len(n.args) >= 2 and len(sh) >= 3 and int(n.args[1]) % len(sh) < len(sh) - 2:
            return prev, False
        if len(sh) < 2 or len(psh) < 2 or psh[-2:] != sh[-2:] or sh[-2:] != (sym_t, sym_t):
            return None
        unit = all(d == (0, 0, 1) for d in psh[:-2])
        if nm in RESHAPE_OPERATORS and not unit:
            return None
        return prev, (nm == 'aten.expand.default' and not unit)

    def _causal_and_or(self, n: Node, keep_true: bool, need_unit_prefix: bool):
        r0 = self.causal_interval_and_doc(n.args[0], keep_true=keep_true)
        r1 = self.causal_interval_and_doc(n.args[1], keep_true=keep_true)
        if r0 is None or r1 is None:
            return None
        (lo0, hi0), d0 = r0
        (lo1, hi1), d1 = r1
        doc = d0 or d1
        lo = max(lo0, lo1)
        hi = min(hi0, hi1)
        if (d0 is not None and d1 is not None and d0 != d1) or (need_unit_prefix and doc is not None) or lo > hi:
            return None
        return (lo, hi), doc

    def _causal_tri_interval(self, n: Node, nm: str, sym_t: Any, keep_true: bool):
        c = self.c
        diag = n.args[1] if len(n.args) > 1 else n.kwargs.get('diagonal', 0)
        inner = n.args[0]
        if (type(diag) is not int or not isinstance(inner, Node)
                or c._const_fill_any(inner) not in (True, 1) or len(c.sym_shape(inner)) < 2
                or c.sym_shape(inner)[-2:] != (sym_t, sym_t)):
            return None
        if nm == 'aten.tril.default':
            return ((-diag, math.inf) if keep_true else (-math.inf, -diag - 1)), None
        return ((-math.inf, -diag) if keep_true else (-diag + 1, math.inf)), None

    def _causal_order_cmp_interval(self, n: Node, nm: str, keep_true: bool):
        c = self.c
        pa = c._pos_linear(n.args[0])
        pb = c._pos_linear(n.args[1])
        if pa is None or pb is None:
            return None
        dq = pa[0] - pb[0]
        dk = pa[1] - pb[1]
        cv = pa[2] - pb[2]
        if dq != -dk or dq not in (1, -1):
            return None
        op = nm.split('.')[1] if keep_true else _NEGATE_CMP[nm.split('.')[1]]
        if dq == -1:
            cv = -cv
            op = _FLIP_CMP[op]
        return {'ge': (-cv, math.inf), 'gt': (1 - cv, math.inf), 'le': (-math.inf, -cv), 'lt': (-math.inf, -1 - cv)}[op], None

    def causal_interval_and_doc(self, n: Any, *, keep_true: bool):
        c = self.c
        sym_t = (c.program.subpositions, 0, 0)
        need_unit_prefix = False
        view_ops = (*_DTYPE_CAST, 'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.default', *RESHAPE_OPERATORS, 'aten.expand.default')
        while isinstance(n, Node) and n.op == 'call_function':
            nm = c.region.op_name(n)
            sh = c.sym_shape(n)
            if nm in _COPY_ALIAS or (nm == 'aten.slice.Tensor' and c._is_identity_slice(n)):
                n = n.args[0]
            elif nm in view_ops:
                unwrapped = self._unwrap_causal_view(n, nm, sh, sym_t)
                if unwrapped is None:
                    return None
                n, extra_unit = unwrapped
                need_unit_prefix = need_unit_prefix or extra_unit
            elif keep_true and c._is_const_true_any(n):
                return (-math.inf, math.inf), None
            elif nm in _NOT_OPS and len(n.args) == 1:
                res = self.causal_interval_and_doc(n.args[0], keep_true=not keep_true)
                return None if (res is None or (need_unit_prefix and res[1] is not None)) else res
            elif (pair := self.doc_eq_pair(n, keep_true=keep_true)) is not None:
                if c._is_constant_doc_pair(pair[0], pair[1]):
                    return ((-math.inf, math.inf), None) if keep_true else None
                return None if need_unit_prefix else ((-math.inf, math.inf), pair)
            elif nm in (_AND_2 if keep_true else _OR_2) and len(n.args) == 2 and not n.kwargs:
                a0, a1 = n.args
                if keep_true and (c._is_const_true_any(a0) or c._is_const_true_any(a1)):
                    n = a1 if c._is_const_true_any(a0) else a0
                    continue
                return self._causal_and_or(n, keep_true, need_unit_prefix)
            elif nm in ('aten.tril.default', 'aten.triu.default'):
                return self._causal_tri_interval(n, nm, sym_t, keep_true)
            elif nm in _ORDER_CMP_OPS and len(n.args) == 2 and not n.kwargs and len(sh) >= 2 and sh[-2:] == (sym_t, sym_t):
                return self._causal_order_cmp_interval(n, nm, keep_true)
            else:
                return None
        return None

    def causal_window(self, n: Any, *, keep_true: bool):
        if (res := self.causal_interval_and_doc(n, keep_true=keep_true)) is None or res[0][0] != 0:
            return None
        hi, doc_pair = res[0][1], res[1]
        return (0, doc_pair) if hi == math.inf else ((hi + 1, doc_pair) if type(hi) is int and hi >= 0 else None)

    def is_pure_causal_future_mask(self, n: Any, limit: float) -> bool:
        c = self.c
        try:
            out_val = _tval(n)
            if out_val is None or not out_val.dtype.is_floating_point:
                return False
            cur, unwrap = n, (*_DTYPE_CAST, 'aten.expand.default', 'aten.clone.default', 'aten.alias.default')
            while isinstance(cur, Node) and cur.op == 'call_function' and (
                    c.region.op_name(cur) in unwrap or (c.region.op_name(cur) == 'aten.slice.Tensor' and c._is_identity_slice(cur))):
                cur = cur.args[0]
            if not (isinstance(cur, Node) and cur.op == 'call_function' and len(cur.args) == 3 and not cur.kwargs):
                return False
            nm = c.region.op_name(cur)
            cand_map = {
                'aten.masked_fill.Scalar': ((cur.args[1], cur.args[2], False, False),),
                'aten.where.ScalarOther': ((cur.args[0], cur.args[2], True, False),),
                'aten.where.ScalarSelf': ((cur.args[0], cur.args[1], False, False),),
                'aten.where.Scalar': ((cur.args[0], cur.args[2], True, False), (cur.args[0], cur.args[1], False, False)),
                'aten.where.self': ((cur.args[0], cur.args[2], True, True), (cur.args[0], cur.args[1], False, True)),
            }
            for cond, drop, keep_true, unwrap_c in cand_map.get(nm, ()):
                res_iv = self.causal_interval_and_doc(cond, keep_true=keep_true)
                fval = c._const_fill_any(drop) if unwrap_c else drop
                if res_iv is not None and res_iv[0][0] >= 0 and isinstance(fval, (int, float)) and float(torch.tensor(fval, dtype=out_val.dtype).item()) <= limit:
                    return True
            return False
        except _KernelAbort:
            return False

    def unwrap_batch_view(self, n: Any, *, allow_dtype: bool = False, stop_at_frontier: bool = False):
        c = self.c
        while isinstance(n, Node) and n.op == 'call_function':
            if stop_at_frontier and n in c.frontier_index:
                break
            nm = c.region.op_name(n)
            if nm in _COPY_ALIAS or (allow_dtype and nm in _DTYPE_CAST):
                n = n.args[0]
                continue
            if (nm in RESHAPE_OPERATORS or nm == 'aten.expand.default') and isinstance(n.args[0], Node):
                if self.unwrap_gqa(n)[0] is not n:
                    break
                sh_n, sh_p = c.sym_shape(n), c.sym_shape(n.args[0])
                if (len(sh_n) in (3, 4) and len(sh_p) in (3, 4) and sh_n[-2:] == sh_p[-2:]
                        and all(d[:2] == (0, 0) and d[2] > 0 for d in (*sh_n[:-2], *sh_p[:-2]))
                        and math.prod(d[2] for d in sh_n[:-2]) == math.prod(d[2] for d in sh_p[:-2])):
                    n = n.args[0]
                    continue
            break
        return n

    def match_shift1_cat(self, node: Node, dim: int):
        c = self.c
        if (c.program.subpositions != 1 or c.program.band is not None
                or node.op != 'call_function' or c.region.op_name(node) != 'aten.cat.default'
                or node.kwargs or not node.args or not isinstance(node.args[0], (list, tuple))
                or len(node.args[0]) != 2):
            return None
        p0, p1 = node.args[0]
        if not (isinstance(p0, Node) and isinstance(p1, Node)):
            return None

        def _peel(cur):
            t_slices, st_slices = [], {}
            while isinstance(cur, Node) and cur not in c.frontier_index and cur.op == 'call_function':
                nm = c.region.op_name(cur)
                if nm in _COPY_ALIAS:
                    cur = cur.args[0]
                    continue
                if (nm == 'aten.slice.Tensor' and not cur.kwargs and len(cur.args) >= 4
                        and type(cur.args[1]) is int and (len(cur.args) < 5 or cur.args[4] in (None, 1))):
                    src = cur.args[0]
                    if not isinstance(src, Node):
                        return None
                    ssh = c.sym_shape(src)
                    d = int(cur.args[1]) % len(ssh)
                    s0, s1 = cur.args[2], cur.args[3]
                    if d == dim:
                        if ssh[d] != (1, 0, 0):
                            return None
                        t_slices.append((0 if s0 is None else s0, s1, c.sym_shape(cur)[d]))
                        cur = src
                        continue
                    if ssh[d][:2] == (0, 0):
                        sz = ssh[d][2]
                        lo = 0 if s0 is None else (s0 if type(s0) is int and s0 >= 0 else (max(0, sz + s0) if type(s0) is int else None))
                        hi = sz if s1 is None else (min(sz, s1) if type(s1) is int and s1 >= 0 else (max(0, sz + s1) if type(s1) is int else None))
                        if lo is None or hi is None or hi < lo:
                            return None
                        if d in st_slices:
                            p_lo, p_hi = st_slices[d]
                            st_slices[d] = (lo + p_lo, min(hi, lo + p_hi))
                        else:
                            st_slices[d] = (lo, hi)
                        cur = src
                        continue
                return None
            if (cur not in c.frontier_index or c.frontier_newest[cur]
                    or c.frontier_axes[cur] != dim or len(t_slices) != 1
                    or c.sym_shape(cur)[dim] != (1, 0, 0)):
                return None
            return cur, t_slices[0], st_slices

        try:
            r0, r1 = _peel(p0), _peel(p1)
        except _KernelAbort:
            return None
        if r0 is None or r1 is None:
            return None
        b0, ts0, ss0 = r0
        b1, ts1, ss1 = r1
        if b0 is not b1 or ss0 != ss1 or ts0[0] != 0 or ts0[2] != (0, 0, 1) or ts1[0] != 0 or ts1[2] != (1, 0, -1):
            return None
        return b0, c.frontier_index[b0], dim, ss0

    def compile_derived_kv(self, kv_node: Node, *, squeeze_lead: bool = False, unsqueeze_lead: bool = False):
        c = self.c
        S = c.program.subpositions
        try:
            ksh = c.sym_shape(kv_node)
        except _KernelAbort:
            return None
        if len(ksh) not in (3, 4) or ksh[-2] != (S, 0, 0):
            return None
        if any(d[:2] != (0, 0) or d[2] <= 0 for i, d in enumerate(ksh) if i != len(ksh) - 2):
            return None
        val = _tval(kv_node)
        if val is None or not val.is_floating_point():
            return None
        visited, direct_fs, lag_fs = set(), set(), set()

        def _check(n):
            if n in visited:
                return True
            visited.add(n)
            if n in c.frontier_index:
                if c.frontier_newest[n]:
                    return False
                f_ax = c.frontier_axes[n]
                return c.sym_shape(n)[f_ax] == (1, 0, 0) and (direct_fs.add(c.frontier_index[n]) or True)
            if n.op == 'placeholder':
                return n.name in c.region.parameters
            if n.op != 'call_function':
                return False
            nm = c.region.op_name(n)
            if nm == 'aten.cat.default' and not n.kwargs and n.args and isinstance(n.args[0], (list, tuple)) and n.args[0]:
                dim = (int(n.args[1]) if len(n.args) > 1 else 0) % len(c.sym_shape(n))
                if (lag := self.match_shift1_cat(n, dim)) is not None:
                    lag_fs.add(lag[1])
                    return True
                return c.sym_shape(n)[dim][:2] == (0, 0) and all(_check(t) for t in n.args[0] if isinstance(t, Node))
            if nm == 'aten.slice.Tensor':
                if c._is_identity_slice(n):
                    return _check(n.args[0])
                if n.kwargs or len(n.args) < 4 or type(n.args[1]) is not int:
                    return False
                csh = c.sym_shape(n.args[0])
                return csh[int(n.args[1]) % len(csh)][:2] == (0, 0) and _check(n.args[0])
            if nm == 'aten.select.int' and not n.kwargs and len(n.args) == 3 and type(n.args[1]) is int:
                csh = c.sym_shape(n.args[0])
                return csh[int(n.args[1]) % len(csh)][:2] == (0, 0) and _check(n.args[0])
            if nm in (*_COPY_ALIAS, *_DTYPE_CAST, *PERMUTE, *RESHAPE_OPERATORS,
                      'aten.unsqueeze.default', 'aten.squeeze.dim', 'aten.squeeze.dims', 'aten.expand.default'):
                return isinstance(n.args[0], Node) and _check(n.args[0])
            if nm in POINTWISE or pure_pointwise(n):
                return all(_check(a) for a in n.all_input_nodes if _tval(a) is not None)
            return False

        try:
            if not _check(kv_node):
                return None
        except _KernelAbort:
            return None
        all_f_idxs, direct_f_idxs, lag_f_idxs = tuple(sorted(direct_fs | lag_fs)), tuple(sorted(direct_fs)), tuple(sorted(lag_fs))
        if not all_f_idxs:
            return None
        def _build_dkv_fn(lag_mode: bool, params: list[str], p0_idx: int, fn_name: str, ret_suffix: str):
            comp = type(c)(c.program, lag_mode=lag_mode)
            v = comp.apply_lead_dim(comp.compile_node(kv_node, comp.full_box(kv_node)), squeeze_lead, unsqueeze_lead)
            body = [
                f'def {fn_name}({", ".join(params)}):',
                f'    kept = {params[0]}.shape[{c.program.frontier_axes[p0_idx]}]', '    block = kept', f'    _dev = {params[0]}.device',
                *comp.lines, f'    return {v}{ret_suffix}',
            ]
            return comp.exec_fn(body, fn_name, f'<infergen{fn_name}>')

        try:
            init_fn = _build_dkv_fn(False, [f'f{i}' for i in all_f_idxs], all_f_idxs[0], '_dkv_init', '.contiguous()')
            step_params = [*(f'f{i}' for i in direct_f_idxs), *(f'fl{i}' for i in lag_f_idxs)]
            p0_idx = direct_f_idxs[0] if direct_f_idxs else lag_f_idxs[0]
            step_fn = _build_dkv_fn(True, step_params, p0_idx, '_dkv_step', '')
        except _KernelAbort:
            return None
        base_dims = [S if i == len(ksh) - 2 else d[2] for i, d in enumerate(ksh)]
        if squeeze_lead:
            base_dims = base_dims[1:]
        elif unsqueeze_lead:
            base_dims = [1, *base_dims]
        return ('derived', all_f_idxs, direct_f_idxs, lag_f_idxs, init_fn, step_fn, tuple(base_dims), val.dtype, val.device)

    def match_mask_clause(self, node: Node, is_neg: Any, *, require_zero_kept: bool):
        c = self.c
        if node.op != 'call_function' or len(node.args) != 3 or node.kwargs:
            return None
        nm, a = c.region.op_name(node), node.args
        table = {
            'aten.masked_fill.Scalar': ((a[1], a[0], a[2], False, False),),
            'aten.where.ScalarOther': ((a[0], a[1], a[2], True, False),),
            'aten.where.ScalarSelf': ((a[0], a[2], a[1], False, False),),
            'aten.where.self': ((a[0], a[1], a[2], True, True), (a[0], a[2], a[1], False, True)),
        }
        if require_zero_kept:
            table['aten.where.Scalar'] = ((a[0], a[1], a[2], True, False), (a[0], a[2], a[1], False, False))
        for cond, kept, drop, keep_true, unwrap_c in table.get(nm, ()):
            if not is_neg(c._const_fill_any(drop) if unwrap_c else drop):
                continue
            if require_zero_kept and (kept if nm == 'aten.where.Scalar' else c._const_fill_any(kept)) != 0:
                continue
            if (w := self.causal_window(cond, keep_true=keep_true)) is not None:
                return w, kept
        return None

    def additive_causal_window_sdpa(self, n: Any, is_neg: Any):
        c = self.c
        unwrap = (*_COPY_ALIAS, *_DTYPE_CAST, 'aten.unsqueeze.default', 'aten.expand.default')
        while isinstance(n, Node) and n.op == 'call_function' and (
                c.region.op_name(n) in unwrap or (c.region.op_name(n) == 'aten.slice.Tensor' and c._is_identity_slice(n))):
            n = n.args[0]
        matched = self.match_mask_clause(n, is_neg, require_zero_kept=True) if isinstance(n, Node) else None
        return None if matched is None else matched[0]

    def unwrap_gqa(self, node: Node):
        c = self.c
        if node not in c.frontier_index and node.op == 'call_function' and c.region.op_name(node) in RESHAPE_OPERATORS:
            cur = node.args[0]
            while isinstance(cur, Node) and cur not in c.frontier_index and cur.op == 'call_function' and c.region.op_name(cur) in _COPY_ALIAS:
                cur = cur.args[0]
            if (isinstance(cur, Node) and cur not in c.frontier_index and cur.op == 'call_function'
                    and c.region.op_name(cur) == 'aten.expand.default' and isinstance(cur.args[0], Node)):
                src = cur.args[0]
                nsh, esh, ssh = c.sym_shape(node), c.sym_shape(cur), c.sym_shape(src)
                if (len(esh) == len(nsh) + 1 and len(ssh) == len(esh)
                        and ssh[-3] == (0, 0, 1) and esh[-3][0] == 0 and esh[-3][2] > 0
                        and ssh[-4][0] == 0 and ssh[-4][2] > 0 and esh[-4] == ssh[-4]
                        and nsh[-3][0] == 0 and nsh[-3][2] == ssh[-4][2] * esh[-3][2]
                        and ssh[-2:] == esh[-2:] == nsh[-2:] and ssh[:-4] == esh[:-4] == nsh[:-3]):
                    if (src not in c.frontier_index and src.op == 'call_function'
                            and c.region.op_name(src) == 'aten.unsqueeze.default' and int(src.args[1]) % len(ssh) == len(ssh) - 3):
                        return src.args[0], False
                    return src, True
        return node, False
