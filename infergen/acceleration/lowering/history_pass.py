"""History SDPA certification and lower_histories pass."""
from __future__ import annotations

import math
import operator

import torch
from torch import nn
from torch.fx import Node
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.node import map_arg

from infergen.acceleration import recurrence as _rk
from infergen.acceleration.lowering.graph_utils import (
    _ARITH_OPS,
    _CAST_OPS,
    _INT_DTYPES,
    _NO_PERMUTE_LAYOUT,
    _PURE_LAYOUT,
    _NewestDemandError,
    _check_cast,
    _is_sym,
    _is_sym_pair,
    _reject,
    _unwrap_layout,
    current_output_graph,
)
from infergen.compiler.capture.normalize import affine_index
from infergen.compiler.history import _subposition_factor
from infergen.compiler.history.state_regions import history_region
from infergen.compiler.region import MATRIX, SOFTMAX


class _Reject(Exception):
    pass


def _need(cond):
    if not cond:
        raise _Reject


def _tail_shape_of(node, axis):
    shape = node.meta['val'].shape
    if any(type(d) is not int for i, d in enumerate(shape) if i != axis):
        return None
    return tuple(int(d) for i, d in enumerate(shape) if i != axis)


def _eval_pure_layout(target_node, root_node, sample_root, base_time, t_val, *, allow_int=False):
    t_sym, memo = base_time.node.expr, {root_node: sample_root}
    eval_sym = lambda v: (
        (int(e) if (e := v.node.expr.subs(t_sym, t_val)).is_Integer else None)
        if isinstance(v, torch.SymInt)
        else (v if isinstance(v, int) else None)
    )

    def run(node):
        if node in memo:
            return memo[node]
        if not isinstance(node, Node):
            return node
        if node.op != 'call_function':
            return None
        op = str(node.target)
        if op == 'aten.sym_size.int' or node.target in _ARITH_OPS:
            mv = node.meta.get('val')
            res = eval_sym(mv) if isinstance(mv, (int, torch.SymInt)) else None
            if res is None:
                if op == 'aten.sym_size.int':
                    src = run(node.args[0])
                    res = int(src.shape[node.args[1]]) if isinstance(src, torch.Tensor) else None
                else:
                    a, b = run(node.args[0]), run(node.args[1])
                    res = node.target(a, b) if type(a) is int and type(b) is int else None
            if res is not None:
                memo[node] = res
            return res
        if op not in _PURE_LAYOUT or (op in _CAST_OPS and not _check_cast(node, allow_int)[0]):
            return None
        src = run(node.args[0])
        if not isinstance(src, torch.Tensor):
            return None
        if op in _CAST_OPS or op in ('aten.clone.default', 'aten.contiguous.default', 'aten.alias.default'):
            res = src
        else:
            def map_val(x):
                if isinstance(x, (list, tuple)):
                    return type(x)(map_val(i) for i in x)
                val = run(x) if isinstance(x, Node) else eval_sym(x) if isinstance(x, torch.SymInt) else x
                _reject(val is None and isinstance(x, (Node, torch.SymInt)), 'unresolved layout arg')
                return val
            try:
                res = node.target(src, *(map_val(a) for a in node.args[1:]), **{k: map_val(v) for k, v in node.kwargs.items()})
            except Exception:
                return None
        memo[node] = res
        return res

    return run(target_node)


def _match_history_value_operand(v_node, retained_set, unwrap_to_frontier):
    v_idx, v_fp32 = unwrap_to_frontier(v_node)
    v_add_idx = None
    v_a_node = v_node
    v_b_node = None
    v_add_node = None
    if v_idx is None:
        cur_v, cur_fp32, ok_v = _unwrap_layout(v_node)
        if ok_v and isinstance(cur_v, Node) and str(cur_v.target) == 'aten.add.Tensor' and len(cur_v.args) == 2 and not cur_v.kwargs:
            va_i, va_fp = unwrap_to_frontier(cur_v.args[0])
            vb_i, vb_fp = unwrap_to_frontier(cur_v.args[1])
            if va_i in retained_set and vb_i in retained_set:
                v_idx = va_i
                v_add_idx = vb_i
                v_a_node = cur_v.args[0]
                v_b_node = cur_v.args[1]
                v_add_node = cur_v
                v_fp32 = cur_fp32 or va_fp or vb_fp
    _need(v_idx in retained_set)
    return v_idx, v_fp32, v_add_idx, v_a_node, v_b_node, v_add_node


def _match_history_head_mix(mul_node, mul_fp32, retained_set, unwrap_to_frontier):
    for w2_cand, a_cand in ((mul_node.args[0], mul_node.args[1]), (mul_node.args[1], mul_node.args[0])):
        w2_i, w2_fp = unwrap_to_frontier(w2_cand)
        if w2_i is None or w2_i in retained_set:
            continue
        a_mm, a_fp, ok_a = _unwrap_layout(a_cand)
        if not (ok_a and isinstance(a_mm, Node) and str(a_mm.target) in MATRIX and len(a_mm.args) == 2 and not a_mm.kwargs):
            continue
        for w1_is_left, (w1_cand, p_cand) in ((True, (a_mm.args[0], a_mm.args[1])), (False, (a_mm.args[1], a_mm.args[0]))):
            w1_i, w1_fp = unwrap_to_frontier(w1_cand)
            if w1_i is None or w1_i in retained_set:
                continue
            sm_cand, sm_fp, ok_sm = _unwrap_layout(p_cand)
            if ok_sm and isinstance(sm_cand, Node) and str(sm_cand.target) in SOFTMAX:
                sm_cast = bool(mul_fp32 or w2_fp or a_fp or w1_fp or sm_fp)
                head_mix = dict(
                    w1_idx=w1_i, w2_idx=w2_i, w1_node=w1_cand, w2_node=w2_cand,
                    p_src=p_cand, a_mm=a_mm, a_node=a_cand, mul_node=mul_node, w1_is_left=w1_is_left,
                )
                return sm_cand, sm_cast, True, head_mix
    return mul_node, mul_fp32, False, None


def _unwrap_masked_scores(masked):
    _need(isinstance(masked, Node) and len(masked.args) == 3)
    m_op = str(masked.target)
    neginf = float('-inf')
    is_ni = lambda x: isinstance(x, Node) and str(x.target) == 'aten.scalar_tensor.default' and x.args and x.args[0] == neginf
    if m_op == 'aten.masked_fill.Scalar' and masked.args[2] == neginf:
        return masked.args[0], masked.args[1], True
    if m_op == 'aten.where.self' and (is_ni(masked.args[1]) or is_ni(masked.args[2])):
        mask_excl = is_ni(masked.args[1])
        return masked.args[2 if mask_excl else 1], masked.args[0], mask_excl
    if m_op in ('aten.where.ScalarOther', 'aten.where.ScalarSelf') and masked.args[2 if m_op.endswith('Other') else 1] == neginf:
        mask_excl = m_op.endswith('Self')
        return masked.args[2 if mask_excl else 1], masked.args[0], mask_excl
    raise _Reject


def _unwrap_score_scale(scores_node):
    scale = 1.0
    sc, _, ok = _unwrap_layout(scores_node)
    _need(ok)
    scale_node = sc
    scale_src = sc
    if isinstance(sc, Node) and len(sc.args) == 2 and not sc.kwargs:
        sop = str(sc.target)
        pos_num = lambda v: type(v) in (int, float) and math.isfinite(v) and v > 0
        if sop in ('aten.mul.Tensor', 'aten.mul.Scalar') and (pos_num(sc.args[1]) or pos_num(sc.args[0])):
            s_i = 1 if pos_num(sc.args[1]) else 0
            scale = float(sc.args[s_i])
            scale_src = sc.args[1 - s_i]
        elif sop in ('aten.div.Tensor', 'aten.div.Scalar') and pos_num(sc.args[1]):
            scale = 1.0 / float(sc.args[1])
            scale_src = sc.args[0]
        sc = scale_src
    sc, _, ok = _unwrap_layout(sc)
    _need(ok and isinstance(sc, Node) and str(sc.target) in MATRIX and not sc.kwargs)
    return scale, scale_node, scale_src, sc


def _match_history_sdpa_skeleton(out_node, program, frontier, axes, retained_set, unwrap_to_frontier):
    pv, _, ok = _unwrap_layout(out_node)
    _need(ok and isinstance(pv, Node) and str(pv.target) in MATRIX and not pv.kwargs)
    p_node, v_node = pv.args[0], pv.args[1]
    v_idx, v_fp32, v_add_idx, v_a_node, v_b_node, v_add_node = _match_history_value_operand(
        v_node, retained_set, unwrap_to_frontier,
    )
    sm, sm_cast_fp32, ok = _unwrap_layout(p_node)
    head_mix = None
    if not (ok and isinstance(sm, Node) and str(sm.target) in SOFTMAX):
        if ok and isinstance(sm, Node) and str(sm.target) == 'aten.mul.Tensor' and len(sm.args) == 2 and not sm.kwargs:
            sm, sm_cast_fp32, ok, head_mix = _match_history_head_mix(sm, sm_cast_fp32, retained_set, unwrap_to_frontier)
    _need(ok and isinstance(sm, Node) and str(sm.target) in SOFTMAX)
    if program.finite_factors:
        _need(head_mix is not None)
        allowed_ff = {
            (frontier[head_mix['w1_idx']], axes[head_mix['w1_idx']]),
            (frontier[head_mix['w2_idx']], axes[head_mix['w2_idx']]),
        }
        _need(all((f, ax) in allowed_ff for f, ax in program.finite_factors))
    sm_val = sm.meta.get('val')
    sm_dim = sm.args[1] if len(sm.args) > 1 else sm.kwargs.get('dim', -1)
    _need(isinstance(sm_val, torch.Tensor) and sm_val.ndim >= 2 and type(sm_dim) is int and (sm_dim % sm_val.ndim) == sm_val.ndim - 1)
    sm_cast_fp32 = sm_cast_fp32 or sm_val.dtype == torch.float32
    scores_node, cond_node, mask_excl = _unwrap_masked_scores(sm.args[0])
    scale, scale_node, scale_src, sc = _unwrap_score_scale(scores_node)
    q_node, k_node = sc.args[0], sc.args[1]
    q_idx, q_fp32 = unwrap_to_frontier(q_node)
    k_idx, k_fp32 = unwrap_to_frontier(k_node)
    _need(q_idx is not None and q_idx not in retained_set and k_idx in retained_set)
    return dict(
        pv=pv, p_node=p_node, v_node=v_node, v_idx=v_idx, v_fp32=v_fp32, v_add_idx=v_add_idx,
        v_a_node=v_a_node, v_b_node=v_b_node, v_add_node=v_add_node, sm=sm, sm_val=sm_val,
        sm_cast_fp32=sm_cast_fp32, head_mix=head_mix, scores_node=scores_node, cond_node=cond_node,
        mask_excl=mask_excl, scale=scale, scale_node=scale_node, scale_src=scale_src, sc=sc,
        q_node=q_node, k_node=k_node, q_idx=q_idx, q_fp32=q_fp32, k_idx=k_idx, k_fp32=k_fp32,
    )


def _is_const_true_2d(node):
    cur = node
    seen = set()
    while isinstance(cur, Node) and id(cur) not in seen:
        seen.add(id(cur))
        op = str(cur.target)
        if op in ('aten.ones.default', 'aten.ones_like.default') or (
            op in ('aten.full.default', 'aten.full_like.default') and len(cur.args) >= 2 and cur.args[1] in (True, 1)
        ):
            return True
        if op not in _CAST_OPS and op not in _NO_PERMUTE_LAYOUT:
            return False
        cur = cur.args[0]
    return False


def _match_doc_id_clause(cnode, cshape, sub, frontier, axes, retained_set, primes, base_time, unwrap_to_frontier):
    _need(len(cnode.args) == 2 and not cnode.kwargs)
    l_node, r_node = cnode.args
    la = unwrap_to_frontier(l_node, allow_int=True)[0]
    rb = unwrap_to_frontier(r_node, allow_int=True)[0]
    l_tail = _tail_shape_of(frontier[la], axes[la]) if la is not None else None
    r_tail = _tail_shape_of(frontier[rb], axes[rb]) if rb is not None else None
    _need(l_tail is not None and r_tail is not None and math.prod(l_tail) == 1 and math.prod(r_tail) == 1)
    role = None
    for test_t in primes:
        n_sub = test_t * sub
        bshape = (*([1] * (len(cshape) - 2)), n_sub, n_sub)
        l_in = torch.arange(test_t, dtype=torch.int64).reshape(test_t, *l_tail).movedim(0, axes[la])
        r_in = torch.arange(test_t, dtype=torch.int64).reshape(test_t, *r_tail).movedim(0, axes[rb])
        l_out = _eval_pure_layout(l_node, frontier[la], l_in, base_time, test_t, allow_int=True)
        r_out = _eval_pure_layout(r_node, frontier[rb], r_in, base_time, test_t, allow_int=True)
        _need(isinstance(l_out, torch.Tensor) and isinstance(r_out, torch.Tensor))
        try:
            l_2d = torch.broadcast_to(l_out, bshape).reshape(n_sub, n_sub)
            r_2d = torch.broadcast_to(r_out, bshape).reshape(n_sub, n_sub)
        except Exception:
            raise _Reject
        ids = torch.arange(test_t, dtype=torch.int64).repeat_interleave(sub)
        row_ref = ids[:, None].expand(n_sub, n_sub)
        col_ref = ids[None, :].expand(n_sub, n_sub)
        if torch.equal(l_2d, row_ref) and torch.equal(r_2d, col_ref):
            cur_role = (la, rb)
        elif torch.equal(l_2d, col_ref) and torch.equal(r_2d, row_ref):
            cur_role = (rb, la)
        else:
            cur_role = None
        _need(cur_role is not None and (role is None or role == cur_role))
        role = cur_role
    _need(role[1] in retained_set)
    return role


def _apply_affine_mask_clause(cnode, cop, cshape, want_true, sub_time, domain, lo_bound, hi_bound):
    parts = cop.split('.')
    _need(len(parts) == 3 and parts[1] in ('lt', 'le', 'gt', 'ge') and len(cnode.args) == 2 and not cnode.kwargs)
    left = affine_index(cnode.args[0], sub_time)
    right = affine_index(cnode.args[1], sub_time)
    _need(left is not None and right is not None and min(left.prefix_limit, right.prefix_limit) >= domain)
    rank = len(cshape)
    l_pad = (0,) * (rank - len(left.coefficients)) + left.coefficients
    r_pad = (0,) * (rank - len(right.coefficients)) + right.coefficients
    coeff = tuple(a - b for a, b in zip(l_pad, r_pad))
    _need(not any(coeff[:-2]) and coeff[-2] == -coeff[-1] and coeff[-2] != 0)
    rel = parts[1] if want_true else {'lt': 'ge', 'le': 'gt', 'gt': 'le', 'ge': 'lt'}[parts[1]]
    a = int(coeff[-2])
    b = int(left.offset - right.offset)
    if rel in ('lt', 'le'):
        a = -a
        b = -b
        rel = 'gt' if rel == 'lt' else 'ge'
    b -= int(rel == 'gt')
    if a > 0:
        bound = -((-b) // a)
        lo_bound = max(lo_bound, bound) if lo_bound is not None else bound
    else:
        bound = b // (-a)
        hi_bound = min(hi_bound, bound) if hi_bound is not None else bound
    return lo_bound, hi_bound


def _prove_history_mask_clauses(cond_node, mask_excl, sub_time, sub, window, frontier, axes, retained_set,
                                primes, base_time, unwrap_to_frontier):
    domain = sub_time.node.shape_env.bound_sympy(sub_time.node.expr).upper if isinstance(sub_time, torch.SymInt) else sub_time
    clauses = []
    clause_layout = _NO_PERMUTE_LAYOUT | {'aten._unsafe_view.default'}

    def _collect_clauses(node, want_true):
        nv = node.meta.get('val') if isinstance(node, Node) else None
        if not isinstance(nv, torch.Tensor) or nv.dtype != torch.bool:
            return False
        op = str(node.target)
        if op in ('aten.bitwise_not.default', 'aten.logical_not.default') and len(node.args) == 1:
            return _collect_clauses(node.args[0], not want_true)
        if len(node.args) == 2 and (
            (want_true and op in ('aten.bitwise_and.Tensor', 'aten.logical_and.default', 'aten.__and__.Tensor'))
            or (not want_true and op in ('aten.bitwise_or.Tensor', 'aten.logical_or.default', 'aten.__or__.Tensor'))
        ):
            return _collect_clauses(node.args[0], want_true) and _collect_clauses(node.args[1], want_true)
        if op in clause_layout:
            sv = node.args[0].meta.get('val') if isinstance(node.args[0], Node) else None
            return (isinstance(sv, torch.Tensor) and sv.ndim >= 2 and nv.ndim >= 2 and _is_sym_pair(sv.shape[-2:], sub_time)
                    and _is_sym_pair(nv.shape[-2:], sub_time) and all(type(d) is int and d == 1 for d in sv.shape[:-2])
                    and _collect_clauses(node.args[0], want_true))
        clauses.append((node, want_true))
        return True

    _need(_collect_clauses(cond_node, not mask_excl) and bool(clauses))
    doc_q_idx = None
    doc_k_idx = None
    lo_bound = None
    hi_bound = None
    for cnode, want_true in clauses:
        cop = str(cnode.target)
        cshape = tuple(cnode.meta['val'].shape)
        _need(len(cshape) >= 2 and _is_sym_pair(cshape[-2:], sub_time) and all(type(d) is int and d == 1 for d in cshape[:-2]))
        if cop in ('aten.tril.default', 'aten.triu.default') and want_true == (cop == 'aten.tril.default') and not cnode.kwargs and len(cnode.args) in (1, 2):
            diag = 0 if len(cnode.args) == 1 else cnode.args[1]
            _need(type(diag) is int and _is_const_true_2d(cnode.args[0]))
            lb = (0 if cop == 'aten.tril.default' else 1) - diag
            lo_bound = lb if lo_bound is None else max(lo_bound, lb)
        elif (cop == 'aten.eq.Tensor' and want_true) or (cop == 'aten.ne.Tensor' and not want_true):
            role = _match_doc_id_clause(cnode, cshape, sub, frontier, axes, retained_set, primes, base_time, unwrap_to_frontier)
            _need(doc_q_idx is None or (doc_q_idx, doc_k_idx) == role)
            doc_q_idx, doc_k_idx = role
        else:
            lo_bound, hi_bound = _apply_affine_mask_clause(cnode, cop, cshape, want_true, sub_time, domain, lo_bound, hi_bound)
    window_sub = None if hi_bound is None else hi_bound + 1
    _need(lo_bound == 0 and (hi_bound is None or hi_bound >= 0)
          and (window is None or (window_sub is not None and 1 + (window_sub - 1 + sub - 1) // sub == window)))
    return doc_q_idx, doc_k_idx, window_sub


def _verify_history_head_mix(head_mix, frontier, axes, sm, sm_val, p_node, hq, w1_tail, w2_tail, base_time, test_t, arange_grid):
    w1_i, w2_i = head_mix['w1_idx'], head_mix['w2_idx']
    w1_raw, w2_raw = arange_grid(test_t, *w1_tail), arange_grid(test_t, *w2_tail)
    sm_raw = arange_grid(*(int(d) for d in sm_val.shape[:-2]), test_t, test_t)
    w1_at_mm = _eval_pure_layout(head_mix['w1_node'], frontier[w1_i], w1_raw.movedim(0, axes[w1_i]), base_time, test_t)
    p_at_mm = _eval_pure_layout(head_mix['p_src'], sm, sm_raw, base_time, test_t)
    _need(isinstance(w1_at_mm, torch.Tensor) and isinstance(p_at_mm, torch.Tensor)
          and w1_at_mm.ndim >= 3 and p_at_mm.ndim == w1_at_mm.ndim
          and w1_at_mm.shape[:-2] == p_at_mm.shape[:-2] and math.prod(w1_at_mm.shape[:-2]) == test_t)
    if head_mix['w1_is_left']:
        _need(tuple(w1_at_mm.shape[-2:]) == (1, hq) and tuple(p_at_mm.shape[-2:]) == (hq, test_t)
              and torch.equal(w1_at_mm.reshape(test_t, 1, hq), w1_raw.reshape(test_t, 1, hq))
              and torch.equal(p_at_mm.reshape(test_t, hq, test_t), sm_raw.reshape(hq, test_t, test_t).transpose(0, 1)))
        a_mm_shape = (*w1_at_mm.shape[:-2], 1, test_t)
    else:
        _need(tuple(p_at_mm.shape[-2:]) == (test_t, hq) and tuple(w1_at_mm.shape[-2:]) == (hq, 1)
              and torch.equal(w1_at_mm.reshape(test_t, hq, 1), w1_raw.reshape(test_t, hq, 1))
              and torch.equal(p_at_mm.reshape(test_t, test_t, hq), sm_raw.reshape(hq, test_t, test_t).permute(1, 2, 0)))
        a_mm_shape = (*w1_at_mm.shape[:-2], test_t, 1)
    a_raw = arange_grid(test_t, test_t)
    a_at_mul = _eval_pure_layout(head_mix['a_node'], head_mix['a_mm'], a_raw.reshape(a_mm_shape), base_time, test_t)
    w2_at_mul = _eval_pure_layout(head_mix['w2_node'], frontier[w2_i], w2_raw.movedim(0, axes[w2_i]), base_time, test_t)
    _need(isinstance(a_at_mul, torch.Tensor) and isinstance(w2_at_mul, torch.Tensor))
    try:
        mul_shape = torch.broadcast_shapes(a_at_mul.shape, w2_at_mul.shape)
        a_b, w2_b = torch.broadcast_to(a_at_mul, mul_shape), torch.broadcast_to(w2_at_mul, mul_shape)
    except Exception:
        raise _Reject
    a_at_pv = _eval_pure_layout(p_node, head_mix['mul_node'], a_b, base_time, test_t)
    w2_at_pv = _eval_pure_layout(p_node, head_mix['mul_node'], w2_b, base_time, test_t)
    _need(isinstance(a_at_pv, torch.Tensor) and isinstance(w2_at_pv, torch.Tensor)
          and tuple(a_at_pv.shape[-2:]) == (test_t, test_t) and tuple(w2_at_pv.shape[-2:]) == (test_t, test_t)
          and torch.equal(a_at_pv.reshape(hq, test_t, test_t), a_raw.unsqueeze(0).expand(hq, test_t, test_t))
          and torch.equal(w2_at_pv.reshape(hq, test_t, test_t),
                          w2_raw.reshape(test_t, hq).transpose(0, 1).unsqueeze(-1).expand(hq, test_t, test_t)))


def _verify_history_layout_bijection(skel, frontier, axes, out_node, output_axis, geom, primes, base_time):
    hq, hkv, dq, dv, sub = geom['hq'], geom['hkv'], geom['dq'], geom['dv'], geom['sub']
    q_tail, k_tail, v_tail, out_tail, va_tail = geom['q_tail'], geom['k_tail'], geom['v_tail'], geom['out_tail'], geom['va_tail']
    head_mix = skel['head_mix']
    w1_tail = w2_tail = None
    if head_mix is not None:
        w1_i, w2_i = head_mix['w1_idx'], head_mix['w2_idx']
        w1_tail, w2_tail = _tail_shape_of(frontier[w1_i], axes[w1_i]), _tail_shape_of(frontier[w2_i], axes[w2_i])
        _need(sub == 1 and w1_tail is not None and w2_tail is not None
              and math.prod(w1_tail) == hq and math.prod(w2_tail) == hq)
    gqa_group, arange_grid = hq // hkv, lambda *sh: torch.arange(math.prod(sh), dtype=torch.int64).reshape(*sh)
    for test_t in primes:
        n_sub = test_t * sub
        check_map = lambda dst, src, raw, exp, t2: (
            isinstance((g := _eval_pure_layout(dst, src, raw, base_time, test_t)), torch.Tensor)
            and tuple(g.shape[-2:]) == t2 and torch.equal(g.reshape(exp.shape), exp)
        )
        q_raw, k_raw, v_raw = arange_grid(test_t, *q_tail), arange_grid(test_t, *k_tail), arange_grid(test_t, *v_tail)
        _need(check_map(skel['q_node'], frontier[skel['q_idx']], q_raw.movedim(0, axes[skel['q_idx']]), q_raw.reshape(n_sub, hq, dq).transpose(0, 1), (n_sub, dq))
              and check_map(skel['k_node'], frontier[skel['k_idx']], k_raw.movedim(0, axes[skel['k_idx']]),
                            k_raw.reshape(n_sub, hkv, dq).transpose(0, 1).repeat_interleave(gqa_group, dim=0).transpose(-2, -1), (dq, n_sub)))
        score_pairs = ((skel['scale_src'], skel['sc'], geom['sc_val']), (skel['scores_node'], skel['scale_node'], geom['sn_val']))
        if head_mix is None:
            score_pairs = (*score_pairs, (skel['p_node'], skel['sm'], skel['sm_val']))
        for dst, src, sval in score_pairs:
            raw = arange_grid(*(int(d) for d in sval.shape[:-2]), n_sub, n_sub)
            _need(check_map(dst, src, raw, raw.reshape(hq, n_sub, n_sub), (n_sub, n_sub)))
        if head_mix is not None:
            _verify_history_head_mix(head_mix, frontier, axes, skel['sm'], skel['sm_val'], skel['p_node'], hq, w1_tail, w2_tail, base_time, test_t, arange_grid)
        v_exp = v_raw.reshape(n_sub, hkv, dv).transpose(0, 1).repeat_interleave(gqa_group, dim=0)
        if skel['v_add_idx'] is None:
            _need(check_map(skel['v_node'], frontier[skel['v_idx']], v_raw.movedim(0, axes[skel['v_idx']]), v_exp, (n_sub, dv)))
        else:
            va_at_add = _eval_pure_layout(skel['v_a_node'], frontier[skel['v_idx']], v_raw.movedim(0, axes[skel['v_idx']]), base_time, test_t)
            vb_at_add = _eval_pure_layout(skel['v_b_node'], frontier[skel['v_add_idx']], arange_grid(test_t, *va_tail).movedim(0, axes[skel['v_add_idx']]), base_time, test_t)
            _need(isinstance(va_at_add, torch.Tensor) and isinstance(vb_at_add, torch.Tensor) and va_at_add.shape == vb_at_add.shape
                  and torch.equal(va_at_add, vb_at_add) and check_map(skel['v_node'], skel['v_add_node'], va_at_add, v_exp, (n_sub, dv)))
        pv_raw = arange_grid(*(int(d) for d in geom['pv_val'].shape[:-2]), n_sub, dv)
        out_got = _eval_pure_layout(out_node, skel['pv'], pv_raw, base_time, test_t)
        out_exp = pv_raw.reshape(hq, n_sub, dv).transpose(0, 1).reshape(test_t, *out_tail)
        _need(isinstance(out_got, torch.Tensor) and (gt := out_got.movedim(output_axis, 0)).shape == out_exp.shape and torch.equal(gt, out_exp))


def _certify_history_sdpa(program, contraction, frontier, axes, retained_indices,
                          output_axis, extra, window, contraction_fn):
    """Symbolically certify that a history contraction is exact causal/sliding-window
    (+ optional doc_id / additive value) SDPA for all sequence lengths T."""
    try:
        return _certify_history_sdpa_impl(program, frontier, axes, retained_indices, output_axis, extra, window)
    except _Reject:
        return None


def _certify_history_sdpa_impl(program, frontier, axes, retained_indices, output_axis, extra, window):
    region, out_node = getattr(program, 'region', None), getattr(program, 'output', None)
    _need(not extra and region is not None and isinstance(out_node, Node) and isinstance(region.input_meta.shape[0], torch.SymInt))
    base_time = region.input_meta.shape[0]
    frontier_index, retained_set = {n: i for i, n in enumerate(frontier)}, frozenset(retained_indices)

    def unwrap_to_frontier(node, *, allow_int=False):
        cur, fp32, ok = _unwrap_layout(node, stop_at=frontier_index, allow_int=allow_int)
        return (frontier_index[cur], fp32) if ok else (None, False)

    skel = _match_history_sdpa_skeleton(out_node, program, frontier, axes, retained_set, unwrap_to_frontier)
    vals = [n.meta.get('val') for n in (
        skel['q_node'], skel['k_node'], skel['v_node'], skel['pv'],
        skel['p_node'], skel['sc'], skel['scores_node'], skel['cond_node'],
    )]
    _need(all(isinstance(t, torch.Tensor) for t in vals))
    q_val, k_val, v_val, pv_val, p_val, sc_val, scores_val, c_val = vals
    sm_val = skel['sm_val']
    _need(c_val.dtype == torch.bool and c_val.ndim >= 2 and _is_sym(c_val.shape[-2], c_val.shape[-1]))
    sub_time = c_val.shape[-1]
    sub, lead = _subposition_factor(sub_time, base_time), q_val.shape[:-2]
    _need(sub is not None and sub == int(getattr(program, 'subpositions', 1) or 1) and all(t.ndim >= 3 for t in (q_val, k_val, v_val, pv_val))
          and all(type(d) is int for d in (*lead, q_val.shape[-1], v_val.shape[-1], *sm_val.shape[:-2], *scores_val.shape[:-2]))
          and all(t.shape[:-2] == lead for t in (k_val, v_val, pv_val, p_val, sc_val))
          and _is_sym(q_val.shape[-2], sub_time) and _is_sym(k_val.shape[-1], sub_time)
          and _is_sym(v_val.shape[-2], sub_time) and _is_sym(pv_val.shape[-2], sub_time)
          and type(k_val.shape[-2]) is int and q_val.shape[-1] == k_val.shape[-2]
          and all(_is_sym_pair(t.shape[-2:], sub_time) for t in (p_val, sc_val, sm_val, scores_val)))
    hq, dq, dv = int(math.prod(lead)), int(q_val.shape[-1]), int(v_val.shape[-1])
    q_idx, k_idx, v_idx, v_add_idx = skel['q_idx'], skel['k_idx'], skel['v_idx'], skel['v_add_idx']
    q_tail, k_tail = _tail_shape_of(frontier[q_idx], axes[q_idx]), _tail_shape_of(frontier[k_idx], axes[k_idx])
    v_tail, out_tail = _tail_shape_of(frontier[v_idx], axes[v_idx]), _tail_shape_of(out_node, output_axis)
    _need(int(math.prod(sm_val.shape[:-2])) == hq and int(math.prod(scores_val.shape[:-2])) == hq
          and all(t is not None for t in (q_tail, k_tail, v_tail, out_tail)) and math.prod(k_tail) % (sub * dq) == 0)
    hkv = math.prod(k_tail) // (sub * dq)
    va_tail = _tail_shape_of(frontier[v_add_idx], axes[v_add_idx]) if v_add_idx is not None else None
    _need(hkv >= 1 and hq % hkv == 0 and math.prod(q_tail) == sub * hq * dq and math.prod(v_tail) == sub * hkv * dv
          and math.prod(out_tail) == sub * hq * dv and (v_add_idx is None or (va_tail is not None and math.prod(va_tail) == sub * hkv * dv)))
    primes = [p for p in (3, 5, 7, 11, 13, 17, 19) if p not in {sub, hq, hkv, dq, dv}][:2]
    doc_q_idx, doc_k_idx, window_sub = _prove_history_mask_clauses(
        skel['cond_node'], skel['mask_excl'], sub_time, sub, window, frontier, axes, retained_set, primes, base_time, unwrap_to_frontier,
    )
    sn_val = skel['scale_node'].meta.get('val')
    _need(isinstance(sn_val, torch.Tensor) and sn_val.ndim >= 2 and all(type(d) is int for d in sn_val.shape[:-2]))
    geom = dict(hq=hq, hkv=hkv, dq=dq, dv=dv, sub=sub, q_tail=q_tail, k_tail=k_tail, v_tail=v_tail,
                out_tail=out_tail, va_tail=va_tail, sc_val=sc_val, sn_val=sn_val, pv_val=pv_val)
    _verify_history_layout_bijection(skel, frontier, axes, out_node, output_axis, geom, primes, base_time)
    q_in_dt = frontier[q_idx].meta['val'].dtype
    head_mix = skel['head_mix']
    _need(q_in_dt in (torch.float16, torch.bfloat16, torch.float32)
          and all(n.meta['val'].dtype == q_in_dt for n in (frontier[k_idx], frontier[v_idx], out_node))
          and (v_add_idx is None or frontier[v_add_idx].meta['val'].dtype == q_in_dt)
          and (head_mix is None or all(frontier[i].meta['val'].dtype in (torch.float16, torch.bfloat16, torch.float32)
                                       for i in (head_mix['w1_idx'], head_mix['w2_idx'])))
          and (doc_q_idx is None or (frontier[doc_q_idx].meta['val'].dtype == frontier[doc_k_idx].meta['val'].dtype
                                     and frontier[doc_q_idx].meta['val'].dtype in _INT_DTYPES)))
    res = dict(
        q_idx=int(q_idx), k_idx=int(k_idx), v_idx=int(v_idx), v_add_idx=None if v_add_idx is None else int(v_add_idx),
        q_heads=int(hq), kv_heads=int(hkv), head_dim=int(dq), v_head_dim=int(dv), sub=int(sub), scale=float(skel['scale']),
        window_sub=None if window_sub is None else int(window_sub), doc_q_idx=None if doc_q_idx is None else int(doc_q_idx),
        doc_k_idx=None if doc_k_idx is None else int(doc_k_idx),
        compute_fp32=bool(skel['q_fp32'] or skel['k_fp32'] or skel['v_fp32'] or skel['sm_cast_fp32']),
        out_shape_tail=list(out_tail),
    )
    if head_mix is not None:
        res['head_mix'] = dict(w1_idx=int(head_mix['w1_idx']), w2_idx=int(head_mix['w2_idx']))
    return res

def _residual_sdpa_forward(query, key, value, attn_mask=None, dropout_p=0.0,
                           is_causal=False, *, scale=None, enable_gqa=False):
    if dropout_p != 0.0:
        raise ValueError("SDPA decomposition requires dropout_p=0; capture is eval-mode Forward")
    if is_causal and attn_mask is not None:
        raise ValueError("Explicit attn_mask cannot be combined with is_causal=True")
    if enable_gqa and query.shape[-3] != key.shape[-3]:
        if query.shape[-3] % key.shape[-3] != 0:
            raise ValueError("SDPA GQA requires query heads divisible by KV heads")
        rep = query.shape[-3] // key.shape[-3]
        key = key.repeat_interleave(rep, dim=-3)
        value = value.repeat_interleave(rep, dim=-3)
    scores = torch.matmul(query, key.transpose(-2, -1)) * (query.shape[-1] ** -0.5 if scale is None else scale)
    if is_causal:
        qp, kp = torch.arange(query.shape[-2], device=query.device), torch.arange(key.shape[-2], device=key.device)
        scores = torch.where(qp[:, None] >= kp[None, :], scores, float("-inf"))
    elif attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = torch.where(attn_mask, scores, float("-inf"))
        elif attn_mask.is_floating_point():
            scores = scores + attn_mask.to(scores.dtype)
        else:
            raise ValueError("SDPA mask must be bool or floating point")
    return torch.matmul(torch.ops.aten._safe_softmax.default(scores, -1, None), value)

def _expand_residual_attention(module):
    for node in module.graph.nodes:
        if str(node.target) in ('aten.__and__.Tensor', 'aten.__or__.Tensor'):
            node.target = torch.ops.aten.bitwise_and.Tensor if str(node.target) == 'aten.__and__.Tensor' else torch.ops.aten.bitwise_or.Tensor
    for node in list(module.graph.nodes):
        if str(node.target) not in ('aten.scaled_dot_product_attention.default', 'aten.einsum.default'):
            continue
        inputs = list(node.all_input_nodes)
        def forward(*values):
            bindings = dict(zip(inputs, values))
            op = _residual_sdpa_forward if str(node.target) == 'aten.scaled_dot_product_attention.default' else node.target
            return op(*map_arg(node.args, bindings.__getitem__), **map_arg(node.kwargs, bindings.__getitem__))
        expanded = make_fx(forward, tracing_mode='fake')(*(n.meta['val'] for n in inputs))
        bindings = dict(zip((n for n in expanded.graph.nodes if n.op == 'placeholder'), inputs))
        with module.graph.inserting_before(node):
            for item in expanded.graph.nodes:
                if item.op == 'placeholder':
                    continue
                if item.op == 'output':
                    replacement = map_arg(item.args[0], bindings.__getitem__)
                elif item.op == 'call_function':
                    bindings[item] = module.graph.node_copy(item, bindings.__getitem__)
                else:
                    raise ValueError('residual attention expansion captured non-math state')
        node.replace_all_uses_with(replacement)
        module.graph.erase_node(node)

def _normalize_residual_shapes(module, positions):
    tokens = next(n for n in module.graph.nodes if n.op == 'placeholder' and n is not positions)
    time = tokens.meta['val'].shape[0]
    if not isinstance(time, torch.SymInt) or not time.node.expr.is_Symbol:
        return
    symbol, g = time.node.expr, module.graph
    with g.inserting_after(tokens):
        length = g.call_function(torch.ops.aten.sym_size.int, (tokens, 0))
        length.meta['val'] = time
    for node in list(g.nodes):
        if str(node.target) in ('aten.view_as.default', 'aten.reshape_as.default'):
            sizes = []
            with g.inserting_before(node):
                for axis, size in enumerate(node.args[1].meta['val'].shape):
                    if type(size) is not int:
                        dim = g.call_function(torch.ops.aten.sym_size.int, (node.args[1], axis))
                        dim.meta['val'], size = size, dim
                    sizes.append(size)
            node.target = torch.ops.aten.view.default if str(node.target) == 'aten.view_as.default' else torch.ops.aten.reshape.default
            node.args = (node.args[0], sizes)
    for node in list(g.nodes):
        if node is length or str(node.target) != 'aten.sym_size.int' or not isinstance((size := node.meta.get('val')), torch.SymInt):
            continue
        expr = size.node.expr.expand()
        coeff, offset = expr.coeff(symbol), expr.subs(symbol, 0)
        if not coeff.is_Integer or not offset.is_Integer or expr != coeff * symbol + offset:
            continue
        with g.inserting_before(node):
            replacement = length if coeff == 1 else g.call_function(operator.mul, (length, int(coeff)))
            if offset:
                replacement = g.call_function(operator.add, (replacement, int(offset)))
            replacement.meta['val'] = size
        node.replace_all_uses_with(replacement)
        g.erase_node(node)
    g.eliminate_dead_code()

def lower_histories(graph, specs, positions, *, max_length, allow_unverified_numerics=False):
    if not allow_unverified_numerics or positions is None:
        return
    _expand_residual_attention(graph)
    _normalize_residual_shapes(graph, positions)
    for node in list(graph.graph.nodes):
        boundary = history_region(graph, node, max_length)
        if boundary is None or not boundary[1]['frontier']:
            continue
        program, detail = boundary
        frontier, axes = tuple(detail['frontier']), detail['frontier_axes']
        count = len(frontier)
        newest_set = {i for i, n in enumerate(frontier) if program.demand.get(n) == ('newest', 1)}
        if len(newest_set) >= count:
            newest_set = set()
        while True:
            try:
                contraction, extra = current_output_graph(program, dynamic_block=True, newest_indices=newest_set, as_module=False)
                break
            except _NewestDemandError as err:
                newest_set.discard(err.index)
        retained_indices = [i for i in range(count) if i not in newest_set]
        if not retained_indices:
            contraction, extra = current_output_graph(program, dynamic_block=True, as_module=False)
            retained_indices = list(range(count))
        ret_map, band = {idx: pos for pos, idx in enumerate(retained_indices)}, program.band
        window = int(band) if (band is not None and 0 < int(band) < max_length) else None
        buf_rows, n_ret = (window if window is not None else max_length), len(retained_indices)
        shapes = [(buf_rows, *[d for i, d in enumerate(frontier[idx].meta['val'].shape) if i != axes[idx]]) for idx in retained_indices]
        _reject(any(type(d) is not int for shape in shapes for d in shape), 'history cache requires fixed non-token dimensions')
        args = [*(f's{r}' for r in range(n_ret)), 'length', *(f'x{i}' for i in range(count)), *(f'e{i}' for i in range(len(extra)))]
        lines = [f'def forward(self, {", ".join(args)}):', '    n = int(length.item())', f'    if not 0 <= n < {max_length}:',
                 "        raise ValueError('history request exceeds its allocated prefix capacity')"]
        slot = f'n % {buf_rows}' if window is not None else 'n'
        for r, idx in enumerate(retained_indices):
            lines += [f'    s{r} = s{r}.clone()', f'    s{r}[{slot}].copy_(x{idx})']
        if window is not None:
            lines.append(f'    _head = (n + 1) % {buf_rows}')
        operands = []
        for i in range(count):
            r = ret_map.get(i)
            if r is None:
                operands.append(f'x{i}.unsqueeze(0).movedim(0, {axes[i]})')
            elif window is not None:
                lines.append(f'    _v{r} = s{r}[:n+1] if n + 1 <= {buf_rows} else (s{r} if _head == 0 else torch.cat((s{r}[_head:], s{r}[:_head]), dim=0))')
                operands.append(f'_v{r}.movedim(0, {axes[i]})')
            else:
                operands.append(f's{r}[:n+1].movedim(0, {axes[i]})')
        operands += ['1', *(f'e{i}' for i in range(len(extra)))]
        lines += [f'    output = _contraction(self, {", ".join(operands)})', f'    output = output.select({detail["output_axis"]}, 0)',
                  '    if not bool(torch.isfinite(output).all()):', "        raise ArithmeticError('nonfinite history contraction output')",
                  f'    return ({", ".join(f"s{r}" for r in range(n_ret))}, length + 1, output)']
        code = contraction.python_code('self').src.replace('def forward(', 'def _contraction(', 1) + '\n\n' + '\n'.join(lines) + '\n'
        ns = dict(torch=torch, device=torch.device, inf=float('inf'), nan=float('nan'))
        exec(code, ns)
        body = nn.Module()
        body.forward, body.code = ns['forward'].__get__(body, nn.Module), code
        history_sdpa = _certify_history_sdpa(program, contraction, frontier, axes, retained_indices,
                                             detail['output_axis'], extra, window, ns['_contraction'])
        index, state_shapes = len(specs), [list(s) for s in shapes] + [[1]]
        dtypes = [str(frontier[idx].meta['val'].dtype).removeprefix('torch.') for idx in retained_indices] + ['int64']
        out_val = node.meta['val'].movedim(detail['output_axis'], 0)
        out_tail = list(out_val.shape[1:])
        spec_entry = dict(kind='recurrence', source='', node=node.name, body=code, state_shapes=state_shapes, state_dtypes=dtypes,
                          history_capacity=buf_rows, history_max_length=max_length, history_window=window,
                          history_retained=list(retained_indices), history_recompute='current-output',
                          history_axes=list(axes), history_output_axis=detail['output_axis'], history_dynamic_block=True,
                          **({'output_shape_tail': out_tail, 'output_dtype': str(out_val.dtype).removeprefix('torch.')}
                             if all(type(d) is int for d in out_tail) else {}),
                          **({'history_sdpa': history_sdpa} if history_sdpa is not None else {}))
        ref = _rk.ScanReference(body, n_ret + 1, state_shapes=state_shapes, state_dtypes=dtypes)
        ref._history_meta = _rk.build_history_meta(ns['_contraction'], buf_rows, tuple(axes), detail['output_axis'],
                                                   retained=retained_indices, window=window, max_length=max_length, sdpa=history_sdpa)
        def _make_hist_init(g, _f=frontier, _ret=retained_indices, _sh=shapes):
            inits = []
            for r, idx in enumerate(_ret):
                n = g.call_function(torch.ops.aten.new_zeros.default, (_f[idx], _sh[r]))
                n.meta['val'] = _f[idx].meta['val'].new_zeros(_sh[r])
                inits.append(n)
            cnt = g.call_function(torch.ops.aten.new_zeros.default, (_f[0], [1]), {'dtype': torch.int64})
            cnt.meta['val'] = _f[0].meta['val'].new_zeros((1,), dtype=torch.int64)
            inits.append(cnt)
            return inits
        _rk._install_scan_node(
            graph, specs, positions, node, ref, spec_entry, _make_hist_init,
            frontier, axes, detail['output_axis'], extra=extra, out_val=out_val, erase=True,
        )
    graph.graph.eliminate_dead_code()

