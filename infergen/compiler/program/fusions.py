"""Peephole fusions and parallel linear weight fusion."""
from contextlib import nullcontext
import operator

import torch
from torch.fx import Node

from infergen.compiler.program.context import FLOAT_DTYPES
from infergen.compiler.program.banks import _PEEP_EXTERNAL
from infergen.compiler.program.peephole_extra import (
    _add_rms_norm_ext,
    _geglu,
    _is_unit_add,
    _match_geglu_nodes,
    _match_rms_norm_nodes,
    _other_binop_arg,
    _rms_norm_ext,
    _square_source,
)

import infergen.kernels as _kernels  # noqa: F401 - register Layer-0 fused custom ops


def _relu_sq(x):
    if x.is_cuda:
        return _kernels.native_relu_sq(x)
    y = torch.relu(x)
    y.square_()
    return y


def _swiglu(g, u):
    if g.is_cuda and u.is_cuda:
        return _kernels.native_swiglu(g, u)
    y = torch._C._nn.silu(g)
    y.mul_(u)
    return y


def _add_rms_norm(x, res, weight, eps):
    if x.is_cuda and res.is_cuda:
        return _kernels.native_add_rms_norm(x, res, weight, eps)
    s = x + res
    return s, torch.rms_norm(s, (s.shape[-1],), weight, eps)


def _rope_half(x, cos, sin):
    if x.is_cuda and cos.is_cuda and sin.is_cuda:
        return _kernels.native_rope_half(x, cos, sin)
    h = x.shape[-1] // 2
    return (x * cos) + (torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin)


def _emit_peephole(fuse, node, ensure, fresh, lines, node_var, fused_counts=None):
    """Emit codegen lines for a matched peephole fusion entry."""
    kind = fuse[0]
    w_expr = lambda wn: 'None' if wn is None else ensure(wn)
    if kind in ('add_rms_norm', 'add_rms_norm_ext'):
        v_sum, v_norm = fresh(), fresh()
        if kind == 'add_rms_norm':
            _, a_n, b_n, _w, weight_n, eps, sum_n = fuse
            rhs = f'_add_rms_norm({ensure(a_n)}, {ensure(b_n)}, {w_expr(weight_n)}, {eps!r})'
        else:
            _, a_n, b_n, _w, weight_n, eps, w_off, fp32_wm, sum_n = fuse
            rhs = f'_add_rms_norm_ext({ensure(a_n)}, {ensure(b_n)}, {w_expr(weight_n)}, {eps!r}, {w_off!r}, {fp32_wm!r})'
        lines.append(f'    {v_sum}, {v_norm} = {rhs}')
        node_var[sum_n], node_var[node] = v_sum, v_norm
        counts = ('rms_norm', 'add_rms_norm')
    else:
        v = fresh()
        if kind == 'rms_norm':
            rhs, counts = f'_rms_norm({ensure(fuse[1])}, ({fuse[2]},), {w_expr(fuse[3])}, {fuse[4]!r})', ('rms_norm',)
        elif kind == 'rms_norm_ext':
            rhs, counts = f'_rms_norm_ext({ensure(fuse[1])}, {w_expr(fuse[3])}, {fuse[4]!r}, {fuse[5]!r}, {fuse[6]!r})', ('rms_norm',)
        elif kind == 'rope_half':
            rhs, counts = f'_rope_half({ensure(fuse[1])}, {ensure(fuse[2])}, {ensure(fuse[3])})', ('rope_half',)
        elif kind == 'swiglu':
            rhs, counts = f'_swiglu({ensure(fuse[1])}, {ensure(fuse[2])})', ('swiglu',)
        elif kind == 'geglu':
            rhs, counts = f'_geglu({ensure(fuse[1])}, {ensure(fuse[2])}, {fuse[3]!r})', ('geglu',)
        elif kind == 'relu_sq':
            rhs, counts = f'_relu_sq({ensure(fuse[1])})', ('relu_sq',)
        else:
            rhs, counts = f'_silu({ensure(fuse[1])})', ('silu',)
        lines.append(f'    {v} = {rhs}')
        node_var[node] = v
    if fused_counts is not None:
        for ck in counts:
            fused_counts[ck] = fused_counts.get(ck, 0) + 1

def _find_dead_local_and_consumers(program, sched_kind):
    """Backward liveness analysis + consumer table for local schedule nodes."""
    region, schedule = program.region, program.schedule
    live, work = set(), []

    def _enqueue(val):
        if isinstance(val, Node):
            if val not in live:
                live.add(val)
                work.append(val)
        elif isinstance(val, (tuple, list)):
            for item in val:
                _enqueue(item)
        elif isinstance(val, dict):
            for item in val.values():
                _enqueue(item)

    _enqueue(program.output)
    for base_name in program.row_span:
        if (bn := region.nodes.get(base_name)) is not None:
            _enqueue(bn)
    for kind, node, _, detail in schedule:
        if kind == 'local':
            continue
        if kind == 'history':
            _enqueue(detail['frontier'])
        elif kind in ('recurrence', 'summary', 'solve'):
            _enqueue(detail['frontier'])
            if kind == 'solve':
                _enqueue(detail.get('rhs'))
        elif kind in ('prefix_count', 'terminal_selection', 'source_row', 'gated_delta'):
            _enqueue(detail)
        elif kind in ('step_scalar', 'terminal_tail', 'scan'):
            _enqueue(node.all_input_nodes)
            _enqueue(detail)
    while work:
        cur = work.pop()
        k = sched_kind.get(cur)
        if k == 'local' or (k is None and cur.op == 'call_function'):
            for p in cur.all_input_nodes:
                if p not in live:
                    live.add(p)
                    work.append(p)
    dead_local = {n for k, n, _, _ in schedule if k == 'local' and n not in live}

    consumers, non_sched_seen = {}, set()

    def _mark(node, consumer):
        if node in sched_kind:
            consumers.setdefault(node, set()).add(consumer)
        elif node.op == 'call_function' and node not in non_sched_seen:
            non_sched_seen.add(node)
            for p in node.all_input_nodes:
                _mark(p, _PEEP_EXTERNAL)

    _mark(program.output, _PEEP_EXTERNAL)
    for base_name in program.row_span:
        if (bn := region.nodes.get(base_name)) is not None:
            _mark(bn, _PEEP_EXTERNAL)
    for kind, node, _, detail in schedule:
        if kind == 'local':
            if node in dead_local:
                continue
            for p in node.all_input_nodes:
                _mark(p, node)
        elif kind in ('step_scalar', 'terminal_tail'):
            for p in node.all_input_nodes:
                _mark(p, _PEEP_EXTERNAL)
        elif kind == 'history':
            for f in detail['frontier']:
                _mark(f, _PEEP_EXTERNAL)
        elif kind == 'scan':
            _mark(detail.get('source', node.args[0]) if isinstance(detail, dict) else node.args[0], _PEEP_EXTERNAL)
        elif kind in ('prefix_count', 'terminal_selection', 'source_row', 'gated_delta'):
            _mark(detail['source'], _PEEP_EXTERNAL)
        elif kind in ('recurrence', 'summary', 'solve'):
            for f in detail['frontier']:
                _mark(f, _PEEP_EXTERNAL)
            if kind == 'solve':
                _mark(detail['rhs'], _PEEP_EXTERNAL)
    return dead_local, consumers


def _match_add_rms_norm_nodes(region, rms_entries, sched_kind, sched_idx, consumers, dead_local, claimed, skip, fused):
    """Fuse residual aten.add.Tensor + RMSNorm when other sum consumers follow out_n."""
    add_rms_sum_nodes = set()
    for out_n, x_n, width, weight_n, eps, w_off, fp32_wm, rms_nodes in rms_entries:
        if (sched_kind.get(x_n) != 'local' or x_n in claimed or x_n in skip or x_n in fused
                or not _is_unit_add(region, x_n)):
            continue
        a_n, b_n = x_n.args
        if not (isinstance(a_n, Node) and isinstance(b_n, Node)):
            continue
        if (a_n in dead_local or b_n in dead_local
                or (a_n in skip and a_n not in add_rms_sum_nodes)
                or (b_n in skip and b_n not in add_rms_sum_nodes)):
            continue
        a_val, b_val, x_val = a_n.meta.get('val'), b_n.meta.get('val'), x_n.meta.get('val')
        if (not isinstance(a_val, torch.Tensor) or not isinstance(b_val, torch.Tensor)
                or not isinstance(x_val, torch.Tensor) or a_val.ndim < 1 or width > 8192
                or a_val.shape != b_val.shape or a_val.shape != x_val.shape
                or a_val.dtype != b_val.dtype or a_val.dtype != x_val.dtype
                or a_val.dtype not in (torch.float16, torch.bfloat16, torch.float32)
                or a_val.device != b_val.device or a_val.device != x_val.device):
            continue
        other_cons = consumers.get(x_n, set()) - rms_nodes
        if any(
            c is _PEEP_EXTERNAL or c not in sched_idx or sched_idx[c] <= sched_idx[out_n]
            or region.op_name(c) == 'aten.linear.default'
            for c in other_cons
        ):
            continue
        claimed.add(x_n)
        skip.add(x_n)
        add_rms_sum_nodes.add(x_n)
        if fp32_wm:
            fused[out_n] = ('add_rms_norm_ext', a_n, b_n, width, weight_n, eps, w_off, True, x_n)
        else:
            fused[out_n] = ('add_rms_norm', a_n, b_n, width, weight_n, eps, x_n)
    return add_rms_sum_nodes


def _match_half_slices(region, sched_kind, consumers, claimed, neg_hi, s_lo):
    if sched_kind.get(neg_hi) != 'local' or neg_hi in claimed or neg_hi.kwargs:
        return None
    nop = region.op_name(neg_hi)
    if nop == 'aten.neg.default' and len(neg_hi.args) == 1 and isinstance(neg_hi.args[0], Node):
        s_hi = neg_hi.args[0]
    elif nop == 'aten.mul.Scalar' and len(neg_hi.args) == 2 and neg_hi.args[1] in (-1, -1.0) and isinstance(neg_hi.args[0], Node):
        s_hi = neg_hi.args[0]
    else:
        return None
    if (sched_kind.get(s_hi) != 'local' or sched_kind.get(s_lo) != 'local'
            or s_hi in claimed or s_lo in claimed or s_hi.kwargs or s_lo.kwargs
            or consumers.get(s_hi) != {neg_hi}):
        return None
    op_hi, op_lo = region.op_name(s_hi), region.op_name(s_lo)
    if op_hi == 'aten.slice.Tensor' and op_lo == 'aten.slice.Tensor':
        if len(s_hi.args) not in (4, 5) or len(s_lo.args) not in (4, 5):
            return None
        x_n = s_lo.args[0]
        if not isinstance(x_n, Node) or s_hi.args[0] is not x_n:
            return None
        xv = x_n.meta.get('val')
        if not isinstance(xv, torch.Tensor) or xv.ndim < 1 or xv.ndim > 4:
            return None
        d = xv.shape[-1]
        if type(d) is not int or d < 2 or (d & 1) != 0 or d > 1024:
            return None
        half, last = d // 2, xv.ndim - 1
        if (type(s_lo.args[1]) is not int or s_lo.args[1] % xv.ndim != last
                or type(s_hi.args[1]) is not int or s_hi.args[1] % xv.ndim != last):
            return None
        lo_st = 0 if s_lo.args[2] is None else s_lo.args[2]
        lo_en = s_lo.args[3]
        lo_step = 1 if len(s_lo.args) < 5 or s_lo.args[4] is None else s_lo.args[4]
        hi_st = s_hi.args[2]
        hi_en = d if s_hi.args[3] in (None, 9223372036854775807) else s_hi.args[3]
        hi_step = 1 if len(s_hi.args) < 5 or s_hi.args[4] is None else s_hi.args[4]
        if lo_st == 0 and lo_en == half and lo_step == 1 and hi_st == half and hi_en == d and hi_step == 1:
            return x_n, {s_hi, s_lo, neg_hi}
    elif s_hi.target is operator.getitem and s_lo.target is operator.getitem:
        if (len(s_hi.args) == 2 and len(s_lo.args) == 2 and s_hi.args[1] == 1 and s_lo.args[1] == 0
                and isinstance(ch_n := s_lo.args[0], Node) and s_hi.args[0] is ch_n
                and sched_kind.get(ch_n) == 'local' and ch_n not in claimed
                and region.op_name(ch_n) == 'aten.chunk.default' and not ch_n.kwargs
                and len(ch_n.args) >= 2 and ch_n.args[1] == 2 and isinstance(x_n := ch_n.args[0], Node)
                and consumers.get(ch_n) == {s_lo, s_hi}):
            xv = x_n.meta.get('val')
            if isinstance(xv, torch.Tensor) and 1 <= xv.ndim <= 4:
                d = xv.shape[-1]
                ch_dim = ch_n.args[2] if len(ch_n.args) >= 3 else 0
                if type(d) is int and 2 <= d <= 1024 and (d & 1) == 0 and type(ch_dim) is int and ch_dim % xv.ndim == xv.ndim - 1:
                    return x_n, {ch_n, s_hi, s_lo, neg_hi}
    return None


def _match_rope_half_nodes(region, schedule, sched_kind, sched_idx, consumers, sole_local, claimed, skip, fused, add_rms_sum_nodes):
    """Fuse half-split rotary embedding: (x * cos) + (cat((-x[..., h:], x[..., :h]), -1) * sin)."""
    for kind, cat_n, _, _ in schedule:
        if (kind != 'local' or cat_n in claimed or region.op_name(cat_n) != 'aten.cat.default'
                or cat_n.kwargs or not cat_n.args or not isinstance(cat_n.args[0], (list, tuple))
                or len(cat_n.args[0]) != 2):
            continue
        neg_hi, s_lo = cat_n.args[0]
        if not (isinstance(neg_hi, Node) and isinstance(s_lo, Node)):
            continue
        if consumers.get(neg_hi) != {cat_n} or consumers.get(s_lo) != {cat_n}:
            continue
        matched = _match_half_slices(region, sched_kind, consumers, claimed, neg_hi, s_lo)
        if matched is None:
            continue
        x_n, parts = matched
        xv = x_n.meta.get('val')
        cat_dim = cat_n.args[1] if len(cat_n.args) >= 2 else 0
        if (type(cat_dim) is not int or cat_dim % xv.ndim != xv.ndim - 1
                or xv.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            continue
        m_sin = sole_local(cat_n)
        if (m_sin is None or m_sin in claimed or region.op_name(m_sin) != 'aten.mul.Tensor'
                or len(m_sin.args) != 2 or m_sin.kwargs):
            continue
        sin_n = _other_binop_arg(m_sin, cat_n)
        if not isinstance(sin_n, Node):
            continue
        add_out = sole_local(m_sin)
        if add_out is None or add_out in claimed or not _is_unit_add(region, add_out):
            continue
        m_cos = _other_binop_arg(add_out, m_sin)
        if (not isinstance(m_cos, Node) or m_cos in claimed or sched_kind.get(m_cos) != 'local'
                or consumers.get(m_cos) != {add_out}
                or region.op_name(m_cos) != 'aten.mul.Tensor' or len(m_cos.args) != 2 or m_cos.kwargs):
            continue
        cos_n = _other_binop_arg(m_cos, x_n)
        if not isinstance(cos_n, Node):
            continue
        cv, sv, ov = cos_n.meta.get('val'), sin_n.meta.get('val'), add_out.meta.get('val')
        if (not isinstance(cv, torch.Tensor) or not isinstance(sv, torch.Tensor) or not isinstance(ov, torch.Tensor)
                or cv.dtype != xv.dtype or sv.dtype != xv.dtype or ov.dtype != xv.dtype
                or cv.device != xv.device or sv.device != xv.device or ov.shape != xv.shape):
            continue
        try:
            if torch.broadcast_shapes(xv.shape, cv.shape, sv.shape) != tuple(xv.shape):
                continue
        except RuntimeError:
            continue
        swallowed = parts | {cat_n, m_sin, m_cos}
        if (x_n in swallowed or cos_n in swallowed or sin_n in swallowed
                or (x_n in skip and x_n not in add_rms_sum_nodes)
                or (cos_n in skip and cos_n not in add_rms_sum_nodes)
                or (sin_n in skip and sin_n not in add_rms_sum_nodes)
                or any(n in sched_idx and sched_idx[n] >= sched_idx[add_out] for n in (x_n, cos_n, sin_n))
                or not (swallowed | {add_out}).isdisjoint(claimed)):
            continue
        claimed.update(swallowed)
        claimed.add(add_out)
        skip.update(swallowed)
        fused[add_out] = ('rope_half', x_n, cos_n, sin_n)


def _match_activation_fusions(region, schedule, sched_idx, sole_local, claimed, skip, fused):
    """Fuse SiLU (x * sigmoid(x)), SwiGLU (silu(g) * u), and ReLU^2 subgraphs."""
    for kind, sig_n, _, _ in schedule:
        if (kind != 'local' or sig_n in claimed or region.op_name(sig_n) != 'aten.sigmoid.default'
                or len(sig_n.args) != 1 or sig_n.kwargs or not isinstance(x_n := sig_n.args[0], Node)):
            continue
        x_val = x_n.meta.get('val')
        if not isinstance(x_val, torch.Tensor) or x_val.dtype not in FLOAT_DTYPES or x_n in skip:
            continue
        mul_n = sole_local(sig_n)
        if (mul_n is None or mul_n in claimed or region.op_name(mul_n) != 'aten.mul.Tensor'
                or len(mul_n.args) != 2 or mul_n.kwargs
                or mul_n.args not in ((x_n, sig_n), (sig_n, x_n))
                or (x_n in sched_idx and sched_idx[x_n] >= sched_idx[mul_n])):
            continue
        claimed.add(sig_n)
        claimed.add(mul_n)
        skip.add(sig_n)
        fused[mul_n] = ('silu', x_n)

    for kind, act_n, _, _ in schedule:
        if kind != 'local' or act_n in skip:
            continue
        is_fused_silu = (f := fused.get(act_n)) is not None and f[0] == 'silu'
        if is_fused_silu:
            g_n = f[1]
        elif (act_n not in claimed and region.op_name(act_n) == 'aten.silu.default'
              and len(act_n.args) == 1 and not act_n.kwargs and isinstance(g_n := act_n.args[0], Node)):
            g_val = g_n.meta.get('val')
            if not isinstance(g_val, torch.Tensor) or g_val.dtype not in FLOAT_DTYPES or g_n in skip:
                continue
        else:
            continue
        mul_n = sole_local(act_n)
        if (mul_n is None or mul_n in claimed or region.op_name(mul_n) != 'aten.mul.Tensor'
                or len(mul_n.args) != 2 or mul_n.kwargs):
            continue
        other = _other_binop_arg(mul_n, act_n)
        if not isinstance(other, Node) or other is act_n or other in skip:
            continue
        a_val, m_val, o_val = act_n.meta.get('val'), mul_n.meta.get('val'), other.meta.get('val')
        if (not isinstance(a_val, torch.Tensor) or not isinstance(m_val, torch.Tensor) or not isinstance(o_val, torch.Tensor)
                or a_val.shape != m_val.shape or a_val.dtype != m_val.dtype
                or (g_n in sched_idx and sched_idx[g_n] >= sched_idx[mul_n])
                or (other in sched_idx and sched_idx[other] >= sched_idx[mul_n])):
            continue
        if is_fused_silu:
            fused.pop(act_n, None)
        claimed.add(act_n)
        claimed.add(mul_n)
        skip.add(act_n)
        fused[mul_n] = ('swiglu', g_n, other)

    for kind, relu_n, _, _ in schedule:
        if (kind != 'local' or relu_n in claimed or region.op_name(relu_n) != 'aten.relu.default'
                or len(relu_n.args) != 1 or relu_n.kwargs or not isinstance(x_n := relu_n.args[0], Node)):
            continue
        x_val = x_n.meta.get('val')
        if not isinstance(x_val, torch.Tensor) or x_val.dtype not in FLOAT_DTYPES or x_n in skip:
            continue
        sq_n = sole_local(relu_n)
        if sq_n is None or sq_n in claimed or _square_source(region, sq_n) is not relu_n:
            continue
        if x_n in sched_idx and sched_idx[x_n] >= sched_idx[sq_n]:
            continue
        sq_val = sq_n.meta.get('val')
        if not isinstance(sq_val, torch.Tensor) or sq_val.shape != x_val.shape or sq_val.dtype != x_val.dtype:
            continue
        claimed.add(relu_n)
        claimed.add(sq_n)
        skip.add(relu_n)
        fused[sq_n] = ('relu_sq', x_n)


def _peephole_fusions(program):
    """Generic ATen peephole fusion for local RMSNorm, RoPE, SiLU, SwiGLU, GeGLU, and ReLU^2 subgraphs,
    plus backward dead-code elimination of local ops made unreachable by compact history frontiers."""
    region, schedule = program.region, program.schedule
    sched_kind = {n: k for k, n, _, _ in schedule}
    sched_idx = {n: i for i, (_, n, _, _) in enumerate(schedule)}
    dead_local, consumers = _find_dead_local_and_consumers(program, sched_kind)

    def _sole_local(node):
        cs = consumers.get(node)
        if cs is not None and len(cs) == 1:
            c = next(iter(cs))
            if c is not _PEEP_EXTERNAL and sched_kind.get(c) == 'local':
                return c
        return None

    def _cast_src(node, target_dtype, device):
        if sched_kind.get(node) != 'local' or not node.args or not isinstance(node.args[0], Node):
            return None
        op, kw = region.op_name(node), node.kwargs
        if op == 'aten._to_copy.default' and len(node.args) == 1:
            if (kw.get('dtype') == target_dtype and set(kw) <= {'dtype', 'device', 'memory_format', 'layout'}
                    and kw.get('device') in (None, device) and kw.get('layout') in (None, torch.strided)):
                return node.args[0]
        elif op == 'aten.to.dtype' and len(node.args) >= 2 and not kw:
            if node.args[1] == target_dtype and (len(node.args) <= 2 or node.args[2] in (False, None)):
                return node.args[0]
        return None

    claimed, skip, fused = set(dead_local), set(dead_local), {}
    rms_entries = _match_rms_norm_nodes(
        region, schedule, sched_kind, sched_idx, consumers, _sole_local, _cast_src,
        claimed, skip, fused,
    )
    add_rms_sum_nodes = _match_add_rms_norm_nodes(
        region, rms_entries, sched_kind, sched_idx, consumers, dead_local, claimed, skip, fused,
    )
    _match_rope_half_nodes(
        region, schedule, sched_kind, sched_idx, consumers, _sole_local,
        claimed, skip, fused, add_rms_sum_nodes,
    )
    _match_activation_fusions(region, schedule, sched_idx, _sole_local, claimed, skip, fused)
    _match_geglu_nodes(
        region, schedule, sched_kind, sched_idx, consumers, _sole_local,
        claimed, skip, fused, add_rms_sum_nodes,
    )
    return skip, fused


def _weight_stamps(tensors):
    return tuple(
        (0, -1) if t is None else (t.data_ptr(), -1 if t.is_inference() else t._version)
        for t in tensors
    )


def _sync_parallel_linears(entries):
    if not entries:
        return
    for entry in entries:
        w_cat, b_cat, src_ws, src_bs, exp_w_shapes, w_stamps, b_stamps = entry
        cur_w = _weight_stamps(src_ws)
        if cur_w != w_stamps:
            for w, exp_sh in zip(src_ws, exp_w_shapes):
                if tuple(w.shape) != exp_sh or w.dtype != w_cat.dtype or w.device != w_cat.device:
                    raise ValueError('Fused linear source weight metadata changed since capture')
            _cm_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
            with _cm_inf, torch.no_grad():
                torch.cat([w.detach() for w in src_ws], dim=0, out=w_cat)
            entry[5] = cur_w
        if b_cat is not None:
            cur_b = _weight_stamps(src_bs)
            if cur_b != b_stamps:
                for b, exp_sh in zip(src_bs, exp_w_shapes):
                    if b is not None and (tuple(b.shape) != (exp_sh[0],) or b.dtype != b_cat.dtype or b.device != b_cat.device):
                        raise ValueError('Fused linear source bias metadata changed since capture')
                _cm_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
                with _cm_inf, torch.no_grad():
                    torch.cat([
                        (b.detach() if b is not None else torch.zeros(exp_sh[0], dtype=b_cat.dtype, device=b_cat.device))
                        for b, exp_sh in zip(src_bs, exp_w_shapes)
                    ], dim=0, out=b_cat)
                entry[6] = cur_b


def _group_parallel_linear_candidates(program, peep_skip, peep_fused, auto_cuda_budget):
    region = program.region
    groups = {}
    for kind, node, _, _ in program.schedule:
        if kind != 'local' or node in peep_skip or node in peep_fused:
            continue
        if region.op_name(node) != 'aten.linear.default' or node.kwargs or len(node.args) not in (2, 3):
            continue
        x_n, w_n = node.args[0], node.args[1]
        if not (isinstance(x_n, Node) and x_n not in peep_skip and isinstance(w_n, Node)
                and w_n.op == 'placeholder' and w_n.name in region.parameters):
            continue
        w_t = region.parameters[w_n.name]
        if not (isinstance(w_t, torch.Tensor) and w_t.ndim == 2 and (not auto_cuda_budget or w_t.dtype in FLOAT_DTYPES)):
            continue
        b_n = node.args[2] if len(node.args) == 3 else None
        if b_n is None:
            b_t = None
        else:
            if not (isinstance(b_n, Node) and b_n.op == 'placeholder' and b_n.name in region.parameters):
                continue
            b_t = region.parameters[b_n.name]
            if not (isinstance(b_t, torch.Tensor) and b_t.ndim == 1
                    and b_t.shape == (w_t.shape[0],) and b_t.dtype == w_t.dtype and b_t.device == w_t.device):
                continue
        groups.setdefault((x_n, w_t.dtype, w_t.device, int(w_t.shape[1])), []).append((node, w_t, b_t))

    candidates = []
    for (x_n, dtype, device, _in_f), items in groups.items():
        if len(items) < 2:
            continue
        w_key = (
            tuple(w.data_ptr() for _, w, _ in items),
            tuple(0 if b is None else b.data_ptr() for _, _, b in items),
            dtype,
            device,
        )
        n_bytes = sum(w.numel() * w.element_size() for _, w, _ in items)
        if any(b is not None for _, _, b in items):
            n_bytes += sum(int(w.shape[0]) * dtype.itemsize for _, w, _ in items)
        candidates.append((n_bytes, w_key, x_n, dtype, device, items))
    candidates.sort(key=lambda c: c[0])
    return candidates


def _estimate_cuda_kv_need(program):
    kv_need_by_dev = {}
    if not (program.max_length is not None and program.max_length > 0):
        return kv_need_by_dev
    region = program.region
    for fname, consumers in program.frontier_consumers.items():
        if not any(getattr(p, 'band', None) is None and p.demand.get(fr, ('prefix', 0))[0] == 'prefix'
                   for fr, p in consumers):
            continue
        fnode = region.nodes.get(fname)
        fval = fnode.meta.get('val') if fnode is not None else None
        faxis = program.bank_axes.get(fname)
        if not (isinstance(fval, torch.Tensor) and fval.device.type == 'cuda' and faxis is not None):
            continue
        dev_key = fval.device.index if fval.device.index is not None else torch.cuda.current_device()
        per_row = fval.dtype.itemsize
        for i, d in enumerate(fval.shape):
            if i != faxis:
                if not isinstance(d, int):
                    per_row = 0
                    break
                per_row *= d
        if per_row > 0:
            kv_need_by_dev[dev_key] = kv_need_by_dev.get(dev_key, 0) + per_row * int(program.max_length)
    return kv_need_by_dev


def _materialize_fused_linear_weights(items, dtype, device):
    src_ws = tuple(w for _, w, _ in items)
    w_cat = torch.cat([w.detach() for w in src_ws], dim=0).contiguous()
    if any(b is not None for _, _, b in items):
        src_bs = tuple(b for _, _, b in items)
        b_cat = torch.cat([
            (b.detach() if b is not None else torch.zeros(int(w.shape[0]), dtype=dtype, device=device))
            for w, b in zip(src_ws, src_bs)
        ], dim=0).contiguous()
    else:
        src_bs = None
        b_cat = None
    sync_entry = [
        w_cat, b_cat, src_ws, src_bs,
        tuple(tuple(w.shape) for w in src_ws),
        _weight_stamps(src_ws),
        None if src_bs is None else _weight_stamps(src_bs),
    ]
    return w_cat, b_cat, sync_entry


def _collect_parallel_linears(program, peep_skip, peep_fused, *, max_extra_bytes=None, auto_cuda_budget=False):
    """Fuse >=2 local aten.linear.default nodes sharing the same input and static weights."""
    candidates = _group_parallel_linear_candidates(program, peep_skip, peep_fused, auto_cuda_budget)
    kv_need_by_dev = _estimate_cuda_kv_need(program) if auto_cuda_budget else {}
    lin_leader = {}
    lin_member_skip = set()
    weight_dedup = {}
    sync_entries = []
    cuda_budgets = {}
    cuda_used = {}
    used_bytes = 0
    _cm_inf = torch.inference_mode(False) if torch.is_inference_mode_enabled() else nullcontext()
    with _cm_inf, torch.no_grad():
        for n_bytes, w_key, x_n, dtype, device, items in candidates:
            members = tuple(n for n, _, _ in items)
            sizes = tuple(int(w.shape[0]) for _, w, _ in items)
            cached = weight_dedup.get(w_key)
            if cached is not None:
                w_cat, b_cat = cached
            else:
                if auto_cuda_budget and device.type == 'cuda':
                    dev_key = device.index if device.index is not None else torch.cuda.current_device()
                    if dev_key not in cuda_budgets:
                        free_bytes, _ = torch.cuda.mem_get_info(device)
                        headroom = max(0, free_bytes - kv_need_by_dev.get(dev_key, 0) - 2 * (1024 ** 3))
                        cuda_budgets[dev_key] = min(int(free_bytes * 0.15), 2 * (1024 ** 3), headroom)
                        cuda_used[dev_key] = 0
                    if cuda_used[dev_key] + n_bytes > cuda_budgets[dev_key]:
                        continue
                    cuda_used[dev_key] += n_bytes
                elif max_extra_bytes is not None and used_bytes + n_bytes > max_extra_bytes:
                    continue
                w_cat, b_cat, sync_entry = _materialize_fused_linear_weights(items, dtype, device)
                weight_dedup[w_key] = (w_cat, b_cat)
                sync_entries.append(sync_entry)
                used_bytes += n_bytes
            lin_leader[members[0]] = (x_n, w_cat, b_cat, members, sizes)
            lin_member_skip.update(members[1:])
    return lin_leader, lin_member_skip, used_bytes, sync_entries


def _fuse_parallel_linears(program, peep_skip, peep_fused):
    """Fuse >=2 local aten.linear.default nodes sharing the same input and static weights."""
    cache = getattr(program, '_parallel_linear_cache', None)
    key = (frozenset(peep_skip), frozenset(peep_fused))
    if cache is not None and cache[0] == key:
        return cache[1]
    lin_leader, lin_member_skip, _, sync_entries = _collect_parallel_linears(
        program, peep_skip, peep_fused, auto_cuda_budget=True,
    )
    result = (lin_leader, lin_member_skip)
    program._parallel_linear_cache = (key, result)
    program._parallel_linear_sync = sync_entries
    return result


