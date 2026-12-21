"""Extended IR-general peephole fusion matchers and runtime wrappers (Layer 1).

Matches general RMSNorm variants (`rsqrt` or `pow(-0.5)`, standard or FP32-weight-multiply
before downcast) and GeGLU variants (fused `aten.gelu` or decomposed tanh-approximate GELU).
"""
import math

import torch
import torch.nn.functional as F
from torch.fx import Node

import infergen.kernels as _kernels
from infergen.compiler.program.context import FLOAT_DTYPES

_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_CUBIC = 0.044715


def _rms_norm_ext(x, weight, eps, weight_offset=0.0, fp32_weight_mul=False):
    if x.is_cuda:
        return _kernels.native_rms_norm_ext(x, weight, eps, weight_offset, fp32_weight_mul)
    xf = x.to(torch.float32)
    norm = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    if weight is None:
        return norm.to(x.dtype)
    if fp32_weight_mul:
        wf = weight.to(torch.float32) + weight_offset if weight_offset != 0.0 else weight.to(torch.float32)
        return (norm * wf).to(x.dtype)
    return norm.to(x.dtype) * weight


def _add_rms_norm_ext(x, res, weight, eps, weight_offset=0.0, fp32_weight_mul=False):
    if x.is_cuda and res.is_cuda:
        return _kernels.native_add_rms_norm_ext(x, res, weight, eps, weight_offset, fp32_weight_mul)
    s = x + res
    return s, _rms_norm_ext(s, weight, eps, weight_offset, fp32_weight_mul)


def _geglu(gate, up, approx_tanh=True):
    if gate.is_cuda and up.is_cuda:
        return _kernels.native_geglu(gate, up, approx_tanh)
    return F.gelu(gate, approximate='tanh' if approx_tanh else 'none') * up


def _other_binop_arg(node, known):
    if len(node.args) != 2:
        return None
    if node.args[0] is known:
        return node.args[1]
    return node.args[0] if node.args[1] is known else None


def _is_unit_add(region, node, *, allow_scalar=False):
    ops = ('aten.add.Tensor', 'aten.add.Scalar') if allow_scalar else ('aten.add.Tensor',)
    return (region.op_name(node) in ops and len(node.args) == 2
            and set(node.kwargs) <= {'alpha'} and node.kwargs.get('alpha', 1) == 1)


def _square_source(region, node):
    if node.kwargs:
        return None
    op = region.op_name(node)
    if op == 'aten.square.default' and len(node.args) == 1:
        return node.args[0]
    if op == 'aten.pow.Tensor_Scalar' and len(node.args) == 2 and node.args[1] in (2, 2.0):
        return node.args[0]
    if op == 'aten.mul.Tensor' and len(node.args) == 2 and node.args[0] is node.args[1]:
        return node.args[0]
    return None


def _match_scalar_arg(node, expected_val, tol=1e-6):
    """If node is binary op(tensor_node, scalar) with scalar ~= expected_val, return tensor_node."""
    if len(node.args) != 2:
        return None
    a0, a1 = node.args
    if isinstance(a0, Node) and isinstance(a1, (int, float)) and not isinstance(a1, bool):
        if abs(float(a1) - expected_val) <= tol:
            return a0
    elif isinstance(a1, Node) and isinstance(a0, (int, float)) and not isinstance(a0, bool):
        if abs(float(a0) - expected_val) <= tol:
            return a1
    return None


def _match_rms_core(region, inv_n, sched_kind, consumers, sole_local):
    inv_op = region.op_name(inv_n)
    if inv_op == 'aten.rsqrt.default' and len(inv_n.args) == 1 and isinstance(inv_n.args[0], Node):
        add_n = inv_n.args[0]
    elif (inv_op == 'aten.pow.Tensor_Scalar' and len(inv_n.args) == 2
          and isinstance(inv_n.args[0], Node) and isinstance(inv_n.args[1], (int, float))
          and not isinstance(inv_n.args[1], bool) and float(inv_n.args[1]) == -0.5):
        add_n = inv_n.args[0]
    else:
        return None
    if (sched_kind.get(add_n) != 'local' or consumers.get(add_n) != {inv_n}
            or not _is_unit_add(region, add_n, allow_scalar=True)):
        return None
    a0, a1 = add_n.args
    if isinstance(a0, Node) and isinstance(a1, (int, float)) and not isinstance(a1, bool):
        mean_n, eps = a0, float(a1)
    elif isinstance(a1, Node) and isinstance(a0, (int, float)) and not isinstance(a0, bool):
        mean_n, eps = a1, float(a0)
    else:
        return None
    if not (eps > 0.0 and math.isfinite(eps)):
        return None
    if (sched_kind.get(mean_n) != 'local' or consumers.get(mean_n) != {add_n}
            or region.op_name(mean_n) != 'aten.mean.dim' or len(mean_n.args) < 2
            or not isinstance(sq_n := mean_n.args[0], Node) or not set(mean_n.kwargs) <= {'keepdim', 'dtype'}):
        return None
    dims = mean_n.args[1]
    keepdim = mean_n.args[2] if len(mean_n.args) > 2 else mean_n.kwargs.get('keepdim', False)
    sq_val = sq_n.meta.get('val')
    m_dtype = mean_n.kwargs.get('dtype')
    if (keepdim is not True or not isinstance(sq_val, torch.Tensor) or sq_val.ndim < 1
            or not isinstance(dims, (list, tuple)) or len(dims) != 1 or type(dims[0]) is not int
            or dims[0] % sq_val.ndim != sq_val.ndim - 1 or (m_dtype is not None and m_dtype != sq_val.dtype)):
        return None
    if sched_kind.get(sq_n) != 'local' or consumers.get(sq_n) != {mean_n}:
        return None
    work_n = _square_source(region, sq_n)
    if work_n is None:
        return None
    work_val = work_n.meta.get('val') if isinstance(work_n, Node) else None
    if not isinstance(work_val, torch.Tensor) or work_val.ndim < 1 or type(width := work_val.shape[-1]) is not int or width <= 0:
        return None
    mul_norm_n = sole_local(inv_n)
    if (mul_norm_n is None or region.op_name(mul_norm_n) != 'aten.mul.Tensor'
            or len(mul_norm_n.args) != 2 or mul_norm_n.kwargs
            or mul_norm_n.args not in ((work_n, inv_n), (inv_n, work_n))):
        return None
    mn_val = mul_norm_n.meta.get('val')
    if not isinstance(mn_val, torch.Tensor) or mn_val.shape != work_val.shape or mn_val.dtype != work_val.dtype:
        return None
    return add_n, mean_n, sq_n, work_n, work_val, width, mul_norm_n, eps


def _resolve_rms_casts(region, work_n, work_val, sq_n, mul_norm_n, width, consumers, sole_local, cast_src):
    upcast_n = None
    downcast_n = None
    wmul_n = None
    weight_n = None
    fp32_wmul = False
    cand_x = None
    if (work_val.dtype == torch.float32 and consumers.get(work_n) == {sq_n, mul_norm_n}
            and (cx := cast_src(work_n, torch.float32, work_val.device)) is not None
            and isinstance(cval := cx.meta.get('val'), torch.Tensor)
            and cval.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and cval.shape == work_val.shape and cval.device == work_val.device):
        cand_x = cx
        cand_val = cval
    if cand_x is not None:
        upcast_n = work_n
        x_n = cand_x
        x_val = cand_val
        if cand_val.dtype != torch.float32:
            nxt = sole_local(mul_norm_n)
            if nxt is not None and cast_src(nxt, cand_val.dtype, cand_val.device) is mul_norm_n:
                downcast_n = nxt
                normed_n = downcast_n
                out_n = normed_n
            elif (nxt is not None and region.op_name(nxt) == 'aten.mul.Tensor'
                  and len(nxt.args) == 2 and not nxt.kwargs):
                other = _other_binop_arg(nxt, mul_norm_n)
                w_val = other.meta.get('val') if isinstance(other, Node) else None
                dc = sole_local(nxt)
                if (isinstance(w_val, torch.Tensor) and w_val.ndim == 1 and w_val.shape == (width,)
                        and w_val.dtype == torch.float32 and w_val.device == x_val.device
                        and dc is not None and cast_src(dc, cand_val.dtype, cand_val.device) is nxt):
                    wmul_n = nxt
                    downcast_n = dc
                    out_n = dc
                    weight_n = other
                    fp32_wmul = True
                    normed_n = mul_norm_n
                else:
                    return None
            else:
                return None
        else:
            normed_n = mul_norm_n
            out_n = normed_n
    else:
        if work_val.dtype not in (torch.float32, torch.float64):
            return None
        x_n = work_n
        x_val = work_val
        normed_n = mul_norm_n
        out_n = normed_n
    return upcast_n, downcast_n, wmul_n, x_n, x_val, normed_n, out_n, weight_n, fp32_wmul


def _attach_rms_post_weight(region, normed_n, x_val, width, core, sched_idx, sole_local):
    wm = sole_local(normed_n)
    if wm is None or region.op_name(wm) != 'aten.mul.Tensor' or len(wm.args) != 2 or wm.kwargs:
        return normed_n, None
    other = _other_binop_arg(wm, normed_n)
    w_val = other.meta.get('val') if isinstance(other, Node) else None
    wm_val = wm.meta.get('val')
    if (isinstance(w_val, torch.Tensor) and w_val.ndim == 1 and w_val.shape == (width,)
            and w_val.dtype == x_val.dtype and w_val.device == x_val.device
            and isinstance(wm_val, torch.Tensor) and wm_val.shape == x_val.shape and wm_val.dtype == x_val.dtype
            and other not in core and (other not in sched_idx or sched_idx[other] < sched_idx[wm])):
        return wm, other
    return normed_n, None


def _match_rms_norm_nodes(
    region, schedule, sched_kind, sched_idx, consumers, sole_local, cast_src,
    claimed, skip, fused,
):
    """Match standard and FP32-weight-multiplied RMSNorm subgraphs (rsqrt or pow(-0.5)).

    Returns list of (out_n, x_n, width, weight_n, eps, w_offset, fp32_wmul, rms_nodes).
    """
    rms_entries = []
    for kind, inv_n, _, _ in schedule:
        if kind != 'local' or inv_n in claimed or inv_n.kwargs:
            continue
        core_match = _match_rms_core(region, inv_n, sched_kind, consumers, sole_local)
        if core_match is None:
            continue
        add_n, mean_n, sq_n, work_n, work_val, width, mul_norm_n, eps = core_match
        resolved = _resolve_rms_casts(region, work_n, work_val, sq_n, mul_norm_n, width, consumers, sole_local, cast_src)
        if resolved is None:
            continue
        upcast_n, downcast_n, wmul_n, x_n, x_val, normed_n, out_n, weight_n, fp32_wmul = resolved
        core = {n for n in (upcast_n, sq_n, mean_n, add_n, inv_n, mul_norm_n, wmul_n, downcast_n) if n is not None}
        if not fp32_wmul:
            out_n, weight_n = _attach_rms_post_weight(region, normed_n, x_val, width, core, sched_idx, sole_local)
        elif weight_n in core or (weight_n in sched_idx and sched_idx[weight_n] >= sched_idx[out_n]):
            continue
        swallowed = core - {out_n}
        if (x_n in swallowed or (x_n in sched_idx and sched_idx[x_n] >= sched_idx[out_n])
                or not (swallowed | {out_n}).isdisjoint(claimed)):
            continue
        claimed.update(swallowed)
        claimed.add(out_n)
        skip.update(swallowed)
        if fp32_wmul:
            fused[out_n] = ('rms_norm_ext', x_n, width, weight_n, eps, 0.0, True)
        else:
            fused[out_n] = ('rms_norm', x_n, width, weight_n, eps)
        rms_entries.append((out_n, x_n, width, weight_n, eps, 0.0, fp32_wmul, swallowed | {out_n}))
    return rms_entries


def _finish_geglu_mul(
    region, act_n, g_n, g_val, swallowed, approx_tanh,
    sched_idx, sole_local, claimed, skip, fused, add_rms_sum_nodes,
):
    mul_n = sole_local(act_n)
    if (mul_n is None or mul_n in claimed or region.op_name(mul_n) != 'aten.mul.Tensor'
            or len(mul_n.args) != 2 or mul_n.kwargs):
        return
    other = _other_binop_arg(mul_n, act_n)
    if not isinstance(other, Node) or other is act_n or (other in skip and other not in add_rms_sum_nodes):
        return
    m_val, o_val = mul_n.meta.get('val'), other.meta.get('val')
    if (not isinstance(m_val, torch.Tensor) or not isinstance(o_val, torch.Tensor)
            or g_val.shape != o_val.shape or g_val.shape != m_val.shape
            or g_val.dtype != o_val.dtype or g_val.dtype != m_val.dtype
            or g_n in swallowed or other in swallowed
            or (g_n in sched_idx and sched_idx[g_n] >= sched_idx[mul_n])
            or (other in sched_idx and sched_idx[other] >= sched_idx[mul_n])
            or not (swallowed | {mul_n}).isdisjoint(claimed)):
        return
    claimed.update(swallowed)
    claimed.add(mul_n)
    skip.update(swallowed)
    fused[mul_n] = ('geglu', g_n, other, approx_tanh)


def _match_geglu_nodes(
    region, schedule, sched_kind, sched_idx, consumers, sole_local,
    claimed, skip, fused, add_rms_sum_nodes,
):
    """Match GeGLU subgraphs: both aten.gelu.default * u and decomposed tanh-GELU * u."""
    # 1. Fused aten.gelu.default(g, approximate='none'|'tanh') * u
    for kind, gelu_n, _, _ in schedule:
        if (kind != 'local' or gelu_n in claimed or region.op_name(gelu_n) != 'aten.gelu.default'
                or len(gelu_n.args) != 1 or not set(gelu_n.kwargs) <= {'approximate'}
                or not isinstance(g_n := gelu_n.args[0], Node)):
            continue
        approx = gelu_n.kwargs.get('approximate', 'none')
        if approx not in ('none', 'tanh'):
            continue
        g_val = g_n.meta.get('val')
        if not isinstance(g_val, torch.Tensor) or g_val.dtype not in FLOAT_DTYPES:
            continue
        if g_n in skip and g_n not in add_rms_sum_nodes:
            continue
        _finish_geglu_mul(
            region, gelu_n, g_n, g_val, {gelu_n}, approx == 'tanh',
            sched_idx, sole_local, claimed, skip, fused, add_rms_sum_nodes,
        )

    # 2. Decomposed tanh-approx GELU: 0.5 * g * (1 + tanh(sqrt(2/pi) * (g + 0.044715 * g^3))) * u
    for kind, tanh_n, _, _ in schedule:
        if (kind != 'local' or tanh_n in claimed or region.op_name(tanh_n) != 'aten.tanh.default'
                or len(tanh_n.args) != 1 or tanh_n.kwargs or not isinstance(scaled_n := tanh_n.args[0], Node)):
            continue
        if (sched_kind.get(scaled_n) != 'local' or scaled_n in claimed or consumers.get(scaled_n) != {tanh_n}
                or region.op_name(scaled_n) not in ('aten.mul.Tensor', 'aten.mul.Scalar') or scaled_n.kwargs):
            continue
        inner_add_n = _match_scalar_arg(scaled_n, _SQRT_2_OVER_PI, tol=1e-4)
        if (inner_add_n is None or sched_kind.get(inner_add_n) != 'local' or inner_add_n in claimed
                or consumers.get(inner_add_n) != {scaled_n} or not _is_unit_add(region, inner_add_n)):
            continue
        ia0, ia1 = inner_add_n.args
        if not (isinstance(ia0, Node) and isinstance(ia1, Node)):
            continue
        g_n = c_mul_n = pow3_n = None
        for cand_g, cand_cm in ((ia0, ia1), (ia1, ia0)):
            if (sched_kind.get(cand_cm) == 'local' and cand_cm not in claimed
                    and consumers.get(cand_cm) == {inner_add_n}
                    and region.op_name(cand_cm) in ('aten.mul.Tensor', 'aten.mul.Scalar') and not cand_cm.kwargs):
                p3 = _match_scalar_arg(cand_cm, _GELU_CUBIC, tol=1e-6)
                if (p3 is not None and sched_kind.get(p3) == 'local' and p3 not in claimed
                        and consumers.get(p3) == {cand_cm}
                        and region.op_name(p3) == 'aten.pow.Tensor_Scalar' and not p3.kwargs
                        and len(p3.args) == 2 and p3.args[0] is cand_g
                        and isinstance(p3.args[1], (int, float)) and not isinstance(p3.args[1], bool)
                        and float(p3.args[1]) == 3.0):
                    g_n, c_mul_n, pow3_n = cand_g, cand_cm, p3
                    break
        if g_n is None:
            continue
        g_val = g_n.meta.get('val')
        if (not isinstance(g_val, torch.Tensor) or g_val.dtype not in FLOAT_DTYPES
                or (g_n in skip and g_n not in add_rms_sum_nodes)):
            continue
        one_p_n = sole_local(tanh_n)
        if (one_p_n is None or one_p_n in claimed
                or not _is_unit_add(region, one_p_n, allow_scalar=True)
                or _match_scalar_arg(one_p_n, 1.0, tol=1e-6) is not tanh_n):
            continue

        # Match either (0.5 * g) * one_p, g * (0.5 * one_p), or 0.5 * (g * one_p).
        gelu_out_n = None
        extra_nodes = set()
        nxt1 = sole_local(one_p_n)
        if nxt1 is None or nxt1 in claimed or nxt1.kwargs:
            continue
        nxt1_op = region.op_name(nxt1)
        if nxt1_op == 'aten.mul.Tensor' and len(nxt1.args) == 2:
            o1 = _other_binop_arg(nxt1, one_p_n)
            if isinstance(o1, Node):
                if (sched_kind.get(o1) == 'local' and o1 not in claimed and consumers.get(o1) == {nxt1}
                        and region.op_name(o1) in ('aten.mul.Tensor', 'aten.mul.Scalar') and not o1.kwargs
                        and _match_scalar_arg(o1, 0.5, tol=1e-6) is g_n):
                    gelu_out_n = nxt1
                    extra_nodes.add(o1)
                elif o1 is g_n:
                    nxt2 = sole_local(nxt1)
                    if (nxt2 is not None and nxt2 not in claimed and not nxt2.kwargs
                            and region.op_name(nxt2) in ('aten.mul.Tensor', 'aten.mul.Scalar')
                            and _match_scalar_arg(nxt2, 0.5, tol=1e-6) is nxt1):
                        gelu_out_n = nxt2
                        extra_nodes.add(nxt1)
        elif (nxt1_op in ('aten.mul.Tensor', 'aten.mul.Scalar')
              and _match_scalar_arg(nxt1, 0.5, tol=1e-6) is one_p_n):
            nxt2 = sole_local(nxt1)
            if (nxt2 is not None and nxt2 not in claimed and not nxt2.kwargs
                    and region.op_name(nxt2) == 'aten.mul.Tensor' and len(nxt2.args) == 2
                    and nxt2.args in ((g_n, nxt1), (nxt1, g_n))):
                gelu_out_n = nxt2
                extra_nodes.add(nxt1)
        if gelu_out_n is None:
            continue

        swallowed = {pow3_n, c_mul_n, inner_add_n, scaled_n, tanh_n, one_p_n, gelu_out_n} | extra_nodes
        _finish_geglu_mul(
            region, gelu_out_n, g_n, g_val, swallowed, True,
            sched_idx, sole_local, claimed, skip, fused, add_rms_sum_nodes,
        )
