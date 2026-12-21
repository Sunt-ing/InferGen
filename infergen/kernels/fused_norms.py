"""Layer 0 unified fused RMSNorm, gated RMSNorm, and SwiGLU/GeGLU Triton kernels."""
from __future__ import annotations
import torch
import torch.nn.functional as F

from infergen.kernels.device import _HAS_TRITON, device_pdl, eager_fast_ok, tl, triton

if _HAS_TRITON:
    @triton.jit
    def _rms_norm_kernel(
        x_ptr, r_ptr, w_ptr, sum_ptr, out_ptr,
        sx_r, sr_r, ss_r, so_r, eps, w_offset,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
        HAS_RESIDUAL: tl.constexpr, HAS_WEIGHT: tl.constexpr,
        FP32_WEIGHT_MUL: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask, offs64 = offs < D, offs.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        x = tl.load(x_ptr + row * sx_r + offs64, mask=mask, other=0.0)
        if HAS_RESIDUAL:
            r = tl.load(r_ptr + row * sr_r + offs64, mask=mask, other=0.0)
            s = (x.to(tl.float32) + r.to(tl.float32)).to(sum_ptr.dtype.element_ty)
            tl.store(sum_ptr + row * ss_r + offs64, s, mask=mask)
            xf = s.to(tl.float32)
        else:
            xf = x.to(tl.float32)
        norm = xf * tl.math.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
        out_ty = out_ptr.dtype.element_ty
        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs64, mask=mask, other=0.0)
            res = (norm * (w.to(tl.float32) + w_offset)).to(out_ty) if FP32_WEIGHT_MUL else (norm.to(out_ty) * w.to(out_ty))
        else:
            res = norm.to(out_ty)
        tl.store(out_ptr + row * so_r + offs64, res, mask=mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _gated_act_kernel(
        g_ptr, u_ptr, out_ptr, n_elements,
        ACT: tl.constexpr,  # 0 = silu (SwiGLU), 1 = gelu_erf (GeGLU), 2 = gelu_tanh (GeGLU)
        BLOCK: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n_elements
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if ACT == 0:
            act = g * tl.sigmoid(g)
        elif ACT == 2:
            inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
            z = tl.minimum(tl.maximum(inner, -20.0), 20.0)
            e2 = tl.exp(2.0 * z)
            th = tl.where(g != g, g, (e2 - 1.0) / (e2 + 1.0))
            act = 0.5 * g * (1.0 + th)
        else:
            act = 0.5 * g * (1.0 + tl.math.erf(g * 0.7071067811865476))
        tl.store(out_ptr + offs, (act * u).to(out_ptr.dtype.element_ty), mask=mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _gated_rms_norm_kernel(
        y_ptr, z_ptr, w_ptr, out_ptr,
        sy_r, sz_r, so_r, eps, num_groups,
        GROUP_D: tl.constexpr, BLOCK_D: tl.constexpr,
        HAS_WEIGHT: tl.constexpr, WEIGHT_PER_GROUP: tl.constexpr,
        GATE_BEFORE_NORM: tl.constexpr, USE_SILU: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask, offs64 = offs < GROUP_D, offs.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        y = tl.load(y_ptr + pid * sy_r + offs64, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + pid * sz_r + offs64, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(z)
        gate_val = (z * sig) if USE_SILU else sig
        out_ty = out_ptr.dtype.element_ty
        if HAS_WEIGHT:
            w_off = ((pid % num_groups) * GROUP_D + offs64) if WEIGHT_PER_GROUP else offs64
            w = tl.load(w_ptr + w_off, mask=mask, other=0.0)
        if GATE_BEFORE_NORM:
            yg = y * gate_val
            norm = yg * tl.math.rsqrt(tl.sum(yg * yg, axis=0) / GROUP_D + eps)
            res = (norm * w.to(tl.float32)).to(out_ty) if HAS_WEIGHT else norm.to(out_ty)
        else:
            norm = y * tl.math.rsqrt(tl.sum(y * y, axis=0) / GROUP_D + eps)
            if HAS_WEIGHT:
                res = ((w.to(out_ty) * norm.to(out_ty)).to(tl.float32) * gate_val).to(out_ty)
            else:
                res = (norm.to(out_ty).to(tl.float32) * gate_val).to(out_ty)
        tl.store(out_ptr + pid * so_r + offs64, res, mask=mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _launch_rms_norm(
    x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor | None,
    eps: float, weight_offset: float = 0.0, fp32_weight_mul: bool = True,
):
    has_res = residual is not None
    can_triton = (
        _HAS_TRITON and x.is_cuda and x.ndim >= 1 and 0 < x.shape[-1] <= 8192
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (not has_res or (residual.is_cuda and x.shape == residual.shape and x.dtype == residual.dtype))
        and (weight is None or (weight.is_cuda and weight.ndim == 1 and weight.shape[0] == x.shape[-1]
                                and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)))
    )
    if not can_triton:
        s = (x + residual) if has_res else x
        xf = s.to(torch.float32)
        norm = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
        if weight is None:
            out = norm.to(s.dtype)
        elif fp32_weight_mul:
            wf = weight.to(torch.float32) + weight_offset if weight_offset != 0.0 else weight.to(torch.float32)
            out = (norm * wf).to(s.dtype)
        else:
            out = norm.to(s.dtype) * weight
        return (s, out) if has_res else out
    d = int(x.shape[-1])
    rows = x.numel() // d
    if rows == 0:
        return (torch.empty_like(x), torch.empty_like(x)) if has_res else torch.empty_like(x)
    xc = (x if x.is_contiguous() else x.contiguous()).view(rows, d)
    rc = (residual if residual.is_contiguous() else residual.contiguous()).view(rows, d) if has_res else xc
    s_out = torch.empty_like(xc) if has_res else xc
    n_out = torch.empty_like(xc)
    has_w = weight is not None
    wc = (weight if weight.is_contiguous() else weight.contiguous()) if has_w else xc
    block_d = max(16, triton.next_power_of_2(d))
    num_warps = 8 if block_d >= 2048 else (4 if block_d >= 256 else 2)
    use_pdl, pdl_kw = device_pdl(x.device)
    _rms_norm_kernel[(rows,)](
        xc, rc, wc, s_out, n_out,
        xc.stride(0), rc.stride(0) if has_res else 0, s_out.stride(0) if has_res else 0, n_out.stride(0),
        float(eps), float(weight_offset), D=d, BLOCK_D=block_d,
        HAS_RESIDUAL=has_res, HAS_WEIGHT=has_w, FP32_WEIGHT_MUL=bool(fp32_weight_mul),
        LAUNCH_PDL=use_pdl, num_warps=num_warps, **pdl_kw,
    )
    return (s_out.view(x.shape), n_out.view(x.shape)) if has_res else n_out.view(x.shape)


def _launch_gated_act(gate: torch.Tensor, up: torch.Tensor, act_mode: int) -> torch.Tensor:
    if (not _HAS_TRITON or not gate.is_cuda or not up.is_cuda
            or gate.shape != up.shape or gate.dtype != up.dtype
            or gate.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or gate.numel() == 0):
        if act_mode == 0:
            return F.silu(gate) * up
        return F.gelu(gate, approximate=('tanh' if act_mode == 2 else 'none')) * up
    gc = gate if gate.is_contiguous() else gate.contiguous()
    uc = up if up.is_contiguous() else up.contiguous()
    out = torch.empty_like(gc)
    n = gc.numel()
    block = 1024 if n >= 1024 else max(64, triton.next_power_of_2(n))
    use_pdl, pdl_kw = device_pdl(gc.device)
    _gated_act_kernel[(triton.cdiv(n, block),)](
        gc, uc, out, n, ACT=act_mode, BLOCK=block, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out


def _launch_gated_rms_norm(y, gate, weight, eps, group_size, gate_before_norm, use_silu, out_dtype):
    if (not _HAS_TRITON or not y.is_cuda or not gate.is_cuda
            or y.numel() != gate.numel() or group_size <= 0 or group_size > 8192
            or y.numel() % group_size != 0
            or out_dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        yf, zf = y.float().reshape(-1, group_size), gate.float().reshape(-1, group_size)
        gv = F.silu(zf) if use_silu else zf.sigmoid()
        if gate_before_norm:
            yg = yf * gv
            res = (yg * torch.rsqrt((yg * yg).mean(dim=-1, keepdim=True) + eps)).reshape(y.shape)
            return (res * weight.float() if weight is not None else res).to(out_dtype)
        norm_dt = (yf * torch.rsqrt((yf * yf).mean(dim=-1, keepdim=True) + eps)).to(out_dtype)
        if weight is not None:
            norm_dt = norm_dt * weight.to(out_dtype)
        return (norm_dt.float() * gv).to(out_dtype).reshape(y.shape)

    rows = y.numel() // group_size
    if rows == 0:
        return torch.empty(y.shape, dtype=out_dtype, device=y.device)
    yc, zc = y.contiguous().view(rows, group_size), gate.contiguous().view(rows, group_size)
    out = torch.empty((rows, group_size), dtype=out_dtype, device=y.device)
    has_w = weight is not None
    if has_w:
        wc = weight.contiguous().view(-1)
        w_per_group = (wc.numel() != group_size)
        num_groups = (wc.numel() // group_size) if w_per_group else 1
    else:
        wc, w_per_group, num_groups = yc, False, 1
    block_d = max(16, triton.next_power_of_2(group_size))
    num_warps = 8 if block_d >= 2048 else (4 if block_d >= 256 else 2)
    use_pdl, pdl_kw = device_pdl(y.device)
    _gated_rms_norm_kernel[(rows,)](
        yc, zc, wc, out, yc.stride(0), zc.stride(0), out.stride(0),
        float(eps), int(num_groups), GROUP_D=group_size, BLOCK_D=block_d,
        HAS_WEIGHT=has_w, WEIGHT_PER_GROUP=w_per_group,
        GATE_BEFORE_NORM=bool(gate_before_norm), USE_SILU=bool(use_silu),
        LAUNCH_PDL=use_pdl, num_warps=num_warps, **pdl_kw,
    )
    return out.view(y.shape)


@torch.library.custom_op('infergen::native_rms_norm_ext', mutates_args=())
def _native_rms_norm_ext_op(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float, fp32_weight_mul: bool,
) -> torch.Tensor:
    return _launch_rms_norm(x, None, weight, eps, weight_offset, fp32_weight_mul)


@_native_rms_norm_ext_op.register_fake
def _native_rms_norm_ext_fake(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float, fp32_weight_mul: bool,
) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op('infergen::native_add_rms_norm_ext', mutates_args=())
def _native_add_rms_norm_ext_op(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor | None,
    eps: float, weight_offset: float, fp32_weight_mul: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _launch_rms_norm(x, residual, weight, eps, weight_offset, fp32_weight_mul)


@_native_add_rms_norm_ext_op.register_fake
def _native_add_rms_norm_ext_fake(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor | None,
    eps: float, weight_offset: float, fp32_weight_mul: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.custom_op('infergen::native_geglu', mutates_args=())
def _native_geglu_op(gate: torch.Tensor, up: torch.Tensor, approx_tanh: bool) -> torch.Tensor:
    return _launch_gated_act(gate, up, 2 if approx_tanh else 1)


@_native_geglu_op.register_fake
def _native_geglu_fake(gate: torch.Tensor, up: torch.Tensor, approx_tanh: bool) -> torch.Tensor:
    return torch.empty_like(gate)


@torch.library.custom_op('infergen::native_gated_rms_norm', mutates_args=())
def _native_gated_rms_norm_op(
    y: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor | None,
    eps: float, group_size: int, gate_before_norm: bool, use_silu: bool, out_dtype: torch.dtype,
) -> torch.Tensor:
    return _launch_gated_rms_norm(y, gate, weight, eps, group_size, gate_before_norm, use_silu, out_dtype)


@_native_gated_rms_norm_op.register_fake
def _native_gated_rms_norm_fake(
    y: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor | None,
    eps: float, group_size: int, gate_before_norm: bool, use_silu: bool, out_dtype: torch.dtype,
) -> torch.Tensor:
    return torch.empty(y.shape, dtype=out_dtype, device=y.device)


def native_rms_norm_ext(x, weight, eps, weight_offset=0.0, fp32_weight_mul=False):
    if eager_fast_ok(x):
        return _launch_rms_norm(x, None, weight, float(eps), float(weight_offset), bool(fp32_weight_mul))
    return torch.ops.infergen.native_rms_norm_ext(x, weight, float(eps), float(weight_offset), bool(fp32_weight_mul))


def native_add_rms_norm_ext(x, residual, weight, eps, weight_offset=0.0, fp32_weight_mul=False):
    if eager_fast_ok(x):
        return _launch_rms_norm(x, residual, weight, float(eps), float(weight_offset), bool(fp32_weight_mul))
    return torch.ops.infergen.native_add_rms_norm_ext(
        x, residual, weight, float(eps), float(weight_offset), bool(fp32_weight_mul),
    )


def native_geglu(gate, up, approx_tanh=True):
    if eager_fast_ok(gate):
        return _launch_gated_act(gate, up, 2 if approx_tanh else 1)
    return torch.ops.infergen.native_geglu(gate, up, bool(approx_tanh))


def native_gated_rms_norm(y, gate, weight, eps, group_size, *, gate_before_norm=False, use_silu=True, out_dtype=None):
    dt = y.dtype if out_dtype is None else out_dtype
    if eager_fast_ok(y):
        return _launch_gated_rms_norm(y, gate, weight, float(eps), int(group_size), bool(gate_before_norm), bool(use_silu), dt)
    return torch.ops.infergen.native_gated_rms_norm(
        y, gate, weight, float(eps), int(group_size), bool(gate_before_norm), bool(use_silu), dt,
    )
