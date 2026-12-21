"""Register-resident recurrence and slot-step Triton kernels & custom ops."""
from __future__ import annotations
import torch

from infergen.kernels.device import _HAS_TRITON, contig_1d, device_pdl, tl, triton

if _HAS_TRITON:
    @triton.jit
    def _gd_step(s_tile, q_vec, k_vec, v_vec, g_val, beta_t, VEC_DECAY: tl.constexpr):
        if VEC_DECAY:
            s_tile = s_tile * tl.exp(g_val)[:, None]
        else:
            s_tile = s_tile * tl.exp(g_val)
        pred = tl.sum(s_tile * k_vec[:, None], axis=0)
        delta = (v_vec - pred) * beta_t
        s_tile = s_tile + k_vec[:, None] * delta[None, :]
        return s_tile, tl.sum(s_tile * q_vec[:, None], axis=0)

    @triton.jit
    def _gated_delta_kernel(
        q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, cu_ptr, slot_ids_ptr, state_in_ptr, state_out_ptr, out_ptr,
        sq_0, sq_1, sq_k, sk_0, sk_1, sk_k, sv_0, sv_1, sv_v,
        sg_0, sg_1, sg_k, sb_0, sb_1,
        ssi_0, ssi_k, ssi_v,
        sso_0, sso_1, sso_k, sso_v,
        so_0, so_1, so_v,
        T, HEADS,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        MODE: tl.constexpr,  # 0 = recurrence, 1 = slot_step, 2 = varlen
        VEC_DECAY: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid0, pid_v = tl.program_id(0), tl.program_id(1)
        offs_k = tl.arange(0, BLOCK_K)
        k_mask, offs_k64 = offs_k < DK, offs_k.to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask, offs_v64 = offs_v < DV, offs_v.to(tl.int64)
        kv_mask = k_mask[:, None] & v_mask[None, :]
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        if MODE == 1:
            b64, h64 = (pid0 // HEADS).to(tl.int64), (pid0 % HEADS).to(tl.int64)
            slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
            if slot < 0:
                tl.store(out_ptr + b64 * so_0 + h64 * so_1 + offs_v64 * so_v, tl.zeros((BLOCK_V,), dtype=tl.float32), mask=v_mask)
                if LAUNCH_PDL:
                    tl.extra.cuda.gdc_launch_dependents()
                return
            s_ptrs = state_out_ptr + slot * sso_0 + h64 * sso_1 + offs_k64[:, None] * sso_k + offs_v64[None, :] * sso_v
            s_tile = tl.load(s_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            q_vec = tl.load(q_ptr + b64 * sq_0 + h64 * sq_1 + offs_k64 * sq_k, mask=k_mask, other=0.0).to(tl.float32)
            k_vec = tl.load(k_ptr + b64 * sk_0 + h64 * sk_1 + offs_k64 * sk_k, mask=k_mask, other=0.0).to(tl.float32)
            v_vec = tl.load(v_ptr + b64 * sv_0 + h64 * sv_1 + offs_v64 * sv_v, mask=v_mask, other=0.0).to(tl.float32)
            beta_t = tl.load(beta_ptr + b64 * sb_0 + h64 * sb_1).to(tl.float32)
            if VEC_DECAY:
                g_val = tl.load(g_ptr + b64 * sg_0 + h64 * sg_1 + offs_k64 * sg_k, mask=k_mask, other=0.0).to(tl.float32)
            else:
                g_val = tl.load(g_ptr + b64 * sg_0 + h64 * sg_1).to(tl.float32)
            s_tile, out_vec = _gd_step(s_tile, q_vec, k_vec, v_vec, g_val, beta_t, VEC_DECAY)
            tl.store(s_ptrs, s_tile.to(state_out_ptr.dtype.element_ty), mask=kv_mask)
            tl.store(out_ptr + b64 * so_0 + h64 * so_1 + offs_v64 * so_v, out_vec, mask=v_mask)
        else:
            if MODE == 0:
                base_idx = pid0.to(tl.int64)
                h64, slot = base_idx, 0
                t_lo, t_hi = 0, T
                s_tile = tl.load(
                    state_in_ptr + base_idx * ssi_0 + offs_k64[:, None] * ssi_k + offs_v64[None, :] * ssi_v,
                    mask=kv_mask, other=0.0,
                ).to(tl.float32)
            else:
                seg_id = pid0 // HEADS
                h64 = (pid0 % HEADS).to(tl.int64)
                base_idx = h64
                t_lo = tl.load(cu_ptr + seg_id).to(tl.int32)
                t_hi = tl.load(cu_ptr + seg_id + 1).to(tl.int32)
                slot = tl.load(slot_ids_ptr + seg_id).to(tl.int64)
                s_tile = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)
            q_base, k_base, v_base = q_ptr + base_idx * sq_0, k_ptr + base_idx * sk_0, v_ptr + base_idx * sv_0
            g_base, b_base, o_base = g_ptr + base_idx * sg_0, beta_ptr + base_idx * sb_0, out_ptr + base_idx * so_0
            for t in range(t_lo, t_hi):
                t64 = t.to(tl.int64)
                q_vec = tl.load(q_base + t64 * sq_1 + offs_k64 * sq_k, mask=k_mask, other=0.0).to(tl.float32)
                k_vec = tl.load(k_base + t64 * sk_1 + offs_k64 * sk_k, mask=k_mask, other=0.0).to(tl.float32)
                v_vec = tl.load(v_base + t64 * sv_1 + offs_v64 * sv_v, mask=v_mask, other=0.0).to(tl.float32)
                beta_t = tl.load(b_base + t64 * sb_1).to(tl.float32)
                if VEC_DECAY:
                    g_val = tl.load(g_base + t64 * sg_1 + offs_k64 * sg_k, mask=k_mask, other=0.0).to(tl.float32)
                else:
                    g_val = tl.load(g_base + t64 * sg_1).to(tl.float32)
                s_tile, out_vec = _gd_step(s_tile, q_vec, k_vec, v_vec, g_val, beta_t, VEC_DECAY)
                tl.store(o_base + t64 * so_1 + offs_v64 * so_v, out_vec, mask=v_mask)
            if MODE == 0:
                tl.store(
                    state_out_ptr + base_idx * sso_0 + offs_k64[:, None] * sso_k + offs_v64[None, :] * sso_v,
                    s_tile.to(state_out_ptr.dtype.element_ty), mask=kv_mask,
                )
            elif slot >= 0:
                tl.store(
                    state_out_ptr + slot * sso_0 + h64 * sso_1 + offs_k64[:, None] * sso_k + offs_v64[None, :] * sso_v,
                    s_tile.to(state_out_ptr.dtype.element_ty), mask=kv_mask,
                )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _lightning_kernel(
        q_ptr, k_ptr, v_ptr, slope_ptr, state_in_ptr, state_out_ptr, slot_ids_ptr, out_ptr,
        sq_0, sq_1, sq_k, sk_0, sk_1, sk_k, sv_0, sv_1, sv_v,
        ssi_0, ssi_k, ssi_v,
        sso_0, sso_1, sso_k, sso_v,
        so_0, so_1, so_v,
        T, HEADS,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        SLOT_STEP: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        pid0, pid_v = tl.program_id(0), tl.program_id(1)
        h64 = (pid0 % HEADS).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        k_mask, offs_k64 = offs_k < DK, offs_k.to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask, offs_v64 = offs_v < DV, offs_v.to(tl.int64)
        kv_mask = k_mask[:, None] & v_mask[None, :]
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        if SLOT_STEP:
            b64 = (pid0 // HEADS).to(tl.int64)
            slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
            if slot < 0:
                tl.store(
                    out_ptr + b64 * so_0 + h64 * so_1 + offs_v64 * so_v,
                    tl.zeros((BLOCK_V,), dtype=out_ptr.dtype.element_ty), mask=v_mask,
                )
                if LAUNCH_PDL:
                    tl.extra.cuda.gdc_launch_dependents()
                return
            decay = tl.exp(-tl.load(slope_ptr + h64).to(tl.float32))
            s_ptrs = state_out_ptr + slot * sso_0 + h64 * sso_1 + offs_k64[:, None] * sso_k + offs_v64[None, :] * sso_v
            s_tile = tl.load(s_ptrs, mask=kv_mask, other=0.0).to(tl.float32)
            q_vec = tl.load(q_ptr + b64 * sq_0 + h64 * sq_1 + offs_k64 * sq_k, mask=k_mask, other=0.0).to(tl.float32)
            k_vec = tl.load(k_ptr + b64 * sk_0 + h64 * sk_1 + offs_k64 * sk_k, mask=k_mask, other=0.0).to(tl.float32)
            v_vec = tl.load(v_ptr + b64 * sv_0 + h64 * sv_1 + offs_v64 * sv_v, mask=v_mask, other=0.0).to(tl.float32)
            s_tile = s_tile * decay + k_vec[:, None] * v_vec[None, :]
            out_vec = tl.sum(s_tile * q_vec[:, None], axis=0)
            tl.store(s_ptrs, s_tile.to(state_out_ptr.dtype.element_ty), mask=kv_mask)
            tl.store(out_ptr + b64 * so_0 + h64 * so_1 + offs_v64 * so_v, out_vec.to(out_ptr.dtype.element_ty), mask=v_mask)
        else:
            bh64 = pid0.to(tl.int64)
            decay = tl.exp(-tl.load(slope_ptr + h64).to(tl.float32))
            s_tile = tl.load(
                state_in_ptr + bh64 * ssi_0 + offs_k64[:, None] * ssi_k + offs_v64[None, :] * ssi_v,
                mask=kv_mask, other=0.0,
            ).to(tl.float32)
            q_base, k_base = q_ptr + bh64 * sq_0, k_ptr + bh64 * sk_0
            v_base, o_base = v_ptr + bh64 * sv_0, out_ptr + bh64 * so_0
            for t in range(0, T):
                t64 = t.to(tl.int64)
                q_vec = tl.load(q_base + t64 * sq_1 + offs_k64 * sq_k, mask=k_mask, other=0.0).to(tl.float32)
                k_vec = tl.load(k_base + t64 * sk_1 + offs_k64 * sk_k, mask=k_mask, other=0.0).to(tl.float32)
                v_vec = tl.load(v_base + t64 * sv_1 + offs_v64 * sv_v, mask=v_mask, other=0.0).to(tl.float32)
                s_tile = s_tile * decay + k_vec[:, None] * v_vec[None, :]
                out_vec = tl.sum(s_tile * q_vec[:, None], axis=0)
                tl.store(o_base + t64 * so_1 + offs_v64 * so_v, out_vec.to(out_ptr.dtype.element_ty), mask=v_mask)
            tl.store(
                state_out_ptr + bh64 * sso_0 + offs_k64[:, None] * sso_k + offs_v64[None, :] * sso_v,
                s_tile.to(state_out_ptr.dtype.element_ty), mask=kv_mask,
            )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _ssm_block_scan_kernel(
        x_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, state_in_ptr, state_out_ptr, out_ptr,
        sx_b, sx_t, sx_h, sx_p,
        sdt_b, sdt_t, sdt_h,
        sb_b, sb_t, sb_g, sb_n,
        sc_b, sc_t, sc_g, sc_n,
        ssi_b, ssi_h, ssi_p, ssi_n,
        sso_b, sso_h, sso_p, sso_n,
        so_b, so_t, so_h, so_p,
        T, HEADS,
        HEADS_PER_GROUP: tl.constexpr, P_DIM: tl.constexpr, N_DIM: tl.constexpr,
        BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        bh, pid_p = tl.program_id(0), tl.program_id(1)
        b64, h64 = (bh // HEADS).to(tl.int64), (bh % HEADS).to(tl.int64)
        g64 = ((bh % HEADS) // HEADS_PER_GROUP).to(tl.int64)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask, offs_p64 = offs_p < P_DIM, offs_p.to(tl.int64)
        offs_n = tl.arange(0, BLOCK_N)
        n_mask, offs_n64 = offs_n < N_DIM, offs_n.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        a_val = tl.load(a_ptr + h64).to(tl.float32)
        d_val = tl.load(d_ptr + h64).to(tl.float32)
        s_tile = tl.load(
            state_in_ptr + b64 * ssi_b + h64 * ssi_h + offs_p64[:, None] * ssi_p + offs_n64[None, :] * ssi_n,
            mask=p_mask[:, None] & n_mask[None, :], other=0.0,
        ).to(tl.float32)
        x_base, dt_base = x_ptr + b64 * sx_b + h64 * sx_h, dt_ptr + b64 * sdt_b + h64 * sdt_h
        b_base, c_base = b_ptr + b64 * sb_b + g64 * sb_g, c_ptr + b64 * sc_b + g64 * sc_g
        o_base = out_ptr + b64 * so_b + h64 * so_h
        for t in range(0, T):
            t64 = t.to(tl.int64)
            dt_t = tl.load(dt_base + t64 * sdt_t).to(tl.float32)
            x_vec = tl.load(x_base + t64 * sx_t + offs_p64 * sx_p, mask=p_mask, other=0.0).to(tl.float32)
            b_vec = tl.load(b_base + t64 * sb_t + offs_n64 * sb_n, mask=n_mask, other=0.0).to(tl.float32)
            c_vec = tl.load(c_base + t64 * sc_t + offs_n64 * sc_n, mask=n_mask, other=0.0).to(tl.float32)
            s_tile = s_tile * tl.exp(a_val * dt_t) + (x_vec * dt_t)[:, None] * b_vec[None, :]
            y_vec = tl.sum(s_tile * c_vec[None, :], axis=1) + d_val * x_vec
            tl.store(o_base + t64 * so_t + offs_p64 * so_p, y_vec, mask=p_mask)
        tl.store(
            state_out_ptr + b64 * sso_b + h64 * sso_h + offs_p64[:, None] * sso_p + offs_n64[None, :] * sso_n,
            s_tile, mask=p_mask[:, None] & n_mask[None, :],
        )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _gd_step_pytorch(s, q, k, v, g, beta, vec_decay: bool):
    decay = g.exp().unsqueeze(-1) if vec_decay else g.exp()[..., None, None]
    s = s * decay
    pred = (s * k.unsqueeze(-1)).sum(dim=-2)
    delta = (v - pred) * beta.unsqueeze(-1)
    s = s + k.unsqueeze(-1) * delta.unsqueeze(-2)
    return s, (s * q.unsqueeze(-1)).sum(dim=-2)


def _gd_block_dims(dk: int, dv: int) -> tuple[int, int]:
    return max(16, triton.next_power_of_2(dk)), min(64 if dk <= 128 else 32, max(16, triton.next_power_of_2(dv)))


def _gated_delta_recurrence_triton_impl(q, k, v, g, beta, state, *, vec_decay=False):
    """Fused register-resident Triton recurrence for DeltaStep & KeyDecayStep."""
    B, H, T, dk = q.shape
    dv, bh = v.shape[-1], B * H
    q_c, k_c, v_c = q.reshape(bh, T, dk).contiguous(), k.reshape(bh, T, dk).contiguous(), v.reshape(bh, T, dv).contiguous()
    g_c = (g.reshape(bh, T, dk) if vec_decay else g.reshape(bh, T)).contiguous()
    b_c = beta.reshape(bh, T).contiguous()
    s_in = state.reshape(bh, dk, dv).contiguous()
    s_out = torch.empty((bh, dk, dv), dtype=torch.float32, device=q.device)
    out = torch.empty((bh, T, dv), dtype=torch.float32, device=q.device)
    if T == 0:
        s_out.copy_(s_in)
        return out.reshape(B, H, T, dv), s_out.reshape(B, H, dk, dv)
    block_k, block_v = _gd_block_dims(dk, dv)
    use_pdl, pdl_kw = device_pdl(q.device)
    _gated_delta_kernel[(bh, triton.cdiv(dv, block_v))](
        q_c, k_c, v_c, g_c, b_c, q_c, q_c, s_in, s_out, out,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        v_c.stride(0), v_c.stride(1), v_c.stride(2),
        g_c.stride(0), g_c.stride(1), g_c.stride(2) if vec_decay else 0,
        b_c.stride(0), b_c.stride(1),
        s_in.stride(0), s_in.stride(1), s_in.stride(2),
        s_out.stride(0), 0, s_out.stride(1), s_out.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        int(T), int(H), DK=dk, DV=dv, BLOCK_K=block_k, BLOCK_V=block_v,
        MODE=0, VEC_DECAY=vec_decay, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out.reshape(B, H, T, dv), s_out.reshape(B, H, dk, dv)


@torch.library.custom_op('infergen::native_gated_delta_recurrence', mutates_args=())
def _native_gated_delta_recurrence_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, state: torch.Tensor, vec_decay: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _HAS_TRITON and q.is_cuda and q.shape[-1] <= 256 and v.shape[-1] <= 256:
        return _gated_delta_recurrence_triton_impl(q, k, v, g, beta, state, vec_decay=vec_decay)
    q_f, k_f, v_f = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    g_f, b_f = g.to(torch.float32), beta.to(torch.float32)
    next_state = state.to(torch.float32).clone()
    B, H, T, _ = q_f.shape
    out = torch.empty((B, H, T, v_f.shape[-1]), dtype=torch.float32, device=q.device)
    for t in range(T):
        next_state, out[:, :, t] = _gd_step_pytorch(
            next_state, q_f[:, :, t], k_f[:, :, t], v_f[:, :, t], g_f[:, :, t], b_f[:, :, t], vec_decay,
        )
    return out, next_state


@_native_gated_delta_recurrence_op.register_fake
def _native_gated_delta_recurrence_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, state: torch.Tensor, vec_decay: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=torch.float32),
        state.new_empty(state.shape, dtype=torch.float32),
    )


def gated_delta_recurrence_triton(q, k, v, g, beta, state, *, vec_decay=False):
    """Fused register-resident Triton recurrence for DeltaStep & KeyDecayStep."""
    return torch.ops.infergen.native_gated_delta_recurrence(q, k, v, g, beta, state, bool(vec_decay))


@torch.library.custom_op('infergen::native_gated_delta_slot_step', mutates_args=('state_pool',))
def _native_gated_delta_slot_step_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, state_pool: torch.Tensor, slot_ids: torch.Tensor, vec_decay: bool,
) -> torch.Tensor:
    B, H, dk = q.shape
    dv = v.shape[-1]
    if B == 0:
        return q.new_empty((0, H, dv), dtype=torch.float32)
    if _HAS_TRITON and q.is_cuda and state_pool.is_cuda and dk <= 256 and dv <= 256:
        out = torch.empty((B, H, dv), dtype=torch.float32, device=q.device)
        slot_c = contig_1d(slot_ids)
        block_k, block_v = _gd_block_dims(dk, dv)
        use_pdl, pdl_kw = device_pdl(q.device)
        _gated_delta_kernel[(B * H, triton.cdiv(dv, block_v))](
            q, k, v, g, beta, slot_c, slot_c, state_pool, state_pool, out,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            g.stride(0), g.stride(1), g.stride(2) if vec_decay else 0,
            beta.stride(0), beta.stride(1),
            0, 0, 0,
            state_pool.stride(0), state_pool.stride(1), state_pool.stride(2), state_pool.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            0, int(H), DK=dk, DV=dv, BLOCK_K=block_k, BLOCK_V=block_v,
            MODE=1, VEC_DECAY=vec_decay, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
        )
        return out
    out = torch.zeros((B, H, dv), dtype=torch.float32, device=q.device)
    for b in range(B):
        slot = int(slot_ids[b].item())
        if slot < 0:
            continue
        s, out[b] = _gd_step_pytorch(
            state_pool[slot].to(torch.float32), q[b].to(torch.float32), k[b].to(torch.float32),
            v[b].to(torch.float32), g[b].to(torch.float32), beta[b].to(torch.float32), vec_decay,
        )
        state_pool[slot].copy_(s.to(state_pool.dtype))
    return out


@_native_gated_delta_slot_step_op.register_fake
def _native_gated_delta_slot_step_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, state_pool: torch.Tensor, slot_ids: torch.Tensor, vec_decay: bool,
) -> torch.Tensor:
    return q.new_empty((q.shape[0], q.shape[1], v.shape[-1]), dtype=torch.float32)


@torch.library.custom_op('infergen::native_block_ssm_scan', mutates_args=())
def _native_block_ssm_scan_op(
    x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor,
    B_mat: torch.Tensor, C_mat: torch.Tensor, D_vec: torch.Tensor, state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B_sz, T, H, P = x.shape
    G, N = int(B_mat.shape[2]), int(B_mat.shape[3])
    if T == 0 or B_sz == 0:
        return x.new_empty((B_sz, T, H, P), dtype=torch.float32), state.to(torch.float32).clone()
    if _HAS_TRITON and x.is_cuda and N <= 256 and H % G == 0:
        A_c = contig_1d(A if A.ndim == 1 else A.reshape(H))
        D_c = contig_1d(D_vec if D_vec.ndim == 1 else D_vec.reshape(H))
        s_out = torch.empty((B_sz, H, P, N), dtype=torch.float32, device=x.device)
        out = torch.empty((B_sz, T, H, P), dtype=torch.float32, device=x.device)
        block_n = max(16, triton.next_power_of_2(N))
        block_p = min(64 if N <= 64 else (32 if N <= 128 else 16), max(16, triton.next_power_of_2(P)))
        use_pdl, pdl_kw = device_pdl(x.device)
        _ssm_block_scan_kernel[(B_sz * H, triton.cdiv(P, block_p))](
            x, dt, A_c, B_mat, C_mat, D_c, state, s_out, out,
            x.stride(0), x.stride(1), x.stride(2), x.stride(3),
            dt.stride(0), dt.stride(1), dt.stride(2),
            B_mat.stride(0), B_mat.stride(1), B_mat.stride(2), B_mat.stride(3),
            C_mat.stride(0), C_mat.stride(1), C_mat.stride(2), C_mat.stride(3),
            state.stride(0), state.stride(1), state.stride(2), state.stride(3),
            s_out.stride(0), s_out.stride(1), s_out.stride(2), s_out.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            int(T), int(H), HEADS_PER_GROUP=H // G, P_DIM=P, N_DIM=N,
            BLOCK_P=block_p, BLOCK_N=block_n, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
        )
        return out, s_out
    x_f, dt_f = x.to(torch.float32), dt.to(torch.float32)
    A_f, D_f = A.to(torch.float32).reshape(1, H), D_vec.to(torch.float32).reshape(1, H, 1)
    B_f, C_f = B_mat.to(torch.float32), C_mat.to(torch.float32)
    rep = H // G
    if rep > 1:
        B_f, C_f = B_f.repeat_interleave(rep, dim=2), C_f.repeat_interleave(rep, dim=2)
    s = state.to(torch.float32).clone()
    out = torch.empty((B_sz, T, H, P), dtype=torch.float32, device=x.device)
    for t in range(T):
        xt, dtt = x_f[:, t], dt_f[:, t]
        s = s * torch.exp(A_f * dtt)[..., None, None] + (xt * dtt[..., None])[..., None] * B_f[:, t, :, None, :]
        out[:, t] = (s * C_f[:, t, :, None, :]).sum(dim=-1) + D_f * xt
    return out, s


@_native_block_ssm_scan_op.register_fake
def _native_block_ssm_scan_fake(
    x: torch.Tensor, dt: torch.Tensor, A: torch.Tensor,
    B_mat: torch.Tensor, C_mat: torch.Tensor, D_vec: torch.Tensor, state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return x.new_empty(x.shape, dtype=torch.float32), state.new_empty(state.shape, dtype=torch.float32)


@torch.library.custom_op('infergen::native_lightning_recurrence', mutates_args=())
def _native_lightning_recurrence_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    slope_rate: torch.Tensor, state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, T, d = q.shape
    if not _HAS_TRITON or not q.is_cuda or d > 256:
        decay = torch.exp(-slope_rate.to(torch.float32)).reshape(1, H, 1, 1)
        next_state = state.to(torch.float32).clone()
        out = torch.empty((B, H, T, d), dtype=q.dtype, device=q.device)
        for t in range(T):
            qt, kt, vt = q[:, :, t].to(torch.float32), k[:, :, t].to(torch.float32), v[:, :, t].to(torch.float32)
            next_state = next_state * decay + kt.unsqueeze(-1) * vt.unsqueeze(-2)
            out[:, :, t] = (qt.unsqueeze(-1) * next_state).sum(dim=-2).to(q.dtype)
        return out, next_state.to(state.dtype)
    bh = B * H
    q_c, k_c, v_c = q.reshape(bh, T, d).contiguous(), k.reshape(bh, T, d).contiguous(), v.reshape(bh, T, d).contiguous()
    slope_c = slope_rate.reshape(H).contiguous()
    s_in = state.reshape(bh, d, d).contiguous()
    s_out = torch.empty_like(s_in)
    out = torch.empty((bh, T, d), dtype=q.dtype, device=q.device)
    if T == 0:
        s_out.copy_(s_in)
        return out.reshape(B, H, T, d), s_out.reshape(B, H, d, d)
    block_k, block_v = _gd_block_dims(d, d)
    use_pdl, pdl_kw = device_pdl(q.device)
    _lightning_kernel[(bh, triton.cdiv(d, block_v))](
        q_c, k_c, v_c, slope_c, s_in, s_out, q_c, out,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        v_c.stride(0), v_c.stride(1), v_c.stride(2),
        s_in.stride(0), s_in.stride(1), s_in.stride(2),
        s_out.stride(0), 0, s_out.stride(1), s_out.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        int(T), int(H), DK=d, DV=d, BLOCK_K=block_k, BLOCK_V=block_v,
        SLOT_STEP=False, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out.reshape(B, H, T, d), s_out.reshape(B, H, d, d)


@_native_lightning_recurrence_op.register_fake
def _native_lightning_recurrence_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    slope_rate: torch.Tensor, state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return q.new_empty(q.shape), state.new_empty(state.shape)


def lightning_recurrence_triton(q, k, v, slope_rate, state):
    """Fused register-resident Triton recurrence for LightningStep."""
    return torch.ops.infergen.native_lightning_recurrence(q, k, v, slope_rate, state)


@torch.library.custom_op('infergen::native_lightning_slot_step', mutates_args=('state_pool',))
def _native_lightning_slot_step_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slope: torch.Tensor,
    state_pool: torch.Tensor, slot_ids: torch.Tensor,
) -> torch.Tensor:
    B, H, d = q.shape
    if B == 0:
        return q.new_empty((0, H, d))
    if _HAS_TRITON and q.is_cuda and state_pool.is_cuda and d <= 256:
        slope_c = contig_1d(slope if slope.ndim == 1 else slope.reshape(H))
        slot_c = contig_1d(slot_ids)
        out = torch.empty((B, H, d), dtype=q.dtype, device=q.device)
        block_k, block_v = _gd_block_dims(d, d)
        use_pdl, pdl_kw = device_pdl(q.device)
        _lightning_kernel[(B * H, triton.cdiv(d, block_v))](
            q, k, v, slope_c, state_pool, state_pool, slot_c, out,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            0, 0, 0,
            state_pool.stride(0), state_pool.stride(1), state_pool.stride(2), state_pool.stride(3),
            out.stride(0), out.stride(1), out.stride(2),
            0, int(H), DK=d, DV=d, BLOCK_K=block_k, BLOCK_V=block_v,
            SLOT_STEP=True, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
        )
        return out
    out = torch.zeros((B, H, d), dtype=q.dtype, device=q.device)
    decay = torch.exp(-slope.reshape(H).to(torch.float32))[:, None, None]
    for b in range(B):
        slot = int(slot_ids[b].item())
        if slot < 0:
            continue
        s = state_pool[slot].to(torch.float32) * decay + k[b].to(torch.float32).unsqueeze(-1) * v[b].to(torch.float32).unsqueeze(-2)
        state_pool[slot].copy_(s.to(state_pool.dtype))
        out[b] = (s * q[b].to(torch.float32).unsqueeze(-1)).sum(dim=-2).to(q.dtype)
    return out


@_native_lightning_slot_step_op.register_fake
def _native_lightning_slot_step_fake(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slope: torch.Tensor,
    state_pool: torch.Tensor, slot_ids: torch.Tensor,
) -> torch.Tensor:
    return q.new_empty(q.shape)


def native_varlen_gated_delta_recurrence(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
    cu_seqlens: torch.Tensor, slot_ids: torch.Tensor, state_pool: torch.Tensor, *, vec_decay: bool = False,
) -> torch.Tensor:
    """Single-launch variable-length packed gated-delta recurrence writing final states to state_pool."""
    _, H, T_tot, dk = q.shape
    dv, k_segs = int(v.shape[-1]), int(slot_ids.shape[0])
    out = torch.empty((1, H, T_tot, dv), dtype=torch.float32, device=q.device)
    if k_segs <= 0 or T_tot == 0:
        return out
    if _HAS_TRITON and q.is_cuda and state_pool.is_cuda and dk <= 256 and dv <= 256:
        q3, k3, v3, g3, b3, o3 = q.squeeze(0), k.squeeze(0), v.squeeze(0), g.squeeze(0), beta.squeeze(0), out.squeeze(0)
        cu_c, slot_c = contig_1d(cu_seqlens), contig_1d(slot_ids)
        block_k, block_v = _gd_block_dims(dk, dv)
        use_pdl, pdl_kw = device_pdl(q.device)
        _gated_delta_kernel[(k_segs * H, triton.cdiv(dv, block_v))](
            q3, k3, v3, g3, b3, cu_c, slot_c, state_pool, state_pool, o3,
            q3.stride(0), q3.stride(1), q3.stride(2),
            k3.stride(0), k3.stride(1), k3.stride(2),
            v3.stride(0), v3.stride(1), v3.stride(2),
            g3.stride(0), g3.stride(1), g3.stride(2) if vec_decay else 0,
            b3.stride(0), b3.stride(1),
            0, 0, 0,
            state_pool.stride(0), state_pool.stride(1), state_pool.stride(2), state_pool.stride(3),
            o3.stride(0), o3.stride(1), o3.stride(2),
            0, int(H), DK=dk, DV=dv, BLOCK_K=block_k, BLOCK_V=block_v,
            MODE=2, VEC_DECAY=vec_decay, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
        )
        return out
    cu, sids = cu_seqlens.tolist(), slot_ids.tolist()
    for i in range(k_segs):
        s0, s1, sid = int(cu[i]), int(cu[i + 1]), int(sids[i])
        st = torch.zeros((1, H, dk, dv), dtype=torch.float32, device=q.device)
        for t in range(s0, s1):
            st, out[:, :, t] = _gd_step_pytorch(st, q[:, :, t], k[:, :, t], v[:, :, t], g[:, :, t], beta[:, :, t], vec_decay)
        if sid >= 0:
            state_pool[sid].copy_(st[0].to(state_pool.dtype))
    return out
