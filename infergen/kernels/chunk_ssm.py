"""Layer 0 chunkwise parallel Tensor Core block-scan SSM prefill & fused slot-step decode kernels."""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

from infergen.kernels.device import _HAS_TRITON, contig_1d, device_pdl, eager_fast_ok, tl, triton

_CHUNK_SIZE = 64

if _HAS_TRITON:
    @triton.jit
    def _typed_dot(a, b, USE_IEEE_FP32: tl.constexpr, USE_BF16_DOT: tl.constexpr):
        if USE_IEEE_FP32:
            return tl.dot(a, b, input_precision='ieee', out_dtype=tl.float32)
        if USE_BF16_DOT:
            return tl.dot(a.to(tl.bfloat16), b.to(tl.bfloat16), out_dtype=tl.float32)
        return tl.dot(a, b, input_precision='tf32', out_dtype=tl.float32)

    @triton.jit
    def _chunk_ssm_varlen_kernel(
        val_ptr, dt_ptr, dtb_ptr, alog_ptr, b_ptr, c_ptr, d_ptr,
        cu_ptr, slot_ptr, state_in_ptr, state_out_ptr, out_ptr,
        sv_t, sv_h, sv_p, sdt_t, sdt_h, sb_t, sb_g, sb_n, sc_t, sc_g, sc_n,
        ssi_s, ssi_h, ssi_p, ssi_n, sso_s, sso_h, sso_p, sso_n, so_t, so_h, so_p,
        dt_min, dt_max, HEADS,
        HEADS_PER_GROUP: tl.constexpr, P_DIM: tl.constexpr, N_DIM: tl.constexpr,
        BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_DT_MAX: tl.constexpr, HAS_INIT_STATE: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr, USE_BF16_DOT: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        """Exact chunkwise parallel Tensor Core state-space scan (CHUNK=64) over packed varlen segments."""
        pid0, pid_p = tl.program_id(0), tl.program_id(1)
        seq64 = (pid0 // HEADS).to(tl.int64)
        h = pid0 % HEADS
        h64, g64 = h.to(tl.int64), (h // HEADS_PER_GROUP).to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()

        s0 = tl.load(cu_ptr + seq64).to(tl.int32)
        s1 = tl.load(cu_ptr + seq64 + 1).to(tl.int32)
        slot = tl.load(slot_ptr + seq64).to(tl.int64)

        offs64 = tl.arange(0, 64)
        offs64_i = offs64.to(tl.int64)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask, offs_p64 = offs_p < P_DIM, offs_p.to(tl.int64)
        offs_n = tl.arange(0, BLOCK_N)
        n_mask, offs_n64 = offs_n < N_DIM, offs_n.to(tl.int64)
        tril = offs64[:, None] >= offs64[None, :]

        a_h = -tl.exp(tl.load(alog_ptr + h64).to(tl.float32))
        dtb_h = tl.load(dtb_ptr + h64).to(tl.float32)
        d_h = tl.load(d_ptr + h64).to(tl.float32)

        if HAS_INIT_STATE:
            s_tile = tl.load(
                state_in_ptr + seq64 * ssi_s + h64 * ssi_h + offs_p64[:, None] * ssi_p + offs_n64[None, :] * ssi_n,
                mask=p_mask[:, None] & n_mask[None, :], other=0.0,
            ).to(tl.float32)
        else:
            s_tile = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)

        v_base, dt_base = val_ptr + h64 * sv_h, dt_ptr + h64 * sdt_h
        b_base, c_base, o_base = b_ptr + g64 * sb_g, c_ptr + g64 * sc_g, out_ptr + h64 * so_h

        n_chunks = (s1 - s0 + 63) // 64
        for ci in range(0, n_chunks):
            c_start = s0 + ci * 64
            c_len = tl.minimum(64, s1 - c_start)
            c_mask = offs64 < c_len
            t_pos = c_start.to(tl.int64) + offs64_i

            dt_raw = tl.load(dt_base + t_pos * sdt_t, mask=c_mask, other=0.0).to(tl.float32)
            x_sp = dt_raw + dtb_h
            dt_v = tl.maximum(tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp))), dt_min)
            if HAS_DT_MAX:
                dt_v = tl.minimum(dt_v, dt_max)
            dt_v = tl.where(c_mask, dt_v, 0.0)

            da_cum = tl.cumsum(a_h * dt_v, axis=0)
            da_end = tl.sum(tl.where(offs64 == (c_len - 1), da_cum, 0.0), axis=0)

            val_t = tl.load(v_base + t_pos[:, None] * sv_t + offs_p64[None, :] * sv_p, mask=c_mask[:, None] & p_mask[None, :], other=0.0).to(tl.float32)
            b_t = tl.load(b_base + t_pos[:, None] * sb_t + offs_n64[None, :] * sb_n, mask=c_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
            c_t = tl.load(c_base + t_pos[:, None] * sc_t + offs_n64[None, :] * sc_n, mask=c_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)

            x_dt = tl.where(c_mask[:, None], val_t * dt_v[:, None], 0.0)
            c_dec = tl.where(c_mask[:, None], c_t * tl.exp(tl.where(c_mask, da_cum, 0.0))[:, None], 0.0)
            b_dec = tl.where(c_mask[:, None], b_t * tl.exp(tl.where(c_mask, da_end - da_cum, 0.0))[:, None], 0.0)

            cb = _typed_dot(c_t, tl.trans(b_t), USE_IEEE_FP32, USE_BF16_DOT)
            l_mat = tl.where(
                tril & c_mask[:, None] & c_mask[None, :],
                cb * tl.exp(tl.where(tril, da_cum[:, None] - da_cum[None, :], 0.0)),
                0.0,
            )
            y_diag = _typed_dot(l_mat, x_dt, USE_IEEE_FP32, USE_BF16_DOT)
            y_off = _typed_dot(c_dec, tl.trans(s_tile), USE_IEEE_FP32, USE_BF16_DOT)
            s_tile = s_tile * tl.exp(da_end) + _typed_dot(tl.trans(x_dt), b_dec, USE_IEEE_FP32, USE_BF16_DOT)

            y_c = y_diag + y_off + d_h * val_t
            tl.store(
                o_base + t_pos[:, None] * so_t + offs_p64[None, :] * so_p,
                y_c.to(out_ptr.dtype.element_ty), mask=c_mask[:, None] & p_mask[None, :],
            )

        if slot >= 0:
            tl.store(
                state_out_ptr + slot * sso_s + h64 * sso_h + offs_p64[:, None] * sso_p + offs_n64[None, :] * sso_n,
                s_tile.to(state_out_ptr.dtype.element_ty), mask=p_mask[:, None] & n_mask[None, :],
            )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _ssm_slot_step_fused_kernel(
        val_ptr, dt_ptr, dtb_ptr, alog_ptr, b_ptr, c_ptr, d_ptr,
        state_pool_ptr, slot_ids_ptr, out_ptr,
        sv_b, sv_h, sv_p, sdt_b, sdt_h, sb_b, sb_g, sb_n, sc_b, sc_g, sc_n,
        ss_s, ss_h, ss_p, ss_n, so_b, so_h, so_p,
        dt_min, dt_max, HEADS,
        HEADS_PER_GROUP: tl.constexpr, P_DIM: tl.constexpr, N_DIM: tl.constexpr,
        BLOCK_P: tl.constexpr, BLOCK_N: tl.constexpr,
        HAS_DT_MAX: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        """Fully fused slot-indexed selective SSM decode: softplus/clamp dt + exp(A) + state update."""
        bh, pid_p = tl.program_id(0), tl.program_id(1)
        b64, h = (bh // HEADS).to(tl.int64), bh % HEADS
        h64, g64 = h.to(tl.int64), (h // HEADS_PER_GROUP).to(tl.int64)
        offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask, offs_p64 = offs_p < P_DIM, offs_p.to(tl.int64)
        offs_n = tl.arange(0, BLOCK_N)
        n_mask, offs_n64 = offs_n < N_DIM, offs_n.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()

        slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
        if slot < 0:
            tl.store(out_ptr + b64 * so_b + h64 * so_h + offs_p64 * so_p, tl.zeros((BLOCK_P,), dtype=out_ptr.dtype.element_ty), mask=p_mask)
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

        dt_raw = tl.load(dt_ptr + b64 * sdt_b + h64 * sdt_h).to(tl.float32)
        x_sp = dt_raw + tl.load(dtb_ptr + h64).to(tl.float32)
        dt_v = tl.maximum(tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp))), dt_min)
        if HAS_DT_MAX:
            dt_v = tl.minimum(dt_v, dt_max)
        da = tl.exp(-tl.exp(tl.load(alog_ptr + h64).to(tl.float32)) * dt_v)
        d_h = tl.load(d_ptr + h64).to(tl.float32)

        v_vec = tl.load(val_ptr + b64 * sv_b + h64 * sv_h + offs_p64 * sv_p, mask=p_mask, other=0.0).to(tl.float32)
        b_vec = tl.load(b_ptr + b64 * sb_b + g64 * sb_g + offs_n64 * sb_n, mask=n_mask, other=0.0).to(tl.float32)
        c_vec = tl.load(c_ptr + b64 * sc_b + g64 * sc_g + offs_n64 * sc_n, mask=n_mask, other=0.0).to(tl.float32)

        s_ptrs = state_pool_ptr + slot * ss_s + h64 * ss_h + offs_p64[:, None] * ss_p + offs_n64[None, :] * ss_n
        s_tile = tl.load(s_ptrs, mask=p_mask[:, None] & n_mask[None, :], other=0.0).to(tl.float32)
        s_tile = s_tile * da + (v_vec * dt_v)[:, None] * b_vec[None, :]
        tl.store(s_ptrs, s_tile.to(state_pool_ptr.dtype.element_ty), mask=p_mask[:, None] & n_mask[None, :])

        y_vec = tl.sum(s_tile * c_vec[None, :], axis=1) + d_h * v_vec
        tl.store(out_ptr + b64 * so_b + h64 * so_h + offs_p64 * so_p, y_vec.to(out_ptr.dtype.element_ty), mask=p_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def native_chunk_ssm_varlen(
    val: torch.Tensor, dt_raw: torch.Tensor, dt_bias: torch.Tensor, A_log: torch.Tensor,
    B_t: torch.Tensor, C_t: torch.Tensor, D_vec: torch.Tensor,
    dt_min: float, dt_max: float, cu_seqlens: torch.Tensor, slot_ids: torch.Tensor,
    state_pool: torch.Tensor, *, init_state: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Chunkwise parallel Tensor Core SSM scan over packed varlen segments (returns FP32 (T_tot, H, P))."""
    t_tot, H, P = int(val.shape[0]), int(val.shape[1]), int(val.shape[2])
    G, N, k_segs = int(B_t.shape[1]), int(B_t.shape[2]), int(slot_ids.shape[0])
    if t_tot == 0 or k_segs <= 0:
        return torch.empty((t_tot, H, P), dtype=torch.float32, device=val.device)
    if (not _HAS_TRITON or not val.is_cuda or not state_pool.is_cuda
            or H % G != 0 or N > 256 or P > 256
            or val.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return None

    out = torch.empty((t_tot, H, P), dtype=torch.float32, device=val.device)
    dtb_c, alog_c, d_c = contig_1d(dt_bias), contig_1d(A_log), contig_1d(D_vec)
    cu_c, slot_c = contig_1d(cu_seqlens), contig_1d(slot_ids)
    has_init = init_state is not None
    si = init_state.contiguous() if has_init else state_pool

    block_n = max(16, triton.next_power_of_2(N))
    use_ieee, use_bf16 = (val.dtype == torch.float32), (val.dtype == torch.bfloat16)
    p_cap = 16 if (N > 128 or (use_ieee and N > 64)) else (32 if (use_ieee or k_segs * H < 128 or N > 64) else 64)
    block_p = min(p_cap, max(16, triton.next_power_of_2(P)))
    n_stages = 1 if (use_ieee or block_n > 64 or block_p > 32) else 2
    has_dt_max = math.isfinite(dt_max)
    use_pdl, pdl_kw = device_pdl(val.device)

    _chunk_ssm_varlen_kernel[(k_segs * H, triton.cdiv(P, block_p))](
        val, dt_raw, dtb_c, alog_c, B_t, C_t, d_c, cu_c, slot_c, si, state_pool, out,
        val.stride(0), val.stride(1), val.stride(2), dt_raw.stride(0), dt_raw.stride(1),
        B_t.stride(0), B_t.stride(1), B_t.stride(2), C_t.stride(0), C_t.stride(1), C_t.stride(2),
        si.stride(0), si.stride(1), si.stride(2), si.stride(3),
        state_pool.stride(0), state_pool.stride(1), state_pool.stride(2), state_pool.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        float(dt_min), float(dt_max) if has_dt_max else 0.0, int(H),
        HEADS_PER_GROUP=H // G, P_DIM=P, N_DIM=N, BLOCK_P=block_p, BLOCK_N=block_n,
        HAS_DT_MAX=has_dt_max, HAS_INIT_STATE=has_init,
        USE_IEEE_FP32=use_ieee, USE_BF16_DOT=use_bf16,
        LAUNCH_PDL=use_pdl, num_warps=4, num_stages=n_stages, **pdl_kw,
    )
    return out


def _launch_ssm_slot_step_fused(val, dt_raw, dt_bias, A_log, B_t, C_t, D_vec, dt_min, dt_max, state_pool, slot_ids):
    B_sz, H, P = int(val.shape[0]), int(val.shape[1]), int(val.shape[2])
    G, N = int(B_t.shape[1]), int(B_t.shape[2])
    out = torch.empty((B_sz, H, P), dtype=torch.float32, device=val.device)
    if B_sz == 0:
        return out
    if not _HAS_TRITON or not val.is_cuda or not state_pool.is_cuda or H % G != 0 or N > 256:
        dt_c = torch.clamp(F.softplus(dt_raw.float() + dt_bias.float()), min=dt_min, max=dt_max)
        A_f, D_f, rep = -torch.exp(A_log.float()).reshape(H), D_vec.float().reshape(H, 1), H // G
        for bi, sid in enumerate(slot_ids.tolist()):
            if sid < 0:
                out[bi].zero_()
                continue
            s, vb, dtb = state_pool[sid].float(), val[bi].float(), dt_c[bi]
            Bb = B_t[bi].float().repeat_interleave(rep, dim=0) if rep > 1 else B_t[bi].float()
            Cb = C_t[bi].float().repeat_interleave(rep, dim=0) if rep > 1 else C_t[bi].float()
            s = s * torch.exp(A_f * dtb)[:, None, None] + (vb * dtb[:, None])[:, :, None] * Bb[:, None, :]
            state_pool[sid].copy_(s.to(state_pool.dtype))
            out[bi] = (s * Cb[:, None, :]).sum(dim=-1) + D_f * vb
        return out

    dtb_c, alog_c, d_c, slot_c = contig_1d(dt_bias), contig_1d(A_log), contig_1d(D_vec), contig_1d(slot_ids)
    block_n = max(16, triton.next_power_of_2(N))
    block_p = min(64 if N <= 64 else (32 if N <= 128 else 16), max(16, triton.next_power_of_2(P)))
    has_dt_max = math.isfinite(dt_max)
    use_pdl, pdl_kw = device_pdl(val.device)
    _ssm_slot_step_fused_kernel[(B_sz * H, triton.cdiv(P, block_p))](
        val, dt_raw, dtb_c, alog_c, B_t, C_t, d_c, state_pool, slot_c, out,
        val.stride(0), val.stride(1), val.stride(2), dt_raw.stride(0), dt_raw.stride(1),
        B_t.stride(0), B_t.stride(1), B_t.stride(2), C_t.stride(0), C_t.stride(1), C_t.stride(2),
        state_pool.stride(0), state_pool.stride(1), state_pool.stride(2), state_pool.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        float(dt_min), float(dt_max) if has_dt_max else 0.0, int(H),
        HEADS_PER_GROUP=H // G, P_DIM=P, N_DIM=N, BLOCK_P=block_p, BLOCK_N=block_n,
        HAS_DT_MAX=has_dt_max, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out


@torch.library.custom_op('infergen::native_block_scan_slot_step_fused', mutates_args=('state_pool',))
def _native_ssm_slot_step_fused_op(
    val: torch.Tensor, dt_raw: torch.Tensor, dt_bias: torch.Tensor, A_log: torch.Tensor,
    B_t: torch.Tensor, C_t: torch.Tensor, D_vec: torch.Tensor,
    dt_min: float, dt_max: float, state_pool: torch.Tensor, slot_ids: torch.Tensor,
) -> torch.Tensor:
    return _launch_ssm_slot_step_fused(val, dt_raw, dt_bias, A_log, B_t, C_t, D_vec, dt_min, dt_max, state_pool, slot_ids)


@_native_ssm_slot_step_fused_op.register_fake
def _native_ssm_slot_step_fused_fake(
    val: torch.Tensor, dt_raw: torch.Tensor, dt_bias: torch.Tensor, A_log: torch.Tensor,
    B_t: torch.Tensor, C_t: torch.Tensor, D_vec: torch.Tensor,
    dt_min: float, dt_max: float, state_pool: torch.Tensor, slot_ids: torch.Tensor,
) -> torch.Tensor:
    return val.new_empty(val.shape, dtype=torch.float32)


def native_block_scan_slot_step_fused(
    val, dt_raw, dt_bias, A_log, B_t, C_t, D_vec, dt_min, dt_max, state_pool, slot_ids,
):
    args = (val, dt_raw, dt_bias, A_log, B_t, C_t, D_vec, float(dt_min), float(dt_max), state_pool, slot_ids)
    if eager_fast_ok(val):
        return _launch_ssm_slot_step_fused(*args)
    return torch.ops.infergen.native_block_scan_slot_step_fused(*args)
