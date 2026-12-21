"""Layer 0 chunkwise parallel Tensor Core Gated-Delta prefill & fully fused slot-step decode kernels."""
from __future__ import annotations
import torch
import torch.nn.functional as F

from infergen.kernels.device import _HAS_TRITON, contig_1d, device_pdl, device_smem_optin, eager_fast_ok, tl, triton
from infergen.kernels.recurrence import _gd_block_dims, _gd_step_pytorch
if _HAS_TRITON:
    from infergen.kernels.recurrence import _gd_step

_CHUNK_SIZE = 64

if _HAS_TRITON:
    @triton.jit
    def _dot_f32(a, b, USE_FP32_DOT: tl.constexpr, USE_TF32: tl.constexpr = False):
        if USE_FP32_DOT:
            return tl.dot(a, b, input_precision='ieee', out_dtype=tl.float32)
        if USE_TF32:
            return tl.dot(a, b, input_precision='tf32', out_dtype=tl.float32)
        return tl.dot(a, b, out_dtype=tl.float32)

    @triton.jit
    def _gd_prep_scalars(b_val, a_val, dtb, alog, ALLOW_NEG_EIG: tl.constexpr):
        beta_v = tl.sigmoid(b_val) * (2.0 if ALLOW_NEG_EIG else 1.0)
        x_sp = a_val + dtb
        sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
        return -tl.exp(alog) * sp, beta_v

    @triton.jit
    def _store_m_row(m_base, r64, c0, c1, c2, c3, sm_r, sm_col, b0, b1, b2, b3):
        row_base = m_base + r64[:, None] * sm_r
        tl.store(row_base + c0[None, :] * sm_col, b0)
        tl.store(row_base + c1[None, :] * sm_col, b1)
        tl.store(row_base + c2[None, :] * sm_col, b2)
        tl.store(row_base + c3[None, :] * sm_col, b3)

    @triton.jit
    def _invert_unit_tril_16(A16):
        """Exact forward-substitution inverse of (I + A16) for strictly lower-triangular 16x16 A16."""
        offs = tl.arange(0, 16)
        M = tl.where(offs[:, None] == offs[None, :], 1.0, 0.0)
        for r in range(1, 16):
            row_mask = (offs[:, None] == r)
            a_r = tl.sum(tl.where(row_mask, A16, 0.0), axis=0)
            m_r = -tl.sum(a_r[:, None] * M, axis=0)
            m_r = tl.where(offs == r, 1.0, m_r)
            M = tl.where(row_mask, m_r[None, :], M)
        return M

    @triton.jit
    def _gd_prep_varlen_kernel(
        mixed_ptr, b_ptr, a_ptr, alog_ptr, dtb_ptr,
        q_out_ptr, k_out_ptr, v_out_ptr, g_out_ptr, beta_out_ptr,
        sm_t, sb_t, sb_h, sa_t, sa_h,
        sq_h, sq_t, sq_d, sk_h, sk_t, sk_d, sv_h, sv_t, sv_d, sg_h, sg_t, sbo_h, sbo_t,
        T_tot,
        KEY_DIM: tl.constexpr, RATIO: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        ALLOW_NEG_EIG: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        """Fused token-parallel prep for Gated-Delta prefill: L2-norm q/k, g, beta, copy v."""
        pid_t, h_v = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        if pid_t >= T_tot:
            return
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        h_k = h_v // RATIO
        offs_k, offs_v = tl.arange(0, BLOCK_K), tl.arange(0, BLOCK_V)
        k_mask, offs_k64 = offs_k < DK, offs_k.to(tl.int64)
        v_mask, offs_v64 = offs_v < DV, offs_v.to(tl.int64)

        m_row = mixed_ptr + pid_t * sm_t
        q_raw = tl.load(m_row + h_k * DK + offs_k64, mask=k_mask, other=0.0).to(tl.float32)
        k_raw = tl.load(m_row + KEY_DIM + h_k * DK + offs_k64, mask=k_mask, other=0.0).to(tl.float32)
        v_raw = tl.load(m_row + 2 * KEY_DIM + h_v * DV + offs_v64, mask=v_mask, other=0.0)

        q_n = (q_raw * (tl.math.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6) * (DK ** -0.5))).to(q_out_ptr.dtype.element_ty)
        k_n = (k_raw * tl.math.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)).to(k_out_ptr.dtype.element_ty)
        tl.store(q_out_ptr + h_v * sq_h + pid_t * sq_t + offs_k64 * sq_d, q_n, mask=k_mask)
        tl.store(k_out_ptr + h_v * sk_h + pid_t * sk_t + offs_k64 * sk_d, k_n, mask=k_mask)
        tl.store(v_out_ptr + h_v * sv_h + pid_t * sv_t + offs_v64 * sv_d, v_raw.to(v_out_ptr.dtype.element_ty), mask=v_mask)

        g_val, beta_v = _gd_prep_scalars(
            tl.load(b_ptr + pid_t * sb_t + h_v * sb_h).to(tl.float32),
            tl.load(a_ptr + pid_t * sa_t + h_v * sa_h).to(tl.float32),
            tl.load(dtb_ptr + h_v).to(tl.float32),
            tl.load(alog_ptr + h_v).to(tl.float32),
            ALLOW_NEG_EIG,
        )
        tl.store(g_out_ptr + h_v * sg_h + pid_t * sg_t, g_val)
        tl.store(beta_out_ptr + h_v * sbo_h + pid_t * sbo_t, beta_v)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _chunk_gd_solve_m_kernel(
        k_ptr, g_ptr, beta_ptr, chunk_starts_ptr, chunk_lens_ptr, gcum_ptr, m_ptr,
        sk_h, sk_t, sk_d, sg_h, sg_t, sb_h, sb_t, sgc_c, sgc_h, sgc_t, sm_c, sm_h, sm_r, sm_col,
        DK: tl.constexpr, BLOCK_K: tl.constexpr, USE_FP32_DOT: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        """Per 64-token chunk: compute g_cum and exact (I + A)^{-1} via 4x16 block forward substitution."""
        cid, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()

        c_start = tl.load(chunk_starts_ptr + cid).to(tl.int64)
        c_len = tl.load(chunk_lens_ptr + cid).to(tl.int32)
        offs64 = tl.arange(0, 64)
        c_mask = offs64 < c_len
        g_vec = tl.load(g_ptr + h * sg_h + (c_start + offs64.to(tl.int64)) * sg_t, mask=c_mask, other=0.0).to(tl.float32)
        g_cum = tl.cumsum(g_vec, axis=0)
        gc_base = gcum_ptr + cid * sgc_c + h * sgc_h
        tl.store(gc_base + offs64.to(tl.int64) * sgc_t, g_cum, mask=c_mask)

        offs16 = tl.arange(0, 16)
        offs_k = tl.arange(0, BLOCK_K)
        k_mask, offs_k64 = offs_k < DK, offs_k.to(tl.int64)
        k_base, b_base = k_ptr + h * sk_h, beta_ptr + h * sb_h

        r0, r1, r2, r3 = offs16, 16 + offs16, 32 + offs16, 48 + offs16
        m0, m1, m2, m3 = r0 < c_len, r1 < c_len, r2 < c_len, r3 < c_len
        r0_64, r1_64, r2_64, r3_64 = r0.to(tl.int64), r1.to(tl.int64), r2.to(tl.int64), r3.to(tl.int64)
        t0, t1, t2, t3 = c_start + r0_64, c_start + r1_64, c_start + r2_64, c_start + r3_64

        k0 = tl.load(k_base + t0[:, None] * sk_t + offs_k64[None, :] * sk_d, mask=m0[:, None] & k_mask[None, :], other=0.0)
        k1 = tl.load(k_base + t1[:, None] * sk_t + offs_k64[None, :] * sk_d, mask=m1[:, None] & k_mask[None, :], other=0.0)
        k2 = tl.load(k_base + t2[:, None] * sk_t + offs_k64[None, :] * sk_d, mask=m2[:, None] & k_mask[None, :], other=0.0)
        k3 = tl.load(k_base + t3[:, None] * sk_t + offs_k64[None, :] * sk_d, mask=m3[:, None] & k_mask[None, :], other=0.0)
        if USE_FP32_DOT:
            k0, k1, k2, k3 = k0.to(tl.float32), k1.to(tl.float32), k2.to(tl.float32), k3.to(tl.float32)

        g0 = tl.load(gc_base + r0_64 * sgc_t, mask=m0, other=0.0)
        g1 = tl.load(gc_base + r1_64 * sgc_t, mask=m1, other=0.0)
        g2 = tl.load(gc_base + r2_64 * sgc_t, mask=m2, other=0.0)
        g3 = tl.load(gc_base + r3_64 * sgc_t, mask=m3, other=0.0)

        b0 = tl.load(b_base + t0 * sb_t, mask=m0, other=0.0).to(tl.float32)
        b1 = tl.load(b_base + t1 * sb_t, mask=m1, other=0.0).to(tl.float32)
        b2 = tl.load(b_base + t2 * sb_t, mask=m2, other=0.0).to(tl.float32)
        b3 = tl.load(b_base + t3 * sb_t, mask=m3, other=0.0).to(tl.float32)

        stril = offs16[:, None] > offs16[None, :]
        a00 = _dot_f32(k0, tl.trans(k0), USE_FP32_DOT)
        a11 = _dot_f32(k1, tl.trans(k1), USE_FP32_DOT)
        a22 = _dot_f32(k2, tl.trans(k2), USE_FP32_DOT)
        a33 = _dot_f32(k3, tl.trans(k3), USE_FP32_DOT)
        a10 = _dot_f32(k1, tl.trans(k0), USE_FP32_DOT)
        a20 = _dot_f32(k2, tl.trans(k0), USE_FP32_DOT)
        a21 = _dot_f32(k2, tl.trans(k1), USE_FP32_DOT)
        a30 = _dot_f32(k3, tl.trans(k0), USE_FP32_DOT)
        a31 = _dot_f32(k3, tl.trans(k1), USE_FP32_DOT)
        a32 = _dot_f32(k3, tl.trans(k2), USE_FP32_DOT)

        a00 = tl.where(stril & m0[:, None] & m0[None, :], a00 * b0[:, None] * tl.exp(tl.where(stril, g0[:, None] - g0[None, :], 0.0)), 0.0)
        a11 = tl.where(stril & m1[:, None] & m1[None, :], a11 * b1[:, None] * tl.exp(tl.where(stril, g1[:, None] - g1[None, :], 0.0)), 0.0)
        a22 = tl.where(stril & m2[:, None] & m2[None, :], a22 * b2[:, None] * tl.exp(tl.where(stril, g2[:, None] - g2[None, :], 0.0)), 0.0)
        a33 = tl.where(stril & m3[:, None] & m3[None, :], a33 * b3[:, None] * tl.exp(tl.where(stril, g3[:, None] - g3[None, :], 0.0)), 0.0)

        M00, M11, M22, M33 = _invert_unit_tril_16(a00), _invert_unit_tril_16(a11), _invert_unit_tril_16(a22), _invert_unit_tril_16(a33)

        a10 = tl.where(m1[:, None] & m0[None, :], a10 * b1[:, None] * tl.exp(tl.minimum(g1[:, None] - g0[None, :], 0.0)), 0.0)
        a20 = tl.where(m2[:, None] & m0[None, :], a20 * b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g0[None, :], 0.0)), 0.0)
        a21 = tl.where(m2[:, None] & m1[None, :], a21 * b2[:, None] * tl.exp(tl.minimum(g2[:, None] - g1[None, :], 0.0)), 0.0)
        a30 = tl.where(m3[:, None] & m0[None, :], a30 * b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g0[None, :], 0.0)), 0.0)
        a31 = tl.where(m3[:, None] & m1[None, :], a31 * b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g1[None, :], 0.0)), 0.0)
        a32 = tl.where(m3[:, None] & m2[None, :], a32 * b3[:, None] * tl.exp(tl.minimum(g3[:, None] - g2[None, :], 0.0)), 0.0)

        M10 = -_dot_f32(M11, _dot_f32(a10, M00, USE_FP32_DOT, True), USE_FP32_DOT, True)
        M21 = -_dot_f32(M22, _dot_f32(a21, M11, USE_FP32_DOT, True), USE_FP32_DOT, True)
        M20 = -_dot_f32(M22, _dot_f32(a20, M00, USE_FP32_DOT, True) + _dot_f32(a21, M10, USE_FP32_DOT, True), USE_FP32_DOT, True)
        M32 = -_dot_f32(M33, _dot_f32(a32, M22, USE_FP32_DOT, True), USE_FP32_DOT, True)
        M31 = -_dot_f32(M33, _dot_f32(a31, M11, USE_FP32_DOT, True) + _dot_f32(a32, M21, USE_FP32_DOT, True), USE_FP32_DOT, True)
        M30 = -_dot_f32(
            M33,
            _dot_f32(a30, M00, USE_FP32_DOT, True) + _dot_f32(a31, M10, USE_FP32_DOT, True) + _dot_f32(a32, M20, USE_FP32_DOT, True),
            USE_FP32_DOT, True,
        )

        m_base = m_ptr + cid * sm_c + h * sm_h
        z16 = tl.zeros((16, 16), dtype=tl.float32)
        _store_m_row(m_base, r0_64, r0_64, r1_64, r2_64, r3_64, sm_r, sm_col, M00, z16, z16, z16)
        _store_m_row(m_base, r1_64, r0_64, r1_64, r2_64, r3_64, sm_r, sm_col, M10, M11, z16, z16)
        _store_m_row(m_base, r2_64, r0_64, r1_64, r2_64, r3_64, sm_r, sm_col, M20, M21, M22, z16)
        _store_m_row(m_base, r3_64, r0_64, r1_64, r2_64, r3_64, sm_r, sm_col, M30, M31, M32, M33)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _chunk_gd_wy_kernel(
        k_ptr, v_ptr, beta_ptr, gcum_ptr, m_ptr, chunk_starts_ptr, chunk_lens_ptr, w_ptr, u_ptr,
        sk_h, sk_t, sk_d, sv_h, sv_t, sv_d, sb_h, sb_t,
        sgc_c, sgc_h, sgc_t, sm_c, sm_h, sm_r, sm_col, sw_h, sw_t, sw_d, su_h, su_t, su_d,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        USE_FP32_DOT: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        """Per 64-token chunk: compute W = M @ (beta * exp(g_cum) * K) and U = M @ (beta * V)."""
        cid, h = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()

        c_start = tl.load(chunk_starts_ptr + cid).to(tl.int64)
        c_len = tl.load(chunk_lens_ptr + cid).to(tl.int32)
        offs64 = tl.arange(0, 64)
        c_mask = offs64 < c_len
        offs64_i = offs64.to(tl.int64)
        t_pos = c_start + offs64_i

        M = tl.load(m_ptr + cid * sm_c + h * sm_h + offs64_i[:, None] * sm_r + offs64_i[None, :] * sm_col)
        g_cum = tl.load(gcum_ptr + cid * sgc_c + h * sgc_h + offs64_i * sgc_t, mask=c_mask, other=0.0)
        beta = tl.load(beta_ptr + h * sb_h + t_pos * sb_t, mask=c_mask, other=0.0).to(tl.float32)

        offs_k = tl.arange(0, BLOCK_K)
        k_mask, offs_k64 = offs_k < DK, offs_k.to(tl.int64)
        k_tile = tl.load(k_ptr + h * sk_h + t_pos[:, None] * sk_t + offs_k64[None, :] * sk_d, mask=c_mask[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
        k_scaled = k_tile * (beta * tl.exp(g_cum))[:, None]
        w_dt = tl.float32 if USE_FP32_DOT else w_ptr.dtype.element_ty
        w_tile = _dot_f32(M.to(w_dt), k_scaled.to(w_dt), USE_FP32_DOT)
        tl.store(w_ptr + h * sw_h + t_pos[:, None] * sw_t + offs_k64[None, :] * sw_d, w_tile.to(w_ptr.dtype.element_ty), mask=c_mask[:, None] & k_mask[None, :])

        offs_v = tl.arange(0, BLOCK_V)
        v_mask, offs_v64 = offs_v < DV, offs_v.to(tl.int64)
        v_tile = tl.load(v_ptr + h * sv_h + t_pos[:, None] * sv_t + offs_v64[None, :] * sv_d, mask=c_mask[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
        v_scaled = v_tile * beta[:, None]
        u_dt = tl.float32 if USE_FP32_DOT else u_ptr.dtype.element_ty
        u_tile = _dot_f32(M.to(u_dt), v_scaled.to(u_dt), USE_FP32_DOT)
        tl.store(u_ptr + h * su_h + t_pos[:, None] * su_t + offs_v64[None, :] * su_d, u_tile.to(u_ptr.dtype.element_ty), mask=c_mask[:, None] & v_mask[None, :])
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _chunk_gd_recur_o_kernel(
        q_ptr, k_ptr, w_ptr, u_ptr, gcum_ptr,
        seq_chunk_starts_ptr, seq_chunk_counts_ptr, chunk_starts_ptr, chunk_lens_ptr,
        slot_ids_ptr, state_in_ptr, state_out_ptr, out_ptr,
        sq_h, sq_t, sq_d, sk_h, sk_t, sk_d, sw_h, sw_t, sw_d, su_h, su_t, su_d,
        sgc_c, sgc_h, sgc_t, ssi_s, ssi_h, ssi_k, ssi_v, sso_s, sso_h, sso_k, sso_v, so_h, so_t, so_d,
        HEADS,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        HAS_INIT_STATE: tl.constexpr, USE_FP32_DOT: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        """Inter-chunk state recurrence & fused intra/inter output over 64-token chunks."""
        pid0, pid_v = tl.program_id(0), tl.program_id(1)
        seq64, h64 = (pid0 // HEADS).to(tl.int64), (pid0 % HEADS).to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()

        c0 = tl.load(seq_chunk_starts_ptr + seq64).to(tl.int32)
        n_c = tl.load(seq_chunk_counts_ptr + seq64).to(tl.int32)
        slot = tl.load(slot_ids_ptr + seq64).to(tl.int64)

        offs64 = tl.arange(0, 64)
        offs64_i = offs64.to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        k_mask, offs_k64 = offs_k < DK, offs_k.to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask, offs_v64 = offs_v < DV, offs_v.to(tl.int64)
        tril_mask = offs64[:, None] >= offs64[None, :]

        if HAS_INIT_STATE:
            s_tile = tl.load(
                state_in_ptr + seq64 * ssi_s + h64 * ssi_h + offs_k64[:, None] * ssi_k + offs_v64[None, :] * ssi_v,
                mask=k_mask[:, None] & v_mask[None, :], other=0.0,
            ).to(tl.float32)
        else:
            s_tile = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)

        q_base, k_base = q_ptr + h64 * sq_h, k_ptr + h64 * sk_h
        w_base, u_base, o_base = w_ptr + h64 * sw_h, u_ptr + h64 * su_h, out_ptr + h64 * so_h
        dot_ty = tl.float32 if USE_FP32_DOT else q_ptr.dtype.element_ty

        for ci in range(0, n_c):
            cid = (c0 + ci).to(tl.int64)
            c_start = tl.load(chunk_starts_ptr + cid).to(tl.int64)
            c_len = tl.load(chunk_lens_ptr + cid).to(tl.int32)
            c_mask = offs64 < c_len
            t_pos = c_start + offs64_i

            g_cum = tl.load(gcum_ptr + cid * sgc_c + h64 * sgc_h + offs64_i * sgc_t, mask=c_mask, other=0.0)
            g_end = tl.load(gcum_ptr + cid * sgc_c + h64 * sgc_h + (c_len - 1).to(tl.int64) * sgc_t)

            w_tile = tl.load(w_base + t_pos[:, None] * sw_t + offs_k64[None, :] * sw_d, mask=c_mask[:, None] & k_mask[None, :], other=0.0)
            u_tile = tl.load(u_base + t_pos[:, None] * su_t + offs_v64[None, :] * su_d, mask=c_mask[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
            q_tile = tl.load(q_base + t_pos[:, None] * sq_t + offs_k64[None, :] * sq_d, mask=c_mask[:, None] & k_mask[None, :], other=0.0)
            k_tile = tl.load(k_base + t_pos[:, None] * sk_t + offs_k64[None, :] * sk_d, mask=c_mask[:, None] & k_mask[None, :], other=0.0)

            s_d = s_tile.to(dot_ty)
            ws = _dot_f32(w_tile.to(dot_ty), s_d, USE_FP32_DOT)
            v_new = tl.where(c_mask[:, None], u_tile - ws, 0.0)
            q_g = (q_tile.to(tl.float32) * tl.exp(g_cum)[:, None]).to(dot_ty)
            o_inter = _dot_f32(q_g, s_d, USE_FP32_DOT)
            qk = _dot_f32(q_tile.to(dot_ty), tl.trans(k_tile.to(dot_ty)), USE_FP32_DOT)
            p = tl.where(tril_mask & c_mask[:, None] & c_mask[None, :], qk * tl.exp(tl.where(tril_mask, g_cum[:, None] - g_cum[None, :], 0.0)), 0.0)
            v_new_d = v_new.to(dot_ty)
            o_c = o_inter + _dot_f32(p.to(dot_ty), v_new_d, USE_FP32_DOT)
            k_decay = tl.where(c_mask[:, None], k_tile.to(tl.float32) * tl.exp(tl.where(c_mask, g_end - g_cum, 0.0))[:, None], 0.0)
            s_tile = s_tile * tl.exp(g_end) + _dot_f32(tl.trans(k_decay.to(dot_ty)), v_new_d, USE_FP32_DOT)

            tl.store(o_base + t_pos[:, None] * so_t + offs_v64[None, :] * so_d, o_c.to(out_ptr.dtype.element_ty), mask=c_mask[:, None] & v_mask[None, :])

        if slot >= 0:
            tl.store(
                state_out_ptr + slot * sso_s + h64 * sso_h + offs_k64[:, None] * sso_k + offs_v64[None, :] * sso_v,
                s_tile.to(state_out_ptr.dtype.element_ty), mask=k_mask[:, None] & v_mask[None, :],
            )
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()

    @triton.jit
    def _gd_slot_step_fused_kernel(
        mixed_ptr, b_ptr, a_ptr, alog_ptr, dtb_ptr, state_pool_ptr, slot_ids_ptr, out_ptr,
        sm_b, sb_b, sb_h, sa_b, sa_h, ss_s, ss_h, ss_k, ss_v, so_b, so_h, so_v,
        KEY_DIM: tl.constexpr, NUM_V_HEADS: tl.constexpr, RATIO: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_V: tl.constexpr,
        ALLOW_NEG_EIG: tl.constexpr, LAUNCH_PDL: tl.constexpr,
    ):
        """Fully fused slot-indexed Gated-Delta decode: L2-norm q/k + GQA + beta + g + state update."""
        bh, pid_v = tl.program_id(0), tl.program_id(1)
        b64, hv64 = (bh // NUM_V_HEADS).to(tl.int64), (bh % NUM_V_HEADS).to(tl.int64)
        hk64 = ((bh % NUM_V_HEADS) // RATIO).to(tl.int64)
        offs_k = tl.arange(0, BLOCK_K)
        k_mask, offs_k64 = offs_k < DK, offs_k.to(tl.int64)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask, offs_v64 = offs_v < DV, offs_v.to(tl.int64)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()

        slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
        if slot < 0:
            tl.store(out_ptr + b64 * so_b + hv64 * so_h + offs_v64 * so_v, tl.zeros((BLOCK_V,), dtype=out_ptr.dtype.element_ty), mask=v_mask)
            if LAUNCH_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

        m_row = mixed_ptr + b64 * sm_b
        q_raw = tl.load(m_row + hk64 * DK + offs_k64, mask=k_mask, other=0.0).to(tl.float32)
        k_raw = tl.load(m_row + KEY_DIM + hk64 * DK + offs_k64, mask=k_mask, other=0.0).to(tl.float32)
        v_vec = tl.load(m_row + 2 * KEY_DIM + hv64 * DV + offs_v64, mask=v_mask, other=0.0).to(tl.float32)

        q_vec = q_raw * (tl.math.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6) * (DK ** -0.5))
        k_vec = k_raw * tl.math.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)
        g_val, beta_t = _gd_prep_scalars(
            tl.load(b_ptr + b64 * sb_b + hv64 * sb_h).to(tl.float32),
            tl.load(a_ptr + b64 * sa_b + hv64 * sa_h).to(tl.float32),
            tl.load(dtb_ptr + hv64).to(tl.float32),
            tl.load(alog_ptr + hv64).to(tl.float32),
            ALLOW_NEG_EIG,
        )

        s_ptrs = state_pool_ptr + slot * ss_s + hv64 * ss_h + offs_k64[:, None] * ss_k + offs_v64[None, :] * ss_v
        s_tile = tl.load(s_ptrs, mask=k_mask[:, None] & v_mask[None, :], other=0.0).to(tl.float32)
        s_tile, out_vec = _gd_step(s_tile, q_vec, k_vec, v_vec, g_val, beta_t, False)
        tl.store(s_ptrs, s_tile.to(state_pool_ptr.dtype.element_ty), mask=k_mask[:, None] & v_mask[None, :])
        tl.store(out_ptr + b64 * so_b + hv64 * so_h + offs_v64 * so_v, out_vec.to(out_ptr.dtype.element_ty), mask=v_mask)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _build_chunk_metadata(cu_seqlens, device, t_tot=None, k_segs=None):
    if k_segs == 1 and t_tot is not None and t_tot > 0:
        n_c = (t_tot + _CHUNK_SIZE - 1) // _CHUNK_SIZE
        if cu_seqlens.is_cuda and torch.cuda.is_current_stream_capturing():
            starts = torch.arange(0, t_tot, _CHUNK_SIZE, device=device, dtype=torch.int32)
            return (starts, (t_tot - starts).clamp_max(_CHUNK_SIZE), torch.zeros_like(starts[:1]),
                    torch.full_like(starts[:1], n_c), n_c)
        chunk_starts = [i * _CHUNK_SIZE for i in range(n_c)]
        chunk_lens = [min(_CHUNK_SIZE, t_tot - s) for s in chunk_starts]
        seq_cstarts, seq_ccounts = [0], [n_c]
    else:
        cu = cu_seqlens.tolist()
        chunk_starts, chunk_lens, seq_cstarts, seq_ccounts = [], [], [], []
        for i in range(len(cu) - 1):
            s0, s1 = int(cu[i]), int(cu[i + 1])
            seq_cstarts.append(len(chunk_starts))
            cnt, pos = 0, s0
            while pos < s1:
                cl = min(_CHUNK_SIZE, s1 - pos)
                chunk_starts.append(pos)
                chunk_lens.append(cl)
                pos += cl
                cnt += 1
            seq_ccounts.append(cnt)
    return (
        torch.tensor(chunk_starts, dtype=torch.int32, device=device),
        torch.tensor(chunk_lens, dtype=torch.int32, device=device),
        torch.tensor(seq_cstarts, dtype=torch.int32, device=device),
        torch.tensor(seq_ccounts, dtype=torch.int32, device=device),
        len(chunk_starts),
    )


def native_chunk_gated_delta_varlen(
    mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor, cu_seqlens: torch.Tensor,
    slot_ids: torch.Tensor, state_pool: torch.Tensor, *,
    num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int,
    allow_neg_eigval: bool = False, init_state: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Chunkwise parallel Tensor Core WY gated-delta prefill (varlen or single sequence)."""
    t_tot, H = int(mixed_qkv.shape[0]), int(num_v_heads)
    dk, dv = int(head_k_dim), int(head_v_dim)
    key_dim, ratio, k_segs = int(num_k_heads) * dk, H // int(num_k_heads), int(slot_ids.shape[0])
    if t_tot == 0 or k_segs <= 0:
        return torch.empty((t_tot, H, dv), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    if (not _HAS_TRITON or not mixed_qkv.is_cuda or dk > 256 or dv > 256
            or mixed_qkv.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        return None

    m_c, b_c, a_c = mixed_qkv.contiguous(), b.contiguous(), a.contiguous()
    alog_c, dtb_c, slot_c = contig_1d(A_log), contig_1d(dt_bias), contig_1d(slot_ids)
    use_fp32 = (m_c.dtype == torch.float32)
    work_dt = torch.float32 if use_fp32 else m_c.dtype

    block_k, block_v_full = max(16, triton.next_power_of_2(dk)), max(16, triton.next_power_of_2(dv))
    block_v_tile = min(32 if (use_fp32 or dk >= 128) else 64, block_v_full)
    if use_fp32 and _CHUNK_SIZE * (3 * block_k + block_v_tile) * m_c.element_size() > device_smem_optin(m_c.device):
        return None

    q_buf = torch.empty((H, t_tot, dk), dtype=work_dt, device=m_c.device)
    k_buf = torch.empty((H, t_tot, dk), dtype=work_dt, device=m_c.device)
    v_buf = torch.empty((H, t_tot, dv), dtype=work_dt, device=m_c.device)
    g_buf = torch.empty((H, t_tot), dtype=torch.float32, device=m_c.device)
    beta_buf = torch.empty((H, t_tot), dtype=torch.float32, device=m_c.device)

    n_stages_recur = 1 if (use_fp32 or dk >= 128) else 2
    n_stages_wy = 1 if (use_fp32 or dk >= 128 or dv >= 128) else 2
    use_pdl, pdl_kw = device_pdl(m_c.device)

    _gd_prep_varlen_kernel[(t_tot, H)](
        m_c, b_c, a_c, alog_c, dtb_c, q_buf, k_buf, v_buf, g_buf, beta_buf,
        m_c.stride(0), b_c.stride(0), b_c.stride(1), a_c.stride(0), a_c.stride(1),
        q_buf.stride(0), q_buf.stride(1), q_buf.stride(2),
        k_buf.stride(0), k_buf.stride(1), k_buf.stride(2),
        v_buf.stride(0), v_buf.stride(1), v_buf.stride(2),
        g_buf.stride(0), g_buf.stride(1), beta_buf.stride(0), beta_buf.stride(1),
        t_tot, KEY_DIM=key_dim, RATIO=ratio, DK=dk, DV=dv, BLOCK_K=block_k, BLOCK_V=block_v_full,
        ALLOW_NEG_EIG=bool(allow_neg_eigval), LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )

    c_starts, c_lens, seq_cs, seq_cc, total_chunks = _build_chunk_metadata(cu_seqlens, m_c.device, t_tot, k_segs)
    g_cum = torch.empty((total_chunks, H, _CHUNK_SIZE), dtype=torch.float32, device=m_c.device)
    m_inv = torch.empty((total_chunks, H, _CHUNK_SIZE, _CHUNK_SIZE), dtype=torch.float32, device=m_c.device)

    _chunk_gd_solve_m_kernel[(total_chunks, H)](
        k_buf, g_buf, beta_buf, c_starts, c_lens, g_cum, m_inv,
        k_buf.stride(0), k_buf.stride(1), k_buf.stride(2),
        g_buf.stride(0), g_buf.stride(1), beta_buf.stride(0), beta_buf.stride(1),
        g_cum.stride(0), g_cum.stride(1), g_cum.stride(2),
        m_inv.stride(0), m_inv.stride(1), m_inv.stride(2), m_inv.stride(3),
        DK=dk, BLOCK_K=block_k, USE_FP32_DOT=use_fp32, LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )

    w_buf = torch.empty((H, t_tot, dk), dtype=work_dt, device=m_c.device)
    u_buf = torch.empty((H, t_tot, dv), dtype=work_dt, device=m_c.device)
    _chunk_gd_wy_kernel[(total_chunks, H)](
        k_buf, v_buf, beta_buf, g_cum, m_inv, c_starts, c_lens, w_buf, u_buf,
        k_buf.stride(0), k_buf.stride(1), k_buf.stride(2),
        v_buf.stride(0), v_buf.stride(1), v_buf.stride(2),
        beta_buf.stride(0), beta_buf.stride(1),
        g_cum.stride(0), g_cum.stride(1), g_cum.stride(2),
        m_inv.stride(0), m_inv.stride(1), m_inv.stride(2), m_inv.stride(3),
        w_buf.stride(0), w_buf.stride(1), w_buf.stride(2),
        u_buf.stride(0), u_buf.stride(1), u_buf.stride(2),
        DK=dk, DV=dv, BLOCK_K=block_k, BLOCK_V=block_v_full,
        USE_FP32_DOT=use_fp32, LAUNCH_PDL=use_pdl, num_warps=4, num_stages=n_stages_wy, **pdl_kw,
    )
    del m_inv, v_buf, g_buf, beta_buf

    out = torch.empty((t_tot, H, dv), dtype=m_c.dtype, device=m_c.device)
    has_init = init_state is not None
    si = init_state.contiguous() if has_init else state_pool
    _chunk_gd_recur_o_kernel[(k_segs * H, triton.cdiv(dv, block_v_tile))](
        q_buf, k_buf, w_buf, u_buf, g_cum,
        seq_cs, seq_cc, c_starts, c_lens, slot_c, si, state_pool, out,
        q_buf.stride(0), q_buf.stride(1), q_buf.stride(2),
        k_buf.stride(0), k_buf.stride(1), k_buf.stride(2),
        w_buf.stride(0), w_buf.stride(1), w_buf.stride(2),
        u_buf.stride(0), u_buf.stride(1), u_buf.stride(2),
        g_cum.stride(0), g_cum.stride(1), g_cum.stride(2),
        si.stride(0), si.stride(1), si.stride(2), si.stride(3),
        state_pool.stride(0), state_pool.stride(1), state_pool.stride(2), state_pool.stride(3),
        out.stride(1), out.stride(0), out.stride(2),
        H, DK=dk, DV=dv, BLOCK_K=block_k, BLOCK_V=block_v_tile,
        HAS_INIT_STATE=has_init, USE_FP32_DOT=use_fp32, LAUNCH_PDL=use_pdl,
        num_warps=4, num_stages=n_stages_recur, **pdl_kw,
    )
    return out


def _launch_gd_slot_step_fused(
    mixed_qkv, b, a, A_log, dt_bias, state_pool, slot_ids,
    num_k_heads, num_v_heads, head_k_dim, head_v_dim, allow_neg_eigval,
):
    B, H = int(mixed_qkv.shape[0]), int(num_v_heads)
    dk, dv = int(head_k_dim), int(head_v_dim)
    key_dim, ratio = int(num_k_heads) * dk, H // int(num_k_heads)
    out = torch.empty((B, H, dv), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    if B == 0:
        return out
    if (not _HAS_TRITON or not mixed_qkv.is_cuda or not state_pool.is_cuda
            or dk > 256 or dv > 256
            or mixed_qkv.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        q_raw, k_raw, v_raw = torch.split(mixed_qkv, [key_dim, key_dim, H * dv], dim=-1)
        q, k, v = q_raw.reshape(B, num_k_heads, dk).float(), k_raw.reshape(B, num_k_heads, dk).float(), v_raw.reshape(B, H, dv).float()
        if ratio > 1:
            q, k = q.repeat_interleave(ratio, dim=1), k.repeat_interleave(ratio, dim=1)
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (dk ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        beta = b.float().sigmoid() * (2.0 if allow_neg_eigval else 1.0)
        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
        for bi, sid in enumerate(slot_ids.tolist()):
            if sid < 0:
                out[bi].zero_()
                continue
            st, o_bi = _gd_step_pytorch(state_pool[sid].float(), q[bi], k[bi], v[bi], g[bi], beta[bi], False)
            state_pool[sid].copy_(st.to(state_pool.dtype))
            out[bi].copy_(o_bi.to(out.dtype))
        return out

    m_c, b_c, a_c = mixed_qkv.contiguous(), b.contiguous(), a.contiguous()
    alog_c, dtb_c, slot_c = contig_1d(A_log), contig_1d(dt_bias), contig_1d(slot_ids)
    block_k, block_v = _gd_block_dims(dk, dv)
    use_pdl, pdl_kw = device_pdl(m_c.device)
    _gd_slot_step_fused_kernel[(B * H, triton.cdiv(dv, block_v))](
        m_c, b_c, a_c, alog_c, dtb_c, state_pool, slot_c, out,
        m_c.stride(0), b_c.stride(0), b_c.stride(1), a_c.stride(0), a_c.stride(1),
        state_pool.stride(0), state_pool.stride(1), state_pool.stride(2), state_pool.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        KEY_DIM=key_dim, NUM_V_HEADS=H, RATIO=ratio, DK=dk, DV=dv, BLOCK_K=block_k, BLOCK_V=block_v,
        ALLOW_NEG_EIG=bool(allow_neg_eigval), LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )
    return out


@torch.library.custom_op('infergen::native_gated_delta_slot_step_fused', mutates_args=('state_pool',))
def _native_gd_slot_step_fused_op(
    mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor,
    state_pool: torch.Tensor, slot_ids: torch.Tensor,
    num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int,
    allow_neg_eigval: bool,
) -> torch.Tensor:
    return _launch_gd_slot_step_fused(
        mixed_qkv, b, a, A_log, dt_bias, state_pool, slot_ids,
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, allow_neg_eigval,
    )


@_native_gd_slot_step_fused_op.register_fake
def _native_gd_slot_step_fused_fake(
    mixed_qkv: torch.Tensor, b: torch.Tensor, a: torch.Tensor,
    A_log: torch.Tensor, dt_bias: torch.Tensor,
    state_pool: torch.Tensor, slot_ids: torch.Tensor,
    num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int,
    allow_neg_eigval: bool,
) -> torch.Tensor:
    return torch.empty((mixed_qkv.shape[0], num_v_heads, head_v_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)


def native_gated_delta_slot_step_fused(
    mixed_qkv, b, a, A_log, dt_bias, state_pool, slot_ids,
    num_k_heads, num_v_heads, head_k_dim, head_v_dim, allow_neg_eigval=False,
):
    args = (
        mixed_qkv, b, a, A_log, dt_bias, state_pool, slot_ids,
        int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim), bool(allow_neg_eigval),
    )
    if eager_fast_ok(mixed_qkv):
        return _launch_gd_slot_step_fused(*args)
    return torch.ops.infergen.native_gated_delta_slot_step_fused(*args)
