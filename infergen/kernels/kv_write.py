"""Unified Layer 0 KV write kernels and custom ops (static, batched, ring, pair, paged)."""
from __future__ import annotations
import math
import torch

from infergen.kernels.device import _HAS_TRITON, contig_1d, device_pdl, tl, triton

if _HAS_TRITON:
    @triton.jit
    def _kv_write_kernel(
        ks_ptr, vs_ptr, kd_ptr, vd_ptr, bt_ptr, slot_ids_ptr, pos_ptr,
        k_width, v_width, max_slots, cap_or_nblks, max_blks_per_seq,
        sbt_s, sbt_b,
        sks_r, sks_b, sks_c, svs_r, svs_b, svs_c,
        skd_s, skd_r, skd_t, skd_c, svd_s, svd_r, svd_t, svd_c,
        BLOCK_SIZE: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BATCHED: tl.constexpr,
        PAGED: tl.constexpr,
        RING_MOD: tl.constexpr,
        HAS_V: tl.constexpr,
        LAUNCH_PDL: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_c = tl.program_id(2)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_wait()
        if BATCHED:
            b64 = pid_b.to(tl.int64)
            slot = tl.load(slot_ids_ptr + b64).to(tl.int64)
            if slot < 0:
                if LAUNCH_PDL:
                    tl.extra.cuda.gdc_launch_dependents()
                return
            pos = tl.load(pos_ptr + b64).to(tl.int64)
        else:
            b64 = 0
            slot = 0
            pos = tl.load(pos_ptr).to(tl.int64)
        if PAGED:
            l_blk = pos // BLOCK_SIZE
            in_blk = pos % BLOCK_SIZE
            idx_ok = (slot < max_slots) & (pos >= 0) & (l_blk < max_blks_per_seq)
            tl.device_assert(idx_ok, 'paged kv write logical position out of range')
            safe_slot0 = tl.where(idx_ok, slot, 0)
            safe_lblk = tl.where(idx_ok, l_blk, 0)
            phys_blk = tl.load(bt_ptr + safe_slot0 * sbt_s + safe_lblk * sbt_b).to(tl.int64)
            ok = idx_ok & (phys_blk >= 0) & (phys_blk < cap_or_nblks)
            tl.device_assert(ok, 'paged kv write physical block out of range')
            safe_slot = tl.where(ok, phys_blk, 0)
            safe_pos = tl.where(ok, in_blk, 0)
        elif RING_MOD:
            ok = (pos >= 0) & (cap_or_nblks > 0)
            if BATCHED:
                ok = ok & (slot < max_slots)
            tl.device_assert(ok, 'batched ring kv write slot or position out of range')
            safe_slot = tl.where(ok, slot, 0) if BATCHED else 0
            safe_pos = tl.where(ok, pos % cap_or_nblks, 0)
        else:
            ok = (pos >= 0) & (pos < cap_or_nblks)
            if BATCHED:
                ok = ok & (slot < max_slots)
            tl.device_assert(ok, 'kv write slot or position out of range')
            safe_slot = tl.where(ok, slot, 0) if BATCHED else 0
            safe_pos = tl.where(ok, pos, 0)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        r64 = pid_r.to(tl.int64)
        c64 = offs_c.to(tl.int64)
        km = offs_c < k_width
        kv = tl.load(ks_ptr + r64 * sks_r + b64 * sks_b + c64 * sks_c, mask=km, other=0.0)
        tl.store(kd_ptr + safe_slot * skd_s + r64 * skd_r + safe_pos * skd_t + c64 * skd_c, kv, mask=km & ok)
        if HAS_V:
            vm = offs_c < v_width
            vv = tl.load(vs_ptr + r64 * svs_r + b64 * svs_b + c64 * svs_c, mask=vm, other=0.0)
            tl.store(vd_ptr + safe_slot * svd_s + r64 * svd_r + safe_pos * svd_t + c64 * svd_c, vv, mask=vm & ok)
        if LAUNCH_PDL:
            tl.extra.cuda.gdc_launch_dependents()


def _view_kv_3d(rows: torch.Tensor, pool: torch.Tensor, ax: int, B: int, has_pool_dim: bool = True):
    """Flatten (rows, pool) into (n_rows, B, width) and (dim0, n_rows, cap_tok, width)."""
    dim0 = int(pool.shape[0]) if has_pool_dim else 1
    cap = int(pool.shape[ax + (1 if has_pool_dim else 0)])
    tot = int(rows.shape[ax])
    s_rows = (tot // B) if B > 0 else 1
    if s_rows < 1 or s_rows * B != tot or cap % s_rows != 0:
        return None
    if ax < rows.ndim - 1:
        cap_tok = cap // s_rows
        n_rows = math.prod(rows.shape[:ax]) if ax > 0 else 1
        width = math.prod(rows.shape[ax + 1:]) * s_rows
        pool_4d = pool.view(dim0, n_rows, cap_tok, width)
        if rows.ndim == 4 and ax == 2 and rows.shape[0] == 1 and s_rows == 1:
            rows_3d = rows.squeeze(0)
        elif rows.ndim == 3 and ax == 1 and s_rows == 1:
            rows_3d = rows
        else:
            rows_3d = rows.contiguous().view(n_rows, B, width)
        return rows_3d, pool_4d, n_rows, width, cap_tok
    if s_rows != 1:
        return None
    if rows.ndim >= 2:
        n_rows = math.prod(rows.shape[:ax - 1]) if ax > 1 else 1
        width = int(rows.shape[ax - 1])
        pool_4d = pool.view(dim0, n_rows, width, cap).transpose(2, 3)
        if rows.ndim == 3:
            rows_3d = rows.transpose(1, 2)
        elif rows.ndim == 4 and rows.shape[0] == 1:
            rows_3d = rows.squeeze(0).transpose(1, 2)
        else:
            rows_3d = rows.contiguous().view(n_rows, width, B).transpose(1, 2)
        return rows_3d, pool_4d, n_rows, width, cap
    return rows.contiguous().view(1, B, 1), pool.view(dim0, 1, cap, 1), 1, 1, cap


def _kv_write_cpu_fallback(
    k_rows, v_rows, k_pool, v_pool, slot_ids, pos_vec, ax, B, *,
    batched: bool, ring_mod: bool, paged: bool, block_table, block_size: int, has_v: bool,
) -> None:
    s_rows = int(k_rows.shape[ax]) // B
    if not batched:
        idx = int(pos_vec.item()) * s_rows
        k_pool.narrow(ax, idx, s_rows).copy_(k_rows)
        if has_v:
            v_pool.narrow(ax, idx, s_rows).copy_(v_rows)
        return
    cap_tok = int(k_pool.shape[ax + 1]) // max(1, s_rows)
    for b in range(B):
        sid = int(slot_ids[b].item())
        if sid < 0:
            continue
        pos = int(pos_vec[b].item())
        if paged:
            pblk = int(block_table[sid, pos // block_size].item())
            in_b = pos % block_size
            k_pool[pblk].narrow(ax, in_b * s_rows, s_rows).copy_(k_rows.narrow(ax, b * s_rows, s_rows))
            if has_v:
                v_pool[pblk].narrow(ax, in_b * s_rows, s_rows).copy_(v_rows.narrow(ax, b * s_rows, s_rows))
        else:
            p = (pos % cap_tok) if ring_mod else pos
            k_pool[sid].narrow(ax, p * s_rows, s_rows).copy_(k_rows.narrow(ax, b * s_rows, s_rows))
            if has_v:
                v_pool[sid].narrow(ax, p * s_rows, s_rows).copy_(v_rows.narrow(ax, b * s_rows, s_rows))


def _run_kv_write(
    k_rows: torch.Tensor, k_pool: torch.Tensor, pos_vec: torch.Tensor, axis: int, *,
    v_rows: torch.Tensor | None = None, v_pool: torch.Tensor | None = None,
    slot_ids: torch.Tensor | None = None, ring_mod: bool = False,
    block_table: torch.Tensor | None = None, block_size: int = 0,
) -> None:
    batched = slot_ids is not None
    paged = block_table is not None
    B = int(slot_ids.shape[0]) if batched else 1
    if B == 0:
        return
    ax = axis % k_rows.ndim
    has_v = (v_pool is not None and (v_pool.data_ptr() != k_pool.data_ptr() or v_rows.data_ptr() != k_rows.data_ptr()))
    can_k = _HAS_TRITON and k_pool.is_cuda and k_rows.is_cuda and k_pool.is_contiguous()
    vk = _view_kv_3d(k_rows, k_pool, ax, B, has_pool_dim=batched) if can_k else None
    if has_v:
        can_v = _HAS_TRITON and v_pool.is_cuda and v_rows.is_cuda and v_pool.is_contiguous()
        vv = _view_kv_3d(v_rows, v_pool, ax, B, has_pool_dim=batched) if can_v else None
    else:
        vv = vk
    pair_ok = (
        vk is not None and vv is not None and vk[2] == vv[2] and vk[4] == vv[4]
        and (not batched or not has_v or int(k_pool.shape[0]) == int(v_pool.shape[0]))
        and (not paged or vk[4] == block_size)
    )
    if not pair_ok:
        if has_v and not paged:
            _run_kv_write(k_rows, k_pool, pos_vec, axis, slot_ids=slot_ids, ring_mod=ring_mod)
            _run_kv_write(v_rows, v_pool, pos_vec, axis, slot_ids=slot_ids, ring_mod=ring_mod)
            return
        _kv_write_cpu_fallback(
            k_rows, v_rows, k_pool, v_pool, slot_ids, pos_vec, ax, B,
            batched=batched, ring_mod=ring_mod, paged=paged,
            block_table=block_table, block_size=block_size, has_v=has_v,
        )
        return
    kr3, kp4, n_rows, kw, cap_tok = vk
    vr3, vp4, _, vw, _ = vv
    slot_c = contig_1d(slot_ids) if batched else pos_vec
    pos_c = contig_1d(pos_vec) if batched else pos_vec
    bt_c = block_table if paged else pos_c
    sbt_s, sbt_b = (block_table.stride(0), block_table.stride(1)) if paged else (0, 0)
    max_slots = int(block_table.shape[0]) if paged else (int(k_pool.shape[0]) if batched else 1)
    cap_or_nblks = int(k_pool.shape[0]) if paged else cap_tok
    max_blks = int(block_table.shape[1]) if paged else 0
    max_w = max(kw, vw) if has_v else kw
    block_c = min(256, max(16, triton.next_power_of_2(max_w)))
    use_pdl, pdl_kw = device_pdl(k_pool.device)
    _kv_write_kernel[(B, n_rows, triton.cdiv(max_w, block_c))](
        kr3, vr3, kp4, vp4, bt_c, slot_c, pos_c,
        kw, vw, max_slots, cap_or_nblks, max_blks,
        sbt_s, sbt_b,
        kr3.stride(0), kr3.stride(1) if batched else 0, kr3.stride(2),
        vr3.stride(0), vr3.stride(1) if batched else 0, vr3.stride(2),
        kp4.stride(0) if batched else 0, kp4.stride(1), kp4.stride(2), kp4.stride(3),
        vp4.stride(0) if batched else 0, vp4.stride(1), vp4.stride(2), vp4.stride(3),
        BLOCK_SIZE=max(1, int(block_size)), BLOCK_C=block_c,
        BATCHED=batched, PAGED=paged, RING_MOD=ring_mod, HAS_V=has_v,
        LAUNCH_PDL=use_pdl, num_warps=4, **pdl_kw,
    )


@torch.library.custom_op('infergen::native_kv_write', mutates_args=('buf',))
def _native_kv_write_op(row: torch.Tensor, buf: torch.Tensor, pos_t: torch.Tensor, axis: int) -> None:
    _run_kv_write(row, buf, pos_t, axis)


@_native_kv_write_op.register_fake
def _native_kv_write_fake(row: torch.Tensor, buf: torch.Tensor, pos_t: torch.Tensor, axis: int) -> None:
    return None


@torch.library.custom_op('infergen::native_kv_pair_write', mutates_args=('k_buf', 'v_buf'))
def _native_kv_pair_write_op(
    k_row: torch.Tensor, v_row: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor,
    pos_t: torch.Tensor, axis: int,
) -> None:
    _run_kv_write(k_row, k_buf, pos_t, axis, v_rows=v_row, v_pool=v_buf)


@_native_kv_pair_write_op.register_fake
def _native_kv_pair_write_fake(
    k_row: torch.Tensor, v_row: torch.Tensor, k_buf: torch.Tensor, v_buf: torch.Tensor,
    pos_t: torch.Tensor, axis: int,
) -> None:
    return None


@torch.library.custom_op('infergen::native_batched_kv_write', mutates_args=('pool',))
def _native_batched_kv_write_op(
    rows: torch.Tensor, pool: torch.Tensor, slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int,
) -> None:
    _run_kv_write(rows, pool, pos_vec, axis, slot_ids=slot_ids, ring_mod=False)


@_native_batched_kv_write_op.register_fake
def _native_batched_kv_write_fake(
    rows: torch.Tensor, pool: torch.Tensor, slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int,
) -> None:
    return None


@torch.library.custom_op('infergen::native_batched_kv_write_ring', mutates_args=('pool',))
def _native_batched_kv_write_ring_op(
    rows: torch.Tensor, pool: torch.Tensor, slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int,
) -> None:
    _run_kv_write(rows, pool, pos_vec, axis, slot_ids=slot_ids, ring_mod=True)


@_native_batched_kv_write_ring_op.register_fake
def _native_batched_kv_write_ring_fake(
    rows: torch.Tensor, pool: torch.Tensor, slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int,
) -> None:
    return None


@torch.library.custom_op('infergen::native_batched_kv_pair_write', mutates_args=('k_pool', 'v_pool'))
def _native_batched_kv_pair_write_op(
    k_rows: torch.Tensor, v_rows: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int, ring_mod: bool,
) -> None:
    _run_kv_write(k_rows, k_pool, pos_vec, axis, v_rows=v_rows, v_pool=v_pool, slot_ids=slot_ids, ring_mod=ring_mod)


@_native_batched_kv_pair_write_op.register_fake
def _native_batched_kv_pair_write_fake(
    k_rows: torch.Tensor, v_rows: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int, ring_mod: bool,
) -> None:
    return None


@torch.library.custom_op('infergen::native_paged_kv_pair_write', mutates_args=('k_pool', 'v_pool'))
def _native_paged_kv_pair_write_op(
    k_rows: torch.Tensor, v_rows: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    block_table: torch.Tensor, slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int, block_size: int,
) -> None:
    _run_kv_write(
        k_rows, k_pool, pos_vec, axis, v_rows=v_rows, v_pool=v_pool,
        slot_ids=slot_ids, block_table=block_table, block_size=block_size,
    )


@_native_paged_kv_pair_write_op.register_fake
def _native_paged_kv_pair_write_fake(
    k_rows: torch.Tensor, v_rows: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    block_table: torch.Tensor, slot_ids: torch.Tensor, pos_vec: torch.Tensor, axis: int, block_size: int,
) -> None:
    return None
