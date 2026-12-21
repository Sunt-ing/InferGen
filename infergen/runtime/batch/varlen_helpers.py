"""Variable-length packed prefill and fused ring-conv helpers for NativeBatchEngine."""
import torch

from infergen.compiler.program import _replay_layout, _replay_layout_axis
from infergen.compiler.program.banks import _get_ordered_conv_weights
from infergen.runtime.batch.helpers import _write_ring_slice
from infergen.kernels import (
    native_slot_conv1d_step,
    native_varlen_causal_conv1d,
    native_varlen_causal_sdpa,
    native_varlen_causal_shift,
    native_varlen_kv_deposit,
    native_varlen_ring_deposit,
)


def _restore_conv_out_2d(out_2d, ndim, t_axis, c_axis, t_len, channels):
    out_sh = [1] * ndim
    out_sh[t_axis] = t_len
    out_sh[c_axis] = channels
    return out_2d.view(out_sh) if t_axis < c_axis else out_2d.transpose(0, 1).view(out_sh)


def _batched_source_row_fused(base_val, ring_pool, slot_ids, detail, b_axis, span, update_state):
    """Fast single-kernel Triton path for causal depthwise conv1d + optional in-place ring update.

    Returns None when the layout/taps require the general PyTorch helper fallback.
    """
    offsets = detail.get('offsets')
    if not offsets or not base_val.is_cuda or not ring_pool.is_cuda:
        return None
    k_taps = len(offsets)
    max_off = max(offsets)
    if k_taps > 16 or span > 16 or max_off != k_taps - 1 or len(set(offsets)) != k_taps or span < max_off:
        return None
    layout = detail.get('layout')
    out_t_axis = _replay_layout_axis(base_val.ndim, layout, b_axis)
    channel_axis = detail['channel_axis']
    if out_t_axis is None or out_t_axis == channel_axis:
        return None
    # Fast 2D/3D (1, B, C) or (B, C) channel-last / channel-first layouts with unit outer dims.
    if layout is not None:
        return None
    channels = int(detail['weights'].shape[0])
    B = int(slot_ids.shape[0])
    if base_val.shape[b_axis] != B or base_val.shape[channel_axis] != channels:
        return None
    other_dims = [i for i in range(base_val.ndim) if i not in (b_axis, channel_axis)]
    if any(base_val.shape[i] != 1 for i in other_dims):
        return None

    w_mat, b_vec, _ = _get_ordered_conv_weights(detail, base_val.dtype, base_val.device, contiguous_taps=True)

    x_2d = base_val.movedim((b_axis, channel_axis), (0, 1)).reshape(B, channels)
    # View ring_pool (max_slots+1, ..., span, ...) as (max_slots+1, span, channels) or (max_slots+1, channels, span).
    t_dim_pool = b_axis + 1
    c_dim_pool = channel_axis + 1
    if t_dim_pool < c_dim_pool:
        st_3d = ring_pool.view(ring_pool.shape[0], span, channels)
        state_time_dim = 1
    else:
        st_3d = ring_pool.view(ring_pool.shape[0], channels, span)
        state_time_dim = 2
    out_2d = native_slot_conv1d_step(
        x_2d, st_3d, w_mat, b_vec, slot_ids,
        state_time_dim=state_time_dim, apply_silu=False, update_state=update_state,
    )
    return _restore_conv_out_2d(out_2d, base_val.ndim, b_axis, channel_axis, B, channels)


def _packed_kv_deposit_v2(
    fv, kv_pool, seg_starts, seg_lens, cu_seqlens, max_seqlen,
    slot_ids_list, slot_ids_t, faxis, kv_mode, block_table, block_size,
):
    """Deposit packed prefill segments into dense, ring-windowed, or paged KV pool."""
    k_segs = len(seg_lens)
    if kv_mode == 'dense' and k_segs > 1 and len(set(seg_lens)) == 1 and not fv.is_cuda:
        seg_l = seg_lens[0]
        fv_k = fv.unflatten(faxis, (k_segs, seg_l)).movedim(faxis, 0)
        kv_pool.narrow(faxis + 1, 0, seg_l).index_copy_(0, slot_ids_t, fv_k)
        return
    if fv.is_cuda and kv_pool.is_cuda:
        native_varlen_kv_deposit(
            fv, kv_pool, cu_seqlens, slot_ids_t, faxis, max_seqlen,
            ring_mod=(kv_mode == 'ring'),
            block_table=(block_table if kv_mode == 'paged' else None),
            block_size=(block_size if kv_mode == 'paged' else 0),
        )
        return
    cap = int(kv_pool.shape[faxis + 1])
    for s_i, L_i, slot_i in zip(seg_starts, seg_lens, slot_ids_list):
        seg = fv.narrow(faxis, s_i, L_i)
        if kv_mode == 'dense':
            kv_pool[slot_i].narrow(faxis, 0, L_i).copy_(seg)
        elif kv_mode == 'ring':
            _write_ring_slice(kv_pool[slot_i], seg, faxis, 0, cap)
        else:
            for lb in range((L_i + block_size - 1) // block_size):
                pb = int(block_table[slot_i, lb].item())
                lo = lb * block_size
                cnt = min(block_size, L_i - lo)
                kv_pool[pb].narrow(faxis, 0, cnt).copy_(seg.narrow(faxis, lo, cnt))


def _packed_dkv_deposit_v2(
    init_fn, dkv_pool, src_fvs, src_axes, subpos, dkv_ax, seg_starts, seg_lens, slot_ids_list, ring_mod,
):
    """Seed per-slot derived KV pool rows directly from packed frontier tensors."""
    cap = int(dkv_pool.shape[dkv_ax + 1])
    for s_i, L_i, sid in zip(seg_starts, seg_lens, slot_ids_list):
        src_prevs = [fv.narrow(ax, s_i, L_i) for fv, ax in zip(src_fvs, src_axes)]
        init_val = init_fn(*src_prevs)
        if not ring_mod:
            dkv_pool[sid].narrow(dkv_ax, 0, L_i * subpos).copy_(init_val)
        else:
            _write_ring_slice(dkv_pool[sid], init_val, dkv_ax, 0, cap)


def _detect_equal_len_sdpa(sub):
    """Return (q_idx, k_idx, v_idx, scale, cast_dt, win, k_trans, q_fn, out_hdims) for direct SDPA."""
    if hasattr(sub, '_get_fast_batched_decode_kernel'):
        sub._get_fast_batched_decode_kernel()
    spec = getattr(sub, '_direct_sdpa', None)
    if spec is None or len(sub.frontier) < 3 or sub.output_axis != 2:
        return None
    if len(spec) == 9:
        q_idx, k_idx, v_idx, sc, cast_dt, win, k_trans, q_fn, out_hdims = spec
    elif len(spec) == 6:
        q_idx, k_idx, v_idx, sc, cast_dt, win = spec
        k_trans, q_fn, out_hdims = False, None, None
    else:
        q_idx, k_idx, v_idx, sc, cast_dt = spec
        win, k_trans, q_fn, out_hdims = 0, False, None, None
    if k_idx == v_idx or (q_idx >= 0 and q_idx in (k_idx, v_idx)):
        return None
    vals = [f.meta.get('val') for f in sub.frontier]
    vk, vv = vals[k_idx], vals[v_idx]
    if not isinstance(vk, torch.Tensor) or not isinstance(vv, torch.Tensor) or vk.dtype != vv.dtype:
        return None
    ax_k, ax_v = sub.frontier_axes[k_idx], sub.frontier_axes[v_idx]
    if q_fn is None:
        if q_idx < 0 or len(sub.frontier) != 3:
            return None
        vq = vals[q_idx]
        ax_q = sub.frontier_axes[q_idx]
        if (not isinstance(vq, torch.Tensor) or vq.dtype != vk.dtype
                or not (sub._frontier_newest[q_idx] and vq.ndim == 4 and vq.shape[0] == 1 and ax_q == 2)):
            return None
    if k_trans:
        if not (vk.ndim == 4 and vk.shape[0] == 1 and ax_k == 3):
            return None
    elif not ((vk.ndim == 4 and vk.shape[0] == 1 and ax_k == 2)
              or (vk.ndim == 5 and vk.shape[0] == 1 and vk.shape[2] == 1 and ax_k == 3)):
        return None
    if not ((vv.ndim == 4 and vv.shape[0] == 1 and ax_v == 2)
            or (vv.ndim == 5 and vv.shape[0] == 1 and vv.shape[2] == 1 and ax_v == 3)):
        return None
    return (q_idx, k_idx, v_idx, sc, cast_dt, int(win), bool(k_trans), q_fn, out_hdims)


def _packed_history_prefill_v2(
    fast_k, frontier_axes, out_axis, direct_sdpa_spec, f_args,
    seg_starts, seg_lens, cu_seqlens, max_seqlen,
):
    """Evaluate causal / sliding-window attention over packed prompts in 1 launch when possible."""
    k_segs = len(seg_lens)
    if direct_sdpa_spec is not None:
        if len(direct_sdpa_spec) == 9:
            q_idx, k_idx, v_idx, sc, cast_dt, win, k_trans, q_fn, out_hdims = direct_sdpa_spec
        else:
            q_idx, k_idx, v_idx, sc, cast_dt, win = direct_sdpa_spec
            k_trans, q_fn, out_hdims = False, None, None
        t_tot = sum(seg_lens)
        fq = q_fn(*f_args, t_tot) if q_fn is not None else f_args[q_idx]
        fk, fv = f_args[k_idx], f_args[v_idx]
        fk4 = fk.squeeze(-3) if fk.ndim == 5 else fk
        if k_trans:
            fk4 = fk4.transpose(-2, -1)
        fv4 = fv.squeeze(-3) if fv.ndim == 5 else fv
        if fq.ndim == 4 and fq.shape[0] == 1 and fq.shape[2] == t_tot and fq.dtype == fk4.dtype == fv4.dtype:
            if k_segs > 1 and win == 0 and len(set(seg_lens)) == 1:
                seg_l = seg_lens[0]
                h_q = fq.shape[1]
                h_kv = fk4.shape[1]
                d_v = fv4.shape[3]
                q_k = fq.squeeze(0).unflatten(1, (k_segs, seg_l)).transpose(0, 1)
                k_k = fk4.squeeze(0).unflatten(1, (k_segs, seg_l)).transpose(0, 1)
                v_k = fv4.squeeze(0).unflatten(1, (k_segs, seg_l)).transpose(0, 1)
                if cast_dt is not None:
                    q_k, k_k, v_k = q_k.to(cast_dt), k_k.to(cast_dt), v_k.to(cast_dt)
                out_k = torch.nn.functional.scaled_dot_product_attention(
                    q_k, k_k, v_k, scale=sc, is_causal=True, enable_gqa=(h_q != h_kv),
                )
                res = out_k.transpose(0, 1).reshape(1, h_q, t_tot, d_v)
                if cast_dt is not None:
                    res = res.to(cast_dt)
                if out_hdims is not None:
                    res = res.reshape(*out_hdims, t_tot, -1)
                return res
            if fq.is_cuda and (k_segs > 1 or win > 0):
                res = native_varlen_causal_sdpa(
                    fq, fk4, fv4, cu_seqlens, max_seqlen, scale=sc, window=win,
                )
                if cast_dt is not None:
                    res = res.to(cast_dt)
                if out_hdims is not None:
                    res = res.reshape(*out_hdims, t_tot, -1)
                return res
    pieces = [
        fast_k(*(a.narrow(ax, s_i, L_i) for a, ax in zip(f_args, frontier_axes)), L_i, L_i)
        for s_i, L_i in zip(seg_starts, seg_lens)
    ]
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=out_axis)


def _packed_source_row_prefill_v2(base_val, seg_starts, seg_lens, cu_seqlens, max_seqlen, detail, b_axis, fallback_fn):
    """Single-launch varlen causal shift or depthwise conv1d for packed prefill, with fallback."""
    offsets = detail.get('offsets')
    fill = detail.get('fill')
    layout = detail.get('layout')
    if (not offsets and fill is None and base_val.is_cuda and len(seg_lens) > 1
            and len(set(seg_lens)) > 1):
        off = int(detail.get('offset', 0))
        if off > 0 and base_val.ndim >= 2:
            ax = b_axis % base_val.ndim
            if ax in (base_val.ndim - 2, base_val.ndim - 1) and all(base_val.shape[i] == 1 for i in range(base_val.ndim - 2)):
                shifted = native_varlen_causal_shift(base_val, cu_seqlens, max_seqlen, off, ax)
                return _replay_layout(shifted, layout)[0] if layout else shifted
    if (offsets and fill is None and base_val.is_cuda and len(seg_lens) > 1
            and len(set(seg_lens)) > 1):
        max_off = max(offsets)
        k_taps = len(offsets)
        if k_taps <= 16 and max_off == k_taps - 1 and len(set(offsets)) == k_taps:
            out_t_axis = _replay_layout_axis(base_val.ndim, layout, b_axis)
            channel_axis = detail['channel_axis']
            if out_t_axis is not None and out_t_axis != channel_axis:
                full_in = _replay_layout(base_val, layout, (b_axis,))[0] if layout else base_val
                channels = int(detail['weights'].shape[0])
                other_dims = [i for i in range(full_in.ndim) if i not in (out_t_axis, channel_axis)]
                if all(full_in.shape[i] == 1 for i in other_dims):
                    w_mat, b_vec, _ = _get_ordered_conv_weights(detail, full_in.dtype, full_in.device, contiguous_taps=True)
                    t_tot = int(full_in.shape[out_t_axis])
                    x_2d = full_in.movedim((out_t_axis, channel_axis), (0, 1)).reshape(t_tot, channels)
                    y_2d = native_varlen_causal_conv1d(x_2d, w_mat, b_vec, cu_seqlens, max_seqlen)
                    return _restore_conv_out_2d(y_2d, full_in.ndim, out_t_axis, channel_axis, t_tot, channels)
    return fallback_fn(base_val, seg_starts, seg_lens, detail, b_axis)


def _packed_ring_deposit_v2(
    base_val, ring_pool, seg_starts, seg_lens, cu_seqlens, slot_ids_list, slot_ids_t,
    b_axis, span, fill, fallback_fn,
):
    """Single-launch varlen trailing ring deposit on CUDA (channel-last and channel-first)."""
    if fill is None and base_val.is_cuda and ring_pool.is_cuda and span <= 16 and len(seg_lens) > 1:
        ax = b_axis % base_val.ndim
        t_tot = int(base_val.shape[ax])
        if base_val.ndim >= 2 and all(base_val.shape[i] == 1 for i in range(base_val.ndim - 2)):
            if ax == base_val.ndim - 2:
                C = int(base_val.shape[-1])
                src_2d = base_val.view(t_tot, C)
                rp_3d = ring_pool.view(ring_pool.shape[0], span, C)
                native_varlen_ring_deposit(src_2d, rp_3d, cu_seqlens, slot_ids_t, span)
                return
            if ax == base_val.ndim - 1:
                C = int(base_val.shape[-2])
                src_2d = base_val.view(C, t_tot).transpose(0, 1)
                rp_3d = ring_pool.view(ring_pool.shape[0], C, span).transpose(1, 2)
                native_varlen_ring_deposit(src_2d, rp_3d, cu_seqlens, slot_ids_t, span)
                return
    fallback_fn(base_val, ring_pool, seg_starts, seg_lens, slot_ids_list, slot_ids_t, b_axis, span, fill)


def _packed_gd_prefill_v2(
    sub, src_v, seg_starts, seg_lens, cu_seqlens, max_seqlen,
    slot_ids_list, slot_ids_t, gd_pool_tuple, fallback_fn,
):
    """Single-pass varlen packed gated-delta/key-decay prefill on CUDA with fallback."""
    if (src_v.is_cuda and src_v.ndim == 3 and src_v.shape[0] == 1
            and len(seg_lens) >= 1 and hasattr(sub, 'step_varlen_packed')):
        res = sub.step_varlen_packed(src_v, cu_seqlens, max_seqlen, slot_ids_t, gd_pool_tuple)
        if res is not None:
            return res
    return fallback_fn(sub, src_v, seg_starts, seg_lens, slot_ids_list, slot_ids_t, gd_pool_tuple)
