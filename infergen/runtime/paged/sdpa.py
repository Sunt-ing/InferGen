"""PyTorch paged SDPA fallback and unified paged_sdpa entry point."""

import torch

from infergen.runtime.paged.rows import _HAS_TRITON
from infergen.runtime.paged.sdpa_triton import (
    _get_cached_bt,
    _get_cached_runs,
    _paged_sdpa_triton,
)

def _causal_mask(k_lo, k_hi, q_pos, window, device):
    k_pos = torch.arange(k_lo, k_hi, device=device)[None, :]
    m = k_pos <= q_pos
    return m if window == 0 else m & (k_pos > q_pos - window)

def _sdpa_call(q_3d, k_3d, v_3d, scale, g, *, attn_mask=None, is_causal=False):
    return torch.nn.functional.scaled_dot_product_attention(
        q_3d.unsqueeze(0), k_3d.unsqueeze(0), v_3d.unsqueeze(0),
        attn_mask=attn_mask, scale=scale, is_causal=is_causal, enable_gqa=(g > 1),
    ).squeeze(0)

def _paged_sdpa_pytorch(q_3d, k_4d, v_4d, k_slots, v_slots, seq_len, scale, window, runs):
    hq, bq, dq = q_3d.shape
    br, hkv, dv = k_4d.shape[1], k_4d.shape[2], v_4d.shape[3]
    g, q_start = hq // hkv, seq_len - bq
    k_min = max(0, q_start - window + 1) if window > 0 else 0
    acc_dtype = torch.float64 if q_3d.dtype == torch.float64 else torch.float32
    active = []
    for _ks, _vs, cnt, blk_off, k_t, v_t in runs:
        run_lo, run_hi = blk_off * br, min(seq_len, (blk_off + cnt) * br)
        if (eff_lo := max(run_lo, k_min)) < run_hi:
            active.append((k_t, v_t, eff_lo - run_lo, run_hi - run_lo, eff_lo, run_hi))
    if bq == 1 and len(active) == 1:
        k_t, v_t, l_lo, l_hi, _, _ = active[0]
        n = l_hi - l_lo
        return _sdpa_call(q_3d, k_t.narrow(2, l_lo, n).transpose(1, 2), v_t.narrow(1, l_lo, n), scale, g)
    if bq == 1 and 2 <= len(active) <= 16:
        q_bmm = (q_3d * scale).reshape(hkv, g, dq)
        lengths = [l_hi - l_lo for _, _, l_lo, l_hi, _, _ in active]
        scores_parts = [torch.bmm(q_bmm, k_t.narrow(2, l_lo, n))
                        for (k_t, _, l_lo, _, _, _), n in zip(active, lengths)]
        scores = scores_parts[0] if len(scores_parts) == 1 else torch.cat(scores_parts, dim=-1)
        probs = torch.softmax(scores, dim=-1, dtype=acc_dtype).to(q_3d.dtype)
        offset, out = 0, None
        for (_, v_t, l_lo, _, _, _), n in zip(active, lengths):
            part = torch.bmm(probs if len(active) == 1 else probs.narrow(-1, offset, n), v_t.narrow(1, l_lo, n))
            out = part if out is None else out.add_(part)
            offset += n
        return out.reshape(hq, 1, dv)
    q_pos = torch.arange(q_start, seq_len, device=q_3d.device)[:, None] if bq > 1 else None
    if len(active) == 1:
        k_t, v_t, l_lo, l_hi, eff_lo, eff_hi = active[0]
        k_s, v_s = k_t.narrow(2, l_lo, l_hi - l_lo).transpose(1, 2), v_t.narrow(1, l_lo, l_hi - l_lo)
        if window == 0 and eff_lo == 0 and bq == seq_len:
            return _sdpa_call(q_3d, k_s, v_s, scale, g, is_causal=True)
        return _sdpa_call(q_3d, k_s, v_s, scale, g, attn_mask=_causal_mask(eff_lo, eff_hi, q_pos, window, q_3d.device))
    if bq > 1 and len(active) <= 8:
        q_s = (q_3d * scale).view(hkv, g, bq, dq) if g > 1 else (q_3d * scale)
        m = l = acc = None
        for k_t, v_t, l_lo, l_hi, eff_lo, eff_hi in active:
            n = l_hi - l_lo
            k_s, v_s = k_t.narrow(2, l_lo, n), v_t.narrow(1, l_lo, n)
            scores = torch.matmul(q_s, k_s.unsqueeze(1) if g > 1 else k_s)
            v_u = v_s.unsqueeze(1) if g > 1 else v_s
            if scores.dtype != acc_dtype:
                scores = scores.to(acc_dtype)
            if eff_hi > q_start or (window > 0 and eff_lo < seq_len - window):
                scores = scores.masked_fill(~_causal_mask(eff_lo, eff_hi, q_pos, window, q_3d.device), float('-inf'))
            r_max = scores.amax(dim=-1, keepdim=True)
            m_new = r_max if m is None else torch.maximum(m, r_max)
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            p = torch.exp(scores - m_safe)
            pv = torch.matmul(p.to(v_s.dtype), v_u).to(acc_dtype)
            if m is None:
                l, acc = p.sum(dim=-1, keepdim=True), pv
            else:
                alpha = torch.where(torch.isfinite(m), torch.exp(m - m_safe), torch.zeros_like(m))
                l, acc = l * alpha + p.sum(dim=-1, keepdim=True), acc * alpha + pv
            m = m_new
        return (acc / torch.where(l > 0, l, torch.ones_like(l))).to(q_3d.dtype).reshape(hq, bq, dv)
    start_blk, end_blk = k_min // br, (seq_len + br - 1) // br
    l_lo, l_hi = k_min - start_blk * br, seq_len - start_blk * br
    gather_kv = lambda p, s, d: p.index_select(0, torch.tensor(s[start_blk:end_blk], dtype=torch.long, device=q_3d.device)).reshape(-1, hkv, d)[l_lo:l_hi].transpose(0, 1)
    k_g, v_g = gather_kv(k_4d, k_slots, dq), gather_kv(v_4d, v_slots, dv)
    mask = None if bq == 1 else _causal_mask(k_min, seq_len, q_pos, window, q_3d.device)
    return _sdpa_call(q_3d, k_g, v_g, scale, g, attn_mask=mask)

def _cached_v4(cache, name, pool_t, br, h_kv, dim):
    key = ('v4', name)
    hit = cache.get(key)
    if hit is not None and hit[0] is pool_t and hit[1] == h_kv and hit[2] == dim:
        return hit[3]
    v4 = pool_t.reshape(pool_t.shape[0], br, h_kv, dim)
    cache[key] = (pool_t, h_kv, dim, v4)
    return v4

def paged_sdpa(owner, q, k_name, v_name, seq_len, scale, window, h_kv, head_dim, v_head_dim):
    pool, req, cache = owner._pool, owner._pool_request, owner._pool_bt_cache
    if cache is None:
        owner._pool_bt_cache = cache = {}
    k_pool, v_pool, br = pool.pools[k_name], pool.pools[v_name], pool.block_rows
    k_4d = _cached_v4(cache, k_name, k_pool, br, h_kv, head_dim)
    v_4d = _cached_v4(cache, v_name, v_pool, br, h_kv, v_head_dim)
    out_shape, q_3d = q.shape[:-1] + (v_head_dim,), q.reshape(q.shape[-3], q.shape[-2], head_dim)
    k_written, v_written = owner._pool_written[k_name], owner._pool_written[v_name]
    total_len = k_written if k_written == v_written else seq_len
    eff_window = window if window > 0 else (seq_len if seq_len < total_len else 0)
    k_slots, v_slots = pool._pages[k_name][req], pool._pages[v_name][req]
    n_blocks = (total_len + br - 1) // br
    k_seq, v_seq = pool._page_seq.get((req, k_name), 0), pool._page_seq.get((req, v_name), 0)
    pool_id = id(pool)
    if (_HAS_TRITON and q_3d.is_cuda and br <= 128 and head_dim <= 256 and v_head_dim <= 256
            and q_3d.dtype in (torch.float16, torch.bfloat16, torch.float32) and q_3d.shape[0] % h_kv == 0):
        k_bt = _get_cached_bt(cache, ('bt', pool_id, req, k_name), k_slots, n_blocks, k_seq, q_3d.device)
        v_bt = _get_cached_bt(cache, ('bt', pool_id, req, v_name), v_slots, n_blocks, v_seq, q_3d.device)
        return _paged_sdpa_triton(q_3d, k_4d, v_4d, k_bt, v_bt, total_len, scale, eff_window, cache).reshape(out_shape)
    runs = _get_cached_runs(cache, ('runs', pool_id, req, k_name, v_name), k_4d, v_4d, k_slots, v_slots, n_blocks, k_seq, v_seq)
    return _paged_sdpa_pytorch(q_3d, k_4d, v_4d, k_slots, v_slots, total_len, scale, eff_window, runs).reshape(out_shape)
