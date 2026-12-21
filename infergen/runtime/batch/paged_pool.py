"""Paged KV block allocator and per-layer KV layout planner for NativeBatchEngine."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from infergen.compiler.program import get_static_history_spec
from infergen.ir import KVPoolPlan

PAGED_BLOCK_SIZE = 32
_VRAM_RESERVE_FRACTION = 0.12
_VRAM_NON_SDPA_LONG_RESERVE = 0.16
_VRAM_RESERVE_MAX_FREE_FRAC = 0.25
_PREFILL_WORKSPACE_CAP = 2 * (1024 ** 3)


def _dense_pool_plan(kv_modes, kv_caps, dkv_modes, dkv_caps, max_slots, bytes_per_slot, block_size):
    return {
        'kv_modes': tuple(kv_modes), 'kv_caps': tuple(kv_caps),
        'dkv_modes': tuple(dkv_modes), 'dkv_caps': tuple(dkv_caps),
        'max_slots': max_slots, 'bytes_per_slot': bytes_per_slot,
        'use_paged': False, 'block_size': int(block_size), 'num_blocks': 0,
    }


def _kv_consumer_modes(inner, kv_specs, dkv_specs):
    """Determine which KV indices are direct-SDPA (eligible for paging), lag-referenced, or paired."""
    kv_name_to_idx = {fname: i for i, (fname, _ax, _wl) in enumerate(kv_specs)}
    paged_eligible = [True] * len(kv_specs)
    lag_used = set()
    sdpa_pairs = []
    all_sdpa = True
    for _dkey, _ref_ki, all_kis, _subpos, _init_fn, _bsh, _dt, _dev in dkv_specs:
        for ki in all_kis:
            paged_eligible[ki] = False
            if kv_specs[ki][2] is None:
                lag_used.add(ki)

    for kind, _node, sub, detail in inner.schedule:
        if kind != 'history':
            continue
        static_spec = get_static_history_spec(sub)
        if static_spec is None or static_spec[0] != 'sdpa':
            all_sdpa = False
            for front in detail['frontier']:
                ki = kv_name_to_idx.get(front.name)
                if ki is not None:
                    paged_eligible[ki] = False
                    if static_spec is not None and static_spec[0] == 'static_window' and static_spec[3]:
                        lag_used.add(ki)
        else:
            _, k_nm, v_nm, _win, _k_trans = static_spec
            ki_k = kv_name_to_idx.get(k_nm)
            ki_v = kv_name_to_idx.get(v_nm)
            if ki_k is not None and ki_v is not None:
                sdpa_pairs.append((ki_k, ki_v))
            direct = sub._direct_sdpa
            if direct is not None and direct[0] >= 0:
                continue
            for front in detail['frontier']:
                ki = kv_name_to_idx.get(front.name)
                if ki is not None and front.name not in (k_nm, v_nm):
                    paged_eligible[ki] = False
    return paged_eligible, lag_used, sdpa_pairs, all_sdpa


def _compute_vram_budget(
    device, all_sdpa, max_seq_len, ring_one_slot, *,
    num_kv_tensors=0, use_cudagraph=True,
    gpu_memory_utilization=None, kv_cache_memory_bytes=None,
):
    if device.type != 'cuda':
        return None
    if kv_cache_memory_bytes is not None:
        return max(0, int(kv_cache_memory_bytes) - ring_one_slot)
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if gpu_memory_utilization is not None:
        util = float(gpu_memory_utilization)
        if not 0.0 < util <= 1.0:
            raise ValueError(f'gpu_memory_utilization must be in (0, 1], got {gpu_memory_utilization}')
        used_bytes = total_bytes - free_bytes
        target_kv = int(total_bytes * util) - used_bytes
        return max(0, min(free_bytes, target_kv) - ring_one_slot)
    res_frac = _VRAM_NON_SDPA_LONG_RESERVE if (not all_sdpa and int(max_seq_len) > 4096) else _VRAM_RESERVE_FRACTION
    extra_layer_reserve = (max(0, int(num_kv_tensors) - 64) * 24 * 1024 * 1024) if use_cudagraph else 0
    max_free_frac = 0.35 if int(num_kv_tensors) > 96 else _VRAM_RESERVE_MAX_FREE_FRAC
    workspace_reserve = min(
        int(free_bytes * max_free_frac),
        max(int(total_bytes * res_frac), _PREFILL_WORKSPACE_CAP) + extra_layer_reserve,
    )
    return max(0, free_bytes - ring_one_slot - workspace_reserve)


def _plan_ring_modes(kv_specs, kv_templates, dkv_specs, lag_used, sdpa_pairs, max_seq_len, device, dense_fits_all):
    """Choose ring-modulo vs dense layout for bounded-window KVs and derived KVs."""
    kv_modes, kv_caps = [], []
    for ki, ((_fname, _faxis, wlim), (per_slot, _dt, _dev)) in enumerate(zip(kv_specs, kv_templates)):
        use_ring = (
            wlim is not None and 0 < wlim < max_seq_len
            and ki not in lag_used and len(per_slot) >= 2
            and (wlim * 2 <= max_seq_len or not dense_fits_all or device.type != 'cuda')
        )
        if use_ring:
            pow2 = 1 << (int(wlim) - 1).bit_length()
            cap = pow2 if (device.type == 'cuda' and pow2 < max_seq_len and pow2 <= int(wlim) * 2) else int(wlim)
            kv_modes.append('ring')
            kv_caps.append(cap)
        else:
            kv_modes.append('dense')
            kv_caps.append(int(max_seq_len))
    # Enforce pairing invariant: both sides of an SDPA pair must agree on ring mode and capacity.
    changed = True
    while changed:
        changed = False
        for ki_k, ki_v in sdpa_pairs:
            if kv_modes[ki_k] != kv_modes[ki_v] or kv_caps[ki_k] != kv_caps[ki_v]:
                if kv_modes[ki_k] != 'dense' or kv_modes[ki_v] != 'dense':
                    kv_modes[ki_k] = kv_modes[ki_v] = 'dense'
                    kv_caps[ki_k] = kv_caps[ki_v] = int(max_seq_len)
                    changed = True
    dkv_modes, dkv_caps = [], []
    for (_dkey, ref_ki, all_kis, subpos, _init_fn, _bsh, _dt, _dev) in dkv_specs:
        ref_wlim = kv_specs[ref_ki][2]
        if (ref_wlim is not None and 0 < ref_wlim < max_seq_len
                and all(kv_specs[ki][2] == ref_wlim for ki in all_kis)
                and kv_modes[ref_ki] == 'ring'):
            dkv_modes.append('ring')
            dkv_caps.append(int(kv_caps[ref_ki]) * int(subpos))
        else:
            dkv_modes.append('dense')
            dkv_caps.append(int(max_seq_len) * int(subpos))
    return kv_modes, kv_caps, dkv_modes, dkv_caps


def _slot_bytes_with(kv_specs, kv_templates, dkv_specs, dkv_templates, modes, caps, dkv_caps, fixed_slot_bytes):
    total = fixed_slot_bytes
    for (_fname, faxis, _wl), (per_slot, dt, _dev), m, cap in zip(kv_specs, kv_templates, modes, caps):
        if m == 'paged':
            continue
        sh = list(per_slot)
        sh[faxis] = cap
        total += math.prod(sh) * dt.itemsize
    for (_dk, _rk, _ak, _sp, _if, _bsh, _dt0, _dv0), (per_slot, dt, _dev, dkv_ax), cap in zip(dkv_specs, dkv_templates, dkv_caps):
        sh = list(per_slot)
        sh[dkv_ax] = cap
        total += math.prod(sh) * dt.itemsize
    return total


@dataclass(frozen=True)
class _PagedPlanContext:
    pageable_indices: list[int]
    kv_specs: list
    kv_templates: list
    dkv_specs: list
    dkv_templates: list
    kv_modes: list[str]
    kv_caps: list[int]
    dkv_modes: list[str]
    dkv_caps: list[int]
    fixed_slot_bytes: int
    dense_per_slot: int
    dense_max_slots: int
    avail: int | None
    max_batch_size: int
    max_seq_len: int
    block_size: int
    kv_layout: str


def _finalize_paged_plan(ctx: _PagedPlanContext):
    """Size slots and physical KV blocks for paged mode, falling back to dense when auto cannot fit 1 seq."""
    kv_modes = ctx.kv_modes
    kv_caps = ctx.kv_caps
    for ki in ctx.pageable_indices:
        kv_modes[ki] = 'paged'
        kv_caps[ki] = int(ctx.block_size)
    non_paged_per_slot = _slot_bytes_with(
        ctx.kv_specs, ctx.kv_templates, ctx.dkv_specs, ctx.dkv_templates,
        kv_modes, kv_caps, ctx.dkv_caps, ctx.fixed_slot_bytes,
    )
    bytes_per_block = 0
    for ki in ctx.pageable_indices:
        _fn, faxis, _wl = ctx.kv_specs[ki]
        per_slot, dt, _dev = ctx.kv_templates[ki]
        sh = list(per_slot)
        sh[faxis] = int(ctx.block_size)
        bytes_per_block += math.prod(sh) * dt.itemsize
    min_blocks_for_one_max = (int(ctx.max_seq_len) + int(ctx.block_size) - 1) // int(ctx.block_size)
    if ctx.avail is not None:
        block_table_overhead = min_blocks_for_one_max * 4
        eff_slot_bytes = non_paged_per_slot + block_table_overhead
        if non_paged_per_slot > 0:
            avg_blks = min(min_blocks_for_one_max, max(4, min_blocks_for_one_max // 6))
            est_per_slot = eff_slot_bytes + avg_blks * bytes_per_block
            balanced_slots = max(1, ctx.avail // max(1, est_per_slot))
            target_slots = min(int(ctx.max_batch_size), max(ctx.dense_max_slots, balanced_slots))
        else:
            target_slots = int(ctx.max_batch_size)
        rem_for_blocks = max(0, ctx.avail - target_slots * eff_slot_bytes)
        num_blocks = (rem_for_blocks // bytes_per_block) if bytes_per_block > 0 else min_blocks_for_one_max
        while target_slots > 1 and num_blocks < min_blocks_for_one_max:
            target_slots = max(1, target_slots - max(1, target_slots // 4))
            rem_for_blocks = max(0, ctx.avail - target_slots * eff_slot_bytes)
            num_blocks = (rem_for_blocks // bytes_per_block) if bytes_per_block > 0 else min_blocks_for_one_max
        if num_blocks < min_blocks_for_one_max and ctx.kv_layout == 'auto':
            for ki in ctx.pageable_indices:
                kv_modes[ki] = 'dense'
                kv_caps[ki] = int(ctx.max_seq_len)
            return _dense_pool_plan(
                kv_modes, kv_caps, ctx.dkv_modes, ctx.dkv_caps,
                ctx.dense_max_slots, ctx.dense_per_slot, ctx.block_size,
            )
        target_slots = max(1, min(target_slots, max(1, num_blocks)))
        max_useful_blocks = target_slots * min_blocks_for_one_max
        num_blocks = max(min_blocks_for_one_max, min(num_blocks, max_useful_blocks))
        if num_blocks * bytes_per_block + target_slots * eff_slot_bytes > ctx.avail and num_blocks > 1:
            num_blocks = max(1, (ctx.avail - target_slots * eff_slot_bytes) // max(1, bytes_per_block))
    else:
        target_slots = int(ctx.max_batch_size)
        num_blocks = target_slots * min_blocks_for_one_max
    return {
        'kv_modes': tuple(kv_modes), 'kv_caps': tuple(kv_caps),
        'dkv_modes': tuple(ctx.dkv_modes), 'dkv_caps': tuple(ctx.dkv_caps),
        'max_slots': int(target_slots),
        'bytes_per_slot': non_paged_per_slot + min_blocks_for_one_max * bytes_per_block,
        'use_paged': True, 'block_size': int(ctx.block_size), 'num_blocks': int(num_blocks),
    }


def plan_kv_pools(
    inner: object,
    kv_specs: list,
    dkv_specs: list,
    kv_templates: list,
    dkv_templates: list,
    *,
    fixed_slot_bytes: int,
    ring_one_slot: int,
    max_batch_size: int,
    max_seq_len: int,
    device: torch.device,
    kv_layout: str = 'auto',
    block_size: int = PAGED_BLOCK_SIZE,
    prefer_paged: bool = False,
    use_cudagraph: bool = True,
    gpu_memory_utilization: float | None = None,
    kv_cache_memory_bytes: int | None = None,
) -> KVPoolPlan:
    """Plan per-KV mode ('ring' | 'paged' | 'dense'), max_slots, and physical block count."""
    if kv_layout not in ('auto', 'paged', 'dense'):
        raise ValueError(f'Unknown kv_layout {kv_layout!r}; expected auto, paged, or dense')
    paged_eligible, lag_used, sdpa_pairs, all_sdpa = _kv_consumer_modes(inner, kv_specs, dkv_specs)
    avail = _compute_vram_budget(
        device, all_sdpa, max_seq_len, ring_one_slot,
        num_kv_tensors=len(kv_specs), use_cudagraph=use_cudagraph,
        gpu_memory_utilization=gpu_memory_utilization,
        kv_cache_memory_bytes=kv_cache_memory_bytes,
    )
    raw_dense_bytes = _slot_bytes_with(
        kv_specs, kv_templates, dkv_specs, dkv_templates,
        ['dense'] * len(kv_specs), [int(max_seq_len)] * len(kv_specs),
        [int(max_seq_len) * int(sp) for _dk, _rk, _ak, sp, *_ in dkv_specs],
        fixed_slot_bytes,
    )
    dense_fits_all = (avail is None or raw_dense_bytes <= 0 or (avail // raw_dense_bytes) >= int(max_batch_size))
    kv_modes, kv_caps, dkv_modes, dkv_caps = _plan_ring_modes(
        kv_specs, kv_templates, dkv_specs, lag_used, sdpa_pairs, max_seq_len, device, dense_fits_all,
    )
    dense_per_slot = _slot_bytes_with(
        kv_specs, kv_templates, dkv_specs, dkv_templates, kv_modes, kv_caps, dkv_caps, fixed_slot_bytes,
    )
    if avail is not None:
        dense_max_slots = (
            min(int(max_batch_size), max(1, avail // dense_per_slot))
            if dense_per_slot > 0 else int(max_batch_size)
        )
    else:
        dense_max_slots = int(max_batch_size)

    pageable_set = {
        ki for ki, ((_fn, _faxis, wlim), (per_slot, _dt, _dev)) in enumerate(zip(kv_specs, kv_templates))
        if kv_modes[ki] == 'dense' and wlim is None and paged_eligible[ki] and len(per_slot) >= 2
    }
    changed = True
    while changed:
        changed = False
        for ki_k, ki_v in sdpa_pairs:
            if (ki_k in pageable_set) != (ki_v in pageable_set):
                pageable_set.discard(ki_k)
                pageable_set.discard(ki_v)
                changed = True
    pageable_indices = sorted(pageable_set)
    use_paged = (
        bool(pageable_indices)
        and max_seq_len >= block_size
        and (
            kv_layout == 'paged'
            or (
                kv_layout == 'auto'
                and (prefer_paged or (device.type == 'cuda' and dense_max_slots < int(max_batch_size)))
            )
        )
    )
    if not use_paged:
        return _dense_pool_plan(kv_modes, kv_caps, dkv_modes, dkv_caps, dense_max_slots, dense_per_slot, block_size)
    return _finalize_paged_plan(_PagedPlanContext(
        pageable_indices=pageable_indices, kv_specs=kv_specs, kv_templates=kv_templates,
        dkv_specs=dkv_specs, dkv_templates=dkv_templates, kv_modes=kv_modes, kv_caps=kv_caps,
        dkv_modes=dkv_modes, dkv_caps=dkv_caps, fixed_slot_bytes=fixed_slot_bytes,
        dense_per_slot=dense_per_slot, dense_max_slots=dense_max_slots, avail=avail,
        max_batch_size=max_batch_size, max_seq_len=max_seq_len, block_size=block_size, kv_layout=kv_layout,
    ))


class PagedBlockManager:
    """Physical KV block allocator and fixed-address GPU block table (CUDAGraph-safe)."""

    def __init__(self, max_slots, max_seq_len, num_blocks, block_size, device):
        self.max_slots = int(max_slots)
        self.max_seq_len = int(max_seq_len)
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.max_blocks_per_seq = (self.max_seq_len + self.block_size - 1) // self.block_size
        self.device = device
        self._free = list(range(self.num_blocks - 1, -1, -1))
        self._slot_blocks = [[] for _ in range(self.max_slots)]
        is_cuda = (device.type == 'cuda')
        self.block_table_cpu = torch.zeros(
            (self.max_slots, self.max_blocks_per_seq), dtype=torch.int32, pin_memory=is_cuda,
        )
        self.block_table_gpu = (
            torch.zeros((self.max_slots, self.max_blocks_per_seq), dtype=torch.int32, device=device)
            if is_cuda else self.block_table_cpu
        )
        self._dirty = False

    @property
    def num_free(self):
        return len(self._free)

    def blocks_needed(self, seq_len):
        return (int(seq_len) + self.block_size - 1) // self.block_size

    def slot_block_count(self, slot):
        return len(self._slot_blocks[slot])

    def reset_all(self):
        self._free = list(range(self.num_blocks - 1, -1, -1))
        for s in range(self.max_slots):
            self._slot_blocks[s].clear()
        self.block_table_cpu.zero_()
        self._dirty = True
        self.sync_to_gpu()

    def ensure_blocks(self, slot, target_seq_len):
        """Ensure slot owns enough blocks to store positions [0, target_seq_len). Returns False if OOM."""
        need = self.blocks_needed(target_seq_len)
        cur = self._slot_blocks[slot]
        add = need - len(cur)
        if add <= 0:
            return True
        if add > len(self._free):
            return False
        start = len(cur)
        for i in range(add):
            blk = self._free.pop()
            cur.append(blk)
            self.block_table_cpu[slot, start + i] = blk
        self._dirty = True
        return True

    def free_slot(self, slot):
        blks = self._slot_blocks[slot]
        if blks:
            self._free.extend(reversed(blks))
            blks.clear()

    def sync_to_gpu(self):
        if self._dirty and self.device.type == 'cuda':
            self.block_table_gpu.copy_(self.block_table_cpu, non_blocking=True)
            self._dirty = False
