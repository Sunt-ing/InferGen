"""Single-slab 64B-aligned pinned host / fixed-address GPU control buffer and Rust FFI loader."""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch

_NATIVE_RT_MOD: Any = None
_NATIVE_RT_ERR: str | None = None
_NATIVE_RT_CHECKED = False
_CUDA_HOST_RING_SLOTS = 16


def load_rust_runtime() -> Any | None:
    global _NATIVE_RT_MOD, _NATIVE_RT_ERR, _NATIVE_RT_CHECKED
    if not _NATIVE_RT_CHECKED:
        try:
            from infergen.runtime import _native_rt as mod
            _NATIVE_RT_MOD = mod
            _NATIVE_RT_ERR = None
        except Exception as exc:
            _NATIVE_RT_MOD = None
            _NATIVE_RT_ERR = f'{type(exc).__name__}: {exc}'
        _NATIVE_RT_CHECKED = True
    return _NATIVE_RT_MOD


def rust_runtime_error() -> str | None:
    load_rust_runtime()
    return _NATIVE_RT_ERR


def current_cuda_stream_ptr(device: torch.device) -> int:
    if device.type != 'cuda':
        return 0
    return int(torch.cuda.current_stream(device).cuda_stream)


def extract_graph_exec_handle(graph: Any) -> int:
    if graph is None:
        return 0
    fn = getattr(graph, 'raw_cuda_graph_exec', None)
    if callable(fn):
        try:
            ptr = int(fn())
            if ptr != 0:
                return ptr
        except Exception:
            return 0
    return 0


class PackedControlSlab:
    """Pinned host staging ring (16 slots on CUDA, 1 slot on CPU) + fixed-address GPU control slab.

    Per-slot layout matches `rust/infergen_rt/src/packed_ctl.rs`:
      rows 0..4 (i64[5, row_stride]):
        0: input_ids, 1: positions, 2: slot_ids, 3: kv_lens, 4: step_rem
      tail at `bt_byte_offset`:
        block_table (i32[max_slots, max_blocks_per_seq]) when paged is enabled.
    """

    def __init__(self, sched: Any, device: torch.device) -> None:
        info = sched.layout_info()
        self.device = device
        self.is_cuda = (device.type == 'cuda')
        self.max_slots = int(info['max_slots'])
        self.row_stride = int(info['row_stride'])
        self.max_blocks_per_seq = int(info['max_blocks_per_seq'])
        self.use_paged = bool(info['use_paged'])
        self.header_rows = int(info['header_rows'])
        self.header_bytes = int(info['header_bytes'])
        self.bt_byte_offset = int(info['bt_byte_offset'])
        self.bt_bytes = int(info['bt_bytes'])
        self.total_bytes = int(info['total_bytes'])
        self.ring_slots = _CUDA_HOST_RING_SLOTS if self.is_cuda else 1

        with torch.inference_mode(False), torch.no_grad():
            self.host_ring = torch.zeros(
                (self.ring_slots, self.total_bytes), dtype=torch.uint8, pin_memory=self.is_cuda,
            )
            self.host_slab = self.host_ring[0] if self.ring_slots == 1 else None
            self.gpu_slab = (
                torch.zeros(self.total_bytes, dtype=torch.uint8, device=device)
                if self.is_cuda else self.host_slab
            )
            self.host_header_i64 = (
                self.host_slab[:self.header_bytes].view(torch.int64).view(self.header_rows, self.row_stride)
                if self.host_slab is not None else None
            )
            self.gpu_header_i64 = self.gpu_slab[:self.header_bytes].view(torch.int64).view(
                self.header_rows, self.row_stride,
            )
            if self.use_paged and self.bt_bytes > 0:
                bt_end = self.bt_byte_offset + self.bt_bytes
                self.block_table_cpu = (
                    self.host_slab[self.bt_byte_offset:bt_end]
                    .view(torch.int32)
                    .view(self.max_slots, self.max_blocks_per_seq)
                    if self.host_slab is not None else None
                )
                self.block_table_gpu = (
                    self.gpu_slab[self.bt_byte_offset:bt_end]
                    .view(torch.int32)
                    .view(self.max_slots, self.max_blocks_per_seq)
                )
            else:
                self.block_table_cpu = None
                self.block_table_gpu = None

        with (torch.cuda.device(device) if self.is_cuda else nullcontext()):
            sched.bind_slab(
                self.host_ring,
                self.ring_slots,
                self.gpu_slab if self.is_cuda else None,
                self.is_cuda,
            )

    def gpu_row(self, row_idx: int, bucket: int) -> torch.Tensor:
        return self.gpu_header_i64[row_idx, :bucket]

    def host_row(self, row_idx: int, bucket: int) -> torch.Tensor:
        if self.host_header_i64 is None:
            raise RuntimeError('host_row() is only defined for single-slot CPU slabs; CUDA staging ring is managed by Rust')
        return self.host_header_i64[row_idx, :bucket]

    def ensure_chunk_buffers(self, runner: dict[str, Any], k_steps: int) -> None:
        bucket = int(runner['bucket'])
        if runner.get('gpu_out_cap', 0) >= k_steps:
            return
        new_cap = max(32, int(k_steps))
        with torch.inference_mode(False), torch.no_grad():
            runner['gpu_out_buf'] = torch.empty((new_cap, bucket), dtype=torch.int64, device=self.device)
            runner['cpu_out_buf'] = torch.empty((new_cap, bucket), dtype=torch.int64, pin_memory=self.is_cuda)
            runner['gpu_step_rem'] = self.gpu_row(4, bucket)
            runner['gpu_out_cap'] = new_cap
