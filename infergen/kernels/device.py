"""GPU device capability queries and Triton availability flags (Layer 0 leaf)."""
from __future__ import annotations
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

_DEV_PROPS_CACHE = {}
_HAS_TRITON_PDL = (
    _HAS_TRITON
    and hasattr(getattr(tl, 'extra', None), 'cuda')
    and hasattr(tl.extra.cuda, 'gdc_wait')
)
_PDL_ON: dict[str, bool] = {'launch_pdl': True}
_PDL_OFF: dict[str, bool] = {}


def device_props(device: torch.device) -> tuple[int, int, bool]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = _DEV_PROPS_CACHE.get(idx)
    if props is None:
        dev = torch.cuda.get_device_properties(idx)
        sm = int(dev.multi_processor_count)
        smem = int(getattr(dev, 'shared_memory_per_block_optin', dev.shared_memory_per_block))
        supports_pdl = _HAS_TRITON_PDL and int(dev.major) >= 9
        props = (sm, smem, supports_pdl)
        _DEV_PROPS_CACHE[idx] = props
    return props


def device_sm_count(device: torch.device) -> int:
    return device_props(device)[0]


def device_smem_optin(device: torch.device) -> int:
    return device_props(device)[1]


def device_pdl(device: torch.device) -> tuple[bool, dict[str, bool]]:
    use_pdl = device_props(device)[2]
    return use_pdl, (_PDL_ON if use_pdl else _PDL_OFF)


def contig_1d(t: torch.Tensor) -> torch.Tensor:
    return t if (t.ndim == 1 and t.stride(0) == 1) else t.contiguous()


def eager_fast_ok(t: torch.Tensor) -> bool:
    return (not torch.compiler.is_compiling()) and t.is_cuda and not torch.cuda.is_current_stream_capturing()


def num_stages_for_smem(smem_optin: int, stage_bytes: int, max_stages: int, use_fp32_dot: bool) -> int:
    if use_fp32_dot:
        return 2
    cta_budget = max(stage_bytes * 2, (smem_optin // 2) - 8192)
    return min(max_stages, max(2, cta_budget // max(1, stage_bytes)))
