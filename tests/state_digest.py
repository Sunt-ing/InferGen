# EXEMPT-REASON: helper used by state rollback suites; no artifact of its own.
from __future__ import annotations

def of(tensors):
    return tuple((tuple(tensor.shape), str(tensor.dtype),
                  tensor.detach().cpu().reshape(-1).tolist()) for tensor in tensors)
