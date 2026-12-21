# EXEMPT-REASON: a helper library, not a probe -- it holds the four exact-domain comparisons
from __future__ import annotations

import torch

def _identical(left, right):
    left = torch.as_tensor(left)
    right = torch.as_tensor(right)
    return bool(left.shape == right.shape and left.dtype == right.dtype
                and torch.equal(left, right))

def same_token_ids(left, right):
    return _identical(torch.as_tensor(left).long(), torch.as_tensor(right).long())

def bytes_round_trip(written, read_back):
    return _identical(written, read_back)

def same_storage_view(view, gathered):
    return _identical(view, gathered)

def unchanged(before, after):
    keys = set(before) | set(after)
    return all(key in before and key in after and _identical(before[key], after[key])
               for key in keys)
