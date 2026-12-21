# EXEMPT-REASON: helper module imported by the suites (`for_case`)
from collections import namedtuple

import torch

Tolerance = namedtuple('Tolerance', 'atol rtol')

FP64 = Tolerance(2e-10, 2e-10)
FP32 = Tolerance(3e-5, 2e-4)

def for_case(dtype):
    if dtype is torch.float64:
        return FP64
    if dtype is torch.float32:
        return FP32
    eps = float(torch.finfo(dtype).eps)
    return Tolerance(eps, eps)
