# EXEMPT-REASON: a helper, not a probe -- it holds the bound arithmetic (unit roundoff by dtype, depth from the reduction size) that other suites call, and it produces no reading of its own. It is graded through its callers: block_stepping.py compares twelve canvases with it and fails when a block really moves.
from __future__ import annotations

import math

import torch

EPS = {'float16': 2.0 ** -11, 'bfloat16': 2.0 ** -8, 'float32': 2.0 ** -24,
       'float64': 2.0 ** -53}

def eps(dtype) -> float:
    name = str(dtype).replace('torch.', '')
    if name not in EPS:
        raise ValueError(f'{name}: no unit roundoff is declared for this dtype, so no bound can '
                         f'be derived from it')
    return EPS[name]

def chain(width: int, accumulations: int = 1) -> int:
    return max(1, int(width) * max(1, int(accumulations)))

def nested(*widths: int) -> int:
    total = 1
    for width in widths:
        total *= max(1, int(width))
    return max(1, total)

def bound(dtype, episodes: int, scale: float = 1.0, safety: float = 8.0) -> dict:
    unit = eps(dtype)
    depth = max(1, int(math.ceil(math.log2(max(episodes, 2)))))
    return {'max_abs': safety * unit * scale * max(1, depth),
            'max_rel': safety * unit * max(1, depth),
            'episodes': episodes, 'dtype': str(dtype).replace('torch.', ''),
            'source': f'{depth} levels of reduction at unit roundoff {unit:.3g}, times {safety}'}

def compare(left, right, max_abs: float, max_rel: float, episode_note: str = '') -> dict:
    left = torch.as_tensor(left)
    right = torch.as_tensor(right)
    if left.shape != right.shape:
        return {'ok': False, 'why': f'shapes differ: {tuple(left.shape)} vs {tuple(right.shape)}',
                'max_abs': None, 'max_rel': None,
                'bound': {'max_abs': max_abs, 'max_rel': max_rel, **({'note': episode_note}
                                                                     if episode_note else {})}}
    a = left.double()
    b = right.double()
    delta = (a - b).abs()
    worst_abs = float(delta.max()) if delta.numel() else 0.0
    denom = b.abs().clamp_min(1e-12)
    worst_rel = float((delta / denom).max()) if delta.numel() else 0.0
    ok = worst_abs <= max_abs or worst_rel <= max_rel
    return {'ok': ok, 'max_abs': worst_abs, 'max_rel': worst_rel,
            'bound': {'max_abs': max_abs, 'max_rel': max_rel,
                      **({'note': episode_note} if episode_note else {})},
            'headroom': (None if not max_abs else round(1.0 - worst_abs / max_abs, 4))}
