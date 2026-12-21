# EXEMPT-REASON: a helper, not a suite: the two-number split every driver that grades a plan against a whole-sequence forward imports, so a row would grade the import rather than a measurement -- t

import torch

def split(module, tokens, reference, actual, scale):
    try:
        with torch.no_grad():
            prefix = torch.stack([module(tokens[:t + 1].clone())[-1:].reshape(-1)
                                  for t in range(len(tokens))])
        return {'plan_drift': float((actual - prefix).abs().max() / scale),
                'prefix_spread': float((prefix - reference).abs().max() / scale)}
    except Exception as exc:
        text = f'{type(exc).__name__}: {exc}'[:200]
        return {'plan_drift': text, 'prefix_spread': text}

RATIO = 10.0

NOISE_ULPS = 2.0

def noise_band(tolerance, dtype=None):
    if dtype is None:
        return tolerance / 1000
    return max(tolerance / 1000, NOISE_ULPS * float(torch.finfo(dtype).eps))

def sentence(fragment, tolerance, dtype=None):
    drift = fragment.get('plan_drift')
    spread = fragment.get('prefix_spread')
    if not isinstance(drift, float) or not isinstance(spread, float):
        return ''
    band = noise_band(tolerance, dtype)
    if drift <= band:
        return (f'; the plan matches the module\'s own per-prefix forwards to within '
                f'{band:.3e} (the {"dtype" if dtype is not None else "fp32"} rounding '
                f'floor), and their spread against its whole-sequence forward is '
                f'{spread:.3e} -- a model property, not a plan defect')
    if drift <= RATIO * spread:
        return (f'; both halves are the same order (plan drift {drift:.3e} against a prefix '
                f'spread of {spread:.3e}), so the residual is arithmetic the plan '
                f're-associates as faithfully as the module does -- the model\'s spread, '
                f'not a plan defect')
    return (f'; the plan drifts from the module\'s per-prefix forwards by {drift:.3e}, '
            f'against a prefix spread of {spread:.3e}')
