import argparse
import json
from pathlib import Path

import torch

import plan_split

HERE = Path(__file__).resolve().parent

TOLERANCE = 1e-4
TOKENS = 8
DTYPES = (torch.float32, torch.float16, torch.bfloat16)
DEFECT_ULPS = 100.0
SAME_ORDER_ULPS = 3.0

class PrefixStable:

    def __call__(self, tokens):
        return tokens.cumsum(0)

class LengthDerived:

    def __call__(self, tokens):
        return tokens * (1.0 + 0.01 * tokens.shape[0])

class SmallSpread:

    def __call__(self, tokens):
        eps = torch.finfo(tokens.dtype).eps
        return tokens.cumsum(0) * (1.0 + 0.5 * eps * tokens.shape[0])

def prefix_rows(module, tokens):
    with torch.no_grad():
        return torch.stack([module(tokens[:t + 1].clone())[-1:].reshape(-1)
                            for t in range(len(tokens))])

def check(case, dtype, module, tokens, plan_rows, expect):
    with torch.no_grad():
        reference = module(tokens.clone())
    scale = reference.abs().max().clamp(min=1.0)
    rows = prefix_rows(module, tokens)
    expected_drift = float((plan_rows - rows).abs().max() / scale)
    expected_spread = float((rows - reference).abs().max() / scale)
    fragment = plan_split.split(module, tokens, reference, plan_rows, scale)
    text = plan_split.sentence(fragment, TOLERANCE, dtype)
    drift, spread = fragment.get('plan_drift'), fragment.get('prefix_spread')
    band = plan_split.noise_band(TOLERANCE, dtype)

    checks = []
    for name, got, want in (('plan_drift_matches_tensors', drift, expected_drift),
                            ('prefix_spread_matches_tensors', spread, expected_spread)):
        checks.append({'check': name,
                       'ok': isinstance(got, float) and abs(got - want) <= 1e-12,
                       'got': got, 'want': want})
    checks.append({'check': 'sentence_is_not_empty', 'ok': bool(text), 'got': text})
    if expect == 'plan defect':
        checks += [
            {'check': 'plan_drift_is_the_failing_half',
             'ok': isinstance(drift, float) and drift > band, 'got': drift},
            {'check': 'sentence_blames_the_plan',
             'ok': 'the plan drifts' in text, 'got': text},
            {'check': 'sentence_does_not_call_it_rounding',
             'ok': 'not a plan defect' not in text, 'got': text},
        ]
    elif expect == 'model property':
        checks += [
            {'check': 'plan_drift_is_inside_the_dtype_floor',
             'ok': isinstance(drift, float) and drift <= band, 'got': drift},
            {'check': 'sentence_calls_it_a_model_property',
             'ok': 'model property, not a plan defect' in text, 'got': text},
            {'check': 'sentence_does_not_blame_the_plan',
             'ok': 'the plan drifts' not in text, 'got': text},
        ]
    elif expect == 'same order':
        checks += [
            {'check': 'drift_is_above_the_floor_but_within_the_ratio',
             'ok': isinstance(drift, float) and band < drift <= plan_split.RATIO * spread,
             'got': {'drift': drift, 'spread': spread, 'band': band}},
            {'check': 'sentence_names_both_halves_as_the_same_order',
             'ok': 'both halves are the same order' in text, 'got': text},
            {'check': 'sentence_does_not_blame_the_plan',
             'ok': 'the plan drifts' not in text, 'got': text},
        ]
    else:  # dtype exact
        checks += [
            {'check': 'plan_drift_is_the_dtype_rounding',
             'ok': isinstance(drift, float) and drift <= band, 'got': drift},
            {'check': 'sentence_names_the_rounding_floor',
             'ok': 'rounding floor' in text, 'got': text},
            {'check': 'sentence_does_not_blame_the_plan',
             'ok': 'the plan drifts' not in text, 'got': text},
        ]
    return {
        'case': case, 'dtype': str(dtype).replace('torch.', ''), 'expect': expect,
        'plan_drift': drift, 'prefix_spread': spread,
        'expected_plan_drift': expected_drift, 'expected_prefix_spread': expected_spread,
        'noise_band': band, 'sentence': text, 'checks': checks,
        'passed': all(item['ok'] for item in checks),
    }

def cases_for(dtype):
    eps = torch.finfo(dtype).eps
    tokens = torch.arange(1, TOKENS + 1, dtype=dtype)[:, None]
    stable, derived, small = PrefixStable(), LengthDerived(), SmallSpread()
    with torch.no_grad():
        stable_scale = stable(tokens).abs().max().clamp(min=1.0)
        small_scale = small(tokens).abs().max().clamp(min=1.0)
    stable_rows = prefix_rows(stable, tokens)
    return [
        check('plan_defect', dtype, stable, tokens,
              stable_rows + DEFECT_ULPS * eps * stable_scale, 'plan defect'),
        check('model_property', dtype, derived, tokens, prefix_rows(derived, tokens),
              'model property'),
        check('same_order', dtype, small, tokens,
              prefix_rows(small, tokens) + SAME_ORDER_ULPS * eps * small_scale, 'same order'),
        check('dtype_exact', dtype, stable, tokens,
              stable_rows + 1.0 * eps * stable_scale, 'dtype exact'),
    ] + extra_cases(dtype, stable, tokens, stable_rows, stable_scale)

def extra_cases(dtype, stable, tokens, stable_rows, stable_scale):
    if dtype is torch.float16:
        return [check('three_millis_is_a_defect', dtype, stable, tokens,
                      stable_rows + 3e-3 * stable_scale, 'plan defect')]
    if dtype is torch.bfloat16:
        return [check('three_millis_below_rounding', dtype, stable, tokens,
                      stable_rows + 3e-3 * stable_scale, 'dtype exact')]
    return []

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(HERE / 'plan-split-check.json'))
    args = parser.parse_args()

    cases = [case for dtype in DTYPES for case in cases_for(dtype)]
    failures = [f"{case['dtype']}/{case['case']}: "
                + ', '.join(item['check'] for item in case['checks'] if not item['ok'])
                for case in cases if not case['passed']]
    checks_total = sum(len(case['checks']) for case in cases)
    checks_passed = sum(1 for case in cases for item in case['checks'] if item['ok'])
    record = {'case_count': len(cases),
              'passed': sum(1 for case in cases if case['passed']),
              'check_count': checks_total, 'checks_passed': checks_passed,
              'tolerance': TOLERANCE, 'tokens': TOKENS,
              'noise_ulps': plan_split.NOISE_ULPS, 'ratio': plan_split.RATIO,
              'dtypes': [str(dtype).replace('torch.', '') for dtype in DTYPES],
              'rows': cases, 'failures': failures}
    Path(args.output).write_text(json.dumps(record, indent=1))
    for case in cases:
        print(f"{case['dtype']:<9} {case['case']:<15} "
              f"drift {case['plan_drift']:.3e} spread {case['prefix_spread']:.3e} "
              f"{'passed' if case['passed'] else 'FAILED'}")
        for item in case['checks']:
            if not item['ok']:
                print('  FAIL', item['check'], item['got'])
    print(json.dumps({'case_count': record['case_count'], 'passed': record['passed'],
                      'check_count': checks_total, 'checks_passed': checks_passed}))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
