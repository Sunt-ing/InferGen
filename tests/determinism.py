import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch

torch.set_num_threads(1)

import numeric  # noqa: E402
from infergen import planning
from plan_vs_manual import CASES  # noqa: E402
from fallback_families import HybridAttnSsm  # noqa: E402

EXTRA_CASES = [
    ('hybrid_ssm', lambda: HybridAttnSsm(d=16, h=4), 16, False),
]

def measure(name, factory, d, derived_only):
    model, x = build(factory, d)
    program = planning.synthesize_forward(
        model, x[:9].clone(), max_length=T, derived_only=derived_only)
    first = replay(program, x)
    again = [replay(program, x) for _ in range(REPEATS - 1)]
    readings = [deviation(row, first) for row in again]
    agrees = all(ok for ok, _worst, _source in readings)
    tokens_equal = all(tokens_of(row) == tokens_of(first) for row in again)
    return {
        'case': name,
        'mode': program.describe().get('mode'),
        'committed': T,
        'replays': REPEATS,
        'replay_agrees_within_bound': agrees,
        'replay_worst_max_abs': max((worst for _ok, worst, _source in readings), default=0.0),
        'replay_tokens_equal': tokens_equal,
        'bound_source': readings[0][2] if readings else None,
        'passed': bool(agrees and tokens_equal),
    }

T = 96
SEED = 1234
REPEATS = 3

def build(factory, d):
    torch.manual_seed(SEED)
    model = factory().to(dtype=torch.float64).eval()
    x = (torch.linspace(.05, .95, T * d, dtype=torch.float64).reshape(T, d) - .5) * 1.4
    return model, x

def tokens_of(tensor):
    return [int(row.argmax()) for row in tensor.reshape(-1, tensor.shape[-1])]

def deviation(left, right):
    limit = numeric.bound(left.dtype, numeric.chain(left.shape[-1], left.shape[0]))
    reading = numeric.compare(left, right, limit['max_abs'], limit['max_rel'])
    return reading['ok'], float(reading['max_abs']), limit['source']

def replay(program, x):
    program.reset()
    with torch.no_grad():
        rows = [program.append(x[t:t + 1].contiguous(), allow_unverified_numerics=True)
                for t in range(T)]
    return torch.cat(rows)

def main():
    parser = argparse.ArgumentParser(description='Reset-then-replay determinism check.')
    parser.add_argument('--output', type=Path, default=HERE / 'determinism.json')
    args = parser.parse_args()
    records = []
    cases = [(name, factory, d, True) for name, factory, d, _m, _t in CASES]
    for name, factory, d, derived_only in cases + EXTRA_CASES:
        record = measure(name, factory, d, derived_only)
        records.append(record)
        print(f"{name:20s} agrees={record['replay_agrees_within_bound']} "
              f"tokens={record['replay_tokens_equal']} "
              f"worst={record['replay_worst_max_abs']:.3e} "
              f"mode={record['mode']:16s} replays={REPEATS} committed={T}", flush=True)

    passed = sum(1 for record in records if record['passed'])
    for record in records:
        if not record['passed']:
            print(f'REPLAY DIVERGED: {record["case"]}', flush=True)

    out = args.output
    out.write_text(json.dumps({
        'passed': passed,
        'case_count': len(records),
        'committed': T,
        'seed': SEED,
        'repeats': REPEATS,
        'asserts': 'reset-then-replay tokens, and logits inside the declared bound',
        'rows': records,
    }, indent=2) + '\n')
    print(f'wrote {out}')
    return 0 if passed == len(records) else 1

if __name__ == '__main__':
    sys.exit(main())
