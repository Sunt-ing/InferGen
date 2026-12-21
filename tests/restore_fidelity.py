import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from measurement import summarise  # noqa: E402
from infergen.runtime import replay as replay_mod  # noqa: E402
from infergen import planning# noqa: E402
from block_stepping import BLOCK, WIDTH, BlockwiseAttention, stream  # noqa: E402

class Doubling(torch.nn.Module):

    def forward(self, sequence):
        return sequence[:, :1] * 2.0

def derived_family(tokens=2 * BLOCK):
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = planning.synthesize_forward(model, x, max_length=x.shape[0], derived_only=True)
    plan.reset()
    fresh = plan.clone()
    control = plan.clone()
    with torch.no_grad():
        for start in range(0, tokens, BLOCK):
            plan.append(x[start:start + BLOCK].contiguous(), allow_unverified_numerics=True)
        expected = model(x[:tokens + BLOCK].contiguous())[tokens:tokens + BLOCK]
    payload = plan.retention(plan.position)
    snapshot = plan.snapshot()
    retained = [tensor.detach().clone() for tensor in plan.retained_tensors()]

    other = planning.synthesize_forward(model, x, max_length=x.shape[0], derived_only=True)
    try:
        other.restore(snapshot)
        foreign_refused = False
    except ValueError:
        foreign_refused = True

    restored = True
    refusal = None
    try:
        fresh.restore(snapshot)
    except Exception as error:                          # noqa: BLE001 - a refusal is a finding
        restored = False
        refusal = f'{type(error).__name__}: {error}'
    if not restored:
        return {'family': 'blockwise-attention', 'kind': 'derived', 'tokens': tokens,
                'retained_bytes': int(payload.get('retained_bytes') or 0),
                'restored': False, 'foreign_refused': foreign_refused, 'refusal': refusal,
                'within_bound': False, 'within_bound_against_the_plan_without_restore': False,
                'max_abs_diff': None, 'passed': False,
                'note': 'the state could not be put into a cloned plan at all'}
    with torch.no_grad():
        rebuild = fresh.append(x[tokens:tokens + BLOCK].contiguous(),
                               allow_unverified_numerics=True)
    got = rebuild
    difference = float((got - expected).abs().max())
    with torch.no_grad():
        whole = None
        for start in range(0, tokens + BLOCK, BLOCK):
            whole = control.append(x[start:start + BLOCK].contiguous(),
                                   allow_unverified_numerics=True)
    control_difference = float((whole - expected).abs().max())
    restore_gap = float((got - whole).abs().max())
    residue = float((got - expected).abs().max())
    ulp = float(torch.finfo(expected.dtype).eps) * float(expected.abs().max())
    ulp_units = channel_difference_units = None
    if ulp:
        ulp_units = residue / ulp
        channel_difference_units = control_difference / ulp
    within = ulp_units is not None and ulp_units <= 4.0
    within_ctrl = channel_difference_units is not None and channel_difference_units <= 4.0
    return {'family': 'blockwise-attention', 'kind': 'derived', 'tokens': tokens,
            'restore_gap': restore_gap, 'channel_gap': control_difference,
            'residue': residue, 'ulp': ulp, 'ulp_units': ulp_units,
            'channel_gap_ulp_units': channel_difference_units,
            'retained_bytes': int(payload.get('retained_bytes') or 0),
            'retained_tensors': len(retained),
            'restored': True, 'foreign_refused': foreign_refused, 'refusal': None,
            'within_bound': within,
            'max_abs_diff': difference,
            'within_bound_against_the_plan_without_restore': within_ctrl,
            'max_abs_diff_plan_control': control_difference,
            'passed': bool(restored and foreign_refused and within and within_ctrl and restore_gap == 0.0),
            'note': 'state restored into a cloned plan; one block committed through it, '
                    'against one uninterrupted control and full-prefix Forward'}

def replay_family(tokens=2 * BLOCK):
    model = Doubling().eval()
    plan = replay_mod.synthesize_replay(model, torch.ones(4, WIDTH), max_length=8)
    inp = torch.ones(2, WIDTH) * 3.0
    got = plan.append(inp)
    expected = model(inp)
    diff = float((got - expected).abs().max())
    payload = plan.retention(plan.position) if hasattr(plan, 'retention') else None
    items = [item['item'] for item in (payload or {}).get('items', ())]
    ok = (int(plan.position) == 2 and items == ['input_prefix'] and diff == 0.0)
    return {'family': 'doubling-replay', 'kind': 'replay', 'tokens': int(plan.position),
            'retained_bytes': None if payload is None else int(payload.get('retained_bytes') or 0),
            'retained_items': items,
            'restored': False, 'refusal': None,
            'within_bound_against_the_plan_without_restore': None, 'max_abs_diff': diff,
            'passed': ok,
            'note': 'verified replay executor retains only input_prefix and matches Doubling() exactly'}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(HERE / 'restore-fidelity.json'))
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    rows = []
    for build, name in ((derived_family, 'derived'), (replay_family, 'replay')):
        try:
            readings = [build() for _ in range(args.repeats)]
            row = dict(readings[-1])
            for field in ('restore_gap', 'channel_gap', 'residue', 'ulp_units'):
                values = [reading.get(field) for reading in readings
                          if reading.get(field) is not None]
                summary = summarise(values) if values else {'median': None, 'min': None,
                                                            'max': None, 'spread_percent': None}
                row[field] = summary['median']
                row[f'{field}_repeats'] = values
                row[f'{field}_median'] = summary['median']
                row[f'{field}_min'] = summary['min']
                row[f'{field}_max'] = summary['max']
                row[f'{field}_spread_percent'] = summary['spread_percent']
            rows.append(row)
        except Exception as error:                      # noqa: BLE001 - a crash is a failure here
            rows.append({'family': name, 'kind': name, 'tokens': None,
                         'retained_bytes': None, 'restored': False,
                         'within_bound_against_the_plan_without_restore': False,
                         'max_abs_diff': None, 'passed': False,
                         'note': f'{type(error).__name__}: {error}'[:200]})
    problems = []
    for row in rows:
        if row['kind'] == 'derived':
            if not row.get('restored'):
                problems.append(f"{row['family']}: restore failed ({row.get('refusal')})")
                row['passed'] = False
                continue
            if not row.get('foreign_refused'):
                problems.append(f"{row['family']}: foreign-plan snapshot was not refused")
                row['passed'] = False
            if not row.get('within_bound'):
                problems.append(f"{row['family']}: restored output exceeded 4-ULP bound")
                row['passed'] = False
            if not row.get('within_bound_against_the_plan_without_restore'):
                problems.append(f"{row['family']}: control output exceeded 4-ULP bound")
                row['passed'] = False
            gaps = row.get('restore_gap_repeats') or ()
            if not gaps:
                problems.append(f"{row['family']}: no restore_gap_repeats recorded")
                row['passed'] = False
            for index, gap in enumerate(gaps):
                if gap != 0.0:
                    problems.append(f"{row['family']}: repeat {index + 1} restored a different "
                                    f"block by {gap:.3e}")
                    row['passed'] = False
        elif not row.get('passed'):
            problems.append(f"{row['family']}: replay verification failed")
    payload = {'passed': sum(1 for row in rows if row.get('passed')), 'case_count': len(rows),
               'rows': rows, 'problems': problems,
               'measured_by': 'max_abs against 4 * eps * scale over one committed block, restored state only'}
    Path(args.output).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps(payload, indent=1))
    return 0 if not problems else 1

if __name__ == '__main__':
    raise SystemExit(main())
