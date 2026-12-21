import argparse
import json
import time
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE))

from infergen.runtime import cache_strategy
from infergen.compiler.analysis.cache_plan import derive
from cache_policy import BUDGETS, DISTRIBUTIONS, LENGTH, TIGHT_BUDGETS, \
    WIDE_DISTRIBUTIONS, build, inputs
from plan_vs_manual import CASES

torch.set_num_threads(1)

BLOCK = 16
GATE_CASES = ('gpt2_kv', 'gpt2_shared_prefix', 'yoco_perlayer_kv', 'yoco_shared_kv',
              'window_truncated', 'linear_kda_inplace')

PINNED = {'points': 216, 'linear_wins': 70, 'block_wins': 48,
          'linear_ratio': 1.3624, 'block_ratio': 1.1875}

def ceil16(length, longest):
    return min(length + (-length % BLOCK), longest)

def total(policy, targets, weights, steps, truncatable):
    return sum(weights[target] * cache_strategy._replay(policy, target, steps, truncatable)
               for target in targets)

def block_point(result, requests):
    comparison = result['comparison']
    targets = sorted(target for target, _count in requests)
    weights = {target: count for target, count in requests}
    weight_list = [weights[target] for target in targets]
    steps = {row['length']: row['per_step_work'] for row in result['profile']}
    linear = {row['length']: row['bytes'] for row in result['profile']}
    longest = targets[-1]
    all_lengths = list(range(1, longest + 1))
    rounded = {length: linear[ceil16(length, longest)] for length in all_lengths}
    truncatable = result['truncatable']
    budget = result['budget']
    base = [cache_strategy._replay([], target, steps, truncatable) for target in targets]

    def rows_for(lengths):
        return cache_strategy._candidate_rows(lengths, targets, steps, truncatable)

    def bytes_of(length):
        return rounded[length]

    auto_policy, auto_bytes, _ = cache_strategy._greedy_by_rows(
        all_lengths, budget, bytes_of, rows_for(all_lengths), weight_list, base, False)
    if truncatable:
        exact_work, exact_bytes, exact_policy = cache_strategy._place_truncatable(
            targets, weights, steps, bytes_of, budget)
    else:
        exact_work, exact_bytes, exact_policy = cache_strategy._place_length_bound(
            targets, weights, steps, bytes_of, budget)
    density_policy, _, _ = cache_strategy._greedy_by_rows(
        targets, budget, bytes_of, rows_for(targets), weight_list, base, True)
    block_policy = comparison['block_radix']['policy']
    hands = {rule: {'policy': sorted(policy),
                    'work': total(policy, targets, weights, steps, truncatable)}
             for rule, policy in (('density_greedy', density_policy),
                                  ('block_radix', block_policy))}
    best_rule = min(hands, key=lambda rule: hands[rule]['work'])
    auto_work = total(auto_policy, targets, weights, steps, truncatable)
    return {
        'budget': budget,
        'requests': [[target, count] for target, count in requests],
        'linear': {'auto': comparison['auto']['replay_work'],
                   'auto_policy': comparison['auto']['policy'],
                   'exact': comparison['exact']['replay_work'],
                   'exact_policy': comparison['exact']['policy'],
                   'best': min(comparison['block_radix']['replay_work'],
                               comparison['density_greedy']['replay_work'])},
        'block': {'auto': auto_work, 'auto_policy': sorted(auto_policy),
                  'auto_bytes': auto_bytes,
                  'exact': exact_work, 'exact_policy': sorted(exact_policy),
                  'exact_bytes': exact_bytes,
                  'best_rule': best_rule, 'best': hands[best_rule]['work'],
                  'best_policy': hands[best_rule]['policy']},
        'win_linear': comparison['auto']['replay_work'] < min(
            comparison['block_radix']['replay_work'],
            comparison['density_greedy']['replay_work']),
        'win_block': auto_work < hands[best_rule]['work'],
        'rounded_lengths': {str(length): rounded[length] for length in
                            sorted(set(auto_policy) | set(exact_policy))},
    }

def case_row(name, factory, d, distributions, budgets):
    model = factory().to(torch.float64).eval()
    x = inputs(d, LENGTH)
    program, _ = build(model, x, LENGTH)
    full = derive(program, LENGTH)['retained_state_bytes']
    points, findings = [], []
    for label, requests in distributions:
        for multiple in budgets:
            result = cache_strategy.evaluate(program, requests, full * multiple)
            point = block_point(result, requests)
            point['distribution'] = label
            point['budget_multiple'] = multiple
            if point['block']['auto'] < point['block']['exact']:
                findings.append(f'{label}/{multiple}x: auto {point["block"]["auto"]} beats '
                                f'the exact placement {point["block"]["exact"]} under '
                                f'block-rounded bytes')
            if point['block']['exact'] < point['linear']['exact']:
                findings.append(f'{label}/{multiple}x: block-rounded exact '
                                f'{point["block"]["exact"]} is cheaper than the linear '
                                f'{point["linear"]["exact"]}, so rounding is not a cost')
            points.append(point)
    return {'case': name, 'full_state_bytes': full, 'points': points,
            'findings': findings}

def totals(rows):
    points = [point for row in rows for point in row['points']]
    linear = sum(point['linear']['auto'] for point in points)
    block = sum(point['block']['auto'] for point in points)
    linear_best = sum(point['linear']['best'] for point in points)
    block_best = sum(point['block']['best'] for point in points)
    return {
        'points': len(points),
        'linear_wins': sum(1 for point in points if point['win_linear']),
        'block_wins': sum(1 for point in points if point['win_block']),
        'linear_auto': linear, 'linear_best': linear_best,
        'block_auto': block, 'block_best': block_best,
        'linear_ratio': round(linear_best / linear, 4) if linear else None,
        'block_ratio': round(block_best / block, 4) if block else None,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(HERE / 'cache-block-cost.json'))
    parser.add_argument('--only', action='append', metavar='CASE')
    args = parser.parse_args()
    cases = CASES
    if args.only:
        known = {name for name, _f, _d, _m, _t in CASES}
        unknown = sorted(set(args.only) - known)
        if unknown:
            parser.error(f'unknown case(s) {unknown}; known: {sorted(known)}')
        cases = [case for case in CASES if case[0] in set(args.only)]
    else:
        cases = [case for case in CASES if case[0] in GATE_CASES]
    distributions = DISTRIBUTIONS + WIDE_DISTRIBUTIONS
    budgets = BUDGETS + TIGHT_BUDGETS
    rows, failures = [], []
    for name, factory, d, _manual, _tolerance in cases:
        row = case_row(name, factory, d, distributions, budgets)
        rows.append(row)
        failures.extend(f'{name}: {finding}' for finding in row['findings'])
    overall = totals(rows)
    for key in ('points', 'linear_wins', 'block_wins', 'linear_ratio', 'block_ratio'):
        if PINNED.get(key) is None:
            continue
        if overall[key] != PINNED[key]:
            failures.append(f'{key}: {overall[key]}, pinned {PINNED[key]} under block '
                            f'{BLOCK}. If this is the intended change, update the pin.')
    record = {
        'unit': 'replay work with each stored state charged ceil16 tokens of state',
        'block_tokens': BLOCK,
        'cases': [row['case'] for row in rows],
        'regenerable': not failures,
        'not_regenerable_reason': (None if not failures else
                                   'cannot be regenerated by cache_block_cost.py while a pinned '
                                   'ratio disagrees with the measurement'),
        'case_sources': {case[0]: 'literate' for case in cases},
        'distributions': [label for label, _requests in distributions],
        'budgets': list(budgets),
        'totals': overall,
        'pinned': PINNED,
        'rows': rows,
        'failures': failures,
        'case_count': len(rows),
        'passed': 0 if failures else len(rows),
        'measured_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    Path(args.output).write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({'passed': record['passed'], 'totals': overall,
                      'failures': failures[:6]}, indent=1))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
