import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE))

from infergen.runtime import cache_strategy
from infergen.runtime import replay
from infergen import planning
from infergen.compiler.analysis.cache_plan import derive
from plan_vs_manual import BLOCK_CASES, CASES
from _cache_policy_blocks import (
    block_cases_row as _block_cases_row,
    block_snapshot_row as _block_snapshot_row,
)

torch.set_num_threads(1)

DTYPE = torch.float64
CAPTURE = 8
LENGTH = 96
SHORT = 48
SEED = 29

DISTRIBUTIONS = (
    ('uniform', ((32, 1), (64, 1), (96, 1))),
    ('long_heavy', ((32, 1), (64, 1), (96, 3))),
    ('short_heavy', ((32, 4), (64, 2), (96, 1))),
)

WIDE_DISTRIBUTIONS = (
    ('many_uniform', ((32, 32), (64, 32), (96, 32))),
    ('many_skew', ((32, 64), (64, 24), (96, 8))),
    ('many_long', ((32, 8), (64, 24), (96, 64))),
)
BUDGETS = (1, 2, 3, 8)
TIGHT_BUDGETS = (0.25, 0.5)
RULES = ('no_cache', 'block_radix', 'density_greedy', 'auto', 'online_lru', 'auto_online',
         'block_lru', 'block_lru_dual', 'exact', 'block_snapshot_greedy', 'integer_greedy',
         'block_restore')

def inputs(d, length):
    torch.manual_seed(SEED)
    return ((torch.linspace(.05, .95, length * d, dtype=DTYPE).reshape(length, d) - .5) * 1.4)

def same_values(left, right):
    if left.shape != right.shape:
        return False
    if not left.is_floating_point():
        return bool((left == right).all())
    scale = max(float(left.double().abs().max()), 1.0)
    return float((left.double() - right.double()).abs().max()) <= (
        4.0 * torch.finfo(torch.float64).eps * scale)

def continuation_bound(*runs):
    if not runs or not runs[0]:
        return 0.0, 0.0
    reference = runs[0]
    steps = len(reference)
    scale = max(
        float(max(abs(value) for value in tensor.reshape(-1).tolist())) for tensor in reference
    ) or 1.0
    bound = 8.0 * steps * torch.finfo(DTYPE).eps * scale
    worst = 0.0
    for run in runs[1:]:
        for left, right in zip(reference, run):
            worst = max(worst, float((left.double() - right.double()).abs().max()))
    return worst, bound

def build(model, x, length, record_from=None, horizon=None):
    program = planning.synthesize_forward(model, x[:CAPTURE].clone(),
                                             max_length=horizon or LENGTH, derived_only=True)
    produced = []
    with torch.no_grad():
        for position in range(length):
            output = program.append(x[position:position + 1].contiguous(),
                                    allow_unverified_numerics=True)
            if record_from is not None and position >= record_from:
                produced.append(output.clone())
    return program, produced

def resident(program):
    seen, total = set(), 0
    for tensor in program.retained_tensors():
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), tensor.storage_offset(), tuple(tensor.shape))
        if key in seen:
            continue
        seen.add(key)
        total += tensor.numel() * tensor.element_size()
    return total

def truncation_row(name, model, x):
    long_program, reference = build(model, x, LENGTH, record_from=SHORT)
    row = {'case': name, 'committed': LENGTH, 'short': SHORT,
           'program_class': cache_strategy.classify(long_program, LENGTH)['program_class']}
    fresh, _ = build(model, x, SHORT)
    try:
        long_program.truncate(SHORT)
    except ValueError as refusal:
        row['truncated'] = False
        row['refusal'] = str(refusal)
        row['fresh_resident'] = resident(fresh)
        row['refusal_consistent'] = row['program_class'] != cache_strategy.TRUNCATABLE
        continued = fresh
        outputs = []
        with torch.no_grad():
            for position in range(SHORT, LENGTH):
                outputs.append(continued.append(x[position:position + 1].contiguous(),
                                                allow_unverified_numerics=True).clone())
        row['forward_continuation_max_abs'], row['forward_continuation_bound'] = (
            continuation_bound(reference, outputs))
        row['forward_continuation_steps'] = len(reference)
        return row
    row['truncated'] = True
    row['truncated_resident'] = resident(long_program)
    row['fresh_resident'] = resident(fresh)
    row['truncated_charge'] = derive(long_program, SHORT)['retained_state_bytes']
    row['discarded_newest_bytes'] = sum(
        charge for item in fresh.retention(SHORT)['items']
        for measure, _count, charge in (item['frontier_rows'] or {}).values()
        if measure == 'newest')
    row['charge_equals_fresh_resident'] = row['truncated_charge'] == row['fresh_resident']
    row['resident_at_most_charge'] = row['truncated_resident'] <= row['truncated_charge']
    row['shortfall_is_discarded_slots'] = (
        row['truncated_charge'] - row['truncated_resident'] == row['discarded_newest_bytes'])
    fresh_tensors = list(fresh.retained_tensors())
    held = list(long_program.retained_tensors())
    row['retained_items'] = len(held)
    row['retained_found_in_fresh'] = sum(
        1 for tensor in held
        if any(same_values(tensor, other) for other in fresh_tensors))
    row['retained_equal'] = row['retained_found_in_fresh'] == row['retained_items']
    outputs = []
    for program in (long_program, fresh):
        produced = []
        with torch.no_grad():
            for position in range(SHORT, LENGTH):
                produced.append(program.append(x[position:position + 1].contiguous(),
                                               allow_unverified_numerics=True).clone())
        outputs.append(produced)
    row['continuation_max_abs'], row['continuation_bound'] = continuation_bound(*outputs)
    row['continuation_steps'] = len(outputs[0])
    return row

class _Increment(torch.nn.Module):

    def forward(self, x):
        return x + 1

@torch.no_grad()
def block_cases_row(name, factory, d, manual_class, tolerance):
    return _block_cases_row(
        name, factory, d, manual_class, tolerance,
        dtype=DTYPE, capture=CAPTURE, length=LENGTH, short=SHORT, resident_fn=resident,
    )

def replay_class_row():
    row = {'program_class': None, 'raised': None, 'evaluate_refused': False,
           'has_retention': None}
    torch.manual_seed(SEED)
    program = replay.synthesize_replay(_Increment(), torch.zeros(2, 3, dtype=DTYPE))
    row['has_retention'] = hasattr(program, 'retention')
    try:
        row['program_class'] = cache_strategy.classify(program)['program_class']
    except Exception as raised:            # the defect this row exists to catch
        row['raised'] = f'{type(raised).__name__}: {raised}'
        return row
    try:
        cache_strategy.evaluate(program, ((2, 1),), 1024)
    except ValueError:
        row['evaluate_refused'] = True
    return row

def grouped_row(program, full, bytes_of):
    requests = (('alpha', 32, 2), ('beta', 64, 1), ('alpha', 96, 1))
    budget = full * 2
    result = cache_strategy.evaluate(program, requests, budget)
    arrived = {}
    for prefix, target, _count in requests:
        arrived.setdefault(prefix, set()).add(target)
    row = {'requests': [[p, t, c] for p, t, c in requests], 'budget': budget,
           'prefixes': sorted(arrived), 'policies': {}, 'work': {}, 'bytes': {},
           'findings': []}
    for rule in (name for name in RULES if name in result['comparison']):
        entry = result['comparison'][rule]
        policy = entry['policy']
        if not isinstance(policy, dict):
            row['findings'].append(f'{rule}: policy is not per-prefix ({policy!r})')
            continue
        row['policies'][rule] = {k: list(v) for k, v in policy.items()}
        row['work'][rule] = entry['replay_work']
        row['bytes'][rule] = entry['bytes']
        if entry['bytes'] > budget:
            row['findings'].append(f'{rule}: stores {entry["bytes"]} over a {budget}-byte budget')
        foreign = sorted({key for key in policy} - set(arrived))
        if foreign:
            row['findings'].append(f'{rule}: holds states under prefixes never requested: {foreign}')
        charged = sum(bytes_of(length) for lengths in policy.values() for length in lengths)
        if charged != entry['bytes']:
            row['findings'].append(f'{rule}: reports {entry["bytes"]} bytes but its own policy '
                                   f'holds {charged}')
        if rule == 'online_lru':
            for prefix, lengths in policy.items():
                unseen = sorted(set(lengths) - arrived.get(prefix, set()))
                if unseen:
                    row['findings'].append(f'{rule}: prefix `{prefix}` holds {unseen}, which never '
                                           f'arrived under it')
        if rule == 'block_lru':
            block = cache_strategy.BLOCK_TOKENS
            for prefix, lengths in policy.items():
                seen = arrived.get(prefix, set())
                off_grid = sorted(length for length in lengths if length % block)
                if off_grid:
                    row['findings'].append(f'{rule}: prefix `{prefix}` holds {off_grid}, which are '
                                           f'not multiples of the {block}-token block')
                unreachable = sorted(length for length in lengths
                                     if not any(0 < target - target % block and
                                                length <= target - target % block
                                                for target in seen))
                if unreachable:
                    row['findings'].append(f'{rule}: prefix `{prefix}` holds {unreachable}, which '
                                           f'no arrival under it could have produced')
    return row

def block_snapshot_row():
    return _block_snapshot_row(
        cases=CASES, dtype=DTYPE, length=LENGTH, inputs_fn=inputs, build_fn=build,
    )

def arrival_order_row(program, full):
    budget = full
    ascending = cache_strategy.evaluate(program, ((32, 1), (96, 1)), budget)['comparison']
    descending = cache_strategy.evaluate(program, ((96, 1), (32, 1)), budget)['comparison']
    row = {'budget': budget,
           'ascending': {k: ascending['online_lru'][k] for k in ('policy', 'replay_work')},
           'descending': {k: descending['online_lru'][k] for k in ('policy', 'replay_work')},
           'findings': []}
    if row['ascending']['policy'] == row['descending']['policy']:
        row['findings'].append('arrival order does not change what the online rule keeps, so the '
                               'arrival sequence is not the one that was given')
    for order, entry in (('ascending', row['ascending']), ('descending', row['descending'])):
        if entry['replay_work'] > ascending['no_cache']['replay_work']:
            row['findings'].append(f'{order}: online work {entry["replay_work"]} exceeds no_cache '
                                   f'{ascending["no_cache"]["replay_work"]}')
    return row

def _evaluate_case_grid(name, program, full, distributions, wide, gate_points, failures):
    case_rows, separated = [], 0
    for label, requests in distributions:
        for multiple in (BUDGETS + TIGHT_BUDGETS if wide else BUDGETS):
            budget = full * multiple
            result = cache_strategy.evaluate(program, requests, budget)
            comparison = result['comparison']
            present = [rule for rule in RULES if rule in comparison]
            over = [rule for rule in present if comparison[rule]['bytes'] > budget]
            for rule in over:
                failures.append(f'{name}/{label}/{multiple}x: {rule} stores '
                                f'{comparison[rule]["bytes"]} over a {budget}-byte budget')
            compared = [rule for rule in present if rule not in over]
            exact = comparison['exact']['replay_work']
            for rule in compared:
                if rule in ('online_lru', 'auto_online', 'block_lru', 'block_lru_dual'):
                    continue
                if comparison[rule]['replay_work'] < exact:
                    failures.append(f'{name}/{label}/{multiple}x: {rule} beats the exact '
                                    f'rule ({comparison[rule]["replay_work"]} < {exact})')
            online = comparison['online_lru']['replay_work']
            uncached = comparison['no_cache']['replay_work']
            if online > uncached:
                failures.append(f'{name}/{label}/{multiple}x: online_lru costs {online}, more '
                                f'than serving every request uncached ({uncached})')
            arrived = {target for target, _count in requests}
            unseen = [length for length in comparison['online_lru']['policy'] if length not in arrived]
            if unseen:
                failures.append(f'{name}/{label}/{multiple}x: online_lru stores lengths that '
                                f'were never requested: {unseen}')
            auto_work = comparison['auto']['replay_work']
            fixed = {rule: comparison[rule]['replay_work'] for rule in ('block_radix', 'density_greedy')}
            best_fixed_rule = min(fixed, key=lambda rule: fixed[rule])
            best_fixed = fixed[best_fixed_rule]
            auto_ratio = (auto_work / best_fixed if best_fixed
                          else (1.0 if auto_work == 0 else float('inf')))
            denom_online = min(best_fixed, comparison['online_lru']['replay_work'])
            gate_points.append({
                'case': name, 'distribution': label, 'budget_multiple': multiple,
                'auto': auto_work, 'best_fixed': best_fixed,
                'best_fixed_rule': best_fixed_rule, 'ratio': round(auto_ratio, 4),
                'auto_policy': comparison['auto']['policy'],
                'best_fixed_policy': comparison[best_fixed_rule]['policy'],
                'best_fixed_bytes': comparison[best_fixed_rule]['bytes'],
                'budget': budget,
                'ratio_including_online': round(
                    auto_work / denom_online if denom_online
                    else (1.0 if auto_work == 0 else float('inf')), 4)})
            if auto_ratio > 1.1:
                failures.append(
                    f'{name}/{label}/{multiple}x: auto costs {auto_work}, '
                    f'{auto_ratio:.4f}x the best fixed rule {best_fixed_rule} at {best_fixed} '
                    f'(budget {budget}); auto stored {comparison["auto"]["policy"]}, '
                    f'{best_fixed_rule} stored {comparison[best_fixed_rule]["policy"]}')
            if any(comparison[rule]['replay_work'] > exact for rule in compared
                   if rule not in ('no_cache', 'online_lru', 'auto_online', 'block_lru',
                                   'block_lru_dual', 'auto', 'exact')):
                separated += 1
            case_rows.append({'distribution': label, 'budget_multiple': multiple,
                              'budget': budget, 'class': result['program_class'],
                              'rules': comparison, 'exact_policy': result['exact']['policy']})
    return case_rows, separated


def _check_truncation_findings(name, truncation, failures):
    if truncation['truncated']:
        if truncation['continuation_max_abs'] > truncation['continuation_bound']:
            failures.append(f'{name}: continuing the truncated state deviates from a freshly '
                            f'built short program by {truncation["continuation_max_abs"]:.3e}, '
                            f'above the declared bound {truncation["continuation_bound"]:.3e}')
        if not truncation['retained_equal']:
            failures.append(f'{name}: {truncation["retained_items"]} tensors survive truncation but '
                            f'only {truncation["retained_found_in_fresh"]} of them appear in a '
                            'program built at that length from scratch')
        if not truncation['resident_at_most_charge']:
            failures.append(f'{name}: truncated state holds more bytes than the plan charges at that length')
        if not truncation['charge_equals_fresh_resident']:
            failures.append(f'{name}: the plan charges {truncation["truncated_charge"]} at '
                            f'{SHORT} tokens but a program built from scratch holds '
                            f'{truncation["fresh_resident"]}')
        if not truncation['shortfall_is_discarded_slots']:
            failures.append(f'{name}: truncated state holds {truncation["truncated_resident"]} '
                            f'against a charge of {truncation["truncated_charge"]}; the shortfall is '
                            f'not the {truncation["discarded_newest_bytes"]} of discarded newest-row slots')
        return
    if not truncation['refusal_consistent']:
        failures.append(f'{name}: classified {truncation["program_class"]} but refused to truncate')
    if truncation['forward_continuation_max_abs'] > truncation['forward_continuation_bound']:
        failures.append(f'{name}: continuing a {SHORT}-token state forward deviates from a '
                        f'fresh {LENGTH}-token run by {truncation["forward_continuation_max_abs"]:.3e} '
                        f'over {truncation["forward_continuation_steps"]} steps, above the declared '
                        f'bound {truncation["forward_continuation_bound"]:.3e}')


def _check_replay_findings(replay_row, failures):
    if replay_row['program_class'] != cache_strategy.REPLAY_ONLY:
        failures.append(f'recompute program classified {replay_row["program_class"]}, not '
                        f'{cache_strategy.REPLAY_ONLY}')
        replay_row['finding'] = 'classify did not report the recompute-only class'
    if replay_row['raised'] is not None:
        failures.append(f'classify raised on a recompute program: {replay_row["raised"]}')
        replay_row['finding'] = 'classify raised instead of reporting the class'
    if not replay_row['evaluate_refused']:
        failures.append('evaluate compared placement rules on a recompute program, which has '
                        'nothing to place')
        replay_row['finding'] = 'evaluate compared rules on a program with nothing to place'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(HERE / 'cache-strategy.json'))
    parser.add_argument('--only', action='append', metavar='CASE',
                        help='run only this case; repeat for more than one')
    parser.add_argument('--wide', action='store_true',
                        help='add the 96-request multisets; slower, and the only regime '
                             'that separates one placement rule from another')
    args = parser.parse_args()
    distributions = DISTRIBUTIONS + WIDE_DISTRIBUTIONS if args.wide else DISTRIBUTIONS
    cases = CASES
    if args.only:
        known = {name for name, _f, _d, _m, _t in CASES}
        unknown = sorted(set(args.only) - known)
        if unknown:
            parser.error(f'unknown case(s) {unknown}; known: {sorted(known)}')
        cases = [case for case in CASES if case[0] in set(args.only)]
    if len({case[0] for case in cases + BLOCK_CASES}) != len(cases) + len(BLOCK_CASES):
        parser.error('duplicate case name')
    rows, failures, gate_points = [], [], []
    grouped, arrival_order = None, None
    for name, factory, d, _manual, _tolerance in cases:
        model = factory().to(DTYPE).eval()
        x = inputs(d, LENGTH)
        program, _ = build(model, x, LENGTH)
        classified = cache_strategy.classify(program, LENGTH)
        full = derive(program, LENGTH)['retained_state_bytes']
        case_rows, separated = _evaluate_case_grid(
            name, program, full, distributions, args.wide, gate_points, failures)
        truncation = truncation_row(name, model, x)
        rows.append({'case': name, 'committed': LENGTH, 'full_state_bytes': full,
                     'program_class': classified['program_class'],
                     'truncatable_bytes': classified['truncatable_bytes'],
                     'length_bound_items': classified['length_bound_items'],
                     'separated_budgets': separated,
                     'budgets': len(distributions) * (len(BUDGETS) + (len(TIGHT_BUDGETS) if args.wide else 0)),
                     'points': case_rows, 'truncation': truncation})
        _check_truncation_findings(name, truncation, failures)
        if name == 'gpt2_kv':
            grouped = grouped_row(
                program, full,
                lambda length: cache_strategy.derive(program, length)['retained_state_bytes'])
            arrival_order = arrival_order_row(program, full)
            failures.extend(f'{name}: {finding}' for finding in arrival_order['findings'])
            failures.extend(f'{name}: {finding}' for finding in grouped['findings'])

    block_row, block_problems = block_snapshot_row()
    failures.extend(f'block_snapshot: {finding}' for finding in block_problems)
    block_readings, gaps = [], {}
    for case in BLOCK_CASES:
        reading, problems, gap = block_cases_row(*case)
        failures.extend(f'{case[0]}: {finding}' for finding in problems)
        gaps.update(gap)
        block_readings.append(reading)
        rows.append({'case': case[0], 'mode': reading['program_mode'],
                     'plan_bytes': reading['plan_bytes'], 'max_error': reading['max_error']})
    replay_row = replay_class_row()
    _check_replay_findings(replay_row, failures)

    names = {row['case'] for row in rows}
    blamed = {failure.split(':', 1)[0].split('/')[0] for failure in failures}
    failed_cases = blamed & names
    for row in rows:
        row['status'] = 'failed' if row['case'] in failed_cases else 'passed'
    passed = 0 if (blamed - names) else len(rows) - len(failed_cases)
    record = {'case_count': len(rows), 'passed': passed,
              'cases_run': [row['case'] for row in rows],
              'block_case_readings': block_readings, 'block_case_gaps': gaps,
              'full_run': len(cases) == len(CASES), 'recompute_program': replay_row,
              'block_snapshot': block_row, 'prefix_grouped': grouped,
              'arrival_order': arrival_order,
              'unit': 'arithmetic elements of replay work; no wall-clock time is measured',
              'dtype': 'float64', 'committed': LENGTH, 'short': SHORT, 'seed': SEED,
              'distributions': [[label, list(requests)] for label, requests in distributions],
              'gate5': {'bar': 1.1, 'points': gate_points,
                        'over_bar': [point for point in gate_points if point['ratio'] > 1.1],
                        'over_bar_including_online': [point for point in gate_points
                                                      if point['ratio_including_online'] > 1.1],
                        'denominator': ('best fixed hand rule at the same point '
                                        '(block_radix or density_greedy); online_lru is a '
                                        'time-varying rule and is recorded separately')},
              'budget_multiples': list(BUDGETS) + list(TIGHT_BUDGETS), 'rows': rows,
              'failures': failures}
    Path(args.output).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'passed': record['passed'], 'case_count': record['case_count'],
                      'failures': failures[:8]}, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
