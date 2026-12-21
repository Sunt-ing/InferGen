import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(HERE))

from infergen.runtime import cache_strategy
from infergen.compiler.analysis.cache_plan import derive
from cache_policy import (BUDGETS, DISTRIBUTIONS, LENGTH, TIGHT_BUDGETS,
                          WIDE_DISTRIBUTIONS, build, inputs)
from plan_vs_manual import CASES

torch.set_num_threads(1)

DOCUMENTED_BUDGETS = (1, 2, 3)
BLOCK = 16
FIXED_RULES = ('no_cache', 'block_radix', 'density_greedy', 'auto', 'exact',
               'integer_greedy', 'block_restore')

def charge_by_length(result):
    return ({row['length']: row['bytes'] for row in result['profile']},
            {row['length']: row['per_step_work'] for row in result['profile']})

def _oracle_replay_one(policy, target, steps, truncatable):
    if target in policy:
        return 0
    best = max((length for length in policy if length < target), default=0)
    work = steps[target] * (target - best)
    if truncatable and any(length > target for length in policy):
        return min(work, steps[target])
    return work


def _oracle_total_work(policy, targets, weights, steps, truncatable):
    return sum(_oracle_replay_one(policy, t, steps, truncatable) * weights[t] for t in targets)


def _oracle_exact(targets, weights, steps, bytes_of, budget, truncatable, allowed):
    cand = sorted(l for l in range(1, max(targets) + 1) if allowed(l) and bytes_of(l) <= budget)
    if truncatable:
        best_work = _oracle_total_work([], targets, weights, steps, True)
        best_spent, best_pol = 0, []
        for largest in cand:
            base_cost = bytes_of(largest)
            rem = budget - base_cost
            shorter = [t for t in targets if t < largest and allowed(t) and bytes_of(t) <= rem]
            dp = {0: (0, [])}
            for t in shorter:
                tc = bytes_of(t)
                tg = weights[t] * steps[t]
                nxt = dict(dp)
                for sp, (gain, pol) in dp.items():
                    ns = sp + tc
                    if ns <= rem:
                        cand_val = (gain + tg, pol + [t])
                        cur = nxt.get(ns)
                        if cur is None or (cand_val[0] > cur[0] or (cand_val[0] == cur[0] and cand_val[1] < cur[1])):
                            nxt[ns] = cand_val
                dp = nxt
            for sp, (_gain, extra) in dp.items():
                pol = sorted(extra + [largest])
                w = _oracle_total_work(pol, targets, weights, steps, True)
                spent = base_cost + sp
                if (w, spent, pol) < (best_work, best_spent, best_pol):
                    best_work, best_spent, best_pol = w, spent, pol
        return {'policy': best_pol, 'bytes': best_spent, 'replay_work': best_work}
    t_list = sorted(targets)

    def _interval_work(prev, curr):
        return sum(steps[t] * (t - prev) * weights[t] for t in t_list if prev < t < curr)

    states = {0: {0: (0, [])}}
    for l in cand:
        cost = bytes_of(l)
        new_for_l = {}
        for prev, by_spent in list(states.items()):
            gap_w = _interval_work(prev, l)
            for spent, (w_so_far, pol) in by_spent.items():
                ns = spent + cost
                if ns > budget:
                    continue
                nw = w_so_far + gap_w
                cur = new_for_l.get(ns)
                if cur is None or (nw, pol + [l]) < cur:
                    new_for_l[ns] = (nw, pol + [l])
        if new_for_l:
            pruned, min_w = {}, None
            for s in sorted(new_for_l):
                w, pol = new_for_l[s]
                if min_w is None or w < min_w:
                    pruned[s] = (w, pol)
                    min_w = w
            states[l] = pruned
    best_work = _oracle_total_work([], targets, weights, steps, False)
    best_spent, best_pol = 0, []
    for last, by_spent in states.items():
        tail_w = sum(steps[t] * (t - last) * weights[t] for t in t_list if t > last)
        for spent, (w_so_far, pol) in by_spent.items():
            total_w = w_so_far + tail_w
            if (total_w, spent, pol) < (best_work, best_spent, best_pol):
                best_work, best_spent, best_pol = total_w, spent, pol
    return {'policy': sorted(best_pol), 'bytes': best_spent, 'replay_work': best_work}


def _oracle_greedy(targets, weights, steps, bytes_of, budget, truncatable, candidates, per_byte):
    chosen, spent = [], 0
    cur_work = _oracle_total_work(chosen, targets, weights, steps, truncatable)
    while True:
        best = None
        for l in candidates:
            if l in chosen:
                continue
            cost = bytes_of(l)
            if spent + cost > budget:
                continue
            nw = _oracle_total_work(chosen + [l], targets, weights, steps, truncatable)
            saved = cur_work - nw
            if saved <= 0:
                continue
            score = (saved / cost) if (per_byte and cost > 0) else float(saved)
            key = (score, saved, -cost, l)
            if best is None or key > best[0]:
                best = (key, l, cost, nw)
        if best is None:
            break
        _, l, cost, cur_work = best
        chosen.append(l)
        spent += cost
    return {'policy': sorted(chosen), 'bytes': spent, 'replay_work': cur_work}


def attribute(name, label, multiple, result):
    comparison = result['comparison']
    requests = result['requests']
    targets = sorted(request['target'] for request in requests)
    weights = {request['target']: request['count'] for request in requests}
    bytes_by_length, steps = charge_by_length(result)
    budget = result['budget']
    truncatable = result['truncatable']
    longest = targets[-1]
    all_lengths = list(range(1, longest + 1))
    blocks = sorted({target - target % BLOCK for target in targets
                     if target - target % BLOCK > 0}, reverse=True)

    def bytes_of(length):
        return bytes_by_length[length]

    row = {
        'case': name, 'distribution': label, 'budget_multiple': multiple,
        'budget': budget, 'program_class': result['program_class'],
        'requests': [[target, weights[target]] for target in targets],
        'work': {rule: comparison[rule]['replay_work'] for rule in FIXED_RULES},
        'policy': {rule: comparison[rule]['policy'] for rule in FIXED_RULES},
        'controls': {}, 'findings': []}

    for rule in FIXED_RULES:
        pol = comparison[rule]['policy']
        recomputed_work = _oracle_total_work(pol, targets, weights, steps, truncatable)
        recomputed_bytes = sum(bytes_of(l) for l in pol)
        if recomputed_work != comparison[rule]['replay_work']:
            row['findings'].append(f'{rule}: reported work {comparison[rule]["replay_work"]} != oracle {recomputed_work}')
        if recomputed_bytes != comparison[rule]['bytes']:
            row['findings'].append(f'{rule}: reported bytes {comparison[rule]["bytes"]} != oracle {recomputed_bytes}')

    row['controls']['gain_on_targets'] = _oracle_greedy(
        targets, weights, steps, bytes_of, budget, truncatable, targets, False)
    row['controls']['density_on_grid'] = _oracle_greedy(
        targets, weights, steps, bytes_of, budget, truncatable, blocks, True)
    row['controls']['block_restore'] = _oracle_greedy(
        targets, weights, steps, bytes_of, budget, truncatable, blocks, False)

    unrestricted = _oracle_exact(targets, weights, steps, bytes_of, budget, truncatable,
                                 lambda length: True)
    if unrestricted['replay_work'] != comparison['exact']['replay_work']:
        row['findings'].append(
            f'exact oracle work {unrestricted["replay_work"]} (policy {unrestricted["policy"]}) != '
            f'reported {comparison["exact"]["replay_work"]} (policy {comparison["exact"]["policy"]})')
    on_grid = _oracle_exact(targets, weights, steps, bytes_of, budget, truncatable,
                            lambda length: length % BLOCK == 0)
    if any(length % BLOCK for length in on_grid['policy']):
        row['findings'].append(
            f'grid-restricted optimum stores {on_grid["policy"]}, which is off the grid')
    if on_grid['replay_work'] < unrestricted['replay_work']:
        row['findings'].append(
            f'grid-restricted optimum {on_grid["replay_work"]} beats the unrestricted '
            f'{unrestricted["replay_work"]}, so the mask is not a restriction')
    row['exact_on_grid'] = on_grid

    hand = {rule: comparison[rule]['replay_work']
            for rule in ('block_radix', 'density_greedy')}
    best_rule = min(hand, key=lambda rule: hand[rule])
    hand_work = hand[best_rule]
    auto_work = comparison['auto']['replay_work']
    exact_work = unrestricted['replay_work']
    order_term = hand_work - on_grid['replay_work']
    grid_term = on_grid['replay_work'] - exact_work
    policy_loss = auto_work - exact_work
    win = hand_work - auto_work
    row['best_hand'] = {'rule': best_rule, 'replay_work': hand_work}
    row['terms'] = {'win': win, 'order': order_term, 'grid': grid_term,
                    'policy_loss': policy_loss}
    row['identity_holds'] = True

    row['cause'] = None
    if win > 0:
        row['cause'] = ('candidate-set' if grid_term - policy_loss > 0
                        else 'admission-order')
        row['grid_optimal_beats_auto'] = on_grid['replay_work'] < auto_work
        same_ranking_hand_candidates = min(
            row['controls']['gain_on_targets']['replay_work'],
            row['controls']['block_restore']['replay_work'])
        row['reproduces'] = {
            'our_ranking_hand_candidates': same_ranking_hand_candidates <= auto_work,
            'our_candidates_hand_ranking':
                comparison['integer_greedy']['replay_work'] <= auto_work}
        row['needs_both_factors'] = not any(row['reproduces'].values())
    policy = comparison['auto']['policy']
    rounded = sum(bytes_of(min(length + (-length % BLOCK), longest))
                  for length in policy)
    row['block_rounding'] = {
        'off_grid_lengths': [length for length in policy if length % BLOCK],
        'charged_bytes': comparison['auto']['bytes'],
        'rounded_bytes': rounded,
        'budget': budget,
        'fits_after_rounding': rounded <= budget}

    if auto_work < exact_work:
        row['findings'].append(
            f'auto {auto_work} beats exact {exact_work}')
    for rule in FIXED_RULES:
        if comparison[rule]['bytes'] > budget:
            row['findings'].append(
                f'{rule} stores {comparison[rule]["bytes"]} over the {budget} budget')
    return row

def case_row(name, factory, d, distributions, budgets):
    model = factory().to(torch.float64).eval()
    x = inputs(d, LENGTH)
    program, _ = build(model, x, LENGTH)
    full = derive(program, LENGTH)['retained_state_bytes']
    points, findings = [], []
    for label, requests in distributions:
        for multiple in budgets:
            result = cache_strategy.evaluate(program, requests, full * multiple)
            point = attribute(name, label, multiple, result)
            for finding in point['findings']:
                findings.append(f'{name}/{label}/{multiple}x: {finding}')
            points.append(point)
    wins = [point for point in points if point['terms']['win'] > 0]
    return {
        'case': name, 'full_state_bytes': full, 'points': points,
        'passed': not findings,
        'summary': {
            'points': len(points),
            'wins': len(wins),
            'ties': sum(1 for point in points if point['terms']['win'] == 0),
            'losses': sum(1 for point in points if point['terms']['win'] < 0),
            'by_cause': {
                'candidate-set': sum(1 for point in wins
                                     if point['cause'] == 'candidate-set'),
                'admission-order': sum(1 for point in wins
                                       if point['cause'] == 'admission-order')},
            'grid_optimal_beats_auto': sum(1 for point in wins
                                           if point['grid_optimal_beats_auto']),
            'wins_surviving_block_rounding': sum(
                1 for point in wins if point['block_rounding']['fits_after_rounding']),
            'wins_needing_both_factors': sum(1 for point in wins
                                             if point['needs_both_factors']),
            'identity_failures': sum(1 for point in points
                                     if not point['identity_holds'])},
        'findings': findings}

def totals(rows, multiples, distributions):
    labels = {label for label, _requests in distributions}
    points = [point for row in rows for point in row['points']
              if point['budget_multiple'] in multiples
              and point['distribution'] in labels]
    if not points:
        return None
    summed = {key: sum(point['work'][key] for point in points)
              for key in ('auto', 'exact', 'block_radix', 'density_greedy',
                          'integer_greedy', 'block_restore', 'no_cache')}
    best_hand = sum(point['best_hand']['replay_work'] for point in points)
    return {
        'points': len(points),
        'auto': summed['auto'], 'best_hand': best_hand, 'exact': summed['exact'],
        'integer_greedy': summed['integer_greedy'],
        'block_restore': summed['block_restore'],
        'no_cache': summed['no_cache'],
        'ratio_over_best_hand': round(best_hand / summed['auto'], 4)
        if summed['auto'] else None,
        'ratio_over_integer_greedy': round(summed['integer_greedy'] / summed['auto'], 4)
        if summed['auto'] else None,
        'wins': sum(1 for point in points if point['terms']['win'] > 0),
        'grid_term': sum(point['terms']['grid'] for point in points),
        'order_term': sum(point['terms']['order'] for point in points),
        'policy_loss': sum(point['terms']['policy_loss'] for point in points),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(HERE / 'cache-attribution.json'))
    parser.add_argument('--only', action='append', metavar='CASE')
    parser.add_argument('--wide', action='store_true',
                        help='add the 96-request multisets and the 0.25x/0.5x budgets')
    args = parser.parse_args()
    distributions = DISTRIBUTIONS + (WIDE_DISTRIBUTIONS if args.wide else ())
    budgets = BUDGETS + (TIGHT_BUDGETS if args.wide else ())
    cases = CASES
    if args.only:
        known = {name for name, _f, _d, _m, _t in CASES}
        unknown = sorted(set(args.only) - known)
        if unknown:
            parser.error(f'unknown case(s) {unknown}; known: {sorted(known)}')
        cases = [case for case in CASES if case[0] in set(args.only)]
    rows, failures = [], []
    for name, factory, d, _manual, _tolerance in cases:
        row = case_row(name, factory, d, distributions, budgets)
        rows.append(row)
        failures.extend(row['findings'])
    doc_totals = totals(rows, DOCUMENTED_BUDGETS, DISTRIBUTIONS)
    grid_totals = totals(rows, budgets, distributions)
    wide_totals = (totals(rows, budgets, WIDE_DISTRIBUTIONS)
                   if args.wide else None)
    record = {
        'unit': 'replay work (arithmetic elements); no wall-clock time is measured',
        'mode': 'wide' if args.wide else 'default',
        'cases_run': [row['case'] for row in rows],
        'budgets': list(budgets),
        'distributions': [[label, list(requests)] for label, requests in distributions],
        'block_tokens': BLOCK,
        'identity': ('win = (best_hand - exact_on_grid) + (exact_on_grid - exact) '
                     '- (auto - exact)'),
        'documented_totals': doc_totals,
        'wide_totals': wide_totals,
        'grid_totals': grid_totals,
        'summary': {
            'points': sum(row['summary']['points'] for row in rows),
            'wins': sum(row['summary']['wins'] for row in rows),
            'ties': sum(row['summary']['ties'] for row in rows),
            'losses': sum(row['summary']['losses'] for row in rows),
            'by_cause': {
                cause: sum(row['summary']['by_cause'][cause] for row in rows)
                for cause in ('candidate-set', 'admission-order')},
            'grid_optimal_beats_auto': sum(row['summary']['grid_optimal_beats_auto']
                                           for row in rows),
            'wins_surviving_block_rounding': sum(
                row['summary']['wins_surviving_block_rounding'] for row in rows),
            'wins_needing_both_factors': sum(
                row['summary']['wins_needing_both_factors'] for row in rows),
            'identity_failures': sum(row['summary']['identity_failures']
                                     for row in rows)},
        'rows': rows,
        'failures': failures,
        'case_count': len(rows),
        'passed': 0 if failures else len(rows),
    }
    Path(args.output).write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'passed': record['passed'], 'case_count': record['case_count'],
                      'summary': record['summary'],
                      'documented_totals': doc_totals,
                      'failures': failures[:6]}, indent=2))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
