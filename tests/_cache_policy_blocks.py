"""Block-granularity policy verification helpers for cache_policy.py."""
from __future__ import annotations

from itertools import combinations

import torch

from infergen import planning
from infergen.compiler.analysis.cache_plan import derive
from infergen.runtime import cache_strategy


def _greedy_block_pick(candidates, state_bytes, budget, work_fn, requests, *, divisor=None):
    chosen, spent = [], 0
    while True:
        pick = None
        for length in candidates:
            if length in chosen or spent + state_bytes > budget:
                continue
            saved = work_fn(chosen, requests) - work_fn(chosen + [length], requests)
            if saved <= 0:
                continue
            score = (saved // divisor) if divisor is not None else (saved / state_bytes)
            if pick is None or score > pick[0]:
                pick = (score, length)
        if pick is None:
            break
        chosen.append(pick[1])
        spent += state_bytes
    return chosen, spent


def _online_block_lru(policy_budget, requests, block, state_bytes, work_fn):
    stored, trace, cost = [], [], 0
    for target in (t for t, count in requests for _ in range(count)):
        cost += work_fn(stored, [(target, 1)])
        boundary = (target // block) * block
        if boundary <= 0:
            continue
        trace.append(boundary)
        if boundary in stored:
            stored.remove(boundary)
            stored.append(boundary)
            continue
        while stored and len(stored) * state_bytes + state_bytes > policy_budget:
            stored.pop(0)
        if len(stored) * state_bytes + state_bytes <= policy_budget:
            stored.append(boundary)
    return sorted(stored), trace, cost


def _exact_block_search(candidates, requests, capacity, work_fn):
    best, best_policy = work_fn([], requests), []
    for size in range(1, min(capacity, len(requests)) + 1):
        for subset in combinations(candidates, size):
            candidate = work_fn(list(subset), requests)
            if candidate < best:
                best, best_policy = candidate, list(subset)
    return best, best_policy


def _evaluate_block_point(
    program, label, multiple, requests, candidates, block, denoise,
    state_bytes, carry_bytes, state_breakdown, d, itemsize, per_token, work_fn, restore_total,
):
    budget = state_bytes * multiple
    capacity = budget // state_bytes
    point = f'{label}/{multiple}x'
    problems = []
    evaluation = cache_strategy.evaluate(program, requests, budget, declared_block=(block, denoise))
    selected = evaluation['block_snapshot_greedy']
    eval_profile = {r['length']: r['per_step_work'] for r in evaluation['profile']}
    eval_no_cache = evaluation['comparison']['no_cache']['replay_work']
    if not selected['policy'] or any(length % block != 0 for length in selected['policy']):
        problems.append(f'{point}: cache_strategy.evaluate returned invalid block policy {selected["policy"]}')
    expected_selected_bytes = sum(derive(program, length)['retained_state_bytes']
                                  for length in selected['policy'])
    if selected['bytes'] != expected_selected_bytes or selected['bytes'] > budget:
        problems.append(f'{point}: cache_strategy.evaluate bytes {selected["bytes"]} vs {expected_selected_bytes} (budget {budget})')
    selected_recomputed = sum(
        cache_strategy._replay_block(sorted(selected['policy']), target, eval_profile, block, denoise) * count
        for target, count in requests
    )
    if selected['replay_work'] != selected_recomputed or selected['replay_work'] > eval_no_cache:
        problems.append(f'{point}: cache_strategy.evaluate replay_work {selected["replay_work"]} != {selected_recomputed} (no_cache={eval_no_cache})')

    greedy, _ = _greedy_block_pick(candidates, state_bytes, budget, work_fn, requests)
    best, best_policy = _exact_block_search(candidates, requests, capacity, work_fn)
    token_unit = d * itemsize
    token_units = -(-state_bytes // token_unit)
    integer, integer_spent = _greedy_block_pick(
        candidates, state_bytes, budget, work_fn, requests, divisor=token_units)
    restore_policy = ([min(candidates, key=lambda length: restore_total([length], requests))]
                      if budget >= state_bytes else [])
    online_policy, online_trace, online_work = _online_block_lru(
        budget, requests, block, state_bytes, work_fn)
    arrivals_named = [(target // block) * block for target, count in requests for _ in range(count)
                      if (target // block) * block > 0]
    if online_trace != arrivals_named:
        problems.append(f'{point}: the online rule admitted {online_trace} for arrivals '
                        f'that name {arrivals_named}; admission is on arrival, so the '
                        'two have to be the same list')
    no_cache_work = work_fn([], requests)
    greedy_work = work_fn(greedy, requests)
    restore_value = restore_total(restore_policy, requests)
    integer_work = work_fn(integer, requests)
    bytes_of = lambda policy: len(policy) * state_bytes
    if greedy_work > no_cache_work:
        problems.append(f'{point}: the block rule costs {greedy_work} against {no_cache_work} for replaying everything')
    if greedy_work > best:
        problems.append(f'{point}: the block rule is {greedy_work - best:g} elements above the exhaustive optimum {best} at {best_policy} (policy {sorted(greedy)})')
    if greedy_work < best:
        problems.append(f'{point}: the block rule beats the exhaustive optimum')
    if bytes_of(greedy) > budget:
        problems.append(f'{point}: the block rule stores {bytes_of(greedy)} bytes over the {budget}-byte budget')
    if integer_work > no_cache_work:
        problems.append(f'{point}: the integer-unit rule costs {integer_work} against {no_cache_work} for replaying everything')
    if integer_work < best:
        problems.append(f'{point}: the integer-unit rule beats the optimum')
    if integer_spent > budget:
        problems.append(f'{point}: the integer-unit rule stores {integer_spent} bytes over the {budget}-byte budget')
    if state_breakdown['rows_bytes'] != state_breakdown['rows_expected']:
        problems.append(f'{point}: one boundary state is {state_bytes} bytes, which is not {state_breakdown["rows_expected"]} of rows plus a {carry_bytes}-byte carry')
    if restore_value > no_cache_work:
        problems.append(f'{point}: restore-and-continue costs {restore_value} against {no_cache_work} for replaying everything')
    if not work_fn([], [(requests[0][0], 1)]) <= online_work <= no_cache_work:
        problems.append(f'{point}: online work omits the first request or exceeds full replay')
    if online_work < best:
        problems.append(f'{point}: the online rule costs {online_work}, below the exhaustive optimum {best}; it is seeing arrivals that have not happened')
    if len(online_policy) * state_bytes > budget:
        problems.append(f'{point}: the online rule stores {len(online_policy) * state_bytes} bytes over the budget')

    arrived_boundaries = sorted({(target // block) * block for target, _count in requests
                                 if (target // block) * block > 0})
    ratio = lambda value: None if best <= 0 else value / best
    row = {
        'distribution': label, 'multiple': multiple, 'budget': budget,
        'requests': [{'target': target, 'count': count} for target, count in requests],
        'state_bytes': state_bytes, 'state_breakdown': state_breakdown,
        'derived_block_snapshot': selected,
        'no_cache': {'policy': [], 'bytes': 0, 'work': no_cache_work, 'ratio_over_exact': ratio(no_cache_work)},
        'block_snapshot_greedy': {'policy': sorted(greedy), 'bytes': bytes_of(greedy),
                                  'work': greedy_work, 'ratio_over_exact': ratio(greedy_work)},
        'exact_block': {'policy': sorted(best_policy), 'bytes': bytes_of(best_policy),
                        'work': best, 'ratio_over_exact': ratio(best)},
        'block_restore': {'policy': sorted(restore_policy), 'bytes': bytes_of(restore_policy),
                          'work': restore_value, 'ratio_over_exact': ratio(restore_value)},
        'block_lru': {'policy': online_policy, 'admitted': online_trace,
                      'bytes': len(online_policy) * state_bytes, 'work': online_work,
                      'ratio_over_exact': ratio(online_work)},
        'integer_greedy': {'policy': sorted(integer), 'bytes': integer_spent, 'work': integer_work,
                           'token_units': token_units, 'token_unit_bytes': token_unit,
                           'coincides_with_byte_greedy': sorted(integer) == sorted(greedy),
                           'ratio_over_exact': ratio(integer_work)},
        'gap_over_optimum': greedy_work - best,
        'online_over_optimum': online_work - best,
        'online_choice_forced': len(arrived_boundaries) > capacity,
        'boundaries_arrived': arrived_boundaries,
    }
    return row, problems


def _check_block_graph_classification(program, length, block, denoise):
    problems = []
    from_graph = cache_strategy.classify(program, length)
    if from_graph['program_class'] != cache_strategy.BLOCK_TRUNCATED:
        problems.append(f'a plan with block-granular items is reported as {from_graph["program_class"]!r}, not the block class')
    if (from_graph.get('block') or {}).get('grain') != block:
        problems.append(f'the graph-derived class records grain {(from_graph.get("block") or {}).get("grain")!r}, not {block}')
    if from_graph.get('block_source') != 'graph':
        problems.append(f'the class records source {from_graph.get("block_source")!r}, not the plan')
    if (from_graph.get('block') or {}).get('denoise_steps') is not None:
        problems.append('the plan invented a denoising count the graph does not carry')
    try:
        cache_strategy.truncation_plan(block - 1, block, None)
    except ValueError:
        pass
    else:
        problems.append('a cut was priced without a declared denoising count')
    try:
        cache_strategy.classify(program, length, block=(block * 2, denoise))
    except ValueError:
        pass
    else:
        problems.append('a declared grain disagreeing with the plan was accepted')
    try:
        cache_strategy.classify(program, length - 1)
    except cache_strategy.BlockBoundaryViolation as exc:
        message = str(exc)
        if str(block) not in message or str(length - 1) not in message:
            problems.append(f'the off-grid canvas refusal does not name the grains: {message}')
    else:
        problems.append('a canvas that is not a whole number of blocks was classified instead of refused')
    return from_graph, problems


@torch.no_grad()
def block_cases_row(name, factory, d, manual_class, tolerance, *, dtype, capture, length, short, resident_fn):
    model = factory().to(dtype).eval()
    block, denoise = model.block, model.steps
    tokens = torch.arange(length) % 97
    program = planning.synthesize_forward(model, tokens[:capture].clone(), max_length=length, derived_only=True)
    assert program.block == block
    expected = model.reshape_reference(tokens)
    manual = manual_class(model)
    outputs = []
    for index, chunk in enumerate(tokens.split(block)):
        actual = program.append(chunk, allow_unverified_numerics=True)
        direct, _ = manual.step_block(model.embed(chunk), index)
        torch.testing.assert_close(actual, direct, atol=tolerance, rtol=tolerance)
        outputs.append(actual)
    actual = torch.cat(outputs)
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    plan_bytes = derive(program, length)['retained_state_bytes']
    assert plan_bytes == resident_fn(program) > 0
    program.truncate(short)
    continued = torch.cat([program.append(chunk, allow_unverified_numerics=True)
                           for chunk in tokens[short:].split(block)])
    torch.testing.assert_close(continued, expected[short:], atol=tolerance, rtol=tolerance)

    state_bytes = manual_class(model).nbytes()
    itemsize = torch.empty((), dtype=model.mix.weight.dtype).element_size()
    carry_bytes = d * itemsize
    state_breakdown = {'rows_bytes': state_bytes - carry_bytes, 'carry_bytes': carry_bytes,
                       'rows_expected': block * d * itemsize, 'operand_forms': 1, 'shared_operands': 0}
    distributions = (
        ('uniform', ((block * 3 + 1, 1), (block + block // 2, 1))),
        ('long_heavy', ((block * 3 + 1, 3), (block + block // 2, 1))),
        ('short_heavy', ((block * 3 + 1, 1), (block + block // 2, 3))),
    )
    candidates = list(range(block, length + 1, block))

    def forward_cost(rows):
        stepper = manual_class(model)
        total = 0
        for start in range(0, rows, block):
            _, counter = stepper.step_block(model.embed(tokens[start:start + block]), start // block)
            total += counter.computed
        return total

    targets = sorted({target for _label, requests in distributions for target, _count in requests})
    per_token = {target: forward_cost(target) / target for target in targets}
    work_fn = lambda policy, requests: sum(
        cache_strategy._replay_block(sorted(policy), target, per_token, block, denoise) * count
        for target, count in requests)
    restore_total = lambda policy, requests: sum(
        per_token[target] * (target - max((l for l in policy if l <= target), default=0)) * count
        for target, count in requests)

    rows, problems = [], []
    for label, requests in distributions:
        for multiple in (1, 2, 3, 8):
            row, pt_problems = _evaluate_block_point(
                program, label, multiple, requests, candidates, block, denoise,
                state_bytes, carry_bytes, state_breakdown, d, itemsize, per_token, work_fn, restore_total,
            )
            rows.append(row)
            problems.extend(pt_problems)
    if not [f'{r["distribution"]}/{r["multiple"]}x' for r in rows if r['block_lru']['policy'] != r['exact_block']['policy']]:
        problems.append(f'the online rule matched the offline choice at every one of the {len(rows)} points, so nothing here measures what arrival order costs')
    program_mode = program.describe()['mode']
    assert program_mode == 'derived'
    from_graph, cls_problems = _check_block_graph_classification(program, length, block, denoise)
    problems.extend(cls_problems)
    gaps = {}
    if state_breakdown['shared_operands'] == 0:
        gaps[name] = ('a mixed-operand rule has no definition on this class: the stored state is one '
                      'operand form (rows plus the carry the next block re-reads) and the carry is '
                      'already inside the bytes every block rule charges')
    return {'case': name, 'block': block, 'denoise_passes': denoise,
            'state_bytes': state_bytes, 'state_breakdown': state_breakdown,
            'program_mode': program_mode, 'grain_source': from_graph['block_source'],
            'plan_bytes': plan_bytes, 'committed': program.position,
            'max_error': float((actual - expected).abs().max()),
            'point_basis': 'manual stepper state bytes and replay work',
            'distributions': [[label, [list(pair) for pair in requests]] for label, requests in distributions],
            'points': rows,
            'totals': {f'{row["distribution"]}/{row["multiple"]}x': row for row in rows},
            'totals_uniform': {f'{row["multiple"]}x': row for row in rows if row['distribution'] == 'uniform'}}, problems, gaps


def _check_snapshot_budget_points(program, requests, full, block, block_state, denoise):
    rows, problems = [], []
    for multiple in (1, 3):
        budget = full * multiple
        result = cache_strategy.evaluate(program, requests, budget, declared_block=(block, denoise))
        rule = result['block_snapshot_greedy']
        profile = {row['length']: row['per_step_work'] for row in result['profile']}

        def work_for(target):
            if target in rule['policy']:
                return 0
            best = max((length for length in rule['policy'] if length <= target), default=0)
            work = profile[target] * (target - best)
            above = min((length for length in rule['policy'] if length > target), default=None)
            if above is not None:
                work = min(work, profile[target] * denoise * min(block, above - target))
            return work

        if not rule['policy'] and budget >= block_state:
            problems.append(f'{multiple}x: the rule stored nothing although the {budget}-byte budget holds a {block_state}-byte block state; an empty policy matches every other assertion here vacuously')
        if any(length % block for length in rule['policy']):
            problems.append(f'{multiple}x: stored lengths {rule["policy"]} are not multiples of {block}')
        if rule['bytes'] > budget:
            problems.append(f'{multiple}x: rule stores {rule["bytes"]} over the {budget}-byte budget')
        recomputed = sum(work_for(target) for target, _count in requests)
        if recomputed != rule['replay_work']:
            problems.append(f'{multiple}x: reported work {rule["replay_work"]} != recomputation {recomputed} for policy {rule["policy"]}')
        branch = []
        for target, _count in requests:
            if target in rule['policy']:
                continue
            best = max((length for length in rule['policy'] if length <= target), default=0)
            above = min((length for length in rule['policy'] if length > target), default=None)
            if above is not None and profile[target] * denoise * min(block, above - target) < profile[target] * (target - best):
                branch.append(target)
        if branch:
            single_rule = cache_strategy.evaluate(program, requests, budget, declared_block=(block, 1))['block_snapshot_greedy']
            if single_rule['policy'] == rule['policy'] and single_rule['replay_work'] >= rule['replay_work']:
                problems.append(f'{multiple}x: targets {branch} are served by redoing {denoise} denoise passes, but the same policy reports {single_rule["replay_work"]} work at one pass as {rule["replay_work"]} at {denoise}: the pass count is not charged')
        cuts = [target for target, _count in requests if any(length > target for length in rule['policy'])]
        rows.append({'multiple': multiple, 'budget': budget,
                     'requests': [{'target': t, 'count': c} for t, c in requests],
                     'policy': rule['policy'], 'bytes': rule['bytes'],
                     'replay_work': rule['replay_work'], 'cut_requests': cuts,
                     'denoise_branch_targets': branch})
    return rows, problems


def _check_declared_block_contracts(program, x, horizon, requests, rows, full, block, denoise):
    problems = []
    classified = cache_strategy.classify(program, horizon, block=(block, denoise))
    if classified['program_class'] != cache_strategy.BLOCK_TRUNCATED:
        problems.append(f'classify reports {classified["program_class"]!r} for a declared block, not {cache_strategy.BLOCK_TRUNCATED!r}')
    record = classified.get('block') or {}
    if record.get('grain') != block or record.get('denoise_steps') != denoise:
        problems.append(f'the plan records block {record.get("grain")!r}/denoise {record.get("denoise_steps")!r}, not {block}/{denoise}')
    if not record.get('truncation') or f'{denoise}' not in record['truncation']:
        problems.append('the plan does not record that one truncation redoes the declared denoising steps')
    if cache_strategy.classify(program, horizon)['program_class'] == cache_strategy.BLOCK_TRUNCATED:
        problems.append('classify reports the block class without a declared block')
    cache_strategy.assert_block_boundary(block, block)
    for label, call in (
        (f'a cut at {block + 1} was accepted although the block is {block}', lambda: cache_strategy.assert_block_boundary(block + 1, block)),
        ('the replay path costed a stored state off the block grid instead of refusing it', lambda: cache_strategy._replay_block([block + 1], block, {block: 1}, block, denoise)),
    ):
        try:
            call()
        except cache_strategy.BlockBoundaryViolation:
            pass
        else:
            problems.append(label)
    truncation = cache_strategy.truncation_plan(block - 1, block, denoise)
    if truncation != {'cut_to': 0, 'denoise_steps': denoise}:
        problems.append(f'truncation_plan({block - 1}) is {truncation}, not a cut to 0 that redoes {denoise} steps')
    if cache_strategy.truncation_plan(block, block, denoise)['denoise_steps'] != 0:
        problems.append('a request already on the block grid was charged denoising steps')
    declared = cache_strategy.evaluate(program, requests, full, declared_block=(block, denoise))
    if declared.get('program_class') != cache_strategy.BLOCK_TRUNCATED:
        problems.append(f'a declared block geometry classified the program as {declared.get("program_class")!r}, not {cache_strategy.BLOCK_TRUNCATED!r}')
    if 'block_snapshot_greedy' not in declared.get('comparison', {}):
        problems.append('the block rule is missing from the comparison table at a declared block')
    if 'block_snapshot_greedy' in cache_strategy.evaluate(program, requests, full).get('comparison', {}):
        problems.append('the block rule reports at a request set with no declared block')
    for point in rows:
        listed = cache_strategy.evaluate(program, requests, point['budget'], declared_block=(block, denoise))['comparison'].get('block_snapshot_greedy')
        if listed is None:
            problems.append(f'{point["multiple"]}x: the comparison table has no block rule, so nothing with a budget to check is being reported')
            continue
        if listed['bytes'] > point['budget']:
            problems.append(f'{point["multiple"]}x: table entry stores {listed["bytes"]} over a {point["budget"]}-byte budget')
        if listed['policy'] != point['policy']:
            problems.append(f'{point["multiple"]}x: table policy {listed["policy"]} differs from the rule reading {point["policy"]}')

    program.declare_block(block)
    declared_plan = program.retention(horizon)
    if declared_plan['recoverability'] != cache_strategy.BLOCK_TRUNCATED:
        problems.append(f'a declared grain left retention at {declared_plan["recoverability"]!r}')
    if declared_plan.get('block') != block or declared_plan.get('block_source') != 'declared':
        problems.append(f'retention records block {declared_plan.get("block")!r}/{declared_plan.get("block_source")!r}, not {block}/declared')
    program.reset()
    for position in range(horizon):
        program.append(x[position:position + 1].contiguous(), allow_unverified_numerics=True)
    program.truncate(block)
    if program.position != block:
        problems.append(f'a declared-grain cut to {block} left the plan at {program.position}')
    for position in range(block, horizon):
        program.append(x[position:position + 1].contiguous(), allow_unverified_numerics=True)
    try:
        program.truncate(block + 1)
    except ValueError as exc:
        if f'blocks of {block}' not in str(exc) or 'block boundary' not in str(exc):
            problems.append(f'the off-grid refusal does not name the block it landed in: {exc}')
    else:
        problems.append(f'the plan accepted a cut to {block + 1} under a declared grain of {block}')
    return problems


def block_snapshot_row(*, cases, dtype, length, inputs_fn, build_fn):
    from transformers import DiffusionGemmaConfig

    canvas = DiffusionGemmaConfig().canvas_length
    denoise = 48
    name, factory, d, _manual, _tolerance = next(case for case in cases if case[0] == 'gpt2_kv')
    model = factory().to(dtype).eval()
    horizon = length
    block = length // 3
    x = inputs_fn(d, horizon)
    program, _ = build_fn(model, x, horizon)
    requests = ((block + block // 2, 1), (block * 3, 1))
    full = derive(program, horizon)['retained_state_bytes']
    block_state = derive(program, block)['retained_state_bytes']
    rows, problems = _check_snapshot_budget_points(program, requests, full, block, block_state, denoise)

    cut_denoise = 2
    cut_requests = ((block - 2, 1), (block, 1))
    cut_eval = cache_strategy.evaluate(program, cut_requests, full * 3, declared_block=(block, cut_denoise))
    cut_rule = cut_eval['block_snapshot_greedy']
    cut_prof = {row['length']: row['per_step_work'] for row in cut_eval['profile']}
    cut_branch = [
        target for target, _count in cut_requests
        if target not in cut_rule['policy']
        and (above := min((l for l in cut_rule['policy'] if l > target), default=None)) is not None
        and cut_prof[target] * cut_denoise * min(block, above - target)
            < cut_prof[target] * (target - max((l for l in cut_rule['policy'] if l <= target), default=0))
    ]
    if not cut_branch:
        problems.append(f'cut-and-redenoise branch never triggered for requests={cut_requests}, policy={cut_rule["policy"]}')
    else:
        cut_single = cache_strategy.evaluate(program, cut_requests, full * 3, declared_block=(block, 1))['block_snapshot_greedy']
        if cut_single['policy'] == cut_rule['policy'] and cut_single['replay_work'] >= cut_rule['replay_work']:
            problems.append(f'cut-and-redenoise pass count not charged: denoise=1 work {cut_single["replay_work"]} >= denoise={cut_denoise} work {cut_rule["replay_work"]}')

    problems.extend(_check_declared_block_contracts(program, x, horizon, requests, rows, full, block, denoise))
    synthetic = {90: 1}
    one_pass = cache_strategy._replay_block([96], 90, synthetic, block, 1)
    full_passes = cache_strategy._replay_block([96], 90, synthetic, block, denoise)
    if one_pass != 96 - 90:
        problems.append(f'cut charge with one denoising pass is {one_pass}, not the {96 - 90} tokens it redoes')
    if full_passes != min(90, denoise * (96 - 90)):
        problems.append(f'cut charge with {denoise} passes is {full_passes}, not the cheaper of 90 forward tokens and {denoise} x {96 - 90} redone ones')
    return {'case': name, 'family_canvas': canvas, 'block': block,
            'denoise_passes': denoise, 'horizon': horizon, 'points': rows,
            'cut_charge': {'one_pass': one_pass, f'{denoise}_passes': full_passes,
                           'forward_from_zero': 90}}, problems
