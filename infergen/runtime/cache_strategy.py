from __future__ import annotations

import math

from infergen.compiler.analysis.cache_plan import derive

TRUNCATABLE = 'truncatable'
LENGTH_BOUND = 'length_bound'
REPLAY_ONLY = 'replay_only'
BLOCK_TRUNCATED = 'block_truncatable'
BLOCK_TOKENS = 16

class BlockBoundaryViolation(ValueError):
    pass

def _is_int(value, low=1):
    return isinstance(value, int) and not isinstance(value, bool) and value >= low

def block_shape(block):
    if block is None:
        return None
    try:
        block_size, denoise = block
    except (TypeError, ValueError):
        raise ValueError(f'a block shape is (block_size, denoise_passes), not {block!r}') from None
    for name, value in (('block_size', block_size), ('denoise_passes', denoise)):
        if not _is_int(value):
            raise ValueError(f'a block shape is (block_size, denoise_passes) as positive integers, not {block!r} ({name} is {value!r})')
    return block_size, denoise

def assert_block_boundary(length, block_size):
    if not _is_int(length, 0):
        raise BlockBoundaryViolation(f'stored length {length!r} is not a token count')
    if length % block_size:
        raise BlockBoundaryViolation(
            f'stored length {length} is not a multiple of the block ({block_size}): a block-truncatable '
            f'program can only be cut to a block boundary, because a cut lands inside a block and that block is denoised again')
    return length

def truncation_plan(length, block_size, denoise):
    if not _is_int(block_size):
        raise ValueError(f'a block grain is a positive integer, not {block_size!r}')
    if denoise is None:
        raise ValueError('the denoising step count is not in the capture plan, so a cut cannot be priced; the family has to declare it (classify(..., block=...))')
    if not _is_int(length, 0):
        raise BlockBoundaryViolation(f'request length {length!r} is not a token count')
    boundary = length - length % block_size
    return {'cut_to': boundary, 'denoise_steps': 0 if boundary == length else denoise}

def _block_record(declared, source=None):
    if declared is None:
        return None
    block_size, denoise = declared
    boundary = f'a stored state may be cut only to a multiple of {block_size}'
    record = {'grain': block_size, 'denoise_steps': denoise, 'priced': denoise is not None}
    if source is not None:
        record['source'] = source
    if denoise is None:
        record['boundary'] = boundary
        record['truncation'] = 'one truncation redoes the block it lands in, but the graph does not carry the denoising step count, so the cost is unpriced until the family declares it'
    else:
        record['boundary'] = f'{boundary}; one cut redoes up to one block, i.e. {denoise} denoising steps'
        record['truncation'] = f'one truncation redoes {denoise} denoising steps over the block it lands in'
    return record

def classify(program, committed=None, block=None):
    declared = block_shape(block)
    mode = program.describe()['mode'] if hasattr(program, 'describe') else 'derived'
    if mode != 'derived':
        return {'mode': mode, 'committed': committed, 'items': [], 'program_class': REPLAY_ONLY,
                'truncatable_bytes': 0, 'length_bound_bytes': 0, 'length_bound_items': [], 'block': _block_record(declared),
                'reason': 'the program does not derive state, so nothing is stored to serve a request from and no stored prefix shortens a replay'}
    committed = (program.position or program.max_length or 1) if committed is None else committed
    plan, items = program.retention(committed), []
    for entry in plan['items']:
        rows = entry.get('frontier_rows')
        measures = sorted({m for m, _, _ in rows.values()}) if rows else []
        if entry.get('truncation') == 'block':
            cls, why = BLOCK_TRUNCATED, f'commits whole blocks of {plan["block"]} rows; a cut at a block boundary is exact, and a request inside a block costs one commit of the block below it'
        elif entry['truncatable']:
            assert measures, 'a truncatable item must name the operand demands it keeps'
            cls, why = TRUNCATABLE, f'position-addressed history rows (operand demand: {", ".join(measures)}); the rows a shorter prefix reads are held here'
        else:
            cls = LENGTH_BOUND
            why = entry.get('not_truncatable_because') or (
                f'rows positioned from the newest row back (operand demand: {", ".join(measures)}); a shorter prefix reads the last rows of its own window, and rows evicted at {committed} are gone' if rows else
                'scan accumulator: the increments it folded away are not kept, so the state at a shorter prefix is not this state minus a tail')
        items.append({'item': entry['item'], 'kind': entry['kind'], 'class': cls, 'bytes': entry['retained_bytes'], 'why': why})
    graph_block = plan.get('block') if plan.get('recoverability') == BLOCK_TRUNCATED else None
    if graph_block is not None and not _is_int(graph_block):
        raise ValueError(f'the capture commits a block of {graph_block!r} rows, which is not a positive integer grain; a block class cannot be reported from it')
    if declared is not None and graph_block is not None and declared[0] != graph_block:
        raise ValueError(f'declared block grain {declared[0]} disagrees with the block the capture commits ({graph_block}); one of the two is not this program')
    if graph_block is not None and isinstance(committed, int) and committed % graph_block:
        raise BlockBoundaryViolation(
            f'the stored canvas is {committed} rows, which is not a whole number of {graph_block}-row blocks; '
            f'the class cannot round it to {committed - committed % graph_block} without pricing a cut the capture never committed')
    block_source = (('graph' if declared is None else (plan.get('block_source') or 'graph'))
                    if graph_block is not None else ('declared' if declared is not None else None))
    if declared is None and graph_block is not None:
        declared = (graph_block, None)
    pcls = BLOCK_TRUNCATED if declared is not None else TRUNCATABLE if plan['truncatable'] else LENGTH_BOUND
    reasons = {
        BLOCK_TRUNCATED: f'the family appends across blocks and rewrites inside one, so a stored state serves a shorter request only by cutting to a block boundary; the cut redoes that block, which is what `block.denoise_steps` records (block grain from {block_source})',
        TRUNCATABLE: 'every retained item can be cut back, so any stored state serves any shorter prefix, for the one token a cut back leaves to rewrite',
        LENGTH_BOUND: 'at least one item holds rows positioned from the newest row back or an accumulator whose increments are discarded, so a stored state cannot be cut back to a shorter request; requests at or above a stored length are still served by continuing forward from the nearest stored length below',
    }
    return {
        'mode': mode, 'committed': committed, 'items': items, 'program_class': pcls,
        'block': _block_record(declared, block_source), 'block_source': block_source,
        'truncatable_bytes': sum(i['bytes'] for i in items if i['class'] == TRUNCATABLE),
        'block_truncatable_bytes': sum(i['bytes'] for i in items if i['class'] == BLOCK_TRUNCATED),
        'length_bound_bytes': sum(i['bytes'] for i in items if i['class'] == LENGTH_BOUND),
        'length_bound_items': plan['length_bound_items'], 'reason': reasons[pcls],
    }

def _candidate_rows(lengths, targets, steps, truncatable):
    return {l: [_replay([l], t, steps, truncatable) for t in targets] for l in lengths}

def _greedy_two_pass(lengths, budget, bytes_of, rows, weights, base):
    held, spent, work = _greedy_by_rows(lengths, budget, bytes_of, rows, weights, base, per_byte=False)
    for drop in list(held):
        other, other_spent, other_work = _greedy_by_rows(
            [l for l in lengths if l != drop], budget, bytes_of, rows, weights, base, per_byte=False)
        if (other_work, other_spent) < (work, spent):
            held, spent, work = other, other_spent, other_work
    return held, spent, work

def _greedy_by_rows(lengths, budget, bytes_of, rows, weights, base, per_byte):
    current, chosen, spent = list(base), [], 0
    while True:
        pick = None
        for length in lengths:
            if length in chosen or (need := bytes_of(length)) <= 0 or spent + need > budget:
                continue
            row = rows[length]
            saved = sum(w * (now - after) for w, now, after in zip(weights, current, row) if after < now)
            if saved <= 0:
                continue
            rank = (saved / need, saved) if per_byte else (saved, saved / need)
            if pick is None or rank > pick[0]:
                pick = (rank, length, need, row)
        if pick is None:
            break
        _, length, need, row = pick
        chosen.append(length)
        spent += need
        current = [after if after < now else now for now, after in zip(current, row)]
    return sorted(chosen), spent, sum(w * v for w, v in zip(weights, current))

def _replay(policy_lengths, target, steps, truncatable):
    if target in policy_lengths:
        return 0
    best = max((l for l in policy_lengths if l < target), default=0)
    work = steps.get(target, 0) * (target - best)
    return min(work, steps.get(target, 0)) if truncatable and any(l > target for l in policy_lengths) else work

def _replay_block(policy_lengths, target, steps, block, denoise):
    for length in policy_lengths:
        assert_block_boundary(length, block)
    if target in policy_lengths:
        return 0
    best = max((l for l in policy_lengths if l <= target), default=0)
    work = steps.get(target, 0) * (target - best)
    above = min((l for l in policy_lengths if l > target), default=None)
    return work if above is None else min(work, steps.get(target, 0) * denoise * min(block, above - target))

def _pareto(entries):
    kept, floor = [], math.inf
    for entry in sorted(entries, key=lambda row: (row[0], row[1])):
        if entry[1] < floor:
            kept.append(entry)
            floor = entry[1]
    return kept

def _knapsack(candidates, budget, value_of, bytes_of):
    front = [(0, 0, ())]
    for length in candidates:
        need, gain = bytes_of(length), value_of(length)
        if gain > 0:
            front = _pareto(front + [(s + need, ng - gain, c + (length,))
                                     for s, ng, c in front if s + need <= budget])
    best = min(front, key=lambda row: (row[1], row[0]))
    return -best[1], best[0], best[2]

def _greedy_grouped(candidates, budget, bytes_of, total, *, per_byte=False):
    chosen, spent = {}, 0
    work = total(chosen)
    while True:
        pick = None
        for prefix, length in candidates:
            if length in chosen.get(prefix, ()) or (need := bytes_of(length)) <= 0 or spent + need > budget:
                continue
            grown = {k: list(v) for k, v in chosen.items()}
            grown.setdefault(prefix, []).append(length)
            candidate = total(grown)
            saved = work - candidate
            if saved > 0:
                rank = saved / need if per_byte else (saved, saved / need)
                if pick is None or rank > pick[0]:
                    pick = (rank, prefix, length, need, candidate)
        if pick is None:
            break
        _, prefix, length, need, work = pick
        chosen.setdefault(prefix, []).append(length)
        spent += need
    return chosen, spent, work

def _truncatable_rows(targets, weights, steps, bytes_of, budget):
    for largest in range(1, targets[-1] + 1):
        if (need := bytes_of(largest)) > budget:
            continue
        shorter = [t for t in targets if t < largest]
        work = (sum(weights[t] * steps.get(t, 0) for t in shorter)
                + sum(weights[t] * steps.get(t, 0) * (t - largest) for t in targets if t > largest))
        saved, spent, chosen = _knapsack(shorter, budget - need, lambda t: weights[t] * steps.get(t, 0), bytes_of)
        yield need + spent, work - saved, tuple(sorted(chosen + (largest,)))

def _length_bound_rows(targets, weights, steps, bytes_of, budget):
    frontier = {0: [(0, 0, ())]}
    for target in range(1, targets[-1] + 1):
        own, pool = bytes_of(target), []
        for prev, rows in frontier.items():
            if prev < target:
                between = sum(weights[t] * (t - prev) * steps.get(t, 0) for t in targets if prev <= t < target)
                pool.extend((s + own, w + between, c + (target,)) for s, w, c in rows if s + own <= budget)
        if pool:
            frontier[target] = _pareto(pool)
    for target, rows in frontier.items():
        tail = sum(weights[t] * (t - target) * steps.get(t, 0) for t in targets if t > target)
        for spent, work, chosen in rows:
            yield spent, work + tail, chosen

def _place_truncatable(targets, weights, steps, bytes_of, budget):
    rows = [(w, s, p) for s, w, p in _truncatable_rows(targets, weights, steps, bytes_of, budget)]
    unserved = sum(weights[t] * steps.get(t, 0) * t for t in targets)
    best = min(rows, key=lambda r: r[0]) if rows else None
    return (unserved, 0, ()) if best is None or unserved < best[0] else best

def _place_length_bound(targets, weights, steps, bytes_of, budget):
    return min(((w, s, p) for s, w, p in _length_bound_rows(targets, weights, steps, bytes_of, budget)),
               key=lambda r: r[0])

def _group_frontier(targets, weights, steps, bytes_of, budget, truncatable):
    if not targets:
        return [(0, 0, ())]
    if truncatable:
        rows = list(_truncatable_rows(targets, weights, steps, bytes_of, budget))
        rows.append((0, sum(weights[t] * steps.get(t, 0) * t for t in targets), ()))
        return _pareto(rows)
    return _pareto(_length_bound_rows(targets, weights, steps, bytes_of, budget))

def _combine_frontiers(per_group, budget):
    running = [(0, 0, ())]
    for rows in per_group:
        running = _pareto([(s + n, w + c, ch + (p,))
                           for s, w, ch in running for n, c, p in rows if s + n <= budget])
    best = min(running, key=lambda row: (row[1], row[0]))
    return best[1], best[0], list(best[2])

class _LruCache:
    def __init__(self, budget, bytes_of):
        self.budget, self.bytes_of = budget, bytes_of
        self.held, self.admitted, self.used = [], {}, 0

    def touch(self, key):
        if key not in self.held:
            return False
        self.held.remove(key)
        self.held.append(key)
        return True

    def insert(self, prefix, length, need):
        while self.held and self.used + need > self.budget:
            dp, dl = self.held.pop(0)
            self.used -= self.bytes_of(dl)
            self.admitted[dp].remove(dl)
        self.held.append((prefix, length))
        self.used += need
        self.admitted.setdefault(prefix, []).append(length)
        self.admitted[prefix].sort()

    def admit(self, prefix, length):
        if self.touch((prefix, length)) or (need := self.bytes_of(length)) > self.budget:
            return False
        self.insert(prefix, length, need)
        return True

def _online_block_admission(arrivals, steps, bytes_of, budget, truncatable,
                            block=BLOCK_TOKENS, also_arrived=False):
    lru, work = _LruCache(budget, bytes_of), 0
    for prefix, target in arrivals:
        work += _replay(lru.admitted.get(prefix, []), target, steps, truncatable)
        base_len = target - target % block
        if base_len > 0 and lru.admit(prefix, base_len) and also_arrived and target != base_len:
            lru.admit(prefix, target)
    return work, lru.used, lru.admitted

def _online_auto_admission(arrivals, steps, bytes_of, budget, truncatable,
                           block=BLOCK_TOKENS, also_arrived=True):
    lru, work = _LruCache(budget, bytes_of), 0
    for prefix, target in arrivals:
        before = _replay(lru.admitted.get(prefix, []), target, steps, truncatable)
        work += before
        base_len = target - target % block
        cands = [base_len, target] if also_arrived and target != base_len else [base_len]
        best = None
        for length in cands:
            if length <= 0 or lru.touch((prefix, length)) or (need := bytes_of(length)) > budget:
                continue
            saved = before - _replay(sorted(set(lru.admitted.get(prefix, ())) | {length}), target, steps, truncatable)
            if saved > 0 and (best is None or (saved, -need) > (best[0], -best[2])):
                best = (saved, length, need)
        if best is not None:
            lru.insert(prefix, best[1], best[2])
    return work, lru.used, lru.admitted

def _normalize_requests(requests):
    seen, order, arrivals = {}, [], []
    for entry in requests:
        if len(entry) not in (2, 3):
            raise ValueError(f'a request is (target_length, count) or (prefix, target_length, count), not {len(entry)} fields')
        prefix, target, count = (None, *entry) if len(entry) == 2 else entry
        if not _is_int(target):
            raise ValueError(f'a target length is a positive integer, not {target!r}')
        if not _is_int(count):
            raise ValueError(f'a request count is a positive integer, not {count!r}')
        if prefix not in seen:
            seen[prefix] = {}
            order.append(prefix)
        seen[prefix][target] = seen[prefix].get(target, 0) + count
        arrivals.extend([(prefix, target)] * count)
    if not order:
        raise ValueError('an empty request multiset has no placement to compare')
    return [(p, sorted(seen[p]), seen[p]) for p in order], len(order) == 1, arrivals

def evaluate(program, requests, budget, declared_block=None):
    groups, unified, arrivals = _normalize_requests(requests)
    if declared_block is not None and not (unified and groups[0][0] is None):
        raise ValueError('a declared block geometry applies to one program and one request '
                         'multiset, not to requests that continue different prefixes')
    if unified and groups[0][0] is None:
        return _evaluate_single(program, groups[0][1], groups[0][2], budget, arrivals, declared_block)
    return _evaluate_grouped(program, groups, budget, arrivals)

def _profile_program(program, longest, *, declared_block=None, include_split=False):
    classified = classify(program, block=declared_block)
    if classified['program_class'] == REPLAY_ONLY:
        raise ValueError(f'a {classified["mode"]} program derives no state, so there is nothing '
                         'to place and no placement rule to compare')
    rows, by_length, steps = [], {}, {}
    for length in range(1, longest + 1):
        plan = derive(program, length)
        row = {'length': length, 'bytes': plan['retained_state_bytes'], 'peak_bytes': plan['peak_state_bytes'],
               'per_step_work': plan['per_step_work'], 'bounded': plan['bounded_state']}
        if include_split:
            row['kv_bytes'], row['recurrent_bytes'] = plan['retained_kv_bytes'], plan['retained_recurrent_bytes']
        rows.append(row)
        by_length[length], steps[length] = row, row['per_step_work']
    return classified, rows, by_length, steps

def _eval_header(classified, truncatable, budget, budget_basis, requests, profile, no_cache_pol, no_cache_work, **extra):
    return {
        'program_class': classified['program_class'], 'committed': classified['committed'],
        'truncatable': truncatable, 'truncatable_bytes': classified['truncatable_bytes'],
        'length_bound_items': classified['length_bound_items'], 'budget': budget,
        'budget_basis': budget_basis, **extra, 'requests': requests, 'profile': profile,
        'no_cache': {'policy': no_cache_pol, 'bytes': 0, 'replay_work': no_cache_work},
    }

def _rule(policy, bytes_, work, basis, **extra):
    return {'policy': policy, 'bytes': bytes_, 'replay_work': work, 'basis': basis, **extra}

def _online_rules(arrivals, steps, bytes_of, budget, truncatable, *, grouped, include_auto=False):
    sc = ' across all prefixes' if grouped else ''
    fmt = (lambda h: {k: sorted(v) for k, v in h.items()}) if grouped else (lambda h: sorted(h.get(None, ())))
    specs = [
        ('online_lru', _online_block_admission(arrivals, steps, bytes_of, budget, truncatable, block=1),
         f'admit on arrival, evict least-recently-arrived{sc} until the state fits; never consults a length that has not arrived'),
        ('block_lru', _online_block_admission(arrivals, steps, bytes_of, budget, truncatable),
         f'admit the block-aligned prefix of each arrival, evict the least-recently-arrived block{sc} until it fits; never consults a length that has not arrived'),
        ('block_lru_dual', _online_block_admission(arrivals, steps, bytes_of, budget, truncatable, also_arrived=True),
         f'admit both the block-aligned prefix and the arrived length of each request, evict the least-recently-arrived state{sc} until each fits; still never consults a length that has not arrived'),
    ]
    if include_auto:
        specs.append(('auto_online', _online_auto_admission(arrivals, steps, bytes_of, budget, truncatable),
                      "admit, on each arrival, the state the arrival makes reachable that saves the most replay work on that arrival alone, evicting the least-recently-arrived state until it fits; `auto`'s ranking with no multiset to rank over"))
    return {name: _rule(fmt(h), b, w, basis) for name, (w, b, h), basis in specs}

def _check_exact(label, charged, expected_work, charged_bytes, expected_bytes):
    if charged != expected_work:
        raise AssertionError(f'{label} optimum {expected_work} disagrees with the cost of its own policy {charged}')
    if charged_bytes != expected_bytes:
        raise AssertionError(f'{label} bytes {expected_bytes} disagree with the sum over its own policy {charged_bytes}')

def _build_comparison(result, rule_names, optimal_work, request_count, served_fn, note, *, prefix_count=None):
    comp = {'request_count': request_count, **({'prefix_count': prefix_count} if prefix_count is not None else {})}
    for name in rule_names:
        r = result[name]
        comp[name] = {
            'replay_work': r['replay_work'], 'bytes': r['bytes'], 'policy': r['policy'],
            'excess_over_exact': r['replay_work'] - optimal_work, 'served': served_fn(r['policy']),
            'ratio_over_exact': round(r['replay_work'] / optimal_work, 4) if optimal_work else None,
        }
    comp['note'] = note
    return comp

def _evaluate_single(program, targets, weights, budget, arrivals, declared_block=None):
    classified, rows, by_length, steps = _profile_program(
        program, targets[-1], declared_block=declared_block, include_split=True)
    truncatable = classified['program_class'] == TRUNCATABLE
    block = ((classified['block']['grain'], classified['block']['denoise_steps'])
             if classified['program_class'] == BLOCK_TRUNCATED and classified.get('block') else None)
    bytes_of = lambda length: by_length[length]['bytes']
    total = lambda policy: sum(weights[t] * _replay(policy, t, steps, truncatable) for t in targets)
    all_lengths = list(range(1, targets[-1] + 1))
    weights_list = [weights[t] for t in targets]
    base = [_replay([], t, steps, truncatable) for t in targets]
    rows_all = _candidate_rows(all_lengths, targets, steps, truncatable)
    result = _eval_header(
        classified, truncatable, budget,
        'retained_state_bytes of each stored state, counted once per stored length, in the same unit the retention plan reports',
        [{'target': t, 'count': weights[t]} for t in targets], rows, [], total([]),
    )
    blocks = sorted({t - t % 16 for t in targets if t - t % 16 > 0}, reverse=True)
    radix, radix_bytes = [], 0
    for length in blocks:
        if radix_bytes + (need := bytes_of(length)) <= budget:
            radix.append(length)
            radix_bytes += need
    result['block_radix'] = _rule(sorted(radix), radix_bytes, total(radix),
                                  'block-aligned lengths (16 tokens) admitted newest-first while the measured bytes fit')
    for key, cands, cand_rows, per_byte, basis in (
        ('density_greedy', list(targets), rows_all, True, 'greedy on marginal saved replay work per stored byte'),
        ('integer_greedy', all_lengths, rows_all, True,
         'every integer length is a candidate, admitted by saved replay work per byte; the same ranking as `density_greedy` and the same candidate set as `auto`, so a pairwise difference isolates one of the two'),
        ('block_restore', blocks, _candidate_rows(blocks, targets, steps, truncatable), False,
         'block-aligned lengths (16 tokens) admitted by saved replay work; the same grid as `block_radix` with the admission order swapped, so a difference between the two is the order and a difference against `integer_greedy` is the grid'),
    ):
        pol, bts, _ = _greedy_by_rows(cands, budget, bytes_of, cand_rows, weights_list, base, per_byte)
        result[key] = _rule(sorted(pol), bts, total(pol), basis)
    if block is not None:
        block_size, denoise = block_shape(block)
        total_block = lambda p: sum(weights[t] * _replay_block(p, t, steps, block_size, denoise) for t in targets)
        chosen, held_bytes, _ = _greedy_grouped(
            [(None, l) for l in range(block_size, targets[-1] + 1, block_size)],
            budget, bytes_of, lambda p: total_block(sorted(p.get(None, ()))), per_byte=True)
        held = sorted(chosen.get(None, ()))
        result['block_snapshot_greedy'] = _rule(
            held, held_bytes, total_block(held),
            f'block boundaries of {block_size} tokens, greedy on marginal saved replay work per stored byte, with a cut charged {denoise} denoising passes over the tokens it redoes',
            block_size=block_size, denoise_passes=denoise)
    result.update(_online_rules(arrivals, steps, bytes_of, budget, truncatable, grouped=False, include_auto=True))
    auto_held, auto_bytes, auto_work = _greedy_two_pass(
        [l for l in all_lengths if bytes_of(l) <= budget], budget, bytes_of, rows_all, weights_list, base)
    result['auto'] = _rule(
        auto_held, auto_bytes, auto_work,
        'greedy admission ranked by the replay work each state saves over every integer length, followed by one drop-and-refill pass per admitted length; the ranking is the savings in its own unit, not per stored byte, because on a class that can cut back one long state covers every shorter request and its per-byte density understates that')
    if truncatable:
        optimal_work, optimal_bytes, optimal_policy = _place_truncatable(targets, weights, steps, bytes_of, budget)
        basis = 'enumerates the largest stored length over every integer candidate, then a 0/1 knapsack over the shorter request lengths for the exact hits that still fit; a cut-back state serves a shorter request for one replayed token, so this is the minimum among placements fixed for the whole multiset -- an online rule admits and evicts as requests arrive and is not bounded by it'
    else:
        optimal_work, optimal_bytes, optimal_policy = _place_length_bound(targets, weights, steps, bytes_of, budget)
        basis = 'shortest path over every integer candidate length with the Pareto frontier of (bytes, replay work) kept per length; a request is served by the nearest stored length below it, and this is the minimum among placements fixed for the whole multiset -- an online rule admits and evicts as requests arrive and is not bounded by it'
    charged = total(list(optimal_policy))
    _check_exact('placement', charged, optimal_work, sum(bytes_of(l) for l in optimal_policy), optimal_bytes)
    result['exact'] = _rule(sorted(optimal_policy), optimal_bytes, charged, basis)
    rule_names = ['no_cache', 'block_radix', 'density_greedy', 'auto', 'online_lru',
                  'auto_online', 'block_lru', 'block_lru_dual', 'exact', 'integer_greedy', 'block_restore']
    if 'block_snapshot_greedy' in result:
        rule_names.append('block_snapshot_greedy')
    result['comparison'] = _build_comparison(
        result, rule_names, optimal_work, sum(weights.values()),
        lambda pol: sum(weights[t] for t in targets if any(s <= t or (truncatable and s > t) for s in pol)),
        'every rule is measured by the same function on one profiled length set, one recoverability class and one byte budget; a ratio of 1.0 means the rule reached the optimum on these requests, which is a property of these requests and not of the rule',
    )
    return result

def _evaluate_grouped(program, groups, budget, arrivals):
    classified, rows, by_length, steps = _profile_program(program, max(ts[-1] for _, ts, _ in groups))
    truncatable = classified['program_class'] == TRUNCATABLE
    bytes_of = lambda length: by_length[length]['bytes']
    total = lambda pp: sum(w[t] * _replay(sorted(pp.get(p, ())), t, steps, truncatable)
                           for p, ts, w in groups for t in ts)
    frontiers = [_group_frontier(ts, w, steps, bytes_of, budget, truncatable) for _, ts, w in groups]
    optimal_work, optimal_bytes, optimal_policy = _combine_frontiers(frontiers, budget)
    charged = total({p: pol for (p, _, _), pol in zip(groups, optimal_policy)})
    _check_exact('grouped', charged, optimal_work, sum(bytes_of(l) for pol in optimal_policy for l in pol), optimal_bytes)
    blocks = sorted({t - t % 16 for _, ts, _ in groups for t in ts if t - t % 16 > 0}, reverse=True)
    radix, radix_bytes = {}, 0
    for length in blocks:
        for prefix, targets, _ in groups:
            if length <= targets[-1] and length not in radix.get(prefix, ()) and radix_bytes + (need := bytes_of(length)) <= budget:
                radix.setdefault(prefix, []).append(length)
                radix_bytes += need
    greedy, greedy_bytes, _ = _greedy_grouped(
        [(p, l) for p, ts, _ in groups for l in ts], budget, bytes_of, total, per_byte=True)
    result = _eval_header(
        classified, truncatable, budget,
        'retained_state_bytes of each stored state, counted once per (prefix, length); the budget is shared across prefixes',
        [{'prefix': p, 'target': t, 'count': w[t]} for p, ts, w in groups for t in ts], rows, {}, total({}),
        prefixes=[p for p, _, _ in groups],
    )
    result['block_radix'] = _rule({k: sorted(v) for k, v in radix.items()}, radix_bytes, total(radix),
                                  'block-aligned lengths (16 tokens) admitted newest-first while the measured bytes fit')
    result['density_greedy'] = _rule({k: sorted(v) for k, v in greedy.items()}, greedy_bytes, total(greedy),
                                     'greedy on marginal saved replay work per stored byte')
    result.update(_online_rules(arrivals, steps, bytes_of, budget, truncatable, grouped=True))
    auto_cands = [(p, l) for p, ts, _ in groups for l in range(1, ts[-1] + 1) if bytes_of(l) <= budget]
    auto_policy, auto_bytes, auto_work = _greedy_grouped(auto_cands, budget, bytes_of, total, per_byte=False)
    auto_charged = total(auto_policy)
    _check_exact('grouped auto', auto_charged, auto_work, sum(bytes_of(l) for pol in auto_policy.values() for l in pol), auto_bytes)
    result['auto'] = _rule({k: sorted(v) for k, v in auto_policy.items()}, auto_bytes, auto_charged,
                           'greedy admission over (prefix, length) pairs ranked by the replay work each state saves on its own group, under one shared byte budget')
    result['exact'] = _rule({p: sorted(pol) for (p, _, _), pol in zip(groups, optimal_policy)}, optimal_bytes, charged,
                            'one Pareto frontier of (bytes, replay work) per prefix, convolved over the shared budget; the minimum a planner with the whole workload in hand reaches')
    result['comparison'] = _build_comparison(
        result, ['no_cache', 'block_radix', 'density_greedy', 'auto', 'online_lru', 'block_lru', 'block_lru_dual', 'exact'],
        optimal_work, sum(sum(w.values()) for _, _, w in groups),
        lambda pol: sum(w[t] for p, ts, w in groups for t in ts
                        if any(s <= t or (truncatable and s > t) for s in pol.get(p, ()))),
        'every rule is measured by the same function on one profiled length set, one recoverability class and one budget shared across prefixes; a stored state serves only requests carrying its own prefix',
        prefix_count=len(groups),
    )
    return result
