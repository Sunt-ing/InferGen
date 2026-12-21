import math, operator
from infergen.compiler.analysis.ops import POINTWISE, Unsupported, _req
from infergen.compiler.analysis.stream_rules import stream_axis
from infergen.ir import state_rule

MOVEMENT = {
    'aten.view.default', 'aten._unsafe_view.default', 'aten.reshape.default', 'aten.permute.default',
    'aten.transpose.int', 'aten.unsqueeze.default', 'aten.squeeze.default', 'aten.squeeze.dim',
    'aten.t.default', 'aten.clone.default', 'aten.slice.Tensor', 'aten.select.int',
    'aten.detach.default', 'aten.contiguous.default', 'aten.expand.default',
}
BOOKKEEPING = {operator.getitem, operator.setitem}
BOOKKEEPING_TARGETS = {
    'aten.split.Tensor', 'aten.split_with_sizes.default', 'aten.unbind.int', 'aten.chunk.default',
    'aten.arange.default', 'aten.arange.start', 'aten.arange.start_step',
    'aten.as_tensor.default', 'aten.scalar_tensor.default',
}
WORK_KEYS = ('per_step_work', 'per_step_fused_arithmetic', 'per_step_movement', 'per_step_bookkeeping', 'per_step_elements')

def _elements(shape): return math.prod(int(size) for size in shape)

def _cost_class(node, kind):
    if (cc := state_rule(kind).cost_class) is not None: return cc
    target = str(node.target)
    return 'bookkeeping' if (node.target in BOOKKEEPING or target in BOOKKEEPING_TARGETS) else ('movement' if target in MOVEMENT else 'arithmetic')

def _fused_arithmetic(per_step, schedule):
    by_name, targets, consumers = {e['node']: e for e in per_step}, {}, {}
    for _, node, _, _ in schedule:
        targets[node.name] = str(node.target)
        for parent in node.all_input_nodes:
            consumers.setdefault(parent.name, []).append(node.name)
    total, fused = 0, set()
    for _, node, _, _ in schedule:
        entry = by_name.get(node.name)
        if entry is None or entry['cost'] != 'arithmetic' or node.name in fused: continue
        if targets[node.name] in POINTWISE:
            run, frontier = {node.name}, [node.name]
            while frontier:
                for name in consumers.get(frontier.pop(), ()):
                    if targets.get(name) in POINTWISE and name not in run and (o := by_name.get(name)) is not None and o['work'] == entry['work']:
                        run.add(name)
                        frontier.append(name)
            fused.update(run)
        total += entry['work']
    return total

def _per_step_shape(program, node):
    axis = program.plan_axis(node)
    return [1 if idx == axis or getattr(s, 'free_symbols', None) else int(s) for idx, s in enumerate(program.plan_shape(node))]

def _frontier_read_elements(region, program, committed):
    actors, total = {}, 0
    for front, (measure, count) in (getattr(program, 'demand', None) or {}).items():
        actors.setdefault(measure, []).append(front.name)
        axis = stream_axis(region, front)
        total += (committed if measure == 'prefix' else count) * math.prod(int(s) for i, s in enumerate(front.meta['val'].shape) if i != axis)
    return total, actors

def _measure_text(actors, committed):
    if not actors: return 'no retained operand'
    span = {'prefix': f'{committed} row(s)', 'window': 'the window', 'newest': '1 row'}
    return '; '.join(f'{m} {span[m]}: {", ".join(sorted(actors[m]))}' for m in ('prefix', 'window', 'newest') if actors.get(m))

def block_allocation(retention, block_rows):
    gained, rows, plan_rows, unblocked, blocked_bytes = {}, 0, 0, 0, 0
    for item in retention['items']:
        frontier_rows = item.get('frontier_rows') or {}
        unblocked += (item.get('retained_bytes') or 0) - sum(sz for _, _, sz in frontier_rows.values())
        for name, (_, held, size) in frontier_rows.items():
            if not size or not held: continue
            rounded = -(-held // block_rows) * block_rows
            rows, plan_rows, blocked_bytes = rows + rounded, plan_rows + held, blocked_bytes + rounded * (size // held)
            if rounded != held: gained[name] = rounded - held
    base = {'block_rows': block_rows, 'plan_rows': plan_rows, 'plan_bytes': retention['retained_bytes'],
            'gained_rows': gained, 'unblocked_bytes': unblocked}
    if not plan_rows:
        return base | {'rows': None, 'bytes': None, 'blocked_bytes': None, 'gained_total': None,
                       'basis': 'no retained operand is a row range, so paging would not re-block it'}
    return base | {'rows': rows, 'bytes': blocked_bytes + unblocked, 'blocked_bytes': blocked_bytes, 'gained_total': rows - plan_rows,
                   'basis': 'each retained row range rounded up to whole blocks and billed at its own row width; state with no rows is carried unrounded'}

def _kept_by(program, committed):
    try: return program.retention(committed)
    except AttributeError as missing:
        raise Unsupported('this plan has no retention() to price: a replay keeps only the raw input prefix, so its storage is committed rows of the captured input and its per-step work is one full Forward over that prefix') from missing

def _derive_replay(program, kept):
    n = kept['committed']
    plan_rows = n * _elements(tuple(program.input_shape))
    module_count, module_reason = program.module_elements(n) if hasattr(program, 'module_elements') else (None, 'this program has no static module counter')
    probe_length = getattr(getattr(program, 'example', None), 'shape', (None,))[0]
    measured, per_op_macs, mac_model = getattr(program, 'measured_macs', None), getattr(program, 'per_op_macs', {}), getattr(program, 'mac_model', None)
    ops_macs, model_macs = sum(per_op_macs.values()), sum(program.price_macs(n).values()) if mac_model else None
    at_probe = isinstance(measured, int) and measured and isinstance(probe_length, int) and int(n) == int(probe_length)
    if ops_macs and isinstance(measured, int) and measured:
        drift = abs(ops_macs - measured) / measured
        _req(drift <= 0.01, f'the op rules price this forward at {ops_macs} MACs while the same forward measured {measured} ({drift:.1%} apart); at the probe length the two describe one run, so a gap means an operand order or a rule is wrong and no price is reported')
    _req(not (model_macs is not None and at_probe and model_macs != measured),
         f'the fitted price model reads {model_macs} MACs at its own fitting length {probe_length} while the probe measured {measured}; a model that misses the point it was fitted to cannot be extrapolated and no price is reported')
    mac_like = getattr(program, 'mac_like', module_count)
    _req(not (mac_like is not None and at_probe and mac_like > measured),
         f'the static walk claims {mac_like} MACs at {probe_length} rows while the same forward measured {measured}; a count above the measurement is a double-count and no price is reported')
    if module_count is not None:
        wider, _ = program.module_elements(n + 1)
        widest, _ = program.module_elements(n + 2)
        _req(module_count >= plan_rows and (wider is None or wider > module_count),
             f'a static module count of {module_count} at {n} rows violates the two invariants a real forward obeys (at least the {plan_rows} prefix elements, and strictly more with one more row); the counter is wrong and no price is reported')
        _req(not ('attention elements' in (module_reason or '') and wider is not None and widest is not None and widest - 2 * wider + module_count <= 0),
             f'a static module count that grows linearly cannot be the cost of a forward with attention: at rows {n}/{n + 1}/{n + 2} it reads {module_count}/{wider}/{widest}, whose second difference is not positive; the T^2 term is missing and no price is reported')
    return {
        'committed': n, 'mode': 'replay', 'retained': kept['items'],
        'retained_state_bytes': kept['retained_bytes'], 'retained_kv_bytes': kept['retained_bytes'],
        'retained_recurrent_bytes': 0, 'growth': kept['growth'], 'plan_rows_elements': plan_rows,
        'module_elements': module_count, 'module_elements_model': module_reason,
        'module_macs_measured': measured, 'module_macs_ops': ops_macs or None,
        'cost_roles': {
            'module_elements': 'lower bound (leaf walk; no look inside a call)',
            'module_macs_ops': 'exact at the probe length (op rules over real operand shapes)' if per_op_macs else 'absent; the op probe did not run',
            'module_macs_measured': 'ground truth at the probe length (one counter run)' if measured else 'absent; no measurement was taken',
            'per_op_elements': 'a record of what ran, not a model',
            'module_macs_model': 'predicted at any length by per-op fits over four probe lengths' if mac_model else (getattr(program, 'mac_model_refusal', None) or 'absent; no model was fitted'),
            'across_lengths': 'predicted by `module_macs_model` only' if mac_model else 'not predicted by any of these',
        },
        'per_op_element_total': sum(getattr(program, 'per_op_elements', {}).values()) or None, 'module_macs_model': model_macs,
        'module_macs_fit_through': mac_model.get('__fit_through') if mac_model else None,
        'module_macs_verified_through': mac_model.get('__verified_through') if mac_model else None,
        'per_step_work': plan_rows + module_count if module_count is not None else plan_rows,
        'per_step_reads': plan_rows, 'per_step_bookkeeping': 0, 'recomputed_outputs': [],
        'work_model': "each step hands the committed prefix to the source Forward, so the rows it processes are 1, 2, ..., T and a whole prefix of T steps costs T(T+1)/2 rows -- quadratic in the length. Measured on the `prophetnet` pinned replay: totals 36 / 136 / 528 rows at T=8/16/32 (ratios 3.78 and 14.67), and a mutation that hands only the newest row reads 2.00 and is rejected. The module's internal arithmetic is on top of this and is not counted here",
        'basis': "a replay plan has no incremental schedule: its per-step work is the source module's own, and only its retained input prefix is priced here",
    }

def _step_accounting(region, kind, entry_program, detail, work, committed):
    acct = state_rule(kind).accounting
    if acct == 'bookkeeping': return 0, 0, work, 'coordinate or selection bookkeeping, no arithmetic on history'
    if acct == 'accumulator': return work, work, work, 'closed-form prefix update: one state buffer, read and rewritten in place, never a re-run of the prefix'
    if acct == 'history':
        held, actors = _frontier_read_elements(region, entry_program, committed)
        return held, held, work, f'one new row against {held} retained elements measured at prefix length {committed} ({_measure_text(actors, committed)}); old elements are read, never recomputed'
    if acct == 'frontier':
        front = detail['frontier']
        ret = sum(_elements(f.meta['val'].shape) for f in front)
        return work + ret, ret, work, f'solved from {len(front)} retained frontier value(s); the prefix behind them is not revisited'
    if acct == 'tensors':
        state = sum(t.numel() for t in entry_program.initialize())
        return work + state, state, work + state, 'recurrent transition: reads and rewrites carried tensors; work counts output elements, not transition FLOPs'
    if acct == 'row_ring':
        msg = (f'{len(detail["offsets"])} retained row(s) weighted by the kernel; the ring is what removes the recomputation of the prefix'
               if detail.get('offsets') else f'row retained {detail["offset"]} step(s) earlier; the retention ring is what removes the recomputation')
        return 0, 0, 0, msg
    return work, 0, work, 'token-local operator: output depends on the current row only'

def derive(program, committed=None, *, shape_check=True):
    committed = committed if committed is not None else (getattr(program, 'max_length', None) or 1)
    retention = _kept_by(program, committed)
    if getattr(program, 'schedule', None) == [] or not hasattr(program, 'region'):
        return _derive_replay(program, retention)
    region, schedule, per_step = program.region, program.schedule, []
    for kind, node, entry_program, detail in schedule:
        work = _elements(_per_step_shape(program, node))
        reads, reads_state, writes, basis = _step_accounting(region, kind, entry_program, detail, work, committed)
        per_step.append({'node': node.name, 'kind': kind, 'work': work, 'cost': _cost_class(node, kind),
                         'reads': reads, 'reads_state': reads_state, 'writes': writes, 'basis': basis})
    evictions = [
        {'item': base, 'kind': 'row_ring', 'rows': span, 'offsets_read': offs,
         'evicts_at': f'each step, the row older than offset {max(offs)} is released',
         'basis': f'no rule of {base} reads an offset beyond {max(offs)}'}
        for base, span in getattr(program, 'row_span', {}).items()
        for offs in [sorted({v for d in program.row_reads.values() if d['source'].name == base for v in (d.get('offsets') or (d['offset'],))})]
    ] + [
        {'item': node.name, 'kind': 'history_window', 'rows': band, 'offsets_read': list(range(band)),
         'evicts_at': f'at the end of each step, every retained row older than the newest {band} is released',
         'basis': f'the mask of {node.name} symbolically excludes every key older than {band} rows across the captured length domain and all leading axes'}
        for kind, node, ep, _ in schedule if kind == 'history' and (band := getattr(ep, 'band', None)) is not None
    ]
    items = retention['items']
    plan = {
        'committed': committed, 'retained': list(items), 'retained_state_bytes': retention['retained_bytes'],
        'retained_kv_bytes': sum(it['retained_bytes'] for it in items if it.get('truncatable')),
        'retained_recurrent_bytes': sum(it['retained_bytes'] for it in items if not it.get('truncatable') and it.get('truncation') != 'block'),
        'peak_state_bytes': retention['peak_bytes'], 'commit_transient_bytes': retention['peak_bytes'] - retention['retained_bytes'],
        'bounded_state': retention['bounded'], 'shared_slots': retention['shared_slots'], 'per_step': per_step,
        'per_step_work': sum(e['work'] for e in per_step if e['cost'] == 'arithmetic'),
        'per_step_fused_arithmetic': _fused_arithmetic(per_step, schedule),
        'per_step_movement': sum(e['work'] for e in per_step if e['cost'] == 'movement'),
        'per_step_bookkeeping': sum(e['work'] for e in per_step if e['cost'] == 'bookkeeping'),
        'per_step_elements': sum(e['work'] for e in per_step), 'per_step_reads': sum(e['reads'] for e in per_step),
        'per_step_state_reads': sum(e['reads_state'] for e in per_step), 'per_step_writes': sum(e['writes'] for e in per_step),
        'evictions': evictions, 'recomputed_outputs': [e['node'] for e in per_step if e['kind'] in ('summary', 'solve')],
        'work_vs_measured': None, 'growth': retention['growth'],
        'work_vs_measured_note': "a derived plan carries no measured MAC of its own; compare it with the same family's replay plan at the probe length, which is where `module_macs_measured` lives",
        'basis': 'derived from the captured schedule: a value is retained exactly when a later step reads it, and released when no rule can reach it. peak_state_bytes is the commit-time transient; retained_state_bytes is what stays resident between steps and is the number to compare with a hand cache',
    }
    if shape_check:
        longer = derive(program, int(committed) + 2, shape_check=False)
        moved = [k for k in WORK_KEYS if longer[k] != plan[k]]
        _req(not moved, f'work is claimed to be a property of the schedule, but these columns moved with the prefix length ({committed} -> {int(committed) + 2}): ' + ', '.join(f'{k} {plan[k]} -> {longer[k]}' for k in moved) + '; a rule is reading the committed length and the price is no longer a schedule property')
    return plan

def compare(program, committed, hand_state_bytes):
    plan = derive(program, committed)
    ratio = plan['retained_state_bytes'] / hand_state_bytes if hand_state_bytes else None
    return {
        'derived_retained_state_bytes': plan['retained_state_bytes'], 'derived_peak_state_bytes': plan['peak_state_bytes'],
        'derived_commit_transient_bytes': plan['commit_transient_bytes'], 'hand_written_peak_state_bytes': hand_state_bytes,
        'state_ratio': round(ratio, 4) if ratio is not None else None, 'derived_bounded_state': plan['bounded_state'],
        'derived_per_step_work': plan['per_step_work'], 'derived_per_step_reads': plan['per_step_reads'],
        'committed': committed, 'growth': plan['growth'],
        'retained_items': [(it['item'], it['kind'], it['retained_bytes']) for it in plan['retained']],
    }
