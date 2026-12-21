"""Mid-step failure rollback, refusal, and snapshot-epoch checks for block_stepping.py."""
from __future__ import annotations

import contextlib
import inspect
import json

import torch

from infergen.compiler.analysis import cache_plan
from infergen.compiler import program as state_program
from infergen.runtime import replay as replay_mod


class Doubling(torch.nn.Module):
    def forward(self, sequence):
        return sequence[:, :1] * 2.0


class DelayedRow(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fill = torch.nn.Parameter(torch.full((1, width), 0.25))

    def forward(self, x):
        return torch.cat([self.fill, x[:-1]], dim=0) * 0.5


def _state_digest(plan):
    tensors = [(tuple(tensor.shape), str(tensor.dtype),
                tuple(tensor.detach().cpu().reshape(-1).tolist()))
               for tensor in plan.retained_tensors()]
    described = plan.describe()
    return (tuple(tensors), described.get('position_metadata'),
            plan.open_block is not None,
            str(described.get('length_domain')))


def _check_ring_midstep_injection(ctx, problems, injections):
    ring_model = DelayedRow(ctx.WIDTH).eval()
    ring_x = ctx.stream(2)
    ring_plan = ctx.plan_for(ring_model, ring_x)
    ring_plan.reset()
    ring_plan.append(ring_x[:2].contiguous(), allow_unverified_numerics=True)
    if not ring_plan.row_rings or not any(ring_plan.row_rings.values()):
        problems.append('the ring plan has no retained rows, so this injection proves nothing')
    before_ring = (_state_digest(ring_plan), ctx._retention_shape(ring_plan, ring_plan.position))
    calls_ring = {'n': 0}
    original = state_program.Program._row_at

    def failing_ring(*args, **kwargs):
        calls_ring['n'] += 1
        if calls_ring['n'] >= 2:
            raise RuntimeError(f'injected ring failure at call {calls_ring["n"]}')
        return original(*args, **kwargs)

    state_program.Program._row_at = failing_ring
    raised = None
    try:
        ring_plan.append(ring_x[2:4].contiguous(), allow_unverified_numerics=True)
    except BaseException as exc:
        raised = exc
    finally:
        state_program.Program._row_at = original
    injections.append({'where': 'ring', 'calls': calls_ring['n'], 'raised': type(raised).__name__})
    if raised is None:
        problems.append('the injected ring failure did not surface')
    after_ring = (_state_digest(ring_plan), ctx._retention_shape(ring_plan, ring_plan.position))
    if before_ring[0] != after_ring[0]:
        problems.append('the failed ring append left the state changed')
    if before_ring[1] != after_ring[1]:
        problems.append('the failed ring append changed the retention plan')
    if before_ring == after_ring:
        committed_ring = ring_plan.append(ring_x[2:4].contiguous(), allow_unverified_numerics=True)
        with torch.no_grad():
            ring_expected = ring_model(ring_x[:4].contiguous())[2:4]
        ring_error = float((committed_ring - ring_expected).abs().max())
        if ring_error > ctx.TOLERANCE:
            problems.append(f'the ring plan does not reproduce the source Forward after the '
                            f'rollback (max error {ring_error:.3e})')


def _check_policy_and_cut_injections(ctx, plan, x, expected, problems, injections):
    original = state_program.Program._row_at
    for label in ('early', 'late'):
        before = (_state_digest(plan), ctx._retention_shape(plan, plan.position))
        calls = {'n': 0}
        real_policy = state_program.numerical_policy
        if label == 'early':
            def failing(*args, **kwargs):
                calls['n'] += 1
                raise RuntimeError(f'injected failure at call {calls["n"]}')
            state_program.numerical_policy = failing
        else:
            def changing(*args, **kwargs):
                calls['n'] += 1
                value = real_policy(*args, **kwargs)
                if calls['n'] >= 2:
                    value = dict(value, tensor_defaults='changed-by-the-check')
                return value
            state_program.numerical_policy = changing
        raised = None
        try:
            plan.append(x[ctx.BLOCK:2 * ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
        except BaseException as exc:
            raised = exc
        finally:
            state_program.Program._row_at = original
            state_program.numerical_policy = real_policy
        injections.append({'where': label, 'calls': calls['n'], 'raised': type(raised).__name__})
        if raised is None:
            problems.append(f'{label}: the injected failure did not surface')
        after = (_state_digest(plan), ctx._retention_shape(plan, plan.position))
        if before[0] != after[0]:
            problems.append(f'{label}: the failed append left the state changed')
        if before[1] != after[1]:
            problems.append(f'{label}: the failed append changed the retention plan')
        if plan.open_block is not None:
            problems.append(f'{label}: the failed append left a pending block')

    committed = plan.append(x[ctx.BLOCK:2 * ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
    error = float((committed - expected).abs().max())
    if error > ctx.TOLERANCE:
        problems.append(f'the plan does not reproduce the source Forward after the '
                        f'rollbacks (max error {error:.3e})')
    plan.revise(ctx.stream(3)[ctx.BLOCK:2 * ctx.BLOCK].contiguous())
    before = (_state_digest(plan), ctx._retention_shape(plan, plan.position))
    if plan.open_block is None:
        problems.append('the plan has no pending block for the cut to lose')
    real_binding = state_program.binding
    calls = {'n': 0}

    def failing_binding(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 1:
            raise RuntimeError(f'injected cut failure at call {calls["n"]}')
        return real_binding(*args, **kwargs)

    state_program.binding = failing_binding
    raised = None
    try:
        plan.truncate(ctx.BLOCK)
    except BaseException as exc:
        raised = exc
    finally:
        state_program.binding = real_binding
    if raised is None:
        problems.append('the injected cut failure did not surface')
    after = (_state_digest(plan), ctx._retention_shape(plan, plan.position))
    if before[0] != after[0]:
        problems.append('the failed cut left the state changed')
    if before[1] != after[1]:
        problems.append('the failed cut changed the retention plan')
    if plan.open_block is None:
        problems.append('the failed cut dropped the pending block')
    injections.append({'where': 'cut', 'calls': calls['n'], 'raised': type(raised).__name__})
    return error


def _measure_guard_placements(ctx, problems):
    counts = {}
    real_guard = state_program.Program._rollback_on_failure

    def counting_guard(self):
        caller = inspect.currentframe().f_back.f_code.co_name
        counts[caller] = counts.get(caller, 0) + 1
        return real_guard(self)

    probe_model = ctx.BlockwiseAttention().eval()
    probe_x = ctx.stream(4)

    def probe_plan():
        built = ctx.plan_for(probe_model, probe_x)
        built.reset()
        return built

    placements = []

    def measure(method, call, expect):
        counts.clear()
        call()
        seen = dict(counts)
        placements.append({'method': method, 'entered': seen, 'expect': expect})
        for name, want in expect.items():
            got = seen.get(name, 0)
            if got != want:
                problems.append(f'{method}() entered the rollback guard in {name} {got} '
                                f'time(s), expected {want}')

    state_program.Program._rollback_on_failure = counting_guard
    try:
        plan = probe_plan()
        measure('append', lambda: plan.append(probe_x[:ctx.BLOCK].contiguous(),
                                              allow_unverified_numerics=True),
                {'append': 1, 'truncate': 0, 'revise': 0})
        plan = probe_plan()
        for start in range(0, 2 * ctx.BLOCK, ctx.BLOCK):
            plan.append(probe_x[start:start + ctx.BLOCK].contiguous(),
                        allow_unverified_numerics=True)
        measure('truncate', lambda: plan.truncate(ctx.BLOCK),
                {'truncate': 1, 'append': 0, 'revise': 0})
        plan = probe_plan()
        plan.append(probe_x[:ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
        measure('revise', lambda: plan.revise(ctx.stream(5)[ctx.BLOCK:2 * ctx.BLOCK].contiguous()),
                {'revise': 0, 'truncate': 0})
    except Exception as failure:
        problems.append(f'the placement probe crashed: '
                        f'{type(failure).__name__}: {failure}'[:200])
    finally:
        state_program.Program._rollback_on_failure = real_guard
    return placements


def check_canvas_commit_domain_guard(ctx):
    model = ctx.CanvasStep().eval()
    canvas = ctx.stream(4)[:ctx.BLOCK].contiguous()
    plan = ctx.plan_for(model, canvas)
    problems = []
    if plan.describe().get('mode') != 'canvas':
        return {'check': 'canvas_commit_domain_guard',
                'problems': [f"the plan is {plan.describe().get('mode')!r}, not canvas"]}
    with torch.no_grad():
        expected = model(canvas.clone())
    first = plan.commit(canvas.clone())
    if not ctx._same(first, expected):
        problems.append('the first commit does not reproduce the source Forward')
    if plan.position != ctx.BLOCK:
        problems.append(f'the first commit left the position at {plan.position}, not {ctx.BLOCK}')
    if plan.position != plan.describe().get('position_metadata', {}).get('limit'):
        problems.append('the first commit did not land exactly on the declared domain')
    baseline = plan.retention(plan.position)

    raised = None
    try:
        plan.commit(canvas.clone())
    except BaseException as exc:
        raised = exc
    if not (type(raised) is ValueError and 'exceed the declared length domain' in str(raised)):
        problems.append(f'commit past the domain did not refuse by name: {raised!r}')
    if plan.position != ctx.BLOCK:
        problems.append(f'the refused commit moved the position to {plan.position}')
    if plan.open_block is not None:
        problems.append('the refused commit left a pending canvas behind')
    current = plan.retention(plan.position)
    for key in ('recoverability', 'retained_bytes'):
        if current.get(key) != baseline.get(key):
            problems.append(f'retention {key} changed after the refused commit: '
                            f'{baseline.get(key)} -> {current.get(key)}')

    plan.truncate(0)
    again = plan.commit(canvas.clone())
    if not ctx._same(again, expected):
        problems.append('the plan does not commit the source Forward after a refused commit')
    if plan.position != ctx.BLOCK or plan.open_block is not None:
        problems.append('the second commit did not close the canvas it advanced')
    current = plan.retention(plan.position)
    for key in ('recoverability', 'retained_bytes'):
        if current.get(key) != baseline.get(key):
            problems.append(f'retention {key} changed across a refusal and a re-entry: '
                            f'{baseline.get(key)} -> {current.get(key)}')
    return {'check': 'canvas_commit_domain_guard', 'canvas': ctx.BLOCK,
            'class': baseline.get('recoverability'),
            'retained_bytes': baseline.get('retained_bytes'), 'problems': problems}


def check_program_midstep_failure_restores(ctx):
    model = ctx.BlockwiseAttention().eval()
    x = ctx.stream(1)
    plan = ctx.plan_for(model, x)
    plan.reset()
    plan.append(x[:ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
    with torch.no_grad():
        expected = model(x[:2 * ctx.BLOCK].contiguous())[-ctx.BLOCK:]
    problems, injections = [], []
    _check_ring_midstep_injection(ctx, problems, injections)
    error = _check_policy_and_cut_injections(ctx, plan, x, expected, problems, injections)
    placements = _measure_guard_placements(ctx, problems)
    return {'check': 'program_midstep_failure_restores', 'injections': injections,
            'guard_placement': placements, 'max_error_after_rollback': error, 'problems': problems}


def check_canvas_guards_roll_back(ctx):
    model = ctx.CanvasStep().eval()
    canvas = ctx.stream(4)[:ctx.BLOCK].contiguous()
    plan = ctx.plan_for(model, canvas)
    problems = []
    if plan.describe().get('mode') != 'canvas':
        return {'check': 'canvas_guards_roll_back',
                'problems': [f"the plan is {plan.describe().get('mode')!r}, not canvas"]}

    def visible(current):
        return (current.describe().get('position_metadata'),
                current.open_block is not None,
                ctx._retention_shape(current, current.position))

    before = visible(plan)
    real_revise = type(plan).revise

    def failing_revise(self, values):
        real_revise(self, values)
        raise RuntimeError('injected failure after the revision')

    type(plan).revise = failing_revise
    raised = None
    try:
        plan.commit(canvas.clone())
    except BaseException as exc:
        raised = exc
    finally:
        type(plan).revise = real_revise
    if not (type(raised) is RuntimeError and 'injected failure' in str(raised)):
        problems.append(f'the injected commit failure did not surface: {raised!r}')
    after = visible(plan)
    if before[0] != after[0]:
        problems.append(f'the failed commit moved the position: {before[0]} -> {after[0]}')
    if before[1] != after[1]:
        problems.append(f'the failed commit changed the pending canvas: {before[1]} -> {after[1]}')
    if before[2] != after[2]:
        problems.append('the failed commit changed the retention plan')

    counts = {}
    real_guard = type(plan)._rollback_on_failure

    def counting_guard(self):
        caller = inspect.currentframe().f_back.f_code.co_name
        counts[caller] = counts.get(caller, 0) + 1
        return real_guard(self)

    placements = []
    type(plan)._rollback_on_failure = counting_guard
    try:
        def measure(method, call, expect):
            counts.clear()
            call()
            seen = dict(counts)
            placements.append({'method': method, 'entered': seen, 'expect': expect})
            for name, want in expect.items():
                if seen.get(name, 0) != want:
                    problems.append(f'{method}() entered the canvas rollback guard in '
                                    f'{name} {seen.get(name, 0)} time(s), expected {want}')

        fresh = ctx.plan_for(model, canvas)
        measure('commit', lambda: fresh.commit(canvas.clone()), {'commit': 1, 'truncate': 0})
        measure('truncate', lambda: fresh.truncate(0), {'truncate': 1, 'commit': 0})
        measure('revise', lambda: fresh.revise(canvas.clone()), {'revise': 0, 'commit': 0})
    except Exception as failure:
        problems.append(f'the canvas placement probe crashed: '
                        f'{type(failure).__name__}: {failure}'[:200])
    finally:
        type(plan)._rollback_on_failure = real_guard
    return {'check': 'canvas_guards_roll_back', 'guard_placement': placements,
            'problems': problems}


def check_retained_bytes_agree(ctx):
    problems, plans = [], []

    def bytes_of(tensors):
        return sum(int(tensor.numel()) * int(tensor.element_size()) for tensor in tensors)

    def examine(name, plan, committed):
        payload = plan.retention(committed) if hasattr(plan, 'retention') else None
        if payload is None:
            plans.append({'plan': name, 'skipped': 'no retention()'})
            return
        declared = int(payload.get('retained_bytes') or 0)
        items = sum(int(item.get('retained_bytes') or 0) for item in payload.get('items', ()))
        held = bytes_of(plan.retained_tensors()) if hasattr(plan, 'retained_tensors') else None
        paged = {}
        if hasattr(cache_plan, 'block_allocation'):
            for block in (16, 32, 64):
                paged[block] = int(cache_plan.block_allocation(payload, block)['plan_bytes'])
        plans.append({'plan': name, 'declared': declared, 'items': items, 'held': held,
                      'paged_plan_bytes': paged})
        if items != declared:
            problems.append(f'{name}: retention() reports {declared} bytes but its items sum to {items}')
        if held is not None and held != declared:
            problems.append(f'{name}: retention() reports {declared} bytes but retained_tensors() holds {held}')
        for block, value in paged.items():
            if value != declared:
                problems.append(f'{name}: cache_plan.block_allocation({block}) carries '
                                f'plan_bytes {value} where retention() says {declared}')

    model = ctx.BlockwiseAttention().eval()
    row_plan = ctx.plan_for(model, ctx.stream(1))
    row_plan.reset()
    row_plan.append(ctx.stream(1)[:ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
    examine('row plan', row_plan, row_plan.position)

    canvas_model = ctx.CanvasStep().eval()
    canvas_plan = ctx.plan_for(canvas_model, ctx.stream(4)[:ctx.BLOCK].contiguous())
    examine('canvas plan', canvas_plan, canvas_plan.position)

    replay_plan = replay_mod.synthesize_replay(Doubling(), torch.ones(4, ctx.WIDTH), max_length=8)
    replay_plan.append(torch.ones(2, ctx.WIDTH) * 3.0)
    examine('replay plan', replay_plan, replay_plan.position)
    return {'check': 'retained_bytes_agree', 'plans': plans, 'problems': problems}


def check_injections_bite(ctx):
    problems, cases = [], []

    def run(case, check, disable, restore, sentences, must_bite=True, sink=None):
        sink = problems if sink is None else sink
        disable()
        try:
            disabled = check()['problems']
        finally:
            restore()
        clean = check()['problems']
        missing = [sentence for sentence in sentences
                   if not any(sentence in problem for problem in disabled)]
        cases.append({'case': case, 'must_bite': must_bite,
                      'disabled_problems': len(disabled), 'clean_problems': len(clean),
                      'matched': len(sentences) - len(missing)})
        if must_bite and not disabled:
            sink.append(f'{case}: the injection still passes with its protection '
                        'removed, so it does not test what it claims')
        if must_bite:
            for sentence in missing:
                sink.append(f'{case}: with the protection removed the failure never says '
                            f'{sentence!r}')
        if clean:
            sink.append(f'{case}: the check does not pass with its protection in '
                        f'place: {clean[:2]}')

    real_row = state_program.Program._rollback_on_failure
    run('row plan: ring and cut',
        lambda: check_program_midstep_failure_restores(ctx),
        lambda: setattr(state_program.Program, '_rollback_on_failure',
                        lambda self: contextlib.nullcontext()),
        lambda: setattr(state_program.Program, '_rollback_on_failure', real_row),
        ['the failed ring append left the state changed',
         'the failed cut left the state changed'])
    run('row plan: early and late (pre-write, cannot bite)',
        lambda: check_program_midstep_failure_restores(ctx),
        lambda: setattr(state_program.Program, '_rollback_on_failure',
                        lambda self: contextlib.nullcontext()),
        lambda: setattr(state_program.Program, '_rollback_on_failure', real_row),
        [], must_bite=False)

    real_canvas = replay_mod.CanvasProgram._rollback_on_failure
    run('canvas commit injection',
        lambda: check_canvas_guards_roll_back(ctx),
        lambda: setattr(replay_mod.CanvasProgram, '_rollback_on_failure',
                        lambda self: contextlib.nullcontext()),
        lambda: setattr(replay_mod.CanvasProgram, '_rollback_on_failure', real_canvas),
        ['the failed commit changed the pending canvas'])
    probe = []
    run('synthetic: a check that never fails',
        lambda: {'problems': []}, lambda: None, lambda: None, [],
        must_bite=True, sink=probe)
    if not any('does not test what it claims' in sentence for sentence in probe):
        problems.append('the helper does not report a case that never fails, so it cannot '
                        'be trusted to notice one')
    cases.append({'case': 'helper self-test', 'reported': bool(probe),
                  'sentence': probe[0] if probe else None})
    return {'check': 'injections_bite', 'cases': cases, 'problems': problems}


def check_refusals_leave_no_state(ctx):
    def visible(plan):
        described = json.dumps(plan.describe(), sort_keys=True, default=str)
        retained = (json.dumps(ctx._retention_shape(plan, plan.position), sort_keys=True, default=str)
                    if hasattr(plan, 'retention') else None)
        return described, retained

    problems, refusals = [], []

    def refuses(name, plan, call, expected):
        before = visible(plan)
        raised = None
        try:
            call()
        except BaseException as exc:
            raised = exc
        after = visible(plan)
        if not (raised is not None and expected in f'{type(raised).__name__}: {raised}'):
            problems.append(f'{name} did not refuse by name: {raised!r}')
        if before[0] != after[0]:
            problems.append(f'{name} changed describe()')
        if before[1] != after[1]:
            problems.append(f'{name} changed retention()')
        refusals.append(name)

    canvas_model = ctx.CanvasStep().eval()
    canvas = ctx.stream(4)[:ctx.BLOCK].contiguous()
    canvas_plan = ctx.plan_for(canvas_model, canvas)
    refuses('canvas append', canvas_plan,
            lambda: canvas_plan.append(canvas.clone(), allow_unverified_numerics=True),
            'one canvas of')
    refuses('canvas revise empty', canvas_plan,
            lambda: canvas_plan.revise(ctx.stream(5)[:0].contiguous()), 'nonempty raw input chunk')
    refuses('canvas revise shape', canvas_plan,
            lambda: canvas_plan.revise(torch.zeros(ctx.BLOCK, ctx.WIDTH + 1)), 'nonempty raw input chunk')
    canvas_plan.commit(canvas.clone())
    refuses('canvas commit past the domain', canvas_plan,
            lambda: canvas_plan.commit(canvas.clone()), 'exceed the declared length domain')
    canvas_plan.revise(canvas.clone())
    if canvas_plan.open_block is None:
        problems.append('the canvas plan has no pending canvas to protect')
    refuses('canvas truncate inside', canvas_plan,
            lambda: canvas_plan.truncate(ctx.BLOCK - 1), 'canvas boundaries')
    refuses('canvas truncate outside', canvas_plan,
            lambda: canvas_plan.truncate(ctx.BLOCK + 1), 'committed tokens')
    if canvas_plan.open_block is None:
        problems.append('the refused cuts dropped the pending canvas')

    row_model = ctx.BlockwiseAttention().eval()
    x = ctx.stream(1)
    row_plan = ctx.plan_for(row_model, x)
    row_plan.reset()
    row_plan.append(x[:ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
    row_plan.revise(ctx.stream(2)[ctx.BLOCK:2 * ctx.BLOCK].contiguous())
    if row_plan.open_block is None:
        problems.append('the row plan has no pending block to protect')
    refuses('row append wrong size', row_plan,
            lambda: row_plan.append(x[:ctx.BLOCK - 1].contiguous(), allow_unverified_numerics=True),
            f'one block of {ctx.BLOCK}')
    refuses('row append without opt-in', row_plan,
            lambda: row_plan.append(x[:ctx.BLOCK].contiguous()), 'explicit opt-in')
    refuses('row append nonfinite', row_plan,
            lambda: row_plan.append(torch.full((ctx.BLOCK, ctx.WIDTH), float('nan')),
                                    allow_unverified_numerics=True), 'Nonfinite input')
    refuses('row revise empty', row_plan,
            lambda: row_plan.revise(ctx.stream(3)[:0].contiguous()), 'raw rows')
    if row_plan.open_block is None:
        problems.append('the refusals consumed the pending block')
    row_plan.append(x[ctx.BLOCK:2 * ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
    row_plan.revise(ctx.stream(4)[2 * ctx.BLOCK:3 * ctx.BLOCK].contiguous())
    if row_plan.open_block is None:
        problems.append('the row plan has no pending block before the cuts')
    refuses('row truncate inside', row_plan,
            lambda: row_plan.truncate(ctx.BLOCK + 1), 'block boundary')
    refuses('row truncate outside', row_plan,
            lambda: row_plan.truncate(2 * ctx.BLOCK + 1), 'committed tokens')
    if row_plan.open_block is None:
        problems.append('the refused cuts dropped the pending block')

    replay = replay_mod.synthesize_replay(Doubling(), torch.ones(4, ctx.WIDTH), max_length=8)
    replay.append(torch.ones(2, ctx.WIDTH) * 3.0)
    bad = torch.ones(2, ctx.WIDTH)
    bad[1] = float('nan')
    refuses('replay append nonfinite', replay,
            lambda: replay.append(bad, allow_unverified_numerics=True), 'Nonfinite input')
    refuses('replay append wrong dtype', replay,
            lambda: replay.append(torch.ones(1, ctx.WIDTH, dtype=torch.float64),
                                  allow_unverified_numerics=True), 'Expected nonempty raw input')
    refuses('replay append past the domain', replay,
            lambda: replay.append(torch.ones(7, ctx.WIDTH), allow_unverified_numerics=True),
            'Prefix exceeds')
    return {'check': 'refusals_leave_no_state', 'refusals': len(refusals), 'problems': problems}


def check_revise_failure_leaves_old_prefix(ctx):
    problems = []
    model = ctx.CanvasStep().eval()
    canvas = ctx.stream(4)[:ctx.BLOCK].contiguous()
    plan = ctx.plan_for(model, canvas)
    plan.revise(canvas.clone())
    plan.commit(canvas.clone())
    plan.revise(canvas.clone())
    committed = plan.position
    before_class = plan.retention(committed)
    before_pending = None if plan.open_block is None else (
        plan.open_block['start'], plan.open_block['revisions'],
        plan.open_block['rows'].clone())
    original_forward = plan.module.forward

    def failing_forward(*arguments, **keywords):
        raise RuntimeError('forward failed mid-step')

    plan.module.forward = failing_forward
    raised = None
    try:
        plan.revise(canvas.clone())
    except BaseException as exc:
        raised = exc
    finally:
        plan.module.forward = original_forward
    if not isinstance(raised, RuntimeError):
        problems.append(f'the failing Forward did not surface: {raised!r}')
    if plan.position != committed:
        problems.append(f'a failed revision moved the position to {plan.position}, not {committed}')
    after_class = plan.retention(committed)
    if (before_class['recoverability'], before_class['retained_bytes']) != (
            after_class['recoverability'], after_class['retained_bytes']):
        problems.append('a failed revision changed the retention plan')
    after_pending = None if plan.open_block is None else (
        plan.open_block['start'], plan.open_block['revisions'])
    if before_pending is None or after_pending != before_pending[:2]:
        problems.append(f'a failed revision changed the pending canvas: '
                        f'{before_pending!r} -> {after_pending!r}')
    elif not ctx._same(plan.open_block['rows'], before_pending[2]):
        problems.append('a failed revision rewrote the pending canvas\'s rows')
    with torch.no_grad():
        expected = plan.module(canvas.clone())
    if not ctx._same(plan.revise(canvas.clone()), expected):
        problems.append('a revision after the failure does not reproduce the source Forward')

    row_model = ctx.BlockwiseAttention().eval()
    x = ctx.stream(1)
    row_plan = ctx.plan_for(row_model, x)
    row_plan.reset()
    row_plan.append(x[:ctx.BLOCK].contiguous(), allow_unverified_numerics=True)
    before_digest = ctx._digest(row_plan)
    before_row_class = row_plan.retention(row_plan.position)
    poisoned = x[ctx.BLOCK:2 * ctx.BLOCK].clone()
    original_append = row_plan.append

    def failing_append(*arguments, **keywords):
        row_plan.position += 1
        raise RuntimeError('schedule failed mid-step')

    row_plan.append = failing_append
    raised = None
    try:
        row_plan.revise(poisoned)
    except BaseException as exc:
        raised = exc
    finally:
        row_plan.append = original_append
    if raised is None:
        problems.append('a non-finite revision was accepted')
    if row_plan.position != ctx.BLOCK:
        problems.append(f'the failed row revision left the position at {row_plan.position}')
    if not ctx._same_digest(before_digest, ctx._digest(row_plan)):
        problems.append('the failed row revision changed the retained tensors')
    after_row_class = row_plan.retention(row_plan.position)
    if (before_row_class['recoverability'], before_row_class['retained_bytes']) != (
            after_row_class['recoverability'], after_row_class['retained_bytes']):
        problems.append('the failed row revision changed the retention plan')
    if row_plan.open_block is not None:
        problems.append('the failed row revision left a half-committed open block')
    return {'check': 'revise_failure_leaves_old_prefix',
            'canvas_failure': None if raised is None else type(raised).__name__,
            'committed': committed, 'row_position': row_plan.position, 'problems': problems}


def check_epoch_tracks_runs(ctx):
    model = ctx.BlockwiseAttention().eval()
    x = ctx.stream(1)
    plan = ctx.plan_for(model, x)
    grain = plan.grain
    if grain is None:
        return {'check': 'epoch_tracks_runs', 'problems': ['the fixture plan has no block grain']}
    plan.reset()
    started = plan.epoch
    problems = []
    plan.append(x[:grain].contiguous(), allow_unverified_numerics=True)
    if plan.epoch != started:
        problems.append(f'a commit changed the epoch from {started} to {plan.epoch}')
    plan.revise(ctx.stream(2)[grain:2 * grain].contiguous())
    if plan.epoch != started:
        problems.append(f'a revision changed the epoch from {started} to {plan.epoch}')
    plan.reset()
    if plan.epoch != started + 1:
        problems.append(f'a reset moved the epoch to {plan.epoch}, not {started + 1}')
    return {'check': 'epoch_tracks_runs', 'epoch_at_reset': started, 'epoch_after': plan.epoch,
            'problems': problems}


def check_snapshot_belongs_to_a_run(ctx):
    model = ctx.BlockwiseAttention().eval()
    x = ctx.stream(1)
    plan = ctx.plan_for(model, x)
    grain = plan.grain
    if grain is None:
        return {'check': 'snapshot_belongs_to_a_run', 'problems': ['the fixture plan has no block grain']}
    plan.reset()
    plan.append(x[:grain].contiguous(), allow_unverified_numerics=True)
    mark = plan.snapshot()
    problems = []
    plan.append(x[grain:2 * grain].contiguous(), allow_unverified_numerics=True)
    plan.restore(mark)
    if plan.position != grain:
        problems.append(f'a same-run restore left the position at {plan.position}, not {grain}')
    plan.reset()
    try:
        plan.restore(mark)
    except ValueError as exc:
        if 'epoch' not in str(exc):
            problems.append(f'refused for another reason: {exc}')
    else:
        problems.append('a snapshot from before the reset was restored after it')
    return {'check': 'snapshot_belongs_to_a_run', 'epoch': plan.epoch,
            'snapshot_epoch': mark.get('epoch'), 'problems': problems}
