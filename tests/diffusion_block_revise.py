'A block-diffusion module driven through `Program.revise()`.'
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

D, BLOCK, STEPS, TOKENS, CAPTURE = 16, 4, 3, 16, 8
TOLERANCE = 1e-6

def agrees(left, right):
    if left.shape != right.shape:
        return False
    return float((left - right).abs().max()) <= TOLERANCE

def moved(left, right):
    if left.shape != right.shape:
        return True
    return bool((left != right).any())

class BlockDiffusion(nn.Module):

    def __init__(self, d=D, block=BLOCK, steps=STEPS, vocab=97):
        super().__init__()
        self.block, self.steps, self.d = block, steps, d
        self.embed = nn.Embedding(vocab, d)
        self.patch = nn.Linear(d, d, bias=False)
        self.attend = nn.Linear(d, d, bias=False)
        self.read = nn.Linear(d, d, bias=False)

        self.register_buffer('excluded', torch.tensor(torch.finfo(torch.float32).min))

    def forward(self, tokens):
        hidden = self.patch(self.embed(tokens))
        ids = torch.arange(tokens.shape[0], device=tokens.device) // self.block
        same = ids.unsqueeze(1) == ids.unsqueeze(0)
        previous = ids.unsqueeze(1) == ids.unsqueeze(0) + 1
        first = ids.unsqueeze(1) == 0
        weights = torch.softmax(torch.where(previous | (first & same), 0., self.excluded), -1)
        state = hidden + (weights @ hidden) * (~first)
        for _ in range(self.steps):
            scores = state @ state.T / math.sqrt(self.d)
            attended = torch.softmax(torch.where(same, scores, self.excluded), -1) @ state
            state = state + 0.5 * torch.tanh(self.attend(attended))
        return self.read(state)

    def reshape_reference(self, tokens):
        hidden = self.patch(self.embed(tokens))
        blocks = hidden.unflatten(0, (-1, self.block))
        carry = torch.cat([torch.zeros_like(blocks[:1, 0]), blocks.mean(1)[:-1]], dim=0)
        state = blocks + carry[:, None, :]
        for _ in range(self.steps):
            state = self._revise(state)
        return self.read(state.flatten(0, 1))

    def _revise(self, state):
        scores = (state @ state.transpose(1, 2)) / math.sqrt(self.d)
        attended = torch.softmax(scores, dim=-1) @ state
        return state + 0.5 * torch.tanh(self.attend(attended))

def reference(module, tokens, blocks=None):
    hidden = module.patch(module.embed(tokens))
    width = module.block
    stop = len(tokens) - len(tokens) % width if blocks is None else blocks * width
    carry = torch.zeros(hidden.shape[-1], dtype=hidden.dtype)
    rows = []
    for start in range(0, stop, width):
        state = (hidden[start:start + width] + carry)[None]
        for _ in range(module.steps):
            state = module._revise(state)
        rows.append(module.read(state[0]))
        carry = hidden[start:start + width].mean(0)
    return torch.cat(rows)

def _plan_for_blocks(module, tokens):
    from infergen import planning
    with torch.no_grad():
        program = planning.synthesize_forward(
            module, tokens[:CAPTURE].clone(), max_length=TOKENS, derived_only=True)
    assert program.block == BLOCK, program.describe()
    return program


def _fixture_block_properties(module, tokens):
    with torch.no_grad():
        full = module(tokens)
        stepped = reference(module, tokens)
        first = reference(module, tokens, blocks=1)
        at_boundary = reference(module, tokens, blocks=2)
        hidden = module.patch(module.embed(tokens))
        carry = hidden[:BLOCK].mean(0)
        state = (hidden[BLOCK:BLOCK + 2] + carry)[None]
        for _ in range(module.steps):
            state = module._revise(state)
        partial = module.read(state[0])
    scale = full.abs().max().clamp(min=1.0)
    block_err = float((full[:TOKENS - TOKENS % BLOCK] - stepped).abs().max() / scale)
    closed_err = float((full[:BLOCK] - first).abs().max() / scale)
    boundary_err = float((full[:BLOCK] - at_boundary[:BLOCK]).abs().max() / scale)
    mid_err = float((full[BLOCK:BLOCK + 2] - partial).abs().max() / scale)
    assert block_err <= TOLERANCE, f'block reference disagrees: {block_err:.3e}'
    assert closed_err <= TOLERANCE, f'a closed block moved: {closed_err:.3e}'
    assert boundary_err <= TOLERANCE, f'a boundary truncation moved rows: {boundary_err:.3e}'
    assert mid_err > 1e-3, f'a mid-block truncation agreed: {mid_err:.3e}'
    return {'block_err': block_err, 'closed_err': closed_err,
            'boundary_err': boundary_err, 'mid_block_error': mid_err}


@torch.no_grad()
def _case_capture(module, tokens):
    program = _plan_for_blocks(module, tokens)
    try:
        program.append(tokens[:1], allow_unverified_numerics=True)
    except ValueError as exc:
        assert 'commits one block' in str(exc), exc
    else:
        raise AssertionError('committed a partial block')
    assert program.position == 0
    actual = torch.cat([program.append(chunk, allow_unverified_numerics=True)
                        for chunk in tokens.split(BLOCK)])
    expected = module.reshape_reference(tokens)
    assert agrees(module(tokens), expected)
    assert agrees(actual, expected)
    return {'mode': program.describe()['mode'], 'grain': program.block,
            'rows': program.position, 'max_error': float((actual - expected).abs().max())}


@torch.no_grad()
def _case_revise(module, tokens):
    program = _plan_for_blocks(module, tokens)
    closed, first, second, tail = tokens.split(BLOCK)
    committed = program.append(closed, allow_unverified_numerics=True)
    assert agrees(committed, module.reshape_reference(closed))
    base = program.clone()
    saved = [value.clone() for value in program.retained_tensors()]
    assert saved
    errors = []
    for count, chunk in enumerate((first, second), 1):
        revised = program.revise(chunk)
        assert program.position == BLOCK
        assert program.open_block['start'] == BLOCK
        assert program.open_block['revisions'] == count
        assert torch.equal(program.open_block['rows'], chunk)
        assert all(torch.equal(a, b) for a, b in zip(saved, program.retained_tensors(), strict=True))
        expected = module.reshape_reference(torch.cat([closed, chunk]))[-BLOCK:]
        direct = base.clone().append(chunk, allow_unverified_numerics=True)
        assert agrees(revised, expected) and agrees(direct, expected)
        errors.append(float((revised - expected).abs().max()))
    accepted = program.append(second, allow_unverified_numerics=True)
    assert program.open_block is None and agrees(accepted, revised)
    actual = program.append(tail, allow_unverified_numerics=True)
    assert agrees(actual, module.reshape_reference(torch.cat([closed, second, tail]))[-BLOCK:])
    return {'revisions': count, 'max_error': max(errors), 'bound': TOLERANCE,
            'grain': program.grain, 'denoising_steps_per_forward': module.steps}


@torch.no_grad()
def _case_summary_survives_revision(module, tokens):
    program = _plan_for_blocks(module, tokens)
    closed, first, second, _ = tokens.split(BLOCK)
    committed = program.append(closed, allow_unverified_numerics=True)
    before = torch.cat([committed, program.revise(first)]).cumsum(0)
    after = torch.cat([committed, program.revise(second)]).cumsum(0)
    for summary, chunk in ((before, first), (after, second)):
        expected = module.reshape_reference(torch.cat([closed, chunk])).cumsum(0)
        assert agrees(summary, expected)
    start = program.change_set['start']
    assert start == len(closed)
    assert not moved(before[:start], after[:start])
    assert moved(before[start:], after[start:])
    return {'summary_rows': start, 'change_set_rows': program.change_set['length'],
            'overlap_error': float((before[start:] - after[start:]).abs().max())}


def _case_change_set_reported(module, tokens):
    plan = _plan_for_blocks(module, tokens)
    grain = plan.grain
    sequence = tokens
    if plan.change_set is not None:
        raise AssertionError('an idle plan reported a change set')
    plan.append(sequence[:grain].clone(), allow_unverified_numerics=True)
    if plan.change_set is not None:
        raise AssertionError('a commit left a change set behind')
    start = plan.position
    plan.revise(sequence[grain:2 * grain].clone())
    change = plan.change_set
    expected = {'start': start, 'length': grain, 'end': start + grain, 'revisions': 1}
    if change != expected:
        raise AssertionError(f'the change set is {change}, not {expected}')
    if change['start'] < plan.position:
        raise AssertionError(f"the change set starts at {change['start']}, inside the committed "
                             f"prefix of {plan.position} rows")
    report = plan.revision_report()
    checks = {
        'no_cache_per_revision': (report['no_cache']['rows_per_revision'], start + grain),
        'policy_per_revision': (report['policy']['rows_per_revision'], grain),
        'saved_rows': (report['saved']['rows'], start),
        'saved_tokens': (report['saved']['equivalent_tokens'], start),
        'saved_steps': (report['saved']['equivalent_steps'], 1),
        'policy_elements': (report['policy']['elements'], grain * report['width']),
        'no_cache_elements': (report['no_cache']['elements'], (start + grain) * report['width']),
    }
    for name, (measured, wanted) in checks.items():
        if measured != wanted:
            raise AssertionError(f'{name} reports {measured}, not {wanted}')
    plan.revise(sequence[2 * grain:3 * grain].clone())
    change = plan.change_set
    report = plan.revision_report()
    if change['revisions'] != 2:
        raise AssertionError(f'the second revision reports {change["revisions"]} revisions')
    if report['saved']['rows'] != 2 * start or report['saved']['equivalent_steps'] != 2:
        raise AssertionError(f'two revisions report {report["saved"]}, not 2 x {start} rows')
    plan.append(sequence[2 * grain:3 * grain].clone(), allow_unverified_numerics=True)
    if plan.change_set is not None:
        raise AssertionError('closing the block left a change set behind')
    try:
        plan.revision_report()
    except ValueError:
        pass
    else:
        raise AssertionError('a report without an open block did not refuse')
    return {'grain': grain, 'start': start, 'saved_rows_per_revision': start,
            'width': report['width']}


def _case_revision_needs_rebuildable_state(module, tokens):
    from infergen import planning
    from infergen.compiler.capture.algebra_core import Unsupported
    plan = _plan_for_blocks(module, tokens)
    grain = plan.grain
    plan.append(tokens[:grain], allow_unverified_numerics=True)
    allowed = plan.revise(tokens[grain:2 * grain])
    with torch.no_grad():
        assert agrees(allowed, module.reshape_reference(tokens[:2 * grain])[-grain:])

    class Accumulator(torch.nn.Module):
        def forward(self, x):
            return torch.cumsum(x * 1.0001, dim=0)

    rows = (torch.arange(8 * 4, dtype=torch.float64).reshape(8, 4) / 8).contiguous()
    with torch.no_grad():
        folded = planning.synthesize_forward(Accumulator().eval(), rows, max_length=8,
                                             derived_only=True)
    items = folded.retention()['items']
    if any(item['truncation'] != 'none' for item in items):
        raise AssertionError(f'an accumulator reports a cuttable state: {items}')
    folded.declare_block(2)
    folded.append(rows[:2].clone(), allow_unverified_numerics=True)
    try:
        folded.revise(rows[2:4].clone())
    except Unsupported as exc:
        if 'cut back to the block boundary' not in str(exc):
            raise AssertionError(f'refused for another reason: {exc}')
    else:
        raise AssertionError('an accumulator plan accepted a revision after a declared grain')
    return {'grain': grain, 'blocked_items': [item['item'] for item in items]}


def main():
    arguments = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    arguments.add_argument('--output', default=str(HERE / 'diffusion-block-revise.json'))
    args = arguments.parse_args()

    torch.manual_seed(0)
    module = BlockDiffusion().eval()
    tokens = torch.arange(TOKENS, dtype=torch.int64) % 97
    rows = []

    def case(name, check):
        try:
            detail = check(module, tokens)
        except Exception as exc:
            rows.append({'case': name, 'status': 'failed',
                         'detail': f'{type(exc).__name__}: {exc}'[:300]})
            return
        rows.append({'case': name, 'status': 'passed',
                     'detail': detail})

    case('fixture-block-properties', _fixture_block_properties)
    case('capture', _case_capture)
    case('summary-survives-a-revision', _case_summary_survives_revision)
    case('revise', _case_revise)
    case('change-set-reported', _case_change_set_reported)
    case('revision-needs-rebuildable-state', _case_revision_needs_rebuildable_state)
    passed = sum(1 for row in rows if row['status'] == 'passed')
    failed = sum(1 for row in rows if row['status'] == 'failed')
    payload = {'passed': passed, 'failed': failed,
               'case_count': len(rows), 'rows': rows}
    Path(args.output).write_text(json.dumps(payload, indent=1) + '\n')
    print(json.dumps({key: payload[key] for key in ('passed', 'failed', 'case_count')}))
    for row in rows:
        if row['status'] != 'passed':
            print(row['case'], row['status'], row['detail'] if isinstance(row['detail'], str)
                  else json.dumps(row['detail'])[:200])
    return int(passed != len(rows))

if __name__ == '__main__':
    raise SystemExit(main())
