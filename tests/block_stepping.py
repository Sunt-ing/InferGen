import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numeric  # noqa: E402
from infergen.compiler.analysis import cache_plan  # noqa: E402
from infergen import planning
from infergen.compiler import program as state_program# noqa: E402

BLOCK = 3
TOKENS = 9
WIDTH = 8
TOLERANCE = 1e-6
SEED = 7

def stream(offset=0):
    generator = torch.Generator().manual_seed(SEED + offset)
    return torch.randn(TOKENS, WIDTH, generator=generator)
NEGATIVE = torch.finfo(torch.float32).min

class BlockwiseAttention(torch.nn.Module):

    def __init__(self, block=BLOCK, ids_from_data=False):
        super().__init__()
        generator = torch.Generator().manual_seed(SEED)
        self.query = torch.nn.Parameter(torch.randn(WIDTH, WIDTH, generator=generator) / 2.8)
        self.key = torch.nn.Parameter(torch.randn(WIDTH, WIDTH, generator=generator) / 2.8)
        self.value = torch.nn.Parameter(torch.randn(WIDTH, WIDTH, generator=generator) / 2.8)
        self.bias = torch.nn.Parameter(torch.tensor(NEGATIVE))
        self.block = block
        self.ids_from_data = ids_from_data

    def forward(self, x):
        index = torch.arange(x.shape[0])
        if self.ids_from_data:
            ids = (x.sum(-1) > 0).to(torch.int64).cumsum(0)
        else:
            ids = index // self.block
        same = ids.unsqueeze(1) == ids.unsqueeze(0)
        valid = ids.unsqueeze(1) >= 0
        causal = index.unsqueeze(0) <= index.unsqueeze(1)
        allow = causal | (same & valid)
        scores = (x @ self.query) @ (x @ self.key).transpose(0, 1) / (WIDTH ** 0.5)
        masked = torch.where(allow, scores, self.bias)
        return torch.softmax(masked, -1) @ (x @ self.value)

def reference(model, x):
    with torch.no_grad():
        return model(x)

def causal_only(model, x):
    index = torch.arange(x.shape[0])
    causal = index.unsqueeze(0) <= index.unsqueeze(1)
    scores = (x @ model.query) @ (x @ model.key).transpose(0, 1) / (WIDTH ** 0.5)
    with torch.no_grad():
        return torch.softmax(torch.where(causal, scores, model.bias), -1) @ (x @ model.value)

def plan_for(model, x):
    return planning.synthesize_forward(model, x, max_length=x.shape[0], derived_only=True)

def block_of_plan(plan):
    for entry in plan.describe()['schedule']:
        program = entry.get('program') or {}
        if program.get('kind') == 'history_contraction' and program.get('block'):
            return program['block']
    return None

def run_blocks(plan, x):
    plan.reset()
    rows = []
    for start in range(0, x.shape[0], BLOCK):
        chunk = x[start:start + BLOCK].contiguous()
        rows.append(plan.append(chunk, allow_unverified_numerics=True))
    return torch.cat(rows)

def check_stepping():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    block = block_of_plan(plan)
    problems = []
    if block != BLOCK:
        problems.append(f'plan did not record its block length (got {block!r})')
    full = reference(model, x)
    stepped = run_blocks(plan, x)
    error = float((stepped - full).abs().max())
    if error > TOLERANCE:
        problems.append(f'block stepping differs from the full forward by {error:.3e}')
    causal = causal_only(model, x)
    gap = float((full[0] - causal[0]).abs().max())
    if gap <= TOLERANCE:
        problems.append('the reference is causal, so the block term is not exercised')
    return {'check': 'stepping', 'block': block, 'max_error': error,
            'block_term_gap': gap, 'problems': problems}

def check_intra_block():
    model = BlockwiseAttention().eval()
    x = stream(2)
    plan = plan_for(model, x)
    plan.reset()
    stepped = torch.cat([plan.append(x[start:start + BLOCK].contiguous(),
                                     allow_unverified_numerics=True)
                         for start in range(0, TOKENS, BLOCK)])
    later = x.clone()
    later[1] = later[1] + 1.0          # token 1 and token 0 share block 0
    full = reference(model, later)
    problems = []
    if torch.allclose(stepped[0], full[0], atol=TOLERANCE):
        problems.append('row 0 ignored a later token of its own block')
    reference_delta = float((full[0] - reference(model, x)[0]).abs().max())
    plan.reset()
    stepped_later = torch.cat([plan.append(later[start:start + BLOCK].contiguous(),
                                           allow_unverified_numerics=True)
                               for start in range(0, TOKENS, BLOCK)])
    moved = float((stepped_later[0] - stepped[0]).abs().max())
    if abs(moved - reference_delta) > TOLERANCE:
        problems.append(f'row 0 moved by {moved:.3e} where the reference moved {reference_delta:.3e}')
    return {'check': 'intra_block_bidirectional', 'reference_delta': reference_delta,
            'plan_delta': moved, 'problems': problems}

def check_inter_block_causal():
    model = BlockwiseAttention().eval()
    x = stream(3)
    plan = plan_for(model, x)
    base = run_blocks(plan, x)
    later = x.clone()
    later[-1] = later[-1] + 2.0        # the last block only
    changed = reference(model, later)
    earlier = reference(model, x)
    problems = []
    keep = TOKENS - BLOCK
    reference_kept = float((changed[:keep] - earlier[:keep]).abs().max())
    if reference_kept > TOLERANCE:
        problems.append(f'the reference is not block-causal ({reference_kept:.3e})')
    plan.reset()
    moved = torch.cat([plan.append(later[start:start + BLOCK].contiguous(),
                                   allow_unverified_numerics=True)
                       for start in range(0, TOKENS, BLOCK)])
    plan_kept = float((moved[:keep] - base[:keep]).abs().max())
    if plan_kept > TOLERANCE:
        problems.append(f'the plan is not block-causal ({plan_kept:.3e})')
    return {'check': 'inter_block_causal', 'rows_kept': keep,
            'reference_delta': reference_kept, 'plan_delta': plan_kept,
            'problems': problems}

def check_data_ids_refused():
    model = BlockwiseAttention(ids_from_data=True).eval()
    x = stream(4)
    problems = []
    try:
        plan_for(model, x)
    except state_program.Unsupported as error:
        text = str(error)
        if 'block' not in text.lower():
            problems.append(f'refused without naming the block obstruction: {text[:120]}')
        return {'check': 'data_ids_refused', 'refusal': text[:200], 'problems': problems}
    problems.append('a data-dependent block pattern was accepted')
    return {'check': 'data_ids_refused', 'refusal': None, 'problems': problems}

def _same(left, right, note=''):
    dtype = left.dtype if torch.is_tensor(left) else torch.float32
    rows = max(1, int(left.shape[-2])) if torch.is_tensor(left) and left.dim() >= 2 else 1
    limit = numeric.bound(dtype, episodes=rows)
    return numeric.compare(left, right, limit['max_abs'], limit['max_rel'], note)['ok']

def _max_abs(left, right):
    dtype = left.dtype if torch.is_tensor(left) else torch.float32
    rows = max(1, int(left.shape[-2])) if torch.is_tensor(left) and left.dim() >= 2 else 1
    limit = numeric.bound(dtype, episodes=rows)
    return numeric.compare(left, right, limit['max_abs'], limit['max_rel'])['max_abs']

def _digest(plan):
    return [tensor.detach().clone() for tensor in plan.retained_tensors()]

def _same_digest(before, after):
    if len(before) != len(after):
        return False
    return all(left.shape == right.shape and _same(left, right)
               for left, right in zip(before, after))

def check_revise_closed_block_unchanged():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    plan.append(x[:BLOCK].contiguous(), allow_unverified_numerics=True)
    committed = plan.position
    before = _digest(plan)
    out = plan.revise(stream(2)[BLOCK:2 * BLOCK].contiguous())
    problems = []
    if plan.position != committed:
        problems.append(f'a revision advanced the position to {plan.position}, not {committed}')
    if not _same_digest(before, _digest(plan)):
        problems.append('a revision changed the committed state')
    if out.shape != (BLOCK, WIDTH):
        problems.append(f'a revision reported {tuple(out.shape)}, not one block of rows')
    return {'check': 'revise_closed_block_unchanged', 'committed': committed,
            'revision_step': plan.open_block['revisions'] if plan.open_block else None,
            'problems': problems}

def check_revise_replaces_open_block():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    plan.append(x[:BLOCK].contiguous(), allow_unverified_numerics=True)
    first_values = stream(2)[BLOCK:2 * BLOCK].contiguous()
    second_values = stream(3)[BLOCK:2 * BLOCK].contiguous()
    first = plan.revise(first_values)
    second = plan.revise(second_values)
    problems = []
    if plan.open_block is None or not _same(plan.open_block['rows'], second_values):
        problems.append('the open block does not hold the last revision')
    if plan.open_block is not None and plan.open_block['revisions'] != 2:
        problems.append(f"revision count is {plan.open_block['revisions']}, not 2")
    if _same(first, second):
        problems.append('two different revisions produced the same output')
    fresh = plan_for(model, x)
    fresh.reset()
    fresh.append(x[:BLOCK].contiguous(), allow_unverified_numerics=True)
    expected = fresh.append(second_values.clone(), allow_unverified_numerics=True)
    error = float((second - expected).abs().max())
    if error > TOLERANCE:
        problems.append(f'a revision differs from the block commit by {error:.3e}')
    return {'check': 'revise_replaces_open_block', 'revisions': 2,
            'difference_between_revisions': float((first - second).abs().max()),
            'max_error_against_commit': error, 'problems': problems}

def check_truncate_drops_open_block():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    plan.append(x[:BLOCK].contiguous(), allow_unverified_numerics=True)
    before = _digest(plan)
    plan.revise(stream(2)[BLOCK:2 * BLOCK].contiguous())
    if plan.open_block is None:
        return {'check': 'truncate_drops_open_block', 'problems': ['no open block after a revision']}
    held = plan.open_block['rows'].numel()
    plan.truncate(plan.position)
    problems = []
    if plan.open_block is not None:
        problems.append('truncate kept the unclosed block')
    if not _same_digest(before, _digest(plan)):
        problems.append('truncate kept rows the revision wrote')
    return {'check': 'truncate_drops_open_block', 'pending_rows_dropped': held,
            'problems': problems}

def check_revise_truncate_append_interleave():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    problems = []
    block = BLOCK
    plan.append(x[:block].contiguous(), allow_unverified_numerics=True)
    first_values = stream(2)[block:2 * block].contiguous()
    plan.revise(first_values)
    if plan.open_block is None or plan.open_block['start'] != plan.position:
        problems.append(f"the first revision's open block starts at "
                        f"{None if plan.open_block is None else plan.open_block['start']}, "
                        f"not at the position {plan.position}")
    plan.truncate(plan.position)
    if plan.open_block is not None:
        problems.append('the cut kept the open block')
    if plan.position != block:
        problems.append(f'the cut left the position at {plan.position}, not {block}')
    plan.append(x[block:2 * block].contiguous(), allow_unverified_numerics=True)
    committed = plan.position
    before_revision = plan.retention(committed)
    before_shape = _retention_shape(plan, committed)
    digest_before = _digest(plan)
    second_values = stream(3)[2 * block:3 * block].contiguous()
    out = plan.revise(second_values)
    after_revision = plan.retention(committed)
    after_shape = _retention_shape(plan, committed)
    if plan.open_block is None or plan.open_block['start'] != committed:
        problems.append(f"the second revision's open block starts at "
                        f"{None if plan.open_block is None else plan.open_block['start']}, "
                        f"not at the committed position {committed}")
    elif not _same(plan.open_block['rows'], second_values):
        problems.append('the open block holds the first revision, not the second')
    if not _same_digest(digest_before, _digest(plan)):
        problems.append('the second revision moved the closed block\'s state')
    if before_revision['recoverability'] != after_revision['recoverability']:
        problems.append(f"retention changed class across a revision: "
                        f"{before_revision['recoverability']} -> "
                        f"{after_revision['recoverability']}")
    if before_revision['retained_bytes'] != after_revision['retained_bytes']:
        problems.append(f"retention changed size across a revision: "
                        f"{before_revision['retained_bytes']} -> "
                        f"{after_revision['retained_bytes']}")
    if before_shape != after_shape:
        differing = [key for key in before_shape if before_shape[key] != after_shape[key]]
        problems.append(f'retention changed {differing} across a revision')
    fresh = plan_for(model, x)
    fresh.reset()
    fresh.append(x[:block].contiguous(), allow_unverified_numerics=True)
    fresh.append(x[block:2 * block].contiguous(), allow_unverified_numerics=True)
    expected = fresh.append(second_values.clone(), allow_unverified_numerics=True)
    error = float((out - expected).abs().max())
    if error > TOLERANCE:
        problems.append(f'the interleaved revision differs from the block commit by {error:.3e}')
    return {'check': 'revise_truncate_append_interleave', 'block': block,
            'open_block_start': plan.open_block['start'] if plan.open_block else None,
            'committed': committed, 'recoverability': after_revision['recoverability'],
            'max_error_against_commit': error, 'problems': problems}

def _retention_shape(plan, committed):
    payload = plan.retention(committed)
    items = tuple(sorted(
        (str(item.get('item')), str(item.get('kind')), int(item.get('truncation_cost', 0) or 0),
         int(item.get('retained_bytes', 0) or 0), str(item.get('last_use')))
        for item in payload.get('items', ())))
    return {'recoverability': payload.get('recoverability'),
            'retained_bytes': payload.get('retained_bytes'),
            'peak_bytes': payload.get('peak_bytes'),
            'items': items}

def check_retention_class_across_revise():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    problems = []
    grain = plan.grain
    if grain is None:
        return {'check': 'retention_class_across_revise',
                'problems': ['the fixture plan has no block grain, so a revision is undefined']}
    plan.append(x[:grain].contiguous(), allow_unverified_numerics=True)
    committed = plan.position
    before = plan.retention(committed)
    if plan.open_block is not None:
        problems.append('a commit left an open block behind')
    plan.revise(stream(2)[grain:2 * grain].contiguous())
    after = plan.retention(committed)
    if before['recoverability'] != after['recoverability']:
        problems.append(f"the class changed across a revision: "
                        f"{before['recoverability']} -> {after['recoverability']}")
    if before['retained_bytes'] != after['retained_bytes']:
        problems.append(f"the retained bytes changed across a revision: "
                        f"{before['retained_bytes']} -> {after['retained_bytes']}")
    if plan.open_block is None:
        problems.append('the revision left no open block to own the rows it wrote')
    else:
        if plan.open_block['start'] != committed:
            problems.append(f"the open block starts at {plan.open_block['start']}, "
                            f"not at the committed position {committed}")
        if plan.open_block['rows'].shape[0] != grain:
            problems.append(f"the open block holds {plan.open_block['rows'].shape[0]} rows, "
                            f"not the grain {grain}: a canvas extension would have to say so")
    return {'check': 'retention_class_across_revise', 'grain': grain,
            'class': after['recoverability'], 'retained_bytes': after['retained_bytes'],
            'open_block_start': None if plan.open_block is None else plan.open_block['start'],
            'problems': problems}

def check_revise_guard_bites():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    grain = plan.grain
    if grain is None:
        return {'check': 'revise_guard_bites', 'problems': ['the fixture plan has no block grain']}
    plan.append(x[:grain].contiguous(), allow_unverified_numerics=True)
    committed = plan.position
    values = stream(2)[grain:2 * grain].contiguous()
    problems = []
    raised = None
    plan.restore = lambda snapshot: None
    try:
        plan.revise(values)
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if raised is None:
        problems.append('a revision that committed instead of restoring raised nothing')
    elif type(raised) is not ArithmeticError:
        problems.append(f'the guard raised {type(raised).__name__}, not ArithmeticError: {raised}')
    elif 'revise() moved committed state' not in str(raised):
        problems.append(f'the guard raised ArithmeticError with the wrong sentence: {raised}')
    legal = plan_for(model, x)
    legal.reset()
    legal.append(x[:grain].contiguous(), allow_unverified_numerics=True)
    try:
        out = legal.revise(values.clone())
    except BaseException as exc:                     # noqa: BLE001 - silence is the assertion
        problems.append(f'a legal revision raised {type(exc).__name__}: {exc}')
        out = None
    if legal.position != committed:
        problems.append(f'a legal revision moved the position to {legal.position}, not {committed}')
    return {'check': 'revise_guard_bites', 'raised': None if raised is None else type(raised).__name__,
            'message': None if raised is None else str(raised),
            'legal_output_rows': None if out is None else int(out.shape[0]),
            'problems': problems}

def check_canvas_plan_refuses_append():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.declare_canvas(BLOCK)
    problems = []
    if plan.canvas_rows != BLOCK or plan.grain != BLOCK:
        problems.append(f'declaring a canvas of {BLOCK} left canvas_rows '
                        f'{plan.canvas_rows!r} and grain {plan.grain!r}')
    plan.reset()
    raised = None
    try:
        plan.append(x[:BLOCK].contiguous(), allow_unverified_numerics=True)
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if raised is None:
        problems.append('append accepted a row of a canvas step')
    elif type(raised) is not ValueError:
        problems.append(f'append raised {type(raised).__name__}, not ValueError: {raised}')
    elif f'one canvas of {BLOCK} rows' not in str(raised):
        problems.append(f'the refusal does not name the canvas: {raised}')
    if plan.position != 0:
        problems.append(f'the refused append still advanced the position to {plan.position}')
    out = plan.revise(x[:BLOCK].contiguous())
    if tuple(out.shape) != (BLOCK, WIDTH):
        problems.append(f'revise answered {tuple(out.shape)}, not one canvas of {(BLOCK, WIDTH)}')
    if plan.position != 0:
        problems.append(f'a revision advanced the position to {plan.position}')
    try:
        plan.declare_canvas(BLOCK + 1)
    except ValueError:
        pass
    else:
        problems.append('a canvas of a different size was accepted on the same plan')
    return {'check': 'canvas_plan_refuses_append', 'canvas': BLOCK,
            'append': None if raised is None else f'{type(raised).__name__}: {raised}'[:120],
            'revise_rows': int(out.shape[0]), 'problems': problems}

def check_canvas_plan_truncate_guard():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    plan.append(x[:BLOCK].contiguous(), allow_unverified_numerics=True)
    plan.append(x[BLOCK:2 * BLOCK].contiguous(), allow_unverified_numerics=True)
    plan.declare_canvas(BLOCK)
    committed = plan.position
    plan.revise(x[2 * BLOCK:3 * BLOCK].contiguous())
    problems = []
    if plan.open_block is None:
        problems.append('the revision left no open block for the cut to drop')
    inside = committed - 1
    raised = None
    try:
        plan.truncate(inside)
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if raised is None:
        problems.append(f'truncate({inside}) was accepted on a canvas plan')
    elif type(raised) is not ValueError:
        problems.append(f'the cut raised {type(raised).__name__}, not ValueError: {raised}')
    elif 'canvas boundaries' not in str(raised) or str(BLOCK) not in str(raised):
        problems.append(f'the refusal does not name the canvas boundary: {raised}')
    if plan.position != committed:
        problems.append(f'the refused cut moved the position to {plan.position}')
    if plan.open_block is None:
        problems.append('the refused cut dropped the pending block')
    plan.truncate(committed - BLOCK)
    if plan.position != committed - BLOCK:
        problems.append(f'the boundary cut left the position at {plan.position}, '
                        f'not {committed - BLOCK}')
    if plan.open_block is not None:
        problems.append('the boundary cut kept the pending block')
    return {'check': 'canvas_plan_truncate_guard', 'canvas': BLOCK,
            'refused': None if raised is None else f'{type(raised).__name__}: {raised}'[:120],
            'position_after_boundary_cut': plan.position, 'problems': problems}

def check_revise_refuses_a_partial_block():
    model = BlockwiseAttention().eval()
    x = stream(1)
    plan = plan_for(model, x)
    plan.reset()
    grain = plan.grain
    if grain is None:
        return {'check': 'revise_refuses_a_partial_block',
                'problems': ['the fixture plan has no block grain']}
    plan.append(x[:grain].contiguous(), allow_unverified_numerics=True)
    values = stream(2)[grain:2 * grain].contiguous()
    before = _digest(plan)
    problems = []
    refusals = []
    for label, rejected in (('one row short', values[:grain - 1]),
                            ('one row long', torch.cat([values, values[:1]], 0)),
                            ('a single row', values[:1])):
        try:
            plan.revise(rejected.contiguous())
        except ValueError as exc:
            refusals.append(f'{label}: {exc}')
            if 'Expected one block of' not in str(exc):
                problems.append(f'the {label} refusal came from somewhere else: {exc}')
        else:
            problems.append(f'a revision accepted {label}')
    if not _same_digest(before, _digest(plan)):
        problems.append('a refused revision moved the committed state')
    try:
        out = plan.revise(values.clone())
    except BaseException as exc:                     # noqa: BLE001 - silence is the assertion
        problems.append(f'a legal revision after refusals raised {type(exc).__name__}: {exc}')
        out = None
    return {'check': 'revise_refuses_a_partial_block', 'grain': grain,
            'refusals': [text[:120] for text in refusals],
            'legal_rows': None if out is None else int(out.shape[0]),
            'problems': problems}

class CanvasStep(torch.nn.Module):

    def __init__(self, width=WIDTH, canvas=BLOCK):
        super().__init__()
        generator = torch.Generator().manual_seed(SEED)
        self.canvas = canvas
        self.query = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)
        self.read = torch.nn.Parameter(torch.randn(width, width, generator=generator) / 2.8)

    def forward(self, x):
        hidden = torch.tanh(x @ self.query)
        return (hidden[:1].expand(self.canvas, -1)) @ self.read

def check_canvas_plan_from_capture():
    model = CanvasStep().eval()
    canvas = stream(4)[:BLOCK].contiguous()
    problems = []
    plan = plan_for(model, canvas)
    described = plan.describe()
    if described.get('mode') != 'canvas':
        problems.append(f'the plan reports mode {described.get("mode")!r}, not canvas')
    if getattr(plan, 'canvas_rows', None) != BLOCK:
        problems.append(f'canvas_rows is {getattr(plan, "canvas_rows", None)!r}, not {BLOCK}')
    if plan.grain != BLOCK:
        problems.append(f'the grain is {plan.grain!r}, not the canvas {BLOCK}')
    raised = None
    try:
        plan.append(canvas.clone(), allow_unverified_numerics=True)
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if raised is None:
        problems.append('append accepted a row on a captured canvas plan')
    elif type(raised) is not ValueError or f'one canvas of {BLOCK} rows' not in str(raised):
        problems.append(f'the refusal is not the canvas sentence: {raised}')
    out = plan.revise(canvas.clone())
    if tuple(out.shape) != (BLOCK, WIDTH):
        problems.append(f'revise answered {tuple(out.shape)}, not one canvas')
    with torch.no_grad():
        expected = model(canvas.clone())
    if not _same(out, expected):
        problems.append('the canvas plan does not reproduce the source Forward beyond the '
                        'declared bound')
    if plan.position != 0:
        problems.append(f'a revision advanced the position to {plan.position}')
    return {'check': 'canvas_plan_from_capture', 'canvas': BLOCK,
            'append': None if raised is None else f'{type(raised).__name__}: {raised}'[:100],
            'agrees_within_bound': bool(_same(out, expected)),
            'max_abs_error': _max_abs(out, expected), 'problems': problems}

def check_canvas_plan_capture_truncate():
    model = CanvasStep().eval()
    canvas = stream(4)[:BLOCK].contiguous()
    plan = plan_for(model, canvas)
    problems = []
    if plan.describe().get('mode') != 'canvas':
        return {'check': 'canvas_plan_capture_truncate',
                'problems': [f"the plan is {plan.describe().get('mode')!r}, not canvas"]}
    plan.revise(canvas.clone())
    plan.commit(canvas.clone())
    plan.revise(canvas.clone())        # leave a pending canvas for the failure to preserve
    committed = plan.position
    if committed != BLOCK:
        problems.append(f'a canvas commit advanced to {committed}, not {BLOCK}')
    plan.revise(canvas.clone())
    if plan.open_block is None:
        problems.append('the revision left no pending canvas for the cut to drop')
    inside = committed - 1
    raised = None
    try:
        plan.truncate(inside)
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if raised is None:
        problems.append(f'truncate({inside}) was accepted on a captured canvas plan')
    elif type(raised) is not ValueError:
        problems.append(f'the cut raised {type(raised).__name__}, not ValueError: {raised}')
    elif 'canvas boundaries' not in str(raised) or str(BLOCK) not in str(raised):
        problems.append(f'the refusal does not name the canvas boundary: {raised}')
    if plan.position != committed:
        problems.append(f'the refused cut moved the position to {plan.position}')
    if plan.open_block is None:
        problems.append('the refused cut dropped the pending canvas')
    plan.truncate(committed - BLOCK)
    if plan.position != committed - BLOCK:
        problems.append(f'the boundary cut left the position at {plan.position}')
    if plan.open_block is not None:
        problems.append('the boundary cut kept the pending canvas')
    return {'check': 'canvas_plan_capture_truncate', 'canvas': BLOCK,
            'refused': None if raised is None else f'{type(raised).__name__}: {raised}'[:110],
            'position_after_boundary_cut': plan.position, 'problems': problems}

def check_canvas_retention_across_revise():
    model = CanvasStep().eval()
    canvas = stream(4)[:BLOCK].contiguous()
    plan = plan_for(model, canvas)
    problems = []
    if plan.describe().get('mode') != 'canvas':
        return {'check': 'canvas_retention_across_revise',
                'problems': [f"the plan is {plan.describe().get('mode')!r}, not canvas"]}
    before = plan.retention(plan.position)
    plan.revise(canvas.clone())
    after = plan.retention(plan.position)
    if before.get('recoverability') != after.get('recoverability'):
        problems.append(f"the class changed across a revision: "
                        f"{before.get('recoverability')} -> {after.get('recoverability')}")
    if before.get('retained_bytes') != after.get('retained_bytes'):
        problems.append(f"the retained bytes changed across a revision: "
                        f"{before.get('retained_bytes')} -> {after.get('retained_bytes')}")
    if after.get('recoverability') != 'block_truncatable':
        problems.append(f"a canvas plan reports {after.get('recoverability')!r}, not block_truncatable")
    if plan.open_block is None:
        problems.append('the revision left no pending canvas to own the rows it wrote')
    else:
        if plan.open_block['start'] != plan.position:
            problems.append(f"the pending canvas starts at {plan.open_block['start']}, "
                            f"not at the committed position {plan.position}")
        if plan.open_block['rows'].shape[0] != BLOCK:
            problems.append(f"the pending canvas holds {plan.open_block['rows'].shape[0]} rows, "
                            f'not the canvas {BLOCK}')
    return {'check': 'canvas_retention_across_revise', 'canvas': BLOCK,
            'class': after.get('recoverability'), 'retained_bytes': after.get('retained_bytes'),
            'pending_start': None if plan.open_block is None else plan.open_block['start'],
            'problems': problems}

def check_canvas_guards_closed_loop():
    model = CanvasStep().eval()
    canvas = stream(4)[:BLOCK].contiguous()
    plan = plan_for(model, canvas)
    problems = []
    if plan.describe().get('mode') != 'canvas':
        return {'check': 'canvas_guards_closed_loop',
                'problems': [f"the plan is {plan.describe().get('mode')!r}, not canvas"]}
    baseline = plan.retention(plan.position)

    def unchanged(stage):
        current = plan.retention(plan.position)
        for key in ('recoverability', 'retained_bytes'):
            if current.get(key) != baseline.get(key):
                problems.append(f'retention {key} changed after {stage}: '
                                f'{baseline.get(key)} -> {current.get(key)}')

    raised = None
    try:
        plan.append(canvas.clone(), allow_unverified_numerics=True)
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if not (type(raised) is ValueError and f'one canvas of {BLOCK} rows' in str(raised)):
        problems.append(f'append did not refuse one row by name: {raised!r}')
    if plan.position != 0:
        problems.append(f'the refused append moved the position to {plan.position}')
    unchanged('append')
    with torch.no_grad():
        expected = model(canvas.clone())
    committed_out = plan.commit(canvas.clone())
    if not _same(committed_out, expected):
        problems.append('commit does not reproduce the source Forward')
    if plan.position != BLOCK:
        problems.append(f'commit left the position at {plan.position}, not {BLOCK}')
    unchanged('commit')

    raised = None
    try:
        plan.revise(stream(5)[:0].contiguous())
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if not (type(raised) is ValueError and 'nonempty raw input chunk' in str(raised)):
        problems.append(f'revise did not refuse an empty chunk by name: {raised!r}')
    if plan.position != BLOCK:
        problems.append(f'the refused revise moved the position to {plan.position}')
    unchanged('revise refusal')
    revised = plan.revise(canvas.clone())
    if not _same(revised, expected):
        problems.append('revise does not reproduce the source Forward')
    if plan.open_block is None or plan.open_block['start'] != plan.position:
        problems.append('the revision left no pending canvas at the committed position')
    unchanged('revise')

    raised = None
    try:
        plan.truncate(BLOCK - 1)
    except BaseException as exc:                     # noqa: BLE001 - the type is the assertion
        raised = exc
    if not (type(raised) is ValueError and 'canvas boundaries' in str(raised)):
        problems.append(f'truncate did not refuse an inside cut by name: {raised!r}')
    if plan.position != BLOCK or plan.open_block is None:
        problems.append('the refused cut moved the position or dropped the pending canvas')
    unchanged('truncate refusal')
    plan.truncate(0)
    if plan.position != 0:
        problems.append(f'the boundary cut left the position at {plan.position}')
    if plan.open_block is not None:
        problems.append('the boundary cut kept the pending canvas')
    unchanged('truncate')
    return {'check': 'canvas_guards_closed_loop', 'canvas': BLOCK,
            'class': baseline.get('recoverability'),
            'retained_bytes': baseline.get('retained_bytes'), 'problems': problems}

import _block_stepping_recovery as _recovery  # noqa: E402
from _block_stepping_recovery import DelayedRow, Doubling  # noqa: E402


def _ctx():
    return sys.modules[__name__]


def check_canvas_commit_domain_guard():
    return _recovery.check_canvas_commit_domain_guard(_ctx())


def check_program_midstep_failure_restores():
    return _recovery.check_program_midstep_failure_restores(_ctx())


def check_canvas_guards_roll_back():
    return _recovery.check_canvas_guards_roll_back(_ctx())


def check_retained_bytes_agree():
    return _recovery.check_retained_bytes_agree(_ctx())


def check_injections_bite():
    return _recovery.check_injections_bite(_ctx())


def check_refusals_leave_no_state():
    return _recovery.check_refusals_leave_no_state(_ctx())


def check_revise_failure_leaves_old_prefix():
    return _recovery.check_revise_failure_leaves_old_prefix(_ctx())


def check_epoch_tracks_runs():
    return _recovery.check_epoch_tracks_runs(_ctx())


def check_snapshot_belongs_to_a_run():
    return _recovery.check_snapshot_belongs_to_a_run(_ctx())


CHECKS = (check_stepping, check_intra_block, check_inter_block_causal, check_data_ids_refused,
          check_revise_closed_block_unchanged, check_revise_replaces_open_block,
          check_truncate_drops_open_block, check_revise_truncate_append_interleave,
          check_retention_class_across_revise, check_revise_guard_bites,
          check_revise_refuses_a_partial_block,
          check_canvas_plan_refuses_append, check_canvas_plan_truncate_guard,
          check_canvas_plan_from_capture, check_canvas_plan_capture_truncate,
          check_canvas_retention_across_revise, check_canvas_guards_closed_loop,
          check_canvas_commit_domain_guard, check_refusals_leave_no_state,
          check_revise_failure_leaves_old_prefix, check_program_midstep_failure_restores,
          check_epoch_tracks_runs, check_snapshot_belongs_to_a_run,
          check_canvas_guards_roll_back, check_injections_bite,
          check_retained_bytes_agree)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE / 'block-stepping.json')
    args = parser.parse_args()
    rows, failures = [], []
    for check in CHECKS:
        try:
            row = check()
        except Exception as error:                      # noqa: BLE001 - a crash is a failure here
            row = {'check': check.__name__, 'problems': [f'{type(error).__name__}: {error}'[:200]]}
        rows.append(row)
        if row['problems']:
            failures.extend(f'{row["check"]}: {problem}' for problem in row['problems'])
        print(f'{row["check"]:24s} {"FAIL" if row["problems"] else "ok"}  '
              + (str(row['problems']) if row['problems'] else ''), flush=True)
    record = {'passed': sum(1 for row in rows if not row['problems']),
              'case_count': len(rows), 'checks': rows, 'problems': failures}
    args.output.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'passed': record['passed'], 'case_count': record['case_count'],
                      'problems': failures[:4]}, indent=1))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
