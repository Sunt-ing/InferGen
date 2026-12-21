'Measure what a uniform block size costs each retained operand of a plan.'
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import exact_claims  # noqa: E402  (exact for a named domain, not a bound)

import torch  # noqa: E402

from infergen import planning
from infergen.runtime import paged as vllm_paged
from plan_vs_manual import CASES  # noqa: E402

T = 32
CAPTURE = 9
BLOCK_ROWS = (16, 32, 64)

def committed_program(factory, width):
    torch.manual_seed(29)
    model = factory().to(torch.float64).eval()
    example = ((torch.linspace(.05, .95, T * width, dtype=torch.float64)
                .reshape(T, width) - .5) * 1.4)
    program = planning.synthesize_forward(
        model, example[:CAPTURE].clone(), max_length=T, derived_only=True)
    program.reset()
    with torch.no_grad():
        for step in range(T):
            program.append(example[step:step + 1].contiguous(),
                           allow_unverified_numerics=True)
    return program

FAILURE_TAGS = ('offset', 'billing', 'row_width', 'blocks_at_capacity', 'blocks_in_use',
                'truncate_budget', 'allocated_from_blocks', 'placement', 'padded',
                'waste', 'ring_waste', 'totals', 'write_position', 'round_trip',
                'stride_overlap')

def failures_for(plan, skip=()):
    problems = []

    def flag(tag, message):
        if tag not in skip:
            problems.append(message)

    for entry in plan['operands']:
        name = entry['operand']
        offset = entry['write_offset']
        if offset is not None and not 0 <= offset < plan['block_rows']:
            flag('offset', f'{name}: write offset {offset} outside '
                            f'the {plan["block_rows"]}-row block')
        if entry['allocated_bytes'] != entry['retained_bytes'] + entry['padded_bytes']:
            flag('billing', f'{name}: allocated {entry["allocated_bytes"]} B is not '
                            f'retained {entry["retained_bytes"]} + padded '
                            f'{entry["padded_bytes"]}')
        if entry['capacity_rows']:
            implied = entry['retained_bytes'] // entry['capacity_rows']
            if entry['row_bytes'] != implied:
                flag('row_width', f'{name}: row_bytes {entry["row_bytes"]} but '
                                f'{entry["retained_bytes"]} B over '
                                f'{entry["capacity_rows"]} rows is {implied} B per row')
        expected_blocks = max(1, -(-entry['capacity_rows'] // plan['block_rows'])) \
            if entry['capacity_rows'] else 0
        if entry['blocks_at_capacity'] != expected_blocks:
            flag('blocks_at_capacity', f'{name}: {entry["blocks_at_capacity"]} blocks for '
                            f'{entry["capacity_rows"]} rows at {plan["block_rows"]} rows '
                            f'per block, expected {expected_blocks}')
        used = 0 if not entry['rows'] else -(-entry['rows'] // plan['block_rows'])
        if entry['blocks'] != used:
            flag('blocks_in_use', f'{name}: {entry["blocks"]} blocks in use for {entry["rows"]} '
                            f'rows at {plan["block_rows"]} rows per block, expected {used}')
        budget = min(plan['committed'], entry['rows'])
        if entry['capacity_rows'] != budget:
            flag('truncate_budget', f'{name}: capacity {entry["capacity_rows"]} rows where the '
                            f'committed length {plan["committed"]} and the {entry["rows"]} '
                            f'rows held leave {budget}')
        expected_allocated = entry['blocks_at_capacity'] * entry['block_rows'] \
            * entry['row_bytes']
        if entry['allocated_bytes'] != expected_allocated:
            flag('allocated_from_blocks', f'{name}: allocated {entry["allocated_bytes"]} B but '
                            f'{entry["blocks_at_capacity"]} blocks of '
                            f'{entry["block_rows"]} x {entry["row_bytes"]} B is '
                            f'{expected_allocated}')
        placement = entry.get('placement') or {}
        ranks, per_rank = placement.get('ranks'), placement.get('blocks_per_rank')
        if ranks is None or per_rank is None:
            flag('placement', f'{name}: no placement recorded, so the rank split is unstated')
        elif ranks * per_rank != entry['blocks_at_capacity']:
            flag('placement', f'{name}: {ranks} rank(s) x {per_rank} blocks_per_rank is not '
                            f'the {entry["blocks_at_capacity"]} blocks it holds')
        expected_padded = (entry['blocks_at_capacity'] * entry['block_rows']
                           - entry['capacity_rows']) * entry['row_bytes']
        if entry['padded_bytes'] != expected_padded:
            flag('padded', f'{name}: padded {entry["padded_bytes"]} B but '
                            f'{entry["blocks_at_capacity"]} blocks of '
                            f'{entry["block_rows"]} rows minus {entry["capacity_rows"]} '
                            f'filled, at {entry["row_bytes"]} B per row, is '
                            f'{expected_padded}')
        if not 0.0 <= entry['waste'] < 1.0:
            flag('waste', f'{name}: waste {entry["waste"]:.3f} outside [0, 1)')
        if entry['kind'] == 'ring' and entry['capacity_rows'] == 1:
            expected = 1.0 - 1.0 / plan['block_rows']
            if abs(entry['waste'] - expected) > 1e-9:
                flag('ring_waste', f'{name}: a one-row ring wastes {entry["waste"]:.3f}, '
                                f'expected {expected:.3f}')
    if plan['allocated_bytes'] != plan['retained_bytes'] + plan['padded_bytes']:
        flag('totals', 'totals: allocated is not retained + padded')
    for entry in plan['operands']:
        name = entry['operand']
        if entry['write_index'] is not None:
            expected = (entry['write_index'] // plan['block_rows'],
                        entry['write_index'] % plan['block_rows'])
            if (entry['write_block'], entry['write_offset']) != expected:
                flag('write_position', f'{name}: write position {entry["write_block"]},'
                                f'{entry["write_offset"]} is not {expected} of the '
                                f'index {entry["write_index"]}')
        paged = vllm_paged.PagedRows(entry['row_shape'], plan['block_rows'])
        paged.attach(torch.zeros(max(1, entry['blocks_at_capacity']) * plan['block_rows']
                                 * paged.row_elements))
        for index in range(min(entry['capacity_rows'], plan['block_rows'] * 2)):
            marker = torch.full(paged.row_shape, float(index))
            paged.write(index // plan['block_rows'], index % plan['block_rows'], marker)
            back = paged.read(index // plan['block_rows'], index % plan['block_rows'])
            if not exact_claims.bytes_round_trip(marker, back):
                flag('round_trip', f'{name}: row {index} did not survive the page round trip')
                break
    overlap = vllm_paged.shared_stride_overlap(plan)
    widths = {entry['row_bytes'] for entry in plan['operands']}
    if len(widths) > 1 and overlap['overlap_bytes'] <= 0:
        flag('stride_overlap', 'operands of different row widths must overlap under one stride')
    if len(widths) <= 1 and overlap['overlap_bytes']:
        flag('stride_overlap', 'equal row widths cannot overlap under one stride')
    return problems

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'vllm-paged.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows, failures = [], []
    for name, factory, width, _manual, _tolerance in CASES:
        try:
            program = committed_program(factory, width)
        except Exception as exc:
            failures.append(f'{name}: {type(exc).__name__}: {exc}'[:200])
            continue
        row = {'case': name, 'committed': T, 'blocks': {}}
        row_failures = []
        for block_rows in BLOCK_ROWS:
            plan = vllm_paged.page_plan(program, block_rows=block_rows)
            overlap = vllm_paged.shared_stride_overlap(plan)
            per_kind = {}
            for operand in plan['operands']:
                key = f"{operand['kind']}:{operand['capacity_rows']}rows"
                entry = per_kind.setdefault(key, {'operands': 0, 'retained': 0,
                                                  'allocated': 0})
                entry['operands'] += 1
                entry['retained'] += operand['retained_bytes']
                entry['allocated'] += operand['allocated_bytes']
            row['blocks'][block_rows] = {
                'waste': round(plan['waste'], 4),
                'per_kind': {key: {'operands': value['operands'],
                                   'bytes_ratio': round(value['allocated']
                                                        / max(value['retained'], 1), 3)}
                             for key, value in per_kind.items()},
                'retained_bytes': plan['retained_bytes'],
                'padded_bytes': plan['padded_bytes'],
                'blocks': plan['blocks'],
                'write_offsets': {entry['operand']: entry['write_offset']
                                  for entry in plan['operands']},
                'per_operand_waste': {entry['operand']: round(entry['waste'], 4)
                                      for entry in plan['operands']},
                'shared_stride_overlap_bytes': overlap['overlap_bytes'],
            }
            row_failures += [f'{name}@{block_rows}: {problem}'
                             for problem in failures_for(plan)]
        row['passed'] = not row_failures
        failures.extend(row_failures)
        rows.append(row)
        print(f'{name:20s} waste@16={row["blocks"][16]["waste"]:.3f} '
              f'waste@64={row["blocks"][64]["waste"]:.3f}', flush=True)
    artifact = {'passed': len(rows) if not failures else 0, 'case_count': len(CASES),
                'block_rows': list(BLOCK_ROWS), 'committed': T,
                'failures': failures, 'rows': rows}
    args.output.write_text(json.dumps(artifact, indent=1))
    print(json.dumps({'passed': artifact['passed'], 'case_count': artifact['case_count'],
                      'failures': len(failures)}))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
