"Which of the plan's retained operands vLLM can size, case by case."
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from infergen.runtime import paged as vllm_paged
from vllm_e2e_paged import T, committed_program  # noqa: E402

CASES = ('gpt2_kv', 'window_truncated', 'yoco_shared_kv', 'mamba_recurrence')
WINDOW = 4  # `WindowAttn(16, 4, 4)`: width 16, four heads, window 4.

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'vllm-specs.json')
    args = parser.parse_args()
    from plan_vs_manual import CASES as PLAN_CASES
    torch.set_num_threads(1)
    rows, failures = [], []
    for label in CASES:
        name, factory, width, _manual, _tolerance = next(
            case for case in PLAN_CASES if case[0] == label)
        program = committed_program(factory, width)
        specs = vllm_paged.specs_for_program(program)
        windows = {entry['rows'] for entry in specs['operands']
                   if entry['spec'] == 'sliding_window'}
        row = {'case': label, 'fork_free': specs['fork_free'],
               'specs': sorted({entry['spec'] for entry in specs['operands']}),
               'operands': len(specs['operands']),
               'unsupported': [entry['operand'] for entry in specs['unsupported']],
               'sliding_windows': sorted(windows),
               'inner_state_bytes': specs['inner_state_bytes']}
        rows.append(row)
        plan = vllm_paged.page_plan(program)
        retention = program.retention(committed=program.position)
        expected = {
            'gpt2_kv': {'full_attention', 'transient'},
            'window_truncated': {'sliding_window', 'transient'},
            'yoco_shared_kv': {'full_attention', 'transient'},
            'mamba_recurrence': set(),
        }[label]
        sizes = {'full_attention': T, 'transient': 1, 'sliding_window': WINDOW}
        entries = specs['operands']
        row['passed'] = (
            specs['fork_free'] and not specs['unsupported'] and specs['committed'] == T
            and set(row['specs']) == expected
            and [e['operand'] for e in entries] == [e['operand'] for e in plan['operands']]
            and all(e['rows'] == sizes[e['spec']] for e in entries)
            and sum(e['spec'] != 'transient' for e in entries) >= (2 if expected else 0)
            and (retention['shared_slots'] > 0) == (label == 'yoco_shared_kv')
            and (specs['inner_state_bytes'] > 0) == (label != 'gpt2_kv')
            and specs['inner_state_bytes'] + sum(e['retained_bytes'] for e in plan['operands'])
            == retention['retained_bytes'])
        if not row['passed']:
            failures.append(f'{label}: unexpected operand coverage or retained bytes: {row}')
        print(f"{label:18s} fork_free={row['fork_free']!s:5s} "
              f"windows={row['sliding_windows']} unsupported={len(row['unsupported'])}",
              flush=True)
    artifact = {'passed': sum(r['passed'] for r in rows), 'case_count': len(CASES),
                'failures': failures, 'rows': rows}
    args.output.write_text(json.dumps(artifact, indent=1))
    print(json.dumps({'passed': artifact['passed'], 'case_count': artifact['case_count'],
                      'failures': failures}))
    return 0 if not failures else 1

if __name__ == '__main__':
    sys.exit(main())
