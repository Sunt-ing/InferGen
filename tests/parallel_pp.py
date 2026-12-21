'Which stage runs each layer, and which tensors cross a stage boundary.'
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402

from infergen.parallel import shard_map
from infergen.compiler import program as state_program  # noqa: E402
from tp_shard_map import capture, crossing_matches  # noqa: E402

def layer_to_stage(layers, stages):
    return {layer: min(index * stages // len(layers), stages - 1)
            for index, layer in enumerate(layers)}

def stage_case(program, stages):
    owners = program.layer_owners(None)
    layers = sorted(owner for owner in owners.values() if isinstance(owner, int))
    checks = []

    def case(name, passed, detail):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})

    if len(layers) < stages:
        return {'stages': stages, 'checks': [
            {'check': 'enough layers for the stages', 'passed': False,
             'detail': {'layers': layers, 'stages': stages}}], 'boundary': []}, checks

    mapping = layer_to_stage(layers, stages)
    roles = {}
    for node in shard_map.closure(program):
        if state_program.layer_of(node.meta.get('nn_module_stack')) is not None:
            continue
        if isinstance(getattr(node, 'target', None), str) and \
                state_program.layer_of([str(node.target)]) is not None:
            continue
        roles[node.name] = 0 if program._input_side([node.name]) else stages - 1
    two = shard_map.build(program, mapping, roles)
    names = {node.name for node in shard_map.closure(program)}

    case('every operand has exactly one stage', set(two.owner_of) == names,
         {'operands': len(two.owner_of), 'closure': len(names)})
    per_stage = {stage: len(two.operands_of(stage)) for stage in two.shards}
    case('every stage owns work', all(count > 0 for count in per_stage.values()), per_stage)

    ranges = {}
    for layer, stage in mapping.items():
        ranges.setdefault(stage, []).append(layer)
    contiguous = all(values == list(range(min(values), max(values) + 1))
                     for values in ranges.values())
    case('each stage owns a contiguous layer range', contiguous,
         {str(stage): (min(values), max(values)) for stage, values in ranges.items()})

    got, expected = crossing_matches(program, two)
    case('the boundary is exactly where stages differ', got == expected,
         {'boundary': sorted(got), 'expected': sorted(expected)})
    stage_pairs = {(edge['from'], edge['to']) for edge in two.crossing}
    expected_pairs = {(s, s + 1) for s in range(stages - 1)}
    case('every stage boundary carries a forward crossing edge',
         bool(two.crossing) and all(edge['from'] < edge['to'] for edge in two.crossing) and expected_pairs <= stage_pairs,
         {'stage_pairs': sorted(stage_pairs), 'expected_pairs': sorted(expected_pairs)})
    record = {
        'stages': stages,
        'layers': layers,
        'layer_to_stage': mapping,
        'operands': len(two.owner_of),
        'per_stage': {str(stage): count for stage, count in per_stage.items()},
        'boundary': [dict(edge) for edge in two.crossing],
        'communication': two.communication,
        'checks': checks,
        'scope': 'item and operand -> stage only; no microbatch, no stage-to-stage send',
    }
    return record, checks

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default=str(HERE / 'parallel-pp.json'))
    parser.add_argument('--real', default=None,
                        help='a published checkpoint to split (e.g. openai-community/gpt2)')
    parser.add_argument('--stages', type=int, default=2)
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.real:
        import hubenv
        from pp_layer_owner import real_capture

        record, checks = stage_case(real_capture(args.real, tokens=8), args.stages)
        record['checkpoint'] = hubenv.checkpoint_label(args.real)
        out = Path(args.output).with_name('parallel-pp-real.json')
    else:
        record, checks = stage_case(capture(), args.stages)
        out = Path(args.output)
    failures = [check for check in checks if not check['passed']]
    record.update({'checks_passed': len(checks) - len(failures), 'check_count': len(checks)})
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({key: record[key] for key in
                      ('stages', 'operands', 'per_stage', 'communication',
                       'checks_passed', 'check_count')}, indent=1))
    print(json.dumps({'boundary': [edge['operand'] for edge in record['boundary']]}))
    return 0 if not failures else 1

if __name__ == '__main__':
    raise SystemExit(main())
