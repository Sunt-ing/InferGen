'Two processes, one model cut in half: the composed output must hold to the declared bar.'
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402

from infergen.parallel import shard_map
from infergen.compiler import program as state_program  # noqa: E402
from pp_layer_owner import CausalWrapper, real_capture  # noqa: E402
import numeric  # noqa: E402
from tp_shard_map import TOKENS, FourLayers  # noqa: E402

SEED = 13
TTL = 'file pipe, not a collective'

_BAR = numeric.bound(torch.float64, numeric.chain(8, TOKENS))

class Passthrough(torch.nn.Module):

    def __init__(self, seed=None):
        super().__init__()
        self.seed = seed

    def forward(self, hidden, *args, **kwargs):
        return hidden if self.seed is None else self.seed

def block_paths(program):
    shortest = {}
    for node in shard_map.closure(program):
        stack = node.meta.get('nn_module_stack') or {}
        for key, value in (stack.items() if isinstance(stack, dict) else []):
            name = value[0] if isinstance(value, (tuple, list)) and value else key
            path = str(name)
            layer = state_program.layer_of([path])
            if layer is None:
                continue
            if layer not in shortest or len(path) < len(shortest[layer]):
                shortest[layer] = path
    return shortest

def model():
    torch.manual_seed(SEED)
    return FourLayers().to(torch.float64).eval()

def tokens():
    generator = torch.Generator().manual_seed(SEED)
    return torch.randn(TOKENS, 8, generator=generator, dtype=torch.float64)

def reference():
    with torch.no_grad():
        net = model()
        x = tokens()
        second = net.layers[1](net.layers[0](x))
        rest = second
        for layer in net.layers[2:]:
            rest = layer(rest)
        return {'logits': rest @ net.head, 'boundary': second}

def worker(stage, layers, path_in, path_out):
    with torch.no_grad():
        net = model()
        hidden = tokens() if path_in is None else torch.load(path_in, weights_only=True)
        for index in layers:
            hidden = net.layers[index](hidden)
        if stage == 1:
            hidden = hidden @ net.head
        torch.save(hidden, path_out)
    print(json.dumps({'stage': stage, 'layers': list(layers)}))

def spawn(command):
    done = subprocess.run(command + ['--worker'] if False else command,
                          capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=str(HERE.parent)))
    if done.returncode != 0:
        raise SystemExit(f'worker failed:\n{done.stderr[-2000:]}')
    for line in reversed(done.stdout.splitlines()):
        if line.startswith('{'):
            return json.loads(line)
    raise SystemExit(f'worker printed no record:\n{done.stdout[-800:]}')

STAGE_ARTIFACTS = {2: 'parallel-pp-run-real.json',
                   3: 'parallel-pp-run-real-stages3.json'}

def stage_bounds(layers, stages):
    count = len(layers)
    base, extra = divmod(count, stages)
    bounds, start = [], 0
    for index in range(stages):
        size = base + (1 if index < extra else 0)
        bounds.append((start, start + size))
        start += size
    return bounds

def real_reference(checkpoint, count=8, stages=2):
    import transformers

    host = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float64).eval()
    wrapper = CausalWrapper(host)
    paths = block_paths(real_capture(checkpoint, tokens=count))
    layers = sorted(paths)
    bounds = stage_bounds(layers, stages)
    boundaries = {}

    def capture_for(index):
        last = layers[bounds[index][1] - 1]
        def hook(module, args, output):
            boundaries.setdefault(index, output[0] if isinstance(output, tuple) else output)
        return hook

    handles = [wrapper.get_submodule(paths[layers[bounds[index][1] - 1]])
               .register_forward_hook(capture_for(index))
               for index in range(stages - 1)]
    ids = torch.arange(count) % host.config.vocab_size
    with torch.no_grad():
        logits = wrapper(ids)
    for handle in handles:
        handle.remove()
    return {'logits': logits, 'boundaries': [boundaries[index] for index in range(stages - 1)],
            'paths': paths, 'layers': layers, 'bounds': bounds,
            'half': layers[bounds[0][1] - 1]}

def real_worker(stage, checkpoint, count, path_in, path_out, stages=2):
    import transformers

    host = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.float64).eval()
    wrapper = CausalWrapper(host)
    paths = block_paths(real_capture(checkpoint, tokens=count))
    layers = sorted(paths)
    bounds = stage_bounds(layers, stages)
    start, stop = bounds[stage]
    owns = layers[start:stop]
    replaced = []
    for layer in layers:
        if layer in owns:
            continue
        parent_path, _, attribute = paths[layer].rpartition('.')
        setattr(wrapper.get_submodule(parent_path), attribute, Passthrough())
        replaced.append(layer)
    injected = None
    if stage > 0:
        injected = torch.load(path_in, weights_only=True)
        seed_layer = layers[bounds[stage][0] - 1]
        parent_path, _, attribute = paths[seed_layer].rpartition('.')
        setattr(wrapper.get_submodule(parent_path), attribute, Passthrough(injected))
        replaced.append(seed_layer)
    boundary = {}

    def capture(module, args_in, output):
        boundary.setdefault('value', output[0] if isinstance(output, tuple) else output)

    handle = None
    if stage < stages - 1:
        handle = wrapper.get_submodule(paths[owns[-1]]).register_forward_hook(capture)
    ids = torch.arange(count) % host.config.vocab_size
    with torch.no_grad():
        out = wrapper(ids)
    if handle is not None:
        handle.remove()
        out = boundary['value']
    torch.save(out, path_out)
    print(json.dumps({'stage': stage, 'owns': owns, 'replaced': sorted(set(replaced))}))

def main():
    import hubenv
    hubenv.normalize_before_hub('parallel_pp_run')
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--output', default=str(HERE / 'parallel-pp-run.json'))
    parser.add_argument('--stages', type=int, default=2)
    parser.add_argument('--real', default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)

    checks = []

    def case(name, passed, detail):
        checks.append({'check': name, 'passed': bool(passed), 'detail': detail})

    if args.real:
        count = 8
        truth = real_reference(args.real, count, stages=args.stages)
        with tempfile.TemporaryDirectory() as scratch:
            logits_file = os.path.join(scratch, 'logits.pt')
            records, previous = [], None
            for index in range(args.stages):
                out_file = (logits_file if index == args.stages - 1
                            else os.path.join(scratch, f'boundary{index}.pt'))
                command = [sys.executable, str(Path(__file__)), '--real-worker', str(index),
                           '--checkpoint', args.real, '--count', str(count),
                           '--stages', str(args.stages), '--out', out_file]
                if previous is not None:
                    command += ['--in', previous]
                records.append(spawn(command))
                previous = out_file
            first, last = records[0], records[-1]
            composed = torch.load(logits_file, weights_only=True)
        reading = numeric.compare(composed, truth['logits'], _BAR['max_abs'], _BAR['max_rel'],
                                  episode_note=_BAR['source'])
        case('composed logits match the single-process forward within the declared bound',
             reading['ok'], reading)
        expected = [truth['layers'][start:stop] for start, stop in truth['bounds']]
        case(f'each of the {args.stages} stages owns its slice of the blocks',
             [record['owns'] for record in records] == expected,
             {'expected': expected, 'got': [record['owns'] for record in records]})
        case('the blocks the other stages own were replaced, not skipped silently',
             all(sorted(record['replaced'])
                 == sorted(layer for index, chunk in enumerate(expected) if index != position
                           for layer in chunk)
                 for position, record in enumerate(records)),
             {f'stage{position} replaced': record['replaced']
              for position, record in enumerate(records)})
        case('the blocks came from the capture, not from a family name',
             all(path.startswith('model.') for path in truth['paths'].values()),
             {'sample': dict(list(sorted(truth['paths'].items()))[:2])})
        record = {'checkpoint': hubenv.checkpoint_label(args.real), 'layers': sorted(truth['paths']),
                  'stages': args.stages,
                  'bounds': [list(bound) for bound in truth['bounds']],
                  'owners': [record['owns'] for record in records],
                  'split_at': truth['half'], 'transport': TTL,
                  'stage0': first, 'stage_last': last, 'stages_spawned': len(records),
                  'checks_passed': 0, 'check_count': 0, 'checks': checks,
                  'scope': ('two processes and a file; block-level split by module path'
                            if args.stages == 2 else
                            f'{args.stages} processes chained through {args.stages - 1} files; '
                            'block-level split by module path')}
        out = Path(args.output).with_name(
            STAGE_ARTIFACTS.get(args.stages, f'parallel-pp-run-real-stages{args.stages}.json'))
    else:
        from infergen import planning
        net, x = model(), tokens()
        program = planning.synthesize_forward(net, x.clone(), max_length=TOKENS, derived_only=True)
        owners = program.layer_owners(None)
        layers = sorted(owner for owner in owners.values() if isinstance(owner, int))
        bounds = stage_bounds(layers, args.stages)
        stage_layers = [layers[start:stop] for start, stop in bounds]
        layer_to_stage = {layer: stage for stage, chunk in enumerate(stage_layers) for layer in chunk}
        roles = {}
        for node in shard_map.closure(program):
            if state_program.layer_of(node.meta.get('nn_module_stack')) is not None:
                continue
            if isinstance(getattr(node, 'target', None), str) and state_program.layer_of([str(node.target)]) is not None:
                continue
            roles[node.name] = 0 if program._input_side([node.name]) else args.stages - 1
        mapped = shard_map.build(program, layer_to_stage, roles)
        with tempfile.TemporaryDirectory() as scratch:
            boundary_file = os.path.join(scratch, 'boundary.pt')
            logits_file = os.path.join(scratch, 'logits.pt')
            first = spawn([sys.executable, str(Path(__file__)), '--worker', '0',
                           '--layers', ','.join(map(str, stage_layers[0])),
                           '--out', boundary_file])
            last = spawn([sys.executable, str(Path(__file__)), '--worker', '1',
                          '--layers', ','.join(map(str, stage_layers[-1])),
                          '--in', boundary_file, '--out', logits_file])
            composed = torch.load(logits_file, weights_only=True)
            crossing = torch.load(boundary_file, weights_only=True)
        truth = reference()
        reading = numeric.compare(composed, truth['logits'], _BAR['max_abs'], _BAR['max_rel'],
                                  episode_note=_BAR['source'])
        case('composed logits match the single-process forward within the declared bound',
             reading['ok'], reading)
        crossing_reading = numeric.compare(crossing, truth['boundary'], _BAR['max_abs'],
                                           _BAR['max_rel'], episode_note=_BAR['source'])
        case('the tensor that crosses is the tensor the next stage consumes',
             crossing_reading['ok'], {'shape': list(crossing.shape), **crossing_reading})
        case('each stage ran only its own layer indices',
             first['layers'] == stage_layers[0] and last['layers'] == stage_layers[-1],
             {'stage0': first['layers'], 'stage1': last['layers']})
        case('shard_map crossing matches stage 0 -> stage 1 boundary',
             bool(mapped.crossing) and all(e['from'] == 0 and e['to'] == 1 for e in mapped.crossing),
             {'crossing': [dict(e) for e in mapped.crossing], 'stage_layers': stage_layers})
        record = {'stages': args.stages, 'stage_layers': stage_layers, 'transport': TTL,
                  'checks_passed': 0, 'check_count': 0, 'checks': checks,
                  'scope': 'two processes and a file; no batch overlap, no microbatch, no GPU'}
        out = Path(args.output)

    failures = [check for check in checks if not check['passed']]
    record.update({'checks_passed': len(checks) - len(failures), 'check_count': len(checks)})
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({'checks_passed': record['checks_passed'],
                      'check_count': record['check_count'],
                      'failures': [check['check'] for check in failures]}))
    return 0 if not failures else 1

if __name__ == '__main__':
    if '--worker' in sys.argv or '--real-worker' in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument('--worker', default=None)
        parser.add_argument('--real-worker', default=None)
        parser.add_argument('--layers', default='')
        parser.add_argument('--checkpoint', default=None)
        parser.add_argument('--count', type=int, default=8)
        parser.add_argument('--stages', type=int, default=2)
        parser.add_argument('--in', dest='path_in', default=None)
        parser.add_argument('--out', dest='path_out', default=None)
        args, _ = parser.parse_known_args()
        torch.set_num_threads(1)
        if args.worker is not None:
            worker(int(args.worker), [int(v) for v in args.layers.split(',') if v],
                   args.path_in, args.path_out)
        else:
            real_worker(int(args.real_worker), args.checkpoint, args.count,
                        args.path_in, args.path_out, stages=args.stages)
        raise SystemExit(0)
    raise SystemExit(main())
